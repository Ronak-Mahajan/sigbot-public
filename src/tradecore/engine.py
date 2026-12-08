"""The decision loop of one node. `step()` looks at the world once and queues orders; it never waits for an order.

Two rules keep the risk check honest although order results arrive late:
    Everything that may still fill counts as if it did whenever that is worse: resting orders, and orders the sender
    has not settled.
    A race with an unsettled order is left alone. Its true state is unknown, so nothing decided on it can be trusted.
"""
from __future__ import annotations

import asyncio
import math
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TypeVar

from .exchange import Account, Exchange
from .lease import LeaseKeeper
from .risk import RiskManager
from .sender import OrderSender
from .strategies import Context, PairBreaker, SeenQuote, make, pair_short, snipe
from .types import Ack, Market, Order, Priority, Side, Status

T = TypeVar("T")


@dataclass(frozen=True)
class Settings:
    snipe_edge: float = 0.03        # take a quote this much better than fair value
    pair_edge: float = 0.01         # sell both sides of a race when the bids exceed 1 by more than this
    half_spread: float = 0.02       # how far from fair value our own quotes rest
    min_edge: float = 0.01          # pull or drop an order once fair value is closer to its price than this
    take_size: int = 100
    make_size: int = 50
    max_quote_age: float = 5.0
    read_timeout: float = 2.0       # give up on a state read after this; keep it below max_quote_age
    order_ttl: float = 30.0
    max_pair_breaks: int = 3
    settle_after: float = 5.0       # see OrderSender: longer than the longest delay of a request that still lands


@dataclass(eq=False)
class _Pair:
    """The final fill of each leg, by order key. None: the cancel failed, so the leg may still fill."""
    fills: dict[str, int | None] = field(default_factory=dict)


class Engine:
    """`fair` returns the current fair value per market and leaves out any market whose reference price is stale.

    `killed` is the kill switch. Give every node the same one, or the standby takes over from a killed node. Once seen,
    it stays on until the process restarts.

    State reads time out here; order calls must time out in the exchange client (see OrderSender). The lease store is
    called synchronously, so a store that needs the network must answer or give up quickly: it blocks the event loop.
    """

    def __init__(self, exchange: Exchange, keeper: LeaseKeeper, risk: RiskManager, markets: Iterable[Market],
                 fair: Callable[[], Mapping[str, float]], clock: Callable[[], float], *,
                 killed: Callable[[], bool] = lambda: False, settings: Settings = Settings(),
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.outcomes: Counter[str] = Counter()     # how our orders ended, by reason
        self.errors: Counter[str] = Counter()       # every failed read, so that a bug cannot pass for an outage
        self.breaker = PairBreaker(settings.max_pair_breaks)
        self.sender = OrderSender(exchange, clock, still_valid=self._still_valid, on_ack=self._on_ack,
                                  on_cancel=self._on_cancel, settle_after=settings.settle_after, sleep=sleep)
        self._exchange = exchange
        self._keeper = keeper
        self._risk = risk
        self._markets = {market.id: market for market in markets}
        self._fair = fair
        self._clock = clock
        self._killed = killed
        self._kill_seen = False
        self._closed = False
        self._settings = settings
        self._sleep = sleep
        self._one_at_a_time = asyncio.Lock()        # two overlapping steps would not see each other's orders
        self._steps = 0
        self._held_epoch = 0                        # the newest epoch this node has held
        self._takers: dict[str, _Pair | None] = {}  # unfinished orders meant to trade at once; None: not part of a pair
        self._open_pairs: set[_Pair] = set()

    async def step(self) -> str:
        """One pass, in order of importance. Returns "killed", "closed", "standby", "no state" or "active".

        A call made while another step is running waits for it.
        """
        async with self._one_at_a_time:
            if self._is_killed():
                return await self._kill()
            if self._closed:
                return "closed"                     # a tick would take the lease back with nobody to use it

            if not self._keeper.tick():
                if self._held_epoch:                # we lost the lease: do not leave our quotes unattended
                    await self._pull(self._held_epoch)
                return "standby"
            self._held_epoch = self._keeper.epoch

            # Listed before the read. An order that settles during the read may be missing from both the account and
            # a later pending() list, and would then not be counted at all.
            unsettled = self.sender.pending()
            account = await self._read_account()
            if account is None:
                return "no state"                   # nothing is sent on a guess; the next step tries again
            quotes = await self._read_quotes()

            # Checked again: the reads took time, and another node may be trading by now.
            if self._is_killed():
                return await self._kill()
            if not self._keeper.may_trade():
                return "standby"
            self._decide(account, unsettled, quotes, self._usable_fair())
            return "active"

    async def close(self) -> bool:
        """Normal exit: send queued urgent orders, pull our quotes, then hand the lease over.

        False means the exchange never confirmed that our orders are gone. They then stay until they expire or the
        next holder cancels them.
        """
        async with self._one_at_a_time:
            self._closed = True
            return await self._wind_down(send_urgent=True, newest_epoch=self._held_epoch)

    # Deciding

    def _decide(self, account: Account, unsettled: Sequence[Order], quotes: Mapping[str, SeenQuote],
                fair: Mapping[str, float]) -> None:
        s = self._settings
        self._steps += 1
        epoch = self._keeper.epoch
        # No two tenures share an epoch, so this tag is unique across nodes and restarts.
        ctx = Context(self._clock(), f"{epoch}.{self._steps}", epoch, s.max_quote_age, s.order_ttl)
        may_fill = [*account.open_orders, *unsettled]
        # One decision per race and step: two strategies must not both count on the same bid.
        busy = {self._race(order.market) for order in unsettled}
        theirs = _without(account.open_orders, quotes)

        for order in snipe(fair, theirs, ctx, edge=s.snipe_edge, max_size=s.take_size):
            if self._race(order.market) not in busy and self._submit([order], Priority.URGENT, account, may_fill):
                busy.add(self._race(order.market))

        for pair in pair_short(self._markets.values(), theirs, ctx, self.breaker, edge=s.pair_edge,
                               max_size=s.take_size):
            if self.breaker.breaks + len(self._open_pairs) >= s.max_pair_breaks:
                break                               # every unfinished pair may still turn out to be broken
            race = self._race(pair[0].market)
            if race not in busy and self._submit(pair, Priority.URGENT, account, may_fill):
                busy.add(race)

        # Orders of an older epoch were left behind by the previous holder. Those of a newer one are not ours to touch.
        stale = [order for order in account.open_orders
                 if order.epoch < epoch or (order.epoch == epoch and not self._has_edge(order, fair))]
        for order in stale:
            self.sender.cancel(order.key)

        # A new quote waits until the old one on its side is gone, and until no stale one is left in its market.
        # The book includes our own orders here: with them removed, a side where only we are at the best price looks
        # empty, and after a fill the other side would not be quoted again.
        pulled = {order.market for order in stale}
        quoted = {(order.market, order.side) for order in account.open_orders}
        for order in make(fair, quotes, ctx, half_spread=s.half_spread, size=s.make_size):
            if (self._race(order.market) not in busy and order.market not in pulled
                    and (order.market, order.side) not in quoted):
                self._submit([order], Priority.MAKER, account, may_fill)

    def _submit(self, orders: Sequence[Order], priority: Priority, account: Account, may_fill: list[Order]) -> bool:
        """Queue all of `orders` (one, or the two legs of a pair), or none if the risk limits refuse any of them."""
        cost: Counter[str] = Counter()
        for market, paid in account.cost.items():
            cost[self._race(market)] += paid
        checked = list(may_fill)
        for order in orders:
            allowed, reason = self._risk.allow(order, account.portfolio, checked, self._markets, cost)
            if not allowed:
                self.outcomes[f"refused: {reason}"] += 1
                return False
            checked.append(order)
        may_fill[:] = checked
        pair = _Pair() if len(orders) == 2 else None
        if pair:
            self._open_pairs.add(pair)
        for order in orders:
            if priority is Priority.URGENT:
                self._takers[order.key] = pair
            self.sender.submit(order, priority)
        return True

    def _race(self, market: str) -> str:
        return self._markets[market].race if market in self._markets else market

    def _has_edge(self, order: Order, fair: Mapping[str, float]) -> bool:
        value = fair.get(order.market)
        return value is not None and order.side.value * (value - order.price) >= self._settings.min_edge - 1e-9

    # Reading

    def _usable_fair(self) -> dict[str, float]:
        """Empty if the source fails. Quotes without a fair value have no edge, so they are then pulled."""
        try:
            return {market: value for market, value in self._fair().items() if 0 < value < 1}    # also drops NaN
        except Exception as error:
            self.errors[f"fair: {error!r}"] += 1
            return {}

    async def _read_account(self) -> Account | None:
        try:
            return await self._in_time(self._exchange.account())
        except Exception as error:
            self.errors[f"account: {error!r}"] += 1
            return None

    async def _read_quotes(self) -> dict[str, SeenQuote]:
        """All markets at once. A read that fails or is too slow leaves out only its own market."""
        seen = await asyncio.gather(*(self._read_quote(market) for market in self._markets))
        return {market: quote for market, quote in zip(self._markets, seen) if quote}

    async def _read_quote(self, market: str) -> SeenQuote | None:
        asked_at = self._clock()                    # before the call: a slow reply is an old quote
        try:
            return SeenQuote(await self._in_time(self._exchange.quote(market)), asked_at)
        except Exception as error:
            self.errors[f"quote: {error!r}"] += 1
            return None

    async def _in_time(self, read: Awaitable[T]) -> T:
        """asyncio.wait_for, but on the injected clock."""
        reading = asyncio.ensure_future(read)
        alarm = asyncio.ensure_future(self._sleep(self._settings.read_timeout))
        try:
            await asyncio.wait({reading, alarm}, return_when=asyncio.FIRST_COMPLETED)
            if reading.done() and not reading.cancelled():
                return reading.result()
            raise TimeoutError("no answer in time")
        finally:
            reading.cancel()
            alarm.cancel()

    # Stopping

    def _is_killed(self) -> bool:
        self._kill_seen = self._kill_seen or self._killed()
        return self._kill_seen

    async def _kill(self) -> str:
        await self._wind_down(send_urgent=False, newest_epoch=math.inf)
        return "killed"

    async def _wind_down(self, send_urgent: bool, newest_epoch: float) -> bool:
        """True once the exchange shows no order of ours up to this epoch."""
        await self._pull(newest_epoch)              # first, so a stuck order call cannot keep our quotes in the market
        await self.sender.stop(send_urgent)
        # Again for what was still on the wire the first time, until a read confirms that nothing is left.
        left = None
        for _ in range(3):
            left = await self._pull(newest_epoch)
            if left == 0:
                break
            await self.sender.drain()
            if left is None:
                await self._sleep(1.0)              # the read failed; give the exchange a moment
        self._keeper.release()
        return left == 0

    async def _pull(self, newest_epoch: float) -> int | None:
        """Cancel resting orders up to this epoch; newer ones belong to the node that took over from us.

        Returns how many there were, or None if the account could not be read.
        """
        account = await self._read_account()
        if account is None:
            return None
        ours = [order for order in account.open_orders if order.epoch <= newest_epoch]
        for order in ours:
            self.sender.cancel(order.key)
        return len(ours)

    # Hooks called by the sender

    def _still_valid(self, order: Order) -> bool:
        """Last check before an order leaves: it may have waited in the queue for a long time."""
        if self._is_killed() or not self._keeper.may_trade() or order.epoch != self._keeper.epoch:
            return False
        is_pair_leg = self._takers.get(order.key) is not None
        # A pair needs no fair value, and dropping one leg would break it.
        return is_pair_leg or self._has_edge(order, self._usable_fair())

    def _on_ack(self, order: Order, ack: Ack) -> None:
        self.outcomes[ack.reason] += 1
        if order.key in self._takers:
            if ack.status is Status.OK and ack.filled < order.size:
                self.sender.cancel(order.key)       # the rest missed; the cancel reports the final fill
            else:
                self._finish_taker(order.key, ack.filled)

    def _on_cancel(self, ack: Ack) -> None:
        if ack.key in self._takers:
            self._finish_taker(ack.key, ack.filled if ack.status is Status.OK else None)

    def _finish_taker(self, key: str, filled: int | None) -> None:
        pair = self._takers.pop(key)
        if pair is None:
            return
        pair.fills[key] = filled
        if len(pair.fills) == 2:
            self._open_pairs.remove(pair)
            self.breaker.record(*pair.fills.values())


def _without(ours: Sequence[Order], quotes: Mapping[str, SeenQuote]) -> dict[str, SeenQuote]:
    """The quotes minus our own orders, which are not somebody to trade with.

    We see only the best price, so where we are alone at the best price that side counts as empty.
    """
    theirs: dict[str, SeenQuote] = {}
    for market, seen in quotes.items():
        quote = seen.quote
        mine = [order for order in ours if order.market == market]
        bid = sum(order.size for order in mine if order.side is Side.BUY and order.price == quote.bid)
        ask = sum(order.size for order in mine if order.side is Side.SELL and order.price == quote.ask)
        theirs[market] = replace(seen, quote=replace(quote, bid_size=quote.bid_size - bid,
                                                     ask_size=quote.ask_size - ask))
    return theirs
