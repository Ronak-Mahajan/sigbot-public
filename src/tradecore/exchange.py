"""The exchange interface the bot needs, and an in-memory exchange that can be slow, full or unreliable on purpose."""
from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Protocol

from .types import Ack, Market, Order, Portfolio, Quote, Side, Status


@dataclass(frozen=True)
class Account:
    """Everything a node needs to start trading, all from one moment.

    If positions and costs came from separate reads, a fill in between would show up in one and not in the other.
    """
    portfolio: Portfolio
    cost: dict[str, float]             # market id -> net cash paid so far: buys add, sells subtract
    open_orders: list[Order]           # `size` is what is left to fill


class Exchange(Protocol):
    async def place(self, order: Order) -> Ack:
        """OK: accepted, and `filled` is the fill so far; any rest may be on the book. REJECTED: certainly not live.

        Sending a known key again must return the state of the original order, never REJECTED while that is live.
        """

    async def cancel(self, key: str) -> Ack:
        """OK: the order is certainly not live any more, and `filled` is final.

        REJECTED is about the cancel, not the order: it was refused and changed nothing, so the order may be live.
        """

    async def quote(self, market: str) -> Quote: ...

    async def portfolio(self) -> Portfolio:
        """Cash and positions only, for monitoring. Trading decisions use `account`."""

    async def account(self) -> Account: ...

    async def lookup(self, key: str) -> Ack | None:
        """Current state of an order, or None if the exchange holds no order with this key."""


class Fault(Enum):
    REJECT = "reject"                  # a clean refusal
    TIMEOUT_BEFORE = "timeout_before"  # the request is lost: caller sees UNKNOWN, nothing happened
    TIMEOUT_AFTER = "timeout_after"    # the reply is lost: caller sees UNKNOWN, the request was carried out


@dataclass(eq=False)  # compared by identity: two traders may send equal orders
class _Entry:
    """An order as the exchange stores it. `ours` is False for seeded synthetic traders."""
    order: Order
    ours: bool
    filled: int = 0
    notional: float = 0.0
    state: str = "resting"             # resting, filled, cancelled or expired

    @property
    def remaining(self) -> int:
        return self.order.size - self.filled

    def fill(self, size: int, price: float) -> None:
        self.filled += size
        self.notional += size * price
        if self.remaining == 0:
            self.state = "filled"

    def ack(self) -> Ack:
        average = self.notional / self.filled if self.filled else 0.0
        return Ack(self.order.key, Status.OK, self.filled, average, self.state)


class FakeExchange:
    """One account (ours) trading against seeded synthetic traders.

    An OK ack carries the order's state in `reason`: resting, filled, cancelled or expired. Selling without a
    position opens a short: cash goes up by the price now and the share costs 1 later if the contract pays.
    The exchange does not check funds; that is the risk manager's job.
    """

    def __init__(self, markets: Iterable[Market], clock: Callable[[], float], *, cash: float = 100_000.0,
                 write_limit: int | None = None, window: float = 60.0, latency: float = 0.0,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.latency = latency         # seconds before a write reaches the exchange; may be changed at any time
        self.newest_epoch = 0
        self._clock = clock
        self._sleep = sleep
        self._cash = cash
        self._positions: dict[str, int] = {}
        self._cost: dict[str, float] = {}
        # One list per market in arrival order, so the first of several equal prices is also the oldest.
        self._books: dict[str, list[_Entry]] = {market.id: [] for market in markets}
        self._ours: dict[str, _Entry] = {}
        self._write_limit = write_limit
        self._window = window
        self._writes: deque[float] = deque()
        self._faults: dict[str, deque[Fault]] = {"place": deque(), "cancel": deque()}

    # Controls for tests and the demo

    def seed(self, market: str, side: Side, price: float, size: int) -> None:
        """Another trader sends an order. It trades with whatever it crosses (us included) and the rest stays."""
        self._match(_Entry(Order("", market, side, price, size, math.inf), ours=False))

    def unseed(self, market: str) -> None:
        """All other traders leave this market."""
        self._books[market] = [entry for entry in self._books[market] if entry.ours]

    def fail_next(self, fault: Fault, op: str = "place") -> None:
        """The next `op` ("place" or "cancel") call suffers this fault. Repeated calls queue up."""
        self._faults[op].append(fault)

    # Exchange protocol

    async def place(self, order: Order) -> Ack:
        return await self._write("place", order.key, lambda: self._accept(order))

    async def cancel(self, key: str) -> Ack:
        return await self._write("cancel", key, lambda: self._cancel(key))

    async def quote(self, market: str) -> Quote:
        bid, bid_size = self._best(market, Side.BUY)
        ask, ask_size = self._best(market, Side.SELL)
        return Quote(bid, ask, bid_size, ask_size)

    async def portfolio(self) -> Portfolio:
        return Portfolio(self._cash, {market: size for market, size in self._positions.items() if size})

    async def account(self) -> Account:
        for market in self._books:
            self._expire(market)
        resting = [replace(entry.order, size=entry.remaining)
                   for book in self._books.values() for entry in book if entry.ours]
        return Account(await self.portfolio(), dict(self._cost), resting)

    async def lookup(self, key: str) -> Ack | None:
        return self._state(key)

    # Internals

    def _state(self, key: str) -> Ack | None:
        entry = self._ours.get(key)
        if entry is None:
            return None
        self._expire(entry.order.market)
        return entry.ack()

    async def _write(self, op: str, key: str, apply: Callable[[], Ack]) -> Ack:
        fault = self._faults[op].popleft() if self._faults[op] else None
        if self.latency > 0:
            await self._sleep(self.latency)
        if fault is Fault.TIMEOUT_BEFORE:
            return Ack(key, Status.UNKNOWN, reason="timeout")
        # A resend is answered from memory before any other check: the original may be live even if the same request
        # would be refused now, and REJECTED would claim that it is not.
        known = self._state(key) if op == "place" else None
        if known is not None:
            ack = known
        elif not self._within_rate_limit():
            ack = Ack(key, Status.REJECTED, reason="rate limit")
        elif fault is Fault.REJECT:
            ack = Ack(key, Status.REJECTED, reason="injected reject")
        else:
            ack = apply()
        return Ack(key, Status.UNKNOWN, reason="timeout") if fault is Fault.TIMEOUT_AFTER else ack

    def _within_rate_limit(self) -> bool:
        if self._write_limit is None:
            return True
        now = self._clock()
        while self._writes and self._writes[0] <= now - self._window:
            self._writes.popleft()
        if len(self._writes) >= self._write_limit:
            return False
        self._writes.append(now)
        return True

    def _accept(self, order: Order) -> Ack:
        # The fence: once a newer lease holder has been heard, anything from an older one is refused.
        if order.epoch < self.newest_epoch:
            return Ack(order.key, Status.REJECTED, reason="stale epoch")
        self.newest_epoch = order.epoch
        if order.market not in self._books:
            return Ack(order.key, Status.REJECTED, reason="unknown market")
        if not 0 < order.price < 1 or order.size <= 0:
            return Ack(order.key, Status.REJECTED, reason="bad price or size")
        if order.expires_at <= self._clock():
            return Ack(order.key, Status.REJECTED, reason="expired")
        entry = self._ours[order.key] = _Entry(order, ours=True)
        self._match(entry)
        return entry.ack()

    def _cancel(self, key: str) -> Ack:
        entry = self._ours.get(key)
        if entry is None:
            return Ack(key, Status.REJECTED, reason="unknown order")
        self._expire(entry.order.market)
        if entry.state == "resting":
            self._remove(entry, "cancelled")
        return entry.ack()             # already filled or expired is also OK: either way it is not live

    def _match(self, taker: _Entry) -> None:
        """Best price first, then oldest first; trades happen at the resting order's price."""
        order = taker.order
        self._expire(order.market)
        book = self._books[order.market]
        # For a buyer the best resting price is the lowest, for a seller the highest. sorted() is stable, which
        # keeps arrival order within one price.
        opposite = sorted((entry for entry in book if entry.order.side is not order.side),
                          key=lambda entry: order.side.value * entry.order.price)
        for maker in opposite:
            price = maker.order.price
            crosses = price <= order.price if order.side is Side.BUY else price >= order.price
            if not crosses or taker.remaining == 0:
                break
            if taker.ours and maker.ours:
                self._remove(maker, "cancelled")   # self-trade prevention: the newer order wins
                continue
            size = min(taker.remaining, maker.remaining)
            for entry in (taker, maker):
                entry.fill(size, price)
                if entry.ours:
                    self._book_trade(entry.order, size, price)
            if maker.remaining == 0:
                book.remove(maker)
        if taker.remaining:
            book.append(taker)

    def _book_trade(self, order: Order, size: int, price: float) -> None:
        signed = order.side.value * size
        self._positions[order.market] = self._positions.get(order.market, 0) + signed
        self._cost[order.market] = self._cost.get(order.market, 0.0) + signed * price
        self._cash -= signed * price

    def _best(self, market: str, side: Side) -> tuple[float | None, int]:
        self._expire(market)
        entries = [entry for entry in self._books[market] if entry.order.side is side]
        if not entries:
            return None, 0
        best = max((entry.order.price for entry in entries), key=lambda price: side.value * price)
        return best, sum(entry.remaining for entry in entries if entry.order.price == best)

    def _expire(self, market: str) -> None:
        """Called before every use of a book, so no timer is needed."""
        now = self._clock()
        for entry in [entry for entry in self._books[market] if entry.order.expires_at <= now]:
            self._remove(entry, "expired")

    def _remove(self, entry: _Entry, state: str) -> None:
        entry.state = state
        self._books[entry.order.market].remove(entry)
