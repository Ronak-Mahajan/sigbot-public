"""Strategies: pure functions from fair values and quotes to orders. They read no clock and send nothing.

Every strategy trades only on a book it can trust: recent, not crossed, and never against an empty side. Risk limits
and in-flight checks belong to the caller.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .types import Market, Order, Quote, Side

EPS = 1e-9      # 0.55 - 0.50 is slightly more than 0.05 in floats; thresholds must not depend on that
TICK = 0.01     # our own quotes rest on whole cents


@dataclass(frozen=True)
class SeenQuote:
    """A quote and the time it was read."""
    quote: Quote
    seen_at: float


@dataclass(frozen=True)
class Context:
    """What every strategy needs besides prices. `tag` must be new on every engine step, on every node: it makes the
    order keys unique."""
    now: float
    tag: str
    epoch: int = 0
    max_quote_age: float = 5.0
    ttl: float = 30.0

    def order(self, strategy: str, market: str, side: Side, price: float, size: int) -> Order:
        key = f"{self.tag}:{strategy}:{market}:{side.name}"
        return Order(key, market, side, price, size, self.now + self.ttl, self.epoch)

    def usable(self, seen: SeenQuote | None) -> Quote | None:
        """The quote if it can be traded on, else None. A side with a price but no size is returned as empty."""
        if seen is None or not 0 <= self.now - seen.seen_at <= self.max_quote_age:
            return None
        q = seen.quote
        bid = q.bid if q.bid_size > 0 else None
        ask = q.ask if q.ask_size > 0 else None
        if bid is not None and ask is not None and bid >= ask:
            return None         # a crossed book is treated as a data error, not an opportunity
        return Quote(bid, ask, q.bid_size, q.ask_size)


def snipe(fair: Mapping[str, float], quotes: Mapping[str, SeenQuote], ctx: Context, *, edge: float,
          max_size: int) -> list[Order]:
    """Take any quote at least `edge` better than fair value, biggest edge first.

    The caller leaves a market out of `fair` when its reference price is stale: an old fair value makes a correct quote
    look like a bargain.
    """
    found: list[tuple[float, Order]] = []
    for market, value in fair.items():
        q = ctx.usable(quotes.get(market))
        if q is None or max_size <= 0:
            continue
        if q.ask is not None and value - q.ask >= edge - EPS:
            found.append((value - q.ask, ctx.order("snipe", market, Side.BUY, q.ask, min(q.ask_size, max_size))))
        elif q.bid is not None and q.bid - value >= edge - EPS:
            found.append((q.bid - value, ctx.order("snipe", market, Side.SELL, q.bid, min(q.bid_size, max_size))))
    found.sort(key=lambda item: item[0], reverse=True)
    return [order for _, order in found]


def make(fair: Mapping[str, float], quotes: Mapping[str, SeenQuote], ctx: Context, *, half_spread: float,
         size: int) -> list[Order]:
    """Rest a bid and an ask `half_spread` away from fair value."""
    orders: list[Order] = []
    for market, value in fair.items():
        q = ctx.usable(quotes.get(market))
        if q is None or q.bid is None or q.ask is None or size <= 0:
            continue            # a one-sided book gives no second opinion on fair value
        # Work in whole ticks and round away from fair, so rounding never gives up edge. Staying a tick clear of the
        # other side of the book keeps the order passive.
        bid = min(_ticks_down(value - half_spread), _ticks_up(q.ask) - 1)
        ask = max(_ticks_up(value + half_spread), _ticks_down(q.bid) + 1)
        last = _ticks_up(1.0) - 1               # the highest tick below 1
        if 1 <= bid <= last:
            orders.append(ctx.order("make", market, Side.BUY, round(bid * TICK, 9), size))
        if 1 <= ask <= last:
            orders.append(ctx.order("make", market, Side.SELL, round(ask * TICK, 9), size))
    return orders


def _ticks_down(price: float) -> int:
    return math.floor(price / TICK + 1e-6)


def _ticks_up(price: float) -> int:
    return math.ceil(price / TICK - 1e-6)


class PairBreaker:
    """Stops pair trades after `max_breaks` pairs filled unevenly.

    The two legs are separate orders, so one can fill while the other misses. That leaves a naked short instead of a
    locked profit, and a run of them means we are too slow for this trade.
    """

    def __init__(self, max_breaks: int):
        self.max_breaks = max_breaks
        self.breaks = 0

    @property
    def tripped(self) -> bool:
        return self.breaks >= self.max_breaks

    def record(self, filled_a: int | None, filled_b: int | None) -> None:
        """Call once per pair, when both legs are done. A partly filled second leg is a break too.

        None means the final fill is not known, which counts as a break.
        """
        if filled_a is None or filled_b is None or filled_a != filled_b:
            self.breaks += 1


def pair_short(markets: Iterable[Market], quotes: Mapping[str, SeenQuote], ctx: Context, breaker: PairBreaker, *,
               edge: float, max_size: int) -> list[tuple[Order, Order]]:
    """Sell two contracts of a race when their bids add up to more than 1 + `edge`.

    At most one of them pays 1, so each filled pair locks in at least bid + bid - 1, whatever the result. No fair value
    is needed. Both legs get the size of the thinner bid: anything beyond it would be a naked short. In a race with
    more than two contracts the two highest bids are used.
    """
    if breaker.tripped or max_size <= 0:
        return []
    bids: dict[str, list[tuple[float, int, str]]] = {}
    for m in markets:
        q = ctx.usable(quotes.get(m.id))
        if q is not None and q.bid is not None:
            bids.setdefault(m.race, []).append((q.bid, q.bid_size, m.id))
    pairs: list[tuple[Order, Order]] = []
    for legs in bids.values():
        if len(legs) < 2:
            continue
        (bid_a, size_a, a), (bid_b, size_b, b) = sorted(legs, reverse=True)[:2]
        if bid_a + bid_b > 1 + edge + EPS:
            size = min(size_a, size_b, max_size)
            pairs.append((ctx.order("pair", a, Side.SELL, bid_a, size), ctx.order("pair", b, Side.SELL, bid_b, size)))
    return pairs
