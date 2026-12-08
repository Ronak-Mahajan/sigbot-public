"""Worst-case risk limits for mutually exclusive binary contracts.

No probabilities are used. In a race at most one contract pays, so a race with n contracts has n + 1 outcomes and the
worst one can be found by looking at all of them. Fees are not modelled.

"Cost" is the net cash paid in a race so far: buys add price * size, sells subtract it.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from .types import Market, Order, Portfolio, Side

EPS = 1e-6      # absorbs float rounding; far below the value of one share


def worst_case(race_positions: Mapping[str, int], race_cost: float) -> float:
    """Loss in the worst outcome of one race. Negative means a profit is already locked in.

    If contract k pays we receive its signed position (a short pays out). If none of ours pays we receive 0.
    """
    return race_cost - min([0, *race_positions.values()])


def worst_case_with_orders(race_positions: Mapping[str, int], race_cost: float, orders: Iterable[Order]) -> float:
    """Loss in the worst outcome when any subset of `orders` may also fill, fully or partly, at its limit price.

    This is exact without enumerating subsets. Once the outcome is fixed, each order adds its own profit or loss,
    independent of the others, so the worst subset for that outcome is simply every order that loses money in it:
        a buy loses its price in every outcome except its own contract paying;
        a sell loses 1 - price only when its own contract pays.
    A partial fill scales that number, so it is never worse than the worse of no fill and a full fill. A price better
    than the limit only helps.
    """
    buys = 0.0                          # lost in every outcome, before the exception for a contract's own outcome
    if_pays: dict[str, float] = {m: -q for m, q in race_positions.items()}      # extra loss if this contract pays
    for o in orders:
        if o.side is Side.BUY:
            buys += o.price * o.size
            if_pays[o.market] = if_pays.get(o.market, 0.0) - o.price * o.size
        else:
            if_pays[o.market] = if_pays.get(o.market, 0.0) + (1 - o.price) * o.size
    return race_cost + buys + max([0.0, *if_pays.values()])


def cash_reserved(race_positions: Mapping[str, int], orders: Iterable[Order]) -> float:
    """Cash one race may still need before it settles.

    Assumes a sale credits its price to cash, so a short keeps 1 per share in reserve. At most one contract pays, so
    only the most expensive one is reserved. A long is worth nothing here: it cannot be spent before settlement.
    """
    buys = 0.0
    owed = {m: float(max(0, -q)) for m, q in race_positions.items()}
    for o in orders:
        if o.side is Side.BUY:
            buys += o.price * o.size
        else:
            owed[o.market] = owed.get(o.market, 0.0) + (1 - o.price) * o.size
    return buys + max([0.0, *owed.values()])


class RiskManager:
    """Checks one order at a time. Every comparison is written so that a NaN cost, cash or limit refuses the order."""

    def __init__(self, per_race: float, total: float, cash_floor: float):
        self.per_race = per_race
        self.total = total
        self.cash_floor = cash_floor

    def allow(self, order: Order, portfolio: Portfolio, resting: Iterable[Order], markets: Mapping[str, Market],
              cost: Mapping[str, float]) -> tuple[bool, str]:
        """`resting` is everything that may still fill: resting, queued, in flight and unknown orders, each with its
        remaining size. `markets` is keyed by market id, `cost` by race."""
        if order.size <= 0 or not 0 < order.price < 1:
            return False, "bad order"           # a negative size would otherwise pass as risk-reducing
        live = [o for o in resting if o.key != order.key]       # the same key can never become two orders
        held = {m: q for m, q in portfolio.positions.items() if q}
        if order.market not in markets:
            return False, "unknown market"

        unknown = False         # something we hold or have resting cannot be placed in a race
        races: dict[str, tuple[dict[str, int], list[Order]]] = {}
        for m, q in held.items():
            if m in markets:
                races.setdefault(markets[m].race, ({}, []))[0][m] = q
            else:
                unknown = True
        for o in live:
            if o.market in markets:
                races.setdefault(markets[o.market].race, ({}, []))[1].append(o)
            else:
                unknown = True
        race = markets[order.market].race
        positions, orders = races.setdefault(race, ({}, []))

        # Checked before any limit: a book over its cap must still be able to shrink. Cost cancels out of the
        # comparison, so this works even when the cost of the race is unknown.
        before = worst_case_with_orders(positions, 0.0, orders)
        if worst_case_with_orders(positions, 0.0, [*orders, order]) <= before + EPS:
            return True, "does not add risk"

        if unknown:
            return False, "unknown market"
        orders.append(order)
        if any(r not in cost for r, (pos, _) in races.items() if pos):
            return False, "unknown cost"
        worst = {r: worst_case_with_orders(pos, cost.get(r, 0.0), may_fill) for r, (pos, may_fill) in races.items()}
        for r in cost.keys() - races.keys():
            worst[r] = cost[r]                  # closed out: the realised loss still uses up the total
        if not worst[race] <= self.per_race + EPS:
            return False, "race limit"
        # All the worst cases can happen together, so they add up. A locked-in profit counts as 0: a win in one race
        # must not buy extra risk in another. (max(w, 0.0) keeps a NaN w; max(0.0, w) would hide it.)
        if not sum(max(w, 0.0) for w in worst.values()) <= self.total + EPS:
            return False, "total limit"
        free = portfolio.cash - sum(cash_reserved(pos, may_fill) for pos, may_fill in races.values())
        if not free >= self.cash_floor - EPS:
            return False, "cash floor"
        return True, "ok"
