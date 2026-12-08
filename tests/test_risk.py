import itertools
import random

import pytest

from tradecore.risk import RiskManager, cash_reserved, worst_case, worst_case_with_orders
from tradecore.types import Market, Order, Portfolio, Side

MARKETS = {m: Market(m, race) for m, race in [("A", "r1"), ("B", "r1"), ("C", "r1"), ("X", "r2"), ("Y", "r2")]}
_keys = itertools.count()


def order(market, side, price, size):
    return Order(f"k{next(_keys)}", market, side, price, size, expires_at=100.0)


def buy(market, price, size):
    return order(market, Side.BUY, price, size)


def sell(market, price, size):
    return order(market, Side.SELL, price, size)


def random_order(rng, max_size=200):
    return order(rng.choice("ABC"), rng.choice(list(Side)), rng.randint(1, 99) / 100, rng.randint(1, max_size))


def random_positions(rng):
    return {m: rng.randint(-200, 200) for m in rng.sample("ABC", rng.randint(0, 3))}


def check(candidate, positions=None, resting=(), cost=None, cash=10_000.0, per_race=100.0, total=1_000.0, floor=0.0):
    return RiskManager(per_race, total, floor).allow(
        candidate, Portfolio(cash, positions or {}), resting, MARKETS, cost or {})


def brute_force(positions, cost, orders=()):
    """The definition of the worst case: try every outcome with every combination of no, half and full fills."""
    worst = -float("inf")
    for fills in itertools.product((0.0, 0.5, 1.0), repeat=len(orders)):
        for winner in ("A", "B", "C", None):
            profit = positions.get(winner, 0) - cost
            for o, share in zip(orders, fills):
                payout = 1.0 if o.market == winner else 0.0
                profit += o.side.value * o.size * share * (payout - o.price)
            worst = max(worst, -profit)
    return worst


def test_worst_case_matches_brute_force():
    rng = random.Random(1)
    for _ in range(300):
        positions, cost = random_positions(rng), rng.uniform(-200, 200)
        assert worst_case(positions, cost) == pytest.approx(brute_force(positions, cost))


def test_worst_case_with_orders_matches_brute_force_over_all_fills():
    rng = random.Random(2)
    for _ in range(300):
        positions, cost = random_positions(rng), rng.uniform(-200, 200)
        orders = [random_order(rng) for _ in range(rng.randint(0, 4))]
        assert worst_case_with_orders(positions, cost, orders) == pytest.approx(brute_force(positions, cost, orders))


def test_holding_every_contract_still_loses_when_none_pays():
    assert worst_case({"A": 100, "B": 100}, race_cost=90) == 90


def test_short_pair_has_a_locked_profit():
    assert worst_case({"A": -100, "B": -100}, race_cost=-105) == -5


def test_resting_order_that_would_help_is_not_counted():
    short = {"A": -100}
    assert worst_case(short, -40) == 60
    assert worst_case_with_orders(short, -40, [buy("A", 0.40, 100)]) == 60


def test_race_limit():
    assert check(buy("A", 0.50, 200)) == (True, "ok")
    assert check(buy("A", 0.50, 201)) == (False, "race limit")


def test_resting_orders_use_up_the_race_limit():
    assert check(buy("B", 0.50, 1), resting=[buy("A", 0.50, 200)]) == (False, "race limit")


def test_total_limit_adds_races_and_ignores_locked_profit():
    cost = {"r1": -50.0, "r2": 60.0}        # r1 is closed at a profit of 50
    assert check(buy("X", 0.50, 80), {"X": 100}, cost=cost, per_race=200, total=100) == (True, "ok")
    assert check(buy("X", 0.50, 82), {"X": 100}, cost=cost, per_race=200, total=100) == (False, "total limit")
    assert check(buy("A", 0.50, 82), {"X": 100}, cost={"r2": 60.0}, total=100) == (False, "total limit")


def test_realised_loss_counts_towards_the_total():
    assert check(buy("A", 0.50, 100), cost={"r2": 60.0}, total=100) == (False, "total limit")


def test_closing_a_position_is_allowed_over_every_limit():
    limits = dict(per_race=10, total=10, floor=1e9)
    assert check(sell("A", 0.10, 500), {"A": 500}, cost={"r1": 300.0}, **limits) == (True, "does not add risk")
    assert check(buy("A", 0.90, 500), {"A": -500}, cost={"r1": -200.0}, **limits) == (True, "does not add risk")


def test_random_closing_orders_are_always_allowed():
    rng = random.Random(3)
    for _ in range(300):
        position = rng.choice([-1, 1]) * rng.randint(1, 500)
        side = Side.SELL if position > 0 else Side.BUY
        closing = order("A", side, rng.randint(1, 99) / 100, rng.randint(1, abs(position)))
        cost = {"r1": rng.uniform(-500, 500)}
        assert check(closing, {"A": position}, cost=cost, per_race=0, total=0, floor=1e9)[0]


def test_allows_exactly_the_orders_that_fit_the_limit_or_add_no_risk():
    rng = random.Random(4)
    answers = set()
    for _ in range(500):
        positions, cost = random_positions(rng), rng.uniform(-100, 100)
        resting, new = [random_order(rng, 100), random_order(rng, 100)], random_order(rng, 100)
        before, after = brute_force(positions, cost, resting), brute_force(positions, cost, [*resting, new])
        answer = check(new, positions, resting, {"r1": cost}, per_race=150)
        assert answer[0] == (after <= before + 1e-6 or after <= 150 + 1e-6)
        answers.add(answer)
    assert answers == {(True, "ok"), (True, "does not add risk"), (False, "race limit")}


def test_second_closing_order_is_blocked_when_both_could_fill():
    # Long 100 with a sale of 100 already resting: a second sale could leave us short 100.
    second = sell("A", 0.20, 100)
    assert check(second, {"A": 100}, [sell("A", 0.20, 100)], {"r1": 50.0}, per_race=10) == (False, "race limit")


def test_buying_back_one_leg_of_a_short_pair_adds_risk():
    # It looks like closing a position, but the two shorts hedge each other.
    assert check(buy("A", 0.50, 100), {"A": -100, "B": -100}, cost={"r1": -105.0}, per_race=10) == (False, "race limit")


def test_second_leg_of_a_short_pair_is_free():
    # At most one contract pays, so only one of the two sales can lose.
    assert check(sell("B", 0.60, 100), resting=[sell("A", 0.60, 100)], per_race=0) == (True, "does not add risk")


def test_cash_floor_counts_resting_orders_in_every_race():
    assert check(buy("A", 0.50, 100), cash=150, floor=100) == (True, "ok")
    assert check(buy("A", 0.50, 102), cash=150, floor=100) == (False, "cash floor")
    assert check(buy("A", 0.50, 100), cash=150, floor=100, resting=[buy("X", 0.50, 2)]) == (False, "cash floor")


def test_shorts_reserve_their_payout_once_per_race():
    assert cash_reserved({"A": -100, "B": -80, "C": 500}, []) == 100
    assert cash_reserved({}, [sell("A", 0.60, 100), buy("B", 0.30, 10)]) == pytest.approx(40 + 3)


def test_same_key_is_not_counted_twice():
    o = buy("A", 0.50, 200)
    assert check(o, resting=[o]) == (True, "ok")


@pytest.mark.parametrize("price, size", [(0.5, 0), (0.5, -10), (0.0, 10), (1.0, 10), (float("nan"), 10)])
def test_malformed_orders_are_refused(price, size):
    assert check(buy("A", price, size)) == (False, "bad order")


def test_missing_information_does_not_block_closing():
    assert check(sell("A", 0.5, 5), {"A": 5, "unlisted": 5}, [buy("unlisted", 0.5, 1)]) == (True, "does not add risk")


def test_missing_information_blocks_new_risk():
    nan = float("nan")
    assert check(buy("unlisted", 0.5, 1)) == (False, "unknown market")
    assert check(buy("A", 0.5, 1), {"unlisted": 5}) == (False, "unknown market")
    assert check(buy("A", 0.5, 1), resting=[buy("unlisted", 0.5, 1)]) == (False, "unknown market")
    assert check(buy("A", 0.5, 1), {"X": 5}) == (False, "unknown cost")
    assert check(buy("A", 0.5, 1), cost={"r1": nan}) == (False, "race limit")
    assert check(buy("A", 0.5, 1), cost={"r2": nan}) == (False, "total limit")
    assert check(buy("A", 0.5, 1), cash=nan) == (False, "cash floor")
