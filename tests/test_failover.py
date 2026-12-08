"""Engine: kill switch, lease, failover, clean exit, and the risk caps in a run full of faults."""
import asyncio
import random

import pytest

from engine_world import BUY, MARKETS, Recorder, scenario
from tradecore.demo import race_risk
from tradecore.exchange import Fault
from tradecore.types import Order


# Kill switch

@scenario
async def test_kill_switch_cancels_everything_and_stays_on(w):
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.60)
    await w.step(a)
    assert len(await w.open_orders()) == 2
    w.killed = True
    assert await w.finish(a.step()) == "killed"
    assert await w.open_orders() == []
    w.killed = False
    sent = len(w.exchange.calls)
    assert await w.finish(a.step()) == "killed"
    assert len(w.exchange.calls) == sent


@scenario
async def test_kill_switch_catches_an_order_that_was_on_the_wire_and_drops_the_queue(w):
    a = w.node()
    w.fair = {"P1": 0.50, "Q1": 0.50}
    w.book("P1", 0.40, 0.60)
    w.book("Q1", 0.40, 0.60)
    w.exchange.latency = 3.0
    await w.step(a)
    on_the_wire = list(w.exchange.calls)
    assert len(on_the_wire) == 2            # two passive calls at a time; two more quotes are queued
    w.killed = True
    await w.finish(a.step())
    assert w.exchange.calls == on_the_wire + [f"cancel {key}" for key in on_the_wire]
    assert await w.open_orders() == []


@scenario
async def test_kill_switch_pulls_quotes_while_urgent_orders_are_stuck_and_drops_queued_ones(w):
    a = w.node()
    w.fair = {"S1": 0.50}
    w.book("S1", 0.40, 0.60)
    await w.step(a)
    assert len(await w.open_orders()) == 2
    w.fair = {"S1": 0.50, "P1": 0.50, "Q1": 0.50, "R1": 0.50, "S2": 0.50}
    for market in ("P1", "Q1", "R1", "S2"):
        w.book(market, None, 0.44)
    w.exchange.latency = 25.0
    await w.step(a)
    assert len(w.exchange.calls) == 2 + 3   # three snipes are stuck, the fourth is queued
    w.exchange.latency = 0.0
    w.killed = True
    stopping = asyncio.ensure_future(a.step())
    await w.clock.run_for(5.0)
    assert await w.open_orders() == [] and not stopping.done()
    await w.clock.run_for(25.0)
    assert await stopping == "killed"
    assert sum(":snipe:" in call for call in w.exchange.calls) == 3


@scenario
async def test_kill_switch_works_while_an_account_read_hangs(w):
    a = w.node(read_timeout=2.0)
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.60)
    await w.step(a)
    read = w.exchange.account

    async def hangs():
        await asyncio.Event().wait()
    w.exchange.account = hangs
    assert await w.finish(a.step(), 2.0) == "no state"
    w.exchange.account = read
    w.killed = True
    assert await w.finish(a.step(), 0.0) == "killed"
    assert await w.open_orders() == []


@scenario
async def test_kill_during_a_read_stops_that_step(w):
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.44)
    w.slow_account(1.0)
    step = asyncio.ensure_future(a.step())
    await w.clock.run_for(0.5)
    w.killed = True
    assert await w.finish(step) == "killed"
    assert w.exchange.calls == []


@scenario
async def test_kill_switch_stops_queued_orders_even_before_the_next_step(w):
    a = w.node()
    for race in "PQRS":
        w.fair[f"{race}1"] = 0.50
        w.book(f"{race}1", None, 0.44)
    w.exchange.latency = 1.0
    await w.step(a)
    w.killed = True
    await w.clock.run_for(5.0)
    assert len(w.exchange.calls) == 3       # the fourth was queued


@scenario
async def test_kill_switch_stops_the_standby_too(w):
    a, b = w.node("a"), w.node("b")
    await w.step(a)
    w.killed = True
    await w.finish(a.step())
    assert await w.finish(b.step()) == "killed"


# The lease

@scenario
async def test_no_orders_without_the_lease(w):
    a, b = w.node("a"), w.node("b")
    assert await w.step(a) == "active"
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.44)
    assert await w.step(b) == "standby"
    assert w.exchange.calls == []


@scenario
async def test_node_that_loses_the_lease_pulls_its_quotes(w):
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.60)
    await w.step(a)
    assert len(await w.open_orders()) == 2
    w.store.down = True
    await w.clock.run_for(8.5)              # past ttl - margin: we stop although nobody else can have it yet
    assert await w.step(a) == "standby"
    assert await w.open_orders() == []


@scenario
async def test_queued_order_is_dropped_when_the_lease_runs_out_before_it_is_sent(w):
    a = w.node()
    w.fair = {"P1": 0.50, "Q1": 0.50}
    w.book("P1", 0.40, 0.60)
    w.book("Q1", 0.40, 0.60)
    w.exchange.latency = 9.0                # two quotes wait behind the first two, longer than the lease lasts
    await w.step(a, seconds=10.0)
    assert len(w.exchange.calls) == 2
    assert a.outcomes["dropped: no longer valid"] == 2


@scenario
async def test_queued_order_of_an_earlier_lease_is_dropped_after_the_node_takes_it_again(w):
    a = w.node()
    w.fair = {"P1": 0.50, "Q1": 0.50}
    w.book("P1", 0.40, 0.60)
    w.book("Q1", 0.40, 0.60)
    w.exchange.latency = 12.0
    await w.step(a, seconds=11.0)
    assert await w.step(a, seconds=2.0) == "active"         # same node, epoch 2; the queue frees up at 12 s
    assert len(w.exchange.calls) == 2
    assert a.outcomes["dropped: no longer valid"] == 2


@scenario
async def test_node_whose_lease_ran_out_during_a_read_leaves_the_new_holder_alone(w):
    a, b = w.node("a", read_timeout=20.0), w.node("b")
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.60)
    read = w.exchange.account

    async def slow():
        await w.clock.sleep(12.0)
        return await read()
    w.exchange.account = slow
    step = asyncio.ensure_future(a.step())
    await w.clock.run_for(10.5)
    w.exchange.account = read
    assert await w.step(b) == "active"
    quotes = await w.open_orders()
    assert len(quotes) == 2
    assert await w.finish(step, 2.0) == "standby"
    assert await w.open_orders() == quotes


@scenario
async def test_orders_of_a_newer_epoch_are_never_cancelled(w):
    """Too much clock skew can leave two nodes believing they hold the lease."""
    a = w.node()
    await w.exchange.place(Order("newer", "P1", BUY, 0.48, 10, 100.0, epoch=5))
    assert await w.step(a) == "active"
    assert [order.key for order in await w.open_orders()] == ["newer"]


# Failover

@scenario
async def test_standby_takes_over_and_the_late_order_of_the_old_node_is_refused(w):
    a, b = w.node("a", per_race=60.0), w.node("b", per_race=60.0)
    w.fair = {"P1": 0.50, "Q1": 0.50}
    w.book("Q1", 0.40, 0.60)
    await w.step(a)                         # two quotes rest in Q1
    w.book("P1", None, 0.44, size=1000)
    w.exchange.latency = 15.0
    await w.step(a)                         # node a buys P1, then hangs; the order lands at 15 s
    late = w.exchange.calls[-1]
    w.exchange.latency = 0.0

    await w.clock.run_for(9.0)
    assert await w.step(b) == "standby"
    await w.clock.run_for(1.0)
    assert await w.step(b) == "active"
    assert await w.positions() == {"P1": 100}
    assert await w.open_orders() == []      # the old node's quotes are gone
    await w.step(b)
    quotes = await w.open_orders()
    assert [order.epoch for order in quotes] == [2, 2]

    await w.clock.run_for(6.0)
    assert w.exchange.replies[late].reason == "stale epoch"
    assert await w.positions() == {"P1": 100}                           # 100 shares, not 200
    assert await w.step(a) == "standby"
    assert await w.open_orders() == quotes                              # it leaves the new node's quotes alone


@scenario
async def test_new_node_learns_costs_from_the_exchange(w):
    """Node b never saw node a's fill. It must still count that loss against the same limit."""
    a, b = w.node("a", per_race=60.0), w.node("b", per_race=60.0)
    w.fair = {"P1": 0.50}
    w.book("P1", None, 0.44, size=1000)
    await w.step(a)
    await w.finish(a.close())
    assert await w.step(b) == "active"
    assert b.outcomes["refused: race limit"] == 1
    assert await w.positions() == {"P1": 100}


@scenario
async def test_clean_exit_pulls_quotes_and_hands_over_at_once(w):
    a, b = w.node("a"), w.node("b")
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.60)
    await w.step(a)
    await w.finish(a.close(), 0.0)
    assert await w.open_orders() == []
    assert await w.step(b) == "active"


@scenario
async def test_clean_exit_sends_queued_urgent_orders(w):
    a = w.node()
    for race in "PQRS":
        w.fair[f"{race}1"] = 0.50
        w.book(f"{race}1", None, 0.44)
    w.exchange.latency = 1.0
    await w.step(a)
    assert len(w.exchange.calls) == 3       # the fourth is queued
    assert await w.finish(a.close()) is True
    assert len(await w.positions()) == 4


@scenario
async def test_exit_retries_the_pull_and_says_if_the_book_is_not_clean(w):
    a, b = w.node("a"), w.node("b")
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.60)
    await w.step(a)
    w.exchange.down = True
    closing = asyncio.ensure_future(a.close())
    await w.clock.run_for(0.5)
    w.exchange.down = False
    assert await w.finish(closing) is True
    assert await w.open_orders() == []

    await w.step(b)
    w.exchange.down = True
    assert await w.finish(b.close()) is False


@scenario
async def test_closed_node_does_not_take_the_lease_back(w):
    a, b = w.node("a"), w.node("b")
    await w.step(a)
    await w.finish(a.close())
    await w.clock.run_for(11.0)
    assert await w.step(a) == "closed"
    assert await w.step(b) == "active"


# Risk caps under fire

class Audited(Recorder):
    """Checks the true worst case after every order and every fill, straight from the exchange's own books."""
    per_race = 80.0
    total = 200.0
    peak_race = peak_total = 0.0

    def _match(self, taker):
        super()._match(taker)
        resting = [Order(e.order.key, e.order.market, e.order.side, e.order.price, e.remaining, 0.0)
                   for book in self._books.values() for e in book if e.ours]
        risk = race_risk(_Snapshot(self._positions, self._cost, resting), MARKETS).values()
        self.peak_race = max(self.peak_race, *risk)
        self.peak_total = max(self.peak_total, sum(max(r, 0.0) for r in risk))


class _Snapshot:
    def __init__(self, positions, cost, open_orders):
        self.portfolio = self
        self.positions, self.cost, self.open_orders = positions, cost, open_orders


@pytest.mark.parametrize("seed", range(8))
def test_risk_caps_hold_at_every_moment_of_a_faulty_run(seed):
    @scenario
    async def check(w):
        rng = random.Random(seed)
        w.exchange = Audited(w.clock)
        a = w.node(per_race=Audited.per_race, total=Audited.total, max_pair_breaks=1000)
        for market in MARKETS:
            w.fair[market.id] = 0.50
        for _ in range(80):
            market = rng.choice(MARKETS).id
            w.fair[market] = round(min(max(w.fair[market] + rng.uniform(-0.1, 0.1), 0.1), 0.9), 2)
            middle = round(w.fair[market] + rng.uniform(-0.1, 0.1), 2)
            w.book(market, round(max(middle - 0.04, 0.01), 2), round(min(middle + 0.04, 0.99), 2), rng.randint(5, 80))
            w.exchange.latency = rng.choice((0.0, 0.3, 2.5))
            if rng.random() < 0.3:
                w.exchange.fail_next(rng.choice(list(Fault)), rng.choice(("place", "cancel")))
            assert await w.step(a, seconds=rng.choice((0.2, 1.0, 3.0))) == "active"
        # Close to the limits, or the run proved nothing.
        assert 0.9 * Audited.per_race < w.exchange.peak_race <= Audited.per_race + 1e-6
        assert 0.8 * Audited.total < w.exchange.peak_total <= Audited.total + 1e-6
        assert len(w.exchange.calls) > 50
        orders = [call for call in w.exchange.calls if not call.startswith("cancel")]
        assert len(orders) == len(set(orders))          # no order was ever sent twice
        assert await w.finish(a.close(), 25.0) is True
        assert await w.open_orders() == []
    check()
