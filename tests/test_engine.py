"""Engine: failing closed, order of work, quoting, pairs and unknown outcomes. See test_failover.py for the rest."""
import asyncio
import math

import pytest

from engine_world import BUY, SELL, scenario
from tradecore.exchange import Fault
from tradecore.types import Ack, Status


# Failing closed

@scenario
async def test_no_orders_until_the_account_has_loaded(w):
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.44)
    w.exchange.down = True
    assert await w.step(a) == "no state"
    assert w.exchange.calls == []
    assert a.errors == {"account: ConnectionError('no answer')": 1}
    w.exchange.down = False
    assert await w.step(a) == "active"
    assert await w.positions() == {"P1": 100}


@pytest.mark.parametrize("fair", [{}, {"P1": math.nan}, {"P1": 0.0}])
def test_no_orders_without_a_usable_fair_value(fair):
    @scenario
    async def check(w):
        w.fair = fair
        w.book("P1", 0.40, 0.44)
        await w.step(w.node())
        assert w.exchange.calls == []
    check()


@pytest.mark.parametrize("broken", [lambda: 1 / 0, lambda: None])
def test_failing_fair_value_source_pulls_our_quotes_and_is_recorded(broken):
    @scenario
    async def check(w):
        a = w.node()
        w.fair = {"P1": 0.50}
        w.book("P1", 0.40, 0.60)
        await w.step(a)
        assert len(await w.open_orders()) == 2
        a._fair = broken
        assert await w.step(a) == "active"
        assert await w.open_orders() == []
        assert [error.split(":")[0] for error in a.errors] == ["fair"]
    check()


@scenario
async def test_no_orders_on_an_empty_book(w):
    w.fair = {"P1": 0.50}
    await w.step(w.node())
    assert w.exchange.calls == []


@pytest.mark.parametrize("read_timeout, traded", [
    (2.0, ["Q1"]),      # the slow market is left out, the other one trades
    (9.0, []),          # waiting longer than max_quote_age makes every quote too old
])
def test_slow_or_failed_quote_read_leaves_out_only_its_own_market(read_timeout, traded):
    @scenario
    async def check(w):
        a = w.node(max_quote_age=5.0, read_timeout=read_timeout)
        for market in ("P1", "Q1", "R1"):
            w.fair[market] = 0.50
            w.book(market, None, 0.44)
        read = w.exchange.quote

        async def quote(market):
            if market == "R1":
                raise ConnectionError
            if market == "P1":
                await w.clock.sleep(6.0)
            return await read(market)
        w.exchange.quote = quote
        assert await w.finish(a.step(), 7.0) == "active"
        assert sorted(await w.positions()) == traded
    check()


@scenario
async def test_our_own_quote_is_not_somebody_to_trade_with(w):
    """Fair value drops below our resting bid. With no other buyer there, the bid is pulled, not hit."""
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", 0.30, 0.60)
    await w.step(a)
    w.fair = {"P1": 0.40}
    await w.step(a)
    assert not any("snipe" in call for call in w.exchange.calls)
    assert all(order.side is SELL for order in await w.open_orders())


@scenario
async def test_order_whose_edge_is_gone_by_the_time_it_could_leave_is_dropped(w):
    a = w.node()
    w.fair = {"P1": 0.50, "Q1": 0.50}
    w.book("P1", 0.40, 0.60)
    w.book("Q1", 0.40, 0.60)
    w.exchange.latency = 3.0
    await w.step(a)                         # the P1 quotes leave, the Q1 quotes wait
    w.fair = {"P1": 0.50, "Q1": 0.30}
    await w.clock.run_for(7.0)
    assert [(order.market, order.side) for order in await w.open_orders()] == [("P1", BUY), ("P1", SELL), ("Q1", SELL)]
    assert a.outcomes["dropped: no longer valid"] == 1


# Order of work

@scenario
async def test_step_sends_snipes_then_pairs_then_cancels_then_makers(w):
    a = w.node()
    w.fair = {"R1": 0.50}
    w.book("R1", 0.40, 0.60)
    await w.step(a)                         # rests a bid at 0.48 and an ask at 0.52
    w.exchange.calls.clear()

    w.fair = {"S1": 0.50, "R1": 0.485, "P1": 0.50}      # the R1 bid has lost its edge
    w.book("S1", 0.40, 0.60)                # a quiet book to quote in
    w.book("Q1", 0.55, 0.65)                # the two bids add up to 1.05
    w.book("Q2", 0.50, 0.60)
    w.book("P1", 0.40, 0.44)                # an ask 6 cents below fair value
    await w.step(a)
    kinds = ["cancel" if call.startswith("cancel") else call.split(":")[1] for call in w.exchange.calls]
    assert kinds == ["snipe", "pair", "pair", "cancel", "make", "make"]


@scenario
async def test_slow_exchange_does_not_delay_a_step(w):
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.44)
    w.exchange.latency = 60.0
    assert await a.step() == "active"       # returns with the simulated clock standing still
    assert a.sender.in_flight("P1")


@scenario
async def test_one_decision_per_race_and_step(w):
    """P1's bid is worth a snipe and is also half of a pair. Only one strategy may count on it."""
    a = w.node()
    w.fair = {"P1": 0.50, "P2": 0.50}
    w.book("P1", 0.60, 0.70)
    w.book("P2", 0.50, 0.60)
    await w.step(a)
    assert await w.positions() == {"P1": -100}


@scenario
async def test_overlapping_steps_do_not_spend_the_same_limit_twice(w):
    a = w.node(per_race=50.0)
    w.fair = {"P1": 0.50}
    w.book("P1", None, 0.44, size=1000)
    w.slow_account(1.0)
    await w.finish(asyncio.gather(a.step(), a.step(), a.step()))
    assert await w.positions() == {"P1": 100}


# Our own quotes

@scenario
async def test_one_quote_per_side_and_a_filled_one_is_replaced(w):
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.60)
    for _ in range(3):
        await w.step(a)
    assert [(order.side, order.price) for order in await w.open_orders()] == [(BUY, 0.48), (SELL, 0.52)]
    w.exchange.seed("P1", BUY, 0.52, 50)    # somebody lifts our ask
    assert [order.side for order in await w.open_orders()] == [BUY]
    await w.step(a)
    assert [(order.side, order.price) for order in await w.open_orders()] == [(BUY, 0.48), (SELL, 0.52)]


@scenario
async def test_no_new_quote_in_a_market_until_its_stale_one_is_gone(w):
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", 0.40, 0.60)
    await w.step(a)
    w.exchange.seed("P1", BUY, 0.52, 50)
    w.fair = {"P1": 0.45}                   # only the bid at 0.48 is left, and it is stale now
    await w.step(a)
    assert await w.open_orders() == []
    await w.step(a)
    assert [order.price for order in await w.open_orders()] == [0.43, 0.47]


# Pairs

async def broken_pair(w, a):
    w.book("P1", 0.55, 0.65)
    w.book("P2", 0.50, 0.60)
    w.exchange.fail_next(Fault.REJECT)
    await w.step(a)


@scenario
async def test_one_legged_pairs_trip_the_breaker(w):
    a = w.node(max_pair_breaks=2)
    await broken_pair(w, a)
    await broken_pair(w, a)
    assert a.breaker.tripped
    sent = len(w.exchange.calls)
    await w.step(a)
    assert len(w.exchange.calls) == sent


@scenario
async def test_pair_is_sent_only_if_both_legs_pass_the_risk_check(w):
    a = w.node(per_race=40.0)               # one leg alone could lose 45 or 50
    w.book("P1", 0.55, 0.65)
    w.book("P2", 0.50, 0.60)
    await w.step(a)
    assert w.exchange.calls == []
    assert a.outcomes["refused: race limit"] == 1


@scenario
async def test_taker_that_misses_does_not_stay_on_the_book(w):
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", None, 0.44)
    w.exchange.latency = 1.0
    await w.step(a)
    w.exchange.unseed("P1")                 # somebody else was faster
    await w.clock.run_for(3.0)
    assert await w.open_orders() == []
    assert await w.positions() == {}


@scenario
async def test_unfinished_pairs_count_as_possible_breaks(w):
    """Four races offer a pair and every second leg fails. With one break allowed, only one pair may go out."""
    a = w.node(max_pair_breaks=1)
    for race in "PQRS":
        w.book(f"{race}1", 0.55, 0.65)
        w.book(f"{race}2", 0.50, 0.60)
    place = w.exchange.place

    async def second_leg_fails(order):
        if order.market.endswith("2"):
            return Ack(order.key, Status.REJECTED, reason="refused")
        return await place(order)
    w.exchange.place = second_leg_fails
    await w.step(a)
    await w.step(a)
    assert a.breaker.breaks == 1
    assert await w.positions() == {"P1": -100}


@scenario
async def test_pair_leg_that_cannot_be_cancelled_counts_as_a_break(w):
    """Both legs miss. One cancel keeps failing, so that leg may still fill alone."""
    a = w.node()
    w.book("P1", 0.55, 0.65)
    w.book("P2", 0.50, 0.60)
    w.exchange.latency = 0.5
    await w.step(a)
    w.exchange.unseed("P1")
    w.exchange.unseed("P2")
    cancel = w.exchange.cancel

    async def p1_fails(key):
        return Ack(key, Status.REJECTED) if ":P1:" in key else await cancel(key)
    w.exchange.cancel = p1_fails
    await w.clock.run_for(10.0)
    assert a.breaker.breaks == 1


# Unknown outcomes

@pytest.mark.parametrize("fault, bought", [(Fault.TIMEOUT_AFTER, 100), (Fault.TIMEOUT_BEFORE, 0)])
def test_unknown_outcome_blocks_its_race_until_it_is_settled(fault, bought):
    @scenario
    async def check(w):
        a = w.node(settle_after=5.0)
        w.fair = {"P1": 0.50, "Q1": 0.50}
        w.book("P1", None, 0.44, size=1000)
        lookup = w.exchange.lookup

        async def no_answer(key):
            raise ConnectionError
        w.exchange.lookup = no_answer
        w.exchange.fail_next(fault)
        await w.step(a, seconds=1.0)
        assert await w.positions() == ({"P1": bought} if bought else {})

        w.book("Q1", None, 0.44)            # another race trades on
        await w.step(a, seconds=6.0)
        assert [call.split(":")[2] for call in w.exchange.calls] == ["P1", "Q1"]

        w.exchange.lookup = lookup
        await w.clock.run_for(1.0)
        assert not a.sender.in_flight("P1")
        await w.step(a)
        assert (await w.positions())["P1"] == bought + 100
    check()


@scenario
async def test_order_that_settles_while_the_account_is_read_still_blocks_its_race(w):
    """The account was read before the fill and the order settled after it, so neither one shows it."""
    a = w.node()
    w.fair = {"P1": 0.50}
    w.book("P1", None, 0.44, size=1000)
    w.exchange.latency = 1.0
    await w.step(a)
    w.slow_account(1.5)
    await w.finish(a.step(), 2.0)
    assert len(w.exchange.calls) == 1
