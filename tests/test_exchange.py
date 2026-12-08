"""FakeExchange: matching, idempotency, limits, faults and the epoch fence."""
import asyncio

import pytest

from tradecore.exchange import Fault, FakeExchange
from tradecore.types import Market, Order, Quote, Side, Status

BUY, SELL = Side.BUY, Side.SELL


class Clock:
    """Time moves only when a test moves it or something sleeps on it."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def exchange(clock):
    return FakeExchange([Market("A", "race")], clock, cash=1000.0, sleep=clock.sleep)


def order(key, side=BUY, price=0.50, size=10, expires_at=100.0, epoch=0, market="A"):
    return Order(key, market, side, price, size, expires_at, epoch)


def run(coroutine):
    return asyncio.run(coroutine)


def test_better_price_trades_first(exchange):
    exchange.seed("A", SELL, 0.42, 10)
    exchange.seed("A", SELL, 0.40, 10)
    ack = run(exchange.place(order("k", price=0.45, size=15)))
    assert ack.filled == 15
    assert ack.avg_price == pytest.approx((10 * 0.40 + 5 * 0.42) / 15)   # resting prices, not our limit


def test_older_order_trades_first_at_the_same_price(exchange):
    run(exchange.place(order("old", size=10)))
    run(exchange.place(order("new", size=10)))
    exchange.seed("A", SELL, 0.50, 12)
    assert run(exchange.lookup("old")).filled == 10
    assert run(exchange.lookup("new")).filled == 2


def test_seller_hits_the_highest_bid_first(exchange):
    exchange.seed("A", BUY, 0.50, 10)
    exchange.seed("A", BUY, 0.55, 10)
    assert run(exchange.place(order("k", SELL, price=0.50, size=10))).avg_price == pytest.approx(0.55)


def test_no_trade_when_prices_do_not_cross(exchange):
    exchange.seed("A", SELL, 0.51, 10)
    ack = run(exchange.place(order("k", price=0.50)))
    assert (ack.status, ack.filled, ack.reason) == (Status.OK, 0, "resting")


def test_partial_fill_rests_then_completes(exchange):
    exchange.seed("A", SELL, 0.50, 4)
    ack = run(exchange.place(order("k", size=10)))
    assert (ack.filled, ack.reason) == (4, "resting")
    assert run(exchange.quote("A")) == Quote(bid=0.50, ask=None, bid_size=6)
    exchange.seed("A", SELL, 0.45, 6)
    ack = run(exchange.lookup("k"))
    assert (ack.filled, ack.reason) == (10, "filled")


def test_cash_and_positions_follow_fills_in_both_directions(exchange):
    exchange.seed("A", SELL, 0.40, 10)
    exchange.seed("A", BUY, 0.30, 30)
    run(exchange.place(order("buy", BUY, 0.40, 10)))
    run(exchange.place(order("sell", SELL, 0.30, 30)))
    portfolio = run(exchange.portfolio())
    assert portfolio.positions == {"A": -20}
    assert portfolio.cash == pytest.approx(1000 - 10 * 0.40 + 30 * 0.30)


def test_our_orders_never_trade_with_each_other(exchange):
    run(exchange.place(order("bid", BUY, 0.50)))
    assert run(exchange.place(order("offer", SELL, 0.45))).filled == 0
    assert run(exchange.lookup("bid")).reason == "cancelled"


def test_order_expires_and_cannot_fill_afterwards(exchange, clock):
    run(exchange.place(order("k", expires_at=5.0)))
    clock.now = 5.0
    exchange.seed("A", SELL, 0.40, 10)
    ack = run(exchange.lookup("k"))
    assert (ack.filled, ack.reason) == (0, "expired")
    assert run(exchange.quote("A")).bid is None


def test_order_that_expires_on_the_way_is_rejected(exchange):
    exchange.latency = 3.0
    ack = run(exchange.place(order("k", expires_at=2.0)))
    assert (ack.status, ack.reason) == (Status.REJECTED, "expired")


def test_resend_with_the_same_key_creates_one_order(exchange):
    exchange.seed("A", SELL, 0.50, 100)
    first = run(exchange.place(order("k", size=10)))
    second = run(exchange.place(order("k", size=10)))
    assert first == second
    assert run(exchange.portfolio()).positions == {"A": 10}


def test_resend_is_answered_from_memory_even_if_the_same_order_would_be_refused_now(clock):
    """REJECTED would mean "certainly not live", and the original is live."""
    exchange = FakeExchange([Market("A", "race")], clock, write_limit=2, window=60.0)
    first = run(exchange.place(order("k", epoch=1)))
    run(exchange.place(order("newer", epoch=2)))        # k's epoch is stale now, and the write limit is used up
    assert run(exchange.place(order("k", epoch=1))) == first
    clock.now = 60.0
    assert run(exchange.place(order("k", epoch=1))) == first
    clock.now = 100.0
    ack = run(exchange.place(order("k", epoch=1)))
    assert (ack.status, ack.reason) == (Status.OK, "expired")


def test_cancel_is_idempotent_and_keeps_earlier_fills(exchange):
    exchange.seed("A", SELL, 0.50, 4)
    run(exchange.place(order("k", size=10)))
    for _ in range(2):
        ack = run(exchange.cancel("k"))
        assert (ack.status, ack.filled, ack.reason) == (Status.OK, 4, "cancelled")
    assert run(exchange.quote("A")).bid is None
    assert run(exchange.cancel("never sent")).status is Status.REJECTED


def test_write_rate_limit_is_a_sliding_window_over_orders_and_cancels(clock):
    exchange = FakeExchange([Market("A", "race")], clock, write_limit=2, window=60.0)
    assert run(exchange.place(order("k1"))).status is Status.OK
    clock.now = 30.0
    assert run(exchange.cancel("k1")).status is Status.OK
    ack = run(exchange.place(order("k2")))
    assert (ack.status, ack.reason) == (Status.REJECTED, "rate limit")
    clock.now = 60.0   # the first write has left the window, the second has not
    assert run(exchange.place(order("k2"))).status is Status.OK
    assert run(exchange.place(order("k3"))).status is Status.REJECTED


@pytest.mark.parametrize("fault, status, landed", [
    (Fault.REJECT, Status.REJECTED, False),
    (Fault.TIMEOUT_BEFORE, Status.UNKNOWN, False),
    (Fault.TIMEOUT_AFTER, Status.UNKNOWN, True),
])
def test_faults_on_place(exchange, fault, status, landed):
    exchange.seed("A", SELL, 0.50, 10)
    exchange.fail_next(fault)
    assert run(exchange.place(order("k"))).status is status
    assert (run(exchange.lookup("k")) is not None) == landed
    assert run(exchange.portfolio()).positions == ({"A": 10} if landed else {})
    assert run(exchange.place(order("next"))).status is Status.OK   # a fault hits one call only


@pytest.mark.parametrize("fault, status, state", [
    (Fault.REJECT, Status.REJECTED, "resting"),
    (Fault.TIMEOUT_BEFORE, Status.UNKNOWN, "resting"),
    (Fault.TIMEOUT_AFTER, Status.UNKNOWN, "cancelled"),
])
def test_faults_on_cancel(exchange, fault, status, state):
    run(exchange.place(order("k")))
    exchange.fail_next(fault, op="cancel")
    assert run(exchange.cancel("k")).status is status
    assert run(exchange.lookup("k")).reason == state


def test_epoch_fence_refuses_an_older_lease_holder(exchange):
    assert run(exchange.place(order("a", epoch=1))).status is Status.OK
    assert run(exchange.place(order("b", epoch=2))).status is Status.OK
    ack = run(exchange.place(order("c", epoch=1)))
    assert (ack.status, ack.reason) == (Status.REJECTED, "stale epoch")
    assert run(exchange.lookup("c")) is None
    assert run(exchange.place(order("d", epoch=2))).status is Status.OK


@pytest.mark.parametrize("bad", [{"price": 0.0}, {"price": 1.0}, {"size": 0}, {"market": "nope"}])
def test_malformed_orders_are_rejected(exchange, bad):
    assert run(exchange.place(order("k", **bad))).status is Status.REJECTED


def test_quote_adds_up_size_at_the_best_price_and_unseed_clears_it(exchange):
    for price, size in ((0.40, 5), (0.40, 7), (0.39, 50)):
        exchange.seed("A", BUY, price, size)
    exchange.seed("A", SELL, 0.60, 3)
    assert run(exchange.quote("A")) == Quote(0.40, 0.60, 12, 3)
    exchange.unseed("A")
    assert run(exchange.quote("A")) == Quote(None, None)
