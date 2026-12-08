"""Tests for the lease. Time is a number the tests move by hand."""
from __future__ import annotations

import asyncio
import itertools
import random

import pytest

from tradecore.exchange import FakeExchange
from tradecore.lease import Lease, LeaseKeeper, LeaseStore, StoreUnavailable
from tradecore.types import Market, Order, Side, Status

TTL, MARGIN = 10.0, 3.0


class World:
    """Real time, which each node sees through its own, possibly wrong, clock."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.offset: dict[str, float] = {}

    def clock(self, node: str):
        return lambda: self.now + self.offset.get(node, 0.0)


class FlakyStore(LeaseStore):
    """A store that can be down, or apply a write and then lose the reply."""

    def __init__(self) -> None:
        super().__init__()
        self.down = False
        self.lose_reply = False
        self.on_call = lambda: None   # lets a test make time pass inside a store call

    def read(self) -> Lease:
        self.on_call()
        if self.down:
            raise StoreUnavailable
        return super().read()

    def compare_and_swap(self, expected: Lease, new: Lease) -> bool:
        self.on_call()
        if self.down:
            raise StoreUnavailable
        swapped = super().compare_and_swap(expected, new)
        if self.lose_reply:
            raise StoreUnavailable
        return swapped


class Gate:
    """Sends a new order with a given epoch to the fake exchange and says whether it was accepted."""

    def __init__(self) -> None:
        self.exchange = FakeExchange([Market("A", "race")], lambda: 0.0)
        self.keys = map(str, itertools.count())

    def accepts(self, epoch: int) -> bool:
        order = Order(next(self.keys), "A", Side.BUY, 0.50, 1, 1.0, epoch)
        return asyncio.run(self.exchange.place(order)).status is Status.OK


@pytest.fixture
def world() -> World:
    return World()


@pytest.fixture
def store() -> FlakyStore:
    return FlakyStore()


def keeper(world: World, store: LeaseStore, node: str) -> LeaseKeeper:
    return LeaseKeeper(store, node, world.clock(node), TTL, MARGIN)


@pytest.fixture
def a(world, store) -> LeaseKeeper:
    return keeper(world, store, "a")


@pytest.fixture
def b(world, store) -> LeaseKeeper:
    return keeper(world, store, "b")


# --- one holder at a time ---------------------------------------------------------------------------------------------

def run_random_schedule(seed: int, clock_error: float) -> tuple[int, list[tuple[int, str]]]:
    """Three nodes under random ticks, pauses, releases, outages, lost replies, slow calls and clock steps.

    Every clock stays within `clock_error` of real time. Returns the number of moments when two nodes could trade, and
    the (epoch, node) pairs that could trade, in the order they first appeared.
    """
    rng = random.Random(seed)
    world, store = World(), FlakyStore()

    def slow_call() -> None:
        world.now += rng.choice([0, 0, 0.1, 1.0])

    store.on_call = slow_call
    nodes = {name: keeper(world, store, name) for name in "abc"}
    paused_until = dict.fromkeys(nodes, 0.0)
    outage_until = 0.0
    overlaps = 0
    tenures: list[tuple[int, str]] = []

    for _ in range(300):
        world.now += rng.uniform(0, 1.0)
        if rng.random() < 0.02:
            outage_until = world.now + rng.uniform(0, 2 * TTL)
        store.down = world.now < outage_until
        store.lose_reply = rng.random() < 0.05

        name = rng.choice(list(nodes))
        if rng.random() < 0.1:   # extremes are the interesting case, so draw them often
            world.offset[name] = rng.choice([-clock_error, clock_error, rng.uniform(-clock_error, clock_error)])
        if rng.random() < 0.03:
            paused_until[name] = world.now + rng.uniform(0, 3 * TTL)
        if world.now >= paused_until[name]:
            if rng.random() < 0.02:
                nodes[name].release()
            else:
                nodes[name].tick()

        # Paused nodes are checked too, because they could wake at any moment.
        trading = [n for n, k in nodes.items() if k.may_trade()]
        overlaps += len(trading) > 1
        for n in trading:
            if (nodes[n].epoch, n) not in tenures:
                tenures.append((nodes[n].epoch, n))
    return overlaps, tenures


def test_one_holder_under_random_schedules():
    handovers = 0
    for seed in range(200):
        overlaps, tenures = run_random_schedule(seed, clock_error=0.49 * MARGIN)
        assert overlaps == 0, f"two nodes could trade at once, seed {seed}"
        epochs = [epoch for epoch, _ in tenures]
        assert all(x < y for x, y in zip(epochs, epochs[1:])), f"epoch did not strictly increase, seed {seed}"
        handovers += sum(x[1] != y[1] for x, y in zip(tenures, tenures[1:]))
    assert handovers > 200   # the schedules really do move the lease around


def test_random_schedules_find_overlaps_when_skew_exceeds_margin():
    """Shows the check above can fail: the same schedules with worse clocks do break exclusivity."""
    assert any(run_random_schedule(seed, clock_error=MARGIN)[0] for seed in range(50))


@pytest.mark.parametrize("skew, both_trade", [(MARGIN - 0.5, False), (MARGIN + 0.5, True)])
def test_margin_must_exceed_the_skew_between_two_clocks(world, store, a, b, skew, both_trade):
    """With too much skew the lease alone fails. Once the new holder has sent an order, the fence stops the old one."""
    world.offset = {"a": -skew / 2, "b": +skew / 2}
    a.tick()
    # The first moment b's fast clock shows the lease as expired.
    world.now = store.read().expires_at - skew / 2
    assert b.tick()
    assert a.may_trade() is both_trade

    exchange = Gate()
    assert exchange.accepts(b.epoch)
    assert not exchange.accepts(a.epoch)


def test_only_one_of_two_racing_writers_wins():
    store = LeaseStore()
    seen_by_both = store.read()
    assert store.compare_and_swap(seen_by_both, Lease("a", 1, 10.0))
    assert not store.compare_and_swap(seen_by_both, Lease("b", 1, 10.0))
    assert store.read().holder == "a"


# --- epochs -----------------------------------------------------------------------------------------------------------

def test_renewal_keeps_the_epoch_and_takeover_raises_it(world, a, b):
    a.tick()
    world.now += TTL / 2
    a.tick()
    assert a.epoch == 1
    assert not b.tick()
    world.now += TTL
    assert b.tick()
    assert b.epoch == 2


def test_retaking_our_own_lapsed_lease_raises_the_epoch(world, a):
    a.tick()
    world.now += TTL
    assert a.tick()
    assert a.epoch == 2


def test_two_processes_with_the_same_name_do_not_share_a_lease(world, store, a):
    twin = keeper(world, store, "a")
    a.tick()
    world.now += TTL
    assert twin.tick()       # the same holder name, but a new epoch
    assert not a.tick()


@pytest.mark.parametrize("bad", [Lease("b", 5, 99.0), Lease("a", 4, 99.0), Lease(None, 4, 99.0)])
def test_store_refuses_a_reused_or_lower_epoch(bad):
    store = LeaseStore()
    held = Lease("a", 5, 10.0)
    store.compare_and_swap(store.read(), held)
    with pytest.raises(ValueError):
        store.compare_and_swap(held, bad)
    assert store.read() == held


# --- release and handback ---------------------------------------------------------------------------------------------

def test_release_hands_over_at_once_and_handback_works(world, a, b):
    a.tick()
    assert a.release()
    assert not a.may_trade()
    assert not a.tick()      # stands back, so it cannot win its own lease straight back
    assert b.tick()          # no wait for the expiry
    world.now += TTL / 2
    b.tick()
    world.now += TTL / 2
    assert b.release()
    assert a.tick()
    assert (a.epoch, b.epoch) == (3, 0)


def test_released_lease_is_retaken_if_nobody_else_wants_it(world, a):
    a.tick()
    a.release()
    world.now += TTL
    assert a.tick()


def test_late_release_does_not_free_the_new_holders_lease(world, store, a, b):
    a.tick()
    world.now += TTL
    b.tick()
    assert not a.release()
    assert store.read().holder == "b"


def test_release_during_an_outage_stops_us_and_makes_the_standby_wait(world, store, a, b):
    a.tick()
    store.down = True
    assert not a.release()
    assert not a.may_trade()
    store.down = False
    assert not b.tick()
    world.now += TTL
    assert b.tick()


# --- store trouble ----------------------------------------------------------------------------------------------------

def test_node_cut_off_from_the_store_stops_before_the_lease_expires(world, store, a, b):
    a.tick()
    expires_at = store.read().expires_at
    store.down = True
    world.now = expires_at - MARGIN - 0.1
    assert a.tick()          # a short outage does not stop trading
    world.now = expires_at - MARGIN
    assert not a.tick()
    store.down = False
    assert not b.tick()      # and the standby is still locked out at that moment


def test_lost_reply_to_a_takeover_never_counts_as_holding(world, store, a, b):
    store.lose_reply = True
    assert not a.tick()      # the store says "a", but a was never told
    store.lose_reply = False
    assert not a.tick()
    assert not b.tick()
    world.now += TTL
    assert a.tick()
    assert a.epoch == 2


def test_lost_renewal_after_a_clock_step_back_does_not_shorten_the_lease(world, store, a):
    a.tick()
    expires_at = store.read().expires_at
    world.offset["a"] = -1.0
    store.lose_reply = True
    a.tick()
    assert store.read().expires_at == expires_at


def test_slow_store_call_uses_up_the_lease(world, store, a):
    def slow_call() -> None:
        world.now += TTL / 2

    store.on_call = slow_call
    assert not a.tick()      # granted, but it ran out while we waited for the answer


# --- paused node ------------------------------------------------------------------------------------------------------

def test_paused_node_with_a_stale_clock_stops_once_it_ticks(world, a, b):
    """A suspended VM can wake with its clock where it left off, so the local check alone is fooled."""
    a.tick()
    world.now += 2 * TTL
    world.offset["a"] = -2 * TTL
    b.tick()
    assert a.may_trade()     # wrong, and nothing inside the node can tell
    assert not a.tick()
    assert a.epoch == 0


def test_fence_rejects_a_late_order_only_after_seeing_the_new_epoch(world, a, b):
    """The node pauses after the check and before the send. The lease cannot help here."""
    exchange = Gate()
    a.tick()
    assert a.may_trade()
    late_order_epoch = a.epoch
    world.now += TTL         # paused here
    assert b.tick()

    assert exchange.accepts(late_order_epoch)       # the open window: b has sent nothing yet
    assert exchange.accepts(b.epoch)
    assert not exchange.accepts(late_order_epoch)   # closed from b's first order on


@pytest.mark.parametrize("margin", [0.0, TTL])
def test_margin_must_lie_between_zero_and_ttl(store, margin):
    with pytest.raises(ValueError):
        LeaseKeeper(store, "a", lambda: 0.0, TTL, margin)
