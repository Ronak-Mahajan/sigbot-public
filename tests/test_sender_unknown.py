"""OrderSender: what happens when the reply to an order is lost."""
import asyncio

import pytest

from sender_world import URGENT, World, order, scenario
from tradecore.exchange import Fault
from tradecore.types import Side, Status


@scenario
async def test_unknown_that_landed_is_found_and_not_duplicated():
    world = World()
    world.fake.seed("A", Side.SELL, 0.50, 100)
    world.fake.fail_next(Fault.TIMEOUT_AFTER)
    world.sender.submit(order("k"), URGENT)
    await world.sender.drain()
    assert (world.acks["k"].status, world.acks["k"].filled) == (Status.OK, 10)
    assert world.calls == ["k"]
    assert (await world.fake.portfolio()).positions == {"A": 10}


@scenario
async def test_unknown_that_never_landed_is_released_only_after_the_settle_time():
    world = World(settle_after=2.0, retry_every=0.5)
    world.fake.fail_next(Fault.TIMEOUT_BEFORE)
    world.sender.submit(order("k"), URGENT)
    while world.lookups < 2:
        await asyncio.sleep(0)
    assert world.now < 2.0 and world.sender.in_flight("A")      # "no such order" is not believed yet
    await world.sender.drain()
    assert world.now == 2.0
    assert (world.acks["k"].status, world.acks["k"].reason) == (Status.REJECTED, "never landed")
    assert world.calls == ["k"] and not world.sender.in_flight("A")


@scenario
async def test_request_that_lands_after_the_first_lookup_is_still_found():
    world = World()
    world.fake.fail_next(Fault.TIMEOUT_BEFORE)
    world.sender.submit(order("k"), URGENT)
    while world.lookups < 1:
        await asyncio.sleep(0)
    await world.fake.place(order("k"))      # the delayed request arrives
    await world.sender.drain()
    assert world.acks["k"].status is Status.OK


@scenario
async def test_slow_lookup_is_judged_by_when_it_was_asked():
    """The question left before the settle time, so "no such order" may be older than the request's arrival."""
    world = World(settle_after=2.0)
    real_lookup = world.lookup

    async def slow_lookup(key):
        world.lookup = real_lookup
        answer = await real_lookup(key)
        world.now += 3.0
        await world.fake.place(order("k"))      # the delayed request arrives while the answer is on its way
        return answer

    world.lookup = slow_lookup
    world.fake.fail_next(Fault.TIMEOUT_BEFORE)
    world.sender.submit(order("k"), URGENT)
    await world.sender.drain()
    assert world.acks["k"].status is Status.OK


@scenario
async def test_unknown_blocks_its_own_market_only():
    world = World()
    world.fake.fail_next(Fault.TIMEOUT_BEFORE)
    world.sender.submit(order("k"), URGENT)
    while world.lookups < 1:
        await asyncio.sleep(0)
    world.sender.submit(order("same", "A"), URGENT)
    world.sender.submit(order("other", "B"), URGENT)
    await world.sender.drain()
    assert world.acks["same"].reason == "dropped: market has an unknown order"
    assert world.acks["other"].status is Status.OK
    assert world.calls == ["k", "other"]


@scenario
async def test_exception_from_the_exchange_counts_as_unknown():
    world = World()
    real_place, real_lookup = world.place, world.lookup

    async def place_then_lose_the_connection(sent):
        await real_place(sent)
        raise ConnectionError

    async def lookup_fails_once(key):
        world.lookup = real_lookup
        raise ConnectionError

    world.place, world.lookup = place_then_lose_the_connection, lookup_fails_once
    world.sender.submit(order("k"), URGENT)
    await world.sender.drain()
    assert world.acks["k"].status is Status.OK and world.calls == ["k"]


def raises(error):
    def call(*args):
        raise error
    return call


async def cancelled(*args):
    raise asyncio.CancelledError


async def returns_nothing(*args):
    return None


@pytest.mark.parametrize("broken", [raises(ConnectionError()), cancelled, returns_nothing])
def test_misbehaving_client_means_unknown_and_never_costs_a_slot(broken):
    """Raises before there is anything to await, raises CancelledError, or returns something that is not an Ack."""
    async def body():
        world = World()
        real_place, world.place = world.place, broken
        for i in range(3):
            world.sender.submit(order(f"k{i}", "ABC"[i]), URGENT)
        await world.sender.drain()
        assert [world.acks[f"k{i}"].reason for i in range(3)] == ["never landed"] * 3
        world.place = real_place
        world.sender.submit(order("good", "D"), URGENT)
        await world.sender.drain()
        assert world.acks["good"].status is Status.OK
    asyncio.run(asyncio.wait_for(body(), timeout=1.0))
