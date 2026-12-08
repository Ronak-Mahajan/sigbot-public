"""OrderSender: priorities, isolation from slow calls, drops, cancels and shutdown. See test_sender_unknown.py too."""
import asyncio

import pytest

from sender_world import MAKER, URGENT, World, let_run, order, scenario
from tradecore.exchange import Fault
from tradecore.types import Status


@scenario
async def test_urgent_then_cancel_then_maker():
    world = World()
    await world.fake.place(order("resting"))
    world.sender.submit(order("maker"), MAKER)
    world.sender.cancel("resting")
    world.sender.submit(order("urgent"), URGENT)
    await world.sender.drain()
    assert world.calls == ["urgent", "cancel resting", "maker"]


@scenario
async def test_urgent_overtakes_queued_makers():
    world = World()
    gate = world.hold("m1")
    for key in ("m1", "m2", "m3"):
        world.sender.submit(order(key), MAKER)
    await let_run()
    assert world.calls == ["m1"]           # m2 and m3 are still queued
    world.sender.submit(order("urgent"), URGENT)
    await let_run()
    gate.set()
    await world.sender.drain()
    assert world.calls == ["m1", "urgent", "m2", "m3"]


@pytest.mark.parametrize("workers", [3, 5])
def test_stuck_makers_cannot_delay_urgent_orders_or_cancels(workers):
    async def body():
        world = World(workers=workers)
        await world.fake.place(order("resting"))
        keys = [f"m{i}" for i in range(workers)]
        for key in keys:
            world.hold(key)
            world.sender.submit(order(key), MAKER)
        await let_run()
        assert len(world.calls) == workers - 2      # all slots makers may use are stuck
        world.sender.submit(order("urgent", "B"), URGENT)
        world.sender.cancel("resting")
        await let_run()
        assert world.acks["urgent"].status is Status.OK
        assert world.cancel_acks["resting"].status is Status.OK
        assert not any(key in world.acks for key in keys)
        for gate in world.gates.values():
            gate.set()
        await world.sender.drain()
    asyncio.run(asyncio.wait_for(body(), timeout=1.0))


@pytest.mark.parametrize("stuck", [["u", "u", "u"], ["m", "u", "u"], ["u", "m", "m"]])
def test_stuck_orders_cannot_delay_a_cancel(stuck):
    async def body():
        world = World()
        await world.fake.place(order("resting"))
        for i, kind in enumerate(stuck):
            world.hold(f"{kind}{i}")
            world.sender.submit(order(f"{kind}{i}"), URGENT if kind == "u" else MAKER)
            await let_run()
        assert len(world.calls) == 2
        world.sender.cancel("resting")
        await let_run()
        assert world.cancel_acks["resting"].status is Status.OK
        for gate in world.gates.values():
            gate.set()
        await world.sender.drain()
    asyncio.run(asyncio.wait_for(body(), timeout=1.0))


@scenario
async def test_stuck_cancels_cannot_delay_an_urgent_order_and_are_not_doubled():
    world = World()
    for key in ("c1", "c2", "c3"):
        await world.fake.place(order(key))
        world.hold(f"cancel {key}")
        world.sender.cancel(key)
        world.sender.cancel(key)
    await let_run()
    assert world.calls == ["cancel c1", "cancel c2"]
    world.sender.submit(order("urgent"), URGENT)
    await let_run()
    assert world.acks["urgent"].status is Status.OK
    for gate in world.gates.values():
        gate.set()
    await world.sender.drain()
    assert world.calls == ["cancel c1", "cancel c2", "urgent", "cancel c3"]


@scenario
async def test_submit_returns_at_once_while_the_exchange_is_slow():
    world = World()
    gate = world.hold("slow")
    assert world.sender.submit(order("slow"), URGENT) is True   # a plain call: nothing to await
    assert world.calls == []                                    # and nothing was sent inside it
    await let_run()
    assert world.calls == ["slow"] and world.acks == {}
    assert world.sender.submit(order("next", "B"), MAKER) is True
    assert world.sender.in_flight("A") and world.sender.in_flight("B") and not world.sender.in_flight("C")
    assert [pending.key for pending in world.sender.pending()] == ["slow", "next"]
    gate.set()
    await world.sender.drain()
    assert world.sender.pending() == [] and not world.sender.in_flight("A")


@scenario
async def test_key_that_is_not_settled_cannot_be_submitted_again():
    world = World()
    assert world.sender.submit(order("k"), MAKER)
    assert not world.sender.submit(order("k"), URGENT)
    await world.sender.drain()
    assert world.calls == ["k"]


@scenario
async def test_order_that_expires_in_the_queue_is_dropped():
    world = World()
    gate = world.hold("first")
    world.sender.submit(order("first"), MAKER)
    world.sender.submit(order("late", expires_at=5.0), MAKER)
    await let_run()
    world.now = 5.0
    gate.set()
    await world.sender.drain()
    assert world.calls == ["first"]
    assert (world.acks["late"].status, world.acks["late"].reason) == (Status.REJECTED, "dropped: expired")


@scenario
async def test_order_rejected_by_still_valid_is_dropped():
    stale = set()
    world = World(still_valid=lambda queued: queued.key not in stale)
    gate = world.hold("first")
    world.sender.submit(order("first"), MAKER)
    world.sender.submit(order("second"), MAKER)
    await let_run()
    stale.add("second")                     # fair value moved while the order was waiting
    gate.set()
    await world.sender.drain()
    assert world.calls == ["first"]
    assert world.acks["second"].reason == "dropped: no longer valid"


@scenario
async def test_still_valid_that_raises_drops_the_order():
    world = World(still_valid=lambda queued: 1 / 0)
    world.sender.submit(order("k"), URGENT)
    await world.sender.drain()
    assert world.calls == [] and world.acks["k"].reason.startswith("dropped: check failed")


@scenario
async def test_hook_that_raises_is_reported_and_does_not_stop_the_queue():
    world, errors = World(), []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: errors.append(context["message"]))
    world.sender._on_ack = lambda sent, ack: 1 / 0
    world.sender.submit(order("expired", expires_at=0.0), URGENT)
    world.sender.submit(order("k"), MAKER)
    await world.sender.drain()
    assert world.calls == ["k"] and errors == ["sender hook failed"] * 2


@scenario
async def test_cancel_of_a_queued_order_needs_no_exchange_call():
    world = World()
    world.sender.submit(order("k"), MAKER)
    world.sender.cancel("k")
    await world.sender.drain()
    await let_run()
    assert world.calls == [] and world.acks["k"].reason == "dropped: cancelled"


@scenario
async def test_cancel_of_an_order_on_the_wire_waits_for_it_to_land():
    world = World()
    gate = world.hold("k")
    world.sender.submit(order("k"), MAKER)
    await let_run()
    world.sender.cancel("k")
    await let_run()
    assert world.calls == ["k"]
    gate.set()
    await world.sender.drain()
    assert world.calls == ["k", "cancel k"]
    assert (await world.fake.lookup("k")).reason == "cancelled"


@scenario
async def test_failed_cancel_is_retried():
    world = World()
    await world.fake.place(order("k"))
    world.fake.fail_next(Fault.TIMEOUT_BEFORE, op="cancel")
    world.fake.fail_next(Fault.REJECT, op="cancel")
    world.sender.cancel("k")
    await world.sender.drain()
    assert world.calls == ["cancel k"] * 3
    assert world.cancel_acks["k"].status is Status.OK


@scenario
async def test_cancel_gives_up_after_the_attempt_limit_and_says_so():
    world = World(cancel_attempts=2)
    world.sender.cancel("no such order")
    await world.sender.drain()
    assert world.calls == ["cancel no such order"] * 2
    assert world.cancel_acks["no such order"].status is Status.REJECTED


@pytest.mark.parametrize("send_urgent, sent", [
    (True, ["urgent", "cancel resting"]),
    (False, ["cancel resting"]),
])
def test_stop_always_sends_cancels_never_makers_and_urgent_only_if_asked(send_urgent, sent):
    async def body():
        world = World()
        await world.fake.place(order("resting"))
        world.sender.submit(order("urgent"), URGENT)
        world.sender.submit(order("maker"), MAKER)
        world.sender.cancel("resting")
        await world.sender.stop(send_urgent)
        assert world.calls == sent
        assert world.acks["maker"].reason == "dropped: stopping"
        assert world.acks["urgent"].status is (Status.OK if send_urgent else Status.REJECTED)
        assert world.sender.submit(order("too late"), URGENT) is False
    asyncio.run(asyncio.wait_for(body(), timeout=1.0))


@scenario
async def test_stop_waits_for_calls_that_are_already_on_the_wire():
    world = World()
    gate = world.hold("k")
    world.sender.submit(order("k"), MAKER)
    await let_run()
    stopping = asyncio.create_task(world.sender.stop(send_urgent=False))
    await let_run()
    assert not stopping.done() and [pending.key for pending in world.sender.pending()] == ["k"]
    gate.set()
    await stopping
    assert world.acks["k"].status is Status.OK


def test_too_few_workers_to_reserve_slots_is_an_error():
    with pytest.raises(ValueError):
        World(workers=2)
