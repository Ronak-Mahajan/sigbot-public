"""A simulated world for the sender tests."""
import asyncio

from tradecore.exchange import FakeExchange
from tradecore.sender import OrderSender
from tradecore.types import Market, Order, Priority, Side

URGENT, MAKER = Priority.URGENT, Priority.MAKER


class World:
    """A fake exchange that records calls and can hold chosen ones on the wire, plus a sender and its results.

    Sleeping moves the fake clock, so waiting for a lookup costs no real time.
    """

    def __init__(self, workers=3, **sender_options):
        self.now = 0.0
        self.calls = []        # writes in the order they left the sender
        self.lookups = 0
        self.gates = {}        # key -> event; a write for that key waits until the event is set
        self.acks = {}
        self.cancel_acks = {}
        self.fake = FakeExchange([Market(m, "race") for m in "ABCD"], self.clock)
        self.sender = OrderSender(self, self.clock, workers=workers, sleep=self.sleep, on_ack=self.on_ack,
                                  on_cancel=lambda ack: self.cancel_acks.update({ack.key: ack}), **sender_options)

    def clock(self):
        return self.now

    async def sleep(self, seconds):
        self.now += seconds
        await asyncio.sleep(0)

    def on_ack(self, order, ack):
        assert order.key not in self.acks, "an order must be settled exactly once"
        self.acks[order.key] = ack

    def hold(self, key):
        self.gates[key] = asyncio.Event()
        return self.gates[key]

    async def place(self, order):
        self.calls.append(order.key)
        if order.key in self.gates:
            await self.gates[order.key].wait()
        return await self.fake.place(order)

    async def cancel(self, key):
        self.calls.append(f"cancel {key}")
        if f"cancel {key}" in self.gates:
            await self.gates[f"cancel {key}"].wait()
        return await self.fake.cancel(key)

    async def lookup(self, key):
        self.lookups += 1
        return await self.fake.lookup(key)


def order(key, market="A", expires_at=100.0):
    return Order(key, market, Side.BUY, 0.50, 10, expires_at)


async def let_run():
    """Give every task that can make progress the chance to do so, without real waiting."""
    for _ in range(20):
        await asyncio.sleep(0)


def scenario(test):
    """Run an async test function; a hang fails after a second instead of blocking the suite."""
    def wrapper():
        asyncio.run(asyncio.wait_for(test(), timeout=1.0))
    wrapper.__name__, wrapper.__doc__ = test.__name__, test.__doc__
    return wrapper
