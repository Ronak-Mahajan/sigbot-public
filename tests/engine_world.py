"""A simulated world for the engine tests: one exchange, one lease store and any number of nodes."""
import asyncio

from tradecore.engine import Engine, Settings
from tradecore.exchange import FakeExchange
from tradecore.lease import LeaseKeeper, LeaseStore, StoreUnavailable
from tradecore.risk import RiskManager
from tradecore.simclock import SimClock
from tradecore.types import Market, Side

BUY, SELL = Side.BUY, Side.SELL
MARKETS = [Market(f"{race}{leg}", race) for race in "PQRS" for leg in "12"]


class Recorder(FakeExchange):
    """Records writes as they leave the node, keeps the replies, and can fail every state read."""

    def __init__(self, clock):
        super().__init__(MARKETS, clock, sleep=clock.sleep)
        self.calls = []
        self.replies = {}
        self.down = False

    async def place(self, order):
        self.calls.append(order.key)
        self.replies[order.key] = await super().place(order)
        return self.replies[order.key]

    async def cancel(self, key):
        self.calls.append(f"cancel {key}")
        return await super().cancel(key)

    async def account(self):
        if self.down:
            raise ConnectionError("no answer")
        return await super().account()


class OutageStore(LeaseStore):
    down = False

    def read(self):
        if self.down:
            raise StoreUnavailable
        return super().read()


class World:
    def __init__(self):
        self.clock = SimClock()
        self.exchange = Recorder(self.clock)
        self.store = OutageStore()
        self.fair = {}
        self.killed = False

    def node(self, name="a", per_race=1_000.0, total=4_000.0, **settings):
        keeper = LeaseKeeper(self.store, name, self.clock, ttl=10.0, margin=2.0)
        return Engine(self.exchange, keeper, RiskManager(per_race, total, cash_floor=0.0), MARKETS, lambda: self.fair,
                      self.clock, killed=lambda: self.killed, settings=Settings(**settings), sleep=self.clock.sleep)

    def slow_account(self, seconds):
        """From now on an account reply takes this long and shows the state at the time of the request."""
        read = self.exchange.account

        async def slow():
            account = await read()
            await self.clock.sleep(seconds)
            return account
        self.exchange.account = slow

    def book(self, market, bid, ask, size=100):
        self.exchange.unseed(market)
        if bid is not None:
            self.exchange.seed(market, BUY, bid, size)
        if ask is not None:
            self.exchange.seed(market, SELL, ask, size)

    async def step(self, engine, seconds=0.0):
        result = await engine.step()
        await self.clock.run_for(seconds)
        return result

    async def finish(self, work, seconds=10.0):
        """Run something that waits for simulated time to pass. Ten seconds is well below the 30 after which an
        order expires, so an order that is gone afterwards was cancelled."""
        task = asyncio.ensure_future(work)
        await self.clock.run_for(seconds)
        assert task.done()
        return task.result()

    async def open_orders(self):
        return (await self.exchange.account()).open_orders

    async def positions(self):
        return (await self.exchange.portfolio()).positions


def scenario(test):
    """Run an async test on a fresh World; a hang fails instead of blocking the suite."""
    def wrapper():
        asyncio.run(asyncio.wait_for(test(World()), timeout=5.0))
    wrapper.__name__, wrapper.__doc__ = test.__name__, test.__doc__
    return wrapper
