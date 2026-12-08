"""python -m tradecore.demo: two nodes, a slow exchange and a failover, played on a simulated clock.

Node a trades, then hangs while one of its orders is still on the wire. Node b takes over. The late order of node a
arrives after that and must be refused. All prices and traders are synthetic and every run prints the same numbers.
"""
from __future__ import annotations

import asyncio
import random
from collections import Counter

from .engine import Engine, Settings
from .exchange import Account, FakeExchange, Fault
from .inference import Observation, Rule, fit_and_score
from .lease import LeaseKeeper, LeaseStore
from .risk import RiskManager, worst_case_with_orders
from .simclock import SimClock
from .types import Ack, Market, Order, Side

MARKETS = [Market(f"{race}-{party}", race) for race in ("north", "south", "east") for party in ("red", "blue")]
PER_RACE, TOTAL = 150.0, 350.0
LATENCY, SLOW = 0.8, 15.0           # seconds until an order arrives, and for the one order that is held up
READ_DELAY = 0.1                    # seconds a node waits for its account state
LOST_REPLY_AT, HANG_AT, WAKE_AT, END = 8, 20, 45, 60


def race_risk(account: Account, markets: list[Market]) -> dict[str, float]:
    """Worst-case loss per race, as if every resting order that could hurt had filled."""
    races: dict[str, list[str]] = {}
    for market in markets:
        races.setdefault(market.race, []).append(market.id)
    return {race: worst_case_with_orders({m: account.portfolio.positions.get(m, 0) for m in ids},
                                         sum(account.cost.get(m, 0.0) for m in ids),
                                         [order for order in account.open_orders if order.market in ids])
            for race, ids in races.items()}


class RecordingExchange(FakeExchange):
    """What the nodes talk to. Keeps every call and reply, so the summary reports what happened, not what was meant."""

    def __init__(self, clock: SimClock) -> None:
        super().__init__(MARKETS, clock, cash=10_000.0, latency=LATENCY, sleep=clock.sleep)
        self.sent: Counter[str] = Counter()
        self.replies: list[tuple[float, Order, Ack]] = []
        self.lookups: dict[str, Ack | None] = {}                    # the last answer per order

    async def place(self, order: Order) -> Ack:
        self.sent[order.key] += 1
        ack = await super().place(order)
        self.replies.append((self._clock(), order, ack))
        return ack

    async def lookup(self, key: str) -> Ack | None:
        self.lookups[key] = await super().lookup(key)
        return self.lookups[key]

    async def account(self) -> Account:
        await self._sleep(READ_DELAY)
        return await super().account()

    async def audit(self) -> Account:
        """The true state right now, for the summary."""
        return await super().account()


class Demo:
    def __init__(self) -> None:
        self.clock = SimClock()
        self.exchange = RecordingExchange(self.clock)
        self.rng = random.Random(7)
        self.fair = {market.id: 0.50 for market in MARKETS}
        self.hung: set[str] = set()
        self.slowest_step = 0.0
        self.active: dict[str, list[float]] = {"a": [], "b": []}    # when each node was free to trade
        self.worst_race = self.worst_total = 0.0
        store = LeaseStore()
        self.nodes = {name: Engine(self.exchange, LeaseKeeper(store, name, self.clock, ttl=10.0, margin=2.0),
                                   RiskManager(PER_RACE, TOTAL, cash_floor=5_000.0), MARKETS, lambda: self.fair,
                                   self.clock, settings=Settings(), sleep=self.clock.sleep) for name in ("a", "b")}

    async def run(self) -> None:
        for second in range(END):
            self.move_market()
            if second == LOST_REPLY_AT:
                self.bargain("south-red")
                self.exchange.fail_next(Fault.TIMEOUT_AFTER)        # the order lands, but its reply is lost
            if second == HANG_AT:
                self.bargain("north-red")                           # node a answers this with an order that is held up
                self.exchange.latency = SLOW
            if second == WAKE_AT:
                self.hung.clear()
            # The clock moves while the steps run, so a step that waited for an order would show up as slow.
            steps = [asyncio.create_task(self.step(name)) for name in self.nodes if name not in self.hung]
            for _ in range(4):
                await self.clock.run_for(0.25)
                if second == HANG_AT:
                    self.exchange.latency = LATENCY                 # the order has left; the network recovers
                    self.hung.add("a")
                risk = race_risk(await self.exchange.audit(), MARKETS).values()
                self.worst_race = max(self.worst_race, *risk)
                self.worst_total = max(self.worst_total, sum(max(r, 0.0) for r in risk))
            while not all(step.done() for step in steps):
                await self.clock.run_for(0.25)
            await asyncio.gather(*steps)
        closing = asyncio.gather(*(engine.close() for engine in self.nodes.values()))
        await self.clock.run_for(20.0)
        await closing

    async def step(self, name: str) -> None:
        started = self.clock()
        if await self.nodes[name].step() == "active":
            self.active[name].append(started)
        self.slowest_step = max(self.slowest_step, self.clock() - started)

    def bargain(self, market: str) -> None:
        """Everybody else leaves, and somebody offers shares 5 cents too cheap. Our resting bid gets the first 50."""
        self.exchange.unseed(market)
        self.exchange.seed(market, Side.SELL, round(self.fair[market] - 0.05, 2), 90)

    def move_market(self) -> None:
        """Fair values drift, a market maker requotes around them, and somebody sends a careless order."""
        for red, blue in zip(MARKETS[::2], MARKETS[1::2]):
            value = min(max(self.fair[red.id] + self.rng.choice((-0.01, 0, 0, 0.01)), 0.20), 0.80)
            self.fair[red.id], self.fair[blue.id] = round(value, 2), round(1 - value, 2)
        for market in MARKETS:
            self.exchange.unseed(market.id)
            self.exchange.seed(market.id, Side.BUY, round(self.fair[market.id] - 0.04, 2), 500)
            self.exchange.seed(market.id, Side.SELL, round(self.fair[market.id] + 0.04, 2), 500)
        market = self.rng.choice(MARKETS).id
        side = self.rng.choice((Side.BUY, Side.SELL))
        overpays = self.rng.choice((0.02, 0.03))
        self.exchange.seed(market, side, round(self.fair[market] + side.value * overpays, 2), self.rng.randint(10, 60))


def infer_rule() -> str:
    """A maker quotes round(reference, 0.01) +/- 0.03; one quote in five is disturbed by somebody else."""
    rng = random.Random(7)
    truth = Rule(0.01, 0.03)
    observations = []
    for _ in range(400):
        reference = rng.randint(200, 1800) / 2000
        bid, ask = truth.predict(reference)
        if rng.random() < 0.2:
            bid += rng.choice((0.005, 0.01, 0.02))
        observations.append(Observation(reference, bid, ask))
    rule, result = fit_and_score(observations)
    return (f"tick {rule.tick}, {rule.rounding}, half spread {rule.half_spread:.3f}; "
            f"held-out error {result.rule_error:.5f} vs {result.baseline_error:.5f} without rounding")


async def main() -> None:
    demo = Demo()
    await demo.run()
    exchange, replies = demo.exchange, demo.exchange.replies
    account = await exchange.audit()
    stale = [(at, order) for at, order, ack in replies if ack.reason == "stale epoch"]
    unknown = [order.key for _, order, ack in replies if ack.reason == "timeout"]
    a, b = demo.active["a"], demo.active["b"]

    print(f"{END} simulated seconds; orders take {LATENCY} s to reach the exchange, one takes {SLOW:.0f} s")
    print(f"  slowest decision step     {demo.slowest_step:.1f} s, of which {READ_DELAY} s is reading the account")
    print(f"  node a active             {min(a):.0f} s to {max(a):.0f} s, then hangs with an order on the wire")
    print(f"  node b active             {min(b):.0f} s to {max(b):.0f} s, after the lease expired")
    for at, order in stale:
        print(f"  late order from node a    arrives at {at:.0f} s with epoch {order.epoch}: refused, stale epoch")
    for key in unknown:
        found = exchange.lookups.get(key)                           # what the node itself was told
        print(f"  order with a lost reply   sent {exchange.sent[key]} time, "
              + (f"lookup found it: {found.filled} shares bought" if found else "never found"))
    print(f"  orders sent               {len(exchange.sent)}, sent twice: {sum(n > 1 for n in exchange.sent.values())}")
    print(f"  highest worst-case loss   {demo.worst_race:.2f} in one race (limit {PER_RACE:.0f}), "
          f"{demo.worst_total:.2f} in total (limit {TOTAL:.0f})")
    print(f"  orders left after exit    {len(account.open_orders)}")
    print("Quote rule recovered from 400 noisy synthetic quotes")
    print(f"  {infer_rule()}")


if __name__ == "__main__":
    asyncio.run(main())
