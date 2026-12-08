# Design

A small trading core for binary contracts. It re-implements, from scratch and in readable form, the ideas behind a
larger private bot. It is not the code that traded. Nothing here talks to a real exchange.

## Rules for the code
- Python 3.12+, standard library only (pytest for tests). Source under 2,000 lines in total, every file under 400.
- Time is always injected (`clock: Callable[[], float]`); sleeping goes through an injected awaitable. No test
  depends on real time or takes over a second. Randomness is seeded.
- Comments say why, not what. No dates, people or incident logs in the code.
- No real exchange client, endpoint, API schema, market id, quote or user data. All data is synthetic.

## Modules (src/tradecore) and the interface each one exposes
- `types.py`: shared types (fixed).
- `exchange.py`: `Exchange` protocol, all async: `place(Order) -> Ack`, `cancel(key) -> Ack`, `quote(market) -> Quote`,
  `portfolio() -> Portfolio`, `lookup(key) -> Ack | None`, and `account()`, one consistent read of cash, positions,
  costs and open orders. `FakeExchange(markets, clock, ...)` implements it: price-time
  priority matching, partial fills, expiry, idempotency keys, write rate limit, injectable latency, and faults
  (reject; timeout before the order lands; timeout after it lands). It rejects an order whose `epoch` is older than
  the newest epoch it has seen (the fence). Other synthetic traders are seeded with a synchronous `seed(market, side,
  price, size)`.
- `sender.py`: `OrderSender(exchange, clock, workers=...)`, asyncio. `submit(order, priority)` never blocks the caller;
  `cancel(key)`; `in_flight(market) -> bool`; `pending() -> list[Order]`; `await drain()`; `await stop(send_urgent)`.
  URGENT, then CANCEL, then MAKER. One slot is reserved for urgent orders and one
  for cancels, so stuck calls of another kind cannot starve them. An
  UNKNOWN outcome keeps its market blocked until `lookup` settles it; it is never blindly resent under a new key.
  Queued orders that expired, or that a `still_valid(order)` hook rejects, are dropped before sending.
- `risk.py`: `worst_case(race_positions, race_cost) -> float` is the exact worst outcome of a race, including "none of
  our contracts pays". `RiskManager(per_race, total, cash_floor)`, `allow(order, portfolio, resting, markets, cost) ->
  (bool, reason)`. Resting and in-flight orders count as if filled when that is worse. An order that does not raise the
  worst case of its race is always allowed.
- `strategies.py`: pure functions from fair values and quotes to orders: `snipe`, `make` and `pair_short` (sell both
  sides of a race when the bids sum to more than 1 plus an edge, sized to the thinner bid). `PairBreaker` stops pairs
  after N one-legged fills.
- `lease.py`: `LeaseStore` (compare-and-swap, monotonically increasing epoch), `LeaseKeeper(store, node, clock, ttl,
  margin)` with `tick()`, `may_trade()`, `release()`. A holder stops trading `margin` before its lease can expire for
  others. The standby takes over only after expiry or release, with a higher epoch. The exchange-side epoch fence
  covers a paused node that wakes up believing it still holds the lease.
- `inference.py`: recover a quoting rule of the form round(reference, tick) +/- half_spread from noisy synthetic
  observations. `fit_rule(observations) -> Rule`; `fit_and_score` scores it on held-out observations, with a comparison against a naive
  baseline.
- `engine.py`: `Engine.step()` in order: kill switch, lease, state refresh, urgent orders, pairs, cancels, maker. Fails
  closed: no orders until a portfolio has loaded, none on a stale quote or an empty book side, none without the lease. `close()` pulls our
  orders and says whether the book is clean.
- `simclock.py`: the simulated clock used by the tests and the demo.
- `demo.py`: `python -m tradecore.demo`, deterministic, under 5 seconds: two nodes, slow exchange, a failover in the
  middle, a short printed summary.

## Gate
1. All tests pass from a fresh clone in a fresh virtual environment with only the declared dependencies.
2. No test reaches the network. Full suite under 20 seconds.
3. The size limits above hold.
4. A scan for personal details, private paths and real exchange details finds nothing.
5. Every claim in the README maps to a named test, or is labelled as being about the private system.
