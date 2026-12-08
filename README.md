# sigbot (public version)

The public version of sigbot, an autonomous trading system I ran in the 2026 Susquehanna Predictions Cup, a
simulated-currency contest on US midterm election markets.

The system that traded is private. This repo is a small, readable re-implementation of its core ideas, not the code
that traded. It contains no exchange client and no contest data. Built with Claude Code. Not affiliated with
Susquehanna.

| Idea | What it solves | Code |
|-|-|-|
| [Priority order sender](#priority-order-sender) | A slow order call must not freeze trading decisions | [sender.py](src/tradecore/sender.py) |
| [Worst-case risk limits](#worst-case-risk-limits) | Loss caps that hold whatever the election result | [risk.py](src/tradecore/risk.py) |
| [Leases and fencing](#leases-and-fencing) | A standby for uptime, one node trading at a time | [lease.py](src/tradecore/lease.py) |
| [The engine step](#the-engine-step) | Deciding safely while order results are still unknown | [engine.py](src/tradecore/engine.py) |
| [Quote-rule inference](#quote-rule-inference) | Recovering a market maker's pricing rule from its quotes | [inference.py](src/tradecore/inference.py) |
| [Fake exchange](#fake-exchange) | Testing all of it offline, failures included | [exchange.py](src/tradecore/exchange.py) |

## Quick start

Python 3.12 or newer. The package uses only the standard library; the tests need pytest.

```
git clone https://github.com/Ronak-Mahajan/sigbot-public
cd sigbot-public
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .[test]           # zsh: pip install -e '.[test]'
pytest
python -m tradecore.demo
```

The demo runs two nodes on a simulated clock. Node a hangs at 20 s with an order on the wire, node b takes over, and
the late order arrives afterwards. It finishes in under a second and always prints this:

```
60 simulated seconds; orders take 0.8 s to reach the exchange, one takes 15 s
  slowest decision step     0.1 s, of which 0.1 s is reading the account
  node a active             0 s to 20 s, then hangs with an order on the wire
  node b active             30 s to 59 s, after the lease expired
  late order from node a    arrives at 35 s with epoch 1: refused, stale epoch
  order with a lost reply   sent 1 time, lookup found it: 40 shares bought
  orders sent               57, sent twice: 0
  highest worst-case loss   142.82 in one race (limit 150), 348.03 in total (limit 350)
  orders left after exit    0
Quote rule recovered from 400 noisy synthetic quotes
  tick 0.01, half_up, half spread 0.030; held-out error 0.00123 vs 0.00342 without rounding
```

## Priority order sender

**Problem.** An order call can take seconds. If the decision loop waits for it, the bot is blind for that long.

**Approach.** The loop only queues orders. Background calls send them: urgent orders first, then cancels, then passive
quotes. One slot is kept for an urgent order and one for a cancel until that kind has a call on the wire, so stuck
orders cannot keep out a cancel.

**The subtle part.** A timeout does not mean the order failed; it may be live. The sender never sends it again. It asks
the exchange what happened, and believes "no such order" only after a delay, because the request may still be on its way.

**Tests.** `test_stuck_makers_cannot_delay_urgent_orders_or_cancels`, `test_stuck_orders_cannot_delay_a_cancel`,
`test_unknown_that_landed_is_found_and_not_duplicated`,
`test_request_that_lands_after_the_first_lookup_is_still_found`.

**Not guaranteed.** Stuck urgent orders can delay other urgent orders, and a stuck cancel other cancels. The exchange
client has to time out its order calls. The sender reserves call slots, not the exchange's rate limit: passive quotes
can use that up, and then urgent orders and even the kill switch's cancels are refused until it frees up. A request
that lands later than the configured delay is missed.

## Worst-case risk limits

**Problem.** Election results are correlated, and any estimate of how much could be wrong.

**Approach.** Use no probabilities. At most one contract per race pays, so a race with n contracts has n + 1 outcomes,
counting "none of ours". Take the worst one, then add up the races as if they all go wrong together.

**The subtle part.** Orders that have not filled yet count too, in whatever combination hurts most. That needs no search
over combinations: once the outcome is fixed, each order wins or loses on its own, so the worst set is every order that
loses.

**Tests.** `test_worst_case_with_orders_matches_brute_force_over_all_fills` compares the formula with trying everything.
`test_risk_caps_hold_at_every_moment_of_a_faulty_run` checks the caps after every order and fill of a run with
timeouts, rejections and delays.

**Not guaranteed.** Fees are not modelled. Adding up worst cases is deliberately pessimistic, so it leaves some capacity
unused. The caps can be exceeded in the failover window described next.

## Leases and fencing

**Problem.** A second machine keeps the bot running when the first one dies. If both trade, they spend the same risk
limits twice.

**Approach.** A shared record says who may trade and until when. The holder keeps renewing it and stops a safety margin
before it expires. The standby takes over only after expiry or a clean release. It then reads positions, costs and open
orders from the exchange and cancels what the old node left resting.

**The subtle part.** A lease controls who decides, not when an order arrives. A node can check its lease, freeze, and send
after the other one took over. So every takeover raises an epoch number, every order carries it, and the exchange
refuses an epoch older than the newest it has seen.

**Tests.** `test_one_holder_under_random_schedules`, `test_margin_must_exceed_the_skew_between_two_clocks`,
`test_standby_takes_over_and_the_late_order_of_the_old_node_is_refused`.

**Not guaranteed.**
- The exchange learns of a new epoch from the first order that carries it. Until the new node's first order arrives, an
  old order is still accepted (`test_fence_rejects_a_late_order_only_after_seeing_the_new_epoch`). If the new node has
  nothing to send, only the old order's expiry (30 s by default) closes that window.
- The lease needs clocks that differ by less than the margin. The fence needs an exchange, or a gateway in front of it,
  that checks epochs.
- The standby covers a node that dies or loses the lease store. A node that is alive but cut off from the exchange keeps
  renewing its lease, so nobody trades.
- The lease store here is in memory, in one process. Two machines need a shared database with an atomic conditional
  write, and a client that answers or gives up quickly, because the engine waits for it.

## The engine step

**Problem.** The bot must act on the newest prices while some of its own orders have no result yet.

**Approach.** Every step runs in the same order: kill switch, lease, fresh state, mispriced quotes, pairs, cancels, passive
quotes. A pair sells both sides of a race when their bids add up to more than 1. If the account read fails or times
out, nothing new is sent. A failed quote read leaves out its market. Without a fair value our own quotes are pulled.
The kill switch and the lease are checked again after the reads.

**The subtle part.** An order can settle while the account is being read, and then show up neither in the account nor in
the list of pending orders. So the pending list is taken before the read, and a race on that list is left alone for the
step.

**Tests.** `test_step_sends_snipes_then_pairs_then_cancels_then_makers`,
`test_order_that_settles_while_the_account_is_read_still_blocks_its_race`,
`test_kill_switch_catches_an_order_that_was_on_the_wire_and_drops_the_queue`,
`test_kill_switch_pulls_quotes_while_urgent_orders_are_stuck_and_drops_queued_ones`,
`test_node_whose_lease_ran_out_during_a_read_leaves_the_new_holder_alone`,
`test_no_orders_until_the_account_has_loaded`, `test_slow_or_failed_quote_read_leaves_out_only_its_own_market`,
`test_failing_fair_value_source_pulls_our_quotes_and_is_recorded`.

**Not guaranteed.** The two legs of a pair are separate orders, so one can fill alone. A breaker stops pair trading after
a few of those (`test_one_legged_pairs_trip_the_breaker`); it does not undo them. A slow read delays a step, and the
kill switch, by up to 2 s for the account and 2 s for the quotes. If the exchange cannot be read or refuses cancels, our
quotes stay until they expire; `close()` returns False if it could not confirm that they are gone.

## Quote-rule inference

**Problem.** A market maker seems to follow a formula: a reference price rounded to a tick, plus or minus a fixed half
spread. Which tick, which rounding, which spread?

**Approach.** Read the spread off the quotes, try every tick and rounding mode, and keep the smallest error.

**The subtle part.** A search always returns something. The result counts only if it beats a no-rounding baseline on later
quotes it was not fitted to.

**Tests.** `test_recovers_the_rule_from_noisy_quotes`,
`test_rule_that_stopped_holding_looks_good_in_sample_and_fails_held_out`.

**Not guaranteed.** Passing means that rounding helps, not that the tick is right: a tick missing from the candidates can
pass as a nearby one. Check that the remaining error is small too
(`test_tick_missing_from_the_candidates_passes_as_a_nearby_one`). The significance test assumes independent
observations. All data here is synthetic.

## Fake exchange

**Problem.** The failures that matter, such as a lost reply to an order that did go through, cannot be produced on demand
on a real exchange.

**Approach.** An in-memory exchange with price-time priority, partial fills, expiry, rate limits, delays and injected
faults. Time is simulated.

**The subtle part.** A resent order is answered from memory before any other check. The original may be live even if the
same request would be refused now.

**Tests.** `test_resend_is_answered_from_memory_even_if_the_same_order_would_be_refused_now`,
`test_resend_with_the_same_key_creates_one_order`, `test_older_order_trades_first_at_the_same_price`,
`test_faults_on_place`.

**Not guaranteed.** It is a model with one account and no fees or settlement. A real exchange can fail in other ways.

## Differences from the system that traded

That system was far larger, used live market data over WebSockets with REST fallback, and ran on a laptop with a cloud
standby.

[docs/DESIGN.md](docs/DESIGN.md) is the plan the code was written from.

## Copyright

Copyright (c) 2026 Ronak Mahajan. All rights reserved. You may read this code and run it to evaluate my work. Any other
use, including copying it into other projects, modifying it or redistributing it, needs my written permission.
