# sigbot (public version)

The public version of sigbot, an autonomous trading system I ran in the 2026 Susquehanna Predictions Cup, a
simulated-currency contest on US midterm election markets.

The system that traded is private. This repo is a small, readable re-implementation of its core ideas, not the code
that traded. It contains no exchange client and no contest data. Built with Claude Code. Not affiliated with
Susquehanna.

**Status:** the design and shared types are here; the modules are being added.

| Idea | What it solves |
|-|-|
| Priority order sender | A slow exchange call must never freeze trading decisions |
| Worst-case risk limits | Loss caps that hold whatever the election result |
| Leases and fencing | Two machines for uptime, without both trading at once |
| Quote-rule inference | Recovering a market maker's pricing rule from its quotes (synthetic data here) |
| Fake exchange | Matching, latency and injected failures, so all of it can be tested offline |

See [docs/DESIGN.md](docs/DESIGN.md).
