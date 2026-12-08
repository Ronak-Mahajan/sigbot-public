"""Recover a market maker's quoting rule from its quotes.

The assumed rule is: bid, ask = round(reference, tick) -/+ half_spread. The fit tries every tick and rounding mode.
A search like that always returns something, so the result means nothing until it is scored on later observations it
never saw, against a baseline that skips the rounding.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean, median, stdev


@dataclass(frozen=True)
class Observation:
    """What the maker quoted while the reference price was `reference`."""
    reference: float
    bid: float
    ask: float


# Each mode maps a price measured in ticks to a whole number of ticks. The small constants undo float error: a price
# that is exactly 29 ticks can come out of the division as 28.999999999999996 and must count as 29.
ROUNDING: dict[str, Callable[[float], int]] = {
    "half_up": lambda x: math.floor(x + 0.5 + 1e-6),
    "half_even": lambda x: round(round(x, 6)),
    "down": lambda x: math.floor(x + 1e-6),
    "up": lambda x: math.ceil(x - 1e-6),
}
TICKS = (0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


@dataclass(frozen=True)
class Rule:
    """`tick` None means no rounding: the quotes simply follow the reference."""
    tick: float | None
    half_spread: float
    rounding: str = "half_up"

    def predict(self, reference: float) -> tuple[float, float]:
        centre = reference
        if self.tick is not None:
            centre = ROUNDING[self.rounding](reference / self.tick) * self.tick
        return centre - self.half_spread, centre + self.half_spread

    def error(self, o: Observation) -> float:
        bid, ask = self.predict(o.reference)
        return (abs(bid - o.bid) + abs(ask - o.ask)) / 2


def naive_rule(observations: Sequence[Observation]) -> Rule:
    """The baseline: the reference plus or minus a constant."""
    # The spread does not depend on the rounding, so it can be read off directly. The median ignores the minority of
    # quotes where someone else was inside the maker.
    return Rule(None, median((o.ask - o.bid) / 2 for o in observations))


def fit_rule(observations: Sequence[Observation], ticks: Sequence[float] = TICKS) -> Rule:
    """The tick and rounding mode with the smallest mean absolute error.

    Absolute rather than squared error, so that a few wild quotes do not choose the tick. On a tie the first candidate
    wins: the coarsest tick, then half_up. half_up and half_even differ only when the reference is exactly halfway
    between two ticks, so telling them apart needs such observations.
    """
    half_spread = naive_rule(observations).half_spread
    candidates = [Rule(tick, half_spread, mode) for tick in sorted(ticks, reverse=True) for mode in ROUNDING]
    # Rounded so that float dust cannot break a tie.
    return min(candidates, key=lambda rule: round(fmean(rule.error(o) for o in observations), 12))


@dataclass(frozen=True)
class Score:
    """Mean absolute errors in price units. `t_stat` compares the two errors observation by observation."""
    rule_error: float
    baseline_error: float
    t_stat: float

    @property
    def beats_baseline(self) -> bool:
        return self.t_stat > 3


def score(rule: Rule, baseline: Rule, observations: Sequence[Observation]) -> Score:
    """Needs at least two observations.

    The t-statistic treats observations as independent. Quotes sampled faster than the reference moves are near copies
    of each other and would inflate it, so thin such data first.
    """
    rule_errors = [rule.error(o) for o in observations]
    baseline_errors = [baseline.error(o) for o in observations]
    gains = [b - r for b, r in zip(baseline_errors, rule_errors)]
    mean, spread = fmean(gains), stdev(gains)
    if spread > 1e-12:
        t = mean / (spread / math.sqrt(len(gains)))
    else:
        t = math.copysign(math.inf, mean) if abs(mean) > 1e-12 else 0.0
    return Score(fmean(rule_errors), fmean(baseline_errors), t)


def fit_and_score(observations: Sequence[Observation], train_share: float = 0.7) -> tuple[Rule, Score]:
    """Fit on the earliest observations, score on the rest. `observations` must be in time order.

    The split is by time, not random, because the rule will be used on the future: a maker that changed its behaviour
    should fail here.
    """
    cut = int(len(observations) * train_share)
    train, held_out = observations[:cut], observations[cut:]
    if not train or len(held_out) < 2:
        raise ValueError("not enough observations to fit and score")
    rule = fit_rule(train)
    return rule, score(rule, naive_rule(train), held_out)
