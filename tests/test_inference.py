import random

import pytest

from tradecore.inference import Observation, Rule, Score, fit_and_score, fit_rule, naive_rule, score


def references(rng, n, step=0.0005):
    """Reference prices on a fine grid, so some fall exactly halfway between two ticks."""
    return [round(rng.randint(round(0.1 / step), round(0.9 / step)) * step, 6) for _ in range(n)]


def observe(rule, refs, rng, noise=0.2, jitter=0.0):
    """Quotes of a maker following `rule`. On each side, with probability `noise`, someone else is inside the maker."""
    out = []
    for ref in refs:
        bid, ask = rule.predict(ref)
        if rng.random() < noise:
            bid += 0.005 * rng.randint(1, 4)
        if rng.random() < noise:
            ask -= 0.005 * rng.randint(1, 4)
        out.append(Observation(ref, bid + rng.gauss(0, jitter), ask + rng.gauss(0, jitter)))
    return out


@pytest.mark.parametrize("rounding", ["half_up", "half_even", "down", "up"])
@pytest.mark.parametrize("tick, half_spread", [(0.005, 0.03), (0.01, 0.025), (0.02, 0.05)])
def test_recovers_the_rule_from_noisy_quotes(tick, half_spread, rounding):
    rng = random.Random(5)
    truth = Rule(tick, half_spread, rounding)
    rule, result = fit_and_score(observe(truth, references(rng, 1000), rng))
    assert (rule.tick, rule.rounding) == (tick, rounding)
    assert rule.half_spread == pytest.approx(half_spread)
    assert result.beats_baseline and result.rule_error < result.baseline_error


def test_recovers_tick_and_spread_when_every_quote_is_jittered():
    rng = random.Random(6)
    rule, result = fit_and_score(observe(Rule(0.01, 0.03), references(rng, 1000), rng, noise=0, jitter=0.001))
    assert rule.tick == 0.01
    assert rule.half_spread == pytest.approx(0.03, abs=0.0002)
    assert result.beats_baseline


def test_wrong_rule_is_exposed_by_the_held_out_score():
    """This maker does not round at all. The fit still returns its best guess; the score says not to believe it."""
    rng = random.Random(7)
    refs = [rng.uniform(0.1, 0.9) for _ in range(1000)]
    rule, result = fit_and_score(observe(Rule(None, 0.03), refs, rng))
    assert rule.tick is not None
    assert not result.beats_baseline
    assert result.rule_error > result.baseline_error


def test_a_few_wild_quotes_do_not_choose_the_tick():
    """In one quote of ten the bid is far off. Squared errors would let those decide."""
    rng = random.Random(0)
    data = observe(Rule(0.005, 0.03), references(rng, 300), rng, noise=0)
    wild = [Observation(o.reference, o.bid - rng.choice((0.2, 0.4)), o.ask) if i % 10 == 0 else o
            for i, o in enumerate(data)]
    assert fit_rule(wild).tick == 0.005


def test_rule_that_stopped_holding_looks_good_in_sample_and_fails_held_out():
    rng = random.Random(8)
    refs = references(rng, 1000)
    data = observe(Rule(0.02, 0.03), refs[:700], rng) + observe(Rule(None, 0.03), refs[700:], rng)
    train = data[:700]
    assert score(fit_rule(train), naive_rule(train), train).beats_baseline
    rule, held_out = fit_and_score(data, train_share=0.7)
    assert rule.tick == 0.02
    assert not held_out.beats_baseline and held_out.t_stat < -3


def test_tie_between_rules_is_not_evidence():
    """References already on the tick: rounding changes nothing, so the rule cannot beat the baseline."""
    rng = random.Random(9)
    rule, result = fit_and_score(observe(Rule(0.01, 0.03), references(rng, 200, step=0.05), rng))
    assert rule == Rule(0.05, rule.half_spread)         # the coarsest tick wins a tie
    assert result.t_stat == 0 and not result.beats_baseline


@pytest.mark.parametrize("t_stat, beats", [(2.9, False), (3.1, True)])
def test_small_improvement_does_not_beat_the_baseline(t_stat, beats):
    assert Score(0.001, 0.002, t_stat).beats_baseline is beats


def test_tick_missing_from_the_candidates_passes_as_a_nearby_one():
    """A limit of the method: beating the baseline means rounding helps, not that the tick is right.

    The error that remains gives it away: it is hardly below the baseline, while for a tick on the list it is far below.
    """
    def fit(tick):
        rng = random.Random(5)
        return fit_and_score(observe(Rule(tick, 0.05), references(rng, 1000), rng, noise=0))
    rule, wrong = fit(0.015)
    assert rule.tick != 0.015 and wrong.beats_baseline
    assert wrong.rule_error > 0.5 * wrong.baseline_error
    _, right = fit(0.01)
    assert right.rule_error < 0.1 * right.baseline_error


def test_too_little_data_is_an_error():
    with pytest.raises(ValueError):
        fit_and_score([Observation(0.5, 0.47, 0.53)] * 2)
