import pytest

from tradecore.risk import worst_case
from tradecore.strategies import Context, PairBreaker, SeenQuote, make, pair_short, snipe
from tradecore.types import Market, Quote, Side

NOW = 100.0
CTX = Context(now=NOW, tag="step1", epoch=7, max_quote_age=5.0, ttl=30.0)
RACE = [Market("A", "r"), Market("B", "r")]


def seen(bid, ask, bid_size=100, ask_size=100, at=NOW):
    return SeenQuote(Quote(bid, ask, bid_size, ask_size), at)


def pairs(quotes, edge=0.02, max_size=1000, markets=RACE, breaker=None):
    return pair_short(markets, quotes, CTX, breaker or PairBreaker(3), edge=edge, max_size=max_size)


def brief(orders):
    return [(o.market, o.side, o.price, o.size) for o in orders]


def test_snipe_buys_cheap_and_sells_rich_with_the_biggest_edge_first():
    quotes = {"A": seen(0.40, 0.45), "B": seen(0.62, 0.66, bid_size=30), "C": seen(0.48, 0.52)}
    orders = snipe({"A": 0.50, "B": 0.50, "C": 0.50}, quotes, CTX, edge=0.05, max_size=80)
    assert brief(orders) == [("B", Side.SELL, 0.62, 30), ("A", Side.BUY, 0.45, 80)]
    assert {(o.epoch, o.expires_at) for o in orders} == {(7, 130.0)}


def test_snipe_needs_the_full_edge():
    assert snipe({"A": 0.49}, {"A": seen(0.45, 0.47)}, CTX, edge=0.03, max_size=10) == []


def test_make_rounds_away_from_fair():
    orders = make({"A": 0.503}, {"A": seen(0.40, 0.60)}, CTX, half_spread=0.02, size=10)
    assert brief(orders) == [("A", Side.BUY, 0.48, 10), ("A", Side.SELL, 0.53, 10)]


def test_make_never_crosses_the_book():
    bid, ask = make({"A": 0.50}, {"A": seen(0.42, 0.45)}, CTX, half_spread=0.02, size=10)
    assert (bid.price, ask.price) == (0.44, 0.52)
    bid, ask = make({"A": 0.50}, {"A": seen(0.55, 0.58)}, CTX, half_spread=0.02, size=10)
    assert (bid.price, ask.price) == (0.48, 0.56)


def test_make_drops_a_side_that_would_leave_the_price_range():
    orders = make({"A": 0.02}, {"A": seen(0.01, 0.10)}, CTX, half_spread=0.03, size=10)
    assert brief(orders) == [("A", Side.SELL, 0.05, 10)]


def test_pair_short_is_sized_to_the_thinner_bid_and_locks_a_profit():
    [(a, b)] = pairs({"A": seen(0.60, 0.70, bid_size=500), "B": seen(0.45, 0.50, bid_size=120)})
    assert brief([a, b]) == [("A", Side.SELL, 0.60, 120), ("B", Side.SELL, 0.45, 120)]
    assert worst_case({"A": -a.size, "B": -b.size}, -(a.price + b.price) * a.size) == pytest.approx(-0.05 * 120)


def test_pair_short_respects_max_size():
    [(a, b)] = pairs({"A": seen(0.60, 0.70), "B": seen(0.45, 0.50)}, max_size=7)
    assert a.size == b.size == 7


@pytest.mark.parametrize("second_bid, traded", [(0.41, False), (0.42, False), (0.43, True)])
def test_pair_short_needs_more_than_one_plus_edge(second_bid, traded):
    assert bool(pairs({"A": seen(0.60, 0.70), "B": seen(second_bid, 0.50)}, edge=0.02)) is traded


def test_pair_short_never_mixes_races_and_uses_the_two_highest_bids():
    quotes = {"A": seen(0.60, 0.70), "B": seen(0.50, 0.55), "C": seen(0.20, 0.25)}
    assert pairs(quotes, markets=[Market("A", "r1"), Market("B", "r2")]) == []
    [(a, b)] = pairs(quotes, markets=[Market("C", "r"), *RACE])
    assert (a.market, b.market) == ("A", "B")


def test_breaker_stops_pairs_after_uneven_fills():
    breaker = PairBreaker(max_breaks=2)
    quotes = {"A": seen(0.60, 0.70), "B": seen(0.50, 0.55)}
    breaker.record(100, 100)    # complete
    breaker.record(0, 0)        # both missed: no exposure
    breaker.record(100, 0)      # one leg
    assert pairs(quotes, breaker=breaker)
    breaker.record(100, 40)     # partly filled second leg
    assert breaker.tripped and pairs(quotes, breaker=breaker) == []


def test_unknown_fill_of_a_pair_leg_counts_as_a_break():
    breaker = PairBreaker(max_breaks=1)
    breaker.record(None, None)
    assert breaker.tripped


def everything(quote_a):
    """Orders of all strategies that involve market A, with fair values that make both snipe directions attractive."""
    quotes = {"A": quote_a, "B": seen(0.60, 0.65)}
    orders = [o for fair in (0.01, 0.99) for o in snipe({"A": fair}, quotes, CTX, edge=0.05, max_size=10)]
    orders += make({"A": 0.50}, quotes, CTX, half_spread=0.02, size=10)
    return orders + [o for pair in pairs(quotes) for o in pair]


def test_every_strategy_trades_on_a_good_quote():
    kinds = [o.key.split(":")[1] for o in everything(seen(0.50, 0.55))]
    assert kinds == ["snipe", "snipe", "make", "make", "pair", "pair"]


@pytest.mark.parametrize("quote", [
    seen(0.50, 0.55, at=NOW - 5.1),                 # stale
    seen(0.50, 0.55, at=NOW + 1),                   # from the future: the clocks disagree
    seen(0.50, 0.55, at=float("nan")),
    seen(None, None, 0, 0),                         # empty book
    seen(0.50, 0.55, bid_size=0, ask_size=0),       # prices without size are an empty book too
    seen(0.55, 0.50),                               # crossed
    None,                                           # never read
])
def test_no_strategy_trades_on_a_bad_quote(quote):
    assert everything(quote) == []


def test_an_empty_side_is_never_traded_against():
    no_bid = everything(seen(None, 0.55, bid_size=0))
    no_ask = everything(seen(0.50, None, ask_size=0))
    assert brief(no_bid) == [("A", Side.BUY, 0.55, 10)]         # only the snipe of the ask that exists
    assert {o.side for o in no_ask} == {Side.SELL}
    assert not any(":make:" in o.key for o in no_bid + no_ask)


def test_one_stale_leg_blocks_the_pair():
    assert pairs({"A": seen(0.60, 0.70), "B": seen(0.50, 0.55, at=NOW - 60)}) == []
