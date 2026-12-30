import numpy as np
import pytest

from chud_predictor.strategy import Policy, hold, quotes


def events(bid, ask, ms=None):  # noqa: ANN001
    n = len(bid)
    return {"ts": np.array(ms if ms is not None else range(n), dtype=np.int64) * 1000, "bid": np.array(bid), "ask": np.array(ask), "bid_size": np.array([100] * n), "ask_size": np.array([300] * n)}


def test_hold_switches_at_two_thresholds_and_starts_off():
    e = np.array([0.5, 1.2, 0.5, -0.1, 0.5, 1.0, np.nan, 0.5])[:, None]
    assert hold(e, 0.0, 1.0)[:, 0].tolist() == [False, True, True, False, False, True, False, False]
    assert hold(e, 0.5, 0.5)[:, 0].tolist() == [True, True, True, False, True, True, False, True]


def test_oracle_pulls_the_side_that_will_be_hit():
    e = events([400, 400, 400, 390, 390], [410, 410, 410, 400, 410], ms=[0, 10, 60, 100, 300])
    q = quotes(Policy("oracle", horizon=50), e)
    assert q[:, 0].tolist() == [True, True, False, True, True]          # the bid drops at 100 ms
    assert q[:, 1].tolist() == [True, True, True, True, True]           # the ask only rises at 300 ms
    assert quotes(Policy("oracle", horizon=250), e)[:, 1].tolist() == [True, True, True, False, True]


def test_oracle_matches_brute_force():
    rng = np.random.default_rng(0)
    e = events(400 + rng.integers(-3, 4, 300), 420 + rng.integers(-3, 4, 300), ms=np.cumsum(rng.integers(1, 20, 300)))
    q = quotes(Policy("oracle", horizon=100), e)
    for i in range(300):
        j = (e["ts"] >= e["ts"][i]) & (e["ts"] <= e["ts"][i] + 100_000)
        assert q[i, 0] == (e["bid"][j].min() >= e["bid"][i]) and q[i, 1] == (e["ask"][j].max() <= e["ask"][i])


def test_model_policy_uses_the_expected_edge_per_side():
    e = events([400] * 4, [410] * 4)
    f = np.array([[0.0], [-6.0], [6.0], [np.nan]])
    assert quotes(Policy("model", threshold=0.0), e, f).tolist() == [[True, True], [False, True], [True, False], [False, False]]
    assert quotes(Policy("imbalance", 0.3), e).tolist() == [[False, True]] * 4
    assert quotes(Policy("index", 1.0), e, index_ret=np.array([0, -2, 2, 0.5])).tolist() == [[True, True], [False, True], [True, False], [True, True]]
    with pytest.raises(ValueError):
        quotes(Policy("nope"), e)


def test_pull_takes_the_best_price_away_after_trades_eat_the_level():
    import numpy as np

    from chud_predictor.strategy import pull

    ms = 1000
    e = {"ts": np.array([0, 10, 12, 20, 2000]) * ms, "bid": np.array([500] * 5), "ask": np.array([520] * 5),
         "bid_size": np.array([1000, 700, 700, 700, 700]), "ask_size": np.array([1000] * 5)}
    # A yes seller takes 300 of the 1000 at the 50c yes bid at 10 ms; a yes buyer takes 10 of the no bid.
    trades = {"ts": np.array([10, 10]) * ms, "price": np.array([500, 520]), "size": np.array([300, 10]), "taker_yes": np.array([False, True])}
    q = np.ones((5, 2), bool)
    out = pull(e, trades, q, 0.2, 5, 15)
    assert out[:, 0].tolist() == [True, False, False, False, True]      # 300 / 1000 >= 20%: off from 10 ms to 25 ms
    assert out[:, 1].all()                                              # 10 / 1010 is too little
    prices = np.stack([np.array([500, 500, 490, 500, 500]), np.zeros(5, int)], 1)
    out = pull(e, trades, prices, 0.2, 5, 15)
    assert out[:, 0].tolist() == [500, 0, 490, 0, 500]                  # a deeper order is left alone


def test_an_entry_needs_more_gain_to_start_than_to_stay_and_keeps_to_its_band():
    from chud_predictor.strategy import exit_prices

    e = events([400] * 6 + [950], [410] * 6 + [960])
    fill = np.full((7, 2, 2), 0.5)
    value = np.zeros((7, 2, 2))
    value[:, 0, 0] = [1.0, 3.0, 5.0, 1.0, -1.0, 3.0, 9.0]             # gain at the best price: half of this
    plain = exit_prices(e, fill, value)
    assert plain[:, 0].tolist() == [400, 400, 400, 400, 0, 400, 950] and not plain[:, 1].any()
    # Sent only at a gain of 2, kept while above zero, and sent again only at 2.
    assert exit_prices(e, fill, value, place=2.0)[:, 0].tolist() == [0, 0, 400, 400, 0, 0, 950]
    assert exit_prices(e, fill, value, band=(100, 900))[:, 0].tolist() == [400, 400, 400, 400, 0, 400, 0]


def test_the_taker_fee_is_rounded_up_to_a_hundredth_of_a_cent():
    from types import SimpleNamespace

    from chud_predictor.strategy import score

    # One contract of yes bought at 42 cents by a forced sale: 7% of 0.42 x 0.58 is 1.7052 cents, charged as 1.71.
    fills = {"ts": np.array([0]), "side": np.array([0]), "price": np.array([420]), "size": np.array([100]), "taker": np.array([True]), "orders": 1, "cancels": 0, "rejects": 0, "resting": (0, 0)}
    s = score(SimpleNamespace(yes_won=True), events([420], [430]), fills)
    assert s["fees"] == pytest.approx(0.0171) and s["settle"] == pytest.approx(0.58 - 0.0171)
