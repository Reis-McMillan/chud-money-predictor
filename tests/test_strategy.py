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
