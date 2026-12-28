import numpy as np

from chud_predictor.metrics import bootstrap_ratio


def test_bootstrap_is_deterministic_and_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    num, den = rng.normal(5, 2, (40, 1)), np.full((40, 1), 10.0)
    lo, hi = bootstrap_ratio(num, den)
    assert lo < num.sum() / den.sum() < hi
    assert np.array_equal(bootstrap_ratio(num, den)[0], lo)
    assert np.isnan(bootstrap_ratio(num[:0], den[:0])[0]).all()
