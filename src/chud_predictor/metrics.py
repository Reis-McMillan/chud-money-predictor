"""Day-level uncertainty. Markets inside a day share a regime, so days are the unit that is resampled."""

from __future__ import annotations

import numpy as np


def bootstrap_ratio(num: np.ndarray, den: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """CI of sum(num)/sum(den) when the rows (days) are resampled with replacement.
    num, den: (D, K) per-day totals -> (lo (K,), hi (K,))."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    D = num.shape[0]
    if D == 0 or n_boot <= 0:
        return np.full(num.shape[1], np.nan), np.full(num.shape[1], np.nan)
    W = np.random.default_rng(seed).multinomial(D, np.full(D, 1.0 / D), size=n_boot).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (W @ num) / (W @ den)
    return np.nanquantile(stat, alpha / 2, axis=0), np.nanquantile(stat, 1 - alpha / 2, axis=0)
