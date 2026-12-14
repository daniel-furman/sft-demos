"""Paired prompt bootstrap. Inputs must be in identical example order."""

import numpy as np


def bootstrap(before, after, statistic=np.mean):
    a, b = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if a.shape != b.shape or len(a) < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Expected matching finite scores on at least two examples")
    ids = np.random.default_rng(42).integers(len(a), size=(10_000, len(a)))
    estimates = statistic(b[ids], axis=1) - statistic(a[ids], axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return dict(change=float(statistic(b, axis=0) - statistic(a, axis=0)),
                se=float(estimates.std(ddof=1)), low=float(low), high=float(high))
