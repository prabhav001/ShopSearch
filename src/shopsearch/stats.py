"""Confidence intervals and significance tests for comparing systems.

Rules used across the project:

* Every reported metric is a mean over queries with a 95% percentile-bootstrap CI over queries.
* Every comparison of two systems is paired on the same queries: bootstrap CI of the mean
  difference, plus a two-sided paired randomization (sign-flip) test.
* Anything trained is run with several seeds (default 3). Report the mean over seeds with a
  t-interval across seeds, and the query-bootstrap CI of the seed-averaged per-query scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

DEFAULT_BOOT = 10_000


@dataclass(frozen=True)
class Interval:
    mean: float
    lo: float
    hi: float
    n: int
    level: float = 0.95

    def fmt(self, digits: int = 4) -> str:
        return f"{self.mean:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"

    def __str__(self) -> str:
        return self.fmt()


def _clean(values: Sequence[float] | np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    return x[~np.isnan(x)]


def _boot_means(x: np.ndarray, n_boot: int, seed: int, batch: int = 500) -> np.ndarray:
    """Means of n_boot resamples of x (with replacement), computed in batches to bound memory."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for start in range(0, n_boot, batch):
        b = min(batch, n_boot - start)
        idx = rng.integers(0, x.size, size=(b, x.size))
        out[start : start + b] = x[idx].mean(axis=1)
    return out


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    level: float = 0.95,
    n_boot: int = DEFAULT_BOOT,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap CI of the mean over queries. NaNs (undefined queries) are dropped."""
    x = _clean(values)
    if x.size == 0:
        raise ValueError("no finite values")
    means = _boot_means(x, n_boot, seed)
    a = (1 - level) / 2
    return Interval(float(x.mean()), *np.quantile(means, [a, 1 - a]).tolist(), x.size, level)


def paired_bootstrap(
    baseline: Sequence[float] | np.ndarray,
    system: Sequence[float] | np.ndarray,
    level: float = 0.95,
    n_boot: int = DEFAULT_BOOT,
    seed: int = 0,
) -> Interval:
    """CI of mean(system - baseline) over the same queries (pairs with a NaN are dropped)."""
    a = np.asarray(baseline, dtype=float)
    b = np.asarray(system, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same shape (same queries, same order)")
    return bootstrap_ci(b - a, level=level, n_boot=n_boot, seed=seed)


def randomization_test(
    baseline: Sequence[float] | np.ndarray,
    system: Sequence[float] | np.ndarray,
    n_perm: int = DEFAULT_BOOT,
    seed: int = 0,
    batch: int = 500,
) -> float:
    """Two-sided paired randomization (sign-flip) test of mean difference; returns a p-value.

    Under H0 the two systems are exchangeable per query, so each difference keeps or flips its
    sign with probability 1/2. The +1 terms keep the p-value valid (never exactly 0).
    """
    d = np.asarray(system, dtype=float) - np.asarray(baseline, dtype=float)
    d = d[~np.isnan(d)]
    observed = abs(d.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, n_perm, batch):
        b = min(batch, n_perm - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(b, d.size))
        extreme += int((np.abs((signs * d).mean(axis=1)) >= observed - 1e-15).sum())
    return (extreme + 1) / (n_perm + 1)


def seed_interval(per_seed_means: Sequence[float], level: float = 0.95) -> Interval:
    """t-interval of a metric across training seeds (each value = one seed's mean over queries)."""
    x = _clean(per_seed_means)
    if x.size < 2:
        raise ValueError("need at least 2 seeds for a seed interval")
    half = sps.t.ppf((1 + level) / 2, df=x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return Interval(float(x.mean()), float(x.mean() - half), float(x.mean() + half), x.size, level)


def seeds_by_queries(
    matrix: np.ndarray, level: float = 0.95, n_boot: int = DEFAULT_BOOT, seed: int = 0
) -> dict[str, Interval]:
    """Summarise a (n_seeds, n_queries) matrix of per-query scores.

    Returns ``seeds``: t-interval across seed means (training noise) and ``queries``: bootstrap CI
    over queries of the seed-averaged scores (test-set sampling noise).
    """
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError("expected a (n_seeds, n_queries) matrix")
    return {
        "seeds": seed_interval(np.nanmean(m, axis=1), level),
        "queries": bootstrap_ci(np.nanmean(m, axis=0), level, n_boot, seed),
    }
