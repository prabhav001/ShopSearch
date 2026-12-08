import numpy as np
import pytest

from shopsearch.stats import (
    bootstrap_ci,
    paired_bootstrap,
    randomization_test,
    seed_interval,
    seeds_by_queries,
)


def test_bootstrap_ci_covers_mean_and_is_reproducible():
    x = np.random.default_rng(1).normal(0.5, 0.2, size=2000)
    ci = bootstrap_ci(x, seed=3)
    assert ci.lo < x.mean() < ci.hi
    # Half-width close to the normal approximation 1.96 * sd / sqrt(n)
    assert (ci.hi - ci.lo) / 2 == pytest.approx(1.96 * x.std() / np.sqrt(x.size), rel=0.1)
    assert bootstrap_ci(x, seed=3) == ci


def test_bootstrap_drops_nan():
    ci = bootstrap_ci([1.0, np.nan, 3.0], n_boot=200)
    assert ci.n == 2 and ci.mean == 2.0


def test_paired_tests_detect_a_real_difference_and_not_a_null_one():
    rng = np.random.default_rng(0)
    base = rng.uniform(size=1000)
    better = base + 0.02 + rng.normal(0, 0.05, size=1000)
    diff = paired_bootstrap(base, better)
    assert diff.lo > 0
    assert randomization_test(base, better, n_perm=2000) < 0.01
    same = base + rng.normal(0, 0.05, size=1000)
    assert randomization_test(base, same, n_perm=2000) > 0.01


def test_paired_shapes_must_match():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0])


def test_seed_interval_t_distribution():
    ci = seed_interval([0.80, 0.82, 0.81])
    # t(0.975, df=2) = 4.303; sd = 0.01; half-width = 4.303 * 0.01 / sqrt(3)
    assert (ci.hi - ci.lo) / 2 == pytest.approx(4.303 * 0.01 / np.sqrt(3), rel=1e-3)
    with pytest.raises(ValueError):
        seed_interval([0.8])


def test_seeds_by_queries_shapes():
    m = np.random.default_rng(0).uniform(size=(3, 500))
    out = seeds_by_queries(m, n_boot=500)
    assert out["seeds"].n == 3 and out["queries"].n == 500
