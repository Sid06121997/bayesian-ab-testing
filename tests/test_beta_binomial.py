# Bayesian A/B Testing Toolkit  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): BABT-SID-FFFD212E085F5DF4

"""Unit tests for the Beta-Binomial conjugate model."""
import numpy as np
import pytest

from src.beta_binomial import BetaBinomial


def test_uniform_prior_is_beta_1_1():
    model = BetaBinomial()
    assert model.alpha == 1.0
    assert model.beta == 1.0
    assert model.mean == pytest.approx(0.5)


def test_rejects_nonpositive_params():
    with pytest.raises(ValueError):
        BetaBinomial(alpha=0.0, beta=1.0)
    with pytest.raises(ValueError):
        BetaBinomial(alpha=1.0, beta=-1.0)


def test_update_matches_conjugate_formula():
    prior = BetaBinomial(alpha=1.0, beta=1.0)
    posterior = prior.update(successes=7, trials=20)
    assert posterior.alpha == pytest.approx(1.0 + 7)
    assert posterior.beta == pytest.approx(1.0 + 13)


def test_update_rejects_invalid_counts():
    model = BetaBinomial()
    with pytest.raises(ValueError):
        model.update(successes=-1, trials=10)
    with pytest.raises(ValueError):
        model.update(successes=11, trials=10)


def test_mean_converges_toward_true_rate_with_more_data():
    true_rate = 0.3
    rng = np.random.default_rng(42)
    model = BetaBinomial()
    small = model.update(int(rng.binomial(50, true_rate)), 50)
    large = model.update(int(rng.binomial(50_000, true_rate)), 50_000)
    assert abs(large.mean - true_rate) < abs(small.mean - true_rate) + 0.05
    assert large.std < small.std


def test_credible_interval_contains_mean_and_shrinks_with_data():
    small = BetaBinomial().update(30, 100)
    large = BetaBinomial().update(3000, 10000)
    lo_s, hi_s = small.credible_interval(0.95)
    lo_l, hi_l = large.credible_interval(0.95)
    assert lo_s <= small.mean <= hi_s
    assert lo_l <= large.mean <= hi_l
    assert (hi_l - lo_l) < (hi_s - lo_s)


def test_sample_shape_and_range():
    rng = np.random.default_rng(0)
    model = BetaBinomial(5, 10)
    draws = model.sample(1000, rng)
    assert draws.shape == (1000,)
    assert np.all((draws >= 0) & (draws <= 1))
    assert draws.mean() == pytest.approx(model.mean, abs=0.05)


def test_prob_greater_than_is_near_one_for_clearly_superior_variant():
    rng = np.random.default_rng(1)
    strong = BetaBinomial().update(800, 1000)
    weak = BetaBinomial().update(200, 1000)
    p = strong.prob_greater_than(weak, n_samples=50_000, rng=rng)
    assert p > 0.999


def test_prob_greater_than_is_near_half_for_identical_variants():
    rng = np.random.default_rng(2)
    a = BetaBinomial().update(500, 1000)
    b = BetaBinomial().update(500, 1000)
    p = a.prob_greater_than(b, n_samples=50_000, rng=rng)
    assert 0.4 < p < 0.6
