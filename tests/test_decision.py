# Bayesian A/B Testing Toolkit  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): BABT-SID-FFFD212E085F5DF4

"""Unit tests for probability-to-be-best, expected loss, and the recommend rule."""
import numpy as np
import pytest

from src.beta_binomial import BetaBinomial
from src.decision import expected_loss, probability_to_be_best, recommend


def test_probability_to_be_best_sums_to_one():
    rng = np.random.default_rng(0)
    variants = {
        "A": BetaBinomial().update(100, 1000),
        "B": BetaBinomial().update(120, 1000),
        "C": BetaBinomial().update(90, 1000),
    }
    probs = probability_to_be_best(variants, n_samples=50_000, rng=rng)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(0.0 <= p <= 1.0 for p in probs.values())


def test_probability_to_be_best_favors_clear_winner():
    rng = np.random.default_rng(1)
    variants = {
        "A": BetaBinomial().update(800, 1000),
        "B": BetaBinomial().update(200, 1000),
    }
    probs = probability_to_be_best(variants, n_samples=50_000, rng=rng)
    assert probs["A"] > 0.999


def test_probability_to_be_best_requires_two_variants():
    with pytest.raises(ValueError):
        probability_to_be_best({"A": BetaBinomial()})


def test_expected_loss_is_near_zero_for_dominant_variant():
    rng = np.random.default_rng(2)
    variants = {
        "A": BetaBinomial().update(900, 1000),
        "B": BetaBinomial().update(100, 1000),
    }
    losses = expected_loss(variants, n_samples=50_000, rng=rng)
    assert losses["A"] < 1e-3
    assert losses["B"] > losses["A"]


def test_expected_loss_is_symmetric_for_identical_variants():
    rng = np.random.default_rng(3)
    variants = {
        "A": BetaBinomial().update(500, 1000),
        "B": BetaBinomial().update(500, 1000),
    }
    losses = expected_loss(variants, n_samples=50_000, rng=rng)
    assert losses["A"] == pytest.approx(losses["B"], abs=0.005)


def test_recommend_declares_no_winner_on_thin_data():
    rng = np.random.default_rng(4)
    variants = {
        "A": BetaBinomial().update(6, 10),
        "B": BetaBinomial().update(4, 10),
    }
    winner, losses = recommend(variants, loss_threshold=0.0005, n_samples=20_000, rng=rng)
    assert winner is None
    assert set(losses) == {"A", "B"}


def test_recommend_declares_winner_on_clear_large_sample_difference():
    rng = np.random.default_rng(5)
    variants = {
        "A": BetaBinomial().update(1200, 10_000),
        "B": BetaBinomial().update(900, 10_000),
    }
    winner, losses = recommend(variants, loss_threshold=0.0005, n_samples=50_000, rng=rng)
    assert winner == "A"
