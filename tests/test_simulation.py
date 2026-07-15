# Bayesian A/B Testing Toolkit  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): BABT-SID-FFFD212E085F5DF4

"""
Unit tests for the peeking-problem simulation study.

Kept small (few hundred trials, a few hundred obs/arm) so the suite runs
quickly; `run.py` uses larger settings for the report-quality figures.
"""
import numpy as np
import pytest

from src.simulation import run_study, simulate_one_trial, two_proportion_z_test


def test_two_proportion_z_test_symmetric_null_gives_large_p_value():
    p = two_proportion_z_test(500, 1000, 500, 1000)
    assert p == pytest.approx(1.0, abs=1e-9)


def test_two_proportion_z_test_large_gap_gives_small_p_value():
    p = two_proportion_z_test(700, 1000, 300, 1000)
    assert p < 1e-6


def test_two_proportion_z_test_handles_zero_denominator():
    assert two_proportion_z_test(0, 0, 5, 10) == 1.0


def test_simulate_one_trial_returns_all_methods_with_valid_fields():
    rng = np.random.default_rng(0)
    trial = simulate_one_trial(p_a=0.12, p_b=0.12, n_per_arm=200, check_every=20,
                                alpha=0.05, loss_threshold=0.0005, rng=rng,
                                bayes_mc_samples=5_000)
    assert set(trial) == {"fixed_frequentist", "peeking_frequentist",
                           "fixed_bayesian", "peeking_bayesian"}
    for method, result in trial.items():
        assert isinstance(result["declared"], (bool, np.bool_))
        assert 0 < result["stop_n"] <= 200


def test_peeking_frequentist_inflates_false_positive_rate_under_null():
    """The core result this project demonstrates: repeated significance
    testing without correction inflates the false-positive rate well above
    the nominal alpha, while a single fixed-horizon look does not."""
    df = run_study(p_a=0.12, p_b=0.12, n_trials=400, n_per_arm=300, check_every=25,
                    alpha=0.05, loss_threshold=0.0005, seed=123, bayes_mc_samples=5_000)
    fixed_fpr = df.loc["fixed_frequentist", "decision_rate"]
    peeking_fpr = df.loc["peeking_frequentist", "decision_rate"]
    assert fixed_fpr < 0.12  # roughly nominal alpha, well below the peeking rate
    assert peeking_fpr > fixed_fpr
    assert peeking_fpr > 0.10  # peeking materially inflates false positives


def test_run_study_correct_rate_is_nan_under_the_null():
    df = run_study(p_a=0.1, p_b=0.1, n_trials=50, n_per_arm=100, check_every=20,
                    seed=7, bayes_mc_samples=2_000)
    assert df["correct_rate"].isna().all()


def test_run_study_detects_true_effect_with_reasonable_power():
    df = run_study(p_a=0.20, p_b=0.10, n_trials=200, n_per_arm=400, check_every=25,
                    seed=99, bayes_mc_samples=5_000)
    assert (df["correct_rate"].dropna() > 0.5).all()
    assert df.loc["peeking_frequentist", "mean_stop_n"] <= df.loc["fixed_frequentist", "mean_stop_n"]
