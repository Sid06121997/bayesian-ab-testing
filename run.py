# Bayesian A/B Testing Toolkit  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): BABT-SID-FFFD212E085F5DF4

"""
End-to-end demo: run one illustrative experiment through the Bayesian
decision rule, then run the peeking-problem simulation study (false-positive
inflation under the null, and detection power / sample-size efficiency under
a real effect) and save all figures and result tables under `reports/`.

Usage:
    python run.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.beta_binomial import BetaBinomial
from src.decision import expected_loss, probability_to_be_best
from src.plots import (
    plot_decision_trace,
    plot_efficiency_comparison,
    plot_false_positive_comparison,
    plot_posteriors,
)
from src.simulation import run_study

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def illustrative_experiment(seed: int = 2026) -> None:
    """Simulate one experiment with a real 20% relative lift and monitor it
    sequentially, exactly as a practitioner watching a live dashboard would."""
    print("\n=== Illustrative experiment: does variant B beat baseline A? ===")
    p_a_true, p_b_true = 0.10, 0.12
    n_per_arm, check_every, mc = 6000, 150, 20_000
    rng = np.random.default_rng(seed)

    obs_a = rng.binomial(1, p_a_true, size=n_per_arm)
    obs_b = rng.binomial(1, p_b_true, size=n_per_arm)
    cum_a, cum_b = np.cumsum(obs_a), np.cumsum(obs_b)

    checkpoints = list(range(check_every, n_per_arm + 1, check_every))
    rows = []
    for n in checkpoints:
        model_a = BetaBinomial().update(int(cum_a[n - 1]), n)
        model_b = BetaBinomial().update(int(cum_b[n - 1]), n)
        probs = probability_to_be_best({"A": model_a, "B": model_b}, n_samples=mc, rng=rng)
        losses = expected_loss({"A": model_a, "B": model_b}, n_samples=mc, rng=rng)
        rows.append({"n": n, "prob_b_best": probs["B"], "expected_loss_b": losses["B"]})
    trace = pd.DataFrame(rows)
    trace.to_csv("reports/decision_trace.csv", index=False)
    plot_decision_trace(trace, FIG_DIR / "decision_trace.png")

    final_a = BetaBinomial().update(int(cum_a[-1]), n_per_arm)
    final_b = BetaBinomial().update(int(cum_b[-1]), n_per_arm)
    plot_posteriors({"A": final_a, "B": final_b}, FIG_DIR / "posteriors.png")

    print(f"True rates: A={p_a_true:.1%}, B={p_b_true:.1%} (B has a real 20% relative lift)")
    print(f"Observed after {n_per_arm}/arm: A={final_a.mean:.2%}, B={final_b.mean:.2%}")
    print(f"Final P(B is best) = {trace['prob_b_best'].iloc[-1]:.3f}")
    print(f"Final expected loss of choosing B = {trace['expected_loss_b'].iloc[-1]:.5f}")


def false_positive_study() -> pd.DataFrame:
    print("\n=== Simulation study 1/2: false-positive rate under the null (A == B) ===")
    t0 = time.time()
    df = run_study(p_a=0.10, p_b=0.10, n_trials=2000, n_per_arm=1500, check_every=75,
                    alpha=0.05, loss_threshold=0.0005, seed=1, bayes_mc_samples=8_000)
    df.to_csv("reports/false_positive_study.csv")
    plot_false_positive_comparison(df, FIG_DIR / "false_positive_rates.png")
    print(df[["decision_rate", "mean_stop_n"]].round(4))
    print(f"({time.time() - t0:.0f}s, {2000} simulated trials/method)")
    return df


def power_and_efficiency_study() -> pd.DataFrame:
    print("\n=== Simulation study 2/2: power & efficiency under a real effect (A=10%, B=13%) ===")
    t0 = time.time()
    df = run_study(p_a=0.10, p_b=0.13, n_trials=1000, n_per_arm=3000, check_every=100,
                    alpha=0.05, loss_threshold=0.0005, seed=2, bayes_mc_samples=8_000)
    df.to_csv("reports/power_study.csv")
    plot_efficiency_comparison(df, FIG_DIR / "efficiency_comparison.png")
    print(df.round(4))
    print(f"({time.time() - t0:.0f}s, {1000} simulated trials/method)")
    return df


if __name__ == "__main__":
    illustrative_experiment()
    fp_df = false_positive_study()
    power_df = power_and_efficiency_study()
    print("\nAll figures written to reports/figures/, tables to reports/*.csv")
