# Bayesian A/B Testing Toolkit  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): BABT-SID-FFFD212E085F5DF4

"""
Simulation study of the "peeking problem" (optional stopping): checking a
test's result repeatedly and stopping as soon as it looks significant
inflates the false-positive rate, for *both* frequentist p-value tests and,
to a lesser but non-zero extent, naive Bayesian decision rules.

Four stopping strategies are compared under identical simulated data streams:

* ``fixed_frequentist``  -- two-proportion z-test, looked at once at n.
* ``peeking_frequentist`` -- same z-test, checked every `check_every`
  observations, stopping the instant p < alpha.
* ``fixed_bayesian``     -- Beta-Binomial expected-loss decision rule
  (see `decision.py`), looked at once at n.
* ``peeking_bayesian``   -- same decision rule, checked continuously.

Each trial replays the *same* underlying Bernoulli streams across all four
methods, so differences in outcome are attributable to the stopping rule,
not to sampling noise between methods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.beta_binomial import BetaBinomial
from src.decision import recommend

METHOD_NAMES = (
    "fixed_frequentist",
    "peeking_frequentist",
    "fixed_bayesian",
    "peeking_bayesian",
)


def two_proportion_z_test(x_a: int, n_a: int, x_b: int, n_b: int) -> float:
    """Two-sided p-value for a pooled two-proportion z-test."""
    if n_a == 0 or n_b == 0:
        return 1.0
    p_a, p_b = x_a / n_a, x_b / n_b
    p_pool = (x_a + x_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    if se == 0:
        return 1.0
    z = (p_a - p_b) / se
    return float(2 * (1 - stats.norm.cdf(abs(z))))


def _checkpoints(n_per_arm: int, check_every: int) -> list[int]:
    cps = list(range(check_every, n_per_arm, check_every))
    if not cps or cps[-1] != n_per_arm:
        cps.append(n_per_arm)
    return cps


def simulate_one_trial(p_a: float, p_b: float, n_per_arm: int, check_every: int,
                        alpha: float, loss_threshold: float,
                        rng: np.random.Generator, bayes_mc_samples: int = 20_000
                        ) -> dict[str, dict]:
    """Replay one pair of simulated Bernoulli streams through all four methods."""
    obs_a = rng.binomial(1, p_a, size=n_per_arm)
    obs_b = rng.binomial(1, p_b, size=n_per_arm)
    cum_a = np.cumsum(obs_a)
    cum_b = np.cumsum(obs_b)
    checkpoints = _checkpoints(n_per_arm, check_every)

    results: dict[str, dict] = {}

    # -- fixed-horizon frequentist: single look at n_per_arm -----------------
    x_a_f, x_b_f = int(cum_a[-1]), int(cum_b[-1])
    p_val = two_proportion_z_test(x_a_f, n_per_arm, x_b_f, n_per_arm)
    results["fixed_frequentist"] = {
        "declared": p_val < alpha,
        "stop_n": n_per_arm,
        "winner": "A" if x_a_f / n_per_arm > x_b_f / n_per_arm else "B",
    }

    # -- peeking frequentist: check every `check_every`, stop at first p<alpha
    declared, stop_n, winner = False, n_per_arm, None
    for n in checkpoints:
        x_a, x_b = int(cum_a[n - 1]), int(cum_b[n - 1])
        if two_proportion_z_test(x_a, n, x_b, n) < alpha:
            declared, stop_n = True, n
            winner = "A" if x_a / n > x_b / n else "B"
            break
    results["peeking_frequentist"] = {"declared": declared, "stop_n": stop_n, "winner": winner}

    # -- fixed-horizon bayesian: single look at n_per_arm ---------------------
    model_a = BetaBinomial().update(x_a_f, n_per_arm)
    model_b = BetaBinomial().update(x_b_f, n_per_arm)
    win, _ = recommend({"A": model_a, "B": model_b}, loss_threshold=loss_threshold,
                        n_samples=bayes_mc_samples, rng=rng)
    results["fixed_bayesian"] = {"declared": win is not None, "stop_n": n_per_arm, "winner": win}

    # -- peeking bayesian: check every `check_every` ---------------------------
    declared, stop_n, winner = False, n_per_arm, None
    for n in checkpoints:
        x_a, x_b = int(cum_a[n - 1]), int(cum_b[n - 1])
        model_a = BetaBinomial().update(x_a, n)
        model_b = BetaBinomial().update(x_b, n)
        win, _ = recommend({"A": model_a, "B": model_b}, loss_threshold=loss_threshold,
                            n_samples=bayes_mc_samples, rng=rng)
        if win is not None:
            declared, stop_n, winner = True, n, win
            break
    results["peeking_bayesian"] = {"declared": declared, "stop_n": stop_n, "winner": winner}

    return results


def run_study(p_a: float, p_b: float, n_trials: int, n_per_arm: int, check_every: int = 50,
              alpha: float = 0.05, loss_threshold: float = 0.0005, seed: int = 0,
              bayes_mc_samples: int = 20_000) -> pd.DataFrame:
    """
    Run `n_trials` independent simulated experiments through all four stopping
    methods and summarize, per method:

    * ``decision_rate``  -- fraction of trials that declared *some* winner
      (false-positive rate when p_a == p_b; power when p_a != p_b).
    * ``mean_stop_n``    -- average sample size (per arm) at the decision.
    * ``correct_rate``   -- fraction of trials that declared the *true*
      better arm (NaN when p_a == p_b, since there is no true winner).
    """
    rng = np.random.default_rng(seed)
    true_better = "A" if p_a > p_b else ("B" if p_b > p_a else None)

    records = {m: {"declared": [], "stop_n": [], "correct": []} for m in METHOD_NAMES}
    for _ in range(n_trials):
        trial = simulate_one_trial(p_a, p_b, n_per_arm, check_every, alpha, loss_threshold,
                                    rng, bayes_mc_samples=bayes_mc_samples)
        for m in METHOD_NAMES:
            r = trial[m]
            records[m]["declared"].append(r["declared"])
            records[m]["stop_n"].append(r["stop_n"])
            if true_better is None:
                records[m]["correct"].append(np.nan)
            else:
                records[m]["correct"].append(bool(r["declared"] and r["winner"] == true_better))

    rows = []
    for m in METHOD_NAMES:
        declared = np.asarray(records[m]["declared"], dtype=bool)
        stop_n = np.asarray(records[m]["stop_n"], dtype=float)
        correct = np.asarray(records[m]["correct"], dtype=float)
        rows.append({
            "method": m,
            "decision_rate": declared.mean(),
            "mean_stop_n": stop_n.mean(),
            "correct_rate": np.nan if true_better is None else np.nanmean(correct),
        })
    return pd.DataFrame(rows).set_index("method")
