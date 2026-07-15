# Bayesian A/B Testing Toolkit  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): BABT-SID-FFFD212E085F5DF4

"""
Decision-theoretic evaluation of two or more Beta-Binomial variants.

Rather than a p-value, a Bayesian test reports:

* **Probability to be best** -- P(variant i has the highest true rate),
  estimated by Monte Carlo joint sampling of every variant's posterior.
* **Expected loss** -- the expected regret (in absolute conversion-rate
  points) of *choosing* variant i, i.e. E[max(0, best-other - i)]. This is
  the quantity a "stop the test" decision should threshold on: it accounts
  for both how likely a variant is to be worse *and* by how much, which a
  probability-to-be-best number alone does not.
"""
from __future__ import annotations

import numpy as np

from src.beta_binomial import BetaBinomial


def _joint_samples(variants: dict[str, BetaBinomial], n_samples: int,
                    rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {name: model.sample(n_samples, rng) for name, model in variants.items()}


def probability_to_be_best(variants: dict[str, BetaBinomial], n_samples: int = 100_000,
                            rng: np.random.Generator | None = None) -> dict[str, float]:
    """P(variant is the one with the highest true success rate), per variant."""
    if len(variants) < 2:
        raise ValueError("need at least two variants to compare")
    rng = rng or np.random.default_rng()
    samples = _joint_samples(variants, n_samples, rng)
    names = list(samples.keys())
    stacked = np.vstack([samples[name] for name in names])  # (n_variants, n_samples)
    winner_idx = np.argmax(stacked, axis=0)
    counts = np.bincount(winner_idx, minlength=len(names))
    return {name: float(counts[i] / n_samples) for i, name in enumerate(names)}


def expected_loss(variants: dict[str, BetaBinomial], n_samples: int = 100_000,
                   rng: np.random.Generator | None = None) -> dict[str, float]:
    """Expected regret of choosing each variant, in absolute rate points."""
    if len(variants) < 2:
        raise ValueError("need at least two variants to compare")
    rng = rng or np.random.default_rng()
    samples = _joint_samples(variants, n_samples, rng)
    names = list(samples.keys())
    stacked = np.vstack([samples[name] for name in names])  # (n_variants, n_samples)
    best_per_draw = np.max(stacked, axis=0)
    losses = {}
    for i, name in enumerate(names):
        regret = best_per_draw - stacked[i]
        losses[name] = float(np.mean(regret))
    return losses


def recommend(variants: dict[str, BetaBinomial], loss_threshold: float = 0.0005,
              n_samples: int = 100_000, rng: np.random.Generator | None = None
              ) -> tuple[str | None, dict[str, float]]:
    """
    Recommend a winning variant if its expected loss is below `loss_threshold`
    (a caring-about-this-much-or-less rule -- e.g. 0.0005 means "I don't care
    about a true difference smaller than 5 basis points of conversion rate").

    Returns (winner_or_None, expected_loss_per_variant). `winner_or_None` is
    None when no variant's expected loss has dropped below the threshold yet,
    i.e. the test should keep running.
    """
    rng = rng or np.random.default_rng()
    losses = expected_loss(variants, n_samples=n_samples, rng=rng)
    best_name = min(losses, key=losses.get)
    if losses[best_name] < loss_threshold:
        return best_name, losses
    return None, losses
