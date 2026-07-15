# Bayesian A/B Testing Toolkit  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): BABT-SID-FFFD212E085F5DF4

"""
Beta-Binomial conjugate model for binary-outcome experiments (conversion
rate, click-through rate, retention, etc.).

For a Binomial likelihood with a Beta(alpha, beta) prior on the success
probability p, the posterior after observing `successes` out of `trials`
is exactly Beta(alpha + successes, beta + trials - successes) -- no
sampling or approximation needed for the update itself. Monte Carlo is used
downstream (see `decision.py`) only where more than one variant's posterior
must be compared jointly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class BetaBinomial:
    """A Beta(alpha, beta) belief about a binomial success probability."""

    alpha: float = 1.0
    beta: float = 1.0

    def __post_init__(self) -> None:
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("alpha and beta must be positive")

    @property
    def n_observed(self) -> float:
        """Effective number of observations absorbed since a Beta(1, 1) prior."""
        return self.alpha + self.beta - 2.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    @property
    def std(self) -> float:
        return float(np.sqrt(self.variance))

    def update(self, successes: int, trials: int) -> "BetaBinomial":
        """Return the posterior after observing `successes` out of `trials`."""
        if successes < 0 or trials < 0 or successes > trials:
            raise ValueError("require 0 <= successes <= trials")
        return BetaBinomial(self.alpha + successes, self.beta + (trials - successes))

    def credible_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Equal-tailed credible interval at the given confidence level."""
        tail = (1.0 - level) / 2.0
        lo = stats.beta.ppf(tail, self.alpha, self.beta)
        hi = stats.beta.ppf(1.0 - tail, self.alpha, self.beta)
        return float(lo), float(hi)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return stats.beta.pdf(x, self.alpha, self.beta)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `n` samples of the success probability from this posterior."""
        return rng.beta(self.alpha, self.beta, size=n)

    def prob_greater_than(self, other: "BetaBinomial", n_samples: int = 100_000,
                           rng: np.random.Generator | None = None) -> float:
        """Monte Carlo estimate of P(this variant's true rate > other's)."""
        rng = rng or np.random.default_rng()
        draws_self = self.sample(n_samples, rng)
        draws_other = other.sample(n_samples, rng)
        return float(np.mean(draws_self > draws_other))
