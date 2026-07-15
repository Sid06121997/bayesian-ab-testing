# Bayesian A/B Testing Toolkit  ·  Copyright (c) 2026 Siddharth Dwivedi
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# Origin fingerprint (do not remove): BABT-SID-FFFD212E085F5DF4

"""Matplotlib figures for the README and demo report."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.beta_binomial import BetaBinomial

_COLORS = {"A": "#4C72B0", "B": "#DD8452"}


def plot_posteriors(variants: dict[str, BetaBinomial], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.linspace(0, 1, 2000)
    for name, model in variants.items():
        color = _COLORS.get(name, None)
        ax.plot(x, model.pdf(x), label=f"{name}  (mean={model.mean:.3%})", color=color, lw=2)
        ax.fill_between(x, model.pdf(x), alpha=0.15, color=color)
    ax.set_xlim(0, min(1.0, max(m.mean for m in variants.values()) * 4))
    ax.set_xlabel("true conversion rate")
    ax.set_ylabel("posterior density")
    ax.set_title("Posterior belief about each variant's conversion rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_decision_trace(trace: pd.DataFrame, path: Path) -> None:
    """trace has columns: n, prob_b_best, expected_loss_b (indexed by look number)."""
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    axes[0].plot(trace["n"], trace["prob_b_best"], color="#55A868", lw=2)
    axes[0].axhline(0.95, color="gray", ls="--", lw=1, label="95% reference")
    axes[0].set_ylabel("P(B is best)")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="lower right")
    axes[0].set_title("Sequential monitoring of a single simulated experiment")

    axes[1].plot(trace["n"], trace["expected_loss_b"], color="#C44E52", lw=2)
    axes[1].set_ylabel("expected loss of choosing B")
    axes[1].set_xlabel("observations per arm")
    axes[1].set_yscale("log")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_false_positive_comparison(results_df: pd.DataFrame, path: Path,
                                    title: str = "False-positive rate by stopping rule") -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    order = ["fixed_frequentist", "fixed_bayesian", "peeking_frequentist", "peeking_bayesian"]
    df = results_df.loc[[m for m in order if m in results_df.index]]
    colors = ["#4C72B0" if "fixed" in m else "#C44E52" for m in df.index]
    bars = ax.bar(range(len(df)), df["decision_rate"], color=colors)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([m.replace("_", "\n") for m in df.index])
    ax.set_ylabel("rate of declaring a winner")
    ax.axhline(0.05, color="gray", ls="--", lw=1, label="nominal alpha = 0.05")
    ax.set_title(title)
    ax.legend()
    for bar, val in zip(bars, df["decision_rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.1%}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_efficiency_comparison(results_df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    order = ["fixed_frequentist", "fixed_bayesian", "peeking_frequentist", "peeking_bayesian"]
    df = results_df.loc[[m for m in order if m in results_df.index]]
    colors = ["#4C72B0" if "fixed" in m else "#55A868" for m in df.index]
    bars = ax.bar(range(len(df)), df["mean_stop_n"], color=colors)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([m.replace("_", "\n") for m in df.index])
    ax.set_ylabel("mean sample size per arm at decision")
    ax.set_title("Sample-size efficiency under a real effect")
    for bar, val in zip(bars, df["mean_stop_n"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 5, f"{val:.0f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
