# 🎯 Bayesian A/B Testing — and Why "Just Use Bayes" Doesn't Solve Peeking

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![NumPy](https://img.shields.io/badge/Built%20with-NumPy%20%7C%20SciPy%20%7C%20pandas-orange)
![Tests](https://img.shields.io/badge/tests-23%20passing-brightgreen)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)

A from-scratch Bayesian A/B testing toolkit — Beta-Binomial conjugate models,
probability-to-be-best, and expected-loss decision rules — plus a **simulation
study of the optional-stopping ("peeking") problem** that checks a common
claim head-on: *"Bayesian tests let you peek at results without penalty."*

The simulation shows that claim is false in general. Peeking inflates the
false-decision rate for a naive Bayesian expected-loss rule almost as badly
as it does for a repeatedly-checked p-value — and a **fixed** Bayesian
decision threshold isn't automatically calibrated to any particular
false-positive rate either. Bayesian methods change *what number you compute*,
not whether stopping-rule discipline still matters.

<p align="center">
  <img src="reports/figures/false_positive_rates.png" width="70%">
</p>

---

## 🎯 What this project demonstrates

| Skill | Where |
|---|---|
| Bayesian inference from first principles | Beta-Binomial conjugate updating, closed-form posteriors |
| Decision theory | Probability-to-be-best & expected-loss via Monte Carlo |
| Experimental design / statistical rigor | A simulation study that measures, not assumes, calibration |
| Skepticism of a popular but wrong claim | Quantifying *how much* peeking hurts each paradigm |
| Clean, tested, reproducible code | Modular `src/`, 23 unit tests, deterministic seeded simulations |

---

## 🔑 Headline result

**Setup:** two variants with an identical true conversion rate (10% vs. 10% —
i.e. there is truly no winner). 2,000 simulated experiments per method,
1,500 observations/arm, checked every 75 observations if "peeking" is allowed.
A decision counts as a **false positive** since no true difference exists.

| Stopping rule | False-decision rate | Mean sample size at decision |
|---|---:|---:|
| Frequentist z-test, single look at n | **4.2%** | 1,500 |
| Bayesian expected loss, single look at n | **19.3%** | 1,500 |
| Frequentist z-test, checked every 75 obs | **23.4%** | 1,262 |
| Bayesian expected loss, checked every 75 obs | **48.4%** | 1,079 |

Two findings, not one:

1. **Peeking inflates both paradigms.** Continuous monitoring roughly
   **multiplies the frequentist false-positive rate by 5.5×** (4.2% → 23.4%)
   and **the Bayesian one by 2.5×** (19.3% → 48.4%). A Bayesian decision rule
   is not immune to optional stopping just because it isn't a p-value.
2. **A fixed Bayesian threshold has no intrinsic false-positive-rate
   guarantee.** The `loss_threshold = 0.0005` used here was chosen as "I don't
   care about a true difference smaller than 5 basis points" — a business
   judgment call, not a calibrated error rate. At *this* sample size and base
   rate it happens to imply a **19.3%** false-decision rate at a single fixed
   look, nearly 4× the frequentist analogue's 4.2%. Unlike a frequentist
   alpha, a loss threshold's implied error rate depends on n and the base
   rate, and **must be checked by simulation** (exactly what `run_study` does)
   rather than assumed.

The practical takeaway: **fix your sample size and decision rule in advance,
whichever paradigm you use** — or, if you truly need continuous monitoring,
use a method designed for it (group-sequential boundaries, always-valid
p-values / confidence sequences, or mixture-SPRT Bayes factors), not a naive
threshold checked on every new data point.

<p align="center">
  <img src="reports/figures/decision_trace.png" width="80%">
</p>

> ⚠️ **Under a real effect**, sequential monitoring *is* genuinely useful for
> stopping early — see the efficiency study below. The point above is
> specifically about the **null**: peeking creates false winners out of pure
> noise, in both paradigms, unless you correct for it.

---

## ⚡ Efficiency, when there really is a winner

Same four methods, but now B genuinely beats A (10% vs. 13%, a real 30%
relative lift). 1,000 simulated experiments, up to 3,000 obs/arm.

| Stopping rule | Detects a winner | Detects the *correct* winner | Mean sample size |
|---|---:|---:|---:|
| Frequentist z-test, fixed n | 96.2% | 96.2% | 3,000 |
| Bayesian expected loss, fixed n | 99.3% | 99.3% | 3,000 |
| Frequentist z-test, peeking | 97.9% | 96.9% | 868 |
| Bayesian expected loss, peeking | 99.8% | 98.4% | **609** |

This is the honest other half of the story: when a real effect exists,
continuous monitoring reaches a correct decision **3–5× faster** on average
than waiting for a fixed sample size, with power *higher* than the fixed
design (some experiments that would end inconclusive at a truncated fixed n
have already crossed the threshold earlier). Sequential monitoring is a real
efficiency win — it is the *false-positive* side, not the *power* side, where
its cost shows up.

<p align="center">
  <img src="reports/figures/efficiency_comparison.png" width="65%">
</p>

---

## 🧮 Methodology

**Model (`src/beta_binomial.py`)** — a `BetaBinomial(alpha, beta)` dataclass:
closed-form conjugate posterior update (`Beta(1,1)` prior → `Beta(1+s, 1+f)`
posterior), mean/variance, equal-tailed credible intervals via `scipy.stats`,
and `prob_greater_than` for pairwise comparison.

**Decision rules (`src/decision.py`)** — joint Monte Carlo sampling across
variants gives `probability_to_be_best` (P each variant has the highest true
rate) and `expected_loss` (expected regret, in rate points, of choosing each
variant). `recommend()` declares a winner only once its expected loss drops
below a caller-specified threshold — the decision-theoretically correct
stopping rule (Stucchio, 2015; Scott, 2015), used *here* specifically to show
its false-positive behavior still needs calibration.

**Simulation study (`src/simulation.py`)** — `run_study` replays identical
simulated Bernoulli streams through all four stopping rules (fixed/peeking ×
frequentist/Bayesian) so that differences in outcome are attributable to the
stopping rule alone, not to sampling noise between methods. Frequentist
significance uses a standard pooled two-proportion z-test.

**Figures (`src/plots.py`)** — posterior densities, a sequential-monitoring
trace (P(best) and expected loss over time for one experiment), and bar
charts comparing false-positive rate and sample-size efficiency across
methods.

---

## 🚀 Quickstart

```bash
git clone https://github.com/<your-username>/bayesian-ab-testing.git
cd bayesian-ab-testing
pip install -r requirements.txt
python run.py          # regenerates every figure and table under reports/
pytest                 # 23 tests, ~20s
```

```python
from src.beta_binomial import BetaBinomial
from src.decision import recommend

a = BetaBinomial().update(successes=120, trials=1000)   # 12.0% observed
b = BetaBinomial().update(successes=145, trials=1000)   # 14.5% observed

winner, losses = recommend({"A": a, "B": b}, loss_threshold=0.0005)
print(winner, losses)
```

---

## 📁 Project layout

```
src/
  beta_binomial.py   # conjugate Beta-Binomial model
  decision.py        # probability-to-be-best, expected loss, recommend()
  simulation.py       # peeking-problem simulation study (4 stopping rules)
  plots.py            # all report figures
tests/                 # 23 pytest unit tests
run.py                 # end-to-end demo; regenerates reports/
reports/                # generated figures + CSVs (committed for viewing)
```

---

## ⚠️ Limitations & honest caveats

- The simulation study uses **synthetic Bernoulli data** with known true
  rates — this isolates the stopping-rule effect cleanly, but real traffic
  has non-stationarity (day-of-week effects, novelty effects) that this
  study does not model.
- `loss_threshold = 0.0005` and `alpha = 0.05` are illustrative choices, not
  universal recommendations — the whole point of the headline result is that
  such thresholds must be calibrated per use case, not assumed.
- The "peeking" schedule here is a fixed check interval; real dashboards are
  often checked at irregular, human-driven intervals, which behaves similarly
  but isn't identical.
- This project does not implement a corrected sequential method (e.g. an
  always-valid confidence sequence or a properly designed group-sequential
  test) — it demonstrates *why* one is needed, not how to build one.

---

## 📜 License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Provenance /
copy-detection watermark: see [WATERMARK.md](WATERMARK.md).
