# Stochastic Models & Optimal Stopping on Indian Equities

[![tests](https://github.com/shrirang73/Applied-Stochastic-Processes-MATHF424-Project/actions/workflows/tests.yml/badge.svg)](https://github.com/shrirang73/Applied-Stochastic-Processes-MATHF424-Project/actions/workflows/tests.yml)

Calibrating stochastic processes to **12 years of NSE data**, testing them **out of sample**, and turning them into
**optimal stopping** decisions: when to enter and exit a mean-reversion trade, when to exercise an American option,
and how likely a price is to touch a level.

Everything is a tested Python package (`src/stochfin`, 43 unit tests). One command rebuilds every table and figure from a
frozen data snapshot.

> Version 2 of a 2024 course project for *Applied Stochastic Processes* (MATH F424). The original notebooks are in
> [`legacy/`](legacy/). Section 1 below explains the bug that invalidated them and what was rebuilt.

## Headline findings

| Question | Answer from the data |
|---|---|
| Does GBM describe NSE returns? | No. Excess kurtosis is 4 to 19 and Jarque-Bera rejects normality for every series. Out of sample, constant-volatility VaR breaks during stress (NIFTY 1% VaR violated on 2.0% of days; the test rejects it). |
| What fixes the density? | GARCH(1,1)-t has the best out-of-sample log score on all 5 series (Diebold-Mariano p < 0.01). Volatility shocks have a half-life of about 22 trading days on NIFTY. |
| Are there market regimes? | Yes, on the index. A 2-state hidden Markov model finds a calm regime (11.7% vol, mean spell 67 days) and a turbulent one (34.9% vol, 9 days). Its forward filter switched to the turbulent regime on 28-Feb-2020, the first large COVID sell-off day. |
| Are first-passage probabilities usable? | With the right inputs. Across 10,765 forecasts per barrier on 23 NSE series, extrapolating a 2-year trailing drift makes forecasts worse and overconfident. GARCH-t is the only model that significantly improves forecasts of a −10% touch. |
| Is the optimal-stopping solver right? | Yes. Its thresholds converge to the Leung-Li continuous-time solution (to 0.01 standard deviations), and Longstaff-Schwartz matches a 2,000-step binomial lattice. |
| Does "optimal" beat a heuristic when trading? | Not by itself. Out of sample, the mean-reversion *speed* of a spread is stable, but its *level* drifts by a median of about 1 standard deviation per half-year. Once that drift is modelled, the optimal bands roughly match the classic ±2σ rule (Sharpe ratio 0.74 vs 0.84, standard error about 0.37). The model-optimal 3σ stop-loss is what destroys value. |

## Contents

1. [The 2024 bug, fixed](#1-the-2024-bug-fixed)
2. [Calibrated models](#2-calibrated-models)
3. [Out-of-sample density and VaR tests](#3-out-of-sample-density-and-var-tests)
4. [Are first-passage probabilities calibrated?](#4-are-first-passage-probabilities-calibrated)
5. [Optimal stopping solvers](#5-optimal-stopping-solvers)
6. [Walk-forward pairs trading](#6-walk-forward-pairs-trading)
7. [Reproduce](#reproduce) · [Layout](#project-layout) · [Tests](#what-the-tests-verify) · [Limitations](#limitations) · [References](#references)

Full tables: [`reports/RESULTS.md`](reports/RESULTS.md). Derivations: [`docs/THEORY.md`](docs/THEORY.md).
Study guide (PDF, every idea explained with the code and results; its numbers are generated from the latest run):
[`docs/guide/guide.pdf`](docs/guide/guide.pdf).

---

## 1. The 2024 bug, fixed

NSE's quote CSVs list the newest day first. The 2024 notebooks never sorted by date, so every series ran **backwards in time**:

| HAL, Nov-2023 to Nov-2024 | 2024 notebooks | Corrected |
|---|--:|--:|
| "Current" price | 2,287.00 (actually 28-Nov-2023) | 4,364.55 (26-Nov-2024) |
| Annualised mean log return | −65.9% | **+65.9%** |
| P(+9.3% within ~25 sessions) | 0.213 | 0.600 |

Three more problems:
- The report's hitting formula $2P(Z>|a|/\sqrt t)$ only applies to a driftless, unit-volatility Brownian motion. The exact GBM formula is in [`first_passage.py`](src/stochfin/stopping/first_passage.py).
- The report's "optimal stopping" result $E[X_T]=E[X_0]$ is the *optional* stopping theorem; nothing was being optimised.
- The LSTM was trained and tested on the same days.

The loaders now sort and assert monotonic dates, and a unit test covers it.

![HAL fan chart](reports/figures/01_hal_fan.png)

Extrapolating the trailing two-year drift (+70% a year) put the one-year median near 8,100. HAL ended near 4,500, at the
bottom edge of the 90% band, and broke below it in the Feb-Mar 2025 sell-off. One picture proves nothing, so section 4
runs the same question on thousands of forecasts.

## 2. Calibrated models

| Process | Course concept | Estimation | Module |
|---|---|---|---|
| Geometric Brownian motion | Brownian motion, Itô's lemma | closed-form MLE | [`gbm.py`](src/stochfin/models/gbm.py) |
| Merton jump-diffusion | compound Poisson process | numerical MLE of a Poisson mixture | [`merton.py`](src/stochfin/models/merton.py) |
| GARCH(1,1)-t | conditional heteroscedasticity | MLE with a vectorised variance filter | [`garch.py`](src/stochfin/models/garch.py) |
| Markov regime switching | Markov chains, hidden Markov models | EM / Baum-Welch with scaled forward-backward recursions | [`regime.py`](src/stochfin/models/regime.py) |
| Ornstein-Uhlenbeck | mean-reverting diffusion | exact AR(1) MLE | [`ou.py`](src/stochfin/models/ou.py) |

Every estimator has a test showing it recovers known parameters from data simulated by the same model.

![NIFTY regimes](reports/figures/02_regimes.png)

On BIC every alternative beats GBM by hundreds of points, with GARCH-t best on all five series. Daily data does not
separate rare jumps from fat tails well: for 3 of 5 stocks the Merton jump intensity runs to its upper bound. That is
itself evidence for stochastic volatility over jumps.

![GARCH volatility](reports/figures/03_garch_vol.png)

## 3. Out-of-sample density and VaR tests

The models are refitted every year on an expanding window; the first four years are used only for training. Each day is
scored with its **one-step-ahead predictive density**, which uses only earlier data.

| Mean log score vs GBM (millinats/day) | NIFTY 50 | HAL | RELIANCE | TCS | HDFCBANK |
|:--|--:|--:|--:|--:|--:|
| Merton | +218* | +64* | +133** | +84** | +208** |
| GARCH-t | **+324\*\*** | **+91\*\*** | **+178\*\*** | **+107\*\*** | **+300\*\*** |
| Regime switching | +196** | +78** | +148** | +81** | +237** |

\* p < 0.05, ** p < 0.01 (Diebold-Mariano, Newey-West variance). Kupiec and Christoffersen VaR tests are in [RESULTS.md](reports/RESULTS.md#3-out-of-sample-density-forecasts-and-var-backtests).

![VaR backtest](reports/figures/04_var_backtest.png)

## 4. Are first-passage probabilities calibrated?

**Set-up.** For each of 23 NSE series, on every 5th trading day once two years of history exist (2017 onwards; 2020 for HAL, listed in 2018):
- Forecast the probability that the close touches **+10%** (or **−10%**) within the next **63 trading days**.
- Use only the trailing two years of data, then record what actually happened.

That gives 10,765 forecasts per barrier. The GBM forecasts use the exact first-passage formula with the
Broadie-Glasserman-Kou correction for daily closes; GARCH-t uses 2,000 simulated paths per forecast.

| Forecaster | +10%: mean forecast<br>(realised 0.462) | +10%<br>Brier | −10%: mean forecast<br>(realised 0.252) | −10%<br>Brier |
|---|--:|--:|--:|--:|
| GBM, trailing 2-year drift | 0.500 | 0.2508 | 0.285 | 0.2011 |
| GBM, zero drift | 0.403 | **0.2423** | 0.361 | 0.2053 |
| GBM, expanding-window drift | 0.487 | 0.2445 | 0.292 | 0.1999 |
| GARCH-t, zero drift (Monte Carlo) | 0.377 | 0.2471 | 0.336 | **0.1979** |
| Empirical frequency of past windows | 0.473 | 0.2606 | 0.244 | 0.2013 |

- **A trailing drift adds noise, not information.** A 2-year drift estimate has a standard error of about ±20% a year. Its confident upside forecasts (above 0.6) come true only about half the time, and its Brier score is worse than zero drift by +0.0085 (95% CI [−0.0002, +0.0177], borderline).
- **Zero drift is biased the other way.** It under-forecasts upside touches (0.40 vs 0.46) and over-forecasts downside touches (0.36 vs 0.25), because the equity premium is real. A drift estimated from all available history removes most of the bias without the noise.
- **Volatility dynamics matter on the downside.** GARCH-t is the only forecaster significantly better than GBM there (ΔBrier −0.0073, 95% CI [−0.0150, −0.0001]). A plausible reason: after a volatility spike, GBM carries the high trailing volatility forward, while GARCH lets it mean-revert.
- **Raw history is worst.** The model-free empirical frequency has the worst upside score: imposing correct structure beats counting past outcomes.

The intervals come from a moving-block bootstrap over dates, since overlapping windows are autocorrelated.

![Hitting calibration](reports/figures/05_hitting_calibration.png)

## 5. Optimal stopping solvers

**OU entry and exit (Leung & Li, 2015).** The OU spread is discretised into a Markov chain using its exact Gaussian
transition. The Bellman equation $V=\max(g, e^{-r\Delta}PV)$ is then solved by **policy iteration**, one linear solve per
step. As the time step shrinks, the solver's thresholds converge to the semi-analytic continuous-time solution:

| Solver | Entry d* (sd) | Exit b* (sd) |
|:--|--:|--:|
| Markov chain, Δ = 1/252 yr (daily) | −1.485 | 1.785 |
| Markov chain, Δ = 1/1008 yr | −1.575 | 1.875 |
| Markov chain, Δ = 1/4032 yr | −1.620 | 1.920 |
| Markov chain, Δ = 1/16128 yr | −1.650 | 1.950 |
| **Leung-Li, continuous time** | **−1.658** | **1.952** |

These are for the M&M/HEROMOTOCO spread (half-life 15 days, cost 15 bp, r = 0.5). The daily-step solution is slightly
tighter than continuous time, as it should be: a trader who can only act once a day captures less of each excursion.

![Value functions](reports/figures/06_ou_value_functions.png)

**American options (Longstaff-Schwartz).** A least-squares Monte Carlo policy, fitted on one set of paths and evaluated
on an independent set, against a 2,000-step CRR lattice:

| American put | European (BS) | CRR lattice | LSM ± s.e. |
|:--|--:|--:|--:|
| S=36, K=40, σ=20%, T=1 (Longstaff-Schwartz case) | 3.844 | 4.487 | 4.477 ± 0.009 |
| S=40, K=40, σ=40%, T=2 | 6.326 | 6.923 | 6.880 ± 0.022 |
| S=44, K=40, σ=20%, T=1 | 1.017 | 1.113 | 1.115 ± 0.007 |
| NIFTY at the money, GARCH vol 18.8%, T=0.5 | 984.1 | 1,068.2 | 1,061.5 ± 4.1 |

LSM is at or slightly below the lattice, as expected: the policy is evaluated on fresh paths with 50 exercise dates
(Bermudan), so the estimate is biased low.

![Put exercise boundary](reports/figures/07_put_boundary.png)

## 6. Walk-forward pairs trading

- **Universe:** 20 large NSE stocks in 4 sectors (banks, IT, auto, FMCG).
- **Formation:** every half-year, a 2-year window selects up to 5 same-sector pairs. Selection uses an Engle-Granger cointegration test (p < 0.05) and an OU half-life between 2 and 40 days, with each stock used at most once.
- **Trading:** the next 6 months, with frozen parameters, 10 bp per leg per trade, and signals at the close applied to the next day's return.
- **Comparison:** both rules trade **the same pairs**, so only the decision rule differs.

| 2017-01 to 2026-11, net of costs | Ann. return | Ann. vol | Sharpe ± s.e. | Max drawdown | β to NIFTY | Trades |
|:--|--:|--:|--:|--:|--:|--:|
| Pre-specified: optimal bands | 0.6% | 4.2% | 0.16 ± 0.32 | −9.6% | 0.05 | 198 |
| Pre-specified: ±2σ rule | 3.0% | 4.1% | 0.73 ± 0.36 | −7.5% | 0.05 | 73 |
| Revised: optimal bands | 3.5% | 4.8% | 0.74 ± 0.36 | −6.6% | 0.06 | 78 |
| Revised: ±2σ rule | 3.3% | 3.9% | 0.84 ± 0.37 | −7.1% | 0.05 | 84 |
| NIFTY 50 buy and hold | 12.5% | 16.3% | 0.80 ± 0.37 | −38.4% | 1.00 | - |

- **Pre-specified** = the plan fixed before any results: formation-period mean, Leung-Li bands with r = 0.5, 3σ stop-loss.
- **Revised** = the spread is measured against a causal 60-day EWMA of itself, with no stop-loss.

**Why the pre-specified version failed.** A stability check on the 62 selected pair-windows:
- The out-of-sample half-life matches the in-sample one (median ratio 1.03).
- But the spread's mean moves by a median of 1.05 stationary standard deviations within six months (more than 1 sd in 52% of windows).
- Spreads spend 14% of trading days beyond 3σ of the formation mean.

The model's *speed* is right and its *level* is stale. Bands at ±1.5σ around a stale mean trap positions, and the 3σ
stop then locks in the loss.

**Ablation** (full grid in [RESULTS.md](reports/RESULTS.md#6-walk-forward-pairs-trading-with-optimal-stopping-bands)):
- Removing the stop raises the optimal rule's Sharpe from 0.16 to 0.58.
- Tracking the moving mean with an EWMA (20 to 120 days) brings it to 0.74–0.80. The ±2σ rule sits at 0.73–0.84 throughout.
- A more impatient discount rate (r = 8) narrows the bands to about 0.6σ and reaches a Sharpe of 0.90. That value was picked after the fact, so it is not evidence.
- At 30 bp per leg, both rules fall to about 0.65.

**Takeaway.** The stopping rule is optimal *for the model*. When it underperforms out of sample, the fix is to model the
misspecification (a moving equilibrium), not to tune thresholds. Either way the book is close to market-neutral
(β ≈ 0.05), and its returns are on total capital, much of which sits idle.

![Pairs equity](reports/figures/08_pairs_equity.png)

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q                          # 43 tests, about 45 s
python scripts/run_all.py          # all figures, reports/RESULTS.md, reports/results.json (about 7 min on a laptop)
python scripts/build_guide.py      # optional: the study guide PDF (needs a LaTeX install such as MiKTeX or TeX Live)
python scripts/fetch_data.py       # optional: refresh the data snapshot from Yahoo Finance
```

The results use the committed snapshot `data/nse_prices.csv`: 23 series, 2015-01-01 to 2026-11-30, adjusted closes.
`requirements-lock.txt` lists the exact package versions used.

## Project layout

```
src/stochfin/
  data.py               download, cache, clean; date-order assertions
  models/               GBM, Merton, GARCH-t, regime switching (HMM), OU; shared predictive densities
  stopping/
    first_passage.py    closed-form GBM hitting probabilities, Brownian-bridge Monte Carlo, BGK correction
    american.py         CRR lattice, Longstaff-Schwartz
    ou_optimal.py       Markov-chain Bellman solver, Leung-Li semi-analytic thresholds, trading bands
  validation.py         rolling out-of-sample scoring, Kupiec, Christoffersen, Diebold-Mariano
  backtest.py           walk-forward pair selection, trading, performance, stability diagnostics
scripts/                fetch_data.py, run_all.py, build_guide.py
tests/                  43 tests (data, models, stopping, backtest, validation, study guide)
reports/                generated figures, RESULTS.md, results.json
docs/THEORY.md          derivations
docs/guide/             study guide: guide.tex (prose), generated/ (numbers and tables), guide.pdf
legacy/                 the original 2024 notebooks and report
```

## What the tests verify

- **Data:** NSE files load in date order (the 2024 bug), duplicates are dropped, and gaps are forward-filled for at most 5 days.
- **Estimators:** each one recovers the parameters of simulated GBM, Merton, GARCH, HMM and OU data.
- **Hitting probabilities:** the closed form equals a Brownian-bridge Monte Carlo (drift up, down and zero; barriers above and below), reduces to the classic reflection formula when the drift is zero, and the BGK correction matches discrete monitoring.
- **American puts:** the lattice reproduces the standard benchmark (4.4867), and Longstaff-Schwartz agrees with the lattice in three cases.
- **Bellman solver:** policy iteration equals value iteration; the Markov-chain thresholds converge to Leung-Li; a Monte Carlo of the optimal policy earns the value function $J(x_0)$.
- **No look-ahead:** shocking future prices leaves past backtest returns, GARCH variances and HMM filters unchanged. Higher costs never raise returns.
- **Validation statistics:** Kupiec and Christoffersen tests reject what they should, and a correctly specified model passes the out-of-sample checks.
- **Study guide:** the generator still builds every number and table the guide uses from the committed `results.json`.

## Limitations

- **Short selling.** Overnight short positions in Indian cash equities are not possible; a real implementation would use single-stock futures (all 20 names are in the F&O segment), adding roll costs and lot-size constraints.
- **Survivorship bias.** The stock universe is today's large caps, chosen with hindsight.
- **Multiple testing.** The "revised" pairs configuration was chosen *after* seeing the ablation on the same period, so only the pre-specified configuration is a clean out-of-sample test. Even then, no Sharpe ratio difference between the rules is statistically significant.
- **Model scope.** American options are priced under risk-neutral GBM only. Pricing under GARCH dynamics would need a risk-neutral GARCH (Duan, 1995); the LSM code already accepts any simulated paths.

## References

- Black & Scholes (1973); Merton (1976), *Option pricing when underlying stock returns are discontinuous*.
- Bollerslev (1986), *Generalized autoregressive conditional heteroskedasticity*.
- Hamilton (1989), *A new approach to the economic analysis of nonstationary time series*.
- Engle & Granger (1987); Gatev, Goetzmann & Rouwenhorst (2006), *Pairs trading*.
- Leung & Li (2015), *Optimal mean reversion trading with transaction costs and stop-loss exit*.
- Longstaff & Schwartz (2001), *Valuing American options by simulation*; Cox, Ross & Rubinstein (1979).
- Broadie, Glasserman & Kou (1997), *A continuity correction for discrete barrier options*.
- Kupiec (1995); Christoffersen (1998); Diebold & Mariano (1995).

---

Original 2024 course project by Pranav Saxena and Shrirang Bhale.
