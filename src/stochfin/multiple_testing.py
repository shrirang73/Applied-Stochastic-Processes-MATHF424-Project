"""Multiple-testing checks for strategy backtests.

Trying many configurations and reporting the best one inflates its Sharpe ratio:
even with no skill at all, the best of N tries looks good. Two corrections:

* Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014): the probability that the
  true Sharpe ratio exceeds the *expected maximum* Sharpe ratio of N unskilled
  trials, allowing for sample length, skewness and fat tails.
* Hansen's (2005) test for Superior Predictive Ability (SPA): is any configuration's
  expected return above the benchmark's, accounting for the search over all of them?
  The null distribution comes from the Politis-Romano stationary bootstrap, which
  resamples blocks of days and so keeps the dependence in daily returns.

All Sharpe ratios here are per period (daily); multiply by sqrt(252) to annualise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe(returns: np.ndarray | pd.Series) -> float:
    """Per-period Sharpe ratio: mean over standard deviation."""
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else 0.0


def probabilistic_sharpe_ratio(returns: np.ndarray | pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > sr_benchmark) from the sample Sharpe, its length, skewness and kurtosis.

    PSR = Phi((SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + (g4 - 1) / 4 SR^2)),
    with g3 the skewness and g4 the (non-excess) kurtosis of the returns.
    """
    r = np.asarray(returns, dtype=float)
    sr = sharpe(r)
    g3 = float(stats.skew(r))
    g4 = float(stats.kurtosis(r, fisher=False))
    var = max(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2, 1e-12)
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(len(r) - 1) / np.sqrt(var)))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected largest Sharpe ratio among n_trials unskilled strategies whose Sharpe estimates have this variance."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sharpe_variance) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe_ratio(returns: np.ndarray | pd.Series, trial_sharpes: np.ndarray) -> tuple[float, float]:
    """(DSR, SR0): the PSR of ``returns`` against SR0, the expected best Sharpe of all the trials run."""
    trials = np.asarray(trial_sharpes, dtype=float)
    sr0 = expected_max_sharpe(len(trials), float(trials.var(ddof=1)) if len(trials) > 1 else 0.0)
    return probabilistic_sharpe_ratio(returns, sr0), sr0


def stationary_bootstrap(n: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano resampling indices, shape (n_boot, n).

    Each resample is a chain of blocks that start at random days and have geometric
    lengths with mean ``mean_block``; the series is wrapped around at its end.
    """
    p = 1.0 / mean_block
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_boot)
    restart = rng.random((n_boot, n)) < p
    fresh = rng.integers(0, n, (n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


@dataclass
class SPAResult:
    statistic: float  # largest studentised mean excess return (0 if none is positive)
    pvalue: float  # Hansen's consistent p-value (the one to report)
    pvalue_lower: float  # liberal bound: only models doing better than the benchmark are re-centred
    pvalue_upper: float  # conservative bound: every model re-centred (White's reality check, studentised)
    best: str  # the model with the largest studentised excess return


def spa_test(
    excess: pd.DataFrame, n_boot: int = 2000, mean_block: float = 10.0, rng: np.random.Generator | None = None
) -> SPAResult:
    """Hansen's SPA test of H0: no column has a positive expected value.

    Each column holds one strategy's per-period performance minus the benchmark's
    (with a cash benchmark, simply its daily returns).
    """
    rng = rng or np.random.default_rng(0)
    d = excess.to_numpy(dtype=float)
    n, k = d.shape
    dbar = d.mean(axis=0)
    idx = stationary_bootstrap(n, n_boot, mean_block, rng)
    boot = np.empty((n_boot, k))
    for i in range(0, n_boot, 100):  # chunks keep memory small
        boot[i : i + 100] = d[idx[i : i + 100]].mean(axis=1)
    omega = np.sqrt(n) * boot.std(axis=0, ddof=1)  # standard deviation of sqrt(n) * mean
    omega = np.where(omega > 0, omega, np.inf)
    tstats = np.sqrt(n) * dbar / omega
    statistic = max(0.0, float(tstats.max()))

    # Re-centre the bootstrap means. A model whose mean is clearly negative keeps it, so it cannot
    # inflate the null distribution of the maximum (lower and consistent versions).
    threshold = -omega / np.sqrt(n) * np.sqrt(2.0 * np.log(np.log(n)))
    centres = {
        "lower": np.maximum(dbar, 0.0),
        "consistent": np.where(dbar >= threshold, dbar, 0.0),
        "upper": dbar,
    }
    pvalues = {}
    for name, g in centres.items():
        t_boot = np.maximum(0.0, (np.sqrt(n) * (boot - g) / omega).max(axis=1))
        pvalues[name] = float((t_boot >= statistic).mean())
    return SPAResult(statistic, pvalues["consistent"], pvalues["lower"], pvalues["upper"], str(excess.columns[int(np.argmax(tstats))]))
