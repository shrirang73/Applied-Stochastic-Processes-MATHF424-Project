"""Out-of-sample model validation.

* Rolling (expanding-window) refits and one-step-ahead predictive log scores
* Value-at-Risk backtests: Kupiec unconditional coverage, Christoffersen independence
* Probability integral transform (PIT) uniformity, and a Diebold-Mariano test for
  comparing two models' log scores with a Newey-West variance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats


def kupiec_pof(violations: np.ndarray, alpha: float) -> tuple[float, float]:
    """Proportion-of-failures likelihood-ratio test. Returns (LR statistic, p-value)."""
    v = np.asarray(violations, dtype=bool)
    n, x = len(v), int(v.sum())
    pi = x / n
    ll0 = (n - x) * np.log(1 - alpha) + x * np.log(alpha)
    ll1 = 0.0 if x in (0, n) else (n - x) * np.log(1 - pi) + x * np.log(pi)
    lr = -2 * (ll0 - ll1)
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen_independence(violations: np.ndarray) -> tuple[float, float]:
    """LR test that violations do not cluster (first-order Markov alternative)."""
    v = np.asarray(violations, dtype=int)
    prev, cur = v[:-1], v[1:]
    n00 = np.sum((prev == 0) & (cur == 0))
    n01 = np.sum((prev == 0) & (cur == 1))
    n10 = np.sum((prev == 1) & (cur == 0))
    n11 = np.sum((prev == 1) & (cur == 1))

    def ll(n_a: float, n_b: float, p: float) -> float:
        out = 0.0
        if n_a:
            out += n_a * np.log(1 - p)
        if n_b:
            out += n_b * np.log(p)
        return out

    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    if p in (0.0, 1.0):
        return 0.0, 1.0
    lr = -2 * (ll(n00 + n10, n01 + n11, p) - ll(n00, n01, p01) - ll(n10, n11, p11))
    return float(lr), float(stats.chi2.sf(lr, 1))


def diebold_mariano(score_a: np.ndarray, score_b: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """Test equal predictive accuracy of two log-score series (positive stat: A better)."""
    d = np.asarray(score_a) - np.asarray(score_b)
    n = len(d)
    dc = d - d.mean()
    var = dc @ dc / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        var += 2 * w * (dc[k:] @ dc[:-k]) / n
    if var <= 0:
        return 0.0, 1.0
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


@dataclass
class OOSResult:
    daily: pd.DataFrame  # per-day log score, pit and VaR levels for one model
    refits: list  # fitted model objects, one per refit date


def rolling_oos(
    returns: pd.Series,
    fit: Callable[[np.ndarray], object],
    first_test: int,
    refit_every: int = 252,
    var_levels: tuple[float, ...] = (0.01, 0.05),
) -> OOSResult:
    """Expanding-window refits; parameters are frozen between refits; no look-ahead.

    The model fitted on returns[:start] scores returns[start:start+refit_every] using
    predictive densities that condition only on data before each day.
    """
    r = returns.to_numpy()
    rows = []
    refits = []
    for start in range(first_test, len(r), refit_every):
        end = min(start + refit_every, len(r))
        model = fit(r[:start])
        refits.append(model)
        pred = model.predictive(r[:end], start)
        y = r[start:end]
        block = {"logscore": pred.logpdf(y), "pit": pred.cdf(y)}
        for a in var_levels:
            block[f"var_{a}"] = pred.ppf(a)
        rows.append(pd.DataFrame(block, index=returns.index[start:end]))
    daily = pd.concat(rows)
    daily["ret"] = returns.loc[daily.index]
    return OOSResult(daily, refits)


def summarize_oos(daily: pd.DataFrame, var_levels: tuple[float, ...] = (0.01, 0.05)) -> dict:
    out = {"n_days": len(daily), "mean_logscore": float(daily["logscore"].mean())}
    out["pit_ks_pvalue"] = float(stats.kstest(daily["pit"], "uniform").pvalue)
    for a in var_levels:
        viol = (daily["ret"] < daily[f"var_{a}"]).to_numpy()
        _, p_uc = kupiec_pof(viol, a)
        lr_ind, p_ind = christoffersen_independence(viol)
        lr_uc, _ = kupiec_pof(viol, a)
        out[f"var{int(a * 100)}_rate"] = float(viol.mean())
        out[f"var{int(a * 100)}_kupiec_p"] = p_uc
        out[f"var{int(a * 100)}_indep_p"] = p_ind
        out[f"var{int(a * 100)}_cc_p"] = float(stats.chi2.sf(lr_uc + lr_ind, 2))
    return out
