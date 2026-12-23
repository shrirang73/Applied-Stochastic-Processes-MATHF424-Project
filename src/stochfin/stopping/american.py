"""American options as optimal stopping problems.

* ``binomial_american`` - Cox-Ross-Rubinstein tree, solved by backward induction
  V_n = max(payoff, discounted E[V_{n+1}]) (exact dynamic programming on a lattice).
* ``longstaff_schwartz`` - least-squares Monte Carlo: regress realised discounted
  cash flows on basis functions of the state to estimate the continuation value
  and exercise whenever the immediate payoff is larger. Works for any simulated
  dynamics, which a tree cannot handle beyond simple models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats


def black_scholes_put(s0: float, k: float, r: float, sigma: float, T: float) -> float:
    d1 = (np.log(s0 / k) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(k * np.exp(-r * T) * stats.norm.cdf(-d2) - s0 * stats.norm.cdf(-d1))


def binomial_american(
    s0: float, k: float, r: float, sigma: float, T: float, n: int = 2000, kind: str = "put"
) -> tuple[float, np.ndarray]:
    """Price and early-exercise boundary (critical stock price at each step, NaN if none)."""
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    sign = -1.0 if kind == "put" else 1.0

    def payoff(s: np.ndarray) -> np.ndarray:
        return np.maximum(sign * (s - k), 0.0)

    s = s0 * u ** np.arange(n, -n - 1, -2)
    v = payoff(s)
    boundary = np.full(n + 1, np.nan)
    for step in range(n - 1, -1, -1):
        s = s0 * u ** np.arange(step, -step - 1, -2)
        cont = disc * (p * v[:-1] + (1 - p) * v[1:])
        ex = payoff(s)
        exercise = ex > cont
        v = np.where(exercise, ex, cont)
        if exercise.any():
            boundary[step] = s[exercise].max() if kind == "put" else s[exercise].min()
    return float(v[0]), boundary


def implied_vol_american(price: float, s0: float, k: float, r: float, T: float, n: int = 500) -> float:
    """The constant (GBM) volatility at which the CRR lattice gives this American put price; NaN if none fits."""
    from scipy.optimize import brentq

    def gap(sigma: float) -> float:
        return binomial_american(s0, k, r, sigma, T, n=n)[0] - price

    lo, hi = 1e-3, 2.0
    if not gap(lo) < 0 < gap(hi):  # price at or below exercise value, or above any plausible volatility
        return float("nan")
    return float(brentq(gap, lo, hi, xtol=1e-5))


@dataclass
class LSMResult:
    price: float
    std_error: float
    boundary: np.ndarray  # estimated exercise boundary per time step (NaN where never exercised)
    exercise_times: np.ndarray  # step at which each evaluation path stops (n_steps = held to expiry)


def _laguerre_basis(x: np.ndarray, degree: int) -> np.ndarray:
    cols = [np.ones_like(x)]
    for d in range(1, degree + 1):
        coef = np.zeros(d + 1)
        coef[d] = 1
        cols.append(np.exp(-x / 2) * np.polynomial.laguerre.lagval(x, coef))
    return np.column_stack(cols)


def longstaff_schwartz(
    paths: np.ndarray,
    payoff: Callable[[np.ndarray], np.ndarray],
    r: float,
    dt: float,
    degree: int = 3,
    scale: float = 1.0,
    eval_paths: np.ndarray | None = None,
) -> LSMResult:
    """Least-squares Monte Carlo for a Bermudan/American claim.

    ``paths`` has shape (n_paths, n_steps + 1) and includes the initial state.
    If ``eval_paths`` is given, the exercise rule learned on ``paths`` is applied to
    these independent paths, which gives a low-biased (conservative) price estimate.
    """
    n_paths, n_cols = paths.shape
    n_steps = n_cols - 1
    disc = np.exp(-r * dt)
    coefs: list[np.ndarray | None] = [None] * (n_steps + 1)

    cash = payoff(paths[:, -1])
    for t in range(n_steps - 1, 0, -1):
        cash = cash * disc
        ex = payoff(paths[:, t])
        itm = ex > 0
        if itm.sum() <= degree + 1:
            continue
        X = _laguerre_basis(paths[itm, t] / scale, degree)
        beta, *_ = np.linalg.lstsq(X, cash[itm], rcond=None)
        coefs[t] = beta
        cont = X @ beta
        stop = ex[itm] > cont
        idx = np.flatnonzero(itm)[stop]
        cash[idx] = ex[idx]

    target = paths if eval_paths is None else eval_paths
    m = target.shape[0]
    value = np.zeros(m)
    stopped = np.zeros(m, dtype=bool)
    stop_time = np.full(m, n_steps)
    boundary = np.full(n_steps + 1, np.nan)
    for t in range(1, n_steps + 1):
        s = target[:, t]
        ex = payoff(s)
        if t == n_steps:
            exercise = ~stopped & (ex > 0)
        elif coefs[t] is None:
            continue
        else:
            cont = _laguerre_basis(s / scale, degree) @ coefs[t]
            exercise = ~stopped & (ex > 0) & (ex > cont)
            if exercise.any():
                boundary[t] = s[exercise].max()
        value[exercise] = ex[exercise] * disc**t
        stop_time[exercise] = t
        stopped |= exercise

    immediate = float(payoff(target[:1, 0])[0])
    price = max(immediate, float(value.mean()))
    return LSMResult(price, float(value.std(ddof=1) / np.sqrt(m)), boundary, stop_time)
