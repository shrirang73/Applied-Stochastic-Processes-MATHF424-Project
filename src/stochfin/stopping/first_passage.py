"""First-passage (barrier-hitting) probabilities for GBM.

With X_t = log(S_t / S_0) a Brownian motion with drift nu = mu - sigma^2/2,
the probability of touching level b > 0 before T is (reflection principle with
a Girsanov change of measure):

    P(tau_b <= T) = Phi((-b + nu T) / (sigma sqrt T))
                  + exp(2 nu b / sigma^2) Phi((-b - nu T) / (sigma sqrt T)).

The 2024 report used 2 P(Z > |a| / sqrt t), which holds only for a driftless,
unit-volatility Brownian motion with the barrier measured in those units.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

BGK_BETA = 0.5825971579390106  # -zeta(1/2)/sqrt(2 pi): Broadie-Glasserman-Kou continuity correction


def hit_probability(
    s0: float | np.ndarray,
    barrier: float | np.ndarray,
    mu: float | np.ndarray,
    sigma: float | np.ndarray,
    T: float | np.ndarray,
    monitor_dt: float | None = None,
) -> np.ndarray:
    """P(S touches ``barrier`` at some time in [0, T]) under GBM(mu, sigma).

    If ``monitor_dt`` is given the barrier is only checked at that spacing (e.g. daily
    closes) and the Broadie-Glasserman-Kou shift makes the continuous formula accurate.
    """
    s0, barrier, mu, sigma, T = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (s0, barrier, mu, sigma, T)))
    b = np.log(barrier / s0)
    if monitor_dt is not None:
        b = b + np.sign(b) * BGK_BETA * sigma * np.sqrt(monitor_dt)
    nu = mu - 0.5 * sigma**2
    sd = sigma * np.sqrt(T)
    up = b > 0
    # Map a lower barrier onto an upper one by reflecting X -> -X.
    bb = np.where(up, b, -b)
    nn = np.where(up, nu, -nu)
    term1 = stats.norm.cdf((-bb + nn * T) / sd)
    log_term2 = 2 * nn * bb / sigma**2 + stats.norm.logcdf((-bb - nn * T) / sd)
    p = term1 + np.exp(np.minimum(log_term2, 0.0))
    p = np.where(bb <= 0, 1.0, np.clip(p, 0.0, 1.0))
    return p if p.ndim else float(p)


def first_passage_density(t: np.ndarray, b: float, nu: float, sigma: float) -> np.ndarray:
    """Density of tau_b (inverse Gaussian when nu points towards b; defective otherwise)."""
    t = np.asarray(t, dtype=float)
    return np.abs(b) / (sigma * np.sqrt(2 * np.pi * t**3)) * np.exp(-((b - nu * t) ** 2) / (2 * sigma**2 * t))


def mc_hit_probability(log_paths: np.ndarray, b: float, sigma: float, dt: float, bridge: bool = True) -> float:
    """Monte Carlo hitting probability from simulated log-price paths starting at 0.

    With ``bridge=True`` each step adds the exact Brownian-bridge probability of an
    excursion across ``b`` between grid points, so the estimate is unbiased for
    continuous monitoring even on a coarse grid.
    """
    x = log_paths if b > 0 else -log_paths
    b = abs(b)
    hit_on_grid = (x >= b).any(axis=1)
    if not bridge:
        return float(hit_on_grid.mean())
    gap0 = np.maximum(b - x[:, :-1], 0.0)
    gap1 = np.maximum(b - x[:, 1:], 0.0)
    p_cross = np.exp(-2 * gap0 * gap1 / (sigma**2 * dt))
    survive = np.prod(1 - p_cross, axis=1)
    return float(np.where(hit_on_grid, 1.0, 1 - survive).mean())


def realized_hits(prices: np.ndarray, barrier_mult: float, horizon: int) -> np.ndarray:
    """For each start index t, did the close touch S_t * barrier_mult within ``horizon`` days?

    Returns an array of length len(prices) - horizon (later starts have no complete window).
    """
    p = np.asarray(prices, dtype=float)
    n = len(p) - horizon
    windows = np.lib.stride_tricks.sliding_window_view(p[1:], horizon)[:n]
    target = p[:n, None] * barrier_mult
    if barrier_mult >= 1:
        return (windows >= target).any(axis=1)
    return (windows <= target).any(axis=1)
