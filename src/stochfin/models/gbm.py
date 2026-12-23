"""Geometric Brownian motion: dS = mu S dt + sigma S dW.

Log returns over a step dt are i.i.d. N((mu - sigma^2/2) dt, sigma^2 dt), so the
maximum-likelihood estimator is closed form.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .base import NormalMixturePredictive

DT = 1.0 / 252


@dataclass
class GBM:
    mu: float  # annualised drift of S
    sigma: float  # annualised volatility
    dt: float = DT
    n_obs: int = 0
    mu_se: float = float("nan")
    sigma_se: float = float("nan")
    loglik: float = float("nan")

    n_params = 2
    name = "GBM"

    @property
    def nu(self) -> float:
        """Drift of log S (annualised)."""
        return self.mu - 0.5 * self.sigma**2

    @classmethod
    def fit(cls, returns: np.ndarray, dt: float = DT) -> "GBM":
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        n = len(r)
        m, s = r.mean(), r.std(ddof=0)
        sigma = s / np.sqrt(dt)
        mu = m / dt + 0.5 * sigma**2
        # Delta method; the drift is notoriously imprecise: se(mu) ~ sigma / sqrt(years of data).
        mu_se = np.sqrt(s**2 / n) / dt
        sigma_se = sigma / np.sqrt(2 * n)
        ll = stats.norm.logpdf(r, m, s).sum()
        return cls(mu, sigma, dt, n, mu_se, sigma_se, ll)

    def predictive(self, returns: np.ndarray, start: int) -> NormalMixturePredictive:
        n = len(returns) - start
        m = self.nu * self.dt
        s = self.sigma * np.sqrt(self.dt)
        return NormalMixturePredictive(np.ones((n, 1)), np.full((n, 1), m), np.full((n, 1), s))

    def simulate(self, s0: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        return simulate_gbm(s0, self.mu, self.sigma, n_steps, n_paths, rng, self.dt)


def simulate_gbm(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    dt: float = DT,
) -> np.ndarray:
    """Exact simulation. Returns an array of shape (n_paths, n_steps + 1) starting at s0."""
    z = rng.standard_normal((n_paths, n_steps))
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return s0 * np.exp(log_paths)
