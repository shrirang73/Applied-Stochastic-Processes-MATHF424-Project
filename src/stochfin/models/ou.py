"""Ornstein-Uhlenbeck process: dX = theta (mu - X) dt + sigma dW.

The exact discretisation is a Gaussian AR(1):
    X_{t+dt} = mu + (X_t - mu) e^{-theta dt} + eps,
    eps ~ N(0, sigma^2 (1 - e^{-2 theta dt}) / (2 theta))
so the conditional MLE coincides with OLS of X_{t+1} on X_t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .gbm import DT


@dataclass
class OU:
    theta: float  # mean-reversion speed (per year)
    mu: float  # long-run mean
    sigma: float  # instantaneous volatility (per sqrt year)
    dt: float = DT
    loglik: float = float("nan")
    n_obs: int = 0
    b: float = float("nan")  # AR(1) coefficient e^{-theta dt}
    b_se: float = float("nan")

    @property
    def half_life_days(self) -> float:
        return float(np.log(2) / self.theta / self.dt)

    @property
    def stationary_sd(self) -> float:
        return float(self.sigma / np.sqrt(2 * self.theta))

    @property
    def step_sd(self) -> float:
        return float(self.sigma * np.sqrt((1 - np.exp(-2 * self.theta * self.dt)) / (2 * self.theta)))

    @classmethod
    def fit(cls, x: np.ndarray, dt: float = DT) -> "OU":
        x = np.asarray(x, dtype=float)
        x0, x1 = x[:-1], x[1:]
        n = len(x1)
        X = np.column_stack([np.ones(n), x0])
        coef, *_ = np.linalg.lstsq(X, x1, rcond=None)
        a, b = coef
        resid = x1 - X @ coef
        s2 = resid @ resid / n
        cov = s2 * np.linalg.inv(X.T @ X)
        b_se = float(np.sqrt(cov[1, 1]))
        if not 0 < b < 1:
            # No mean reversion in this sample: return a near-random-walk with a tiny theta.
            b = min(max(b, 1e-6), 1 - 1e-6)
        theta = -np.log(b) / dt
        mu = a / (1 - b)
        sigma = np.sqrt(s2 * 2 * theta / (1 - b**2))
        ll = stats.norm.logpdf(resid, 0, np.sqrt(s2)).sum()
        return cls(theta=float(theta), mu=float(mu), sigma=float(sigma), dt=dt, loglik=float(ll), n_obs=n, b=float(b), b_se=b_se)

    def transition_mean_sd(self, x: np.ndarray, dt: float | None = None) -> tuple[np.ndarray, float]:
        dt = self.dt if dt is None else dt
        e = np.exp(-self.theta * dt)
        sd = self.sigma * np.sqrt((1 - e**2) / (2 * self.theta))
        return self.mu + (np.asarray(x) - self.mu) * e, float(sd)

    def simulate(self, x0: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        e = np.exp(-self.theta * self.dt)
        sd = self.step_sd
        out = np.empty((n_paths, n_steps + 1))
        out[:, 0] = x0
        z = rng.standard_normal((n_paths, n_steps))
        for t in range(n_steps):
            out[:, t + 1] = self.mu + (out[:, t] - self.mu) * e + sd * z[:, t]
        return out
