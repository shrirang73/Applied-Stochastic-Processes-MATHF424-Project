"""Shared building blocks: one-step-ahead predictive distributions.

Every return model exposes ``predictive(returns, start)`` which returns the
distribution of r_t given r_0..r_{t-1} for t = start..n-1, with parameters held
fixed. This is what lets us score models *out of sample* (log score, VaR, PIT)
on exactly the same footing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


class Predictive:
    """A sequence of univariate predictive distributions, one per time step."""

    def logpdf(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def cdf(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def __len__(self) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def ppf(self, q: float, lo: float = -1.0, hi: float = 1.0, iters: int = 60) -> np.ndarray:
        """Quantile at level ``q`` for every step, by vectorised bisection on the cdf."""
        n = len(self)
        a = np.full(n, lo)
        b = np.full(n, hi)
        for _ in range(iters):
            m = 0.5 * (a + b)
            below = self.cdf(m) < q
            a = np.where(below, m, a)
            b = np.where(below, b, m)
        return 0.5 * (a + b)


@dataclass
class NormalMixturePredictive(Predictive):
    """sum_k w[t,k] N(mean[t,k], sd[t,k]^2). Covers GBM (K=1), Merton and the HMM."""

    weights: np.ndarray
    means: np.ndarray
    sds: np.ndarray

    def __post_init__(self) -> None:
        self.weights = np.atleast_2d(self.weights)
        self.means = np.atleast_2d(self.means)
        self.sds = np.atleast_2d(self.sds)

    def __len__(self) -> int:
        return max(self.weights.shape[0], self.means.shape[0], self.sds.shape[0])

    def _broadcast_x(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return x.reshape(-1, 1)

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        x = self._broadcast_x(x)
        comp = stats.norm.logpdf(x, self.means, self.sds) + np.log(np.maximum(self.weights, 1e-300))
        return np.logaddexp.reduce(comp, axis=1)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        x = self._broadcast_x(x)
        return np.sum(self.weights * stats.norm.cdf(x, self.means, self.sds), axis=1)


@dataclass
class StudentTPredictive(Predictive):
    """mean[t] + sd[t] * z with z a unit-variance Student-t(nu). Used by GARCH-t."""

    means: np.ndarray
    sds: np.ndarray
    nu: float

    def __len__(self) -> int:
        return len(self.sds)

    @property
    def _scale(self) -> np.ndarray:
        return self.sds * np.sqrt((self.nu - 2.0) / self.nu)

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        return stats.t.logpdf(np.asarray(x), self.nu, loc=self.means, scale=self._scale)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return stats.t.cdf(np.asarray(x), self.nu, loc=self.means, scale=self._scale)

    def ppf(self, q: float, **_: float) -> np.ndarray:
        return self.means + self._scale * stats.t.ppf(q, self.nu)


def aic(loglik: float, k: int) -> float:
    return 2 * k - 2 * loglik


def bic(loglik: float, k: int, n: int) -> float:
    return k * np.log(n) - 2 * loglik
