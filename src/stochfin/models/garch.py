"""GARCH(1,1) with Student-t innovations, fitted by maximum likelihood.

    r_t = mu + e_t,   e_t = sqrt(h_t) z_t,   z_t ~ t_nu (unit variance)
    h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}

Re-parameterised for the optimiser as persistence p = alpha + beta in (0, 1),
ARCH share a = alpha / p, and long-run variance v = omega / (1 - p).
The variance recursion is a first-order linear filter, so it runs vectorised
through ``scipy.signal.lfilter`` instead of a Python loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, signal, special

from .base import StudentTPredictive
from .gbm import DT

SCALE = 100.0


def _variance_path(e: np.ndarray, omega: float, alpha: float, beta: float, h0: float) -> np.ndarray:
    """h_0 = h0, h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}; returns h for t = 0..n (n+1 values)."""
    u = omega + alpha * e**2
    tail, _ = signal.lfilter([1.0], [1.0, -beta], u, zi=[beta * h0])
    return np.concatenate([[h0], tail])


def _t_logpdf(e: np.ndarray, h: np.ndarray, nu: float) -> np.ndarray:
    return (
        special.gammaln((nu + 1) / 2)
        - special.gammaln(nu / 2)
        - 0.5 * np.log(np.pi * (nu - 2) * h)
        - (nu + 1) / 2 * np.log1p(e**2 / ((nu - 2) * h))
    )


@dataclass
class GARCH:
    mu: float  # per-step mean return
    omega: float
    alpha: float
    beta: float
    nu: float
    h0: float  # variance used to start the recursion
    dt: float = DT
    loglik: float = float("nan")
    n_obs: int = 0

    n_params = 5
    name = "GARCH(1,1)-t"

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_vol(self) -> float:
        """Annualised unconditional volatility."""
        return float(np.sqrt(self.omega / (1 - self.persistence) / self.dt))

    @property
    def half_life_days(self) -> float:
        """Days for a volatility shock to decay by half."""
        return float(np.log(0.5) / np.log(self.persistence))

    @classmethod
    def fit(cls, returns: np.ndarray, dt: float = DT) -> "GARCH":
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        x = r * SCALE
        var0 = x.var()

        def unpack(theta: np.ndarray) -> tuple[float, float, float, float, float]:
            mu, p, a, log_v, log_nu_m2 = theta
            v = np.exp(log_v)
            return mu, v * (1 - p), a * p, (1 - a) * p, 2.0 + np.exp(log_nu_m2)

        def nll(theta: np.ndarray) -> float:
            mu, omega, alpha, beta, nu = unpack(theta)
            e = x - mu
            h = _variance_path(e[:-1], omega, alpha, beta, var0)
            return -_t_logpdf(e, h, nu).sum()

        bounds = [(-2, 2), (0.0, 0.9995), (0.0, 1.0), (np.log(var0 / 20), np.log(var0 * 20)), (np.log(0.1), np.log(100))]
        best = None
        for p0, a0, nu0 in [(0.97, 0.08, 6.0), (0.90, 0.15, 4.0), (0.99, 0.05, 10.0)]:
            th0 = np.array([x.mean(), p0, a0, np.log(var0), np.log(nu0 - 2)])
            res = optimize.minimize(nll, th0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        mu, omega, alpha, beta, nu = unpack(best.x)
        return cls(
            mu=mu / SCALE,
            omega=omega / SCALE**2,
            alpha=alpha,
            beta=beta,
            nu=nu,
            h0=var0 / SCALE**2,
            dt=dt,
            loglik=float(-best.fun + len(x) * np.log(SCALE)),
            n_obs=len(x),
        )

    def conditional_variance(self, returns: np.ndarray, h0: float | None = None) -> np.ndarray:
        """h_t for t = 0..n: h_t depends only on returns before t; h_n is the next-day forecast."""
        e = np.asarray(returns, dtype=float) - self.mu
        return _variance_path(e, self.omega, self.alpha, self.beta, self.h0 if h0 is None else h0)

    def conditional_vol(self, returns: np.ndarray) -> np.ndarray:
        """Annualised conditional volatility aligned with ``returns`` (no look-ahead)."""
        return np.sqrt(self.conditional_variance(returns)[:-1] / self.dt)

    def predictive(self, returns: np.ndarray, start: int) -> StudentTPredictive:
        h = self.conditional_variance(returns)[start:-1]
        return StudentTPredictive(np.full(len(h), self.mu), np.sqrt(h), self.nu)

    def variance_forecast(self, h_next: float, horizon: int) -> np.ndarray:
        """E[h_{t+k}] for k = 1..horizon given the one-step forecast h_next."""
        v = self.omega / (1 - self.persistence)
        k = np.arange(horizon)
        return v + self.persistence**k * (h_next - v)

    def simulate_returns(self, h_next: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_t(self.nu, size=(n_paths, n_steps)) * np.sqrt((self.nu - 2) / self.nu)
        out = np.empty((n_paths, n_steps))
        h = np.full(n_paths, h_next)
        for t in range(n_steps):
            e = np.sqrt(h) * z[:, t]
            out[:, t] = self.mu + e
            h = self.omega + self.alpha * e**2 + self.beta * h
        return out

    def simulate(self, s0: float, h_next: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        r = self.simulate_returns(h_next, n_steps, n_paths, rng)
        return s0 * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(r, axis=1)], axis=1))
