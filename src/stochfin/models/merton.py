"""Merton (1976) jump-diffusion.

    d log S = (drift) dt + sigma dW + dJ,   J = sum_{i<=N_t} Y_i,
    N_t ~ Poisson(lam t),  Y_i ~ N(mu_j, sigma_j^2)

A one-step log return is a Poisson mixture of normals:
    p(r) = sum_n Pois(n; lam dt) N(r; m + n mu_j, s^2 + n sigma_j^2)
which we maximise numerically (truncating at n = N_MAX jumps per day).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from .base import NormalMixturePredictive
from .gbm import DT

N_MAX = 8
SCALE = 100.0  # optimise on percent returns for better conditioning


@dataclass
class Merton:
    m: float  # per-step drift of the diffusion part of log S
    s: float  # per-step diffusion sd
    lam: float  # jumps per year
    mu_j: float  # mean log jump size
    sigma_j: float  # sd of log jump size
    dt: float = DT
    loglik: float = float("nan")
    n_obs: int = 0

    n_params = 5
    name = "Merton jump-diffusion"

    @property
    def sigma(self) -> float:
        """Annualised diffusion volatility."""
        return self.s / np.sqrt(self.dt)

    @property
    def total_vol(self) -> float:
        """Annualised volatility including jumps."""
        var = self.s**2 + self.lam * self.dt * (self.mu_j**2 + self.sigma_j**2)
        return float(np.sqrt(var / self.dt))

    @property
    def jump_var_share(self) -> float:
        jump_var = self.lam * self.dt * (self.mu_j**2 + self.sigma_j**2)
        return float(jump_var / (jump_var + self.s**2))

    def _components(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = np.arange(N_MAX + 1)
        w = stats.poisson.pmf(n, self.lam * self.dt)
        w = w / w.sum()
        means = self.m + n * self.mu_j
        sds = np.sqrt(self.s**2 + n * self.sigma_j**2)
        return w, means, sds

    def logpdf(self, r: np.ndarray) -> np.ndarray:
        w, means, sds = self._components()
        return NormalMixturePredictive(w[None], means[None], sds[None]).logpdf(r)

    @classmethod
    def fit(cls, returns: np.ndarray, dt: float = DT, seed: int = 0) -> "Merton":
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        x = r * SCALE
        n_comp = np.arange(N_MAX + 1)

        def nll(theta: np.ndarray) -> float:
            m, log_s, log_lamdt, mu_j, log_sj = theta
            s, lamdt, sj = np.exp(log_s), np.exp(log_lamdt), np.exp(log_sj)
            w = stats.poisson.pmf(n_comp, lamdt)
            means = m + n_comp * mu_j
            sds = np.sqrt(s**2 + n_comp * sj**2)
            comp = stats.norm.logpdf(x[:, None], means, sds) + np.log(w + 1e-300)
            return -np.logaddexp.reduce(comp, axis=1).sum()

        sd = x.std()
        # Bounds keep the model identified: jumps must be rarer than 1 in 4 days and
        # bigger than 0.5% so they cannot masquerade as extra diffusion.
        bounds = [
            (-5, 5),
            (np.log(0.05 * sd), np.log(3 * sd)),
            (np.log(1e-4), np.log(0.25)),
            (-15, 15),
            (np.log(0.5), np.log(30)),
        ]
        rng = np.random.default_rng(seed)
        starts = [np.array([x.mean(), np.log(0.8 * sd), np.log(0.05), 0.0, np.log(3 * sd)])]
        for _ in range(5):
            starts.append(
                np.array(
                    [
                        x.mean(),
                        np.log(sd * rng.uniform(0.4, 0.95)),
                        np.log(rng.uniform(0.005, 0.2)),
                        rng.normal(0, sd),
                        np.log(sd * rng.uniform(1.5, 5)),
                    ]
                )
            )
        best = None
        for th0 in starts:
            th0 = np.clip(th0, [b[0] for b in bounds], [b[1] for b in bounds])
            res = optimize.minimize(nll, th0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        m, log_s, log_lamdt, mu_j, log_sj = best.x
        loglik = -best.fun + len(x) * np.log(SCALE)
        return cls(
            m=m / SCALE,
            s=np.exp(log_s) / SCALE,
            lam=np.exp(log_lamdt) / dt,
            mu_j=mu_j / SCALE,
            sigma_j=np.exp(log_sj) / SCALE,
            dt=dt,
            loglik=float(loglik),
            n_obs=len(x),
        )

    def predictive(self, returns: np.ndarray, start: int) -> NormalMixturePredictive:
        n = len(returns) - start
        w, means, sds = self._components()
        return NormalMixturePredictive(
            np.tile(w, (n, 1)), np.tile(means, (n, 1)), np.tile(sds, (n, 1))
        )

    def simulate_returns(self, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        n_jumps = rng.poisson(self.lam * self.dt, size=(n_paths, n_steps))
        jumps = self.mu_j * n_jumps + self.sigma_j * np.sqrt(n_jumps) * rng.standard_normal((n_paths, n_steps))
        return self.m + self.s * rng.standard_normal((n_paths, n_steps)) + jumps

    def simulate(self, s0: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        r = self.simulate_returns(n_steps, n_paths, rng)
        return s0 * np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(r, axis=1)], axis=1))
