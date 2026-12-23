"""Markov regime-switching returns (Gaussian hidden Markov model).

A hidden Markov chain S_t on {0..K-1} with transition matrix P picks the regime;
given S_t = k, r_t ~ N(mean_k, sd_k^2). Parameters are fitted with the EM
(Baum-Welch) algorithm using scaled forward-backward recursions. States are
ordered by volatility, so state 0 is the calm regime and state K-1 the turbulent one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .base import NormalMixturePredictive
from .gbm import DT

SCALE = 100.0


def _forward(x: np.ndarray, pi: np.ndarray, P: np.ndarray, means: np.ndarray, sds: np.ndarray):
    B = stats.norm.pdf(x[:, None], means, sds) + 1e-300
    T, K = B.shape
    alpha = np.empty((T, K))
    c = np.empty(T)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ P) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c, B


def _backward(P: np.ndarray, B: np.ndarray, c: np.ndarray) -> np.ndarray:
    T, K = B.shape
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (B[t + 1] * beta[t + 1]) / c[t + 1]
    return beta


@dataclass
class RegimeSwitching:
    P: np.ndarray  # transition matrix, P[i, j] = Pr(S_{t+1}=j | S_t=i)
    means: np.ndarray  # per-step mean return in each regime
    sds: np.ndarray  # per-step sd in each regime
    pi0: np.ndarray  # initial state distribution
    dt: float = DT
    loglik: float = float("nan")
    n_obs: int = 0
    n_iter: int = 0
    smoothed: np.ndarray = field(default_factory=lambda: np.empty((0, 0)), repr=False)

    name = "Markov regime-switching"

    @property
    def k(self) -> int:
        return len(self.means)

    @property
    def n_params(self) -> int:
        return self.k * (self.k - 1) + 2 * self.k

    @property
    def stationary(self) -> np.ndarray:
        w, v = np.linalg.eig(self.P.T)
        s = np.real(v[:, np.argmin(np.abs(w - 1))])
        return s / s.sum()

    @property
    def expected_durations(self) -> np.ndarray:
        """Mean sojourn time (days) in each regime: geometric with parameter 1 - P_ii."""
        return 1.0 / (1.0 - np.diag(self.P))

    @property
    def annual_vols(self) -> np.ndarray:
        return self.sds / np.sqrt(self.dt)

    @property
    def annual_drifts(self) -> np.ndarray:
        return self.means / self.dt

    @classmethod
    def fit(
        cls,
        returns: np.ndarray,
        k: int = 2,
        n_init: int = 4,
        max_iter: int = 500,
        tol: float = 1e-7,
        seed: int = 0,
        dt: float = DT,
    ) -> "RegimeSwitching":
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        x = r * SCALE
        rng = np.random.default_rng(seed)
        sd_all = x.std()
        best = None
        for init in range(n_init):
            means = np.full(k, x.mean()) + (rng.normal(0, 0.1 * sd_all, k) if init else 0)
            sds = sd_all * np.sort(rng.uniform(0.4, 2.0, k)) if init else sd_all * np.linspace(0.6, 1.8, k)
            stay = rng.uniform(0.9, 0.99, k) if init else np.full(k, 0.97)
            P = np.full((k, k), 0.0)
            for i in range(k):
                P[i] = (1 - stay[i]) / max(k - 1, 1)
                P[i, i] = stay[i]
            pi = np.full(k, 1.0 / k)
            prev = -np.inf
            for it in range(max_iter):
                alpha, c, B = _forward(x, pi, P, means, sds)
                ll = np.log(c).sum()
                beta = _backward(P, B, c)
                gamma = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True)
                xi = P * (alpha[:-1].T @ (B[1:] * beta[1:] / c[1:, None]))
                P = xi / xi.sum(axis=1, keepdims=True)
                pi = gamma[0]
                w = gamma.sum(axis=0)
                means = gamma.T @ x / w
                sds = np.sqrt(np.maximum((gamma * (x[:, None] - means) ** 2).sum(axis=0) / w, (0.05 * sd_all) ** 2))
                if ll - prev < tol * abs(ll):
                    break
                prev = ll
            if best is None or ll > best[0]:
                best = (ll, P.copy(), means.copy(), sds.copy(), pi.copy(), it + 1, gamma.copy())
        ll, P, means, sds, pi, n_iter, gamma = best
        order = np.argsort(sds)
        P = P[np.ix_(order, order)]
        return cls(
            P=P,
            means=means[order] / SCALE,
            sds=sds[order] / SCALE,
            pi0=pi[order],
            dt=dt,
            loglik=float(ll + len(x) * np.log(SCALE)),
            n_obs=len(x),
            n_iter=n_iter,
            smoothed=gamma[:, order],
        )

    def filtered_probs(self, returns: np.ndarray) -> np.ndarray:
        """Pr(S_t = k | r_0..r_t): real-time regime probabilities (no look-ahead)."""
        alpha, _, _ = _forward(np.asarray(returns) * SCALE, self.pi0, self.P, self.means * SCALE, self.sds * SCALE)
        return alpha

    def smoothed_probs(self, returns: np.ndarray) -> np.ndarray:
        """Pr(S_t = k | all data): uses future data, for descriptive plots only."""
        x = np.asarray(returns) * SCALE
        alpha, c, B = _forward(x, self.pi0, self.P, self.means * SCALE, self.sds * SCALE)
        gamma = alpha * _backward(self.P, B, c)
        return gamma / gamma.sum(axis=1, keepdims=True)

    def predictive(self, returns: np.ndarray, start: int) -> NormalMixturePredictive:
        alpha = self.filtered_probs(returns)
        prior = np.vstack([self.stationary[None], alpha[:-1] @ self.P])[start:]
        n = len(prior)
        return NormalMixturePredictive(prior, np.tile(self.means, (n, 1)), np.tile(self.sds, (n, 1)))

    def simulate_returns(
        self, n_steps: int, n_paths: int, rng: np.random.Generator, state_probs: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        probs = self.stationary if state_probs is None else state_probs
        cum = np.cumsum(self.P, axis=1)
        states = np.empty((n_paths, n_steps), dtype=int)
        s = rng.choice(self.k, size=n_paths, p=probs / probs.sum())
        u = rng.random((n_paths, n_steps))
        for t in range(n_steps):
            if t > 0:
                s = (u[:, t, None] > cum[s]).sum(axis=1)
            states[:, t] = s
        r = self.means[states] + self.sds[states] * rng.standard_normal((n_paths, n_steps))
        return r, states
