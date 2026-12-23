"""Optimal entry and exit for a mean-reverting (OU) spread.

This is the double optimal stopping problem of Leung & Li (2015), "Optimal
mean reversion trading with transaction costs and stop-loss exit":

    exit:   V(x) = sup_tau  E_x[ e^{-r tau} (X_tau - c) ]
    entry:  J(x) = sup_nu   E_x[ e^{-r nu} (V(X_nu) - X_nu - c) ]

(long the spread; the short side is the same problem for -X). An optional
stop-loss L forces the exit as soon as X <= L.

Numerical method (Markov chain approximation)
--------------------------------------------
The state space is cut into N cells and the exact Gaussian OU transition over
one step is integrated over each cell, giving an N x N stochastic matrix P.
Each stopping problem then becomes the Bellman equation of a discounted Markov
chain,  V = max(g, beta P V),  which we solve exactly by policy iteration
(each step is one linear solve). ``leung_li_thresholds`` evaluates the
continuous-time semi-analytic solution so the two can be checked against each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize, stats

from ..models.ou import OU


def ou_transition_matrix(ou: OU, grid: np.ndarray, dt: float) -> np.ndarray:
    """P[i, j] = Pr(X_{t+dt} in cell j | X_t = grid[i]); tail mass goes to the edge cells."""
    edges = np.concatenate([[-np.inf], 0.5 * (grid[1:] + grid[:-1]), [np.inf]])
    mean, sd = ou.transition_mean_sd(grid, dt)
    cdf = stats.norm.cdf((edges[None, :] - mean[:, None]) / sd)
    P = np.diff(cdf, axis=1)
    return P / P.sum(axis=1, keepdims=True)


def solve_optimal_stopping(
    P: np.ndarray, reward: np.ndarray, beta: float, forced: np.ndarray | None = None, max_iter: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Solve V = max(reward, beta P V) by policy iteration.

    Returns the value function and the boolean stopping region. States in ``forced``
    must stop (e.g. a stop-loss).
    """
    n = len(reward)
    forced = np.zeros(n, dtype=bool) if forced is None else forced
    stop = forced | (reward >= beta * P @ reward)
    eye = np.eye(n)
    for _ in range(max_iter):
        cont = ~stop
        v = reward.copy()
        if cont.any():
            A = eye[np.ix_(cont, cont)] - beta * P[np.ix_(cont, cont)]
            rhs = beta * P[np.ix_(cont, stop)] @ reward[stop]
            v[cont] = np.linalg.solve(A, rhs)
        continuation = beta * P @ v
        new_stop = forced | (reward > continuation + 1e-12)
        if np.array_equal(new_stop, stop):
            return np.maximum(v, reward * stop), stop
        stop = new_stop
    raise RuntimeError("policy iteration did not converge")


def _boundary(grid: np.ndarray, region: np.ndarray, side: str) -> float:
    """Edge of a one-sided region: 'upper' -> min x in region above the mean, 'lower' -> max x."""
    idx = np.flatnonzero(region)
    if idx.size == 0:
        return float("nan")
    return float(grid[idx.min()] if side == "upper" else grid[idx.max()])


@dataclass
class OUStoppingSolution:
    grid: np.ndarray
    exit_value: np.ndarray  # V
    entry_value: np.ndarray  # J
    exit_region: np.ndarray
    entry_region: np.ndarray
    exit_threshold: float  # b*: exit the long when X >= b*
    entry_threshold: float  # d*: enter the long when X <= d*
    entry_lower: float  # a*: lower edge of the entry region (finite only with a stop-loss)
    stop_loss: float | None

    def value_at(self, x: float) -> float:
        return float(np.interp(x, self.grid, self.entry_value))


def solve_long_spread(
    ou: OU,
    cost: float,
    r: float = 0.05,
    stop_loss: float | None = None,
    dt: float | None = None,
    n_grid: int = 501,
    width_sd: float = 6.0,
) -> OUStoppingSolution:
    """Optimal entry/exit levels for buying the spread X (in X units, e.g. log-price spread)."""
    dt = ou.dt if dt is None else dt
    sd = ou.stationary_sd
    grid = np.linspace(ou.mu - width_sd * sd, ou.mu + width_sd * sd, n_grid)
    P = ou_transition_matrix(ou, grid, dt)
    beta = np.exp(-r * dt)
    forced = grid <= stop_loss if stop_loss is not None else None

    exit_reward = grid - cost
    V, exit_region = solve_optimal_stopping(P, exit_reward, beta, forced)
    entry_reward = V - grid - cost  # equals -2c inside the stop-loss zone, so never entered there
    J, entry_region = solve_optimal_stopping(P, entry_reward, beta)
    entry_region &= entry_reward > 0

    upper_exit = exit_region if forced is None else exit_region & ~forced
    return OUStoppingSolution(
        grid=grid,
        exit_value=V,
        entry_value=J,
        exit_region=exit_region,
        entry_region=entry_region,
        exit_threshold=_boundary(grid, upper_exit, "upper"),
        entry_threshold=_boundary(grid, entry_region, "lower"),
        entry_lower=float(grid[np.flatnonzero(entry_region).min()]) if entry_region.any() and stop_loss is not None else float("-inf"),
        stop_loss=stop_loss,
    )


@dataclass
class TradingBands:
    """Spread levels for a two-sided mean-reversion strategy."""

    long_entry: float
    long_exit: float
    short_entry: float
    short_exit: float
    long_stop: float | None = None
    short_stop: float | None = None
    long_entry_floor: float = float("-inf")
    short_entry_cap: float = float("inf")


def optimal_bands(ou: OU, cost: float, r: float = 0.05, stop_loss_sd: float | None = None, **kw) -> TradingBands:
    """Optimal long and short bands for a self-financing (dollar-neutral) spread trade.

    A pairs trade earns X_exit - X_entry; the absolute level of a log-price spread is an
    artefact of how it was built. So the problem is solved for the centred spread
    Y = X - mu (an OU with mean 0). Y and -Y have the same law, so the short side is the
    mirror image of the long side.
    """
    sd = ou.stationary_sd
    centred = OU(theta=ou.theta, mu=0.0, sigma=ou.sigma, dt=ou.dt)
    stop = -stop_loss_sd * sd if stop_loss_sd else None
    sol = solve_long_spread(centred, cost, r, stop, **kw)
    return TradingBands(
        long_entry=ou.mu + sol.entry_threshold,
        long_exit=ou.mu + sol.exit_threshold,
        short_entry=ou.mu - sol.entry_threshold,
        short_exit=ou.mu - sol.exit_threshold,
        long_stop=None if stop is None else ou.mu + stop,
        short_stop=None if stop is None else ou.mu - stop,
        long_entry_floor=ou.mu + sol.entry_lower,
        short_entry_cap=ou.mu - sol.entry_lower,
    )


# --- continuous-time semi-analytic solution (no stop-loss), used for validation ---


def _fg_integrals(x: float, ou: OU, r: float, sign: float, power_shift: int) -> float:
    """int_0^inf u^{r/theta - 1 + power_shift} exp(sign * sqrt(2 theta / sigma^2) (x - mu) u - u^2 / 2) du."""
    k = sign * np.sqrt(2 * ou.theta / ou.sigma**2) * (x - ou.mu)
    upper = max(k, 0.0) + 20.0
    a = r / ou.theta - 1 + power_shift

    def f(u: float) -> float:
        return np.exp(k * u - 0.5 * u * u)

    if a < 0:
        val, _ = integrate.quad(f, 0, upper, weight="alg", wvar=(a, 0.0), limit=200)
    else:
        val, _ = integrate.quad(lambda u: u**a * f(u), 0, upper, limit=200)
    return val


def leung_li_thresholds(ou: OU, cost: float, r: float) -> tuple[float, float]:
    """Continuous-time optimal (entry d*, exit b*) for the long spread without stop-loss."""
    c = np.sqrt(2 * ou.theta / ou.sigma**2)
    F = lambda x: _fg_integrals(x, ou, r, +1, 0)  # noqa: E731
    dF = lambda x: c * _fg_integrals(x, ou, r, +1, 1)  # noqa: E731
    G = lambda x: _fg_integrals(x, ou, r, -1, 0)  # noqa: E731
    dG = lambda x: -c * _fg_integrals(x, ou, r, -1, 1)  # noqa: E731

    sd = ou.stationary_sd
    b = optimize.brentq(lambda x: F(x) - (x - cost) * dF(x), ou.mu + cost - 3 * sd, ou.mu + cost + 5 * sd)

    def V(x: float) -> float:
        return (b - cost) * F(x) / F(b) if x < b else x - cost

    def dV(x: float) -> float:
        return (b - cost) * dF(x) / F(b) if x < b else 1.0

    d = optimize.brentq(lambda x: G(x) * (dV(x) - 1) - dG(x) * (V(x) - x - cost), ou.mu - 6 * sd, b - 1e-9)
    return float(d), float(b)
