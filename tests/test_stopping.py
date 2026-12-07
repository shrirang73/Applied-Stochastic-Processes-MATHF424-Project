"""Optimal stopping: closed forms vs Monte Carlo, LSM vs lattice, Markov chain vs Leung-Li."""

import numpy as np
import pytest

from stochfin.models import DT, OU, simulate_gbm
from stochfin.stopping import (
    binomial_american,
    black_scholes_put,
    hit_probability,
    leung_li_thresholds,
    longstaff_schwartz,
    mc_hit_probability,
    optimal_bands,
    realized_hits,
    solve_long_spread,
    solve_optimal_stopping,
)


@pytest.mark.parametrize("barrier", [120.0, 85.0])
@pytest.mark.parametrize("mu", [-0.3, 0.0, 0.4])
def test_hit_probability_matches_bridge_monte_carlo(barrier, mu):
    rng = np.random.default_rng(1)
    s0, sigma, n_steps = 100.0, 0.35, 63
    paths = simulate_gbm(s0, mu, sigma, n_steps, 100_000, rng)
    mc = mc_hit_probability(np.log(paths / s0), np.log(barrier / s0), sigma, DT)
    exact = hit_probability(s0, barrier, mu, sigma, n_steps * DT)
    assert mc == pytest.approx(exact, abs=0.005)


def test_discrete_monitoring_correction():
    rng = np.random.default_rng(2)
    s0, sigma, mu, n = 100.0, 0.3, 0.1, 126
    paths = simulate_gbm(s0, mu, sigma, n, 100_000, rng)
    discrete = mc_hit_probability(np.log(paths / s0), np.log(115 / s0), sigma, DT, bridge=False)
    continuous = hit_probability(s0, 115, mu, sigma, n * DT)
    corrected = hit_probability(s0, 115, mu, sigma, n * DT, monitor_dt=DT)
    assert discrete < continuous
    assert abs(corrected - discrete) < abs(continuous - discrete) / 3


def test_hit_probability_limits():
    assert hit_probability(100, 100, 0.1, 0.2, 1.0) == 1.0
    assert hit_probability(100, 500, 0.0, 0.2, 1e-4) < 1e-12
    # driftless symmetric case equals the classic reflection principle 2 P(Z > b / (sigma sqrt T))
    sigma, T = 0.2, 0.5
    b = 0.1
    p = hit_probability(1.0, np.exp(b), 0.5 * sigma**2, sigma, T)
    from scipy.stats import norm

    assert p == pytest.approx(2 * norm.sf(b / (sigma * np.sqrt(T))), rel=1e-10)


def test_realized_hits():
    p = np.array([100, 101, 103, 99, 111, 100])
    assert realized_hits(p, 1.08, horizon=3).tolist() == [False, True, False]
    assert realized_hits(p, 0.97, horizon=2).tolist() == [False, False, True, False]


def test_binomial_american_put_benchmark():
    price, boundary = binomial_american(36, 40, 0.06, 0.2, 1.0, n=2000)
    assert price == pytest.approx(4.4867, abs=2e-3)  # accurate value for this classic case
    assert price > black_scholes_put(36, 40, 0.06, 0.2, 1.0)
    b = boundary[~np.isnan(boundary)]
    assert np.all(b < 40)


@pytest.mark.parametrize("s0,sigma,T", [(36, 0.2, 1.0), (40, 0.4, 2.0), (44, 0.2, 1.0)])
def test_longstaff_schwartz_matches_lattice(s0, sigma, T):
    rng = np.random.default_rng(3)
    r, k, steps = 0.06, 40.0, 50
    dt = T / steps
    payoff = lambda s: np.maximum(k - s, 0.0)  # noqa: E731
    train = simulate_gbm(s0, r, sigma, steps, 100_000, rng, dt)
    test = simulate_gbm(s0, r, sigma, steps, 100_000, rng, dt)
    res = longstaff_schwartz(train, payoff, r, dt, scale=k, eval_paths=test)
    exact, _ = binomial_american(s0, k, r, sigma, T, n=2000)
    # LSM on 50 exercise dates with out-of-sample paths is low-biased by a few cents at most
    assert exact - 0.06 < res.price < exact + 3 * res.std_error


def test_policy_iteration_matches_value_iteration():
    rng = np.random.default_rng(4)
    P = rng.random((40, 40))
    P /= P.sum(axis=1, keepdims=True)
    g = rng.normal(size=40)
    v, stop = solve_optimal_stopping(P, g, 0.95)
    w = g.copy()
    for _ in range(2000):
        w = np.maximum(g, 0.95 * P @ w)
    assert np.allclose(v, w, atol=1e-9)
    assert np.all(v >= g - 1e-12)


def test_markov_chain_converges_to_leung_li():
    ou = OU(theta=25.0, mu=0.0, sigma=0.15)
    d_exact, b_exact = leung_li_thresholds(ou, cost=0.005, r=0.05)
    errors = []
    for k in (1, 4, 16):
        sol = solve_long_spread(ou, cost=0.005, r=0.05, dt=DT / k, n_grid=801)
        errors.append(abs(sol.exit_threshold - b_exact) + abs(sol.entry_threshold - d_exact))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.15 * ou.stationary_sd


def test_bands_are_symmetric_and_ordered():
    ou = OU(theta=20.0, mu=0.1, sigma=0.2)
    bands = optimal_bands(ou, cost=0.004, r=0.5, stop_loss_sd=3.0)
    assert bands.long_entry < ou.mu < bands.long_exit
    assert bands.short_exit < ou.mu < bands.short_entry
    assert bands.long_stop < bands.long_entry_floor <= bands.long_entry
    assert (ou.mu - bands.long_entry) == pytest.approx(bands.short_entry - ou.mu, abs=1e-12)


def test_optimal_policy_value_matches_simulation():
    """Following the solved entry/exit rule on simulated paths earns J(x0) on average."""
    ou = OU(theta=30.0, mu=0.0, sigma=0.2)
    r, c = 0.5, 0.003
    sol = solve_long_spread(ou, c, r, n_grid=601)
    x0 = ou.mu
    rng = np.random.default_rng(5)
    paths = ou.simulate(x0, 252 * 3, 20_000, rng)
    beta = np.exp(-r * DT)
    total = np.zeros(len(paths))
    for i, path in enumerate(paths):
        entered = np.flatnonzero(path <= sol.entry_threshold)
        if not entered.size:
            continue
        t0 = entered[0]
        exits = np.flatnonzero(path[t0:] >= sol.exit_threshold)
        if not exits.size:
            continue
        t1 = t0 + exits[0]
        total[i] = beta**t1 * (path[t1] - c) - beta**t0 * (path[t0] + c)
    assert total.mean() == pytest.approx(sol.value_at(x0), rel=0.05)
