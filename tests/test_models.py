"""Each estimator must recover known parameters from data simulated by the model itself."""

import numpy as np
import pytest

from stochfin.models import DT, GARCH, GBM, OU, Merton, NormalMixturePredictive, RegimeSwitching, simulate_gbm


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_gbm_simulation_and_mle(rng):
    paths = simulate_gbm(100.0, mu=0.12, sigma=0.25, n_steps=252 * 40, n_paths=1, rng=rng)
    r = np.diff(np.log(paths[0]))
    fit = GBM.fit(r)
    assert fit.sigma == pytest.approx(0.25, rel=0.02)
    # drift is only identified to within ~ sigma / sqrt(years): check it is inside 3 standard errors
    assert abs(fit.mu - 0.12) < 3 * fit.mu_se
    assert fit.mu_se == pytest.approx(0.25 / np.sqrt(40), rel=0.05)


def test_gbm_terminal_distribution(rng):
    paths = simulate_gbm(50.0, mu=0.1, sigma=0.3, n_steps=63, n_paths=200_000, rng=rng)
    T = 63 * DT
    assert paths[:, -1].mean() == pytest.approx(50 * np.exp(0.1 * T), rel=0.005)


def test_merton_density_integrates_to_one():
    m = Merton(m=0.0003, s=0.008, lam=10, mu_j=-0.02, sigma_j=0.03)
    x = np.linspace(-0.5, 0.5, 200_001)
    assert np.trapezoid(np.exp(m.logpdf(x)), x) == pytest.approx(1.0, abs=1e-6)


def test_merton_recovers_jumps(rng):
    true = Merton(m=0.0004, s=0.008, lam=15, mu_j=-0.03, sigma_j=0.02)
    r = true.simulate_returns(n_steps=20_000, n_paths=1, rng=rng)[0]
    fit = Merton.fit(r)
    assert fit.s == pytest.approx(true.s, rel=0.05)
    assert fit.lam == pytest.approx(true.lam, rel=0.3)
    assert fit.mu_j == pytest.approx(true.mu_j, abs=0.01)
    assert fit.loglik >= GBM.fit(r).loglik


def test_garch_recovers_parameters(rng):
    true = GARCH(mu=0.0003, omega=2e-6, alpha=0.08, beta=0.9, nu=6.0, h0=1e-4)
    r = true.simulate_returns(h_next=1e-4, n_steps=8000, n_paths=1, rng=rng)[0]
    fit = GARCH.fit(r)
    assert fit.persistence == pytest.approx(0.98, abs=0.015)
    assert fit.alpha == pytest.approx(0.08, abs=0.03)
    assert fit.nu == pytest.approx(6.0, abs=2.0)


def test_garch_variance_has_no_lookahead(rng):
    g = GARCH(mu=0.0, omega=2e-6, alpha=0.08, beta=0.9, nu=6.0, h0=1e-4)
    r = rng.normal(0, 0.01, 500)
    h = g.conditional_variance(r)
    r2 = r.copy()
    r2[300:] *= 5  # changing the future must not change h up to and including t = 300
    assert np.allclose(g.conditional_variance(r2)[:301], h[:301])


def test_regime_switching_recovers_chain(rng):
    true = RegimeSwitching(
        P=np.array([[0.98, 0.02], [0.08, 0.92]]),
        means=np.array([0.0006, -0.001]),
        sds=np.array([0.007, 0.022]),
        pi0=np.array([1.0, 0.0]),
    )
    r, states = true.simulate_returns(6000, 1, rng)
    fit = RegimeSwitching.fit(r[0])
    assert np.allclose(fit.P, true.P, atol=0.02)
    assert np.allclose(fit.sds, true.sds, rtol=0.08)
    # regime classification accuracy from the smoothed probabilities
    assert ((fit.smoothed[:, 1] > 0.5) == (states[0] == 1)).mean() > 0.95
    assert fit.expected_durations[0] == pytest.approx(50, rel=0.3)


def test_regime_filter_has_no_lookahead(rng):
    m = RegimeSwitching(P=np.array([[0.97, 0.03], [0.1, 0.9]]), means=np.zeros(2), sds=np.array([0.01, 0.03]), pi0=np.array([0.5, 0.5]))
    r = rng.normal(0, 0.01, 400)
    f = m.filtered_probs(r)
    r2 = r.copy()
    r2[200:] = 0.1
    assert np.allclose(m.filtered_probs(r2)[:200], f[:200])


def test_ou_recovers_parameters(rng):
    true = OU(theta=12.0, mu=0.3, sigma=0.2)
    x = true.simulate(0.3, 30_000, 1, rng)[0]
    fit = OU.fit(x)
    assert fit.theta == pytest.approx(12.0, rel=0.1)
    assert fit.mu == pytest.approx(0.3, abs=0.01)
    assert fit.sigma == pytest.approx(0.2, rel=0.02)
    assert fit.half_life_days == pytest.approx(np.log(2) / 12 * 252, rel=0.1)


@pytest.mark.parametrize("q", [0.01, 0.05, 0.5, 0.99])
def test_mixture_ppf_inverts_cdf(q):
    pred = NormalMixturePredictive(np.array([[0.7, 0.3]] * 3), np.array([[0.0, -0.02]] * 3), np.array([[0.01, 0.03]] * 3))
    x = pred.ppf(q)
    assert np.allclose(pred.cdf(x), q, atol=1e-9)
