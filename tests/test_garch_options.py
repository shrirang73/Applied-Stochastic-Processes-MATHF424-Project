"""American options under risk-neutral GARCH (Duan, 1995)."""

import numpy as np
import pytest

from stochfin.models import DT, GARCH
from stochfin.stopping import binomial_american, implied_vol_american, longstaff_schwartz


def test_implied_vol_inverts_the_lattice():
    price, _ = binomial_american(100.0, 95.0, 0.06, 0.31, 0.5, n=500)
    assert implied_vol_american(price, 100.0, 95.0, 0.06, 0.5) == pytest.approx(0.31, abs=1e-4)
    assert np.isnan(implied_vol_american(4.0, 100.0, 105.0, 0.06, 0.5))  # below the exercise value of 5


def test_gaussian_garch_recovers_parameters():
    true = GARCH(mu=0.0003, omega=2e-6, alpha=0.08, beta=0.9, nu=np.inf, h0=1e-4)
    r = true.simulate_returns(h_next=1e-4, n_steps=8000, n_paths=1, rng=np.random.default_rng(11))[0]
    fit = GARCH.fit(r, dist="normal")
    assert np.isinf(fit.nu) and fit.n_params == 4
    assert fit.persistence == pytest.approx(0.98, abs=0.015)
    assert fit.alpha == pytest.approx(0.08, abs=0.03)


def test_discounted_price_is_a_risk_neutral_martingale():
    g = GARCH(mu=0.0006, omega=3e-6, alpha=0.1, beta=0.88, nu=np.inf, h0=1.5e-4)
    r, steps = 0.065, 60
    paths = g.simulate_risk_neutral(100.0, 2e-4, r, steps, 200_000, np.random.default_rng(12))
    discounted = np.exp(-r * steps * DT) * paths[:, -1]
    assert discounted.mean() == pytest.approx(100.0, abs=4 * discounted.std() / np.sqrt(len(discounted)))


def test_constant_variance_reduces_to_gbm_lattice():
    sigma = 0.25
    g = GARCH(mu=0.0004, omega=sigma**2 * DT, alpha=0.0, beta=0.0, nu=np.inf, h0=sigma**2 * DT)
    s0, k, r, steps = 100.0, 105.0, 0.06, 63
    rng = np.random.default_rng(13)
    train = g.simulate_risk_neutral(s0, g.omega, r, steps, 60_000, rng)
    test = g.simulate_risk_neutral(s0, g.omega, r, steps, 60_000, rng)
    lsm = longstaff_schwartz(train, lambda s: np.maximum(k - s, 0.0), r, DT, scale=k, eval_paths=test)
    lattice, _ = binomial_american(s0, k, r, sigma, steps * DT, n=2000)
    # daily exercise (Bermudan) is worth slightly less than continuous exercise
    assert lsm.price == pytest.approx(lattice, abs=4 * lsm.std_error + 0.01 * lattice)
