"""Deflated Sharpe ratio, stationary bootstrap and Hansen's SPA test."""

import numpy as np
import pandas as pd
import pytest

from stochfin.multiple_testing import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    sharpe,
    spa_test,
    stationary_bootstrap,
)


def test_psr_is_one_half_at_its_own_sharpe_and_grows_with_data():
    rng = np.random.default_rng(1)
    r = rng.normal(0.05, 1.0, 2000)
    assert probabilistic_sharpe_ratio(r, sharpe(r)) == pytest.approx(0.5)
    short = r[:250] - r[:250].mean() + 0.08  # a positive sample Sharpe
    long_ = np.tile(short, 8)  # same Sharpe, skewness and kurtosis, 8x the data
    assert probabilistic_sharpe_ratio(long_) > probabilistic_sharpe_ratio(short) > 0.5


def test_expected_max_sharpe_matches_simulated_maximum():
    rng = np.random.default_rng(2)
    for n in (10, 100):
        simulated = rng.standard_normal((20_000, n)).max(axis=1).mean()
        assert expected_max_sharpe(n, 1.0) == pytest.approx(simulated, rel=0.03)
    assert expected_max_sharpe(1, 1.0) == 0.0


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(3)
    best = rng.normal(0.06, 1.0, 1500)
    one, sr0_one = deflated_sharpe_ratio(best, [sharpe(best)])
    trial_sharpes = rng.normal(0.0, 0.03, 50)  # 50 unskilled trials with this dispersion of Sharpe estimates
    many, sr0_many = deflated_sharpe_ratio(best, trial_sharpes)
    assert sr0_one == 0.0 and one == pytest.approx(probabilistic_sharpe_ratio(best))
    assert sr0_many > 0 and many < one


def test_stationary_bootstrap_blocks():
    idx = stationary_bootstrap(500, 200, 10.0, np.random.default_rng(4))
    assert idx.shape == (200, 500) and idx.min() >= 0 and idx.max() < 500
    restarts = (np.diff(idx, axis=1) % 500 != 1).mean()  # a jump anywhere but to the next day starts a block
    assert 1 / restarts == pytest.approx(10.0, rel=0.15)


def test_spa_rejects_a_real_edge_but_not_noise():
    rng = np.random.default_rng(5)
    noise = pd.DataFrame(rng.normal(0, 1, (1000, 10)), columns=[f"s{i}" for i in range(10)])
    losers = noise - 0.1
    edge = noise.copy()
    edge["s3"] += 0.2  # about 6 standard errors of the mean
    assert spa_test(edge, n_boot=1000, rng=np.random.default_rng(6)).pvalue < 0.01
    assert spa_test(edge, n_boot=1000, rng=np.random.default_rng(6)).best == "s3"
    assert spa_test(losers, n_boot=1000, rng=np.random.default_rng(7)).pvalue > 0.5
    res = spa_test(noise, n_boot=1000, rng=np.random.default_rng(8))
    assert res.pvalue_lower <= res.pvalue <= res.pvalue_upper
