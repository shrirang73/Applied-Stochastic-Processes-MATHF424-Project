"""Backtest mechanics (no look-ahead, costs) and validation statistics."""

import numpy as np
import pandas as pd
import pytest

from stochfin.backtest import BacktestConfig, performance, positions_from_bands, walk_forward
from stochfin.models import GBM, simulate_gbm
from stochfin.stopping import TradingBands
from stochfin.validation import (
    christoffersen_independence,
    diebold_mariano,
    kupiec_pof,
    rolling_oos,
    summarize_oos,
)


def test_positions_state_machine():
    bands = TradingBands(long_entry=-1.0, long_exit=0.5, short_entry=1.0, short_exit=-0.5)
    spread = np.array([0.0, -1.2, -0.5, 0.6, 1.1, 0.2, -0.6, 0.0])
    assert positions_from_bands(spread, bands).tolist() == [0, 1, 1, 0, -1, -1, 0, 0]


def test_stop_loss_and_entry_floor():
    bands = TradingBands(long_entry=-1.0, long_exit=0.5, short_entry=1.0, short_exit=-0.5, long_stop=-3.0, short_stop=3.0, long_entry_floor=-2.5, short_entry_cap=2.5)
    spread = np.array([-2.8, -1.5, -3.1, -1.2, 0.0])
    # -2.8 is below the entry floor (too close to the stop): stay flat; -3.1 triggers the stop
    assert positions_from_bands(spread, bands).tolist() == [0, 1, 0, 1, 0]


def _synthetic_universe(n=1100, seed=0):
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(0, 0.012, n))
    cols = {}
    for i, name in enumerate(["A", "B", "C", "D"]):
        ou = np.zeros(n)
        for t in range(1, n):
            ou[t] = 0.93 * ou[t - 1] + rng.normal(0, 0.006)
        cols[name] = 100 * np.exp(common * (1 + 0.1 * i) + ou)
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame(cols, index=idx), {"g": ["A", "B", "C", "D"]}


@pytest.mark.parametrize("mean_halflife", [None, 30.0])
def test_walk_forward_has_no_lookahead(mean_halflife):
    prices, groups = _synthetic_universe()
    cfg = BacktestConfig(formation_days=300, trading_days=100, max_pairs=2, max_half_life=60, mean_halflife=mean_halflife)
    base = walk_forward(prices, groups, cfg).returns
    cut = 750
    shocked = prices.copy()
    shocked.iloc[cut:, 0] *= np.exp(np.linspace(0, 0.5, len(prices) - cut))
    after = walk_forward(shocked, groups, cfg).returns
    before_cut = base.index < prices.index[cut]
    assert base.loc[before_cut].abs().to_numpy().sum() > 0  # the test is meaningful: there was trading
    pd.testing.assert_frame_equal(base.loc[before_cut], after.loc[before_cut])


def test_costs_reduce_returns():
    prices, groups = _synthetic_universe(seed=1)
    cheap = walk_forward(prices, groups, BacktestConfig(formation_days=300, trading_days=100, max_pairs=2, max_half_life=60, cost_rate=0.0)).returns
    dear = walk_forward(prices, groups, BacktestConfig(formation_days=300, trading_days=100, max_pairs=2, max_half_life=60, cost_rate=0.002)).returns
    assert (dear["zscore"] <= cheap["zscore"] + 1e-15).all()
    assert dear["zscore"].sum() < cheap["zscore"].sum()


def test_performance_metrics():
    r = pd.Series([0.01, -0.02, 0.015, 0.0] * 63)
    perf = performance(r)
    equity = (1 + r).cumprod()
    assert perf["total_return"] == pytest.approx(equity.iloc[-1] - 1)
    assert perf["max_drawdown"] == pytest.approx((equity / equity.cummax() - 1).min())
    assert perf["years"] == pytest.approx(1.0)


def test_kupiec_and_christoffersen():
    rng = np.random.default_rng(0)
    exact = np.zeros(1000, dtype=bool)
    exact[::100] = True  # exactly 1% violations, evenly spaced
    assert kupiec_pof(exact, 0.01)[1] == pytest.approx(1.0)
    too_many = rng.random(1000) < 0.04
    assert kupiec_pof(too_many, 0.01)[1] < 1e-6
    clustered = np.zeros(1000, dtype=bool)
    clustered[500:510] = True
    assert christoffersen_independence(clustered)[1] < 1e-3
    assert christoffersen_independence(exact)[1] > 0.05


def test_diebold_mariano_sign():
    rng = np.random.default_rng(1)
    a = rng.normal(0.1, 1, 2000)
    b = a - 0.2 + rng.normal(0, 0.1, 2000)
    stat, p = diebold_mariano(a, b)
    assert stat > 0 and p < 1e-6
    assert diebold_mariano(a, a) == (0.0, 1.0)


def test_rolling_oos_is_calibrated_for_correct_model():
    rng = np.random.default_rng(2)
    path = simulate_gbm(100, 0.08, 0.2, 3000, 1, rng)[0]
    r = pd.Series(np.diff(np.log(path)), index=pd.bdate_range("2010-01-01", periods=3000))
    res = rolling_oos(r, GBM.fit, first_test=1000, refit_every=250)
    summary = summarize_oos(res.daily)
    assert summary["n_days"] == 2000
    assert summary["var5_rate"] == pytest.approx(0.05, abs=0.012)
    assert summary["var5_kupiec_p"] > 0.01
    assert summary["pit_ks_pvalue"] > 0.01
