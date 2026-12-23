"""Futures execution of pairs trades (whole lots, monthly rolls, margin) and the point-in-time universe."""

import numpy as np
import pandas as pd
import pytest

from stochfin.backtest import BacktestConfig, PairSpec, point_in_time_groups, walk_forward
from stochfin.futures import FuturesExecution
from stochfin.models import OU

SPEC = PairSpec(a="A", b="B", hedge=1.0, ou=OU(theta=10.0, mu=0.0, sigma=0.1), pvalue=0.01)


def _prices(dates, a, b):
    return pd.DataFrame({"A": a, "B": b}, index=pd.to_datetime(dates))


def test_pnl_costs_and_lots_by_hand():
    px = _prices(["2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"], [10, 11, 12, 12, 12], [10, 10, 10.5, 10.5, 10.5])
    ex = FuturesExecution(capital_per_pair=1000.0, contract_value=10.0, roll_cost=0.0)  # 1-share lots
    r = ex.pair_returns(px, SPEC, np.array([1, 1, 1, 0, 0]), cost_rate=0.001)
    # 50 shares long A, 50 short B; entry cost 0.1% of 1,000; exit cost 0.1% of 50*12 + 50*10.5
    expected = np.array([-1.0, 50.0, 50.0 - 25.0, -1.125, 0.0]) / 1000
    assert r.to_numpy() == pytest.approx(expected)
    assert ex.log["entries"] == 1 and ex.log["skipped"] == 0 and ex.log["hedge_error"] == [0.0]


def test_trade_too_small_for_one_lot_is_skipped():
    px = _prices(["2024-03-04", "2024-03-05", "2024-03-06"], [10, 11, 12], [10, 10, 10])
    ex = FuturesExecution(capital_per_pair=100.0, contract_value=1000.0)  # one lot = 100 shares = 1,000 rupees
    r = ex.pair_returns(px, SPEC, np.array([1, 1, 0]), cost_rate=0.001)
    assert (r == 0).all() and ex.log["skipped"] == 1


def test_open_position_pays_the_roll_at_month_end():
    px = _prices(["2024-03-27", "2024-03-28", "2024-04-01", "2024-04-02"], [10, 10, 10, 10], [10, 10, 10, 10])
    ex = FuturesExecution(capital_per_pair=1000.0, contract_value=10.0, roll_cost=0.0005)
    r = ex.pair_returns(px, SPEC, np.array([1, 1, 1, 0]), cost_rate=0.0)
    # 28 March is the last trading day of the month: roll 50 + 50 shares worth 1,000 at 5 bp
    assert r.to_numpy() == pytest.approx([0.0, -0.0005, 0.0, 0.0])
    assert ex.log["rolls"] == 1


def test_fine_lots_track_the_cash_backtest():
    rng = np.random.default_rng(0)
    n = 1100
    common = np.cumsum(rng.normal(0, 0.012, n))
    cols = {}
    for i, name in enumerate(["A", "B", "C", "D"]):
        ou = np.zeros(n)
        for t in range(1, n):
            ou[t] = 0.93 * ou[t - 1] + rng.normal(0, 0.006)
        cols[name] = 100 * np.exp(common * (1 + 0.1 * i) + ou)
    prices = pd.DataFrame(cols, index=pd.bdate_range("2018-01-01", periods=n))
    groups = {"g": ["A", "B", "C", "D"]}
    cfg = BacktestConfig(formation_days=300, trading_days=100, max_pairs=2, max_half_life=60)
    cash = walk_forward(prices, groups, cfg).returns
    fine = {s: FuturesExecution(capital_per_pair=1e9, contract_value=1.0, roll_cost=0.0) for s in ("optimal", "zscore")}
    futures = walk_forward(prices, groups, cfg, executions=fine).returns
    assert cash["optimal"].abs().sum() > 0
    # same trades; only fixed share quantities instead of daily-rebalanced weights differ
    assert np.corrcoef(cash["optimal"], futures["optimal"])[0, 1] > 0.95


def test_point_in_time_universe_uses_only_the_formation_window():
    idx = pd.bdate_range("2020-01-01", periods=60)
    prices = pd.DataFrame(100.0, index=idx, columns=["W", "X", "Y", "Z"])
    prices.loc[idx[:30], "Z"] = np.nan  # Z lists halfway through the window
    volumes = pd.DataFrame({"W": 1e5, "X": 3e5, "Y": 2e5, "Z": 9e5}, index=idx)
    cfg = BacktestConfig(formation_days=40)
    groups = point_in_time_groups(prices, volumes, {"s": ["W", "X", "Y", "Z"]}, end=50, cfg=cfg, top_n=2)
    assert groups == {"s": ["X", "Y"]}  # the two most traded, in candidate order; Z lacks 90% of the window's prices
    later = volumes.copy()
    later.loc[idx[50]:, "W"] = 1e9  # what happens after the formation window must not matter
    assert point_in_time_groups(prices, later, {"s": ["W", "X", "Y", "Z"]}, end=50, cfg=cfg, top_n=2) == groups
    delisted = prices.copy()
    delisted.loc[idx[49]:, "X"] = np.nan  # no price on the window's last day: no longer tradeable
    assert point_in_time_groups(delisted, volumes, {"s": ["W", "X", "Y", "Z"]}, end=50, cfg=cfg, top_n=2) == {"s": ["W", "Y"]}


def test_point_in_time_control_reproduces_fixed_universe_selections():
    # With today's names as the only candidates, every name qualifies and pairs keep their orientation,
    # so the point-in-time code must select exactly what the fixed-universe code selects.
    from stochfin.backtest import precompute_point_in_time_selections, precompute_selections

    rng = np.random.default_rng(1)
    n = 900
    common = np.cumsum(rng.normal(0, 0.012, n))
    prices = pd.DataFrame(
        {name: 100 * np.exp(common * (1 + 0.1 * i) + np.cumsum(rng.normal(0, 0.004, n)) * 0.2) for i, name in enumerate("ABCDE")},
        index=pd.bdate_range("2018-01-01", periods=n),
    )
    volumes = pd.DataFrame(rng.uniform(1e5, 1e6, (n, 5)), index=prices.index, columns=prices.columns)
    groups = {"g": ["C", "A", "E", "B", "D"]}
    cfg = BacktestConfig(formation_days=300, trading_days=150, max_pairs=2, max_half_life=60)
    fixed = precompute_selections(prices, groups, cfg)
    pit, universes = precompute_point_in_time_selections(prices, volumes, groups, cfg, top_n=5)
    assert all(u == groups for u in universes.values())
    assert sum(len(v) for v in fixed.values()) > 0  # the comparison is not vacuous
    assert {k: [(p.a, p.b) for p in v] for k, v in fixed.items()} == {k: [(p.a, p.b) for p in v] for k, v in pit.items()}
