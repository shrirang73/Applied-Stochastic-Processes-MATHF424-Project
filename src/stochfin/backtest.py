"""Walk-forward pairs trading on NSE stocks.

Each cycle:
  1. Formation window (past data only): for every same-sector pair, regress
     log A on log B for the hedge ratio, run an Engle-Granger cointegration test,
     fit an OU process to the spread, and keep the most strongly cointegrated
     pairs with a tradeable half-life.
  2. Trading window (the next, unseen period): trade each selected pair with
     parameters frozen from step 1. A signal from day t's close is applied to
     the return from t to t+1, and every position change pays transaction costs.

Equilibrium drift: out of sample the half-life of selected spreads is stable but
their long-run level moves by about one stationary sd per half-year. With
``mean_halflife`` set, both rules trade the deviation of the spread from a causal
EWMA of itself, and the OU model is fitted to that deviation in the formation window.

Two rules trade the *same* pairs so the comparison isolates the decision rule:
  * ``optimal``: entry/exit/stop levels from the OU optimal stopping solution
  * ``zscore``:  the classic +/-2 sigma entry, exit at the mean
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from .models.ou import OU
from .stopping.ou_optimal import TradingBands, optimal_bands


@dataclass
class BacktestConfig:
    formation_days: int = 504
    trading_days: int = 126
    max_pairs: int = 5
    coint_pvalue: float = 0.05
    min_half_life: float = 2.0
    max_half_life: float = 40.0
    cost_rate: float = 0.001  # cost per unit of gross notional traded (10 bp), each entry and each exit
    discount_rate: float = 0.5  # r in the optimal stopping problem (impatience, per year)
    stop_loss_sd: float | None = 3.0
    zscore_entry: float = 2.0
    # If set, the spread is measured against a causal EWMA of itself (half-life in days)
    # instead of the fixed formation-period mean, so a drifting equilibrium level is tracked.
    mean_halflife: float | None = None
    n_grid: int = 301  # Markov-chain grid size for the stopping problem


@dataclass
class PairSpec:
    a: str
    b: str
    hedge: float
    ou: OU
    pvalue: float

    @property
    def name(self) -> str:
        return f"{self.a.removesuffix('.NS')}/{self.b.removesuffix('.NS')}"


def candidate_pairs(groups: dict[str, list[str]]) -> list[tuple[str, str]]:
    return [pair for tickers in groups.values() for pair in itertools.combinations(tickers, 2)]


def fit_pair(log_a: np.ndarray, log_b: np.ndarray) -> tuple[float, float, OU]:
    X = np.column_stack([np.ones_like(log_b), log_b])
    (const, hedge), *_ = np.linalg.lstsq(X, log_a, rcond=None)
    spread = log_a - hedge * log_b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pvalue = coint(log_a, log_b, trend="c")[1]
    return float(hedge), float(pvalue), OU.fit(spread)


def select_pairs(log_prices: pd.DataFrame, pairs: list[tuple[str, str]], cfg: BacktestConfig) -> list[PairSpec]:
    chosen = []
    for a, b in pairs:
        sub = log_prices[[a, b]].dropna()
        if len(sub) < 0.9 * len(log_prices):
            continue
        hedge, pvalue, ou = fit_pair(sub[a].to_numpy(), sub[b].to_numpy())
        if hedge <= 0 or pvalue > cfg.coint_pvalue:
            continue
        if not cfg.min_half_life <= ou.half_life_days <= cfg.max_half_life:
            continue
        chosen.append(PairSpec(a, b, hedge, ou, pvalue))
    chosen.sort(key=lambda p: p.pvalue)
    # Use each stock at most once so the book is not a concentrated bet on one name.
    used: set[str] = set()
    out = []
    for p in chosen:
        if p.a in used or p.b in used:
            continue
        out.append(p)
        used.update((p.a, p.b))
        if len(out) == cfg.max_pairs:
            break
    return out


def zscore_bands(ou: OU, k: float) -> TradingBands:
    sd = ou.stationary_sd
    return TradingBands(long_entry=ou.mu - k * sd, long_exit=ou.mu, short_entry=ou.mu + k * sd, short_exit=ou.mu)


def positions_from_bands(spread: np.ndarray, bands: TradingBands) -> np.ndarray:
    """Position held from the close of day t to the close of day t+1: +1 long spread, -1 short, 0 flat."""
    pos = np.zeros(len(spread))
    state = 0
    for t, s in enumerate(spread):
        if state == 0:
            if bands.long_entry_floor < s <= bands.long_entry:
                state = 1
            elif bands.short_entry <= s < bands.short_entry_cap:
                state = -1
        elif state == 1:
            if s >= bands.long_exit or (bands.long_stop is not None and s <= bands.long_stop):
                state = 0
        elif state == -1:
            if s <= bands.short_exit or (bands.short_stop is not None and s >= bands.short_stop):
                state = 0
        pos[t] = state
    pos[-1] = 0  # close everything at the end of the trading window
    return pos


def pair_returns(prices: pd.DataFrame, spec: PairSpec, pos: np.ndarray, cost_rate: float) -> pd.Series:
    """Daily net return on the pair's gross notional (1 / (1+h) in A, h / (1+h) short in B)."""
    simple = prices[[spec.a, spec.b]].pct_change().fillna(0.0).to_numpy()
    w_a, w_b = 1 / (1 + spec.hedge), spec.hedge / (1 + spec.hedge)
    leg = w_a * simple[:, 0] - w_b * simple[:, 1]
    held = np.concatenate([[0.0], pos[:-1]])  # position decided at t-1's close earns day t's return
    trades = np.abs(np.diff(np.concatenate([[0.0], pos])))
    gross = held * leg
    net = gross - trades * cost_rate
    return pd.Series(net, index=prices.index)


@dataclass
class TradeLog:
    pair: str
    window_start: pd.Timestamp
    n_trades: int
    holding_days: int
    pnl: float


@dataclass
class BacktestResult:
    returns: pd.DataFrame  # daily portfolio returns per strategy
    selections: pd.DataFrame  # pair chosen in each window with its parameters
    trades: dict[str, list[TradeLog]] = field(default_factory=dict)


def _adaptive_spread(
    log_p: pd.DataFrame, spec: PairSpec, start: int, trade_idx: pd.Index, cfg: BacktestConfig
) -> tuple[OU, np.ndarray]:
    """Deviation of the spread from its causal EWMA; OU fitted on the formation part only."""
    end = log_p.index.get_loc(trade_idx[-1]) + 1
    window = log_p.iloc[start - cfg.formation_days : end]
    x = window[spec.a] - spec.hedge * window[spec.b]
    dev = x - x.ewm(halflife=cfg.mean_halflife, adjust=True).mean()
    burn = int(min(2 * cfg.mean_halflife, cfg.formation_days // 2))
    ou = OU.fit(dev.iloc[burn : cfg.formation_days].to_numpy())
    return ou, dev.loc[trade_idx].to_numpy()


def window_starts(n: int, cfg: BacktestConfig) -> range:
    return range(cfg.formation_days, n - 1, cfg.trading_days)


def precompute_selections(
    prices: pd.DataFrame, groups: dict[str, list[str]], cfg: BacktestConfig
) -> dict[int, list[PairSpec]]:
    """Pair selection depends only on formation data and selection settings, so cache it across runs."""
    pairs = candidate_pairs(groups)
    log_p = np.log(prices)
    return {
        start: select_pairs(log_p.iloc[start - cfg.formation_days : start], pairs, cfg)
        for start in window_starts(len(prices), cfg)
    }


def point_in_time_groups(
    prices: pd.DataFrame, volumes: pd.DataFrame, candidates: dict[str, list[str]], end: int, cfg: BacktestConfig, top_n: int = 5
) -> dict[str, list[str]]:
    """The ``top_n`` most-traded candidates per sector, judged only on the formation window ending at row ``end``.

    Traded value is the average of close x volume over the window. A stock qualifies if it has prices on
    at least 90% of the window's days, including its last day (so it is still listed when trading starts).
    The chosen stocks keep their order in the candidate list: Engle-Granger regresses the first stock of a
    pair on the second, and the result depends on that choice, so ordering by traded value would change
    the pairs for reasons that have nothing to do with the universe.
    """
    px = prices.iloc[end - cfg.formation_days : end]
    value = (px * volumes.iloc[end - cfg.formation_days : end]).mean()
    groups = {}
    for sector, names in candidates.items():
        ok = [
            t
            for t in names
            if t in px and px[t].notna().mean() >= 0.9 and np.isfinite(px[t].iloc[-1]) and np.isfinite(value.get(t, np.nan))
        ]
        chosen = set(sorted(ok, key=lambda t: -value[t])[:top_n])
        groups[sector] = [t for t in names if t in chosen]
    return groups


def precompute_point_in_time_selections(
    prices: pd.DataFrame, volumes: pd.DataFrame, candidates: dict[str, list[str]], cfg: BacktestConfig, top_n: int = 5
) -> tuple[dict[int, list[PairSpec]], dict[int, dict[str, list[str]]]]:
    """Pair selections from a universe rebuilt at every formation date, and the universes themselves."""
    log_p = np.log(prices)
    selections, universes = {}, {}
    for start in window_starts(len(prices), cfg):
        universes[start] = point_in_time_groups(prices, volumes, candidates, start, cfg, top_n)
        window = log_p.iloc[start - cfg.formation_days : start]
        selections[start] = select_pairs(window, candidate_pairs(universes[start]), cfg)
    return selections, universes


def walk_forward(
    prices: pd.DataFrame,
    groups: dict[str, list[str]],
    cfg: BacktestConfig,
    selections: dict[int, list[PairSpec]] | None = None,
    executions: dict | None = None,
) -> BacktestResult:
    """Run both rules over every window. ``executions`` optionally maps each rule ("optimal",
    "zscore") to an execution model with a ``pair_returns`` method, e.g. futures trading;
    by default trades are cash positions with constant weights."""
    log_p = np.log(prices)
    n = len(prices)
    if selections is None:
        selections = precompute_selections(prices, groups, cfg)
    strategies = ("optimal", "zscore")
    port = {s: [] for s in strategies}
    trades: dict[str, list[TradeLog]] = {s: [] for s in strategies}
    sel_rows = []

    for start in window_starts(n, cfg):
        # Trading window includes the formation's last close so the first signal can act on day 1.
        trade_idx = prices.index[start - 1 : min(start + cfg.trading_days, n)]
        specs = selections[start]
        window = {s: pd.Series(0.0, index=trade_idx[1:]) for s in strategies}
        for spec in specs:
            px = prices.loc[trade_idx, [spec.a, spec.b]]
            ou = spec.ou
            spread = (np.log(px[spec.a]) - spec.hedge * np.log(px[spec.b])).to_numpy()
            if cfg.mean_halflife:
                ou, spread = _adaptive_spread(log_p, spec, start, trade_idx, cfg)
            # Pair return ~ dSpread / (1 + hedge), so a cost k on gross notional is k (1 + hedge) in spread units.
            c = cfg.cost_rate * (1 + spec.hedge)
            bands = {
                "optimal": optimal_bands(ou, c, cfg.discount_rate, cfg.stop_loss_sd, n_grid=cfg.n_grid),
                "zscore": zscore_bands(ou, cfg.zscore_entry),
            }
            sel_rows.append(
                {
                    "window_start": trade_idx[1],
                    "pair": spec.name,
                    "hedge": spec.hedge,
                    "coint_p": spec.pvalue,
                    "half_life": spec.ou.half_life_days,
                    "trade_half_life": ou.half_life_days,
                    "spread_sd": ou.stationary_sd,
                    "opt_entry_sd": (ou.mu - bands["optimal"].long_entry) / ou.stationary_sd,
                    "opt_exit_sd": (bands["optimal"].long_exit - ou.mu) / ou.stationary_sd,
                }
            )
            for s in strategies:
                pos = positions_from_bands(spread, bands[s])
                pnl = pair_returns if executions is None else executions[s].pair_returns
                r = pnl(px, spec, pos, cfg.cost_rate).iloc[1:]
                window[s] += r / cfg.max_pairs  # equal capital slots; unused slots stay in cash
                prev = np.concatenate([[0.0], pos[:-1]])
                entries = int(((pos != 0) & (prev != pos)).sum())
                trades[s].append(TradeLog(spec.name, trade_idx[1], entries, int((pos != 0).sum()), float(r.sum())))
        for s in strategies:
            port[s].append(window[s])

    returns = pd.DataFrame({s: pd.concat(port[s]) for s in strategies})
    return BacktestResult(returns, pd.DataFrame(sel_rows), trades)


def performance(daily: pd.Series, periods: int = 252) -> dict:
    daily = daily.dropna()
    equity = (1 + daily).cumprod()
    years = len(daily) / periods
    ann_ret = equity.iloc[-1] ** (1 / years) - 1
    ann_vol = daily.std() * np.sqrt(periods)
    sharpe = daily.mean() / daily.std() * np.sqrt(periods) if daily.std() > 0 else np.nan
    drawdown = equity / equity.cummax() - 1
    return {
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "sharpe_se": float(np.sqrt((1 + 0.5 * sharpe**2) / years)),
        "max_drawdown": float(drawdown.min()),
        "calmar": float(ann_ret / -drawdown.min()) if drawdown.min() < 0 else np.nan,
        "total_return": float(equity.iloc[-1] - 1),
        "years": float(years),
    }


def stability_diagnostics(prices: pd.DataFrame, selections: dict[int, list[PairSpec]], cfg: BacktestConfig) -> pd.DataFrame:
    """How well do formation-period OU parameters describe the *next* trading window?

    For each selected pair: out-of-sample half-life, shift of the spread's mean and
    ratio of spread volatility, all relative to the formation estimates.
    """
    log_p = np.log(prices)
    rows = []
    for start, specs in selections.items():
        end = min(start + cfg.trading_days, len(prices))
        if end - start < cfg.trading_days // 2:
            continue
        nxt = log_p.iloc[start - 1 : end]
        for s in specs:
            spread = (nxt[s.a] - s.hedge * nxt[s.b]).to_numpy()
            dev = (spread - s.ou.mu) / s.ou.stationary_sd
            rows.append(
                {
                    "pair": s.name,
                    "window_start": prices.index[start],
                    "half_life_in": s.ou.half_life_days,
                    "half_life_out": OU.fit(spread).half_life_days,
                    "mean_shift_sd": abs(spread.mean() - s.ou.mu) / s.ou.stationary_sd,
                    "sd_ratio": spread.std() / s.ou.stationary_sd,
                    "frac_beyond_3sd": float((np.abs(dev) > 3).mean()),
                }
            )
    return pd.DataFrame(rows)
