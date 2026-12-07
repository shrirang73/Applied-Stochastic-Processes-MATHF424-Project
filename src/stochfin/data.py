"""Market data: download, cache and load daily NSE prices.

All loaders return prices sorted in *ascending* date order. The 2024 version of
this project read NSE quote CSVs (which are newest-first) without sorting, which
silently reversed time and flipped the sign of every drift estimate. Every
loader here sorts and validates the index so that cannot happen again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PRICES_CSV = DATA_DIR / "nse_prices.csv"

TRADING_DAYS = 252

# Universe used throughout the project (Yahoo Finance symbols).
INDEX = "^NSEI"
SINGLE_STOCKS = ["HAL.NS", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
PAIR_UNIVERSE = {
    "banks": ["HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SBIN.NS"],
    "it": ["TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS"],
    "auto": ["MARUTI.NS", "M&M.NS", "BAJAJ-AUTO.NS", "HEROMOTOCO.NS", "EICHERMOT.NS"],
    "fmcg": ["HINDUNILVR.NS", "ITC.NS", "NESTLEIND.NS", "BRITANNIA.NS", "DABUR.NS"],
}
DEFAULT_START = "2015-01-01"


def all_tickers() -> list[str]:
    tickers = [INDEX, *SINGLE_STOCKS]
    for group in PAIR_UNIVERSE.values():
        tickers.extend(group)
    return sorted(set(tickers))


def fetch_prices(
    tickers: list[str] | None = None,
    start: str = DEFAULT_START,
    end: str | None = None,
    path: Path = PRICES_CSV,
) -> pd.DataFrame:
    """Download split/dividend-adjusted daily closes from Yahoo Finance and cache to CSV."""
    import yfinance as yf  # imported lazily so the rest of the package works offline

    tickers = tickers or all_tickers()
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    closes = clean_prices(closes)
    path.parent.mkdir(parents=True, exist_ok=True)
    closes.to_csv(path, float_format="%.4f")
    return closes


def clean_prices(prices: pd.DataFrame, max_gap: int = 5) -> pd.DataFrame:
    """Sort by date, drop non-trading rows and forward-fill short gaps only."""
    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.dropna(how="all")
    prices = prices.ffill(limit=max_gap)
    prices = prices.where(prices > 0)
    return prices


def load_prices(path: Path = PRICES_CSV, tickers: list[str] | None = None) -> pd.DataFrame:
    """Load the cached price snapshot (run ``scripts/fetch_data.py`` to refresh it)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python scripts/fetch_data.py` first")
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices = clean_prices(prices)
    if tickers is not None:
        prices = prices[tickers]
    assert prices.index.is_monotonic_increasing
    return prices


def load_nse_quote_csv(path: Path | str) -> pd.Series:
    """Load an NSE website 'Quote-Equity' CSV (newest-first, comma thousands) as an ascending close series."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    dates = pd.to_datetime(df["Date"].str.strip(), format="%d-%b-%Y")
    close = df["close"].astype(str).str.replace(",", "").astype(float)
    series = pd.Series(close.values, index=dates, name="close").sort_index()
    assert series.index.is_monotonic_increasing
    return series


def log_returns(prices: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Daily log returns, dropping the first (undefined) row."""
    return np.log(prices).diff().iloc[1:]
