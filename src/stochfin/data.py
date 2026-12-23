"""Market data: download, cache and load daily NSE prices.

All loaders return prices sorted in *ascending* date order. NSE quote CSVs list
the newest day first; read unsorted, they would reverse time and flip the sign
of every drift estimate, so every loader sorts and validates the date index.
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

# Survivorship check: the candidates per sector are today's pairs stocks plus large, liquid names
# from the same sectors that later fell sharply, shrank or were merged away. At each formation date the
# backtest keeps the most-traded five using only data available then (see backtest.point_in_time_groups).
PIT_CANDIDATES = {
    "banks": PAIR_UNIVERSE["banks"]
    + ["INDUSINDBK.NS", "YESBANK.NS", "BANKBARODA.NS", "PNB.NS", "CANBK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS", "BANDHANBNK.NS", "RBLBANK.NS", "AUBANK.NS"],
    "it": PAIR_UNIVERSE["it"] + ["LTIM.NS", "MINDTREE.NS", "MPHASIS.NS", "PERSISTENT.NS", "COFORGE.NS", "OFSS.NS", "LTTS.NS"],
    "auto": PAIR_UNIVERSE["auto"]
    + ["TATAMOTORS.NS", "ASHOKLEY.NS", "TVSMOTOR.NS", "BOSCHLTD.NS", "MOTHERSON.NS", "BHARATFORG.NS", "APOLLOTYRE.NS", "MRF.NS"],
    "fmcg": PAIR_UNIVERSE["fmcg"] + ["COLPAL.NS", "MARICO.NS", "GODREJCP.NS", "TATACONSUM.NS", "UBL.NS", "EMAMILTD.NS", "VBL.NS", "PGHH.NS"],
}
PIT_PRICES_CSV = DATA_DIR / "nse_pit_prices.csv"
PIT_VOLUMES_CSV = DATA_DIR / "nse_pit_volumes.csv"
# Yahoo symbols for candidates whose NSE symbol changed; their series are stored under the names above.
PIT_YAHOO_SYMBOLS = {"TATAMOTORS.NS": "TMPV.NS", "LTIM.NS": "LTM.NS"}
# Last usable close for a series broken by a corporate action Yahoo does not adjust for: the Tata Motors
# demerger (record date 14 Oct 2025) shows as a -51% one-day move. A pair trader would exit beforehand.
PIT_LAST_DATE = {"TATAMOTORS.NS": "2025-10-13"}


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


def fetch_pit_universe(start: str = DEFAULT_START, end: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download adjusted closes and daily volumes for every survivorship-check candidate and cache them."""
    import yfinance as yf

    tickers = sorted({t for names in PIT_CANDIDATES.values() for t in names})
    symbols = {PIT_YAHOO_SYMBOLS.get(t, t): t for t in tickers}
    raw = yf.download(sorted(symbols), start=start, end=end, auto_adjust=True, progress=False)
    closes = clean_prices(raw["Close"].rename(columns=symbols)).dropna(axis=1, how="all")
    volumes = raw["Volume"].rename(columns=symbols).reindex(index=closes.index, columns=closes.columns)
    PIT_PRICES_CSV.parent.mkdir(parents=True, exist_ok=True)
    closes.to_csv(PIT_PRICES_CSV, float_format="%.4f")
    volumes.to_csv(PIT_VOLUMES_CSV, float_format="%.0f")
    return closes, volumes


def load_pit_universe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cached survivorship-check data (run ``scripts/fetch_data.py --pit`` to refresh it)."""
    if not PIT_PRICES_CSV.exists():
        raise FileNotFoundError(f"{PIT_PRICES_CSV} not found; run `python scripts/fetch_data.py --pit` first")
    closes = clean_prices(pd.read_csv(PIT_PRICES_CSV, index_col=0, parse_dates=True))
    for ticker, last in PIT_LAST_DATE.items():
        if ticker in closes:
            closes.loc[closes.index > pd.Timestamp(last), ticker] = np.nan
    volumes = pd.read_csv(PIT_VOLUMES_CSV, index_col=0, parse_dates=True).reindex(index=closes.index, columns=closes.columns)
    assert closes.index.is_monotonic_increasing
    return closes, volumes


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
