"""Download the NSE price snapshot used by every experiment into data/nse_prices.csv."""

from __future__ import annotations

import argparse

from stochfin.data import DEFAULT_START, PRICES_CSV, fetch_prices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None, help="exclusive end date, e.g. 2026-12-01")
    args = parser.parse_args()
    prices = fetch_prices(start=args.start, end=args.end)
    print(f"Saved {prices.shape[1]} tickers x {prices.shape[0]} days to {PRICES_CSV}")
    print(f"Range: {prices.index[0].date()} -> {prices.index[-1].date()}")
    print("Missing values per ticker:\n", prices.isna().sum().to_string())


if __name__ == "__main__":
    main()
