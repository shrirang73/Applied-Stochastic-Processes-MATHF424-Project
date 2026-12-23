"""Download the NSE price snapshot used by every experiment into data/nse_prices.csv.

    python scripts/fetch_data.py --end 2026-12-01          # main snapshot
    python scripts/fetch_data.py --end 2026-12-01 --pit    # also the survivorship-check universe
"""

from __future__ import annotations

import argparse

from stochfin.data import DEFAULT_START, PIT_PRICES_CSV, PRICES_CSV, fetch_pit_universe, fetch_prices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None, help="exclusive end date, e.g. 2026-12-01")
    parser.add_argument("--pit", action="store_true", help="also fetch closes and volumes for the survivorship check")
    parser.add_argument("--pit-only", action="store_true", help="fetch only the survivorship-check data")
    args = parser.parse_args()
    if not args.pit_only:
        prices = fetch_prices(start=args.start, end=args.end)
        print(f"Saved {prices.shape[1]} tickers x {prices.shape[0]} days to {PRICES_CSV}")
        print(f"Range: {prices.index[0].date()} -> {prices.index[-1].date()}")
        print("Missing values per ticker:\n", prices.isna().sum().to_string())
    if args.pit or args.pit_only:
        closes, _ = fetch_pit_universe(start=args.start, end=args.end)
        print(f"Saved {closes.shape[1]} survivorship-check tickers x {closes.shape[0]} days to {PIT_PRICES_CSV}")
        first = closes.apply(lambda s: s.first_valid_index()).dt.date
        last = closes.apply(lambda s: s.last_valid_index()).dt.date
        print("First and last date per ticker:\n", (first.astype(str) + " -> " + last.astype(str)).to_string())


if __name__ == "__main__":
    main()
