"""Data loading: the 2024 bug (newest-first NSE files read without sorting) must not come back."""

import numpy as np
import pandas as pd
import pytest

from stochfin.data import PROJECT_ROOT, clean_prices, load_nse_quote_csv, log_returns

LEGACY_CSV = PROJECT_ROOT / "legacy" / "Quote-Equity-HAL-EQ-26-11-2023-to-26-11-2024.csv"


@pytest.mark.skipif(not LEGACY_CSV.exists(), reason="legacy NSE file not present")
def test_nse_quote_csv_is_returned_in_date_order():
    s = load_nse_quote_csv(LEGACY_CSV)
    assert s.index.is_monotonic_increasing
    assert s.index[0] == pd.Timestamp("2023-11-28") and s.iloc[0] == pytest.approx(2287.0)
    assert s.index[-1] == pd.Timestamp("2024-11-26") and s.iloc[-1] == pytest.approx(4364.55)
    # HAL rose over this year, so the sorted series must show a positive drift
    assert log_returns(s).mean() > 0


def test_clean_prices_sorts_dedupes_and_limits_fill():
    idx = pd.to_datetime(["2024-01-05", "2024-01-03", "2024-01-04", "2024-01-04"] + [f"2024-01-{d:02d}" for d in range(8, 16)])
    values = [103.0, 101.0, 102.0, 102.5] + [np.nan] * 7 + [110.0]
    other = np.arange(len(values), dtype=float) + 50  # a second series that trades every day
    out = clean_prices(pd.DataFrame({"X": values, "Y": other}, index=idx), max_gap=5)
    assert out.index.is_monotonic_increasing and not out.index.duplicated().any()
    assert out.loc["2024-01-04", "X"] == 102.5  # last duplicate wins
    assert out["X"].isna().sum() == 2  # a 7-day gap is filled for at most 5 days
    # rows where every series is missing (exchange holidays) are dropped entirely
    holiday = clean_prices(pd.DataFrame({"X": [1.0, np.nan, 2.0], "Y": [1.0, np.nan, 2.0]}, index=pd.bdate_range("2024-01-01", periods=3)))
    assert len(holiday) == 2


def test_log_returns_drop_first_row():
    p = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2024-01-01", periods=3))
    r = log_returns(p)
    assert len(r) == 2 and r.iloc[0] == pytest.approx(np.log(1.1))
