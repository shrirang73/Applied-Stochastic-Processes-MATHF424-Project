"""Data loading: NSE quote files (newest day first) must come back in date order."""

import numpy as np
import pandas as pd
import pytest

from stochfin.data import clean_prices, load_nse_quote_csv, log_returns

# The layout of an NSE website "Quote-Equity" export: a byte-order mark, padded column
# names, quoted values with Indian digit grouping, Windows line endings, newest day first.
NSE_QUOTE_CSV = (
    '"Date ","series ","OPEN ","HIGH ","LOW ","PREV. CLOSE ","ltp ","close ","VOLUME "\r\n'
    '"26-Nov-2024","EQ","4,309.80","4,408.35","4,301.05","4,289.95","4,365.00","4,364.55","19,67,056"\r\n'
    '"25-Nov-2024","EQ","4,280.00","4,319.10","4,231.25","4,111.35","4,289.95","4,289.95","21,34,377"\r\n'
    '"22-Nov-2024","EQ","3,995.00","4,125.00","3,990.10","3,986.25","4,110.00","4,111.35","18,02,913"\r\n'
    '"21-Nov-2024","EQ","4,020.00","4,031.90","3,952.40","4,021.10","3,985.00","3,986.25","12,45,600"\r\n'
)


def test_nse_quote_csv_is_returned_in_date_order(tmp_path):
    path = tmp_path / "Quote-Equity-HAL-EQ.csv"
    path.write_bytes(NSE_QUOTE_CSV.encode("utf-8-sig"))
    s = load_nse_quote_csv(path)
    assert s.index.is_monotonic_increasing
    assert s.index[0] == pd.Timestamp("2024-11-21") and s.iloc[0] == pytest.approx(3986.25)
    assert s.index[-1] == pd.Timestamp("2024-11-26") and s.iloc[-1] == pytest.approx(4364.55)
    # the price rose over these days, so the sorted series must show a positive drift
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
