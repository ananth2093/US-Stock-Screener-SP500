import pandas as pd

from price_history import merge_price_history


def test_merge_backfills_missing_daily_prices_and_keeps_latest_duplicate():
    existing = pd.DataFrame({
        "date": ["2025-01-02", "2025-01-06"],
        "ticker": ["AAPL", "AAPL"],
        "close": [100.0, 103.0],
    })
    downloaded = pd.DataFrame({
        "date": ["2025-01-02", "2025-01-03", "2025-01-06"],
        "ticker": ["AAPL", "AAPL", "AAPL"],
        "close": [101.0, 102.0, 104.0],
    })

    merged = merge_price_history(existing, downloaded)

    assert merged["date"].tolist() == [
        pd.Timestamp("2025-01-02").date(),
        pd.Timestamp("2025-01-03").date(),
        pd.Timestamp("2025-01-06").date(),
    ]
    assert merged.loc[merged["date"] == pd.Timestamp("2025-01-03").date(), "close"].item() == 102
    assert merged.loc[merged["date"] == pd.Timestamp("2025-01-02").date(), "close"].item() == 101
