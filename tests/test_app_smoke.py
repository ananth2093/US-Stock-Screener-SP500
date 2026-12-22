from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import screener_ui
from ui_theme import format_currency, score_gauge_svg


def test_currency_format_and_score_gauge_thresholds():
    assert format_currency(-2232, "$", 0) == "-$2,232"
    assert format_currency(-2268.3, "₹", 2) == "-₹2,268.30"
    assert format_currency(202.61, "$", 2) == "$202.61"
    assert "#F43F5E" in score_gauge_svg(39)
    assert "#F59E0B" in score_gauge_svg(40)
    assert "#10B981" in score_gauge_svg(70)


def _snapshot():
    return pd.DataFrame({
        "Ticker": ["ALPHA", "BETA", "GAMMA", "DELTA"],
        "YF Ticker": ["ALPHA", "BETA", "GAMMA", "DELTA"],
        "Sector": ["Technology", "Technology", "Health Care", "Financials"],
        "Price": [100.0, 50.0, 80.0, 40.0],
        "Mkt Cap": [1.0e11, 5.0e10, 3.0e10, 2.0e10],
        "P/E": [20.0, 15.0, 18.0, 12.0],
        "Fwd P/E": [18.0, 14.0, 17.0, 11.0],
        "PEG": [1.2, 0.9, 1.1, 1.0],
        "FCF Yield%": [4.0, 5.0, 3.0, 6.0],
        "ROIC%": [15.0, 12.0, 14.0, 11.0],
        "ROE%": [18.0, 16.0, 15.0, 12.0],
        "Quality Score": [80.0, 70.0, 75.0, 65.0],
        "Momentum Score": [0.1, 0.2, -0.1, 0.0],
        "Score": [85.0, 74.0, 78.0, 67.0],
        "CS Score": [82.0, 73.0, 79.0, 66.0],
        "Conviction Score": [88.0, 75.0, 77.0, 68.0],
        "Overall Score": [85.0, 74.0, 78.0, 67.0],
        "Rank": [1, 2, 1, 1],
        "Eligible": [True, True, True, True],
        "vs MA200": [5.0, -2.0, 3.0, 1.0],
    })


def test_screener_app_tabs_render_with_synthetic_snapshot(tmp_path, monkeypatch):
    _snapshot().to_parquet(tmp_path / "latest_screener.parquet", index=False)
    monkeypatch.setenv("SCREENER_DATA_DIR", str(tmp_path))
    market_symbols = []
    monkeypatch.setattr(
        screener_ui,
        "fetch_market_pulse",
        lambda symbols: market_symbols.append(tuple(symbols)) or [],
    )
    monkeypatch.setattr(
        screener_ui,
        "_fetch_price_sparklines",
        lambda symbols: {symbol: [10.0, 11.0, 12.0] for symbol in symbols},
    )
    monkeypatch.setattr(
        screener_ui,
        "_fetch_year_history",
        lambda symbol: pd.DataFrame({
            "Date": pd.date_range("2025-01-01", periods=3),
            "Price": [10.0, 11.0, 12.0],
        }),
    )
    st.cache_data.clear()

    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "screener_app.py",
        default_timeout=60,
    ).run()

    assert not app.exception
    assert market_symbols == [("SPY", "QQQ")]
    assert app.multiselect[0].value == []
    rendered_markdown = "\n".join(element.value for element in app.markdown)
    assert "$100.00" in rendered_markdown
    assert "Rank 1" in rendered_markdown
    assert "Rank 1.00" not in rendered_markdown
    assert {
        "Overview", "Top Picks", "Screener", "Stock Detail",
        "Sectors", "Model & Backtest", "Guide",
    } <= {
        tab.label.split(": ", 1)[1] if tab.label.startswith(":material/") else tab.label
        for tab in app.tabs
    }
