from datetime import date
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evaluate_predictions as evaluator


def _load_scoring():
    path = Path(__file__).resolve().parents[1] / "screener_app_legacy.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    constants = {
        "SECTOR_FACTOR_WEIGHTS",
        "DEFAULT_FACTOR_WEIGHTS",
        "SLOAN_ACCRUALS_THRESHOLD",
    }
    functions = {
        "to_num",
        "winsorise",
        "mad_zscore",
        "elite_factor_score",
        "missing_factor_penalty",
        "compute_valuation_subscore",
        "compute_rank_by_sector",
        "compute_conviction_scores_elite",
        "compute_cross_sectional_scores",
    }
    nodes = [
        node for node in tree.body
        if (
            isinstance(node, ast.FunctionDef) and node.name in functions
        ) or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id in constants
                for target in node.targets
            )
        )
    ]
    namespace = {"np": np, "pd": pd}
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def _scoring_input(size=48):
    sectors = [
        "Information Technology", "Financials", "Health Care", "Energy"
    ]
    frame = pd.DataFrame({
        "Sector": [sectors[index % len(sectors)] for index in range(size)],
        "Eligible": True,
        "P/E": np.linspace(8, 55, size),
        "Fwd P/E": np.linspace(7, 48, size),
        "PEG": np.linspace(0.6, 2.2, size),
        "Quality Score": np.linspace(30, 95, size),
        "Earn Traj": np.linspace(0.7, 1.6, size),
        "FCF Yield%": np.linspace(-1, 8, size),
        "EV/EBITDA": np.linspace(4, 30, size),
        "Piotroski F": np.linspace(1, 9, size),
        "Sloan Ratio": np.linspace(-0.1, 0.15, size),
        "Momentum Score": np.linspace(-1, 1, size),
    })
    frame.loc[0, "P/E"] = np.inf
    frame.loc[1, "FCF Yield%"] = np.nan
    frame.loc[2, "Quality Score"] = np.inf
    return frame


def _score(scoring, frame):
    scored = scoring["compute_rank_by_sector"](frame)
    scored = scoring["compute_conviction_scores_elite"](scored)
    scored = scoring["compute_cross_sectional_scores"](scored)
    scored["Overall Score"] = scored[
        ["Score", "CS Score", "Conviction Score"]
    ].mean(axis=1)
    return scored


def test_scoring_weights_missing_inputs_and_momentum_independence():
    scoring = _load_scoring()
    for weights in (
        *scoring["SECTOR_FACTOR_WEIGHTS"].values(),
        scoring["DEFAULT_FACTOR_WEIGHTS"],
    ):
        assert sum(weights.values()) == pytest.approx(1.0)
        assert weights["momentum"] == 0

    frame = _scoring_input()
    scored = _score(
        scoring, frame.drop(columns=["FCF Yield%", "EV/EBITDA"])
    )
    assert {"Score", "Rank", "CS Score", "Conviction Score", "Overall Score"} <= set(
        scored.columns
    )
    overall = pd.to_numeric(
        scored["Overall Score"], errors="coerce"
    ).to_numpy(dtype=float)
    assert np.isfinite(overall[~np.isnan(overall)]).all()
    expected_overall = scored[["Score", "CS Score", "Conviction Score"]].apply(
        pd.to_numeric, errors="coerce"
    ).mean(axis=1)
    np.testing.assert_allclose(
        overall,
        expected_overall.to_numpy(dtype=float),
        equal_nan=True,
    )

    changed_momentum = frame.drop(columns=["FCF Yield%", "EV/EBITDA"]).copy()
    changed_momentum["Momentum Score"] = np.linspace(1000, -1000, len(frame))
    changed = _score(scoring, changed_momentum)
    for column in ("Score", "CS Score", "Conviction Score", "Overall Score"):
        np.testing.assert_allclose(
            pd.to_numeric(scored[column], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(changed[column], errors="coerce").to_numpy(dtype=float),
            equal_nan=True,
        )


def test_evaluation_handles_infinities_and_synthetic_prices(tmp_path):
    tickers = [f"TEST{index:02d}" for index in range(12)]
    run_dates = [date(2025, 1, 6), date(2025, 1, 13)]
    archive_rows = []
    for run_index, run_date in enumerate(run_dates):
        for ticker_index, ticker in enumerate(tickers):
            score = float(ticker_index)
            if ticker_index == 0:
                score = np.inf
            archive_rows.append({
                "run_timestamp": f"2025-01-{6 + 7 * run_index:02d}T22:00:00Z",
                "run_id": f"run-{run_index}",
                "run_date": run_date,
                "Ticker": ticker,
                "Sector": "Technology",
                "Score": score,
                "Overall Score": score,
                "CS Score": float(ticker_index),
                "Conviction Score": float(ticker_index),
            })

    dates = pd.bdate_range("2025-01-02", periods=280)
    price_rows = []
    for ticker_index, ticker in enumerate(tickers):
        closes = 100 * (1 + ticker_index / 1000) ** np.arange(len(dates))
        price_rows.extend(
            {"date": day.date(), "ticker": ticker, "close": close}
            for day, close in zip(dates, closes)
        )
    spy = 500 * 1.0002 ** np.arange(len(dates))
    price_rows.extend(
        {"date": day.date(), "ticker": "SPY", "close": close}
        for day, close in zip(dates, spy)
    )

    archive_path = tmp_path / "archive.parquet"
    prices_path = tmp_path / "prices.parquet"
    pd.DataFrame(archive_rows).to_parquet(archive_path, index=False)
    pd.DataFrame(price_rows).to_parquet(prices_path, index=False)
    evaluator.ARCHIVE_PATH = archive_path
    evaluator.PRICE_PATH = prices_path

    archive, prices = evaluator.load_data()
    forward = evaluator.compute_forward_returns(archive, prices)
    ic = evaluator.compute_ic(forward)
    backtest = evaluator.top_n_backtest(forward, "Overall Score", n=5)
    assert len(forward) == len(archive)
    assert not np.isinf(forward.select_dtypes(include="number").to_numpy()).any()
    assert not ic.empty
    assert "Overall Score_IC" in ic.columns
    assert not backtest.empty
