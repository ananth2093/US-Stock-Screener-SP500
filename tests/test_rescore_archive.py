import pandas as pd

import rescore_archive


def _archive_rows(timestamp, tickers, *, score_offset=0):
    rows = []
    for index, ticker in enumerate(tickers):
        rows.append({
            "run_timestamp": timestamp,
            "run_id": timestamp[-5:],
            "Ticker": ticker,
            "Sector": "Information Technology",
            "Eligible": True,
            "Score": 40.0 + index + score_offset,
            "Rank": index + 1,
            "CS Score": 45.0 + index,
            "Conviction Score": 50.0 + index,
            "Overall Score": 45.0 + index,
            "P/E": 10.0 + index,
            "Fwd P/E": 9.0 + index,
            "PEG": 0.8 + index / 20,
            "Quality Score": 30.0 + index * 2,
            "Earn Traj": 0.8 + index / 20,
            "FCF Yield%": 2.0 + index / 10,
            "EV/EBITDA": 5.0 + index / 2,
            "Piotroski F": 5.0,
            "Sloan Ratio": 0.02,
        })
    return rows


def test_rescore_is_idempotent_and_leaves_post_cutoff_rows_untouched(
    tmp_path, monkeypatch, capsys
):
    tickers = [f"TEST{index:02d}" for index in range(12)]
    rows = (
        _archive_rows("2026-12-10T20:00:00Z", tickers)
        + _archive_rows("2026-12-10T21:00:00Z", tickers, score_offset=3)
        + _archive_rows(
            "2026-12-11T21:00:00Z", ["POST1", "POST2"], score_offset=7
        )
    )
    path = tmp_path / "prediction_archive.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    monkeypatch.setattr(rescore_archive, "ARCHIVE_PATH", path)

    rescore_archive.main()
    first_output = capsys.readouterr().out
    assert "Rows re-scored: 24" in first_output
    assert "Snapshots re-scored: 2" in first_output
    migrated = pd.read_parquet(path)
    assert len(migrated) == len(rows)
    for column in rescore_archive.SCORING_COLUMNS:
        assert migrated.loc[:23, f"{column}_v1"].notna().all()

    post_mask = pd.to_datetime(
        migrated["run_timestamp"], utc=True
    ).ge(rescore_archive.CUTOFF)
    post = migrated[post_mask]
    original_post = pd.DataFrame(rows).iloc[-2:]
    for column in rescore_archive.SCORING_COLUMNS:
        assert post[column].tolist() == original_post[column].tolist()
        assert post[f"{column}_v1"].isna().all()

    contents = path.read_bytes()
    rescore_archive.main()
    assert "nothing to re-score" in capsys.readouterr().out
    assert path.read_bytes() == contents
