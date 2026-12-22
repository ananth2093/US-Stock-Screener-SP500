import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd


CUTOFF = pd.Timestamp("2026-12-10T22:50:00Z")
ARCHIVE_PATH = Path(__file__).parent / "data" / "prediction_archive.parquet"
SCORING_COLUMNS = [
    "Score",
    "Rank",
    "CS Score",
    "Conviction Score",
    "Overall Score",
]
NAMES = {
    "to_num",
    "winsorise",
    "mad_zscore",
    "elite_factor_score",
    "missing_factor_penalty",
    "compute_valuation_subscore",
    "compute_conviction_scores_elite",
    "compute_cross_sectional_scores",
    "compute_rank_by_sector",
    "SECTOR_FACTOR_WEIGHTS",
    "DEFAULT_FACTOR_WEIGHTS",
    "SLOAN_ACCRUALS_THRESHOLD",
}


def load_scoring(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef) and node.name in NAMES
        )
        or (
            isinstance(node, ast.Assign)
            and any(getattr(target, "id", None) in NAMES for target in node.targets)
        )
    ]
    namespace = {"pd": pd, "np": np}
    exec(compile(ast.Module(keep, []), str(path), "exec"), namespace)
    assert NAMES <= set(namespace), NAMES - set(namespace)
    return namespace


def rescore(namespace, snapshot):
    scr = snapshot.drop(columns=SCORING_COLUMNS).copy()
    scr["Eligible"] = snapshot["Score"].notna()
    scr = namespace["compute_rank_by_sector"](scr)
    scr["Score"] = pd.to_numeric(scr["Score"], errors="coerce")
    scr = namespace["compute_conviction_scores_elite"](scr)
    scr = namespace["compute_cross_sectional_scores"](scr)
    scr["Overall Score"] = scr[["Score", "CS Score", "Conviction Score"]].apply(
        pd.to_numeric, errors="coerce"
    ).mean(axis=1, skipna=True)
    return scr[SCORING_COLUMNS]


def main():
    archive = pd.read_parquet(ARCHIVE_PATH)
    run_timestamps = pd.to_datetime(archive["run_timestamp"], utc=True, errors="coerce")
    selected = run_timestamps.lt(CUTOFF)
    if "Score_v1" in archive.columns:
        selected &= archive["Score_v1"].isna()
    if not selected.any():
        print("nothing to re-score")
        return

    namespace = load_scoring(Path(__file__).with_name("screener_app_legacy.py"))
    for column in SCORING_COLUMNS:
        version_column = f"{column}_v1"
        if version_column not in archive.columns:
            archive[version_column] = archive[column].where(
                pd.Series(False, index=archive.index)
            )
        archive.loc[selected, version_column] = archive.loc[selected, column]

    selected_times = run_timestamps.loc[selected].drop_duplicates()
    for run_timestamp in selected_times:
        snapshot_mask = selected & run_timestamps.eq(run_timestamp)
        snapshot = archive.loc[snapshot_mask]
        scores = rescore(namespace, snapshot)
        for column in SCORING_COLUMNS:
            values = pd.to_numeric(scores[column], errors="coerce")
            if pd.api.types.is_integer_dtype(archive[column].dtype) and values.isna().any():
                archive[column] = pd.to_numeric(archive[column], errors="coerce").astype("float64")
            archive.loc[snapshot_mask, column] = values.to_numpy()

    old_score = pd.to_numeric(archive.loc[selected, "Score_v1"], errors="coerce")
    new_score = pd.to_numeric(archive.loc[selected, "Score"], errors="coerce")
    correlation = old_score.corr(new_score)

    temporary_path = ARCHIVE_PATH.with_name(f"{ARCHIVE_PATH.name}.tmp")
    try:
        archive.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, ARCHIVE_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"Rows re-scored: {int(selected.sum())}")
    print(f"Snapshots re-scored: {int(run_timestamps.loc[selected].nunique())}")
    print(f"Score corr(old, new): {correlation:.4f}")


if __name__ == "__main__":
    main()
