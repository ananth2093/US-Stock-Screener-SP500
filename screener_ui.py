from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ui_theme import render_header

SCORE_COLUMNS = (
    "Score",
    "Overall Score",
    "CS Score",
    "Conviction Score",
    "Quality Score",
)
MULTIPLE_COLUMNS = {"P/E", "Fwd P/E", "PEG", "EV/EBITDA", "P/E vs Sector Med"}


def _snapshot_frame(frame):
    result = frame.copy()
    if "Sector" not in result:
        result["Sector"] = "Unknown"
    if "Ticker" not in result:
        result["Ticker"] = result.index.astype(str)
    if "Overall Score" not in result:
        result["Overall Score"] = result.get("Score", np.nan)
    if "Eligible" not in result:
        result["Eligible"] = True
    return result


def _first_column(frame, names):
    return next((name for name in names if name in frame.columns), None)


def _metric_value(value, suffix=""):
    value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return f"{value:,.2f}{suffix}" if pd.notna(value) else "—"


def _display_frame(
    frame, market_cap_column, market_cap_divisor, market_cap_unit, currency
):
    result = frame.copy()
    if market_cap_column and market_cap_column in result:
        result["Market Cap"] = (
            pd.to_numeric(result[market_cap_column], errors="coerce")
            / market_cap_divisor
        )
        if market_cap_column != "Market Cap":
            result = result.drop(columns=[market_cap_column])
    symbol_column = _first_column(result, ("YF Ticker", "Ticker"))
    if symbol_column:
        symbols = result[symbol_column].astype(str).str.strip()
        if symbol_column == "Ticker":
            symbols = symbols.str.replace(".", "-", regex=False)
        result["Quote"] = "https://finance.yahoo.com/quote/" + symbols + "/"
    return result


def _column_config(frame, market_cap_unit, currency):
    config = {}
    for column in frame.columns:
        if column == "Ticker":
            config[column] = st.column_config.TextColumn(
                "Ticker", pinned="left"
            )
        elif column == "Quote":
            config[column] = st.column_config.LinkColumn(
                "Quote", display_text="Yahoo"
            )
        elif column in SCORE_COLUMNS:
            config[column] = st.column_config.ProgressColumn(
                column, min_value=0, max_value=100, format="%.1f"
            )
        elif column == "Market Cap":
            config[column] = st.column_config.NumberColumn(
                f"Market Cap ({currency}{market_cap_unit})",
                format=f"{currency}%.2f{market_cap_unit}",
            )
        elif column.endswith("%") or column in {
            "Ret 1Mo%", "Ret 3Mo%", "Ret 6Mo%", "Rel Str SPY",
            "Rel Str Nifty", "MC% of S&P500", "MC% of Index",
        }:
            config[column] = st.column_config.NumberColumn(
                column, format="%.1f%%"
            )
        elif column in MULTIPLE_COLUMNS:
            config[column] = st.column_config.NumberColumn(
                column, format="%.1fx"
            )
        elif pd.api.types.is_numeric_dtype(frame[column]):
            config[column] = st.column_config.NumberColumn(
                column, format="%.2f"
            )
    return config


def _filter_frame(
    frame,
    sectors,
    market_cap_column,
    market_cap_min,
    pe_max,
    peg_max,
    score_min,
    hide_ineligible,
    search,
):
    result = frame.copy()
    if sectors:
        result = result[result["Sector"].isin(sectors)]
    if market_cap_column and market_cap_column in result:
        market_cap = pd.to_numeric(result[market_cap_column], errors="coerce")
        result = result[market_cap.isna() | (market_cap >= market_cap_min)]
    for column, maximum in (("P/E", pe_max), ("PEG", peg_max)):
        if column in result:
            values = pd.to_numeric(result[column], errors="coerce")
            result = result[values.isna() | (values <= maximum)]
    score = pd.to_numeric(result["Overall Score"], errors="coerce")
    result = result[score.isna() | (score >= score_min)]
    if hide_ineligible:
        result = result[result["Eligible"].fillna(False).astype(bool)]
    if search.strip():
        result = result[
            result["Ticker"].astype(str).str.contains(
                search.strip(), case=False, regex=False, na=False
            )
        ]
    return result


def _overview(frame, universe_size):
    score = pd.to_numeric(frame["Overall Score"], errors="coerce")
    eligible_count = (
        int(frame["Eligible"].fillna(False).astype(bool).sum())
        if "Eligible" in frame else len(frame)
    )
    sector_scores = (
        frame.assign(_score=score)
        .groupby("Sector", dropna=True)["_score"]
        .mean()
        .sort_values(ascending=False)
    )
    top_sector = sector_scores.index[0] if not sector_scores.empty else "—"
    top_sector_score = sector_scores.iloc[0] if not sector_scores.empty else np.nan

    metrics = st.columns(5)
    metrics[0].metric("Stocks screened", f"{universe_size:,}")
    metrics[1].metric("Eligible", f"{eligible_count:,}")
    metrics[2].metric("Median Overall Score", _metric_value(score.median()))
    metrics[3].metric(
        "Top sector",
        str(top_sector),
        f"Avg Overall {_metric_value(top_sector_score)}",
    )
    breadth_column = _first_column(
        frame, ("vs MA200", "Price vs MA200%", "Above MA200")
    )
    if breadth_column:
        breadth = pd.to_numeric(frame[breadth_column], errors="coerce")
        if pd.api.types.is_bool_dtype(frame[breadth_column]):
            above_ma = frame[breadth_column].fillna(False).astype(bool)
        else:
            above_ma = breadth > 0
        metrics[4].metric(
            "Above MA200",
            f"{above_ma.mean() * 100:.1f}%",
        )
    else:
        metrics[4].metric("Universe", f"{universe_size:,}", "constituents")

    left, right = st.columns(2)
    if score.notna().any():
        histogram = (
            alt.Chart(pd.DataFrame({"Overall Score": score.dropna()}))
            .mark_bar(color="#4F8BF9", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Overall Score:Q", bin=alt.Bin(maxbins=24), title="Overall Score"),
                y=alt.Y("count():Q", title="Stocks"),
                tooltip=[alt.Tooltip("count():Q", title="Stocks")],
            )
            .properties(height=280)
        )
        left.altair_chart(histogram, width="stretch")
    sector_chart_data = (
        frame.assign(_score=score)
        .groupby("Sector", dropna=True)["_score"]
        .mean()
        .rename("Average Overall Score")
        .reset_index()
        .sort_values("Average Overall Score")
    )
    if not sector_chart_data.empty:
        sector_chart = (
            alt.Chart(sector_chart_data)
            .mark_bar(color="#4F8BF9", cornerRadiusEnd=3)
            .encode(
                x=alt.X("Average Overall Score:Q", title="Average Overall Score"),
                y=alt.Y("Sector:N", sort="-x", title=None),
                tooltip=["Sector", alt.Tooltip("Average Overall Score:Q", format=".1f")],
            )
            .properties(height=280)
        )
        right.altair_chart(sector_chart, width="stretch")


def _top_picks(
    frame, market_cap_column, market_cap_divisor, market_cap_unit, currency
):
    cap_by_sector = st.checkbox(
        "Limit to three stocks per sector", value=True, key="top_picks_sector_cap"
    )
    picks = frame.sort_values(
        "Overall Score", ascending=False, na_position="last"
    )
    if cap_by_sector and "Sector" in picks:
        picks = picks.groupby("Sector", sort=False, group_keys=False).head(3)
    picks = picks.head(20)
    st.caption(
        "Top 20 by Overall Score. The sector cap is on by default. "
        "Educational only; not investment advice."
    )
    if picks.empty:
        st.info("No stocks match the current filters.")
        return
    display = _display_frame(
        picks, market_cap_column, market_cap_divisor, market_cap_unit, currency
    )
    st.dataframe(
        display,
        column_config=_column_config(display, market_cap_unit, currency),
        width="stretch",
        height=520,
        hide_index=True,
    )


def _screener(frame, market_cap_column, market_cap_divisor, market_cap_unit, currency):
    if frame.empty:
        st.info("No stocks match the current filters.")
        return
    display = _display_frame(
        frame, market_cap_column, market_cap_divisor, market_cap_unit, currency
    )
    st.dataframe(
        display,
        column_config=_column_config(display, market_cap_unit, currency),
        width="stretch",
        height=650,
        hide_index=True,
    )
    st.download_button(
        "Download filtered CSV",
        data=display.drop(columns=["Quote"], errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name="screener_filtered.csv",
        mime="text/csv",
    )


def _stock_detail(frame, archive_path, currency):
    if frame.empty:
        st.info("No stocks match the current filters.")
        return
    tickers = sorted(frame["Ticker"].astype(str).unique())
    ticker = st.selectbox("Ticker", tickers, key="detail_ticker")
    row = frame[frame["Ticker"].astype(str) == ticker].iloc[0]
    sector = row.get("Sector", "—")
    price_column = _first_column(frame, ("Price", "Price ($)", "Price (Rs)"))
    price = row.get(price_column) if price_column else np.nan
    rank = row.get("Rank", np.nan)
    st.subheader(f"{ticker} · {sector}")
    summary = st.columns(4)
    summary[0].metric("Price", _metric_value(price, f" {currency}"))
    summary[1].metric("Overall Score", _metric_value(row.get("Overall Score")))
    summary[2].metric("Sector Rank", _metric_value(rank))
    eligible = row.get("Eligible", True)
    eligible = bool(eligible) if pd.notna(eligible) else False
    summary[3].metric("Eligibility", "Eligible" if eligible else "Not eligible")

    factor_columns = [
        column for column in
        ("Score", "Quality Score", "CS Score", "Conviction Score")
        if column in frame
    ]
    if factor_columns:
        peer = frame[frame["Sector"] == sector]
        factors = pd.DataFrame({
            "Factor": factor_columns,
            "Selected stock": [
                pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
                for column in factor_columns
            ],
            "Sector median": [
                pd.to_numeric(peer[column], errors="coerce").median()
                for column in factor_columns
            ],
        }).melt("Factor", var_name="Series", value_name="Score")
        chart = (
            alt.Chart(factors)
            .mark_bar()
            .encode(
                x=alt.X("Score:Q", title="Score (0–100)"),
                y=alt.Y("Factor:N", title=None),
                color=alt.Color("Series:N", scale=alt.Scale(
                    domain=["Selected stock", "Sector median"],
                    range=["#4F8BF9", "#7C8798"],
                )),
                xOffset="Series:N",
                tooltip=["Factor", "Series", alt.Tooltip("Score:Q", format=".1f")],
            )
            .properties(height=220)
        )
        st.altair_chart(chart, width="stretch")

    fundamental_columns = [
        ("P/E", "P/E"),
        ("Fwd P/E", "Forward P/E"),
        ("PEG", "PEG"),
        ("ROIC%", "ROIC"),
        ("ROE%", "ROE"),
        ("FCF Yield%", "FCF Yield"),
    ]
    fundamentals = [
        (label, row.get(column))
        for column, label in fundamental_columns
        if column in frame
    ]
    if fundamentals:
        st.markdown("#### Fundamentals")
        for start in range(0, len(fundamentals), 3):
            columns = st.columns(3)
            for column, (label, value) in zip(columns, fundamentals[start:start + 3]):
                suffix = "%" if label in {"ROIC", "ROE", "FCF Yield"} else ""
                column.metric(label, _metric_value(value, suffix))

    history_file = Path(archive_path) if archive_path else None
    if history_file and history_file.exists():
        try:
            history = pd.read_parquet(history_file)
            ticker_column = _first_column(history, ("Ticker", "ticker"))
            timestamp_column = _first_column(history, ("run_timestamp", "Run Timestamp"))
            score_column = _first_column(history, ("Overall Score", "Score"))
            if ticker_column and timestamp_column and score_column:
                history = history[
                    history[ticker_column].astype(str).str.upper() == ticker.upper()
                ].copy()
                history[timestamp_column] = pd.to_datetime(
                    history[timestamp_column], errors="coerce", utc=True
                )
                history = history.dropna(subset=[timestamp_column]).sort_values(timestamp_column)
                if not history.empty:
                    st.markdown("#### Score history")
                    st.line_chart(
                        history.set_index(timestamp_column)[score_column],
                        width="stretch",
                    )
                    return
        except Exception:
            pass
    st.caption("Score history is unavailable in this deployment.")


def _sectors(frame):
    if frame.empty:
        st.info("Sector data is unavailable.")
        return
    numeric = [
        column for column in
        ("Overall Score", "Quality Score", "Score", "P/E", "FCF Yield%", "EV/EBITDA")
        if column in frame
    ]
    table = frame.groupby("Sector", dropna=False).agg(
        Stocks=("Ticker", "count"),
        **{column: (column, "median") for column in numeric},
    ).reset_index()
    st.dataframe(
        table,
        column_config=_column_config(table, "B", "$"),
        width="stretch",
        hide_index=True,
    )
    heat_factors = [
        column for column in
        ("Overall Score", "Quality Score", "CS Score", "Conviction Score")
        if column in frame
    ]
    if len(heat_factors) > 1:
        medians = frame.groupby("Sector")[heat_factors].median()
        z_scores = (medians - medians.mean()) / medians.std(ddof=0).replace(0, np.nan)
        heat = z_scores.fillna(0).rename_axis("Sector").reset_index().melt(
            "Sector", var_name="Factor", value_name="Z-score"
        )
        chart = (
            alt.Chart(heat)
            .mark_rect()
            .encode(
                x=alt.X("Factor:N", title=None),
                y=alt.Y("Sector:N", title=None),
                color=alt.Color("Z-score:Q", scale=alt.Scale(
                    scheme="redblue", domainMid=0
                )),
                tooltip=["Sector", "Factor", alt.Tooltip("Z-score:Q", format=".2f")],
            )
            .properties(height=max(220, 32 * frame["Sector"].nunique()))
        )
        st.altair_chart(chart, width="stretch")


def render_screener_app(
    snapshots,
    *,
    title,
    subtitle,
    currency,
    market_cap_column,
    market_cap_divisor,
    market_cap_unit,
    data_as_of=None,
    archive_path=None,
    render_model=None,
    render_guide=None,
    default_universe=None,
):
    frames = {name: _snapshot_frame(frame) for name, frame in snapshots.items()}
    names = list(frames)
    if not names:
        names = ["Snapshot"]
        frames = {"Snapshot": pd.DataFrame()}
    with st.sidebar:
        if len(names) > 1:
            universe = st.selectbox(
                "Universe", names,
                index=names.index(default_universe) if default_universe in names else 0,
            )
        else:
            universe = names[0]
        scr = frames[universe]
        all_sectors = sorted(scr["Sector"].dropna().astype(str).unique()) if not scr.empty else []
        sectors = st.multiselect("Sectors", all_sectors, default=all_sectors)
        cap_label = f"Minimum market cap ({currency}{market_cap_unit})"
        cap_min = st.number_input(cap_label, min_value=0.0, value=0.0, step=0.5)
        pe_max = st.number_input("Maximum P/E", min_value=0.0, value=9999.0, step=10.0)
        peg_max = st.number_input("Maximum PEG", min_value=0.0, value=999.0, step=0.5)
        score_min = st.number_input(
            "Minimum Overall Score", min_value=0.0, max_value=100.0, value=0.0, step=5.0
        )
        hide_ineligible = st.checkbox("Hide ineligible", value=False)
        search = st.text_input("Search ticker")
        sort_by = st.selectbox(
            "Sort by",
            ["Overall Score", "Score", "CS Score", "Market Cap", "Ticker"],
        )

    badge = f"{data_as_of} · {len(scr):,} stocks" if data_as_of else f"{len(scr):,} stocks"
    render_header(title, subtitle, badge)
    if scr.empty:
        st.info("No snapshot is available yet. Run the data update workflow first.")
        filtered = scr.copy()
    else:
        filtered = _filter_frame(
            scr,
            sectors,
            market_cap_column,
            cap_min * market_cap_divisor,
            pe_max,
            peg_max,
            score_min,
            hide_ineligible,
            search,
        )
        sort_column = {
            "Overall Score": "Overall Score",
            "Score": "Score",
            "CS Score": "CS Score",
            "Market Cap": market_cap_column,
            "Ticker": "Ticker",
        }.get(sort_by, "Overall Score")
        if sort_column and sort_column in filtered:
            filtered = filtered.sort_values(
                sort_column,
                ascending=sort_by == "Ticker",
                na_position="last",
            )

    overview_tab, picks_tab, screener_tab, detail_tab, sectors_tab, model_tab, guide_tab = st.tabs(
        ["Overview", "Top Picks", "Screener", "Stock Detail", "Sectors", "Model & Backtest", "Guide"]
    )
    with overview_tab:
        if scr.empty:
            st.info("Overview will appear when a snapshot is available.")
        else:
            _overview(scr, len(scr))
    with picks_tab:
        _top_picks(
            filtered, market_cap_column, market_cap_divisor,
            market_cap_unit, currency,
        )
    with screener_tab:
        _screener(filtered, market_cap_column, market_cap_divisor, market_cap_unit, currency)
    with detail_tab:
        _stock_detail(filtered, archive_path, currency)
    with sectors_tab:
        _sectors(scr)
    with model_tab:
        st.info(
            "Historical model metrics are sample-dependent; price-factor studies "
            "use current constituents and can contain survivorship bias."
        )
        if render_model:
            render_model()
        else:
            st.caption("Model and backtest reports will appear after scheduled runs.")
    with guide_tab:
        if render_guide:
            render_guide()
        else:
            st.caption("See the repository README for scoring methodology.")
