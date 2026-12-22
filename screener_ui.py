from pathlib import Path
from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from ui_theme import (
    fetch_market_pulse,
    format_currency,
    render_header,
    render_kpi_card,
    render_market_pulse,
    score_gauge_svg,
    sparkline_svg,
)

SCORE_COLUMNS = (
    "Score",
    "Overall Score",
    "CS Score",
    "Conviction Score",
    "Quality Score",
)
MULTIPLE_COLUMNS = {"P/E", "Fwd P/E", "PEG", "EV/EBITDA", "P/E vs Sector Med"}
CHART_PALETTE = ["#7C3AED", "#06B6D4"]


def _close_series(data, symbol, symbols):
    if data is None or data.empty:
        return pd.Series(dtype=float)
    close = None
    if isinstance(data.columns, pd.MultiIndex):
        for key in ((symbol, "Close"), ("Close", symbol)):
            if key in data.columns:
                close = data[key]
                break
        if close is None and len(symbols) == 1 and "Close" in data.columns.get_level_values(0):
            close = data["Close"]
    elif "Close" in data.columns:
        close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return (
        pd.to_numeric(close, errors="coerce").dropna()
        if close is not None else pd.Series(dtype=float)
    )


@st.cache_data(ttl=3600)
def _fetch_price_sparklines(symbols):
    symbols = tuple(dict.fromkeys(str(symbol) for symbol in symbols if str(symbol).strip()))
    if not symbols:
        return {}
    try:
        data = yf.download(
            list(symbols), period="1mo", interval="1d", group_by="ticker",
            auto_adjust=True, progress=False, threads=False, timeout=5,
        )
    except Exception:
        return {}
    result = {}
    for symbol in symbols:
        close = _close_series(data, symbol, symbols)
        if len(close) > 1:
            result[symbol] = close.tail(30).astype(float).tolist()
    return result


@st.cache_data(ttl=3600)
def _fetch_year_history(symbol):
    symbol = str(symbol).strip()
    if not symbol:
        return pd.DataFrame()
    try:
        data = yf.download(
            symbol, period="1y", interval="1d", auto_adjust=True,
            progress=False, threads=False, timeout=5,
        )
    except Exception:
        return pd.DataFrame()
    close = _close_series(data, symbol, (symbol,))
    if close.empty:
        return pd.DataFrame()
    return close.rename("Price").rename_axis("Date").reset_index()


def _frame_sparklines(frame, limit=50):
    if frame.empty or "Ticker" not in frame:
        return {}
    pairs = pd.DataFrame({"Ticker": frame["Ticker"].astype(str)})
    if "YF Ticker" in frame:
        symbols = frame["YF Ticker"].fillna("").astype(str).str.strip()
        pairs["Symbol"] = symbols.where(symbols.ne(""), pairs["Ticker"])
    else:
        pairs["Symbol"] = pairs["Ticker"].str.replace(".", "-", regex=False)
    pairs = pairs.drop_duplicates("Ticker").head(limit)
    data = _fetch_price_sparklines(tuple(pairs["Symbol"]))
    return {
        row["Ticker"]: data[row["Symbol"]]
        for _, row in pairs.iterrows()
        if row["Symbol"] in data
    }


def _with_sparklines(frame, limit=50):
    sparklines = _frame_sparklines(frame, limit=limit)
    if not sparklines:
        return frame.copy()
    result = frame.copy()
    result["30D Price"] = result["Ticker"].map(sparklines)
    return result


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
        elif column == "30D Price":
            config[column] = st.column_config.LineChartColumn("30D price")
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

    kpis = [
        ("Stocks screened", f"{universe_size:,}", "monitoring", None, None),
        ("Eligible", f"{eligible_count:,}", "verified", None, None),
        ("Median score", _metric_value(score.median()), "speed", None, None),
        ("Top sector", str(top_sector), "leaderboard", f"Avg {_metric_value(top_sector_score)}", None),
    ]
    breadth_column = _first_column(
        frame, ("vs MA200", "Price vs MA200%", "Above MA200")
    )
    if breadth_column:
        breadth = pd.to_numeric(frame[breadth_column], errors="coerce")
        if pd.api.types.is_bool_dtype(frame[breadth_column]):
            above_ma = frame[breadth_column].fillna(False).astype(bool)
        else:
            above_ma = breadth > 0
        kpis.append(
            ("Above MA200", f"{above_ma.mean() * 100:.1f}%", "show_chart", None, None)
        )
    columns = st.columns(len(kpis))
    for column, (label, value, icon, delta, positive) in zip(columns, kpis):
        render_kpi_card(
            column, label, value, delta=delta, icon=icon,
            delta_positive=positive,
        )

    left, right = st.columns(2)
    if score.notna().any():
        histogram = (
            alt.Chart(pd.DataFrame({"Overall Score": score.dropna()}))
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Overall Score:Q", bin=alt.Bin(maxbins=24), title="Overall Score"),
                y=alt.Y("count():Q", title="Stocks"),
                color=alt.Color(
                    "Overall Score:Q",
                    bin=alt.Bin(maxbins=24),
                    scale=alt.Scale(
                        domain=[0, 40, 70, 100],
                        range=["#F43F5E", "#F59E0B", "#10B981", "#06B6D4"],
                        clamp=True,
                    ),
                    legend=None,
                ),
                tooltip=[alt.Tooltip("count():Q", title="Stocks")],
            )
            .properties(height=280)
            .configure_view(strokeOpacity=0)
        )
        left.markdown("#### Score distribution")
        left.altair_chart(histogram, width="stretch")
    heat_factors = [
        column for column in
        ("Overall Score", "Quality Score", "CS Score", "Conviction Score")
        if column in frame
    ]
    if heat_factors:
        sector_heat = frame.groupby("Sector", dropna=True)[heat_factors].median()
        heat_data = sector_heat.rename_axis("Sector").reset_index().melt(
            "Sector", var_name="Factor", value_name="Median score"
        )
        factor_axis = alt.Axis(
            labelAngle=-30,
            labelOverlap=False,
            labelLimit=160,
            labelFontSize=10,
            labelPadding=8,
        )
        heat_base = alt.Chart(heat_data).encode(
            x=alt.X("Factor:N", title=None, axis=factor_axis),
            y=alt.Y("Sector:N", title=None, sort="ascending"),
        )
        heatmap = heat_base.mark_rect(
            cornerRadius=4, stroke="#0B1020", strokeWidth=2
        ).encode(
            color=alt.Color(
                "Median score:Q",
                scale=alt.Scale(range=CHART_PALETTE),
                legend=alt.Legend(title="Median score"),
            ),
            tooltip=[
                "Sector", "Factor",
                alt.Tooltip("Median score:Q", format=".1f"),
            ],
        )
        heat_labels = heat_base.mark_text(
            color="#F8FAFC", fontSize=10, fontWeight=600
        ).encode(
            text=alt.Text("Median score:Q", format=".0f")
        )
        sector_heatmap = (
            (heatmap + heat_labels)
            .properties(height=max(250, 28 * sector_heat.shape[0]))
            .configure_view(strokeOpacity=0)
        )
        right.markdown("#### Sector factor map")
        right.altair_chart(sector_heatmap, width="stretch")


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
    sparkline_map = _frame_sparklines(picks, limit=20)
    name_column = _first_column(picks, ("Company", "Company Name", "Name"))
    price_column = _first_column(picks, ("Price", "Price ($)", "Price (Rs)"))
    cap_values = (
        pd.to_numeric(picks[market_cap_column], errors="coerce") / market_cap_divisor
        if market_cap_column in picks else pd.Series(np.nan, index=picks.index)
    )
    cards = []
    for rank, (index, row) in enumerate(picks.iterrows(), start=1):
        ticker = str(row.get("Ticker", "—"))
        company_value = row.get(name_column) if name_column else None
        company = "" if pd.isna(company_value) else str(company_value).strip()
        sector_value = row.get("Sector", "—")
        sector = "—" if pd.isna(sector_value) else str(sector_value)
        details = []
        if price_column:
            details.append(
                ("Price", format_currency(row.get(price_column), currency, 2))
            )
        cap = cap_values.loc[index]
        details.append((
            "Market cap",
            f"{format_currency(cap, currency, 2)}{market_cap_unit}"
            if pd.notna(cap) else "—",
        ))
        for column, label, suffix in (
            ("P/E", "P/E", "x"),
            ("Fwd P/E", "Forward P/E", "x"),
            ("Ret 1Mo%", "1M return", "%"),
            ("Momentum Score", "Momentum", ""),
        ):
            if column in picks and len(details) < 4:
                details.append((label, _metric_value(row.get(column), suffix)))
        details = details[:4]
        metrics_html = "".join(
            "<div><span class='pick-metric-label'>"
            f"{escape(label)}</span><span class='pick-metric-value'>"
            f"{escape(value)}</span></div>"
            for label, value in details
        )
        points = sparkline_map.get(ticker, [])
        spark_color = "#10B981" if len(points) < 2 or points[-1] >= points[0] else "#F43F5E"
        spark_html = sparkline_svg(points, width=260, height=32, color=spark_color)
        cards.append(
            f"<article class='top-pick-card' style='animation-delay:{min((rank - 1) * .035, .42):.3f}s'>"
            "<div class='pick-head'>"
            f"<span class='rank-badge'>#{rank}</span><div><div class='ticker-chip'>"
            f"{escape(ticker)}</div><span class='sector-chip'>{escape(sector)}</span>"
            + (f"<div class='pick-metric-label'>{escape(company)}</div>" if company else "")
            + "</div>" + score_gauge_svg(row.get("Overall Score"))
            + "</div><div class='pick-metrics'>" + metrics_html
            + "</div><div class='pick-spark'>" + spark_html + "</div></article>"
        )
    st.markdown(
        "<div class='top-picks-grid'>" + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def _screener(frame, market_cap_column, market_cap_divisor, market_cap_unit, currency):
    if frame.empty:
        st.info("No stocks match the current filters.")
        return
    display = _display_frame(
        _with_sparklines(frame, limit=50),
        market_cap_column, market_cap_divisor, market_cap_unit, currency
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
        data=display.drop(
            columns=["Quote", "30D Price"], errors="ignore"
        ).to_csv(index=False).encode("utf-8"),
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
    sector_value = row.get("Sector", "—")
    sector = "—" if pd.isna(sector_value) else str(sector_value)
    price_column = _first_column(frame, ("Price", "Price ($)", "Price (Rs)"))
    price = row.get(price_column) if price_column else np.nan
    rank = row.get("Rank", np.nan)
    rank_label = "—" if pd.isna(rank) else str(int(round(float(rank))))
    eligible = row.get("Eligible", True)
    eligible = bool(eligible) if pd.notna(eligible) else False
    company_column = _first_column(frame, ("Company", "Company Name", "Name"))
    company_value = row.get(company_column) if company_column else None
    company = "" if pd.isna(company_value) else str(company_value).strip()
    gauges = [
        ("Overall", "Overall Score"),
        ("Score", "Score"),
        ("CS", "CS Score"),
        ("Conviction", "Conviction Score"),
    ]
    gauge_html = "".join(
        "<div class='detail-gauge'>" + score_gauge_svg(row.get(column), size=70)
        + f"<span>{escape(label)}</span></div>"
        for label, column in gauges if column in frame
    )
    st.markdown(
        "<div class='v-surface stock-hero' style='display:flex;align-items:center;"
        "justify-content:space-between;gap:1rem;padding:18px 22px;margin:.5rem 0 1rem;"
        "flex-wrap:wrap'><div><div class='ticker-chip' style='font-size:1.55rem'>"
        f"{escape(ticker)}</div><div class='app-subtitle'>"
        f"{escape(company + ' · ' if company else '')}{escape(str(sector))}"
        f" · Rank {escape(rank_label)}</div><div class='pick-metric-value'>"
        f"{escape(format_currency(price, currency, 2))} · "
        f"{'Eligible' if eligible else 'Not eligible'}</div></div>"
        "<div class='detail-gauges'>" + gauge_html + "</div></div>",
        unsafe_allow_html=True,
    )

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
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                x=alt.X("Score:Q", title="Score (0–100)"),
                y=alt.Y("Factor:N", title=None),
                color=alt.Color("Series:N", scale=alt.Scale(
                    domain=["Selected stock", "Sector median"],
                    range=["#7C3AED", "#64748B"],
                )),
                yOffset="Series:N",
                tooltip=["Factor", "Series", alt.Tooltip("Score:Q", format=".1f")],
            )
            .properties(height=220)
            .configure_view(strokeOpacity=0)
        )
        st.markdown("#### Factor profile")
        st.altair_chart(chart, width="stretch")

    yahoo_ticker = row.get("YF Ticker", ticker)
    if pd.isna(yahoo_ticker) or not str(yahoo_ticker).strip():
        yahoo_ticker = ticker.replace(".", "-")
    history = _fetch_year_history(str(yahoo_ticker).strip())
    if not history.empty:
        st.markdown("#### One-year price action")
        area = (
            alt.Chart(history)
            .mark_area(
                color=alt.Gradient(
                    gradient="linear",
                    stops=[
                        alt.GradientStop(offset=0, color="rgba(6,182,212,.02)"),
                        alt.GradientStop(offset=1, color="rgba(124,58,237,.42)"),
                    ],
                    x1=0, y1=0, x2=0, y2=1,
                )
            )
            .encode(
                x=alt.X("Date:T", title=None),
                y=alt.Y("Price:Q", title=f"Price ({currency})"),
                tooltip=[
                    alt.Tooltip("Date:T", format="%Y-%m-%d"),
                    alt.Tooltip("Price:Q", format=",.2f"),
                ],
            )
        )
        line = alt.Chart(history).mark_line(color="#06B6D4", strokeWidth=2.5).encode(
            x="Date:T", y="Price:Q"
        )
        st.altair_chart(
            (area + line).properties(height=290).configure_view(strokeOpacity=0),
            width="stretch",
        )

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
                render_kpi_card(
                    column, label, _metric_value(value, suffix),
                    icon="analytics",
                )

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
                    domain=[-2, 0, 2],
                    range=["#F43F5E", "#94A3B8", "#10B981"],
                    clamp=True,
                )),
                tooltip=["Sector", "Factor", alt.Tooltip("Z-score:Q", format=".2f")],
            )
            .properties(height=max(220, 32 * frame["Sector"].nunique()))
            .configure_view(strokeOpacity=0)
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
        sectors = st.multiselect(
            "Sectors", all_sectors, default=[], placeholder="All sectors"
        )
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

    badge = f"Data as of {data_as_of}" if data_as_of else None
    render_header(title, subtitle, badge, stock_count=len(scr))
    symbols = ("^NSEI", "^BSESN") if currency == "₹" else ("SPY", "QQQ")
    render_market_pulse(
        fetch_market_pulse(symbols),
        labels={"^NSEI": "Nifty 50", "^BSESN": "Sensex"},
        currencies={"^NSEI": "₹", "^BSESN": "₹", "SPY": "$", "QQQ": "$"},
    )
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
        [
            ":material/dashboard: Overview",
            ":material/auto_awesome: Top Picks",
            ":material/table_chart: Screener",
            ":material/search: Stock Detail",
            ":material/donut_large: Sectors",
            ":material/model_training: Model & Backtest",
            ":material/menu_book: Guide",
        ]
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
