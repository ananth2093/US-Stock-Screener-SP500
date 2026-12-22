from html import escape
import math

import pandas as pd
import streamlit as st
import yfinance as yf

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,500,0,0');
:root {
  --bg: #0B1020; --surface: #121A2E; --surface-2: #17223A;
  --violet: #7C3AED; --cyan: #06B6D4; --green: #10B981;
  --rose: #F43F5E; --amber: #F59E0B; --text: #E5E7EB; --muted: #94A3B8;
}
html, body, [class*="css"] { font-family: Inter, sans-serif; }
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px circle at 8% -5%, rgba(124,58,237,.22), transparent 42%),
    radial-gradient(760px circle at 96% 4%, rgba(6,182,212,.13), transparent 39%),
    #0B1020;
}
[data-testid="stAppViewContainer"] .main .block-container {
  max-width: 1680px; padding-top: .55rem; padding-bottom: 2.5rem;
}
[data-testid="stSidebar"] { background: rgba(11,16,32,.88); border-right: 1px solid rgba(148,163,184,.12); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, div[data-testid="stToolbar"], div[data-testid="stDecoration"] { visibility: hidden; }
[data-testid="stMarkdownContainer"] h1 { font-size: 2rem; }
[data-testid="stMarkdownContainer"] h2 { font-size: 1.45rem; }
[data-testid="stMarkdownContainer"] h3 { font-size: 1.12rem; }
[data-testid="stMetricValue"], [data-testid="stDataFrame"], [data-testid="stTable"] { font-variant-numeric: tabular-nums; }
[data-testid="stMetric"] {
  background: linear-gradient(var(--surface),var(--surface)) padding-box,
    linear-gradient(115deg,rgba(124,58,237,.8),rgba(6,182,212,.75)) border-box;
  border: 1px solid transparent; border-radius: 16px; padding: 14px 16px;
}
[data-testid="stTabs"] [role="tablist"] { gap: .45rem; border-bottom: 1px solid rgba(148,163,184,.14); }
[data-testid="stTabs"] button[role="tab"] {
  border-radius: 999px; padding: .55rem .95rem; font-weight: 650;
  background: rgba(18,26,46,.6); border: 1px solid transparent;
  transition: transform .18s ease, background .18s ease, border-color .18s ease;
}
[data-testid="stTabs"] button[role="tab"]:hover { transform: translateY(-1px); border-color: rgba(6,182,212,.45); }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  background: linear-gradient(110deg,rgba(124,58,237,.28),rgba(6,182,212,.16));
  border: 1px solid rgba(6,182,212,.5); color: #fff;
}
[data-testid="stDataFrame"] [role="gridcell"][aria-colindex="1"] { font-weight: 700; color: #67E8F9; }
[data-testid="stExpander"] details {
  background:rgba(18,26,46,.68); border:1px solid rgba(148,163,184,.16);
  border-radius:14px;
}
[data-testid="stAlert"] { border-radius:12px; }
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputRootElement"],
[data-testid="stSelectbox"] > div > div, [data-testid="stMultiSelect"] > div > div {
  border-radius:10px;
}
[data-testid="stButton"] button[kind="primary"], [data-testid="stDownloadButton"] button {
  border: 0; border-radius: 10px; color: white;
  background: linear-gradient(110deg,#7C3AED,#06B6D4);
}
.app-header {
  display:flex; align-items:flex-end; justify-content:space-between; gap:1.3rem;
  padding:.2rem 0 1.1rem; flex-wrap:wrap;
}
.app-title {
  margin:0; font-size:clamp(2rem,3.2vw,3rem); font-weight:800; letter-spacing:-.055em;
  line-height:1.02; background:linear-gradient(100deg,#C4B5FD 5%,#A5F3FC 85%);
  -webkit-background-clip:text; background-clip:text; color:transparent;
}
.app-subtitle { color:var(--muted); font-size:.98rem; margin-top:.55rem; }
.header-pills { display:flex; gap:.55rem; flex-wrap:wrap; justify-content:flex-end; }
.header-pill, .market-pulse-item {
  display:inline-flex; align-items:center; gap:.48rem; padding:.48rem .8rem;
  border:1px solid rgba(148,163,184,.2); border-radius:999px;
  background:rgba(18,26,46,.82); color:#CBD5E1; font-size:.8rem; white-space:nowrap;
}
.live-dot { width:7px; height:7px; border-radius:50%; background:#10B981; box-shadow:0 0 0 0 rgba(16,185,129,.65); animation:pulse 1.8s infinite; }
.market-pulse-strip { display:flex; gap:.55rem; flex-wrap:wrap; margin:.05rem 0 1.25rem; }
.market-pulse-item { border-radius:12px; padding:.55rem .8rem; display:flex; flex-direction:column; align-items:flex-start; gap:.15rem; }
.market-pulse-item strong { color:#F8FAFC; font-size:.98rem; font-variant-numeric:tabular-nums; }
.market-pulse-item small { color:var(--muted); font-weight:600; letter-spacing:.04em; }
.pulse-change { font-size:.76rem; font-weight:700; margin-left:.25rem; }
.pulse-up { color:var(--green); } .pulse-down { color:var(--rose); }
.v-kpi-card, .v-surface, .top-pick-card, .mover-card {
  background:linear-gradient(var(--surface),var(--surface)) padding-box,
    linear-gradient(125deg,rgba(124,58,237,.78),rgba(6,182,212,.58)) border-box;
  border:1px solid transparent; border-radius:16px; box-shadow:0 10px 34px rgba(0,0,0,.16);
}
.v-kpi-card {
  min-height:132px; padding:15px 17px; position:relative; overflow:hidden;
  animation:fade-up .42s ease both; transition:transform .2s ease,box-shadow .2s ease;
}
.v-kpi-card:hover,.top-pick-card:hover,.mover-card:hover { transform:translateY(-3px); box-shadow:0 14px 36px rgba(124,58,237,.19); }
.v-kpi-head { display:flex; justify-content:space-between; align-items:center; gap:.6rem; }
.v-kpi-label { color:var(--muted); font-size:.78rem; font-weight:650; letter-spacing:.035em; }
.material-symbols-rounded { font-family:'Material Symbols Rounded'; font-weight:normal; font-style:normal; font-size:20px; line-height:1; color:#A5B4FC; }
.v-kpi-value { color:#F8FAFC; font-size:1.62rem; font-weight:800; letter-spacing:-.045em; margin:.56rem 0 .25rem; font-variant-numeric:tabular-nums; }
.v-kpi-value-positive { color:var(--green) !important; }
.v-kpi-value-negative { color:var(--rose) !important; }
.v-kpi-foot { display:flex; align-items:center; gap:.55rem; min-height:20px; }
.delta-chip { font-size:.72rem; font-weight:700; border-radius:999px; padding:.22rem .48rem; }
.delta-up { color:#6EE7B7; background:rgba(16,185,129,.13); }
.delta-down { color:#FDA4AF; background:rgba(244,63,94,.14); }
.delta-neutral { color:#CBD5E1; background:rgba(148,163,184,.12); }
.v-kpi-spark { position:absolute; right:10px; bottom:9px; width:82px; opacity:.8; }
.top-picks-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(285px,1fr)); gap:14px; }
.top-pick-card { padding:15px; min-width:0; animation:fade-up .4s ease both; transition:transform .2s ease,box-shadow .2s ease; }
.pick-head { display:flex; align-items:center; gap:10px; min-height:76px; }
.rank-badge { display:grid; place-items:center; width:30px; height:30px; border-radius:10px; color:#E9D5FF; background:rgba(124,58,237,.24); font-weight:800; font-size:.8rem; }
.ticker-chip { color:#F8FAFC; font-weight:800; letter-spacing:.015em; }
.sector-chip { display:inline-block; color:#A5F3FC; border:1px solid rgba(6,182,212,.28); background:rgba(6,182,212,.08); border-radius:999px; padding:.18rem .5rem; font-size:.68rem; margin-top:.22rem; }
.pick-gauge { margin-left:auto; flex:none; }
.pick-metrics { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.55rem .8rem; margin:.75rem 0 .45rem; }
.pick-metric-label { display:block; color:var(--muted); font-size:.67rem; }
.pick-metric-value { display:block; color:#E2E8F0; font-size:.85rem; font-weight:700; font-variant-numeric:tabular-nums; }
.pick-spark { margin-top:.4rem; height:34px; }
.detail-gauges { display:grid; grid-template-columns:repeat(4,minmax(60px,1fr)); gap:.5rem; align-items:center; }
.detail-gauge { display:flex; flex-direction:column; align-items:center; gap:.1rem; color:var(--muted); font-size:.68rem; font-weight:650; }
.detail-gauge .pick-gauge { margin-left:0; }
.v-kpi-card.mover-card { min-height:96px; }
.mover-card { padding:11px 13px; min-width:0; animation:fade-up .4s ease both; transition:transform .2s ease,box-shadow .2s ease; }
.mover-value { color:#F8FAFC; font-size:1.1rem; font-weight:800; margin:.25rem 0; }
.mover-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }
.mover-columns { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }
.mover-list { display:grid; gap:8px; }
.mover-row {
  display:grid; grid-template-columns:minmax(70px,1fr) auto auto; align-items:center;
  gap:10px; padding:9px 11px; border:1px solid rgba(148,163,184,.16);
  border-radius:11px; background:rgba(18,26,46,.72); font-variant-numeric:tabular-nums;
}
.mover-row-gainer { border-left:3px solid #10B981; }
.mover-row-loser { border-left:3px solid #F43F5E; }
.mover-ticker-chip { color:#F8FAFC; font-weight:800; }
.mover-change-up { color:#10B981; font-weight:750; }
.mover-change-down { color:#F43F5E; font-weight:750; }
.mover-impact { font-weight:700; }
.mover-impact-up { color:#10B981; }
.mover-impact-down { color:#F43F5E; }
.wash-lock { display:inline-flex; padding:.35rem .6rem; border-radius:999px; color:#FCD34D; background:rgba(245,158,11,.13); border:1px solid rgba(245,158,11,.3); font-size:.75rem; font-weight:700; }
.plot-container, [data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"] { border-radius:16px; }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(16,185,129,.55)} 70%{box-shadow:0 0 0 7px rgba(16,185,129,0)} 100%{box-shadow:0 0 0 0 rgba(16,185,129,0)} }
@keyframes fade-up { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }
@media(max-width:640px) {
  [data-testid="stAppViewContainer"] .main .block-container { padding-left:.8rem; padding-right:.8rem; }
  .app-header { align-items:flex-start; }
  .header-pills { justify-content:flex-start; }
  .v-kpi-value { font-size:1.35rem; }
  .detail-gauges { grid-template-columns:repeat(2,minmax(60px,1fr)); }
  .mover-columns { grid-template-columns:1fr; }
}
@media(prefers-reduced-motion:reduce) {
  *,*::before,*::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; scroll-behavior:auto !important; transition-duration:.01ms !important; }
}
</style>
"""


def inject_theme():
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def format_currency(value, currency="$", decimals=0):
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(number):
        return "—"
    sign = "-" if number < 0 else ""
    return f"{sign}{currency}{abs(number):,.{decimals}f}"


def render_header(title, subtitle, badge=None, stock_count=None):
    pills = []
    if badge:
        pills.append(
            "<span class='header-pill'><span class='live-dot'></span>"
            f"<span>{escape(str(badge))}</span></span>"
        )
    if stock_count is not None:
        pills.append(
            f"<span class='header-pill'><span class='material-symbols-rounded'>"
            f"query_stats</span>{int(stock_count):,} stocks</span>"
        )
    st.markdown(
        "<div class='app-header'><div><h1 class='app-title'>"
        f"{escape(str(title))}</h1><div class='app-subtitle'>"
        f"{escape(str(subtitle))}</div></div><div class='header-pills'>"
        + "".join(pills) + "</div></div>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=900)
def fetch_market_pulse(symbols):
    symbols = tuple(str(symbol) for symbol in symbols if str(symbol).strip())
    if not symbols:
        return []
    try:
        data = yf.download(
            list(symbols), period="5d", interval="1d", group_by="ticker",
            auto_adjust=False, progress=False, threads=False, timeout=5,
        )
    except Exception:
        return []
    result = []
    for symbol in symbols:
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
        if close is None:
            continue
        close = pd.to_numeric(close, errors="coerce").dropna()
        if close.empty:
            continue
        current = float(close.iloc[-1])
        previous = float(close.iloc[-2]) if len(close) > 1 else None
        change = (current / previous - 1) * 100 if previous else None
        result.append({
            "symbol": symbol,
            "price": current,
            "change_pct": change,
        })
    return result


def render_market_pulse(items, labels=None, currencies=None):
    if not items:
        return
    labels = labels or {}
    currencies = currencies or {}
    chips = []
    for item in items:
        symbol = str(item["symbol"])
        label = escape(str(labels.get(symbol, symbol)))
        currency = currencies.get(symbol, "$")
        price = pd.to_numeric(pd.Series([item.get("price")]), errors="coerce").iloc[0]
        change = pd.to_numeric(pd.Series([item.get("change_pct")]), errors="coerce").iloc[0]
        if pd.isna(price):
            continue
        change_html = ""
        if pd.notna(change):
            change_class = "pulse-up" if change >= 0 else "pulse-down"
            change_html = (
                f"<span class='pulse-change {change_class}'>"
                f"{change:+.2f}%</span>"
            )
        chips.append(
            "<div class='market-pulse-item'><small>"
            f"{label}</small><strong>{escape(format_currency(price, currency, 2))}{change_html}"
            "</strong></div>"
        )
    if chips:
        st.markdown(
            "<div class='market-pulse-strip'>" + "".join(chips) + "</div>",
            unsafe_allow_html=True,
        )


def sparkline_svg(values, width=110, height=32, color="#06B6D4"):
    points = pd.to_numeric(pd.Series(values), errors="coerce").dropna().tolist()
    if len(points) < 2:
        return ""
    low, high = min(points), max(points)
    span = high - low or 1
    coordinates = [
        f"{index * width / (len(points) - 1):.1f},"
        f"{height - 2 - (value - low) / span * (height - 5):.1f}"
        for index, value in enumerate(points)
    ]
    safe_color = escape(str(color))
    return (
        f"<svg viewBox='0 0 {width} {height}' width='{width}' height='{height}' "
        "preserveAspectRatio='none' aria-hidden='true'>"
        f"<polyline fill='none' stroke='{safe_color}' stroke-width='2.4' "
        f"stroke-linecap='round' stroke-linejoin='round' points='{' '.join(coordinates)}'/>"
        "</svg>"
    )


def score_gauge_svg(value, size=78):
    score = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    label = "—" if pd.isna(score) else f"{score:.0f}"
    clamped = 0 if pd.isna(score) else min(100, max(0, float(score)))
    if pd.isna(score):
        gradient_id, start_color, end_color = "score-gauge-neutral", "#64748B", "#94A3B8"
    elif clamped < 40:
        gradient_id, start_color, end_color = "score-gauge-rose", "#F43F5E", "#FB7185"
    elif clamped < 70:
        gradient_id, start_color, end_color = "score-gauge-amber", "#F59E0B", "#FCD34D"
    else:
        gradient_id, start_color, end_color = "score-gauge-emerald", "#10B981", "#06B6D4"
    circumference = 2 * math.pi * 34
    dash = circumference * clamped / 100
    return (
        f"<svg class='pick-gauge' width='{size}' height='{size}' "
        f"viewBox='0 0 80 80' role='img' aria-label='Score {escape(label)}'>"
        f"<defs><linearGradient id='{gradient_id}' x1='0' y1='0' x2='1' y2='1'>"
        f"<stop offset='0%' stop-color='{start_color}'/><stop offset='100%' stop-color='{end_color}'/>"
        "</linearGradient></defs><circle cx='40' cy='40' r='34' fill='none' "
        "stroke='rgba(148,163,184,.18)' stroke-width='6'/>"
        f"<circle cx='40' cy='40' r='34' fill='none' stroke='url(#{gradient_id})' "
        f"stroke-width='6' stroke-linecap='round' stroke-dasharray='{dash:.1f} {circumference:.1f}' "
        "transform='rotate(-90 40 40)'/>"
        f"<text x='40' y='44' text-anchor='middle' fill='#F8FAFC' "
        f"font-size='18' font-family='Inter,sans-serif' font-weight='800'>{escape(label)}</text>"
        "</svg>"
    )


def render_kpi_card(
    column, label, value, delta=None, icon="query_stats",
    delta_positive=None, sparkline=None, help_text=None, compact=False,
    value_positive=None,
):
    if delta_positive is not None:
        delta_positive = bool(delta_positive)
    if value_positive is not None:
        value_positive = bool(value_positive)
    delta_html = ""
    if delta is not None:
        state = (
            "up" if delta_positive is True
            else "down" if delta_positive is False
            else "neutral"
        )
        arrow = "▲" if delta_positive is True else "▼" if delta_positive is False else "•"
        delta_html = (
            f"<span class='delta-chip delta-{state}'>{arrow} "
            f"{escape(str(delta))}</span>"
        )
    spark = sparkline_svg(sparkline, width=82, height=26) if sparkline is not None else ""
    spark_html = f"<span class='v-kpi-spark'>{spark}</span>" if spark else ""
    classes = "v-kpi-card" + (" mover-card" if compact else "")
    value_state = (
        "positive" if value_positive is True
        else "negative" if value_positive is False
        else ""
    )
    value_class = "v-kpi-value" + (f" v-kpi-value-{value_state}" if value_state else "")
    title_attr = f" title='{escape(str(help_text))}'" if help_text else ""
    column.markdown(
        f"<div class='{classes}'{title_attr}><div class='v-kpi-head'>"
        f"<span class='v-kpi-label'>{escape(str(label))}</span>"
        f"<span class='material-symbols-rounded'>{escape(str(icon))}</span></div>"
        f"<div class='{value_class}'>{escape(str(value))}</div>"
        f"<div class='v-kpi-foot'>{delta_html}</div>{spark_html}</div>",
        unsafe_allow_html=True,
    )
