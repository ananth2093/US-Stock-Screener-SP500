from html import escape

import streamlit as st

THEME_CSS = """
<style>
[data-testid="stAppViewContainer"] .main .block-container {
    max-width: 1600px;
    padding-top: 1.35rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background: #121826;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 12px 14px;
}
[data-testid="stMetricValue"],
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    font-variant-numeric: tabular-nums;
}
[data-testid="stMarkdownContainer"] h1 { font-size: 2rem; }
[data-testid="stMarkdownContainer"] h2 { font-size: 1.4rem; }
[data-testid="stMarkdownContainer"] h3 { font-size: 1.1rem; }
[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600;
    padding-left: 0.9rem;
    padding-right: 0.9rem;
}
#MainMenu,
footer,
div[data-testid="stToolbar"],
div[data-testid="stDecoration"] {
    visibility: hidden;
}
[data-testid="stHeader"] { background: transparent; }
.app-header {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
    padding: 0.25rem 0 1rem;
}
.app-header h1 {
    font-size: 2rem;
    line-height: 1.15;
    margin: 0;
}
.app-subtitle {
    color: #9CA3AF;
    font-size: 0.92rem;
}
.app-badge {
    display: inline-block;
    border: 1px solid #263244;
    border-radius: 999px;
    background: #121826;
    color: #C7D2E0;
    font-size: 0.82rem;
    padding: 0.4rem 0.75rem;
    text-align: center;
    white-space: nowrap;
}
</style>
"""


def inject_theme():
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_header(title, subtitle, badge=None):
    left, right = st.columns([5, 2], vertical_alignment="center")
    left.markdown(
        "<div class='app-header'><h1>{}</h1><div class='app-subtitle'>{}</div></div>"
        .format(escape(str(title)), escape(str(subtitle))),
        unsafe_allow_html=True,
    )
    if badge:
        right.markdown(
            "<div class='app-badge'>{}</div>".format(escape(str(badge))),
            unsafe_allow_html=True,
        )
