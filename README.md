# S&P 500 Stock Screener

A Streamlit app that ranks current S&P 500 constituents using sector-relative
valuation, quality, PEG, and earnings-trajectory signals. It also publishes
daily screener snapshots, evaluates historical signals, and runs a monthly
price-factor backtest.

> **Educational only — not investment advice.** Scores and historical results
> are imperfect research tools, not forecasts or recommendations.

## Screenshot

<!-- Screenshot placeholder: add a current screener screenshot here. -->

## What it provides

- A current-constituent S&P 500 screener with sector filters and a column guide.
- Sector-relative `Score` and `Rank`, cross-sectional `CS Score`,
  `Conviction Score`, and `Overall Score`.
- Fundamental quality indicators including Piotroski F-score and Sloan Ratio.
- Momentum columns for reference, without Momentum contributing to the weighted
  score.
- Daily archives, forward-return/IC reports, and a monthly price-factor study.

## How the scores are built

Stocks are compared with peers in their GICS-style sector. Robust percentile
scoring winsorises outliers and uses median/MAD scaling. Missing factor inputs
reduce the affected score through a missing-factor penalty.

- **Valuation subscore:** FCF Yield% (40%), EV/EBITDA (35%), and forward P/E
  (or trailing P/E when forward P/E is unavailable, 25%), when data is
  available.
- **Quality Score:** profitability and financial-health inputs such as ROIC
  (or ROE for Financials), interest coverage, operating/gross margin, Piotroski
  F, and Sloan Ratio.
- **Score:** sector-weighted blend of Valuation, Quality, PEG, and Earn Traj.
- **CS Score:** cross-sectional blend of valuation, Quality, PEG, and Earn Traj
  across the universe.
- **Conviction Score:** adjusts the sector score for input completeness, signal
  agreement, and accounting-risk flags.
- **Overall Score:** arithmetic mean of `Score`, `CS Score`, and
  `Conviction Score`. `Rank` orders stocks by sector-relative `Score`.

Momentum was removed from score calculations on **2026-12-10**. It remains
visible as `Momentum Score`, but its factor weight is 0% in every sector. A
15-year price-factor backtest found near-zero information coefficient (IC ≈ 0),
so the former weight was redistributed to the other factors.

| Sector | Valuation | Quality | PEG | Earn Traj | Momentum |
|---|---:|---:|---:|---:|---:|
| Information Technology | 24% | 29% | 29% | 18% | 0% |
| Consumer Discretionary | 25% | 25% | 28% | 22% | 0% |
| Communication Services | 26% | 27% | 26% | 21% | 0% |
| Health Care | 28% | 35% | 20% | 17% | 0% |
| Industrials | 28% | 33% | 20% | 19% | 0% |
| Consumer Staples | 33% | 37% | 12% | 18% | 0% |
| Financials | 33% | 28% | 20% | 19% | 0% |
| Energy | 40% | 24% | 16% | 20% | 0% |
| Materials | 37% | 27% | 16% | 20% | 0% |
| Real Estate | 39% | 22% | 12% | 27% | 0% |
| Utilities | 44% | 32% | 6% | 18% | 0% |
| Default | 29% | 29% | 24% | 18% | 0% |

The source of truth for these weights and formulas is
[`screener_app_legacy.py`](screener_app_legacy.py), which is also used by the
headless update job.

## Data and automation

- **Constituents:** S&P 500 table sourced from Wikipedia.
- **Fundamentals:** Financial Modeling Prep (FMP), with Yahoo Finance fallback
  data where available.
- **Prices and benchmark:** Yahoo Finance, including daily stock history and
  SPY closes.
- **Daily update:** weekdays at 21:30 UTC (after the U.S. close), plus manual
  `workflow_dispatch` in
  [`.github/workflows/update_data.yml`](.github/workflows/update_data.yml).
- **Monthly factor backtest:** 23:00 UTC on the first day of the month in
  [`.github/workflows/backtest_price_factors.yml`](.github/workflows/backtest_price_factors.yml).

The update job restores the archive from Actions cache and the `data` branch,
choosing the copy with more rows. It saves the cache after a successful build
and backs up `data/prediction_archive.parquet` and
`data/price_history.parquet` to the durable `data` branch. The backup is
refused if it would shrink either file. Avoid editing that automated backup
branch by hand.

## Evaluation notes

`evaluate_predictions.py` calculates forward-return metrics, Spearman
information coefficients, top-N portfolio results, and ML diagnostics across
1-day to 1-year horizons. Early history can contain too few independent
observations for longer horizons, so reports may skip those metrics. Small
samples, changing constituents, noisy financial data, and parameter choices
make historical IC/Sharpe estimates uncertain.

The monthly price-factor study uses the current S&P 500 universe. It therefore
has survivorship bias: companies that left the index are not represented in the
current constituent set. Historical results do not guarantee future
performance.

## Run locally

Python 3.12 is used in CI.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export FMP_API_KEY="your-key"  # optional; Yahoo fallback coverage may vary
python update_data.py
streamlit run screener_app.py
```

On Windows, activate with `.venv\Scripts\activate` and set the key with
`$env:FMP_API_KEY = "your-key"`. The app also accepts `FMP_KEY` or
`[fmp].api_key` in Streamlit secrets. Do not commit API keys.

Run the network-free tests with:

```bash
python -m pytest -q
```

## License

MIT; see [`LICENSE`](LICENSE).
