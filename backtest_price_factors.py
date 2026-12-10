# backtest_price_factors.py
"""Long-history backtest of the screener's price-only factors.

Rebuilds Momentum Score (and its components), 52W Pos%, Trailing Vol% and the
1/3/6-month returns at every month-end since START using the same formulas as
`screener_app_legacy.py`, then measures how well each factor ranked the next
1-month and 3-month returns.

Caveat: the universe is today's S&P 500 list (survivorship bias), so absolute
returns are flattering; factor-vs-factor comparisons are more trustworthy.
Outputs go to `data/evaluation/price_factor_*.csv`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

START = "2011-01-01"
WINDOW = 252
TOP_N = 20
EVAL_DIR = Path(__file__).parent / "data" / "evaluation"
FACTORS = [
    "Momentum Score", "Skip Mo", "52W Prox", "vs MA200", "Rel Str SPY",
    "52W Pos%", "Ret 1Mo%", "Ret 3Mo%", "Ret 6Mo%", "Low Vol",
]


def sp500_constituents() -> pd.DataFrame:
    """The screener's own universe (current S&P 500 with sectors)."""
    df = pd.read_parquet(Path(__file__).parent / "data" / "latest_screener.parquet")
    return df[["Ticker", "Sector"]].dropna().drop_duplicates("Ticker")


def download_closes(tickers: list[str]) -> pd.DataFrame:
    raw = yf.download(tickers + ["SPY"], start=START, interval="1d", auto_adjust=True,
                      progress=False, threads=True, group_by="column")
    closes = raw["Close"]
    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    return closes.dropna(how="all")


def factors_at(window: pd.DataFrame, spy_3mo: float) -> pd.DataFrame:
    """Screener factor formulas applied to a trailing ~12-month window of closes."""
    price, hi52, lo52 = window.iloc[-1], window.max(), window.min()
    monthly = window.resample("ME").last()
    ret = {n: (price / monthly.iloc[-(n + 1)] - 1) * 100.0 for n in (1, 3, 6)}
    dr = window.pct_change(fill_method=None).tail(90)
    vol = (dr.std() * np.sqrt(252) * 100.0).where(dr.count() >= 15)

    skip_raw = ret[6] - ret[1]
    skip = (skip_raw / vol.where(vol > 0)).fillna(skip_raw) / 2.0
    f = pd.DataFrame({
        "Skip Mo": skip.clip(-1, 1),
        "52W Prox": (1.0 + (price - hi52) / hi52 / 0.30).clip(0, 1),
        "vs MA200": ((price - window.tail(200).mean()) / window.tail(200).mean() / 0.30).clip(-1, 1),
        "Rel Str SPY": ((ret[3] - spy_3mo) / 20.0).clip(-1, 1),
    })
    weights = pd.Series({"Skip Mo": 0.40, "52W Prox": 0.25, "vs MA200": 0.20, "Rel Str SPY": 0.15})
    avail = f.notna()
    f["Momentum Score"] = (f.fillna(0) * weights).sum(axis=1) / (avail * weights).sum(axis=1)
    f["52W Pos%"] = (price - lo52) / (hi52 - lo52) * 100.0
    f["Ret 1Mo%"], f["Ret 3Mo%"], f["Ret 6Mo%"] = ret[1], ret[3], ret[6]
    f["Low Vol"] = -vol
    return f


def build_panel(closes: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    month_ends = closes.groupby(closes.index.to_period("M")).tail(1).index
    month_ends = [d for d in month_ends if closes.index.get_loc(d) >= WINDOW - 1]
    spy = closes["SPY"]
    stocks = closes.drop(columns="SPY")
    frames = []
    for i, t in enumerate(month_ends):
        end = closes.index.get_loc(t)
        window = stocks.iloc[end - WINDOW + 1 : end + 1]
        window = window.loc[:, window.count() >= WINDOW - 10]
        spy_m = spy.iloc[end - WINDOW + 1 : end + 1].resample("ME").last()
        spy_3mo = (spy.iloc[end] / spy_m.iloc[-4] - 1) * 100.0
        f = factors_at(window, spy_3mo)
        price = window.iloc[-1]
        for label, k in (("1m", 1), ("3m", 3)):
            if i + k < len(month_ends):
                fwd_t = month_ends[i + k]
                f[f"ret_{label}"] = stocks.loc[fwd_t, f.index] / price - 1
                f[f"spy_{label}"] = spy.loc[fwd_t] / spy.loc[t] - 1
            else:
                f[f"ret_{label}"] = np.nan
                f[f"spy_{label}"] = np.nan
        f["date"] = t
        f["Sector"] = sectors.reindex(f.index).fillna("Unknown").values
        frames.append(f.rename_axis("Ticker").reset_index())
    panel = pd.concat(frames, ignore_index=True)
    for label in ("1m", "3m"):
        med = panel.groupby(["date", "Sector"])[f"ret_{label}"].transform("median")
        panel[f"ret_{label}_sn"] = panel[f"ret_{label}"] - med
    return panel


def _tstat(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def evaluate(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary, by_year, by_regime = [], [], []
    for label, step, per_year in (("1m", 1, 12), ("3m", 3, 4)):
        p = panel.dropna(subset=[f"ret_{label}"])
        for factor in FACTORS:
            rows = []
            for d, g in p.groupby("date"):
                g = g.dropna(subset=[factor])
                if len(g) < 50:
                    continue
                ic = g[factor].rank().corr(g[f"ret_{label}_sn"].rank())
                top = g.nlargest(TOP_N, factor)[f"ret_{label}"].mean()
                q = pd.qcut(g[factor].rank(method="first"), 5, labels=False)
                spread = g.loc[q == 4, f"ret_{label}"].mean() - g.loc[q == 0, f"ret_{label}"].mean()
                spy = g[f"spy_{label}"].iloc[0]
                rows.append({"date": d, "ic": ic, "active": top - spy, "spread": spread, "spy": spy})
            r = pd.DataFrame(rows).sort_values("date")
            indep = r.iloc[::step]
            summary.append({
                "horizon": label, "factor": factor, "months": len(r),
                "mean_ic": r["ic"].mean(), "ic_t": _tstat(indep["ic"]),
                "ic_hit%": (r["ic"] > 0).mean() * 100,
                "top20_active_ann%": indep["active"].mean() * per_year * 100,
                "top20_active_t": _tstat(indep["active"]),
                "top20_beat_spy%": (r["active"] > 0).mean() * 100,
                "q5_q1_spread_ann%": indep["spread"].mean() * per_year * 100,
            })
            if label == "1m":
                r["year"] = pd.to_datetime(r["date"]).dt.year
                for y, g in r.groupby("year"):
                    by_year.append({"factor": factor, "year": y, "mean_ic": g["ic"].mean(),
                                    "top20_active%": g["active"].sum() * 100})
                for name, g in (("SPY up month", r[r["spy"] > 0]), ("SPY down month", r[r["spy"] <= 0])):
                    by_regime.append({"factor": factor, "regime": name, "months": len(g),
                                      "mean_ic": g["ic"].mean(), "top20_active%/mo": g["active"].mean() * 100})
    return pd.DataFrame(summary), pd.DataFrame(by_year), pd.DataFrame(by_regime)


def live_check(closes: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Confirm the rebuilt factors match the live screener, and the recent IC matches the archive."""
    live = pd.read_parquet(Path(__file__).parent / "data" / "latest_screener.parquet").set_index("Ticker")
    stocks, spy = closes.drop(columns="SPY"), closes["SPY"]
    end = len(closes) - 1
    window = stocks.iloc[end - WINDOW + 1 :]
    window = window.loc[:, window.count() >= WINDOW - 10]
    spy_m = spy.iloc[end - WINDOW + 1 :].resample("ME").last()
    f = factors_at(window, (spy.iloc[end] / spy_m.iloc[-4] - 1) * 100.0)
    print()
    print(f"Implementation check vs live screener (prices as of {closes.index[-1].date()})")
    for c in ["Momentum Score", "Skip Mo", "52W Prox", "vs MA200", "Rel Str SPY", "52W Pos%", "Ret 1Mo%", "Ret 6Mo%"]:
        j = pd.concat([f[c], live[c]], axis=1, keys=["rebuilt", "live"]).dropna()
        print(f"  {c:15s} n={len(j):3d}  corr={j['rebuilt'].corr(j['live']):.3f}  "
              f"median abs diff={np.median(np.abs(j['rebuilt'] - j['live'])):.3f}")
    recent = panel[(panel["date"] >= "2026-09-01") & (panel["date"] <= "2026-11-30")].dropna(subset=["ret_1m"])
    ics = {str(d.date()): round(g["Momentum Score"].rank().corr(g["ret_1m_sn"].rank()), 3)
           for d, g in recent.groupby("date")}
    print(f"Momentum Score 1m IC at Sep-Nov 2026 month-ends (live archive said about -0.10): {ics}")


def main():
    universe = sp500_constituents()
    print(f"Universe: {len(universe)} current S&P 500 constituents")
    closes = download_closes(universe["Ticker"].tolist())
    print(f"Prices: {closes.shape[1] - 1} tickers, {closes.index[0].date()} to {closes.index[-1].date()}")
    panel = build_panel(closes, universe.set_index("Ticker")["Sector"])
    print(f"Panel: {panel['date'].nunique()} month-ends, {len(panel):,} stock-months")

    summary, by_year, by_regime = evaluate(panel)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EVAL_DIR / "price_factor_summary.csv", index=False)
    by_year.to_csv(EVAL_DIR / "price_factor_by_year.csv", index=False)
    by_regime.to_csv(EVAL_DIR / "price_factor_by_regime.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nFactor summary (IC vs sector-neutral forward return; top-20 vs SPY)")
    print(summary.round(3).to_string(index=False))
    print("\nMomentum Score / Low Vol by year (1m)")
    print(by_year[by_year["factor"].isin(["Momentum Score", "Low Vol"])]
          .pivot(index="year", columns="factor", values="mean_ic").round(3).to_string())
    print("\nBy market regime (1m)")
    print(by_regime.round(3).to_string(index=False))
    live_check(closes, panel)
    return panel, closes


if __name__ == "__main__":
    main()
