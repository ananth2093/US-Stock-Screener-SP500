import numpy as np
import pandas as pd


def merge_price_history(existing, downloaded):
    frames = [
        frame for frame in (existing, downloaded)
        if frame is not None and not frame.empty
    ]
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "close"])

    history = pd.concat(frames, ignore_index=True)
    history["date"] = pd.to_datetime(history["date"], errors="coerce").dt.date
    history["close"] = pd.to_numeric(history["close"], errors="coerce")
    history = history.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["date", "ticker", "close"]
    )
    return history.drop_duplicates(subset=["date", "ticker"], keep="last")
