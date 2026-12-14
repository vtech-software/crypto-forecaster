"""Features known at the close of each candle (no look-ahead).

Windows are counted in candles, so the same code serves hourly and daily data.
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def build(df: pd.DataFrame) -> pd.DataFrame:
    r = df["ret"]
    close = df["close"]
    f = {}
    for k in range(24):                                   # last 24 single-candle returns
        f[f"ret_lag{k}"] = r.shift(k)
    for w in (6, 24, 72, 168, 720):                       # momentum over several windows
        f[f"ret_sum{w}"] = r.rolling(w).sum()
    for w in (24, 168, 720):                              # volatility
        f[f"vol{w}"] = r.rolling(w).std()
    f["vol_ratio"] = f["vol24"] / f["vol720"]
    f["rsi14"] = _rsi(close, 14)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    f["dist_ema168"] = np.log(close / close.ewm(span=168, adjust=False).mean())
    f["hl_range"] = np.log(df["high"] / df["low"])
    f["hl_range24"] = f["hl_range"].rolling(24).mean()
    lv = np.log1p(df["volume"])
    f["volume_z"] = (lv - lv.rolling(168).mean()) / lv.rolling(168).std()
    f["no_trade"] = df["no_trade"].astype(float)
    f["no_trade24"] = f["no_trade"].rolling(24).sum()
    hour = df.index.hour
    dow = df.index.day_of_week
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    X = pd.DataFrame(f, index=df.index)
    return X.replace([np.inf, -np.inf], np.nan)
