"""Load stored candles into a clean, continuous time series.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from . import config, db
from .coinbase import product_id

# Before this date Coinbase BTC hours are mostly flat no-trade fillers
# (see the Phase 1 data check), so training starts here by default.
DEFAULT_TRAIN_START = "2016-01-01"


def load(conn: sqlite3.Connection, symbol: str, interval: str = config.DEFAULT_INTERVAL,
         start: str | None = DEFAULT_TRAIN_START) -> pd.DataFrame:
    """Candles on a continuous grid, indexed by UTC open time.

    Adds:
      ret       log return of the candle ending at this row (close/prev close)
      no_trade  True for zero-volume candles and for any missing candle
    """
    pid = product_id(symbol)
    rows = db.candles(conn, pid, interval)
    if not rows:
        raise ValueError(f"No {interval} candles stored for {pid}. Run: python -m vtcf fetch {symbol}")
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("ts"), unit="s", utc=True)
    if start:
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    if len(df) < 500:
        raise ValueError(f"Only {len(df)} {interval} candles for {pid} since {start}; need at least 500")

    g = config.INTERVALS[interval]
    grid = pd.date_range(df.index[0], df.index[-1], freq=pd.Timedelta(seconds=g))
    missing = ~grid.isin(df.index)
    df = df.reindex(grid)
    df["close"] = df["close"].ffill()
    for col in ("open", "high", "low"):
        df[col] = df[col].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df["no_trade"] = (df["volume"] <= 0) | missing
    df["ret"] = np.log(df["close"]).diff()
    df.attrs.update(symbol=pid, interval=interval, seconds=g)
    return df


def forward_return(df: pd.DataFrame, h: int) -> pd.Series:
    """Target: log return from this candle's close to the close h candles later."""
    return np.log(df["close"].shift(-h) / df["close"])


TARGETS = ("return", "volatility")
VOL_EPS = 1e-8       # floor for squared returns (a 0.01% move) so log() stays finite


def forward_target(df: pd.DataFrame, h: int, target: str = "return") -> pd.Series:
    """What the models forecast at each candle close.

    return:      log return over the next h candles
    volatility:  log realized variance over the next h candles,
                 log(sum of squared returns of candles t+1 .. t+h)
    """
    if target == "return":
        return forward_return(df, h)
    if target != "volatility":
        raise ValueError(f"Unknown target {target!r}; choose from {', '.join(TARGETS)}")
    r2 = df["ret"].fillna(0.0) ** 2
    return np.log(r2.rolling(h).sum().shift(-h) + VOL_EPS)


def past_log_rv(df: pd.DataFrame, h: int) -> pd.Series:
    """Log realized variance of the last h candles (ending at this candle)."""
    r2 = df["ret"].fillna(0.0) ** 2
    return np.log(r2.rolling(h).sum() + VOL_EPS)


def default_horizons(interval: str) -> list[int]:
    return [1, 3, 7] if config.INTERVALS[interval] >= 86400 else [1, 4, 24]
