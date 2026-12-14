"""Forecast accuracy and trading results.

Trading rule (long or flat, spot only):
  at each candle close, buy/hold when the forecast h-candle return is
  bigger than the round-trip cost, otherwise sell/stay out.
Each buy and each sell pays fee + slippage.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_metrics(pred: np.ndarray, y: np.ndarray, naive: np.ndarray | None = None,
                     target: str = "return") -> dict:
    """naive = the naive model's forecasts (0 for returns when not given)."""
    naive = np.zeros_like(y) if naive is None else naive
    ok = ~np.isnan(y) & ~np.isnan(pred) & ~np.isnan(naive)
    p, a, nv = pred[ok], y[ok], naive[ok]
    err = p - a
    scale = 100 if target == "return" else 1          # returns in %, log variance as is
    out = {
        "n": int(ok.sum()),
        "mae_pct": float(np.mean(np.abs(err)) * scale),
        "rmse_pct": float(np.sqrt(np.mean(err ** 2)) * scale),
        # share of the naive forecast's squared error removed (>0 beats naive)
        "r2_vs_naive_pct": float((1 - np.sum(err ** 2) / max(np.sum((nv - a) ** 2), 1e-30)) * 100),
    }
    if target == "return":
        moved = (a != 0) & (p != 0)
        out["direction_acc_pct"] = (float(np.mean(np.sign(p[moved]) == np.sign(a[moved])) * 100)
                                    if moved.any() else None)
    else:
        out["direction_acc_pct"] = None
    out["ic"] = _rank_corr(p, a)
    return out


def _rank_corr(p: np.ndarray, a: np.ndarray):
    """Spearman rank correlation, or None when either side has no spread."""
    rp, ra = pd.Series(p).rank().to_numpy(), pd.Series(a).rank().to_numpy()
    if np.std(rp) == 0 or np.std(ra) == 0:
        return None
    return float(np.corrcoef(rp, ra)[0, 1])


def strategy_returns(pred: np.ndarray, next_ret: np.ndarray, cost: float) -> np.ndarray:
    """Per-candle log returns of the long/flat rule (NaN next returns count as 0)."""
    pred = np.nan_to_num(pred)
    nr = np.nan_to_num(next_ret)
    pos = (pred > 2 * cost).astype(float)
    turns = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * nr + np.log1p(-cost) * turns


def trading_metrics(pred: np.ndarray, next_ret: np.ndarray, periods_per_year: float,
                    cost: float) -> dict:
    """next_ret = log return of the candle after each decision."""
    ok = ~np.isnan(next_ret)
    pred, nr = np.nan_to_num(pred[ok]), next_ret[ok]
    pos = (pred > 2 * cost).astype(float)
    strat = strategy_returns(pred, nr, cost)
    return {**_equity_stats(strat, periods_per_year),
            "trades": int((np.diff(np.concatenate([[0.0], pos])) > 0).sum()),
            "time_in_market_pct": float(pos.mean() * 100)}


def buy_and_hold(next_ret: np.ndarray, periods_per_year: float, cost: float) -> dict:
    nr = next_ret[~np.isnan(next_ret)]
    strat = nr.copy()
    strat[0] += np.log1p(-cost)
    return {**_equity_stats(strat, periods_per_year), "trades": 1, "time_in_market_pct": 100.0}


def _equity_stats(logret: np.ndarray, ppy: float) -> dict:
    equity = np.exp(np.cumsum(logret))
    total = equity[-1] - 1
    years = len(logret) / ppy
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))
    dd = (np.concatenate([[1.0], equity]) / peak - 1).min()
    sd = logret.std()
    return {
        "total_return_pct": float(total * 100),
        "cagr_pct": float(((1 + total) ** (1 / years) - 1) * 100) if years > 0 and total > -1 else None,
        "sharpe": float(logret.mean() / sd * np.sqrt(ppy)) if sd > 0 else None,
        "max_drawdown_pct": float(dd * 100),
    }


def vol_target_returns(pred_log_rv: np.ndarray, next_ret: np.ndarray, cost: float, h: int,
                       target_vol: float, band: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Volatility targeting, spot only: hold min(1, target / forecast volatility)
    of the coin, and only rebalance when that share moves by more than `band`.
    Returns (per-candle log returns, position)."""
    fc_vol = np.sqrt(np.exp(np.nan_to_num(pred_log_rv, nan=np.log(target_vol ** 2 * h))) / h)
    want = np.minimum(1.0, target_vol / np.maximum(fc_vol, 1e-12))
    pos = np.empty_like(want)
    cur = 0.0
    for i, w in enumerate(want):
        if abs(w - cur) > band or (i == 0):
            cur = w
        pos[i] = cur
    turns = np.abs(np.diff(np.concatenate([[0.0], pos])))
    nr = np.nan_to_num(next_ret)
    return np.log1p(pos * np.expm1(nr)) + np.log1p(-cost) * turns, pos


def vol_target_metrics(pred_log_rv, next_ret, periods_per_year, cost, h, target_vol) -> dict:
    ok = ~np.isnan(next_ret)
    strat, pos = vol_target_returns(pred_log_rv[ok], next_ret[ok], cost, h, target_vol)
    return {**_equity_stats(strat, periods_per_year),
            "trades": int((np.abs(np.diff(pos)) > 0).sum() + 1),
            "time_in_market_pct": float(pos.mean() * 100)}
