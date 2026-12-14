"""Live forecasts from the latest candle, for the desktop app.

For each horizon the model is the one the last backtest chose (the
selected_models table). Without a backtest: volatility uses HAR-RV,
and direction is not forecast, because no model has proven an edge.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import math
import sqlite3
import time

import numpy as np
import pandas as pd

from . import baselines, dataset, db, features
from . import progress as prog
from .coinbase import product_id
from .sync import db_time

GAUGE = [(33, "Calm"), (67, "Normal"), (95, "Turbulent"), (101, "Extreme")]


def _selected(conn, pid, interval, target, h):
    try:
        row = conn.execute("SELECT model, run_id, dm_p FROM selected_models WHERE symbol=? AND interval=? "
                           "AND target=? AND horizon=?", (pid, interval, target, h)).fetchone()
    except sqlite3.OperationalError:
        return None
    return row


def variance_correction(conn, pid, interval, h, df, sel=None) -> float:
    """Add to a log-variance forecast to turn it into the expected variance.

    The models forecast the average LOG of the variance, which sits below the
    log of the average variance (much below for one candle, whose squared move
    is very lopsided), so the plain range would be too narrow. With a backtest,
    the correction comes from the chosen model's own out-of-sample errors;
    without one, from the coin's history around a smoothed level."""
    if sel and sel[0] != "naive":
        res = conn.execute("SELECT actual - pred FROM predictions WHERE run_id=? AND model=? AND horizon=? "
                           "AND actual IS NOT NULL AND pred IS NOT NULL", (sel[1], sel[0], h)).fetchall()
        r = np.array([x[0] for x in res])
        if len(r) >= 200:
            return float(np.log(np.mean(np.exp(r))))
    lr = dataset.past_log_rv(df, h)
    level = np.log((df["ret"].fillna(0.0) ** 2).rolling(168 if df.attrs.get("seconds", 3600) < 86400 else 30)
                   .mean().shift(h) * h + dataset.VOL_EPS)
    resid = (lr - level).iloc[-24 * 730:].dropna().to_numpy()
    if len(resid) < 200:
        return 0.0
    return float(np.log(np.mean(np.exp(resid))) - np.mean(resid))


def _predict_latest(model, df, X, target, h, horizons):
    """Train on every candle whose target is known, forecast from the last candle."""
    n = len(df)
    y = dataset.forward_target(df, h, target)
    train = np.zeros(n, bool)
    train[:n - h] = True
    test = np.zeros(n, bool)
    test[-1] = True
    model.horizons = list(horizons)
    model.target = target
    data = {"X": X, "y": y, "ret": df["ret"], "df": df, "target": target}
    return float(model.fit_predict(data, train, test, h)[-1])


def live(conn: sqlite3.Connection, symbol: str, interval: str, horizons=None, epochs: int = 15,
         device: str = "auto", history_days: int | None = None, progress=None, log: bool = True,
         cost_pct: float | None = None, fresh: bool = False) -> dict:
    """log=True saves the forecast to the track record, scores older forecasts
    and moves the paper account. Unless fresh=True, an analysis already saved
    for the latest candle (with the same chosen models) is returned as is,
    so nothing is retrained when nothing has changed."""
    say = progress or (lambda _m: None)
    t0 = time.time()
    pid = product_id(symbol)
    df = dataset.load(conn, symbol, interval, dataset.DEFAULT_TRAIN_START)
    horizons = horizons or dataset.default_horizons(interval)
    g = df.attrs["seconds"]
    last = df.index[-1]
    if log and not fresh and horizons == dataset.default_horizons(interval):
        from . import track
        saved = track.load_analysis(conn, pid, interval, int(last.timestamp()), require_current_models=True)
        if saved:
            prog.report(1.0, "Nothing new since the last analysis - showing it", force=True)
            saved["scored_now"] = track.score(conn, pid, interval)
            return saved
    X = features.build(df)
    close = float(df["close"].iloc[-1])
    out = {"ok": True, "symbol": pid, "interval": interval, "last_candle": db_time(int(last.timestamp())),
           "made_utc": db.utc_now_iso(), "from_saved": False,
           "last_close": close, "horizons": horizons, "volatility": [], "direction": []}

    year = df.index >= last - pd.Timedelta(days=365)
    cache = {}

    def get_model(name, target):
        if (name, target) not in cache:
            cache[(name, target)] = baselines.make([name], epochs, device, progress=say, target=target)[-1]
        return cache[(name, target)]

    prog.report(0.05, "Preparing features", force=True)
    for k, h in enumerate(horizons):
        # ---- volatility: how big the next h candles' moves will be
        sel = _selected(conn, pid, interval, "volatility", h)
        name = sel[0] if sel and sel[0] != "naive" else "har"
        say(f"Volatility, {h} candle(s) ahead: {name}")
        prog.report(0.1 + 0.8 * k / len(horizons), f"Forecasting {h} candle(s) ahead with {name}", force=True)
        pred = _predict_latest(get_model(name, "volatility"), df, X, "volatility", h, horizons)
        corr = variance_correction(conn, pid, interval, h, df, sel)
        sigma = math.sqrt(math.exp(pred + corr))             # typical (root-mean-square) size of the move
        # compare with the past year's volatility, smoothed over at least a day so
        # single noisy candles do not set the scale
        w = max(h, 24 if g < 86400 else 7)
        r2 = df["ret"].fillna(0.0) ** 2
        hist = np.log(r2.rolling(w).mean() * h + dataset.VOL_EPS)[year].dropna().to_numpy()
        pct = float((hist < pred).mean() * 100) if len(hist) else None
        label = next(lbl for cut, lbl in GAUGE if pct < cut) if pct is not None else None
        now_sigma = math.sqrt(math.exp(float(dataset.past_log_rv(df, h).iloc[-1])))   # what actually happened
        out["volatility"].append({
            "horizon": h, "hours": h * g / 3600, "model": name,
            "model_proven": bool(sel and sel[0] != "naive"),
            "backtest_run": sel[1] if sel else None,
            "log_rv": pred, "range_correction": corr, "sigma": sigma, "move_pct": sigma * 100,
            "low": close * math.exp(-sigma), "high": close * math.exp(sigma),
            "recent_move_pct": now_sigma * 100,
            "percentile_1y": pct, "gauge": label})

        # ---- direction: only with a model that passed the significance test
        sel = _selected(conn, pid, interval, "return", h)
        if sel and sel[0] != "naive":
            say(f"Direction, {h} candle(s) ahead: {sel[0]}")
            r = _predict_latest(get_model(sel[0], "return"), df, X, "return", h, horizons)
            out["direction"].append({"horizon": h, "model": sel[0], "backtest_run": sel[1], "log_return": r,
                                     "dm_p": sel[2], "expected_return_pct": (math.exp(r) - 1) * 100,
                                     "call": "up" if r > 0 else "down"})
        else:
            out["direction"].append({"horizon": h, "model": None,
                                     "note": ("No backtest yet" if sel is None else
                                              "No model beat 'the price stays the same' in the backtest")})

    from . import plain
    out["plain"] = plain.now_summary(out)
    days = history_days or (30 if g < 86400 else 365)
    recent = df[df.index >= last - pd.Timedelta(days=days)]["close"]
    out["history"] = [[int(t.timestamp()), float(c)] for t, c in recent.items()]
    prog.report(0.95, "Saving and scoring forecasts", force=True)
    if log:
        from . import track
        track.log_forecast(conn, out, df, cost_pct if cost_pct is not None else track.DEFAULT_COST_PCT)
        out["scored_now"] = track.score(conn, pid, interval)
    out["seconds"] = round(time.time() - t0, 1)
    if log and list(horizons) == dataset.default_horizons(interval):
        track.save_analysis(conn, out, int(last.timestamp()))   # only standard analyses are reused
    return out
