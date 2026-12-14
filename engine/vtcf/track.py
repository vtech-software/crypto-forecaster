"""Live track record: log every forecast, score it when its time is up,
and run a paper account that follows the forecasts.

  live_forecasts  one row per forecast (coin, candle size, target, horizon,
                  candle it was made from); scored once the horizon has passed
  paper_account   a pretend account that holds min(1, last year's volatility /
                  forecast volatility) of the coin, against buy and hold
  watchlist       coins the scheduled runs keep up to date

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import json
import math
import sqlite3

import numpy as np
import pandas as pd

from . import config, dataset, db, evaluate
from .coinbase import product_id
from .sync import db_time

PAPER_START = 10_000.0
REBALANCE_BAND = 0.25
DEFAULT_COST_PCT = 0.62

SCHEMA = """
CREATE TABLE IF NOT EXISTS live_forecasts (
    symbol     TEXT NOT NULL,
    interval   TEXT NOT NULL,
    target     TEXT NOT NULL,      -- volatility or return
    horizon    INTEGER NOT NULL,
    candle_ts  INTEGER NOT NULL,   -- the candle the forecast was made from
    made_utc   TEXT NOT NULL,
    model      TEXT NOT NULL,
    proven     INTEGER NOT NULL,   -- 1 when a backtest chose the model
    pred       REAL NOT NULL,      -- log variance or log return over the horizon
    naive      REAL,               -- the naive forecast at the same moment
    sigma      REAL,               -- volatility: the typical move (log-return units) shown as the range
    close      REAL NOT NULL,
    actual     REAL,               -- filled in when scored
    ret_actual REAL,               -- log return over the horizon, when scored
    scored_utc TEXT,
    PRIMARY KEY (symbol, interval, target, horizon, candle_ts)
);
CREATE TABLE IF NOT EXISTS paper_account (
    symbol    TEXT NOT NULL,
    interval  TEXT NOT NULL,
    candle_ts INTEGER NOT NULL,
    price     REAL NOT NULL,
    position  REAL NOT NULL,       -- share of the account held in the coin, 0 to 1
    equity    REAL NOT NULL,
    bh_equity REAL NOT NULL,       -- buy and hold from the same start
    cost_paid REAL NOT NULL,
    note      TEXT,
    PRIMARY KEY (symbol, interval, candle_ts)
);
CREATE TABLE IF NOT EXISTS analyses (
    symbol    TEXT NOT NULL,
    interval  TEXT NOT NULL,
    candle_ts INTEGER NOT NULL,    -- the latest candle when the analysis was made
    made_utc  TEXT NOT NULL,
    models    TEXT NOT NULL,       -- the backtests' chosen models at the time (to spot stale results)
    data      TEXT NOT NULL,       -- the whole forecast, as the app shows it
    PRIMARY KEY (symbol, interval, candle_ts)
);
CREATE TABLE IF NOT EXISTS watchlist (
    symbol    TEXT NOT NULL,
    interval  TEXT NOT NULL,
    added_utc TEXT NOT NULL,
    PRIMARY KEY (symbol, interval)
);
"""


def ensure(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


# ------------------------------------------------------------------ logging

def log_forecast(conn, fc: dict, df: pd.DataFrame, cost_pct: float = DEFAULT_COST_PCT) -> None:
    """Save a forecast from forecast.live() and move the paper account."""
    ensure(conn)
    sym, iv = fc["symbol"], fc["interval"]
    ts = int(df.index[-1].timestamp())
    now = db.utc_now_iso()
    for v in fc["volatility"]:
        naive = float(dataset.past_log_rv(df, v["horizon"]).iloc[-1])
        conn.execute("INSERT OR IGNORE INTO live_forecasts(symbol, interval, target, horizon, candle_ts, made_utc, "
                     "model, proven, pred, naive, sigma, close) VALUES (?, ?, 'volatility', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     (sym, iv, v["horizon"], ts, now, v["model"], int(v["model_proven"]),
                      v["log_rv"], naive, v["sigma"], fc["last_close"]))
    for d in fc["direction"]:
        if d.get("model"):
            conn.execute("INSERT OR IGNORE INTO live_forecasts(symbol, interval, target, horizon, candle_ts, "
                         "made_utc, model, proven, pred, naive, close) VALUES (?, ?, 'return', ?, ?, ?, ?, 1, ?, 0, ?)",
                         (sym, iv, d["horizon"], ts, now, d["model"], d["log_return"], fc["last_close"]))
    conn.commit()
    _paper_step(conn, fc, df, ts, cost_pct)


def _paper_step(conn, fc, df, ts, cost_pct):
    sym, iv = fc["symbol"], fc["interval"]
    price = fc["last_close"]
    longest = max(fc["volatility"], key=lambda v: v["horizon"])
    year = df["ret"][df.index >= df.index[-1] - pd.Timedelta(days=365)]
    target_vol = float(year.std())
    fc_vol = longest["sigma"] / math.sqrt(longest["horizon"])
    want = min(1.0, target_vol / max(fc_vol, 1e-12))
    note = f"{longest['model']} {longest['horizon']}-candle volatility"
    proven_dir = [d for d in fc["direction"] if d.get("model") and d["horizon"] == longest["horizon"]]
    if proven_dir and proven_dir[0]["call"] == "down":
        want, note = 0.0, note + "; proven direction model says down"
    cost = cost_pct / 100

    last = conn.execute("SELECT candle_ts, price, position, equity, bh_equity FROM paper_account "
                        "WHERE symbol=? AND interval=? ORDER BY candle_ts DESC LIMIT 1", (sym, iv)).fetchone()
    if last and last[0] >= ts:
        return                                     # already handled this candle
    if last is None:
        equity, bh, pos = PAPER_START, PAPER_START * (1 - cost), 0.0
    else:
        _, p0, pos, equity, bh = last
        equity *= 1 + pos * (price / p0 - 1)
        bh *= price / p0
    paid = 0.0
    if last is None or abs(want - pos) > REBALANCE_BAND:
        paid = equity * abs(want - pos) * cost
        equity -= paid
        pos = want
    conn.execute("INSERT INTO paper_account VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                 (sym, iv, ts, price, pos, equity, bh, paid, note))
    conn.commit()


# ------------------------------------------------------------------ scoring

def score(conn, symbol: str | None = None, interval: str | None = None) -> int:
    """Fill in what actually happened for every forecast whose horizon has passed."""
    ensure(conn)
    q = "SELECT DISTINCT symbol, interval FROM live_forecasts WHERE actual IS NULL"
    pairs = [(s, i) for s, i in conn.execute(q)
             if (symbol is None or s == product_id(symbol)) and (interval is None or i == interval)]
    done = 0
    for sym, iv in pairs:
        try:
            df = dataset.load(conn, sym, iv, start=None)
        except ValueError:
            continue
        idx = pd.Index(df.index.as_unit("s").asi8)
        r2 = (df["ret"].fillna(0.0) ** 2).to_numpy()
        logc = np.log(df["close"].to_numpy())
        rows = conn.execute("SELECT target, horizon, candle_ts FROM live_forecasts WHERE symbol=? AND interval=? "
                            "AND actual IS NULL", (sym, iv)).fetchall()
        for target, h, ts in rows:
            i = idx.get_indexer([ts])[0]
            if i < 0 or i + h >= len(df):
                continue                           # not over yet (or candle missing)
            ret = float(logc[i + h] - logc[i])
            actual = float(np.log(r2[i + 1:i + h + 1].sum() + dataset.VOL_EPS)) if target == "volatility" else ret
            conn.execute("UPDATE live_forecasts SET actual=?, ret_actual=?, scored_utc=? WHERE symbol=? AND "
                         "interval=? AND target=? AND horizon=? AND candle_ts=?",
                         (actual, ret, db.utc_now_iso(), sym, iv, target, h, ts))
            done += 1
    conn.commit()
    return done


# ------------------------------------------------------------------ scorecard

def _backtest_range_rate(conn, sym, iv, h) -> float | None:
    """Share of moves inside the forecast range in the chosen volatility backtest."""
    try:
        row = conn.execute("SELECT run_id, model FROM selected_models WHERE symbol=? AND interval=? AND "
                           "target='volatility' AND horizon=?", (sym, iv, h)).fetchone()
    except sqlite3.OperationalError:
        return None
    if not row or row[1] == "naive":
        return None
    p = pd.read_sql_query("SELECT ts, pred FROM predictions WHERE run_id=? AND model=? AND horizon=? "
                          "AND pred IS NOT NULL", conn, params=(row[0], row[1], h))
    c = pd.read_sql_query("SELECT ts, close FROM candles WHERE symbol=? AND interval=? ORDER BY ts",
                          conn, params=(sym, iv)).set_index("ts")["close"]
    g = config.INTERVALS[iv]
    later = c.reindex(p["ts"] + h * g).to_numpy()
    now = c.reindex(p["ts"]).to_numpy()
    ok = np.isfinite(later) & np.isfinite(now)
    if ok.sum() < 50:
        return None
    a = pd.read_sql_query("SELECT actual - pred AS r FROM predictions WHERE run_id=? AND model=? AND horizon=? "
                          "AND actual IS NOT NULL AND pred IS NOT NULL", conn, params=(row[0], row[1], h))["r"]
    corr = float(np.log(np.mean(np.exp(a)))) if len(a) else 0.0      # same correction the live range uses
    inside = np.abs(np.log(later[ok] / now[ok])) <= np.sqrt(np.exp(p["pred"].to_numpy()[ok] + corr))
    return float(inside.mean() * 100)


def scorecard(conn, symbol: str, interval: str) -> dict:
    ensure(conn)
    sym = product_id(symbol)
    out = {"symbol": sym, "interval": interval, "targets": {}, "paper": None}
    df = pd.read_sql_query("SELECT * FROM live_forecasts WHERE symbol=? AND interval=?", conn,
                           params=(sym, interval))
    evals = {}
    for (target, h), g in df.groupby(["target", "horizon"]):
        s = g.dropna(subset=["actual"])
        row = {"horizon": int(h), "made": int(len(g)), "scored": int(len(s)),
               "since": db_time(int(g["candle_ts"].min())), "models": sorted(set(g["model"]))}
        if len(s):
            err, nerr = s["pred"] - s["actual"], s["naive"] - s["actual"]
            row["error_removed_pct"] = float((1 - (err ** 2).sum() / max((nerr ** 2).sum(), 1e-30)) * 100)
            if len(s) >= 50:
                row["p_value"] = evaluate.diebold_mariano(err.to_numpy(), nerr.to_numpy(), int(h))[1]
            if target == "volatility":
                inside = s["ret_actual"].abs() <= s["sigma"].fillna(np.sqrt(np.exp(s["pred"])))
                row["inside_range_pct"] = float(inside.mean() * 100)
                row["backtest_inside_range_pct"] = _backtest_range_rate(conn, sym, interval, int(h))
            else:
                hit = np.sign(s["pred"]) == np.sign(s["actual"])
                row["direction_hit_pct"] = float(hit.mean() * 100)
        try:
            sel = conn.execute("SELECT run_id FROM selected_models WHERE symbol=? AND interval=? AND target=? "
                               "AND horizon=?", (sym, interval, target, int(h))).fetchone()
            if sel:
                if sel[0] not in evals:
                    evals[sel[0]] = evaluate.evaluate_run(conn, sel[0])
                ev = evals[sel[0]]
                best = ev["selection"].get(int(h), {}).get("model")
                if best and best in ev["horizons"].get(int(h), {}):
                    row["backtest_error_removed_pct"] = ev["horizons"][int(h)][best]["r2_vs_naive_pct"]
        except (sqlite3.OperationalError, ValueError):
            pass
        out["targets"].setdefault(target, []).append(row)

    pa = pd.read_sql_query("SELECT * FROM paper_account WHERE symbol=? AND interval=? ORDER BY candle_ts",
                           conn, params=(sym, interval))
    if len(pa):
        last = pa.iloc[-1]
        out["paper"] = {
            "start": db_time(int(pa["candle_ts"].iloc[0])), "updates": int(len(pa)),
            "equity": float(last["equity"]), "bh_equity": float(last["bh_equity"]),
            "return_pct": float((last["equity"] / PAPER_START - 1) * 100),
            "bh_return_pct": float((last["bh_equity"] / PAPER_START - 1) * 100),
            "position_pct": float(last["position"] * 100),
            "costs_paid": float(pa["cost_paid"].sum()),
            "max_drawdown_pct": float((pa["equity"] / pa["equity"].cummax() - 1).min() * 100),
            "bh_max_drawdown_pct": float((pa["bh_equity"] / pa["bh_equity"].cummax() - 1).min() * 100),
            "curve": [[int(t), float(e), float(b)] for t, e, b in
                      zip(pa["candle_ts"], pa["equity"], pa["bh_equity"])][-2000:],
        }
    return out


# ------------------------------------------------------------------ watchlist

def watch(conn, action: str, symbol: str | None = None, interval: str = config.DEFAULT_INTERVAL) -> list:
    ensure(conn)
    if action == "add":
        conn.execute("INSERT OR IGNORE INTO watchlist VALUES (?, ?, ?)", (product_id(symbol), interval,
                                                                          db.utc_now_iso()))
    elif action == "remove":
        conn.execute("DELETE FROM watchlist WHERE symbol=? AND interval=?", (product_id(symbol), interval))
    conn.commit()
    return [list(r) for r in conn.execute("SELECT symbol, interval, added_utc FROM watchlist ORDER BY symbol")]


# ------------------------------------------------------------------ saved analyses

def models_signature(conn, symbol: str, interval: str) -> str:
    """Which models the backtests have chosen for this coin; changes after a new backtest."""
    try:
        rows = conn.execute("SELECT target, horizon, model, run_id FROM selected_models WHERE symbol=? AND "
                            "interval=? ORDER BY target, horizon", (symbol, interval)).fetchall()
    except sqlite3.OperationalError:
        rows = []
    return json.dumps(rows)


def save_analysis(conn, fc: dict, candle_ts: int) -> None:
    ensure(conn)
    conn.execute("INSERT OR REPLACE INTO analyses VALUES (?, ?, ?, ?, ?, ?)",
                 (fc["symbol"], fc["interval"], candle_ts, fc["made_utc"],
                  models_signature(conn, fc["symbol"], fc["interval"]), json.dumps(fc)))
    conn.commit()


def load_analysis(conn, symbol: str, interval: str, candle_ts: int | None = None,
                  require_current_models: bool = False) -> dict | None:
    """A saved analysis: the one made from candle_ts, or the latest."""
    ensure(conn)
    sym = product_id(symbol)
    if candle_ts is None:
        row = conn.execute("SELECT data, models FROM analyses WHERE symbol=? AND interval=? "
                           "ORDER BY candle_ts DESC LIMIT 1", (sym, interval)).fetchone()
    else:
        row = conn.execute("SELECT data, models FROM analyses WHERE symbol=? AND interval=? AND candle_ts=?",
                           (sym, interval, candle_ts)).fetchone()
    if not row:
        return None
    if require_current_models and row[1] != models_signature(conn, sym, interval):
        return None                                   # a backtest has chosen new models since
    fc = json.loads(row[0])
    fc["from_saved"] = True
    return fc


def history(conn, symbol: str | None = None, interval: str | None = None, limit: int = 300) -> dict:
    """Past analyses and backtests, newest first."""
    ensure(conn)
    where, params = [], []
    if symbol:
        where.append("symbol=?")
        params.append(product_id(symbol))
    if interval:
        where.append("interval=?")
        params.append(interval)
    w = (" WHERE " + " AND ".join(where)) if where else ""
    analyses = []
    for sym, iv, ts, made, data in conn.execute(
            f"SELECT symbol, interval, candle_ts, made_utc, data FROM analyses{w} ORDER BY made_utc DESC LIMIT ?",
            (*params, limit)):
        fc = json.loads(data)
        vols = fc.get("volatility") or []
        longest = max(vols, key=lambda v: v["horizon"]) if vols else {}
        analyses.append({"symbol": sym, "interval": iv, "candle_ts": ts, "made_utc": made,
                         "last_candle": fc.get("last_candle"), "last_close": fc.get("last_close"),
                         "headline": (fc.get("plain") or {}).get("headline", ""),
                         "gauge": longest.get("gauge"), "move_pct": longest.get("move_pct"),
                         "hours": longest.get("hours")})
    backtests = []
    try:
        rows = conn.execute(f"SELECT id, symbol, interval, created_utc, config, seconds FROM backtest_runs{w} "
                            "ORDER BY id DESC LIMIT ?", (*params, limit)).fetchall()
    except sqlite3.OperationalError:
        rows = []
    from .report import REPORTS_DIR
    for run_id, sym, iv, created, cfg, secs in rows:
        cfg = json.loads(cfg)
        path = REPORTS_DIR / f"{sym}_{iv}_run{run_id}.html"
        backtests.append({"run_id": run_id, "symbol": sym, "interval": iv, "created_utc": created,
                          "target": cfg.get("target", "return"), "finished": secs is not None,
                          "report_path": str(path) if path.exists() else None})
    return {"analyses": analyses, "backtests": backtests}
