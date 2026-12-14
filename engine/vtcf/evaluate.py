"""Is a model's edge real or luck? Significance tests and a plain verdict.

For every model and horizon, from the saved forecasts:
  dm_p      Diebold-Mariano test (Harvey-Leybourne-Newbold version) that the
            model's squared error is lower than the naive forecast's.
  dir_p     test that the direction hit rate is above 50%.
Both use Newey-West variances, because overlapping horizons and volatility
clusters make neighbouring forecasts move together. Both are one-sided
p-values: small = unlikely to be luck.
Holm's method then corrects for testing many models at once, so that one
lucky model out of many is not called an edge.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import json
import math
import sqlite3

import numpy as np
import pandas as pd

from . import db

ALPHA = 0.05
ORDER = ["naive", "drift", "arima", "har", "lgbm", "lstm", "tcn", "patchtst"]
NAIVE_WORDS = {"return": "'the price stays the same'", "volatility": "'volatility stays where it is'"}

SELECTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS selected_models (
    symbol      TEXT NOT NULL,
    interval    TEXT NOT NULL,
    target      TEXT NOT NULL,     -- 'return' or 'volatility'
    horizon     INTEGER NOT NULL,
    run_id      INTEGER NOT NULL,
    model       TEXT NOT NULL,     -- 'naive' when no model has a real edge
    dm_p        REAL,
    decided_utc TEXT NOT NULL,
    PRIMARY KEY (symbol, interval, target, horizon)
);
"""


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def _newey_west_var(x: np.ndarray, lag: int) -> float:
    x = x - x.mean()
    n = len(x)
    v = float(x @ x) / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        v += 2 * w * float(x[k:] @ x[:-k]) / n
    return max(v, 1e-30)


def _lag(n: int, h: int) -> int:
    auto = int(4 * (n / 100) ** (2 / 9))
    return max(h - 1, auto)


def diebold_mariano(err_model: np.ndarray, err_naive: np.ndarray, h: int) -> tuple[float, float]:
    """(statistic, one-sided p) for 'model has lower squared error than naive'."""
    d = err_naive ** 2 - err_model ** 2           # > 0 when the model is better
    n = len(d)
    if n < 50 or np.all(d == 0):
        return 0.0, 0.5
    stat = d.mean() / math.sqrt(_newey_west_var(d, _lag(n, h)) / n)
    stat *= math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    return float(stat), _norm_sf(stat)


def direction_test(pred: np.ndarray, actual: np.ndarray, h: int) -> float | None:
    moved = (pred != 0) & (actual != 0)
    if moved.sum() < 50:
        return None
    hits = (np.sign(pred[moved]) == np.sign(actual[moved])).astype(float) - 0.5
    n = len(hits)
    z = hits.mean() / math.sqrt(_newey_west_var(hits, _lag(n, h)) / n)
    return _norm_sf(z)


def holm(pvals: dict) -> dict:
    """Holm-adjusted p-values for a {key: p} dict."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def evaluate_run(conn: sqlite3.Connection, run_id: int) -> dict:
    run = conn.execute("SELECT symbol, interval, created_utc, config, seconds FROM backtest_runs WHERE id=?",
                       (run_id,)).fetchone()
    if not run:
        raise ValueError(f"No backtest run #{run_id}")
    symbol, interval, created, cfg, secs = run
    cfg = json.loads(cfg)
    target = cfg.get("target", "return")
    naive_words = NAIVE_WORDS[target]
    metrics = {}
    for model, h, m in conn.execute(
            "SELECT model, horizon, metrics FROM backtest_results WHERE run_id=?", (run_id,)):
        metrics.setdefault(h, {})[model] = json.loads(m)

    preds = pd.read_sql_query(
        "SELECT model, horizon, ts, pred, actual FROM predictions WHERE run_id=?", conn, params=(run_id,))
    naive = preds[preds["model"] == "naive"].set_index(["horizon", "ts"])["pred"]
    raw = {}
    for (model, h), g in preds.groupby(["model", "horizon"]):
        if model == "naive":
            continue
        nv = naive.reindex(pd.MultiIndex.from_arrays([g["horizon"], g["ts"]])).to_numpy() \
            if len(naive) else np.zeros(len(g))
        g = g.assign(naive=nv).dropna(subset=["pred", "actual", "naive"])
        p, a, nv = g["pred"].to_numpy(), g["actual"].to_numpy(), g["naive"].to_numpy()
        stat, dm_p = diebold_mariano(p - a, nv - a, int(h))
        raw[(model, int(h))] = {"dm_stat": stat, "dm_p": dm_p,
                                "dir_p": direction_test(p, a, int(h)) if target == "return" else None}

    adj = holm({k: v["dm_p"] for k, v in raw.items() if v["dm_p"] is not None})
    horizons, selection = {}, {}
    for h in sorted(metrics):
        rows = {}
        names = sorted(metrics[h], key=lambda k: ORDER.index(k) if k in ORDER else len(ORDER))
        for model in names:
            m = metrics[h][model]
            s = raw.get((model, h), {})
            rows[model] = {**m, **s, "dm_p": s.get("dm_p"), "dm_p_holm": adj.get((model, h)),
                           "real_edge": adj.get((model, h), 1.0) < ALPHA and m["r2_vs_naive_pct"] > 0}
        horizons[h] = rows
        edged = [k for k, v in rows.items() if v["real_edge"]]
        best_any = max((k for k in rows if k != "naive"), key=lambda k: rows[k]["r2_vs_naive_pct"], default=None)
        if edged:
            pick = max(edged, key=lambda k: rows[k]["r2_vs_naive_pct"])
            selection[h] = {"model": pick, "dm_p": rows[pick]["dm_p_holm"],
                            "text": f"{h}-candle {target} forecast: {pick} beats {naive_words} "
                                    f"({rows[pick]['r2_vs_naive_pct']:+.2f}% error removed, "
                                    f"adjusted p = {rows[pick]['dm_p_holm']:.3f})."}
        else:
            text = f"{h}-candle {target} forecast: no model beats {naive_words}."
            if best_any:
                b = rows[best_any]
                if b["r2_vs_naive_pct"] <= 0:
                    text += f" Every model forecast worse than it; closest was {best_any} ({b['r2_vs_naive_pct']:+.3f}%)."
                else:
                    text += (f" Best was {best_any} ({b['r2_vs_naive_pct']:+.3f}%, adjusted p = "
                             f"{b['dm_p_holm']:.2f}), which luck alone can easily produce.")
            selection[h] = {"model": "naive", "dm_p": None, "text": text}

    any_edge = any(v["model"] != "naive" for v in selection.values())
    buy_hold = _buy_and_hold(conn, symbol, interval, preds, cfg)
    headline = (f"Real edge found forecasting {target} for {symbol} {interval}: see the horizons below."
                if any_edge else
                f"No real edge forecasting {target} for {symbol} {interval}: no model is reliably "
                f"better than {naive_words}.")
    return {"run_id": run_id, "symbol": symbol, "interval": interval, "created_utc": created,
            "target": target, "naive_words": naive_words,
            "config": cfg, "seconds": secs, "horizons": horizons, "selection": selection,
            "headline": headline, "any_edge": any_edge, "alpha": ALPHA, "buy_and_hold": buy_hold}


def _buy_and_hold(conn, symbol, interval, preds, cfg):
    """Buy-and-hold over the test period, for the plain-English summary."""
    from . import config, metrics
    if not len(preds):
        return None
    g = config.INTERVALS[interval]
    lo, hi = int(preds["ts"].min()), int(preds["ts"].max())
    c = pd.read_sql_query("SELECT ts, close FROM candles WHERE symbol=? AND interval=? AND ts BETWEEN ? AND ? "
                          "ORDER BY ts", conn, params=(symbol, interval, lo, hi + g))
    if len(c) < 3:
        return None
    nr = np.diff(np.log(c["close"].to_numpy()))
    cost = (cfg.get("fee_pct", 0.6) + cfg.get("slippage_pct", 0.02)) / 100
    return metrics.buy_and_hold(nr, 365.25 * 86400 / g, cost)


def save_selection(conn: sqlite3.Connection, ev: dict) -> None:
    conn.executescript(SELECTION_SCHEMA)
    for h, s in ev["selection"].items():
        conn.execute("INSERT OR REPLACE INTO selected_models VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (ev["symbol"], ev["interval"], ev["target"], int(h), ev["run_id"], s["model"],
                      s["dm_p"], db.utc_now_iso()))
    conn.commit()


def latest_run_id(conn: sqlite3.Connection, symbol: str, interval: str,
                  target: str | None = None) -> int | None:
    try:
        # only finished runs: a cancelled or crashed backtest leaves a partial one behind
        rows = conn.execute("SELECT id, config FROM backtest_runs WHERE symbol=? AND interval=? "
                            "AND seconds IS NOT NULL ORDER BY id DESC", (symbol, interval)).fetchall()
    except sqlite3.OperationalError:
        return None
    for run_id, cfg in rows:
        if target is None or json.loads(cfg).get("target", "return") == target:
            return run_id
    return None
