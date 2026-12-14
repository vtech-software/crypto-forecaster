"""Walk-forward backtest harness.

The test period (default: the last 730 days) is split into folds
(default: 90 days). For each fold every model is trained only on data
that ended before the fold started - with a gap of h candles so no
training target peeks into the fold - then forecasts every candle in it.
Results and every forecast are saved to SQLite.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import baselines, dataset, db, features, metrics
from . import progress as prog

# Rough seconds per fold for each model (measured on an RTX 3090 Ti), so the
# progress bar moves in step with the real work. Deep models train once per
# fold, on the first horizon; later horizons reuse that training.
STEP_COST = {"naive": 0.1, "drift": 0.1, "har": 0.2, "arima": 1.0, "lgbm": 3.0,
             "lstm": 6.0, "tcn": 15.0, "patchtst": 3.0}
DEEP_LATER_HORIZON = 0.1

RESULT_SCHEMA = """
CREATE TABLE IF NOT EXISTS backtest_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol      TEXT NOT NULL,
    interval    TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    config      TEXT NOT NULL,
    seconds     REAL
);
CREATE TABLE IF NOT EXISTS backtest_results (
    run_id  INTEGER NOT NULL REFERENCES backtest_runs(id),
    model   TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    metrics TEXT NOT NULL,
    PRIMARY KEY (run_id, model, horizon)
);
CREATE TABLE IF NOT EXISTS predictions (
    run_id  INTEGER NOT NULL,
    model   TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    ts      INTEGER NOT NULL,
    pred    REAL,
    actual  REAL,
    PRIMARY KEY (run_id, model, horizon, ts)
) WITHOUT ROWID;
"""


@dataclass
class Config:
    horizons: list[int] | None = None      # None = by candle size: 1,4,24 hourly; 1,3,7 daily
    target: str = "return"                 # "return" or "volatility"
    models: list[str] = field(default_factory=lambda: ["all"])
    test_days: int = 730
    retrain_days: int = 90
    fee_pct: float = 0.60        # Coinbase Advanced entry tier, taker
    slippage_pct: float = 0.02
    train_start: str = dataset.DEFAULT_TRAIN_START
    epochs: int = 15             # deep models: most passes over the training data
    device: str = "auto"         # deep models: auto, cuda or cpu


def run(conn: sqlite3.Connection, symbol: str, interval: str, cfg: Config,
        progress=None) -> dict:
    say = progress or (lambda _m: None)
    t0 = time.time()
    conn.executescript(RESULT_SCHEMA)
    if cfg.target not in dataset.TARGETS:
        raise ValueError(f"Unknown target {cfg.target!r}; choose from {', '.join(dataset.TARGETS)}")
    if not cfg.horizons:
        cfg.horizons = dataset.default_horizons(interval)
    df = dataset.load(conn, symbol, interval, cfg.train_start)
    g = df.attrs["seconds"]
    ppy = 365.25 * 86400 / g
    cost = (cfg.fee_pct + cfg.slippage_pct) / 100
    X = features.build(df)
    n = len(df)
    idx = df.index

    test_start = idx[-1] - pd.Timedelta(days=cfg.test_days)
    if test_start <= idx[0] + pd.Timedelta(days=365):
        raise ValueError("Not enough history: need at least a year of training data before the test period")
    folds = []
    s = test_start
    while s <= idx[-1]:
        e = s + pd.Timedelta(days=cfg.retrain_days)
        folds.append((s, e))
        s = e

    next_ret = df["ret"].shift(-1).to_numpy()
    models = baselines.make(cfg.models, cfg.epochs, cfg.device, progress=say, target=cfg.target)
    for m in models:
        m.horizons = list(cfg.horizons)
        m.target = cfg.target
    # volatility targeting aims for the coin's average volatility in the year before the test
    pre = df["ret"][(df.index < test_start) & (df.index >= test_start - pd.Timedelta(days=365))]
    cfg_target_vol = float(pre.std())
    run_id = conn.execute(
        "INSERT INTO backtest_runs(symbol, interval, created_utc, config) VALUES (?, ?, ?, ?)",
        (df.attrs["symbol"], interval, db.utc_now_iso(),
         json.dumps({**asdict(cfg), "target_vol": cfg_target_vol}))).lastrowid
    conn.commit()

    report = {"run_id": run_id, "symbol": df.attrs["symbol"], "interval": interval,
              "target": cfg.target, "target_vol": cfg_target_vol,
              "test_from": str(test_start), "test_to": str(idx[-1]),
              "folds": len(folds), "cost_per_side_pct": cfg.fee_pct + cfg.slippage_pct,
              "models": [m.name for m in models],
              "device": next((m.device_name for m in models if hasattr(m, "device_name")), None),
              "horizons": {}}
    in_test = np.asarray(idx >= test_start)
    report["buy_and_hold"] = metrics.buy_and_hold(next_ret[in_test], ppy, cost)
    if report["device"]:
        say(f"Deep models train on: {report['device']}"
            + ("  (no CUDA GPU found - this will be slow)" if report["device"] == "CPU" else ""))

    try:
        _run_horizons(conn, cfg, df, X, folds, models, next_ret, in_test, ppy, cost, run_id, report, say,
                      cfg_target_vol)
    except BaseException:
        conn.rollback()
        for t in ("predictions", "backtest_results", "backtest_runs"):
            conn.execute(f"DELETE FROM {t} WHERE {'id' if t == 'backtest_runs' else 'run_id'}=?", (run_id,))
        conn.commit()
        raise

    secs = time.time() - t0
    conn.execute("UPDATE backtest_runs SET seconds=? WHERE id=?", (secs, run_id))
    conn.commit()
    report["seconds"] = round(secs, 1)
    return report


def _run_horizons(conn, cfg, df, X, folds, models, next_ret, in_test, ppy, cost, run_id, report, say,
                  target_vol):
    n = len(df)
    idx = df.index

    def step_cost(m, hi):
        c = STEP_COST.get(m.name, 1.0)
        return c if hi == 0 or m.name not in baselines.DEEP else DEEP_LATER_HORIZON

    total = sum(step_cost(m, hi) for hi in range(len(cfg.horizons)) for _ in folds for m in models) or 1.0
    done = 0.0
    prog.report(0.0, "Preparing the backtest", force=True)
    for hi, h in enumerate(cfg.horizons):
        y = dataset.forward_target(df, h, cfg.target)
        data = {"X": X, "y": y, "ret": df["ret"], "df": df, "target": cfg.target}
        preds = {m.name: np.full(n, np.nan) for m in models}
        for fi, (fs, fe) in enumerate(folds, 1):
            test = np.asarray((idx >= fs) & (idx < fe))
            if not test.any():
                continue
            cutoff = np.flatnonzero(test)[0] - h          # last training row's target ends before the fold
            train = np.zeros(n, bool)
            train[:max(cutoff, 0)] = True
            say(f"  {h}-candle forecasts, fold {fi}/{len(folds)}")
            for m in models:
                prog.report(0.97 * done / total,
                                f"{h}-candle {cfg.target} forecasts, fold {fi} of {len(folds)}: {m.name}", force=True)
                preds[m.name][test] = m.fit_predict(data, train, test, h)
                done += step_cost(m, hi)

        yv = y.to_numpy()
        naive = preds["naive"][in_test]
        res_h = {}
        for name, p in preds.items():
            pm = p[in_test]
            if cfg.target == "return":
                trade = metrics.trading_metrics(pm, next_ret[in_test], ppy, cost)
            else:
                trade = metrics.vol_target_metrics(pm, next_ret[in_test], ppy, cost, h, target_vol)
            res_h[name] = {**metrics.forecast_metrics(pm, yv[in_test], naive, cfg.target), **trade}
            conn.execute("INSERT INTO backtest_results VALUES (?, ?, ?, ?)",
                         (run_id, name, h, json.dumps(res_h[name])))
            ts = idx[in_test].as_unit("s").asi8
            conn.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
                             [(run_id, name, h, int(t), _f(a), _f(b))
                              for t, a, b in zip(ts, pm, yv[in_test])])
        conn.commit()
        report["horizons"][h] = res_h


def _f(v):
    return None if v is None or np.isnan(v) else float(v)


def latest(conn: sqlite3.Connection, symbol: str, interval: str) -> dict | None:
    conn.executescript(RESULT_SCHEMA)
    row = conn.execute(
        "SELECT id, created_utc, config, seconds FROM backtest_runs WHERE symbol=? AND interval=? "
        "ORDER BY id DESC LIMIT 1", (symbol, interval)).fetchone()
    if not row:
        return None
    run_id, created, cfg, secs = row
    out = {"run_id": run_id, "created_utc": created, "config": json.loads(cfg), "seconds": secs,
           "horizons": {}}
    for model, h, m in conn.execute(
            "SELECT model, horizon, metrics FROM backtest_results WHERE run_id=? ORDER BY horizon",
            (run_id,)):
        out["horizons"].setdefault(h, {})[model] = json.loads(m)
    return out
