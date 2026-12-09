"""Automatic runs: keep the watched coins forecast every hour, and re-run
their backtests every week so the chosen models stay current.

On Windows this uses Task Scheduler (two tasks in the folder
"V-tech Crypto Forecaster"). They run while you are signed in, with no
console window (pythonw). Everything they do is written to data/auto.log.

(c) 2026 V-tech Software LLC. All rights reserved.
"""
from __future__ import annotations

import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

from . import config, db, track

TASK_FOLDER = "V-tech Crypto Forecaster"
HOURLY = rf"{TASK_FOLDER}\Hourly forecast"
WEEKLY = rf"{TASK_FOLDER}\Weekly backtest"
ENGINE_DIR = Path(__file__).resolve().parents[1]
RUNNER = ENGINE_DIR / "run_auto.py"
LOG = config.DATA_DIR / "auto.log"


def _log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    try:
        print(line, file=sys.stderr, flush=True)
    except (OSError, AttributeError):          # pythonw has no console
        pass


def auto(retrain: bool = False, direction: bool = False, db_path=None) -> dict:
    """One scheduled run over the watchlist (BTC hourly if the list is empty)."""
    from . import backtest, evaluate, forecast
    from .coinbase import CoinbaseClient
    from .sync import sync
    conn = db.connect(db_path)
    coins = [(s, i) for s, i, _ in track.watch(conn, "list")] or [("BTC-USD", "1h")]
    summary = {"coins": [], "errors": []}
    _log(f"run started ({'with' if retrain else 'no'} backtests): {', '.join(f'{s} {i}' for s, i in coins)}")
    for sym, iv in coins:
        try:
            r = sync(conn, CoinbaseClient(), sym, iv)
            _log(f"{sym} {iv}: {r.added} new candles")
            if retrain:
                for target in (["volatility", "return"] if direction else ["volatility"]):
                    rep = backtest.run(conn, sym, iv, backtest.Config(target=target))
                    ev = evaluate.evaluate_run(conn, rep["run_id"])
                    evaluate.save_selection(conn, ev)
                    _log(f"{sym} {iv}: {target} backtest #{rep['run_id']} - {ev['headline']}")
            fc = forecast.live(conn, sym, iv)
            moves = ", ".join(f"{v['horizon']}: +/-{v['move_pct']:.2f}% ({v['gauge']})" for v in fc["volatility"])
            _log(f"{sym} {iv}: forecast {moves}; scored {fc['scored_now']} older forecasts")
            summary["coins"].append(sym)
        except Exception as e:                         # keep going with the next coin
            _log(f"{sym} {iv}: ERROR {e}")
            _log(traceback.format_exc().strip().splitlines()[-1])
            summary["errors"].append(f"{sym} {iv}: {e}")
    _log("run finished")
    return summary


# ------------------------------------------------------------------ Task Scheduler

def _pythonw() -> str:
    exe = Path(sys.executable)
    w = exe.with_name("pythonw.exe")
    return str(w if w.exists() else exe)


def _schtasks(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["schtasks", *args], capture_output=True, text=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def install(minute: int = 7) -> dict:
    if sys.platform != "win32":
        return {"ok": False, "error": "Automatic runs are set up with Windows Task Scheduler. Elsewhere add "
                f"to cron:  {minute} * * * * {sys.executable} {RUNNER}   and   17 3 * * 0 {sys.executable} "
                f"{RUNNER} --retrain"}
    run = f'"{_pythonw()}" "{RUNNER}"'
    a = _schtasks("/Create", "/F", "/TN", HOURLY, "/SC", "HOURLY", "/MO", "1",
                  "/ST", f"00:{minute:02d}", "/TR", run)
    b = _schtasks("/Create", "/F", "/TN", WEEKLY, "/SC", "WEEKLY", "/D", "SUN",
                  "/ST", "03:17", "/TR", f"{run} --retrain")
    ok = a.returncode == 0 and b.returncode == 0
    return {"ok": ok, "error": None if ok else (a.stderr or b.stderr).strip(), **status()}


def remove() -> dict:
    if sys.platform != "win32":
        return {"ok": True, **status()}
    for name in (HOURLY, WEEKLY):
        _schtasks("/Delete", "/F", "/TN", name)
    return {"ok": True, **status()}


def status() -> dict:
    out = {"hourly": None, "weekly": None, "log": str(LOG)}
    if sys.platform != "win32":
        return out
    for key, name in (("hourly", HOURLY), ("weekly", WEEKLY)):
        r = _schtasks("/Query", "/TN", name, "/FO", "LIST")
        if r.returncode == 0:
            info = {}
            for line in r.stdout.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    info[k.strip()] = v.strip()
            out[key] = {"next_run": info.get("Next Run Time"), "status": info.get("Status")}
    return out
