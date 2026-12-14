"""Status snapshot: a small JSON summary of the watched coins for other programs
(the Jarvis assistant's spoken rundown). It only reads the database, so it is
fast and needs no internet or graphics card.

    python -m vtcf snapshot                      write data/status/crypto-forecaster.json
    python -m vtcf snapshot --out C:\\path\\x.json  also write a copy there

Every automatic run (run_auto.py) writes it at the end too.

Layout (schema 1): see README "Status snapshot for Jarvis".

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config, db, track
from .coinbase import product_id

SCHEMA = 1
DEFAULT_PATH = Path(os.environ.get("VTCF_STATUS_PATH", config.DATA_DIR / "status" / "crypto-forecaster.json"))
TRACK_DAYS = 7


def _iso(ts: int | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _r(x, d=2):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), d)


def _track(conn, sym: str, iv: str, since_ts: int) -> list[dict]:
    """How often the real move stayed inside the forecast range, per horizon:
    over the last TRACK_DAYS days and since the start."""
    out = []
    try:
        rows = conn.execute(
            "SELECT horizon, candle_ts, pred, sigma, ret_actual FROM live_forecasts WHERE symbol=? AND "
            "interval=? AND target='volatility' AND ret_actual IS NOT NULL ORDER BY horizon",
            (sym, iv)).fetchall()
    except sqlite3.OperationalError:
        return out
    by_h: dict[int, list] = {}
    for h, ts, pred, sigma, ret in rows:
        s = sigma if sigma is not None else math.sqrt(math.exp(pred))
        by_h.setdefault(int(h), []).append((ts >= since_ts, abs(ret) <= s))
    for h, items in sorted(by_h.items()):
        recent = [ok for new, ok in items if new]
        out.append({
            "horizon": h,
            "scored_7d": len(recent),
            "inside_range_7d_pct": _r(100 * sum(recent) / len(recent), 1) if recent else None,
            "scored_all": len(items),
            "inside_range_all_pct": _r(100 * sum(ok for _, ok in items) / len(items), 1),
        })
    return out


def _paper(conn, sym: str, iv: str) -> dict | None:
    try:
        row = conn.execute("SELECT equity, bh_equity, position FROM paper_account WHERE symbol=? AND interval=? "
                           "ORDER BY candle_ts DESC LIMIT 1", (sym, iv)).fetchone()
    except sqlite3.OperationalError:
        return None
    if not row:
        return None
    eq, bh, pos = row
    return {"return_pct": _r((eq / track.PAPER_START - 1) * 100),
            "buy_hold_return_pct": _r((bh / track.PAPER_START - 1) * 100),
            "position_pct": _r(pos * 100, 0)}


def coin(conn, symbol: str, interval: str, now: int | None = None) -> dict:
    now = now or int(time.time())
    sym = product_id(symbol)
    g = config.INTERVALS[interval]
    out = {"symbol": sym, "coin": sym.split("-")[0], "interval": interval,
           "price_time_utc": None, "price": None, "change_24h_pct": None,
           "forecast": None, "track_record": [], "paper_account": None}
    last = conn.execute("SELECT ts, close FROM candles WHERE symbol=? AND interval=? ORDER BY ts DESC LIMIT 1",
                        (sym, interval)).fetchone()
    if not last:
        out["error"] = "no data yet"
        return out
    ts, close = last
    # the candle that ends at ts opened at ts; its close is the price at ts + g
    out["price_time_utc"] = _iso(ts + g)
    out["price"] = _r(close, 6)
    prev = conn.execute("SELECT close FROM candles WHERE symbol=? AND interval=? AND ts<=? ORDER BY ts DESC LIMIT 1",
                        (sym, interval, ts - 86400)).fetchone()
    if prev and prev[0] > 0:
        out["change_24h_pct"] = _r((close / prev[0] - 1) * 100)

    try:
        a = conn.execute("SELECT candle_ts, made_utc, data FROM analyses WHERE symbol=? AND interval=? "
                         "ORDER BY candle_ts DESC LIMIT 1", (sym, interval)).fetchone()
    except sqlite3.OperationalError:
        a = None
    if a:
        fc = json.loads(a[2])
        direction = []
        for d in fc.get("direction") or []:
            if d.get("model"):
                direction.append({"horizon": d["horizon"], "call": d.get("call"),
                                  "expected_return_pct": _r(d.get("expected_return_pct"))})
        out["forecast"] = {
            "made_utc": a[1],
            "price_time_utc": _iso(a[0] + g),
            "price_at_forecast": _r(fc.get("last_close"), 6),
            "headline": (fc.get("plain") or {}).get("headline", ""),
            "moves": [{"horizon": v["horizon"], "hours": _r(v.get("hours"), 1),
                       "move_pct": _r(v.get("move_pct")), "low": _r(v.get("low"), 6), "high": _r(v.get("high"), 6),
                       "gauge": v.get("gauge"), "model_proven": bool(v.get("model_proven"))}
                      for v in sorted(fc.get("volatility") or [], key=lambda v: v["horizon"])],
            # Direction (up/down) is only given where a backtest proved an edge; empty = no proven edge.
            "direction": direction,
        }
    out["track_record"] = _track(conn, sym, interval, now - TRACK_DAYS * 86400)
    out["paper_account"] = _paper(conn, sym, interval)
    return out


def build(conn, last_run: dict | None = None, now: int | None = None) -> dict:
    now = now or int(time.time())
    coins = [(s, i) for s, i, _ in track.watch(conn, "list")] or [("BTC-USD", "1h")]
    return {
        "app": config.APP_NAME,
        "version": config.VERSION,
        "schema": SCHEMA,
        "generated_utc": _iso(now),
        "generated_local": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
        "notes": ("moves = expected size of the price move (up or down) over each horizon; "
                  "track_record = how often the real move stayed inside the forecast range; "
                  "direction is listed only where a backtest proved an edge"),
        "last_run": last_run,
        "coins": [coin(conn, s, i, now) for s, i in coins],
    }


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)          # readers never see a half-written file


def write(conn, extra: str | Path | None = None, last_run: dict | None = None,
          path: str | Path | None = None) -> list[Path]:
    """Write the snapshot to the default place (and a copy to `extra`). Returns the paths written."""
    data = build(conn, last_run)
    text = json.dumps(data, indent=2)
    paths = [Path(path) if path else DEFAULT_PATH]
    if extra:
        paths.append(Path(extra))
    for p in paths:
        _write_atomic(p, text)
    return paths
