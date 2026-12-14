"""Download candles and keep the database up to date.

First run for a symbol: walks backward from now to the start of its
history (or to --since). Later runs: fetch only candles newer than the
last stored one. The candle still forming is never stored.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Callable

from . import config, db
from . import progress as prog
from .coinbase import MAX_CANDLES, CoinbaseClient, product_id

# Coinbase's oldest candles are from late 2014; used only to estimate progress
HISTORY_FLOOR = 1_417_392_000   # 2014-12-01

# Stop walking back after this many empty windows in a row
# (hourly: 10 x 300 h = about 4 months with no trades = start of history).
EMPTY_WINDOWS_TO_STOP = 10

Progress = Callable[[str], None]


@dataclass
class SyncResult:
    symbol: str
    interval: str
    added: int = 0
    requests: int = 0
    first_ts: int | None = None
    last_ts: int | None = None
    count: int = 0
    notes: list[str] = field(default_factory=list)


def last_closed_start(now: int, g: int) -> int:
    """Open time of the newest candle that has fully closed."""
    return (now // g) * g - g


def sync(conn: sqlite3.Connection, client: CoinbaseClient, symbol: str,
         interval: str = config.DEFAULT_INTERVAL, since: int | None = None,
         backfill: bool = False, now: int | None = None,
         progress: Progress | None = None) -> SyncResult:
    if interval not in config.INTERVALS:
        raise ValueError(f"Unknown interval {interval!r}; choose from {', '.join(config.INTERVALS)}")
    g = config.INTERVALS[interval]
    pid = product_id(symbol)
    say = progress or (lambda _m: None)

    client.product(pid)  # validates the symbol before anything is stored
    start_requests = client.requests
    log_id = db.log_start(conn, pid, interval)
    res = SyncResult(pid, interval)
    try:
        now = int(time.time()) if now is None else now
        newest = last_closed_start(now, g)
        lo, hi, n = db.bounds(conn, pid, interval)

        if n == 0 or backfill:
            from_ts = newest if n == 0 else lo - g
            say(f"{pid} {interval}: downloading history (back from {db_time(from_ts)})...")
            res.added += _walk_back(conn, client, pid, interval, g, from_ts, since, say)
        if n:
            say(f"{pid} {interval}: fetching candles after {db_time(hi)}...")
            res.added += _walk_forward(conn, client, pid, interval, g, hi + g, newest, say)

        res.first_ts, res.last_ts, res.count = db.bounds(conn, pid, interval)
        res.requests = client.requests - start_requests
        db.log_finish(conn, log_id, res.added, res.requests, "ok")
        return res
    except Exception as e:
        db.log_finish(conn, log_id, res.added, client.requests - start_requests,
                      "error", str(e))
        raise


def _walk_back(conn, client, pid, interval, g, from_ts, since, say) -> int:
    added = 0
    empty_run = 0
    end = from_ts
    span = (MAX_CANDLES - 1) * g
    while True:
        start = end - span
        if since is not None:
            start = max(start, (since // g) * g)
        if start > end:
            break
        rows = client.candles(pid, g, start, end)
        floor = since if since is not None else HISTORY_FLOOR
        prog.report(min((from_ts - start) / max(from_ts - floor, 1), 0.99),
                        f"Downloading {pid} history: {db_time(start)[:10]}")
        if rows:
            empty_run = 0
            added += db.upsert_candles(conn, pid, interval, rows)
            say(f"  {db_time(start)} .. {db_time(end)}: {len(rows)} candles")
        else:
            empty_run += 1
            if empty_run >= EMPTY_WINDOWS_TO_STOP:
                say("  reached the start of the exchange's history")
                break
        if since is not None and start <= since:
            break
        end = start - g
    return added


def _walk_forward(conn, client, pid, interval, g, from_ts, newest, say) -> int:
    added = 0
    start = from_ts
    span = (MAX_CANDLES - 1) * g
    while start <= newest:
        end = min(start + span, newest)
        prog.report((start - from_ts) / max(newest - from_ts, 1), f"Downloading new {pid} candles")
        rows = client.candles(pid, g, start, end)
        added += db.upsert_candles(conn, pid, interval, rows)
        if rows:
            say(f"  {db_time(start)} .. {db_time(end)}: {len(rows)} candles")
        start = end + g
    return added


def db_time(ts: int | None) -> str:
    if ts is None:
        return "-"
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ts))
