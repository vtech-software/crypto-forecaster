"""Data quality checks: missing candles, bad prices, stale data.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import sqlite3
import time

from . import config, db
from .coinbase import product_id
from .sync import db_time, last_closed_start


def find_gaps(ts_list: list[int], g: int) -> list[tuple[int, int, int]]:
    """Runs of missing candles as (first_missing_ts, last_missing_ts, count)."""
    gaps = []
    for a, b in zip(ts_list, ts_list[1:]):
        if b - a > g:
            gaps.append((a + g, b - g, (b - a) // g - 1))
    return gaps


def check(conn: sqlite3.Connection, symbol: str,
          interval: str = config.DEFAULT_INTERVAL, now: int | None = None,
          top: int = 10) -> dict:
    pid = product_id(symbol)
    g = config.INTERVALS[interval]
    rows = db.candles(conn, pid, interval)
    report = {"symbol": pid, "interval": interval, "count": len(rows)}
    if not rows:
        report["status"] = "empty"
        return report

    ts = [r[0] for r in rows]
    gaps = find_gaps(ts, g)
    missing = sum(c for _, _, c in gaps)
    expected = (ts[-1] - ts[0]) // g + 1
    bad = [r[0] for r in rows
           if not (r[3] <= min(r[1], r[4]) and r[2] >= max(r[1], r[4]) and r[3] > 0 and r[5] >= 0)]
    zero_vol = sum(1 for r in rows if r[5] == 0)
    misaligned = sum(1 for t in ts if t % g)
    now = int(time.time()) if now is None else now
    behind = (last_closed_start(now, g) - ts[-1]) // g

    report.update({
        "first": db_time(ts[0]),
        "last": db_time(ts[-1]),
        "expected": expected,
        "missing": missing,
        "complete_pct": round(100 * len(rows) / expected, 3),
        "gap_count": len(gaps),
        "largest_gaps": [
            {"from": db_time(a), "to": db_time(b), "candles": c}
            for a, b, c in sorted(gaps, key=lambda x: -x[2])[:top]
        ],
        "bad_price_rows": len(bad),
        "zero_volume_rows": zero_vol,
        "misaligned_rows": misaligned,
        "candles_behind": max(behind, 0),
    })
    problems = []
    if bad:
        problems.append(f"{len(bad)} candles with impossible prices")
    if misaligned:
        problems.append(f"{misaligned} candles off the {interval} grid")
    if behind > 1:
        problems.append(f"data is {behind} candles behind; run fetch")
    report["status"] = "ok" if not problems else "attention"
    report["problems"] = problems
    return report
