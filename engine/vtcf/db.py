"""SQLite storage for candles and fetch history.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from . import config

SCHEMA_VERSION = "1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    symbol   TEXT    NOT NULL,   -- e.g. BTC-USD
    interval TEXT    NOT NULL,   -- e.g. 1h, 1d
    ts       INTEGER NOT NULL,   -- candle open time, Unix seconds UTC
    open     REAL    NOT NULL,
    high     REAL    NOT NULL,
    low      REAL    NOT NULL,
    close    REAL    NOT NULL,
    volume   REAL    NOT NULL,
    PRIMARY KEY (symbol, interval, ts)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS fetch_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol        TEXT NOT NULL,
    interval      TEXT NOT NULL,
    started_utc   TEXT NOT NULL,
    finished_utc  TEXT,
    candles_added INTEGER,
    requests      INTEGER,
    status        TEXT,
    message       TEXT
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

Candle = tuple[int, float, float, float, float, float]  # ts, o, h, l, c, v


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(path) if path else config.DB_PATH
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
        (SCHEMA_VERSION,),
    )
    conn.commit()
    return conn


def upsert_candles(conn: sqlite3.Connection, symbol: str, interval: str,
                   rows: Iterable[Candle]) -> int:
    """Insert candles; an existing candle is overwritten with the newer values.
    Returns how many candles were new."""
    rows = list(rows)
    if not rows:
        return 0
    before = count(conn, symbol, interval)
    conn.executemany(
        """INSERT INTO candles(symbol, interval, ts, open, high, low, close, volume)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(symbol, interval, ts) DO UPDATE SET
             open=excluded.open, high=excluded.high, low=excluded.low,
             close=excluded.close, volume=excluded.volume""",
        [(symbol, interval, *r) for r in rows],
    )
    conn.commit()
    return count(conn, symbol, interval) - before


def count(conn: sqlite3.Connection, symbol: str, interval: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM candles WHERE symbol=? AND interval=?",
        (symbol, interval),
    ).fetchone()[0]


def bounds(conn: sqlite3.Connection, symbol: str, interval: str):
    """(first_ts, last_ts, count) - first/last are None when empty."""
    return conn.execute(
        "SELECT MIN(ts), MAX(ts), COUNT(*) FROM candles WHERE symbol=? AND interval=?",
        (symbol, interval),
    ).fetchone()


def timestamps(conn: sqlite3.Connection, symbol: str, interval: str) -> list[int]:
    return [r[0] for r in conn.execute(
        "SELECT ts FROM candles WHERE symbol=? AND interval=? ORDER BY ts",
        (symbol, interval),
    )]


def candles(conn: sqlite3.Connection, symbol: str, interval: str) -> list[Candle]:
    return conn.execute(
        """SELECT ts, open, high, low, close, volume FROM candles
           WHERE symbol=? AND interval=? ORDER BY ts""",
        (symbol, interval),
    ).fetchall()


def stored_series(conn: sqlite3.Connection) -> list[tuple]:
    """Every (symbol, interval) in the database with its range and count."""
    return conn.execute(
        """SELECT symbol, interval, MIN(ts), MAX(ts), COUNT(*) FROM candles
           GROUP BY symbol, interval ORDER BY symbol, interval"""
    ).fetchall()


def log_start(conn: sqlite3.Connection, symbol: str, interval: str) -> int:
    cur = conn.execute(
        "INSERT INTO fetch_log(symbol, interval, started_utc, status) VALUES (?, ?, ?, 'running')",
        (symbol, interval, utc_now_iso()),
    )
    conn.commit()
    return cur.lastrowid


def log_finish(conn: sqlite3.Connection, log_id: int, added: int, requests: int,
               status: str, message: str = "") -> None:
    conn.execute(
        """UPDATE fetch_log SET finished_utc=?, candles_added=?, requests=?,
           status=?, message=? WHERE id=?""",
        (utc_now_iso(), added, requests, status, message, log_id),
    )
    conn.commit()
