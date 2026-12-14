"""Suggested next steps for the analysis being viewed.

Worked out from the coin's state now (not when the analysis was made), so an
old analysis opened from History gets current advice. Each step has a short
title, a sentence of why, and an action the app can run with one click:

  analyze            update to the latest candle
  backtest_vol       run (or re-run) the move-size backtest
  backtest_dir       run the direction backtest
  watch              add the coin to the automatic runs
  schedule_on        turn on automatic updates
  daily / hourly     look at the other candle size
  none               information only

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import sqlite3
import sys
import time
from datetime import datetime, timezone

from . import config
from .coinbase import product_id

STALE_BACKTEST_DAYS = 7


def _days_since(iso: str | None) -> float | None:
    if not iso:
        return None
    try:
        t = datetime.strptime(iso[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return (datetime.now(timezone.utc) - t).total_seconds() / 86400


def _ago(days: float) -> str:
    hours = days * 24
    if hours < 1.5:
        return "about an hour"
    if hours < 48:
        return f"{hours:.0f} hours"
    return f"{days:.0f} days"


def _q(conn, sql, params=()):
    try:
        return conn.execute(sql, params).fetchall()
    except sqlite3.OperationalError:
        return []


def next_steps(conn: sqlite3.Connection, symbol: str, interval: str, fc: dict | None = None,
               schedule_status: dict | None = None, limit: int = 4) -> list[dict]:
    sym = product_id(symbol)
    coin = sym.split("-")[0]
    g = config.INTERVALS[interval]
    steps: list[tuple[int, dict]] = []

    def add(priority, title, why, action="none", label=None):
        steps.append((priority, {"title": title, "why": why, "action": action, "button": label}))

    # 1. is this analysis out of date?
    latest_saved = _q(conn, "SELECT MAX(candle_ts) FROM analyses WHERE symbol=? AND interval=?", (sym, interval))
    viewed_ts = None
    if fc and fc.get("last_candle"):
        try:
            viewed_ts = int(datetime.strptime(fc["last_candle"], "%Y-%m-%d %H:%M UTC")
                            .replace(tzinfo=timezone.utc).timestamp())
        except ValueError:
            viewed_ts = None
    if viewed_ts is not None:
        new_candles = int((time.time() - viewed_ts) // g) - 1      # closed candles since the analysis
        newer = latest_saved and latest_saved[0][0] and latest_saved[0][0] > viewed_ts
        unit = "hour" if g < 86400 else "day"
        if newer:
            add(1, "You are looking at an older analysis",
                f"A newer one exists for {coin}. Update to see the forecast from the latest candle.",
                "analyze", "Update to the latest")
        elif new_candles >= 1:
            add(1, f"This analysis is {_ago(new_candles * g / 86400)} old",
                f"{new_candles} new {unit}ly candle{'s' if new_candles != 1 else ''} since. Update so the "
                f"forecast starts from now; only the new candles are downloaded.", "analyze", "Update now")

    # 2. move-size models: proven? current? holding up live?
    vol_sel = _q(conn, "SELECT model, decided_utc FROM selected_models WHERE symbol=? AND interval=? "
                       "AND target='volatility'", (sym, interval))
    if not vol_sel:
        add(2, "Let a backtest pick the move-size model",
            "Move-size forecasts are using the default model (HAR-RV). A backtest compares all the models on "
            "the last two years and keeps the best proven one. Takes a few minutes.",
            "backtest_vol", "Run move-size backtest")
    else:
        age = min((d for d in (_days_since(r[1]) for r in vol_sel) if d is not None), default=None)
        live = _q(conn, "SELECT pred, naive, actual FROM live_forecasts WHERE symbol=? AND interval=? AND "
                        "target='volatility' AND actual IS NOT NULL", (sym, interval))
        if len(live) >= 72:
            se = sum((p - a) ** 2 for p, _, a in live)
            sn = sum((n - a) ** 2 for _, n, a in live)
            if sn > 0 and se > sn:
                add(2, "Live forecasts are falling short",
                    f"Over the last {len(live)} scored forecasts the model did worse than the naive forecast, "
                    f"unlike in its backtest. Re-run the move-size backtest to re-choose the model.",
                    "backtest_vol", "Re-run move-size backtest")
        if age is not None and age > STALE_BACKTEST_DAYS:
            add(3, f"The move-size backtest is {_ago(age)} old",
                "Markets change; re-running it keeps the chosen models current. Automatic updates do this "
                "every Sunday.", "backtest_vol", "Re-run move-size backtest")

    # 3. keep it going automatically
    watched = _q(conn, "SELECT 1 FROM watchlist WHERE symbol=? AND interval=?", (sym, interval))
    if not watched:
        add(4, f"Watch {coin} to keep it up to date",
            "Watched coins are forecast every hour by the automatic updates, which builds their live track "
            "record and paper account without you pressing Analyze.", "watch", f"Watch {coin} {interval}")
    if sys.platform == "win32":
        st = schedule_status
        if st is None:
            from . import schedule
            st = schedule.status()
        if not st.get("hourly"):
            add(5, "Turn on automatic updates",
                "Forecasts every watched coin hourly and re-runs their backtests every Sunday, while you are "
                "signed in.", "schedule_on", "Turn on automatic updates")

    # 4. track record maturity
    scored = _q(conn, "SELECT COUNT(*) FROM live_forecasts WHERE symbol=? AND interval=? AND actual IS NOT NULL",
                (sym, interval))
    n = scored[0][0] if scored else 0
    if n < 24:
        add(6, "The live track record is still young",
            f"{n} forecast{'s' if n != 1 else ''} scored so far. Give it a day or two of hourly updates before "
            f"reading much into the live numbers.")

    # 5. direction and the other candle size
    dir_sel = _q(conn, "SELECT 1 FROM selected_models WHERE symbol=? AND interval=? AND target='return'",
                 (sym, interval))
    if not dir_sel:
        flips = sorted({r[0].split("-")[0] for r in _q(
            conn, "SELECT symbol FROM selected_models WHERE target='return' GROUP BY symbol, interval "
                  "HAVING SUM(model != 'naive') = 0")})
        seen = (f"For {', '.join(flips[:-1]) + ' and ' + flips[-1] if len(flips) > 1 else flips[0]} no model "
                f"beat a coin flip, but each coin is worth checking once. ") if flips else ""
        add(7, "Optional: test direction for this coin",
            f"No direction backtest yet. {seen}Takes several minutes.", "backtest_dir", "Run direction backtest")
    other = "1d" if interval == "1h" else "1h"
    seen_other = _q(conn, "SELECT 1 FROM analyses WHERE symbol=? AND interval=? LIMIT 1", (sym, other))
    if not seen_other:
        if other == "1d":
            add(8, "See the longer view", f"Daily candles forecast {coin}'s moves 1, 3 and 7 days ahead.",
                "daily", "Analyze daily candles")
        else:
            add(8, "See the shorter view", f"Hourly candles forecast {coin}'s moves 1, 4 and 24 hours ahead.",
                "hourly", "Analyze hourly candles")

    steps.sort(key=lambda s: s[0])
    return [s for _, s in steps[:limit]]
