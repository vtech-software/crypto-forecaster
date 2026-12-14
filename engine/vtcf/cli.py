"""Command line for the V-tech Crypto Forecaster engine.

  python -m vtcf fetch BTC                 download / update hourly candles
  python -m vtcf fetch ETH --interval 1d   daily candles
  python -m vtcf fetch BTC --since 2020-01-01
  python -m vtcf check BTC                 gaps, bad prices, staleness
  python -m vtcf list                      everything stored
  python -m vtcf backtest BTC              walk-forward test of the baseline models
  python -m vtcf results BTC --open        verdict + HTML report for the latest backtest
  python -m vtcf gpu                       check PyTorch can see the graphics card
  python -m vtcf forecast BTC              live forecast from the latest candle (logged)
  python -m vtcf track BTC                 live track record and paper account
  python -m vtcf history                   past analyses and backtests
  python -m vtcf saved BTC                 show the last saved analysis (no retraining)
  python -m vtcf watch add ETH             coins the automatic runs keep up to date
  python -m vtcf schedule install          hourly forecasts + weekly backtests (Windows)

Add --json to any command for machine-readable output (used by the
Rust app). Progress messages go to stderr so stdout stays clean JSON.

Exit codes: 0 ok, 1 error, 2 unknown symbol, 3 network problem.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import datetime, timezone

from . import config, db, quality
from .coinbase import CoinbaseClient, CoinbaseError, SymbolNotFound
from .sync import db_time, sync


def _since(text: str | None) -> int | None:
    if not text:
        return None
    try:
        d = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        raise SystemExit(f"--since must look like 2020-01-01, got {text!r}")
    return int(d.timestamp())


def _out(args, data: dict, text: str) -> None:
    print(json.dumps(data, indent=2) if args.json else text)


def cmd_fetch(args) -> int:
    conn = db.connect(args.db)
    say = None if args.json and args.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
    r = sync(conn, CoinbaseClient(), args.symbol, args.interval,
             since=_since(args.since), backfill=args.backfill, progress=say)
    data = {"ok": True, "symbol": r.symbol, "interval": r.interval, "added": r.added,
            "requests": r.requests, "count": r.count,
            "first": db_time(r.first_ts), "last": db_time(r.last_ts)}
    _out(args, data,
         f"{r.symbol} {r.interval}: {r.added:,} new candles, {r.count:,} stored "
         f"({db_time(r.first_ts)} to {db_time(r.last_ts)}), {r.requests} requests")
    if not args.json:
        rep = quality.check(conn, args.symbol, args.interval)
        print(f"Completeness {rep.get('complete_pct', 0)}% - {rep.get('missing', 0):,} "
              f"missing candles in {rep.get('gap_count', 0)} gaps (run 'check' for detail)")
    return 0


def cmd_check(args) -> int:
    conn = db.connect(args.db)
    rep = quality.check(conn, args.symbol, args.interval)
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0
    if rep["status"] == "empty":
        print(f"No {rep['interval']} candles stored for {rep['symbol']}. Run: python -m vtcf fetch {args.symbol}")
        return 0
    lines = [
        f"{rep['symbol']} {rep['interval']}  -  status: {rep['status'].upper()}",
        f"  Range:        {rep['first']}  to  {rep['last']}",
        f"  Candles:      {rep['count']:,} of {rep['expected']:,} expected ({rep['complete_pct']}%)",
        f"  Missing:      {rep['missing']:,} in {rep['gap_count']} gaps",
        f"  Bad prices:   {rep['bad_price_rows']}",
        f"  Zero volume:  {rep['zero_volume_rows']}",
        f"  Behind now:   {rep['candles_behind']} candles",
    ]
    if rep["largest_gaps"]:
        lines.append("  Largest gaps:")
        lines += [f"    {x['from']} .. {x['to']}  ({x['candles']} candles)" for x in rep["largest_gaps"]]
    lines += [f"  ! {p}" for p in rep["problems"]]
    print("\n".join(lines))
    return 0


def cmd_list(args) -> int:
    conn = db.connect(args.db)
    rows = db.stored_series(conn)
    data = [{"symbol": s, "interval": i, "first": db_time(a), "last": db_time(b), "count": n}
            for s, i, a, b, n in rows]
    if args.json:
        print(json.dumps(data, indent=2))
    elif not data:
        print(f"Nothing stored yet in {args.db or config.DB_PATH}")
    else:
        for d in data:
            print(f"{d['symbol']:<12} {d['interval']:<4} {d['count']:>9,}  {d['first']}  to  {d['last']}")
    return 0


MODEL_LABELS = {"naive": "Naive (no change)", "drift": "Drift (avg return)",
                "arima": "ARIMA(1,0,1)", "har": "HAR-RV", "lgbm": "LightGBM",
                "lstm": "LSTM", "tcn": "TCN", "patchtst": "PatchTST (lite)"}


def _pct(v, d=2):
    return "-" if v is None else f"{v:,.{d}f}"


def _print_report(ev: dict) -> None:
    cfg = ev.get("config", {})
    cost = cfg.get("fee_pct", 0.6) + cfg.get("slippage_pct", 0.02)
    vol = ev.get("target") == "volatility"
    print(f"Backtest #{ev['run_id']}  {ev['symbol']} {ev['interval']}  {ev.get('target', 'return')} "
          f"forecasts  ({ev['created_utc']})")
    print(f"  Test period {cfg.get('test_days')} days, retrained every {cfg.get('retrain_days')} days, "
          f"cost {cost:.2f}% per buy or sell")
    for h, models in ev["horizons"].items():
        print()
        print(f"  Forecast horizon: {h} candle(s) ahead")
        print(f"  {'Model':<20}{'RMSE' if vol else 'RMSE %':>8}{'vs naive %':>11}{'p adj':>7}{'Direction %':>12}"
              f"{'IC':>7}{'Net return %':>14}{'Sharpe':>8}{'Max DD %':>10}{'Trades':>8}")
        for name, m in models.items():
            mark = "*" if m.get("real_edge") else " "
            print(f" {mark}{MODEL_LABELS.get(name, name):<20}{_pct(m['rmse_pct'], 3):>8}"
                  f"{_pct(m['r2_vs_naive_pct'], 3):>11}{_pct(m.get('dm_p_holm'), 2):>7}"
                  f"{_pct(m['direction_acc_pct'], 1):>12}{_pct(m['ic'], 3):>7}"
                  f"{_pct(m['total_return_pct'], 1):>14}{_pct(m['sharpe'], 2):>8}"
                  f"{_pct(m['max_drawdown_pct'], 1):>10}{m['trades']:>8,}")
    print()
    print(f"  VERDICT: {ev['headline']}")
    for s in ev["selection"].values():
        print(f"   - {s['text']}")
    if ev.get("plain"):
        print()
        print("  IN PLAIN ENGLISH")
        for para in ev["plain"]:
            print(textwrap.fill(para, width=96, initial_indent="  ", subsequent_indent="  "))
            print()
    print()
    print(f"  'vs naive %' above 0 = better than {ev.get('naive_words')}. 'p adj' below 0.05 = unlikely")
    print("  to be luck, after correcting for testing many models. * = real edge (both true).")
    if vol:
        print("  Net return here = holding less of the coin when big moves are forecast (volatility")
        print("  targeting), versus buy and hold.")


def _evaluate_and_report(conn, run_id: int, args) -> int:
    from . import evaluate, report
    from . import progress as prog
    prog.report(0.97, "Testing significance and writing the report", force=True)
    from . import plain
    ev = evaluate.evaluate_run(conn, run_id)
    ev["plain"] = plain.report_summary(ev)
    evaluate.save_selection(conn, ev)
    path = report.write(conn, ev)
    if args.json:
        ev["report_path"] = str(path)
        print(json.dumps(ev, indent=2, default=str))
    else:
        _print_report(ev)
        print(f"  Full report with charts: {path}")
    if getattr(args, "open", False):
        import webbrowser
        webbrowser.open(path.as_uri())
    return 0


def cmd_backtest(args) -> int:
    try:
        from . import backtest
    except ImportError as e:
        raise ValueError(f"Phase 2 packages missing ({e.name}). Run: pip install -r requirements.txt") from e
    conn = db.connect(args.db)
    cfg = backtest.Config(
        horizons=[int(x) for x in args.horizons.split(",")] if args.horizons else None,
        target=args.target,
        models=[x.strip() for x in args.models.split(",")],
        test_days=args.test_days, retrain_days=args.retrain_days,
        fee_pct=args.fee_pct, slippage_pct=args.slippage_pct, train_start=args.train_start,
        epochs=args.epochs, device=args.device)
    say = None if args.json else (lambda m: print(m, file=sys.stderr, flush=True))
    rep = backtest.run(conn, args.symbol, args.interval, cfg, progress=say)
    if not args.json:
        print(f"\nFinished in {rep['seconds']:.0f} s on {rep.get('device') or 'CPU'}; "
              f"every forecast is saved in the database.\n")
    return _evaluate_and_report(conn, rep["run_id"], args)


def cmd_results(args) -> int:
    try:
        from . import evaluate
    except ImportError as e:
        raise ValueError(f"Phase 2 packages missing ({e.name}). Run: pip install -r requirements.txt") from e
    from .coinbase import product_id
    conn = db.connect(args.db)
    run_id = args.run or evaluate.latest_run_id(conn, product_id(args.symbol), args.interval, args.target)
    if run_id is None:
        if args.json:
            print(json.dumps({"ok": True, "run_id": None}))
        else:
            print(f"No backtest yet. Run: python -m vtcf backtest {args.symbol}")
        return 0
    return _evaluate_and_report(conn, run_id, args)


def cmd_track(args) -> int:
    from . import track
    conn = db.connect(args.db)
    track.score(conn, args.symbol, args.interval)
    sc = track.scorecard(conn, args.symbol, args.interval)
    if args.json:
        print(json.dumps(sc))
        return 0
    print(f"Live track record  {sc['symbol']} {args.interval}")
    if not sc["targets"]:
        print("  No forecasts logged yet. Each 'forecast' (or Analyze in the app) adds one.")
    names = {"volatility": "Move size", "return": "Direction"}
    for target, rows in sc["targets"].items():
        print(f"\n  {names.get(target, target)} forecasts")
        for r in sorted(rows, key=lambda x: x["horizon"]):
            line = f"   {r['horizon']:>3} candle(s): {r['scored']:,} of {r['made']:,} scored since {r['since'][:10]}"
            if "error_removed_pct" in r:
                line += f"; error removed vs naive {r['error_removed_pct']:+.1f}% live"
                if r.get("backtest_error_removed_pct") is not None:
                    line += f" ({r['backtest_error_removed_pct']:+.1f}% in backtest)"
                if r.get("p_value") is not None:
                    line += f", p {r['p_value']:.3f}"
            if "inside_range_pct" in r:
                bt = r.get("backtest_inside_range_pct")
                line += f"; {r['inside_range_pct']:.0f}% of moves inside the range"
                line += f" ({bt:.0f}% in backtest)" if bt is not None else ""
            if "direction_hit_pct" in r:
                line += f"; direction right {r['direction_hit_pct']:.0f}%"
            print(line)
    pa = sc["paper"]
    if pa:
        print(f"\n  Paper account since {pa['start']} ({pa['updates']} updates), starting $10,000:")
        print(f"   Following the forecasts: ${pa['equity']:,.2f} ({pa['return_pct']:+.1f}%), "
              f"worst drop {pa['max_drawdown_pct']:.1f}%, costs ${pa['costs_paid']:,.2f}, "
              f"now {pa['position_pct']:.0f}% in the coin")
        print(f"   Buy and hold:           ${pa['bh_equity']:,.2f} ({pa['bh_return_pct']:+.1f}%), "
              f"worst drop {pa['bh_max_drawdown_pct']:.1f}%")
    print("\n  Scores need the forecast horizon to pass, so a 24-hour forecast is scored a day later.")
    return 0


def cmd_status(args) -> int:
    """What is already done for a coin (fast: no pandas, no network). Used by the app's plan line."""
    from .coinbase import product_id
    conn = db.connect(args.db)
    pid = product_id(args.symbol)
    first, last, n = db.bounds(conn, pid, args.interval)
    backtests = {"volatility": None, "return": None}
    try:
        rows = conn.execute("SELECT id, created_utc, config FROM backtest_runs WHERE symbol=? AND interval=? "
                            "AND seconds IS NOT NULL ORDER BY id DESC", (pid, args.interval)).fetchall()
    except Exception:
        rows = []
    for run_id, created, cfg in rows:
        target = json.loads(cfg).get("target", "return")
        if target in backtests and backtests[target] is None:
            backtests[target] = {"run_id": run_id, "created_utc": created}
    try:
        saved = conn.execute("SELECT MAX(made_utc) FROM analyses WHERE symbol=? AND interval=?",
                             (pid, args.interval)).fetchone()[0]
    except Exception:
        saved = None
    out = {"ok": True, "symbol": pid, "interval": args.interval, "candles": n,
           "first": db_time(first), "last": db_time(last), "backtests": backtests, "saved_analysis": saved}
    if args.json:
        print(json.dumps(out))
    else:
        print(f"{pid} {args.interval}: {n:,} candles ({out['first']} to {out['last']})")
        for t, b in backtests.items():
            print(f"  {t} backtest: " + (f"#{b['run_id']} {b['created_utc']}" if b else "none"))
        print(f"  saved analysis: {saved or 'none'}")
    return 0


def coin_overview(conn, symbol: str, interval: str) -> dict:
    """One coin at a glance, for the app's coin table and plan line (no pandas, no network)."""
    from .coinbase import product_id
    pid = product_id(symbol)
    first, last, n = db.bounds(conn, pid, interval)
    row = {"input": symbol, "symbol": pid, "interval": interval, "candles": n, "last": db_time(last),
           "backtests": {"volatility": None, "return": None}, "direction": "not tested",
           "move_size_model_proven": False, "analysis": None}
    try:
        runs = conn.execute("SELECT id, created_utc, config FROM backtest_runs WHERE symbol=? AND interval=? "
                            "AND seconds IS NOT NULL ORDER BY id DESC", (pid, interval)).fetchall()
    except Exception:
        runs = []
    for run_id, created, cfg in runs:
        t = json.loads(cfg).get("target", "return")
        if t in row["backtests"] and row["backtests"][t] is None:
            row["backtests"][t] = {"run_id": run_id, "created_utc": created}
    try:
        sel = conn.execute("SELECT target, model FROM selected_models WHERE symbol=? AND interval=?",
                           (pid, interval)).fetchall()
    except Exception:
        sel = []
    dir_models = [m for t, m in sel if t == "return"]
    if dir_models:
        row["direction"] = "edge found" if any(m != "naive" for m in dir_models) else "no edge"
    elif row["backtests"]["return"]:
        row["direction"] = "tested"          # verdict not loaded yet; the next Analyze records it
    row["move_size_model_proven"] = any(t == "volatility" and m != "naive" for t, m in sel)
    try:
        a = conn.execute("SELECT made_utc, data FROM analyses WHERE symbol=? AND interval=? "
                         "ORDER BY candle_ts DESC LIMIT 1", (pid, interval)).fetchone()
    except Exception:
        a = None
    if a:
        fc = json.loads(a[1])
        vols = fc.get("volatility") or []
        lv = max(vols, key=lambda v: v["horizon"]) if vols else {}
        row["analysis"] = {"made_utc": a[0], "last_candle": fc.get("last_candle"), "last_close": fc.get("last_close"),
                           "gauge": lv.get("gauge"), "move_pct": lv.get("move_pct"), "hours": lv.get("hours"),
                           "headline": (fc.get("plain") or {}).get("headline", ""),
                           "history": _trim(fc.get("history") or [], 120),
                           "ranges": [[v.get("hours"), v.get("low"), v.get("high")] for v in
                                      sorted(vols, key=lambda v: v["horizon"]) if v.get("low") is not None]}
    return row


def _trim(points: list, n: int) -> list:
    """Every k-th point so a mini chart gets about n points, always keeping the newest one."""
    if len(points) <= n:
        return points
    step = len(points) / n
    out = [points[int(i * step)] for i in range(n)]
    if out[-1] != points[-1]:
        out[-1] = points[-1]
    return out


def cmd_overview(args) -> int:
    conn = db.connect(args.db)
    coins = [c.strip() for c in args.coins.split(",") if c.strip()]
    rows = []
    for c in coins:
        try:
            rows.append(coin_overview(conn, c, args.interval))
        except ValueError as e:
            rows.append({"input": c, "error": str(e)})
    if args.json:
        print(json.dumps({"ok": True, "coins": rows}))
    else:
        for r in rows:
            if "error" in r:
                print(f"{r['input']}: {r['error']}")
                continue
            a = r["analysis"] or {}
            done = [t for t, b in r["backtests"].items() if b]
            print(f"{r['symbol']:<10} {r['interval']}  {r['candles']:>7,} candles  backtests: "
                  f"{', '.join(done) or 'none'}  direction: {r['direction']}  "
                  f"{a.get('gauge') or ''} {('+/-%.1f%%' % a['move_pct']) if a.get('move_pct') else ''}")
    return 0


def cmd_history(args) -> int:
    from . import track
    conn = db.connect(args.db)
    h = track.history(conn, args.symbol, args.interval, args.limit)
    if args.json:
        print(json.dumps({"ok": True, **h}))
        return 0
    print("Saved analyses (newest first):")
    for a in h["analyses"] or [{}]:
        if a:
            print(f"  {a['made_utc'][:16].replace('T', ' ')} UTC  {a['symbol']:<10} {a['interval']:<3}  "
                  f"{a['headline']}")
        else:
            print("  none yet")
    print("\nBacktests:")
    for b in h["backtests"] or [{}]:
        if b:
            print(f"  #{b['run_id']:<4} {b['created_utc'][:16].replace('T', ' ')} UTC  {b['symbol']:<10} "
                  f"{b['interval']:<3} {b['target']:<10} {b['report_path'] or '(no report)'}")
        else:
            print("  none yet")
    return 0


def cmd_saved(args) -> int:
    from . import track
    conn = db.connect(args.db)
    fc = track.load_analysis(conn, args.symbol, args.interval, args.at)
    if fc is None:
        if args.json:
            print(json.dumps({"ok": True, "found": False}))
        else:
            print(f"No saved analysis for {args.symbol} {args.interval}. Run: python -m vtcf forecast {args.symbol}")
        return 0
    from . import advice
    fc["next_steps"] = advice.next_steps(conn, args.symbol, args.interval, fc)
    if args.json:
        print(json.dumps({**fc, "found": True}))
        return 0
    return _print_forecast(fc, args)


def cmd_watch(args) -> int:
    from . import track
    if args.action != "list" and not args.symbol:
        raise ValueError("Give a symbol, e.g. python -m vtcf watch add ETH")
    conn = db.connect(args.db)
    rows = track.watch(conn, args.action, args.symbol, args.interval)
    if args.json:
        print(json.dumps({"ok": True, "watchlist": rows}))
    else:
        print("Watched by the automatic runs:" if rows else "Nothing watched; automatic runs use BTC hourly.")
        for s, i, a in rows:
            print(f"  {s:<12} {i:<4} since {a[:10]}")
    return 0


def cmd_auto(args) -> int:
    from . import schedule
    res = schedule.run_locked(retrain=args.retrain, direction=args.direction, db_path=args.db,
                              out=args.out, wait_minutes=args.wait)
    if args.json:
        print(json.dumps({"ok": not res["errors"], **res}))
    return 4 if res.get("busy") else (1 if res["errors"] else 0)


def cmd_snapshot(args) -> int:
    """Write the status snapshot for Jarvis from what is already saved (no network, no retraining)."""
    from . import snapshot
    conn = db.connect(args.db)
    paths = snapshot.write(conn, extra=args.out)
    if args.json:
        print(json.dumps({"ok": True, "written": [str(p) for p in paths]}))
    else:
        for p in paths:
            print(f"Status snapshot written: {p}")
    return 0


def cmd_schedule(args) -> int:
    from . import schedule
    res = {"install": lambda: schedule.install(args.minute), "remove": schedule.remove,
           "status": lambda: {"ok": True, **schedule.status()}}[args.action]()
    if args.json:
        print(json.dumps(res))
        return 0 if res.get("ok") else 1
    if not res.get("ok"):
        print(f"Error: {res.get('error')}", file=sys.stderr)
        return 1
    for key, label in (("hourly", "Hourly forecast"), ("weekly", "Weekly backtest")):
        t = res.get(key)
        print(f"{label}: " + (f"on, next run {t['next_run']}" if t else "off"))
    print(f"Log: {res['log']}")
    return 0


def _ordinal(x) -> str:
    n = int(round(x))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def cmd_forecast(args) -> int:
    try:
        from . import forecast
    except ImportError as e:
        raise ValueError(f"Phase 2 packages missing ({e.name}). Run: pip install -r requirements.txt") from e
    conn = db.connect(args.db)
    say = (lambda m: print(m, file=sys.stderr, flush=True))
    horizons = [int(x) for x in args.horizons.split(",")] if args.horizons else None
    fc = forecast.live(conn, args.symbol, args.interval, horizons, args.epochs, args.device, progress=say,
                       log=not args.no_log, cost_pct=args.fee_pct + args.slippage_pct, fresh=args.fresh)
    from . import advice
    fc["next_steps"] = advice.next_steps(conn, args.symbol, args.interval, fc)
    return _print_forecast(fc, args)


def _print_forecast(fc: dict, args) -> int:
    if args.json:
        print(json.dumps(fc))
        return 0
    print(f"{fc['symbol']} {fc['interval']}  last candle {fc['last_candle']}  close {fc['last_close']:,.2f}")
    if fc.get("from_saved"):
        print(f"  (saved analysis from {fc.get('made_utc', '?')}; nothing new since - use --fresh to retrain)")
    print()
    print("  Typical size of the next move, either way:")
    for v in fc["volatility"]:
        proven = "proven in backtest" if v["model_proven"] else "default model; run a volatility backtest"
        print(f"   {v['horizon']:>3} candle(s): +/- {v['move_pct']:.2f}%  ({v['low']:,.2f} to {v['high']:,.2f})  "
              f"{v['gauge'] or ''} ({_ordinal(v['percentile_1y'])} percentile of the past year)  "
              f"[{v['model']}, {proven}]")
    print()
    print("  Direction:")
    for d in fc["direction"]:
        if d["model"]:
            print(f"   {d['horizon']:>3} candle(s): {d['call'].upper()} {d['expected_return_pct']:+.2f}% "
                  f"[{d['model']}, adjusted p {d['dm_p']:.3f}]")
        else:
            print(f"   {d['horizon']:>3} candle(s): no forecast - {d['note']}")
    print()
    pl = fc.get("plain")
    if pl:
        print(f"  WHAT THIS MEANS: {pl['headline']}")
        for para in pl["paragraphs"][:-1]:
            print(textwrap.fill(para, width=96, initial_indent="  ", subsequent_indent="  "))
        print()
    if fc.get("next_steps"):
        print("  SUGGESTED NEXT STEPS")
        for i, st in enumerate(fc["next_steps"], 1):
            print(textwrap.fill(f"{i}. {st['title']}: {st['why']}", width=96, initial_indent="  ",
                                subsequent_indent="     "))
        print()
    print("  Research tool only, not financial advice.")
    return 0


def cmd_gpu(args) -> int:
    try:
        import torch
    except ImportError:
        raise ValueError("PyTorch is not installed; see the README for the install command")
    info = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available()}
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, vram_gb=round(props.total_memory / 2**30, 1))
        x = torch.randn(2048, 2048, device="cuda")
        torch.cuda.synchronize()
        info["test_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
    if args.json:
        print(json.dumps(info, indent=2))
    elif info["cuda_available"]:
        print(f"PyTorch {info['torch']} (CUDA {info['cuda_build']}) sees {info['gpu']} "
              f"with {info['vram_gb']} GB. GPU test {'passed' if info['test_matmul_ok'] else 'FAILED'}.")
    else:
        print(f"PyTorch {info['torch']} is installed but sees no CUDA GPU "
              f"(build: {info['cuda_build'] or 'CPU only'}). Deep models would train on the CPU.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vtcf", description=f"{config.APP_NAME} engine - {config.COPYRIGHT}",
        formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--version", action="version",
                   version=f"{config.APP_NAME} {config.VERSION}\n{config.COPYRIGHT}")
    p.add_argument("--db", help=f"database file (default {config.DB_PATH})")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, symbol=True):
        if symbol:
            sp.add_argument("symbol", help="e.g. BTC, ETH, SOL or BTC-USD")
        sp.add_argument("--interval", default=config.DEFAULT_INTERVAL,
                        choices=list(config.INTERVALS), help="candle size (default 1h)")
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    f = sub.add_parser("fetch", help="download or update candles")
    common(f)
    f.add_argument("--since", help="oldest date to download, YYYY-MM-DD (default: all history)")
    f.add_argument("--backfill", action="store_true", help="also extend stored history further back")
    f.add_argument("--quiet", action="store_true", help="no progress messages")
    f.set_defaults(func=cmd_fetch)

    c = sub.add_parser("check", help="data quality report")
    common(c)
    c.set_defaults(func=cmd_check)

    b = sub.add_parser("backtest", help="walk-forward test of the forecasting models")
    common(b)
    b.add_argument("--target", default="return", choices=["return", "volatility"],
                   help="forecast the return (default) or how big the moves will be")
    b.add_argument("--horizons", default=None,
                   help="candles ahead to forecast (default 1,4,24 hourly; 1,3,7 daily)")
    b.add_argument("--models", default="all",
                   help="comma list of naive,drift,arima,har,lgbm,lstm,tcn,patchtst (default all that "
                        "fit the target)")
    b.add_argument("--epochs", type=int, default=15, help="deep models: most training passes (default 15)")
    b.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                   help="deep models: where to train (default auto = GPU if found)")
    b.add_argument("--test-days", type=int, default=730, help="length of the test period (default 730)")
    b.add_argument("--retrain-days", type=int, default=90, help="retrain every N days (default 90)")
    b.add_argument("--fee-pct", type=float, default=0.60, help="fee per buy or sell, %% (default 0.60)")
    b.add_argument("--slippage-pct", type=float, default=0.02, help="slippage per buy or sell, %% (default 0.02)")
    b.add_argument("--train-start", default="2016-01-01", help="oldest data used (default 2016-01-01)")
    b.add_argument("--open", action="store_true", help="open the HTML report when done")
    b.set_defaults(func=cmd_backtest)

    rs = sub.add_parser("results", help="verdict and report for the latest (or a chosen) backtest")
    common(rs)
    rs.add_argument("--run", type=int, help="backtest number (default: the latest)")
    rs.add_argument("--target", choices=["return", "volatility"], help="latest backtest of this target")
    rs.add_argument("--open", action="store_true", help="open the HTML report in the browser")
    rs.set_defaults(func=cmd_results)

    fc = sub.add_parser("forecast", help="live forecast from the latest candle")
    common(fc)
    fc.add_argument("--horizons", default=None, help="candles ahead (default 1,4,24 hourly; 1,3,7 daily)")
    fc.add_argument("--epochs", type=int, default=15, help="deep models: most training passes")
    fc.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    fc.add_argument("--no-log", action="store_true", help="do not add this forecast to the track record")
    fc.add_argument("--fresh", action="store_true", help="retrain even if nothing is new since the last analysis")
    fc.add_argument("--fee-pct", type=float, default=0.60, help="paper account: fee per buy or sell, %%")
    fc.add_argument("--slippage-pct", type=float, default=0.02, help="paper account: slippage, %%")
    fc.set_defaults(func=cmd_forecast)

    st = sub.add_parser("status", help="what is already done for a coin")
    common(st)
    st.set_defaults(func=cmd_status)

    ov = sub.add_parser("overview", help="several coins at a glance")
    ov.add_argument("--coins", required=True, help="comma list, e.g. BTC,XRP,ETH")
    ov.add_argument("--interval", default="1h", choices=list(config.INTERVALS))
    ov.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    ov.set_defaults(func=cmd_overview)

    hi = sub.add_parser("history", help="past analyses and backtests")
    hi.add_argument("symbol", nargs="?")
    hi.add_argument("--interval", choices=list(config.INTERVALS))
    hi.add_argument("--limit", type=int, default=300)
    hi.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    hi.set_defaults(func=cmd_history)

    sv = sub.add_parser("saved", help="show a saved analysis without retraining")
    common(sv)
    sv.add_argument("--at", type=int, help="candle time (Unix seconds) of the analysis; default the latest")
    sv.set_defaults(func=cmd_saved)

    tr = sub.add_parser("track", help="live track record and paper account")
    common(tr)
    tr.set_defaults(func=cmd_track)

    wa = sub.add_parser("watch", help="coins the automatic runs keep up to date")
    wa.add_argument("action", choices=["add", "remove", "list"])
    wa.add_argument("symbol", nargs="?")
    wa.add_argument("--interval", default="1h", choices=list(config.INTERVALS))
    wa.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    wa.set_defaults(func=cmd_watch)

    au = sub.add_parser("auto", help="one automatic run over the watchlist (what the schedule runs)")
    au.add_argument("--retrain", action="store_true", help="re-run the volatility backtests first")
    au.add_argument("--direction", action="store_true", help="with --retrain: direction backtests too")
    au.add_argument("--out", help="also write the status snapshot to this file")
    au.add_argument("--wait", type=float, default=10, help="minutes to wait for a run already going")
    au.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    au.set_defaults(func=cmd_auto)

    sn = sub.add_parser("snapshot", help="status summary for Jarvis, from saved data (fast)")
    sn.add_argument("--out", help="also write a copy to this file")
    sn.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sn.set_defaults(func=cmd_snapshot)

    sc = sub.add_parser("schedule", help="automatic hourly forecasts and weekly backtests (Windows)")
    sc.add_argument("action", choices=["install", "remove", "status"])
    sc.add_argument("--minute", type=int, default=7, help="minute past each hour to run (default 7)")
    sc.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sc.set_defaults(func=cmd_schedule)

    gp = sub.add_parser("gpu", help="check PyTorch can use the graphics card")
    gp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    gp.set_defaults(func=cmd_gpu)

    ls = sub.add_parser("list", help="show stored symbols")
    ls.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    ls.set_defaults(func=cmd_list)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except SymbolNotFound as e:
        return _fail(args, 2, str(e))
    except CoinbaseError as e:
        return _fail(args, 3, str(e))
    except (ValueError, OSError) as e:
        return _fail(args, 1, str(e))


def _fail(args, code: int, msg: str) -> int:
    if args.json:
        print(json.dumps({"ok": False, "error": msg, "code": code}))
    else:
        print(f"Error: {msg}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
