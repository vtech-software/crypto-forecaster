"""HTML backtest report: verdict, leaderboards and charts in one file.

Opens in any browser; no internet needed.
(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

import html
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, dataset, metrics

REPORTS_DIR = config.PROJECT_ROOT / "reports"
COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#be185d"]
LABELS = {"naive": "Naive (no change)", "drift": "Drift", "arima": "ARIMA", "har": "HAR-RV", "lgbm": "LightGBM",
          "lstm": "LSTM", "tcn": "TCN", "patchtst": "PatchTST (lite)"}
# one fixed color per model, the same in every chart
COLOR_OF = {LABELS[k]: c for k, c in zip(["drift", "arima", "lgbm", "lstm", "tcn", "patchtst", "naive", "har"],
                                          ["#dc2626", "#2563eb", "#16a34a", "#9333ea", "#ea580c", "#0891b2",
                                           "#111827", "#a16207"])}


def _fmt(v, d=2, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "&ndash;"
    return f"{v:,.{d}f}{'%' if pct else ''}"


def _svg_lines(series: dict[str, pd.Series], title: str, y_label: str, zero_line=True) -> str:
    """Small dependency-free line chart. series: name -> Series indexed by time."""
    W, H, L, R, T, B = 900, 300, 70, 170, 30, 40
    allv = pd.concat(series.values())
    lo, hi = float(allv.min()), float(allv.max())
    if zero_line:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi == lo:
        hi = lo + 1
    t0 = min(s.index[0] for s in series.values()).value
    t1 = max(s.index[-1] for s in series.values()).value
    X = lambda t: L + (t - t0) / max(t1 - t0, 1) * (W - L - R)
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{html.escape(title)}">',
           f'<text x="{L}" y="18" class="ct">{html.escape(title)}</text>']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="grid"/>'
                   f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{v:,.1f}</text>')
    if zero_line:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" class="zero"/>')
    for k in range(5):
        t = t0 + (t1 - t0) * k / 4
        out.append(f'<text x="{X(t):.1f}" y="{H - 18}" class="tick" text-anchor="middle">'
                   f'{pd.Timestamp(int(t), tz="UTC"):%b %Y}</text>')
    out.append(f'<text x="14" y="{(T + H - B) / 2:.0f}" class="tick" transform="rotate(-90 14 '
               f'{(T + H - B) / 2:.0f})" text-anchor="middle">{html.escape(y_label)}</text>')
    labels = []
    for i, (name, s) in enumerate(series.items()):
        step = max(len(s) // 600, 1)
        s2 = s.iloc[::step]
        pts = " ".join(f"{X(t.value):.1f},{Y(v):.1f}" for t, v in s2.items())
        color = "#6b7280" if name == "Buy and hold" else COLOR_OF.get(name, COLORS[i % len(COLORS)])
        dash = ' stroke-dasharray="5 4"' if name == "Buy and hold" else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.6"{dash}/>')
        labels.append([Y(float(s.iloc[-1])) + 4, color, f"{name} {float(s.iloc[-1]):,.1f}"])
    labels.sort(key=lambda x: x[0])                      # keep end labels from overlapping
    for k in range(1, len(labels)):
        labels[k][0] = max(labels[k][0], labels[k - 1][0] + 14)
    shift = max(labels[-1][0] - (H - B + 4), 0) if labels else 0
    for y, color, text in labels:
        out.append(f'<text x="{W - R + 8}" y="{y - shift:.1f}" class="lbl" fill="{color}">'
                   f'{html.escape(text)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def build(conn: sqlite3.Connection, ev: dict) -> str:
    cfg = ev["config"]
    target = ev.get("target", "return")
    vol = target == "volatility"
    cost = (cfg.get("fee_pct", 0.6) + cfg.get("slippage_pct", 0.02)) / 100
    df = dataset.load(conn, ev["symbol"], ev["interval"], start=None)
    next_ret = df["ret"].shift(-1)
    preds = pd.read_sql_query("SELECT model, horizon, ts, pred, actual FROM predictions WHERE run_id=?",
                              conn, params=(ev["run_id"],))
    preds["time"] = pd.to_datetime(preds["ts"], unit="s", utc=True)

    css = """
    body{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#111}
    h1{font-size:22px;margin:0}h2{font-size:17px;margin:28px 0 8px}.sub{color:#555;margin:4px 0 16px}
    .verdict{padding:12px 16px;border-radius:8px;margin:12px 0;font-weight:600}
    .none{background:#fef3c7;border:1px solid #f59e0b}.edge{background:#dcfce7;border:1px solid #16a34a}
    table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:5px 8px;border-bottom:1px solid #e5e7eb;text-align:right}
    th:first-child,td:first-child{text-align:left}th{background:#f3f4f6}tr.win td{background:#f0fdf4;font-weight:600}
    .chart{width:100%;height:auto;margin:8px 0}.ct{font-size:13px;font-weight:600}.tick{font-size:11px;fill:#555}
    .lbl{font-size:11px}.grid{stroke:#e5e7eb}
    .plain{background:#eff6ff;border:1px solid #93c5fd;border-radius:8px;padding:4px 18px;margin:12px 0 18px}
    .plain h2{margin:10px 0 4px}.plain p{font-size:15px;line-height:1.55;margin:8px 0}
    details{margin:6px 0}summary{cursor:pointer;color:#374151}.zero{stroke:#9ca3af}ul{margin:4px 0}.foot{color:#666;font-size:12px;margin-top:28px}
    """
    verdict_cls = "edge" if ev["any_edge"] else "none"
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{ev['symbol']} {ev['interval']} "
             f"backtest #{ev['run_id']}</title><style>{css}</style></head><body>",
             f"<h1>{config.APP_NAME}: {ev['symbol']} {ev['interval']} {target} backtest #{ev['run_id']}</h1>",
             f"<p class='sub'>Run {ev['created_utc']} &middot; test period {cfg.get('test_days')} days &middot; "
             f"retrained every {cfg.get('retrain_days')} days &middot; cost {cost * 100:.2f}% per buy or sell</p>",
             f"<div class='verdict {verdict_cls}'>{html.escape(ev['headline'])}</div>"]
    plain_text = ev.get("plain") or []
    if plain_text:
        parts.append("<div class='plain'><h2>In plain English</h2>"
                     + "".join(f"<p>{html.escape(t)}</p>" for t in plain_text) + "</div>")
    parts.append("<details><summary>The verdict for each horizon</summary><ul>")
    parts += [f"<li>{html.escape(s['text'])}</li>" for s in ev["selection"].values()]
    parts.append("</ul></details><h2>The details</h2><p class='sub'>Everything below is the evidence behind "
                 "the summary above.</p>")

    for h, rows in ev["horizons"].items():
        rmse_head = "RMSE (log variance)" if vol else "RMSE %"
        parts.append(f"<h2>{h} candle(s) ahead</h2><table><tr><th>Model</th><th>{rmse_head}</th>"
                     "<th>Error removed vs naive</th><th>p (adjusted)</th><th>Direction</th><th>p (unadjusted)</th>"
                     "<th>IC</th><th>Net return</th><th>Sharpe</th><th>Max drawdown</th><th>Trades</th></tr>")
        for model, m in rows.items():
            cls = " class='win'" if m.get("real_edge") else ""
            parts.append(
                f"<tr{cls}><td>{LABELS.get(model, model)}</td><td>{_fmt(m['rmse_pct'], 3)}</td>"
                f"<td>{_fmt(m['r2_vs_naive_pct'], 3, True)}</td><td>{_fmt(m.get('dm_p_holm'), 3)}</td>"
                f"<td>{_fmt(m['direction_acc_pct'], 1, True)}</td><td>{_fmt(m.get('dir_p'), 3)}</td>"
                f"<td>{_fmt(m['ic'], 3)}</td><td>{_fmt(m['total_return_pct'], 1, True)}</td>"
                f"<td>{_fmt(m['sharpe'])}</td><td>{_fmt(m['max_drawdown_pct'], 1, True)}</td>"
                f"<td>{m['trades']:,}</td></tr>")
        parts.append("</table>")

        sub = preds[preds["horizon"] == h]
        adv, eq, idle = {}, {}, []
        naive = sub[sub["model"] == "naive"].set_index("time")
        for model, g in sub.groupby("model", sort=False):
            g = g.set_index("time").dropna(subset=["pred"])
            if model != "naive":
                nv = naive["pred"].reindex(g.index) if len(naive) else pd.Series(0.0, index=g.index)
                ok = g["actual"].notna() & nv.notna()
                d = ((nv[ok] - g["actual"][ok]) ** 2 - (g["pred"][ok] - g["actual"][ok]) ** 2)
                adv[LABELS.get(model, model)] = d.cumsum() * (1 if vol else 1e4)
            nr = next_ret.reindex(g.index).to_numpy()
            if vol:
                strat, _ = metrics.vol_target_returns(g["pred"].to_numpy(), nr, cost, int(h),
                                                      cfg.get("target_vol", 0.005))
            elif not (np.nan_to_num(g["pred"].to_numpy()) > 2 * cost).any():
                idle.append(LABELS.get(model, model))       # never confident enough to trade
                continue
            else:
                strat = metrics.strategy_returns(g["pred"].to_numpy(), nr, cost)
            eq[LABELS.get(model, model)] = pd.Series((np.exp(np.cumsum(strat)) - 1) * 100, index=g.index)
        if len(naive):
            nr = next_ret.reindex(naive.index).fillna(0.0).to_numpy()
            eq["Buy and hold"] = pd.Series((np.exp(np.cumsum(nr) + np.log1p(-cost)) - 1) * 100, index=naive.index)
        if adv:
            parts.append(_svg_lines(adv, f"Cumulative squared error saved vs naive, {h} candle(s) ahead "
                                         f"(above 0 = better than {ev.get('naive_words', 'no change')})",
                                    "error saved" if vol else "error saved (x10^-4)"))
        title = (f"Volatility targeting with each model's forecast, {h} candle(s) ahead (vs buy and hold)"
                 if vol else f"Net return trading each model's signal, {h} candle(s) ahead")
        parts.append(_svg_lines(eq, title, "return %"))
        if idle:
            parts.append(f"<p class='sub'>Never traded (forecast never beat the round-trip cost): "
                         f"{html.escape(', '.join(idle))}.</p>")

    parts.append(
        "<div class='foot'><p><b>How to read this.</b> 'Error removed vs naive' is the share of the naive "
        f"forecast's squared error that a model removes; above 0 is better than assuming "
        f"{html.escape(ev.get('naive_words', 'no change'))}." + (
            " Volatility forecasts are of the log of the summed squared returns over the horizon. The "
            "trading test holds min(1, last year's average volatility / forecast volatility) of the coin, rebalancing "
            "when that share moves by more than 0.25, so it holds less before forecast turbulence."
            if vol else "") + " 'p (adjusted)' is the Diebold-Mariano test, corrected with Holm's method for testing "
        f"several models at once: a model counts as a real edge only when it is below {ev['alpha']}. " + (
            "" if vol else
            "'Direction p' tests whether the hit rate is above 50%; it is not adjusted for testing several "
            "models, so a single value just under 0.05 is weak evidence. Net return trades long or flat, buying "
            "only when the forecast return is bigger than the round-trip cost.") + "</p>"
        f"<p>{html.escape(config.COPYRIGHT)} Research tool only, not financial advice.</p></div></body></html>")
    return "\n".join(parts)


def write(conn: sqlite3.Connection, ev: dict, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir) if out_dir else REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{ev['symbol']}_{ev['interval']}_run{ev['run_id']}.html"
    path.write_text(build(conn, ev), encoding="utf-8")
    return path
