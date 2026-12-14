"""Plain-English summaries of backtests and live forecasts.

Written for someone who does not want to read the tables: what the results
mean, and what the forecasts can and cannot be used for. The models have
shown they can forecast how big moves will be, not which way, so nothing
here ever says when to buy or sell.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.
"""
from __future__ import annotations

NAMES = {"naive": "the naive forecast", "drift": "Drift", "arima": "ARIMA", "har": "HAR-RV",
         "lgbm": "LightGBM", "lstm": "LSTM", "tcn": "TCN", "patchtst": "PatchTST"}
NOT_ADVICE = "This is a research tool, not financial advice."


def span(h: int, interval: str) -> str:
    """4 candles of 1h -> 'next 4 hours'; 24 of 1h -> 'next day'; 3 of 1d -> 'next 3 days'."""
    hours = h * (24 if interval == "1d" else 1)
    if hours % 24 == 0:
        d = hours // 24
        return "next day" if d == 1 else f"next {d} days"
    return "next hour" if hours == 1 else f"next {hours} hours"


def money(p: float) -> str:
    if p >= 1000:
        return f"{p:,.0f}"
    if p >= 1:
        return f"{p:,.2f}"
    return f"{p:.4f}"


def pct(x: float) -> str:
    """+12%, -0.4%, -52% - one decimal only for small numbers."""
    return f"{x:+.1f}%" if abs(x) < 10 else f"{x:+.0f}%"


def joined(items: list[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _coin(symbol: str) -> str:
    return symbol.split("-")[0]


# ------------------------------------------------------------------ backtests

def report_summary(ev: dict) -> list[str]:
    """A few short paragraphs explaining a backtest's results."""
    coin, iv, target = _coin(ev["symbol"]), ev["interval"], ev.get("target", "return")
    bh = ev.get("buy_and_hold") or {}
    bh_ret, bh_dd = bh.get("total_return_pct"), bh.get("max_drawdown_pct")
    days = ev.get("config", {}).get("test_days", 730)
    period = f"the last {days // 365} years" if days % 365 == 0 and days >= 730 else f"the last {days} days"
    out = []

    if target == "return":
        winners = {h: s for h, s in ev["selection"].items() if s["model"] != "naive"}
        if not winners:
            out.append(f"Bottom line: none of these models can tell whether {coin} will go up or down any "
                       f"better than a coin flip. Over {period} they guessed the direction right about half the "
                       f"time, which is what guessing gives you. Don't use them to decide when to buy or sell.")
        else:
            for h, s in sorted(winners.items()):
                m = ev["horizons"][h][s["model"]]
                out.append(f"{NAMES.get(s['model'], s['model'])} forecast {coin}'s direction over the "
                           f"{span(h, iv)} a little better than chance: right {m['direction_acc_pct']:.0f}% of "
                           f"the time, and the test says that is unlikely to be luck. Treat it as experimental: "
                           f"check the live track record for a few weeks before trusting it.")
        traded = [(k, m) for h in ev["horizons"].values() for k, m in h.items()
                  if k != "naive" and m.get("trades", 0) > 0]
        if bh_ret is not None:
            if traded:
                best = max(traded, key=lambda km: km[1]["total_return_pct"])
                out.append(f"Trading on the forecasts (buying only when a model expected a rise bigger than "
                           f"the fees) would at best have returned {pct(best[1]['total_return_pct'])}, against "
                           f"{pct(bh_ret)} for simply buying and holding {coin}. Any result better than buying "
                           f"and holding came from sitting in cash, not from good timing.")
            else:
                out.append(f"No model was ever confident enough to beat the trading fees, so none of them "
                           f"would have traded at all. Buying and holding returned {pct(bh_ret)}.")
    else:
        winners = {h: s for h, s in ev["selection"].items() if s["model"] != "naive"}
        if winners:
            best_h = max(winners, key=lambda h: ev["horizons"][h][winners[h]["model"]]["r2_vs_naive_pct"])
            s = winners[best_h]
            m = ev["horizons"][best_h][s["model"]]
            spans = joined(["the " + span(h, iv) for h in sorted(winners)])
            out.append(f"Bottom line: the models can tell when {coin} is likely to make big moves and when "
                       f"small ones, over {spans}, but not which way it will move. The best, "
                       f"{NAMES.get(s['model'], s['model'])}, cut the forecasting error by about "
                       f"{m['r2_vs_naive_pct']:.0f}% compared with simply assuming the coming moves will be as "
                       f"big as the recent ones.")
            out.append("What that is good for: knowing how much the price is likely to swing. When big swings "
                       "are forecast, people who trade usually hold less, buy or sell in smaller pieces, or set "
                       "wider stop-loss limits; when calm is forecast, the price is less likely to jump while an "
                       "order is being placed. It cannot tell you whether to buy or sell.")
            vt = ev["horizons"][best_h][s["model"]]
            if bh_ret is not None and bh_dd is not None:
                out.append(f"In the test, holding less {coin} whenever big moves were forecast gave "
                           f"{pct(vt['total_return_pct'])} with a worst drop of {vt['max_drawdown_pct']:.0f}%, "
                           f"against {pct(bh_ret)} and {bh_dd:.0f}% for buying and holding. It mainly softens "
                           f"the falls; it does not make money when the price is going down.")
        else:
            out.append(f"Bottom line: for {coin} {iv}, no model forecast the size of moves reliably better than "
                       f"assuming they will be as big as recent ones. Treat the move-size numbers as rough.")
    out.append(NOT_ADVICE)
    return out


# ------------------------------------------------------------------ right now

def now_summary(fc: dict) -> dict:
    """Headline and paragraphs for the live forecast."""
    coin, iv = _coin(fc["symbol"]), fc["interval"]
    vols = sorted(fc["volatility"], key=lambda v: v["horizon"])
    longest = vols[-1]
    gauge = longest.get("gauge") or "Normal"
    pct = longest.get("percentile_1y")
    when = span(longest["horizon"], iv)
    move = f"about {longest['move_pct']:.1f}% either way"
    rng = f"roughly {money(longest['low'])} to {money(longest['high'])}"

    if gauge == "Calm":
        headline = f"Calm: smaller moves than usual expected over the {when}."
        first = (f"{coin} is expected to move {move} over the {when} ({rng}), quieter than "
                 f"{100 - pct:.0f}% of the past year." if pct is not None else
                 f"{coin} is expected to move {move} over the {when} ({rng}).")
        second = ("Quiet spells are when a buy or sell order is least likely to be caught by a sudden swing. "
                  "Calm can end quickly, so check again before acting.")
    elif gauge == "Normal":
        headline = f"Normal: typical-sized moves expected over the {when}."
        first = f"{coin} is expected to move {move} over the {when} ({rng}), about usual for the past year."
        second = "Nothing unusual is forecast for the size of moves."
    else:
        word = "Very turbulent" if gauge == "Extreme" else "Turbulent"
        headline = f"{word}: bigger moves than usual expected over the {when}."
        busier = f", busier than {pct:.0f}% of the past year" if pct is not None else ""
        first = f"{coin} is expected to move {move} over the {when} ({rng}){busier}."
        second = ("Expect the price to swing. If you are planning to buy or sell, people usually handle times "
                  "like this by using smaller amounts, splitting an order into pieces, or setting wider "
                  "stop-loss limits so normal swings do not trigger them.")

    short = vols[0]
    if short is not longest and short.get("gauge") and short["gauge"] != gauge:
        second += (f" For the {span(short['horizon'], iv)} alone it looks {short['gauge'].lower()} "
                   f"(about {short['move_pct']:.1f}% either way).")

    called = [d for d in fc["direction"] if d.get("model")]
    if called:
        d = max(called, key=lambda x: x["horizon"])
        third = (f"Direction: a model that passed the direction backtest leans {d['call']} over the "
                 f"{span(d['horizon'], iv)} ({d['expected_return_pct']:+.2f}%). Its edge is small; treat it as "
                 f"a hint, not a signal.")
    else:
        third = ("Direction: nothing here says whether the price will go up or down. Backtests found no model "
                 "that beats a coin flip on direction, so this tool can tell you how bumpy the ride may be, "
                 "not which way it goes.")
    proven = all(v.get("model_proven") for v in vols)
    if not proven:
        third += " (The move-size model is the default; run a move-size backtest so the app can pick a proven one.)"
    return {"headline": headline, "gauge": gauge, "paragraphs": [first, second, third, NOT_ADVICE]}
