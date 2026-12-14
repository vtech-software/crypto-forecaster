# V-tech Crypto Forecaster

AI crypto price forecasting with time-series and deep learning models.
Free desktop app. © 2026 V-tech Software LLC. Licensed under the MIT License.

## Folder layout

```
C:\temp\crypto-forecaster\
├── Source-Code\
│   ├── engine\          Python engine: data, features, models, backtests
│   │   ├── vtcf\        the engine package
│   │   └── tests\       automated tests (no internet needed)
│   └── app\             Rust + egui desktop app (see app\README.md)
├── data\
│   └── forecaster.db    SQLite database (created on first run, not in git)
└── reports\             HTML backtest reports
```

## Status

| Phase | What | Status |
| --- | --- | --- |
| 1 | Data layer: Coinbase candles, SQLite, quality checks | Done |
| 2 | Backtest harness and baselines | Done |
| 3 | Deep learning models (GPU) | Done |
| 4 | Evaluation report: significance tests, verdict, HTML report | Done |
| 5 | egui desktop app | Done |
| 6 | Any-symbol support, daily candles, longer horizons | Mostly done (any Coinbase symbol, 1h/1d) |
| 7 | Live track record, paper account, automatic runs | Done |
| 8 | Packaging and branding | Next |

## Phase 1: getting the data

Phase 1 uses only the Python standard library, so there is nothing to
install beyond Python 3.11 or newer. Run these from the `engine` folder:

```
cd C:\temp\crypto-forecaster\Source-Code\engine

python -m vtcf --version
python -m vtcf fetch BTC          first run downloads all hourly history (a few minutes)
python -m vtcf fetch BTC          later runs only fetch the new candles
python -m vtcf check BTC          gaps, bad prices, how far behind
python -m vtcf list               everything stored
python -m unittest -v             run the tests
```

Options:

- `--interval 1d` for daily candles (also `1m 5m 15m 6h`; default `1h`)
- `--since 2020-01-01` to download only from a date onward
- `--backfill` to extend stored history further back later
- `--json` for machine-readable output (the Rust app will use this)
- Any Coinbase pair works: `ETH`, `SOL`, or a full pair like `ETH-USDC`
  (a bare symbol means the USD pair)

Notes:

- Data comes from Coinbase's public market data. No account or API key.
- The candle still forming is never stored, so every stored candle is final.
- Hourly and daily candles are stored side by side; each row records its size.
- Small gaps in old data are normal (exchange outages, quiet hours in 2015-16).
  `check` reports them; later phases will handle them during training.

Exit codes: 0 ok, 1 error, 2 unknown symbol, 3 network problem.

## Phase 2: backtests and baseline models

Install the packages once, from the `engine` folder:

```
python -m pip install -r requirements.txt
```

Then:

```
python -m vtcf backtest BTC --models naive,drift,arima,lgbm    baselines only, about 2 minutes
python -m vtcf results BTC        verdict and report for the latest backtest
```

How the test works:

- Training uses data from 2016-01-01 (`--train-start`); earlier BTC hours are
  mostly no-trade fillers.
- The last 730 days (`--test-days`) are the test period, split into 90-day
  folds (`--retrain-days`). Before each fold every model is retrained only on
  data that ended before the fold, with a gap of h candles so no training
  target can see into the fold.
- Each model forecasts the log return h candles ahead (`--horizons 1,4,24`).
- `vs naive %` is the share of the naive forecast's squared error that a model
  removes. Above 0 = better than "the price stays the same".
- `Direction %` is how often the sign was right; `IC` is the rank correlation
  between forecast and outcome.
- Net return trades long or flat: buy or hold only when the forecast return is
  bigger than the round-trip cost. Default cost per buy or sell is 0.60% fee
  (Coinbase Advanced entry tier, taker) plus 0.02% slippage
  (`--fee-pct`, `--slippage-pct`).
- Every forecast is saved in the `predictions` table, with the run's settings
  in `backtest_runs` and the scores in `backtest_results`.

## Phase 3: deep learning models

Install PyTorch with CUDA once (a large download, about 3 GB), then check it
sees the graphics card:

```
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m vtcf gpu
```

If `gpu` says no CUDA GPU, update the NVIDIA driver and try again.

```
python -m vtcf backtest BTC                   all 7 models: baselines + LSTM, TCN, PatchTST
python -m vtcf backtest BTC --models lstm,tcn,patchtst
python -m vtcf backtest BTC --epochs 30       let the deep models train longer
```

- Each deep model reads the last 168 candles (one week of hourly data) of 12
  inputs: return, high-low range, 24-hour return and volatility, 1-week
  volatility, distance from the 1-week average, volume level, no-trade flag,
  and the hour and weekday.
- One network forecasts all horizons at once, so it is trained once per fold.
- Training stops early when the last 10% of the training data (held out,
  in time order) stops improving, and keeps the best version.
- The gap between training and test is the longest horizon, so no training
  target can see into the test period.
- `--device cpu` forces the CPU; expect hours instead of minutes.

## Phase 4: is the edge real?

Every backtest now ends with a verdict and writes an HTML report to
`C:\temp\crypto-forecaster\reports`. For an earlier backtest:

```
python -m vtcf results BTC --open            latest backtest, opens the report
python -m vtcf results BTC --run 2 --open    a chosen backtest number
```

- `p adj` is the Diebold-Mariano test of whether a model's forecast errors are
  smaller than the naive forecast's, using Newey-West variances (neighbouring
  forecasts overlap and volatility clusters), corrected with Holm's method
  because several models are tested at once.
- A model counts as a **real edge** (marked `*`) only when it removes error
  versus naive and `p adj` is below 0.05.
- The verdict picks, for each horizon, the best model with a real edge, or
  `naive` when there is none. The choice is saved in the `model_selection`
  table for the app to use.
- The report shows, per horizon, the leaderboard, a chart of cumulative error
  saved versus naive (a real edge climbs steadily above 0), and the net return
  of trading each model's signal against buy and hold.

## Forecasting volatility, and daily candles

Direction (up or down) has shown no real edge for BTC. How big the moves will
be - volatility - is predictable, so the engine can forecast either:

```
python -m vtcf backtest BTC --target volatility        how big the moves will be
python -m vtcf results BTC --target volatility --open
```

- The volatility target is the log of the summed squared returns over the
  next h candles. The naive forecast is "volatility stays where it is" (the
  same sum over the last h candles).
- Extra model: HAR-RV, the standard volatility model, which blends recent
  volatility over the last candle, day and week (day, week and month for daily
  candles). ARIMA forecasts returns only.
- The trading test is volatility targeting: hold min(1, last year's average
  volatility / forecast volatility) of the coin, rebalancing when that share
  moves by more than 0.25. It holds less before forecast turbulence; it can cut
  drawdowns but cannot profit from a falling market, because it never sells short.

Daily candles work the same way, with horizons of 1, 3 and 7 days:

```
python -m vtcf fetch BTC --interval 1d
python -m vtcf backtest BTC --interval 1d
python -m vtcf backtest BTC --interval 1d --target volatility
```

With about 4,000 daily candles instead of 96,000 hourly ones, the models have
much less to learn from; expect the deep models and LightGBM to overfit more.

## Phase 5: the desktop app

```
cd C:\temp\crypto-forecaster\Source-Code\app
cargo build --release
target\release\VtechCryptoForecaster.exe
```

The app leads with the expected move size, shows direction only where a
backtest proved an edge, and can run backtests and open their reports. See
`app\README.md`. The same live forecast is available on the command line:

```
python -m vtcf forecast BTC
python -m vtcf forecast ETH --interval 1d
```

## Phase 7: live track record and automatic runs

Every `forecast` (and every Analyze in the app) is saved in `live_forecasts`
and scored once its horizon has passed, so the backtest's edge can be checked
on forecasts made in real time.

```
python -m vtcf track BTC              live scorecard and paper account
python -m vtcf watch add ETH          coins the automatic runs keep up to date
python -m vtcf watch list
python -m vtcf schedule install       turn on automatic runs (Windows)
python -m vtcf schedule status
python -m vtcf schedule remove
```

- **Scorecard**: for each horizon, how many forecasts were scored, the error
  removed versus the naive forecast live (and in the backtest), and how often
  the move stayed inside the forecast range.
- **Forecast range**: the models forecast the average log of the variance,
  which understates the size of moves, so the range is corrected with the
  chosen model's backtest errors (or the coin's history without a backtest).
  In the BTC hourly backtest about 3 in 4 moves stayed inside the corrected
  range at every horizon.
- **Paper account**: a pretend $10,000 that holds min(1, last year's
  volatility / forecast volatility) of the coin at each forecast, rebalancing
  when that share moves by more than 25 points, paying 0.62% per change
  (`--fee-pct`, `--slippage-pct` on `forecast`), against buy and hold.
- **Automatic runs**: two Windows scheduled tasks in the folder
  "V-tech Crypto Forecaster": every hour at :07 they update and forecast the
  watched coins (BTC hourly if none), and every Sunday at 03:17 they re-run
  the volatility backtests so the chosen models stay current. They run while
  you are signed in, with no console window, and log to `data\auto.log`.
  Every forecast also retrains its model on all history up to that hour.

## Status snapshot for Jarvis

Every automatic run now ends by writing a short summary of the watched coins to
`data\status\crypto-forecaster.json`, so the Jarvis assistant can read it and give a spoken rundown.

```
pythonw run_auto.py --out C:\vtech-software\shared\status\crypto-forecaster.json
                                   update now (what Jarvis runs), and also write a copy there
python -m vtcf snapshot            just rewrite the summary from saved data (fast, no internet)
python -m vtcf snapshot --out C:\vtech-software\shared\status\crypto-forecaster.json
```

- Runs never overlap. A lock file (`data\auto.lock`) stops a run started by Jarvis from colliding
  with the hourly task; the second one waits (up to 10 minutes, `--wait N`) and then uses the
  first one's results. A lock older than 30 minutes, left by a crash, is cleared automatically.
- If the latest candle was already analysed, nothing is retrained, so an extra run is quick.
- `run_auto.py` exit codes: 0 ok, 1 a coin failed, 4 another run was still busy.
- For each coin the summary has the price and its 24-hour change, the expected move size for each
  horizon (with the price range and the Calm/Normal/Turbulent gauge), direction calls only where a
  backtest proved an edge, the live track record (how often the real move stayed inside the
  forecast range, over the last 7 days and overall) and the paper account.
- The file is replaced in one step, so a reader never sees half of it.
