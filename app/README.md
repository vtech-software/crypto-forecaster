# V-tech Crypto Forecaster - desktop app

Rust + egui front end. It runs the Python engine (`python -m vtcf ... --json`)
in the background, with no console windows, and shows the results.

(c) 2026 V-tech Software LLC. Licensed under the MIT License.

## Build

From this `app` folder:

```
cargo build --release
```

The program is `target\release\VtechCryptoForecaster.exe`. It finds the engine
by looking upward for `engine\vtcf`, so it works from where it is built; if you
move it, set the engine folder in Settings.

The V-tech Software logo lives in `assets`: `app.ico` is embedded into the .exe
by `build.rs` (Explorer, shortcuts, pinned taskbar), `app_icon.png` is the
window and taskbar icon, `logo.png` is shown in the About box and `mark.png`
(V + arrow only) in the toolbar. They come from the V-tech `brand` folder.

## Use

- Type up to four Coinbase symbols (BTC, ETH, XRP, XLM ... or a full pair
  like ETH-USDC) in the boxes at the top, pick hourly or daily candles, and
  press **Analyze all**. The line under the boxes says, for each coin, what is
  already done (greyed, ticked) and what will run, with the total time.
- **Analyze all** works through the coins one after the other, each doing
  only what it needs: an update, plus the move-size and direction backtests a
  coin has never had (about 10 minutes for a new coin). Turn the automatic
  backtests off in Settings ("First look at a coin").
- **Full analysis** re-runs both backtests for every coin in the boxes.
  **Cancel** stops the batch; whatever finished before it is kept.
- **Your coins** has two views (switch at the top of the box):
  - **Grid**: a card per coin with its price, gauge (the card border takes the
    gauge color), a 30-day mini chart with the orange forecast range stretched
    over the shaded zone on the right (labeled +1d, +7d...), the next-day move
    and the direction verdict. Click a card to open that coin in full below.
  - **Compare**: all coins on one chart in percent, each starting at 0% on the
    first shared day, with each coin's forecast range drawn ahead in its own
    color. Wider range = bigger expected swing. Hover to read every coin's
    change at that moment.
  Each coin keeps its color in both views (1st box blue, 2nd purple, 3rd teal,
  4th pink).
- **Watch** adds every coin in the boxes that is not watched yet to the
  automatic updates in one click.
- Press **Analyze** later for a quick update only. It downloads new
  candles, trains the chosen models on all history and forecasts from the
  latest candle. The first run for a coin downloads its full history.
- **Expected move size**: the typical size of the move over each horizon,
  either way, the price range that puts you in, and a gauge of how busy that
  is compared with the past year (Calm, Normal, Turbulent, Extreme).
- **Direction**: shown only for horizons where a direction backtest found a
  model that beat "the price stays the same" with the significance test.
- **Backtests**: run a move-size or direction backtest for the coin (several
  minutes; uses the GPU for the deep models), see the verdict, and open the
  full HTML report. Analyze then uses the model each backtest chose.
- **Live track record**: every Analyze is saved and scored once its time is
  up: error removed versus naive live and in the backtest, how often moves
  stayed inside the range, and a paper account (pretend $10,000 following the
  move-size forecasts) against buy and hold.
- **Watch this coin / automatic updates**: add the coin to the watchlist and
  turn on the Windows scheduled tasks that forecast watched coins every hour
  and re-run their backtests every Sunday.
- **Picks up where you left off**: every Analyze is saved in full. When the
  app opens it shows your last coin's saved analysis straight away. Analyze
  reuses the saved result when no new candle has arrived and no backtest has
  chosen a new model since; otherwise it downloads only the new candles and
  updates.
- **History**: every saved analysis (View shows it exactly as it was) and
  every backtest (Open report), filterable by coin.
- If Coinbase cannot be reached, Analyze carries on with the stored candles
  and says so.
- Start it with a coin to analyze straight away, e.g. a desktop shortcut to
  `VtechCryptoForecaster.exe ETH` or `VtechCryptoForecaster.exe BTC 1d`.

## Settings

- **Python command**: `python` by default, or the full path to `python.exe`.
- **Engine folder**: the `Source-Code\engine` folder.
- **Deep models train on**: GPU if available, GPU only, or CPU.
- **Check engine** confirms Python, the engine and the GPU are found.

Settings, the last coin and light/dark mode are remembered between runs.
