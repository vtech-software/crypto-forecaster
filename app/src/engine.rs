//! Runs the Python engine (`python -m vtcf ... --json`) in the background.
//!
//! (c) 2026 V-tech Software LLC. Licensed under the MIT License.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::Sender;

/// Set by the Cancel button: the running engine command is stopped and the job ends.
static CANCEL: AtomicBool = AtomicBool::new(false);
/// Process id of the engine command running now (0 = none).
static CURRENT_PID: AtomicU32 = AtomicU32::new(0);
const CANCELLED: &str = "Cancelled";

/// Stop the job: kill the running engine command and skip the remaining steps.
pub fn cancel() {
    CANCEL.store(true, Ordering::SeqCst);
    let pid = CURRENT_PID.load(Ordering::SeqCst);
    if pid != 0 {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"])
                .creation_flags(0x0800_0000).status();
        }
        #[cfg(not(windows))]
        {
            let _ = Command::new("kill").arg(pid.to_string()).status();
        }
    }
}

/// Called when a job starts.
pub fn reset_cancel() {
    CANCEL.store(false, Ordering::SeqCst);
}

fn check_cancel() -> Result<(), String> {
    if CANCEL.load(Ordering::SeqCst) { Err(CANCELLED.into()) } else { Ok(()) }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Settings {
    /// The Python command, e.g. `python` or a full path to python.exe
    pub python: String,
    /// The engine folder (the one that holds the `vtcf` package)
    pub engine_dir: String,
    /// Where deep models train: auto, cuda or cpu
    pub device: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self { python: "python".into(), engine_dir: find_engine_dir(), device: "auto".into() }
    }
}

/// The engine in the same project as this program: looks upwards from the .exe for `engine/vtcf`.
pub fn engine_near_exe() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let mut dir = exe.parent().map(Path::to_path_buf);
    while let Some(d) = dir {
        for cand in [d.join("engine"), d.join("Source-Code").join("engine")] {
            if cand.join("vtcf").join("__main__.py").exists() {
                return Some(cand.to_string_lossy().into_owned());
            }
        }
        dir = d.parent().map(Path::to_path_buf);
    }
    None
}

/// The engine next to the program, else the usual folder.
pub fn find_engine_dir() -> String {
    engine_near_exe().unwrap_or_else(|| r"C:\vtech-software\apps\crypto-forecaster\Source-Code\engine".into())
}

// ------------------------------------------------------------------ results

#[derive(Clone, Debug, Default, Deserialize)]
pub struct VolForecast {
    pub horizon: u32,
    pub hours: f64,
    pub model: String,
    pub model_proven: bool,
    pub move_pct: f64,
    pub low: f64,
    pub high: f64,
    pub recent_move_pct: f64,
    pub percentile_1y: Option<f64>,
    pub gauge: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct DirForecast {
    pub horizon: u32,
    pub model: Option<String>,
    pub dm_p: Option<f64>,
    pub expected_return_pct: Option<f64>,
    pub call: Option<String>,
    pub note: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Plain {
    pub headline: String,
    pub gauge: String,
    pub paragraphs: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct NextStep {
    pub title: String,
    pub why: String,
    pub action: String,
    pub button: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Forecast {
    pub symbol: String,
    pub interval: String,
    pub last_candle: String,
    pub last_close: f64,
    pub volatility: Vec<VolForecast>,
    pub direction: Vec<DirForecast>,
    pub history: Vec<(i64, f64)>,
    #[serde(default)]
    pub plain: Option<Plain>,
    #[serde(default)]
    pub made_utc: Option<String>,
    #[serde(default)]
    pub from_saved: bool,
    #[serde(default)]
    pub next_steps: Vec<NextStep>,
}

#[derive(Clone, Debug, Default)]
pub struct Verdict {
    pub run_id: Option<i64>,
    pub headline: String,
    pub lines: Vec<String>,
    pub any_edge: bool,
    pub created: String,
    pub report_path: Option<String>,
    pub plain: Vec<String>,
}

impl Verdict {
    fn from_json(v: &serde_json::Value) -> Self {
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
        let mut lines = Vec::new();
        if let Some(sel) = v.get("selection").and_then(|x| x.as_object()) {
            let mut keys: Vec<_> = sel.keys().cloned().collect();
            keys.sort_by_key(|k| k.parse::<i64>().unwrap_or(0));
            for k in keys {
                if let Some(t) = sel[&k].get("text").and_then(|x| x.as_str()) {
                    lines.push(t.to_string());
                }
            }
        }
        Self {
            run_id: v.get("run_id").and_then(|x| x.as_i64()),
            headline: s("headline"),
            lines,
            any_edge: v.get("any_edge").and_then(|x| x.as_bool()).unwrap_or(false),
            created: s("created_utc"),
            report_path: v.get("report_path").and_then(|x| x.as_str()).map(String::from),
            plain: v.get("plain").and_then(|x| x.as_array()).map(|a| a.iter()
                .filter_map(|p| p.as_str().map(String::from)).collect()).unwrap_or_default(),
        }
    }
}

// ------------------------------------------------------------------ jobs

pub enum Msg {
    Progress(String),
    /// A new step of the job: its label and its share of the whole job (start..end, 0-1)
    Step { label: String, start: f32, end: f32 },
    /// How far the current step is (0-1), with what it is doing
    StepProgress(f32, String),
    Forecast(Box<Forecast>),
    Verdict { target: String, verdict: Verdict },
    Track(serde_json::Value),
    Watchlist(Vec<(String, String)>),
    Schedule(serde_json::Value),
    History(serde_json::Value),
    /// The coin a batch is on, and its share of the whole batch (start..end, 0-1)
    Coin { label: String, start: f32, end: f32 },
    /// Several coins at a glance (from `overview`)
    Overview(serde_json::Value),
    Done(Result<String, String>),
}

pub struct Request {
    pub symbol: String,
    pub interval: String,
}

/// Run one engine command; stream its progress (stderr) and return its JSON (stdout).
fn run(settings: &Settings, args: &[&str], tx: &Sender<Msg>) -> Result<serde_json::Value, String> {
    check_cancel()?;
    let mut cmd = Command::new(&settings.python);
    // -X faulthandler: if Python itself crashes, it still prints where it was
    cmd.arg("-X").arg("faulthandler").arg("-m").arg("vtcf").arg("--json").args(args)
        .current_dir(&settings.engine_dir)
        .env("PYTHONIOENCODING", "utf-8")
        .env("VTCF_PROGRESS", "1")
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console window pops up
    }
    let mut child = cmd.spawn().map_err(|e| {
        format!("Could not start '{}': {e}. Check the Python command in Settings.", settings.python)
    })?;
    CURRENT_PID.store(child.id(), Ordering::SeqCst);
    let stderr = child.stderr.take().expect("stderr piped");
    let tx2 = tx.clone();
    let err_thread = std::thread::spawn(move || {
        let mut tail: Vec<String> = Vec::new();
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let line = line.trim_end().to_string();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("@@PROGRESS ") {
                let (f, text) = rest.split_once(' ').unwrap_or((rest, ""));
                if let Ok(f) = f.parse::<f32>() {
                    let _ = tx2.send(Msg::StepProgress(f, text.to_string()));
                }
                continue;
            }
            let _ = tx2.send(Msg::Progress(line.trim().to_string()));
            tail.push(line);
            if tail.len() > 15 {
                tail.remove(0);
            }
        }
        tail
    });
    let mut out = String::new();
    child.stdout.take().expect("stdout piped").read_to_string(&mut out).map_err(|e| e.to_string())?;
    let status = child.wait().map_err(|e| e.to_string())?;
    CURRENT_PID.store(0, Ordering::SeqCst);
    let tail = err_thread.join().unwrap_or_default();
    check_cancel()?;
    let json: Option<serde_json::Value> = out.lines().rev()
        .find(|l| l.trim_start().starts_with('{'))
        .and_then(|_| serde_json::from_str(out.trim()).ok());
    let code = status.code().unwrap_or(-1);
    let crashed = code < 0 || code as u32 >= 0xC000_0000;
    match (status.success(), json) {
        (true, Some(v)) => Ok(v),
        // the work finished and its answer arrived, then Python crashed while closing
        // (older engines: PyTorch's CUDA libraries unloading) - keep the answer
        (false, Some(v)) if crashed && v.get("ok") != Some(&serde_json::Value::Bool(false)) => {
            let _ = tx.send(Msg::Progress(format!(
                "Note: Python crashed while closing (code 0x{:08X}) after finishing; the result is complete.",
                code as u32)));
            Ok(v)
        }
        (_, Some(v)) if v.get("ok") == Some(&serde_json::Value::Bool(false)) => {
            Err(v.get("error").and_then(|e| e.as_str()).unwrap_or("Engine error").to_string())
        }
        (true, None) => Err("The engine gave no answer".into()),
        (false, _) => {
            let step = format!("'{}'", args.first().copied().unwrap_or("engine"));
            let what = if crashed {
                format!("Python crashed during the {step} step (code 0x{:08X}). This is a crash inside a \
                         library such as PyTorch or LightGBM, not an engine error.", code as u32)
            } else {
                format!("The engine stopped during the {step} step with exit code {code}.")
            };
            Err(if tail.is_empty() { what } else { format!("{what}\n{}", tail.join("\n")) })
        }
    }
}

/// Load a backtest verdict into the app; returns true when a backtest exists.
fn send_verdict(settings: &Settings, req: &Request, target: &str, tx: &Sender<Msg>) -> Result<bool, String> {
    let v = run(settings, &["results", &req.symbol, "--interval", &req.interval, "--target", target], tx)?;
    let exists = !v.get("run_id").map_or(true, |x| x.is_null());
    let verdict = if exists { Verdict::from_json(&v) } else { Verdict::default() };
    let _ = tx.send(Msg::Verdict { target: target.into(), verdict });
    Ok(exists)
}

fn send_track(settings: &Settings, req: &Request, tx: &Sender<Msg>) -> Result<(), String> {
    let v = run(settings, &["track", &req.symbol, "--interval", &req.interval], tx)?;
    let _ = tx.send(Msg::Track(v));
    Ok(())
}

fn send_watchlist(settings: &Settings, args: &[&str], tx: &Sender<Msg>) -> Result<(), String> {
    let v = run(settings, args, tx)?;
    let list = v.get("watchlist").and_then(|w| w.as_array()).map(|a| a.iter().filter_map(|r| {
        Some((r.get(0)?.as_str()?.to_string(), r.get(1)?.as_str()?.to_string()))
    }).collect()).unwrap_or_default();
    let _ = tx.send(Msg::Watchlist(list));
    Ok(())
}

fn send_schedule(settings: &Settings, action: &str, tx: &Sender<Msg>) -> Result<(), String> {
    let v = run(settings, &["schedule", action], tx)?;
    let _ = tx.send(Msg::Schedule(v));
    Ok(())
}

/// Add (or remove) several coins to the watchlist in one go.
pub fn set_watch_many(settings: Settings, coins: Vec<String>, interval: String, on: bool, tx: Sender<Msg>) {
    let action = if on { "add" } else { "remove" };
    let r = (|| {
        for c in &coins {
            send_watchlist(&settings, &["watch", action, c, "--interval", &interval], &tx)?;
        }
        let list = coins.join(", ");
        Ok(if on { format!("Now watching {list} ({interval}): the automatic updates will keep them current") }
           else { format!("Stopped watching {list} ({interval})") })
    })();
    let _ = tx.send(Msg::Done(r));
}

/// Turn the Windows scheduled tasks on or off.
pub fn set_schedule(settings: Settings, on: bool, tx: Sender<Msg>) {
    let r = send_schedule(&settings, if on { "install" } else { "remove" }, &tx)
        .map(|_| if on { "Automatic updates on: hourly forecasts and a weekly backtest".to_string() }
                 else { "Automatic updates off".to_string() });
    let _ = tx.send(Msg::Done(r));
}

fn step(tx: &Sender<Msg>, label: &str, start: f32, end: f32) {
    let _ = tx.send(Msg::Step { label: label.to_string(), start, end });
}

/// Which backtests Analyze runs along the way.
#[derive(Clone, Copy, PartialEq)]
pub enum Backtests {
    /// none: a plain Analyze
    Skip,
    /// only the ones this coin has never had (a first look at a new coin)
    Missing,
    /// re-run both (Full analysis)
    All,
}

fn forecast_now(settings: &Settings, req: &Request, tx: &Sender<Msg>) -> Result<(), String> {
    let v = run(settings, &["forecast", &req.symbol, "--interval", &req.interval, "--device", &settings.device], tx)?;
    let fc: Forecast = serde_json::from_value(v).map_err(|e| format!("Unexpected forecast: {e}"))?;
    let _ = tx.send(Msg::Forecast(Box::new(fc)));
    Ok(())
}

/// Update the data and forecast from the latest candle; for a coin that has
/// never been backtested (or for Full analysis) also run the move-size and
/// direction backtests, then forecast again with the models they chose.
pub fn analyze(settings: Settings, req: Request, backtests: Backtests, tx: Sender<Msg>) {
    let result = analyze_one(&settings, &req, backtests, &tx);
    let result = match result {
        Err(e) if e == CANCELLED => Err("Cancelled. Anything that finished before Cancel is kept.".into()),
        r => r,
    };
    let _ = tx.send(Msg::Done(result));
}

/// The steps of Analyze for one coin; progress spans are shares of that coin's work.
fn analyze_one(settings: &Settings, req: &Request, backtests: Backtests, tx: &Sender<Msg>) -> Result<String, String> {
    let (settings, req, tx) = (settings.clone(), Request { symbol: req.symbol.clone(), interval: req.interval.clone() },
                               tx.clone());
    (|| {
        // what is there already decides the plan (and how the progress bar is shared out)
        step(&tx, "Checking what is already done", 0.0, 0.01);
        let have_vol = send_verdict(&settings, &req, "volatility", &tx)?;
        let have_dir = send_verdict(&settings, &req, "return", &tx)?;
        let run_vol = backtests == Backtests::All || (backtests == Backtests::Missing && !have_vol);
        let run_dir = backtests == Backtests::All || (backtests == Backtests::Missing && !have_dir);
        let new_coin = !have_vol && !have_dir;

        // share of the bar per step, roughly by how long each takes
        let mut plan: Vec<(&str, f32)> = vec![("download", if new_coin { 3.0 } else { 0.5 }), ("forecast", 1.0)];
        if run_vol { plan.push(("vol", 8.0)); }
        if run_dir { plan.push(("dir", 8.0)); }
        if run_vol || run_dir { plan.push(("refresh", 1.0)); }
        plan.push(("finish", 0.3));
        let total: f32 = plan.iter().map(|p| p.1).sum();
        let mut at = 0.01_f32;
        let mut span = |name: &str| {
            let w = plan.iter().find(|p| p.0 == name).map_or(0.0, |p| p.1) / total * 0.99;
            let s = (at, at + w);
            at += w;
            s
        };
        let steps_n = 2 + run_vol as usize + run_dir as usize + (run_vol || run_dir) as usize;
        let mut k = 0;
        let mut label = |text: &str| { k += 1; format!("Step {k} of {steps_n}: {text}") };

        let (a, b) = span("download");
        step(&tx, &label("downloading candles"), a, b);
        let _ = tx.send(Msg::Progress(format!("Downloading new {} candles for {}...", req.interval, req.symbol)));
        let mut note = String::new();
        if let Err(e) = run(&settings, &["fetch", &req.symbol, "--interval", &req.interval], &tx) {
            // an unknown symbol stops here; a network problem falls back to the stored candles
            if e.contains("no trading pair") || e == CANCELLED {
                return Err(e);
            }
            note = " (could not reach Coinbase - using stored candles)".into();
            let _ = tx.send(Msg::Progress(format!("Could not update candles: {e}")));
        }

        let (a, b) = span("forecast");
        step(&tx, &label("forecasting"), a, b);
        forecast_now(&settings, &req, &tx)?;

        let mut ran = Vec::new();
        for (target, wanted, key, what) in [("volatility", run_vol, "vol", "move-size backtest"),
                                            ("return", run_dir, "dir", "direction backtest")] {
            if !wanted {
                continue;
            }
            let (a, b) = span(key);
            step(&tx, &label(&format!("{what} (a few minutes)")), a, b);
            let _ = tx.send(Msg::Progress(format!("Running the {what} for {} {}...", req.symbol, req.interval)));
            run(&settings, &["backtest", &req.symbol, "--interval", &req.interval, "--target", target,
                             "--device", &settings.device], &tx)?;
            send_verdict(&settings, &req, target, &tx)?;
            ran.push(what);
        }
        if !ran.is_empty() {
            let (a, b) = span("refresh");
            step(&tx, &label("forecasting with the chosen models"), a, b);
            forecast_now(&settings, &req, &tx)?;
        }

        let (a, b) = span("finish");
        step(&tx, "Loading the track record", a, b);
        send_track(&settings, &req, &tx)?;
        let _ = send_watchlist(&settings, &["watch", "list"], &tx);
        let _ = send_schedule(&settings, "status", &tx);
        Ok(if ran.is_empty() {
            format!("Forecast updated{note}")
        } else {
            format!("Done: forecast, {} and an updated forecast with the chosen models{note}", ran.join(" and "))
        })
    })()
}

/// Rough minutes a coin needs, from its overview row - used to share out the batch's progress bar.
fn coin_weight(row: &serde_json::Value, backtests: Backtests) -> f32 {
    let candles = row.get("candles").and_then(|x| x.as_u64()).unwrap_or(0);
    let has = |t: &str| row.get("backtests").and_then(|b| b.get(t)).map_or(false, |v| !v.is_null());
    let n_bt = match backtests {
        Backtests::Skip => 0,
        Backtests::All => 2,
        Backtests::Missing => (!has("volatility")) as u32 + (!has("return")) as u32,
    };
    0.5 + if candles == 0 { 3.0 } else { 0.0 } + 4.0 * n_bt as f32
}

/// Several coins at a glance.
pub fn overview(settings: &Settings, coins: &[String], interval: &str, tx: &Sender<Msg>) -> Result<serde_json::Value, String> {
    let list = coins.join(",");
    let v = run(settings, &["overview", "--coins", &list, "--interval", interval], tx)?;
    let _ = tx.send(Msg::Overview(v.clone()));
    Ok(v)
}

/// Analyze up to four coins one after the other, each doing only what it needs.
pub fn analyze_many(settings: Settings, coins: Vec<String>, interval: String, backtests: Backtests, tx: Sender<Msg>) {
    let result = (|| {
        let ov = overview(&settings, &coins, &interval, &tx)?;
        let rows: Vec<serde_json::Value> = ov.get("coins").and_then(|c| c.as_array()).cloned().unwrap_or_default();
        let weights: Vec<f32> = coins.iter().enumerate()
            .map(|(i, _)| rows.get(i).map_or(1.0, |r| coin_weight(r, backtests))).collect();
        let total: f32 = weights.iter().sum::<f32>().max(0.001);
        let (mut at, mut done, mut failed) = (0.0_f32, Vec::new(), Vec::new());
        for (i, coin) in coins.iter().enumerate() {
            let w = weights[i] / total;
            let _ = tx.send(Msg::Coin { label: format!("Coin {} of {}: {coin}", i + 1, coins.len()),
                                        start: at, end: at + w });
            at += w;
            let req = Request { symbol: coin.clone(), interval: interval.clone() };
            match analyze_one(&settings, &req, backtests, &tx) {
                Ok(_) => done.push(coin.clone()),
                Err(e) if e == CANCELLED => return Err(e),
                Err(e) => {
                    let _ = tx.send(Msg::Progress(format!("{coin}: {e}")));
                    failed.push(format!("{coin} ({})", e.lines().next().unwrap_or("")));
                }
            }
        }
        let _ = overview(&settings, &coins, &interval, &tx);
        if failed.is_empty() {
            Ok(format!("All done: {}", done.join(", ")))
        } else if done.is_empty() {
            Err(format!("Nothing finished: {}", failed.join("; ")))
        } else {
            Ok(format!("Done: {}. Problems: {}", done.join(", "), failed.join("; ")))
        }
    })();
    let result = match result {
        Err(e) if e == CANCELLED => Err("Cancelled. Anything that finished before Cancel is kept.".into()),
        r => r,
    };
    let _ = tx.send(Msg::Done(result));
}

/// Show a saved analysis (the latest, or the one made from candle `at`) without downloading or training.
pub fn load_saved(settings: Settings, req: Request, at: Option<i64>, tx: Sender<Msg>) {
    let result = (|| {
        step(&tx, "Opening the saved analysis", 0.0, 0.4);
        let at_s = at.map(|t| t.to_string());
        let mut args = vec!["saved", req.symbol.as_str(), "--interval", req.interval.as_str()];
        if let Some(a) = &at_s {
            args.push("--at");
            args.push(a);
        }
        let v = run(&settings, &args, &tx)?;
        if v.get("found").and_then(|x| x.as_bool()) != Some(true) {
            return Ok(format!("No saved analysis for {} {} yet - press Analyze", req.symbol, req.interval));
        }
        let fc: Forecast = serde_json::from_value(v).map_err(|e| format!("Unexpected saved analysis: {e}"))?;
        let made = fc.made_utc.clone().unwrap_or_default();
        let _ = tx.send(Msg::Forecast(Box::new(fc)));
        step(&tx, "Loading backtest verdicts", 0.4, 0.8);
        send_verdict(&settings, &req, "volatility", &tx)?;
        send_verdict(&settings, &req, "return", &tx)?;
        step(&tx, "Loading the track record", 0.8, 1.0);
        send_track(&settings, &req, &tx)?;
        let _ = send_watchlist(&settings, &["watch", "list"], &tx);
        let _ = send_schedule(&settings, "status", &tx);
        Ok(format!("Showing the saved analysis from {} UTC - press Analyze to check for new candles",
                   made.replace('T', " ").trim_end_matches('Z')))
    })();
    let _ = tx.send(Msg::Done(result));
}

/// Several coins at a glance, quickly, beside any job (for the plan line and coin table).
pub fn overview_quick(settings: &Settings, coins: &[String], interval: &str) -> Option<serde_json::Value> {
    let list = coins.join(",");
    let mut cmd = Command::new(&settings.python);
    cmd.args(["-m", "vtcf", "--json", "overview", "--coins", &list, "--interval", interval])
        .current_dir(&settings.engine_dir)
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd.output().ok()?;
    serde_json::from_slice(&out.stdout).ok()
}

/// List past analyses and backtests.
pub fn history(settings: Settings, tx: Sender<Msg>) {
    let result = run(&settings, &["history"], &tx).map(|v| {
        let _ = tx.send(Msg::History(v));
        "History loaded".to_string()
    });
    let _ = tx.send(Msg::Done(result));
}

/// Run a walk-forward backtest, then reload its verdict.
pub fn backtest(settings: Settings, req: Request, target: String, tx: Sender<Msg>) {
    let result = (|| {
        let _ = tx.send(Msg::Progress(format!("Backtesting {} forecasts for {} {}...", target, req.symbol,
                                              req.interval)));
        step(&tx, "Downloading candles", 0.0, 0.05);
        run(&settings, &["fetch", &req.symbol, "--interval", &req.interval], &tx)?;
        step(&tx, "Backtesting", 0.05, 0.96);
        run(&settings, &["backtest", &req.symbol, "--interval", &req.interval, "--target", &target,
                         "--device", &settings.device], &tx)?;
        step(&tx, "Loading the verdict", 0.96, 0.97);
        send_verdict(&settings, &req, &target, &tx)?;
        step(&tx, "Forecasting with the chosen models", 0.97, 1.0);
        forecast_now(&settings, &req, &tx)?;
        Ok(format!("{target} backtest finished; the forecast now uses the models it chose"))
    })();
    let result = match result {
        Err(e) if e == CANCELLED => Err("Cancelled. Anything that finished before Cancel is kept.".into()),
        r => r,
    };
    let _ = tx.send(Msg::Done(result));
}

/// Check that Python and the engine can be found.
pub fn check(settings: Settings, tx: Sender<Msg>) {
    let result = run(&settings, &["gpu"], &tx).map(|v| {
        match (v.get("cuda_available").and_then(|x| x.as_bool()), v.get("gpu").and_then(|x| x.as_str())) {
            (Some(true), Some(gpu)) => format!("Engine OK - deep models will train on {gpu}"),
            _ => "Engine OK - no CUDA GPU found, deep models would train on the CPU".to_string(),
        }
    }).or_else(|e| {
        if e.contains("PyTorch is not installed") {
            Ok("Engine OK - PyTorch not installed, so deep models are off".to_string())
        } else {
            Err(e)
        }
    });
    let _ = tx.send(Msg::Done(result));
}

pub fn report_folder(settings: &Settings) -> PathBuf {
    Path::new(&settings.engine_dir).join("..").join("..").join("reports")
}
