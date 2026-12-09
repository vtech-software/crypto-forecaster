//! Runs the Python engine (`python -m vtcf ... --json`) in the background.
//!
//! (c) 2026 V-tech Software LLC. All rights reserved.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::Sender;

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

/// Look upwards from the program for `engine/vtcf`, else use the usual folder.
pub fn find_engine_dir() -> String {
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(Path::to_path_buf);
        while let Some(d) = dir {
            for cand in [d.join("engine"), d.join("Source-Code").join("engine")] {
                if cand.join("vtcf").join("__main__.py").exists() {
                    return cand.to_string_lossy().into_owned();
                }
            }
            dir = d.parent().map(Path::to_path_buf);
        }
    }
    r"C:\temp\crypto-forecaster\Source-Code\engine".into()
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
    Done(Result<String, String>),
}

pub struct Request {
    pub symbol: String,
    pub interval: String,
}

/// Run one engine command; stream its progress (stderr) and return its JSON (stdout).
fn run(settings: &Settings, args: &[&str], tx: &Sender<Msg>) -> Result<serde_json::Value, String> {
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
    let tail = err_thread.join().unwrap_or_default();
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

fn send_verdict(settings: &Settings, req: &Request, target: &str, tx: &Sender<Msg>) -> Result<(), String> {
    let v = run(settings, &["results", &req.symbol, "--interval", &req.interval, "--target", target], tx)?;
    let verdict = if v.get("run_id").map_or(true, |x| x.is_null()) {
        Verdict::default()
    } else {
        Verdict::from_json(&v)
    };
    let _ = tx.send(Msg::Verdict { target: target.into(), verdict });
    Ok(())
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

/// Add or remove a coin from the watchlist the automatic runs use.
pub fn set_watch(settings: Settings, req: Request, on: bool, tx: Sender<Msg>) {
    let action = if on { "add" } else { "remove" };
    let r = send_watchlist(&settings, &["watch", action, &req.symbol, "--interval", &req.interval], &tx)
        .map(|_| if on { format!("{} {} added to the automatic runs", req.symbol, req.interval) }
                 else { format!("{} {} removed from the automatic runs", req.symbol, req.interval) });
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

/// Update the data, forecast from the latest candle, and load the backtest verdicts.
pub fn analyze(settings: Settings, req: Request, tx: Sender<Msg>) {
    let result = (|| {
        step(&tx, "Downloading candles", 0.0, 0.3);
        let _ = tx.send(Msg::Progress(format!("Downloading new {} candles for {}...", req.interval, req.symbol)));
        let mut note = String::new();
        if let Err(e) = run(&settings, &["fetch", &req.symbol, "--interval", &req.interval], &tx) {
            // an unknown symbol stops here; a network problem falls back to the stored candles
            if e.contains("no trading pair") {
                return Err(e);
            }
            note = " (could not reach Coinbase - using stored candles)".into();
            let _ = tx.send(Msg::Progress(format!("Could not update candles: {e}")));
        }
        let _ = tx.send(Msg::Progress("Training and forecasting...".into()));
        step(&tx, "Training and forecasting", 0.3, 0.9);
        let v = run(&settings, &["forecast", &req.symbol, "--interval", &req.interval, "--device",
                                 &settings.device], &tx)?;
        let fc: Forecast = serde_json::from_value(v).map_err(|e| format!("Unexpected forecast: {e}"))?;
        let _ = tx.send(Msg::Forecast(Box::new(fc)));
        step(&tx, "Loading backtest verdicts", 0.9, 0.96);
        send_verdict(&settings, &req, "volatility", &tx)?;
        send_verdict(&settings, &req, "return", &tx)?;
        step(&tx, "Loading the track record", 0.96, 1.0);
        send_track(&settings, &req, &tx)?;
        let _ = send_watchlist(&settings, &["watch", "list"], &tx);
        let _ = send_schedule(&settings, "status", &tx);
        Ok(format!("Forecast updated{note}"))
    })();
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
        step(&tx, "Backtesting", 0.05, 0.97);
        run(&settings, &["backtest", &req.symbol, "--interval", &req.interval, "--target", &target,
                         "--device", &settings.device], &tx)?;
        step(&tx, "Loading the verdict", 0.97, 1.0);
        send_verdict(&settings, &req, &target, &tx)?;
        Ok(format!("{target} backtest finished; press Analyze to use its chosen models"))
    })();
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
