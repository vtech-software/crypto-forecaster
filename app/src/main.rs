//! V-tech Crypto Forecaster - desktop app.
//!
//! The window is a front end for the Python engine in ../engine: it runs
//! `python -m vtcf ... --json` in the background and shows the results.
//!
//! (c) 2026 V-tech Software LLC. Licensed under the MIT License.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod chart;
mod engine;

use eframe::egui::{self, Color32, RichText};
use engine::{DirForecast, Forecast, Msg, Request, Settings, Verdict, VolForecast};
use serde::{Deserialize, Serialize};
use std::sync::mpsc::{channel, Receiver};

const APP_NAME: &str = "V-tech Crypto Forecaster";
/// V-tech Software logo (from the brand folder): full logo for the window, taskbar and About box,
/// the V + arrow mark for the small toolbar spot where the lettering can't be read.
const APP_ICON_PNG: &[u8] = include_bytes!("../assets/app_icon.png");
const LOGO_PNG: &[u8] = include_bytes!("../assets/logo.png");
const MARK_PNG: &[u8] = include_bytes!("../assets/mark.png");
const VERSION: &str = env!("CARGO_PKG_VERSION");
const COPYRIGHT: &str = "\u{a9} 2026 V-tech Software LLC. Licensed under the MIT License.";
const WEBSITE: &str = "https://vtech-software.github.io";

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(APP_NAME)
            .with_icon(std::sync::Arc::new(
                eframe::icon_data::from_png_bytes(APP_ICON_PNG).unwrap_or_default()))
            .with_inner_size([1100.0, 820.0])
            .with_min_inner_size([760.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(APP_NAME, options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Saved {
    settings: Settings,
    symbol: String,
    interval: String,
    dark: bool,
    /// Analyze runs both backtests for a coin that has never had them
    auto_backtest: bool,
    /// up to four coins analyzed together
    coins: [String; 4],
    /// "Your coins" shows one percent chart instead of the 2x2 grid
    compare: bool,
}

impl Default for Saved {
    fn default() -> Self {
        Self { settings: Settings::default(), symbol: "BTC".into(), interval: "1h".into(), dark: true,
               auto_backtest: true, coins: ["BTC".into(), String::new(), String::new(), String::new()], compare: false }
    }
}

struct App {
    saved: Saved,
    forecast: Option<Forecast>,
    verdicts: [(String, Option<Verdict>); 2],
    rx: Option<Receiver<Msg>>,
    busy: Option<String>,
    status: String,
    status_is_error: bool,
    log: Vec<String>,
    show_settings: bool,
    show_about: bool,
    logo: Option<egui::TextureHandle>,
    mark: Option<egui::TextureHandle>,
    first_frame: bool,
    auto_analyze: bool,
    track: Option<serde_json::Value>,
    watchlist: Option<Vec<(String, String)>>,
    schedule: Option<serde_json::Value>,
    progress: Progress,
    show_history: bool,
    history: Option<serde_json::Value>,
    history_filter: String,
    /// what is already done for the coin in the Coin box, for the plan line
    coin_status: Option<serde_json::Value>,
    status_key: (String, String),
    status_changed: Option<std::time::Instant>,
    status_rx: Option<Receiver<serde_json::Value>>,
}

/// Where the running job is, for the progress bar.
#[derive(Default)]
struct Progress {
    started: Option<std::time::Instant>,
    step: String,
    span: (f32, f32),
    step_frac: f32,
    detail: String,
    /// in a batch: which coin, and its share of the batch
    coin: String,
    coin_span: Option<(f32, f32)>,
}

impl Progress {
    fn overall(&self) -> f32 {
        let within = (self.span.0 + (self.span.1 - self.span.0) * self.step_frac).clamp(0.0, 1.0);
        match self.coin_span {
            Some((a, b)) => (a + (b - a) * within).clamp(0.0, 1.0),
            None => within,
        }
    }

    /// "about 2 min left", once there is enough to go on
    fn eta(&self) -> Option<String> {
        let elapsed = self.started?.elapsed().as_secs_f32();
        let f = self.overall();
        if f < 0.05 || elapsed < 5.0 || f >= 0.999 {
            return None;
        }
        let left = elapsed * (1.0 - f) / f;
        Some(if left < 60.0 { format!("about {:.0} s left", left.max(1.0)) }
             else { format!("about {:.0} min left", (left / 60.0).ceil()) })
    }
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut saved: Saved = cc.storage.and_then(|s| eframe::get_value(s, eframe::APP_KEY)).unwrap_or_default();
        // a program built inside the project always uses that project's engine, so a moved
        // project folder never keeps using the old copy remembered in Settings
        if let Some(engine) = engine::engine_near_exe() {
            saved.settings.engine_dir = engine;
        }
        // optional command line: VtechCryptoForecaster.exe ETH [1d]  -> analyze that coin on start
        let args: Vec<String> = std::env::args().skip(1).collect();
        let auto = !args.is_empty();
        if let Some(sym) = args.first() {
            saved.symbol = sym.to_uppercase();
            if !saved.coins.iter().any(|c| c.trim().eq_ignore_ascii_case(sym)) {
                if let Some(slot) = saved.coins.iter_mut().find(|c| c.trim().is_empty()) {
                    *slot = sym.to_uppercase();
                } else {
                    saved.coins[3] = sym.to_uppercase();
                }
            }
        }
        if let Some(iv) = args.get(1).filter(|a| *a == "1h" || *a == "1d") {
            saved.interval = iv.clone();
        }
        cc.egui_ctx.set_visuals(if saved.dark { egui::Visuals::dark() } else { egui::Visuals::light() });
        Self {
            saved,
            forecast: None,
            verdicts: [("volatility".into(), None), ("return".into(), None)],
            rx: None,
            busy: None,
            status: "Type a coin symbol and press Analyze.".into(),
            status_is_error: false,
            log: Vec::new(),
            show_settings: false,
            show_about: false,
            logo: load_logo(&cc.egui_ctx, "vtech-logo", LOGO_PNG),
            mark: load_logo(&cc.egui_ctx, "vtech-mark", MARK_PNG),
            first_frame: true,
            auto_analyze: auto,
            track: None,
            watchlist: None,
            schedule: None,
            progress: Progress::default(),
            show_history: false,
            history: None,
            history_filter: String::new(),
            coin_status: None,
            status_key: (String::new(), String::new()),
            status_changed: Some(std::time::Instant::now()),
            status_rx: None,
        }
    }

    fn request(&self) -> Request {
        Request { symbol: self.saved.symbol.trim().to_uppercase(), interval: self.saved.interval.clone() }
    }

    fn start(&mut self, what: &str, job: impl FnOnce(Settings, std::sync::mpsc::Sender<Msg>) + Send + 'static) {
        if self.busy.is_some() {
            return;
        }
        let (tx, rx) = channel();
        engine::reset_cancel();
        let settings = self.saved.settings.clone();
        std::thread::spawn(move || job(settings, tx));
        self.rx = Some(rx);
        self.busy = Some(what.to_string());
        self.status = format!("{what}...");
        self.status_is_error = false;
        self.log.clear();
        self.progress = Progress { started: Some(std::time::Instant::now()), ..Default::default() };
    }

    fn analyze(&mut self) {
        let req = self.request();
        if req.symbol.is_empty() {
            return;
        }
        if self.forecast.as_ref().map_or(false, |f| !f.symbol.starts_with(&req.symbol)) {
            self.forecast = None;
            self.track = None;
            self.verdicts = [("volatility".into(), None), ("return".into(), None)];
        }
        let mode = if self.saved.auto_backtest { engine::Backtests::Missing } else { engine::Backtests::Skip };
        self.start(&format!("Analyzing {} {}", req.symbol, req.interval), move |s, tx| engine::analyze(s, req, mode, tx));
    }

    /// The filled-in coin boxes, upper-case, without repeats.
    fn coin_list(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for c in &self.saved.coins {
            let c = c.trim().to_uppercase();
            if !c.is_empty() && !out.contains(&c) {
                out.push(c);
            }
        }
        out
    }

    /// The coins in the boxes that are / are not on the watchlist for the current candle size.
    fn watch_split(&self) -> (Vec<String>, Vec<String>) {
        let iv = &self.saved.interval;
        let list = self.watchlist.clone().unwrap_or_default();
        let is_watched = |c: &str| {
            let pid = if c.contains('-') { c.to_string() } else { format!("{c}-USD") };
            list.iter().any(|(s, i)| s == &pid && i == iv)
        };
        self.coin_list().into_iter().partition(|c| is_watched(c))
    }

    fn watch_coins(&mut self, coins: Vec<String>, on: bool) {
        if coins.is_empty() {
            return;
        }
        let iv = self.saved.interval.clone();
        let what = if on { "Adding to the watchlist" } else { "Removing from the watchlist" };
        self.start(what, move |s, tx| engine::set_watch_many(s, coins, iv, on, tx));
    }

    /// Analyze every coin in the boxes, one after the other, each doing only what it needs
    /// (or, with `full`, re-running both backtests for each).
    fn analyze_all(&mut self, full: bool) {
        let coins = self.coin_list();
        if coins.is_empty() {
            return;
        }
        if !coins.contains(&self.saved.symbol.trim().to_uppercase()) {
            self.saved.symbol = coins[0].clone();
        }
        let iv = self.saved.interval.clone();
        let mode = if full { engine::Backtests::All }
                   else if self.saved.auto_backtest { engine::Backtests::Missing }
                   else { engine::Backtests::Skip };
        let what = if full { "Full analysis" } else { "Analyzing" };
        self.start(&format!("{what} of {}", coins.join(", ")),
                   move |s, tx| engine::analyze_many(s, coins, iv, mode, tx));
    }

    /// Open one coin's latest saved analysis (from the coin table).
    fn view_coin(&mut self, coin: &str) {
        self.saved.symbol = coin.split('-').next().unwrap_or(coin).to_string();
        let req = self.request();
        self.forecast = None;
        self.track = None;
        self.verdicts = [("volatility".into(), None), ("return".into(), None)];
        self.start(&format!("Opening {}", req.symbol), move |s, tx| engine::load_saved(s, req, None, tx));
    }

    fn backtest(&mut self, target: &str) {
        let req = self.request();
        let target = target.to_string();
        let label = if target == "volatility" { "move size" } else { "direction" };
        self.start(&format!("Backtesting {label} forecasts for {} {} (several minutes)", req.symbol, req.interval),
                   move |s, tx| engine::backtest(s, req, target, tx));
    }

    /// Keep the plan line and coin table in step with the coin boxes: ask the engine
    /// shortly after the coins or candle size stop changing, and after each job.
    fn poll_status(&mut self, ctx: &egui::Context) {
        let coins = self.coin_list();
        let key = (coins.join(","), self.saved.interval.clone());
        if key != self.status_key {
            self.status_key = key.clone();
            self.status_changed = Some(std::time::Instant::now());
        }
        if let Some(rx) = &self.status_rx {
            if let Ok(v) = rx.try_recv() {
                self.coin_status = Some(v);
                self.status_rx = None;
            }
        }
        if let Some(t) = self.status_changed {
            if t.elapsed().as_millis() >= 500 && self.status_rx.is_none() && self.busy.is_none() {
                self.status_changed = None;
                if coins.is_empty() {
                    self.coin_status = None;
                    return;
                }
                let (tx, rx) = channel();
                let settings = self.saved.settings.clone();
                let iv = key.1.clone();
                std::thread::spawn(move || {
                    if let Some(v) = engine::overview_quick(&settings, &coins, &iv) {
                        let _ = tx.send(v);
                    }
                });
                self.status_rx = Some(rx);
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
            }
        }
        if self.status_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    fn overview_rows(&self) -> Vec<serde_json::Value> {
        self.coin_status.as_ref().and_then(|v| v.get("coins")).and_then(|c| c.as_array()).cloned()
            .unwrap_or_default()
    }

    /// One line under the toolbar: for each coin what is already done (greyed, ticked) or will run,
    /// and how long Analyze all will take.
    fn plan_line(&self, ui: &mut egui::Ui) {
        let rows = self.overview_rows();
        if rows.is_empty() || self.busy.is_some() {
            return;
        }
        let weak = ui.visuals().weak_text_color();
        let blue = Color32::from_rgb(37, 99, 235);
        let auto = self.saved.auto_backtest;
        let mut minutes = 0.0_f32;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            ui.label(RichText::new("Analyze all will:").strong());
            for (i, r) in rows.iter().enumerate() {
                if i > 0 {
                    ui.label(RichText::new("\u{b7}").color(weak));
                }
                let coin = r.get("symbol").and_then(|x| x.as_str())
                    .or_else(|| r.get("input").and_then(|x| x.as_str())).unwrap_or("?");
                let coin = coin.split('-').next().unwrap_or(coin).to_string();
                if let Some(e) = r.get("error").and_then(|x| x.as_str()) {
                    ui.label(RichText::new(format!("{coin}: {e}")).color(Color32::from_rgb(220, 38, 38)));
                    continue;
                }
                let candles = r.get("candles").and_then(|x| x.as_u64()).unwrap_or(0);
                let has = |t: &str| r.get("backtests").and_then(|b| b.get(t)).map_or(false, |v| !v.is_null());
                let (vol, dir) = (has("volatility"), has("return"));
                let mut todo: Vec<&str> = Vec::new();
                if candles == 0 { todo.push("download history"); minutes += 3.0; }
                todo.push("forecast");
                minutes += 0.5;
                if auto && !vol { todo.push("move-size backtest"); minutes += 4.0; }
                if auto && !dir { todo.push("direction backtest"); minutes += 4.0; }
                ui.label(RichText::new(format!("{coin}:")).strong());
                if todo.len() == 1 {
                    ui.label(RichText::new("\u{2714} backtests done \u{2192} forecast only").color(weak));
                } else {
                    let done: Vec<&str> = [(vol, "move-size"), (dir, "direction")].iter()
                        .filter(|(h, _)| *h).map(|(_, n)| *n).collect();
                    if !done.is_empty() {
                        ui.label(RichText::new(format!("\u{2714} {}", done.join(", "))).color(weak));
                    }
                    ui.label(RichText::new(format!("\u{2192} {}", todo.join(", "))).color(blue));
                }
            }
            let t = if minutes < 1.5 { "about a minute in all".to_string() }
                    else { format!("about {:.0} minutes in all", minutes.ceil()) };
            ui.label(RichText::new(format!("\u{2014} {t}")).strong());
            if !auto {
                ui.label(RichText::new("(automatic backtests are off in Settings)").color(weak));
            }
        });
    }

    /// The coins at a glance, with a button to open each one.
    fn coin_table(&mut self, ui: &mut egui::Ui) {
        let rows: Vec<(usize, serde_json::Value)> = self.overview_rows().into_iter().enumerate()
            .filter(|(_, r)| r.get("error").is_none()).collect();
        if rows.len() < 2 {
            return;
        }
        let selected = self.saved.symbol.trim().to_uppercase();
        let busy = self.busy.is_some();
        let series: Vec<chart::CoinSeries> = rows.iter().map(|(i, r)| coin_series(*i, r)).collect();
        let mut open: Option<String> = None;
        egui::Frame::group(ui.style()).inner_margin(8.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(RichText::new("Your coins").size(15.0).strong());
                ui.add_space(12.0);
                ui.selectable_value(&mut self.saved.compare, false, "Grid")
                    .on_hover_text("Each coin on its own chart and price scale");
                ui.selectable_value(&mut self.saved.compare, true, "Compare")
                    .on_hover_text("All coins on one chart in percent, so their moves and ranges compare directly");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(if self.saved.compare {
                        "Each line starts at 0% on the first day. Wider range = bigger expected swing."
                    } else {
                        "Click a coin to open its full analysis below."
                    }).small().weak());
                });
            });
            ui.add_space(4.0);
            if self.saved.compare {
                chart::compare_chart(ui, &series, 260.0);
                return;
            }
            let gap = 8.0;
            let w = ((ui.available_width() - gap) / 2.0).floor();
            for pair in rows.iter().zip(series.iter()).collect::<Vec<_>>().chunks(2) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for ((_, r), s) in pair {
                        if let Some(c) = coin_card(ui, r, s, w, s.coin == selected, busy) {
                            open = Some(c);
                        }
                    }
                });
                ui.add_space(gap);
            }
        });
        ui.add_space(8.0);
        if let Some(c) = open {
            self.view_coin(&c);
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.rx else { return };
        while let Ok(msg) = rx.try_recv() {
            match msg {
                Msg::Progress(line) => {
                    self.status = line.clone();
                    self.log.push(line);
                    if self.log.len() > 400 {
                        self.log.remove(0);
                    }
                }
                Msg::Coin { label, start, end } => {
                    self.progress.coin = label;
                    self.progress.coin_span = Some((start, end));
                    self.progress.span = (0.0, 0.0);
                    self.progress.step_frac = 0.0;
                    self.progress.step.clear();
                    self.progress.detail.clear();
                }
                Msg::Overview(v) => {
                    self.coin_status = Some(v);
                }
                Msg::Step { label, start, end } => {
                    self.progress.step = label;
                    self.progress.span = (start, end);
                    self.progress.step_frac = 0.0;
                    self.progress.detail.clear();
                }
                Msg::StepProgress(f, text) => {
                    self.progress.step_frac = f.max(self.progress.step_frac);
                    self.progress.detail = text;
                }
                Msg::Forecast(fc) => self.forecast = Some(*fc),
                Msg::History(v) => self.history = Some(v),
                Msg::Track(v) => self.track = Some(v),
                Msg::Watchlist(w) => self.watchlist = Some(w),
                Msg::Schedule(v) => self.schedule = Some(v),
                Msg::Verdict { target, verdict } => {
                    for v in self.verdicts.iter_mut() {
                        if v.0 == target {
                            v.1 = Some(verdict.clone());
                        }
                    }
                }
                Msg::Done(result) => {
                    self.busy = None;
                    self.status_changed = Some(std::time::Instant::now());   // a job may have added a backtest
                    match result {
                        Ok(text) => {
                            self.status = text;
                            self.status_is_error = false;
                        }
                        Err(e) => {
                            self.status = e;
                            self.status_is_error = true;
                        }
                    }
                }
            }
        }
        if self.busy.is_none() {
            self.rx = None;
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
    }

    // ------------------------------------------------------------ panels

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(mark) = &self.mark {
                ui.add(egui::Image::new(mark).fit_to_exact_size(egui::Vec2::splat(26.0)).corner_radius(5.0));
            }
            ui.heading(RichText::new("V-tech").strong().color(Color32::from_rgb(37, 99, 235)));
            ui.heading("Crypto Forecaster");
            ui.add_space(16.0);
            ui.label("Coins:");
            let mut enter = false;
            for (i, hint) in ["BTC", "ETH", "XRP", "SOL"].iter().enumerate() {
                let edit = ui.add(egui::TextEdit::singleline(&mut self.saved.coins[i]).desired_width(58.0)
                    .hint_text(RichText::new(*hint).weak()));
                enter |= edit.lost_focus() && ui.input(|inp| inp.key_pressed(egui::Key::Enter));
            }
            egui::ComboBox::from_id_salt("interval")
                .selected_text(if self.saved.interval == "1d" { "Daily" } else { "Hourly" })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.saved.interval, "1h".to_string(), "Hourly candles");
                    ui.selectable_value(&mut self.saved.interval, "1d".to_string(), "Daily candles");
                });
            if ui.add_enabled(self.busy.is_none(), egui::Button::new(RichText::new("Analyze all").strong()))
                .on_hover_text("Each coin in turn, doing only what it needs: an update, plus the backtests a \
                                coin has never had. The line below says what will run.")
                .clicked() || enter
            {
                self.analyze_all(false);
            }
            if ui.add_enabled(self.busy.is_none(), egui::Button::new("Full analysis"))
                .on_hover_text("Each coin in turn: update, then re-run both backtests (about 10 minutes per coin).")
                .clicked()
            {
                self.analyze_all(true);
            }
            if self.busy.is_some() && ui.button("Cancel").on_hover_text("Stop the running job").clicked() {
                engine::cancel();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("About").clicked() {
                    self.show_about = true;
                }
                if ui.add_enabled(self.busy.is_none(), egui::Button::new("History")).clicked() {
                    self.show_history = true;
                    self.start("Loading history", engine::history);
                }
                if ui.button("Settings").clicked() {
                    self.show_settings = true;
                }

            });
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        if self.busy.is_some() && self.progress.started.is_some() {
            let p = &self.progress;
            let mut what = match (p.step.is_empty(), p.detail.is_empty()) {
                (false, false) => format!("{}  \u{b7}  {}", p.step, p.detail),
                (false, true) => p.step.clone(),
                _ => p.detail.clone(),
            };
            if !p.coin.is_empty() {
                what = format!("{}  \u{b7}  {what}", p.coin);
            }
            let mut text = format!("{:.0}%", p.overall() * 100.0);
            if !what.is_empty() {
                text += &format!("  \u{b7}  {what}");
            }
            if let Some(eta) = p.eta() {
                text += &format!("  \u{b7}  {eta}");
            }
            ui.add(egui::ProgressBar::new(p.overall()).text(text).animate(true)
                .fill(Color32::from_rgb(37, 99, 235)));
            ui.add_space(2.0);
        }
        ui.horizontal(|ui| {
            if self.busy.is_some() {
                ui.spinner();
            }
            let color = if self.status_is_error { Color32::from_rgb(220, 38, 38) } else { ui.visuals().text_color() };
            ui.add(egui::Label::new(RichText::new(&self.status).color(color)).truncate());
        });
        if !self.log.is_empty() {
            egui::CollapsingHeader::new(format!("Engine log ({} lines)", self.log.len()))
                .id_salt("log")
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().max_height(140.0).stick_to_bottom(true).show(ui, |ui| {
                        for l in &self.log {
                            ui.monospace(l);
                        }
                    });
                });
        }
        ui.label(RichText::new(format!("Research tool only, not financial advice.   {COPYRIGHT}")).small().weak());
    }

    fn main_view(&mut self, ui: &mut egui::Ui) {
        self.coin_table(ui);
        let Some(fc) = self.forecast.clone() else {
            ui.add_space(60.0);
            ui.vertical_centered(|ui| {
                ui.heading("How big will the next move be?");
                ui.add_space(6.0);
                ui.label("Type up to four Coinbase symbols such as BTC, ETH, XRP or SOL in the boxes at the top,");
                ui.label("choose hourly or daily candles, and press Analyze all. The line under the boxes says what will run.");
                ui.add_space(10.0);
                ui.label(RichText::new("Backtests showed that the size of moves can be forecast; their direction \
                                        could not.").weak());
            });
            return;
        };
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading(RichText::new(&fc.symbol).strong());
                ui.heading(chart::fmt_price(fc.last_close));
                ui.label(RichText::new(format!("last {} candle {}", fc.interval, fc.last_candle)).weak());
            });
            if fc.from_saved {
                let made = fc.made_utc.clone().unwrap_or_default().replace('T', " ");
                egui::Frame::group(ui.style()).inner_margin(6.0).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(format!("Saved analysis from {} UTC.", made.trim_end_matches('Z')))
                            .strong());
                        ui.label("Press Analyze to check for new candles; if nothing is new it is reused, \
                                  not retrained.");
                    });
                });
                ui.add_space(4.0);
            }
            if let Some(pl) = &fc.plain {
                plain_card(ui, pl);
                ui.add_space(8.0);
            }
            self.next_steps_card(ui, &fc);
            chart::price_chart(ui, &fc, 260.0);
            ui.add_space(10.0);
            ui.columns(2, |cols| {
                section(&mut cols[0], "Expected move size", |ui| vol_cards(ui, &fc));
                section(&mut cols[1], "Direction", |ui| dir_cards(ui, &fc));
            });
            ui.add_space(10.0);
            self.track_section(ui, &fc);
            ui.add_space(10.0);
            self.backtest_section(ui);
        });
    }

    fn track_section(&mut self, ui: &mut egui::Ui, fc: &Forecast) {
        let track = self.track.clone();
        let req = self.request();
        let pair = (fc.symbol.clone(), fc.interval.clone());
        let watched = self.watchlist.as_ref().map(|w| w.contains(&pair));
        let (watched_now, unwatched) = self.watch_split();
        let sched_on = self.schedule.as_ref().map(|s| !s.get("hourly").map_or(true, |h| h.is_null()));
        let mut action: Option<(&str, bool)> = None;
        section(ui, "Live track record", |ui| {
            ui.label(RichText::new("Every forecast is saved and scored once its time is up, so you can see whether \
                                    the backtest's edge holds up live. The paper account follows the move-size \
                                    forecasts with a pretend $10,000.").weak());
            ui.add_space(4.0);
            let hours_of = |h: u64| fc.volatility.iter().find(|v| v.horizon as u64 == h).map_or(h as f64, |v| v.hours);
            let targets = track.as_ref().and_then(|t| t.get("targets")).and_then(|t| t.as_object());
            match targets {
                Some(t) if !t.is_empty() => {
                    for (target, title) in [("volatility", "Move size"), ("return", "Direction")] {
                        let Some(rows) = t.get(target).and_then(|r| r.as_array()) else { continue };
                        ui.label(RichText::new(title).strong());
                        for r in rows {
                            let g = |k: &str| r.get(k).and_then(|x| x.as_f64());
                            let h = r.get("horizon").and_then(|x| x.as_u64()).unwrap_or(0);
                            let mut line = format!("{}: {} of {} scored", horizon_label(hours_of(h)),
                                                   g("scored").unwrap_or(0.0), g("made").unwrap_or(0.0));
                            if let Some(e) = g("error_removed_pct") {
                                line += &format!("  \u{b7}  error removed vs naive {e:+.0}% live");
                                if let Some(b) = g("backtest_error_removed_pct") {
                                    line += &format!(" ({b:+.0}% backtest)");
                                }
                            }
                            if let Some(i) = g("inside_range_pct") {
                                line += &format!("  \u{b7}  {i:.0}% of moves inside the range");
                                if let Some(b) = g("backtest_inside_range_pct") {
                                    line += &format!(" ({b:.0}% backtest)");
                                }
                            }
                            if let Some(d) = g("direction_hit_pct") {
                                line += &format!("  \u{b7}  direction right {d:.0}%");
                            }
                            ui.label(line);
                        }
                    }
                }
                _ => {
                    ui.label("No forecasts scored yet. Each Analyze adds one; automatic updates add one every hour.");
                }
            }
            if let Some(pa) = track.as_ref().and_then(|t| t.get("paper")).filter(|p| !p.is_null()) {
                let g = |k: &str| pa.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
                ui.add_space(6.0);
                ui.label(RichText::new(format!("Paper account since {}",
                    pa.get("start").and_then(|x| x.as_str()).unwrap_or(""))).strong());
                ui.label(format!("Following the forecasts ${} ({:+.1}%), worst drop {:.1}%, now {:.0}% in the coin",
                    chart::fmt_price(g("equity")), g("return_pct"), g("max_drawdown_pct"), g("position_pct")));
                ui.label(format!("Buy and hold ${} ({:+.1}%), worst drop {:.1}%",
                    chart::fmt_price(g("bh_equity")), g("bh_return_pct"), g("bh_max_drawdown_pct")));
                if let Some(curve) = pa.get("curve").and_then(|c| c.as_array()) {
                    let pts: Vec<(f64, f64, f64)> = curve.iter().filter_map(|r| Some((
                        r.get(0)?.as_f64()?, r.get(1)?.as_f64()?, r.get(2)?.as_f64()?))).collect();
                    chart::paper_chart(ui, &pts, 110.0);
                }
            }
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                let busy = self.busy.is_some();
                if watched.is_some() {
                    let iv_word = if req.interval == "1d" { "daily" } else { "hourly" };
                    if !unwatched.is_empty() {
                        let label = format!("Watch {} automatically ({iv_word})", unwatched.join(", "));
                        if ui.add_enabled(!busy, egui::Button::new(RichText::new(label).strong()))
                            .on_hover_text("Adds these coins to the watchlist, so the automatic updates forecast \
                                            them every hour and re-run their backtests on Sundays.")
                            .clicked()
                        {
                            action = Some(("watch", true));
                        }
                    }
                    if !watched_now.is_empty() {
                        let label = if unwatched.is_empty() { format!("Stop watching {}", watched_now.join(", ")) }
                                    else { "Stop watching the others".to_string() };
                        if ui.add_enabled(!busy, egui::Button::new(label)).clicked() {
                            action = Some(("watch", false));
                        }
                    }
                }
                match sched_on {
                    Some(true) => if ui.add_enabled(!busy, egui::Button::new("Turn off automatic updates")).clicked() {
                        action = Some(("schedule", false));
                    },
                    Some(false) => if ui.add_enabled(!busy, egui::Button::new("Turn on automatic updates")).clicked() {
                        action = Some(("schedule", true));
                    },
                    None => {}
                }
            });
            if let Some(s) = &self.schedule {
                let next = |k: &str| s.get(k).and_then(|h| h.get("next_run")).and_then(|x| x.as_str()).map(String::from);
                let text = match (next("hourly"), next("weekly")) {
                    (Some(h), Some(w)) => format!("Automatic updates on. Next forecast {h}; next backtest {w}."),
                    _ => "Automatic updates off. Turn them on to forecast the watched coins every hour and \
                          re-run their backtests every Sunday (Windows Task Scheduler, while you are signed in)."
                        .to_string(),
                };
                ui.label(RichText::new(text).small().weak());
            }
            if let Some(w) = &self.watchlist {
                let list = if w.is_empty() { "nothing yet (BTC 1h is used)".to_string() }
                           else { w.iter().map(|(s, i)| format!("{s} {i}")).collect::<Vec<_>>().join(", ") };
                ui.label(RichText::new(format!("Watched coins: {list}")).small().weak());
            }
        });
        match action {
            Some(("watch", on)) => self.watch_coins(if on { unwatched } else { watched_now }, on),
            Some((_, on)) => self.start(if on { "Turning on automatic updates" } else { "Turning off automatic updates" },
                                        move |s, tx| engine::set_schedule(s, on, tx)),
            None => {}
        }
    }

    /// Suggested next steps for the analysis on screen, with one-click buttons.
    fn next_steps_card(&mut self, ui: &mut egui::Ui, fc: &Forecast) {
        let (_, unwatched) = self.watch_split();
        let watched = self.watchlist.is_some() && unwatched.is_empty();
        let sched_on = self.schedule.as_ref().map_or(false, |s| !s.get("hourly").map_or(true, |h| h.is_null()));
        let fresh_verdict = |target: &str| self.verdicts.iter().any(|(t, v)| t == target && v.as_ref()
            .map_or(false, |v| v.run_id.is_some() && recent(&v.created)));
        // drop steps that were done since the list was made
        let steps: Vec<_> = fc.next_steps.iter().filter(|st| match st.action.as_str() {
            "watch" => !watched,
            "schedule_on" => !sched_on,
            "backtest_vol" => !fresh_verdict("volatility"),
            "backtest_dir" => !fresh_verdict("return"),
            _ => true,
        }).cloned().collect();
        if steps.is_empty() {
            return;
        }
        let mut clicked: Option<String> = None;
        let busy = self.busy.is_some();
        egui::Frame::group(ui.style()).inner_margin(10.0).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Suggested next steps").size(15.0).strong());
            ui.add_space(2.0);
            for (i, st) in steps.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{}.", i + 1)).strong());
                    ui.vertical(|ui| {
                        ui.horizontal_wrapped(|ui| {
                            let title = if st.action == "watch" && !unwatched.is_empty() {
                                format!("Watch {} to keep {} up to date", unwatched.join(", "),
                                        if unwatched.len() > 1 { "them" } else { "it" })
                            } else {
                                st.title.clone()
                            };
                            ui.label(RichText::new(title).strong());
                            let multi = format!("Watch {}", unwatched.join(", "));
                            let button = if st.action == "watch" && unwatched.len() > 1 { Some(&multi) }
                                         else { st.button.as_ref() };
                            if let Some(b) = button {
                                if st.action != "none"
                                    && ui.add_enabled(!busy, egui::Button::new(RichText::new(b).strong()))
                                        .clicked()
                                {
                                    clicked = Some(st.action.clone());
                                }
                            }
                        });
                        ui.label(RichText::new(&st.why).weak());
                    });
                });
                ui.add_space(4.0);
            }
        });
        ui.add_space(8.0);
        match clicked.as_deref() {
            Some("analyze") => self.analyze(),
            Some("backtest_vol") => self.backtest("volatility"),
            Some("backtest_dir") => self.backtest("return"),
            Some("watch") => {
                let (_, unwatched) = self.watch_split();
                let coins = if unwatched.is_empty() { vec![self.request().symbol] } else { unwatched };
                self.watch_coins(coins, true);
            }
            Some("schedule_on") => self.start("Turning on automatic updates", |s, tx| engine::set_schedule(s, true, tx)),
            Some("daily") | Some("hourly") => {
                self.saved.interval = if clicked.as_deref() == Some("daily") { "1d".into() } else { "1h".into() };
                self.analyze();
            }
            _ => {}
        }
    }

    fn backtest_section(&mut self, ui: &mut egui::Ui) {
        let verdicts = self.verdicts.clone();
        let mut run: Option<String> = None;
        section(ui, "Backtests: is the edge real?", |ui| {
            ui.label(RichText::new("A backtest replays the last two years, retraining every 90 days, and checks \
                                    each model against the naive forecast with a significance test. Analyze then \
                                    uses the model it chose.").weak());
            ui.add_space(6.0);
            for (target, verdict) in &verdicts {
                let title = if target == "volatility" { "Move size (volatility)" } else { "Direction (up or down)" };
                ui.group(|ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(title).strong());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if let Some(path) = verdict.as_ref().and_then(|v| v.report_path.clone()) {
                                if ui.button("Open report").clicked() {
                                    let _ = open::that(path);
                                }
                            }
                            let done = verdict.as_ref().map_or(false, |v| v.run_id.is_some());
                            let label = if done { "Re-run backtest" } else { "Run backtest" };
                            if ui.add_enabled(self.busy.is_none(), egui::Button::new(label)).clicked() {
                                run = Some(target.clone());
                            }
                        });
                    });
                    match verdict {
                        Some(v) if v.run_id.is_some() => {
                            let color = if v.any_edge { Color32::from_rgb(22, 163, 74) } else { Color32::from_rgb(217, 119, 6) };
                            ui.label(RichText::new(&v.headline).color(color).strong());
                            // the plain-English reading first; the per-horizon verdict lines on request
                            for (i, para) in v.plain.iter().enumerate() {
                                if i + 1 == v.plain.len() && para.contains("not financial advice") {
                                    continue;
                                }
                                ui.label(para);
                                ui.add_space(2.0);
                            }
                            egui::CollapsingHeader::new("Verdict for each horizon")
                                .id_salt(format!("lines-{target}"))
                                .show(ui, |ui| {
                                    for l in &v.lines {
                                        ui.label(format!("\u{2022} {l}"));
                                    }
                                });
                            ui.label(RichText::new(format!("Backtest #{} run {}", v.run_id.unwrap_or(0), v.created))
                                .small().weak());
                        }
                        Some(_) => {
                            ui.label("No backtest yet for this coin and candle size.");
                        }
                        None => {
                            ui.label(RichText::new("Press Analyze to load.").weak());
                        }
                    }
                });
            }
        });
        if let Some(t) = run {
            self.backtest(&t);
        }
    }

    fn settings_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_settings;
        let mut check = false;
        egui::Window::new("Settings").open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            egui::Grid::new("settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Python command");
                ui.add(egui::TextEdit::singleline(&mut self.saved.settings.python).desired_width(380.0));
                ui.end_row();
                ui.label("Engine folder");
                ui.add(egui::TextEdit::singleline(&mut self.saved.settings.engine_dir).desired_width(380.0));
                ui.end_row();
                ui.label("Appearance");
                if ui.checkbox(&mut self.saved.dark, "Dark mode").changed() {
                    ui.ctx().set_visuals(if self.saved.dark { egui::Visuals::dark() } else { egui::Visuals::light() });
                }
                ui.end_row();
                ui.label("First look at a coin");
                ui.checkbox(&mut self.saved.auto_backtest,
                            "Analyze also runs the move-size and direction backtests when a coin has none yet");
                ui.end_row();
                ui.label("Deep models train on");
                egui::ComboBox::from_id_salt("device").selected_text(match self.saved.settings.device.as_str() {
                    "cuda" => "GPU (CUDA)", "cpu" => "CPU", _ => "GPU if available" })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.saved.settings.device, "auto".into(), "GPU if available");
                        ui.selectable_value(&mut self.saved.settings.device, "cuda".into(), "GPU (CUDA)");
                        ui.selectable_value(&mut self.saved.settings.device, "cpu".into(), "CPU");
                    });
                ui.end_row();
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(self.busy.is_none(), egui::Button::new("Check engine")).clicked() {
                    check = true;
                }
                if ui.button("Find engine folder").clicked() {
                    self.saved.settings.engine_dir = engine::find_engine_dir();
                }
                if ui.button("Open reports folder").clicked() {
                    let _ = open::that(engine::report_folder(&self.saved.settings));
                }
            });
        });
        self.show_settings = open;
        if check {
            self.start("Checking the engine", engine::check);
        }
    }

    fn history_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_history;
        let mut view: Option<(String, String, i64)> = None;
        let mut refresh = false;
        egui::Window::new("History").open(&mut open).default_size([640.0, 520.0]).vscroll(false)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Coin:");
                    ui.add(egui::TextEdit::singleline(&mut self.history_filter).desired_width(90.0)
                        .hint_text("all"));
                    if ui.add_enabled(self.busy.is_none(), egui::Button::new("Refresh")).clicked() {
                        refresh = true;
                    }
                });
                ui.label(RichText::new("View shows a past analysis exactly as it was, without downloading or \
                                        training anything.").small().weak());
                ui.separator();
                let Some(h) = &self.history else {
                    ui.label("Loading...");
                    return;
                };
                let filter = self.history_filter.trim().to_uppercase();
                let keep = |sym: &str| filter.is_empty() || sym.starts_with(&filter);
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    ui.label(RichText::new("Analyses").size(15.0).strong());
                    let list = h.get("analyses").and_then(|a| a.as_array()).cloned().unwrap_or_default();
                    let mut shown = 0;
                    egui::Grid::new("hist-a").striped(true).num_columns(4).spacing([12.0, 4.0]).show(ui, |ui| {
                        for a in &list {
                            let s = |k: &str| a.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
                            if !keep(&s("symbol")) {
                                continue;
                            }
                            shown += 1;
                            ui.label(s("made_utc").replace('T', " ").trim_end_matches('Z').to_string());
                            ui.label(RichText::new(format!("{} {}", s("symbol"), s("interval"))).strong());
                            let g = s("gauge");
                            let mv = a.get("move_pct").and_then(|x| x.as_f64());
                            let hours = a.get("hours").and_then(|x| x.as_f64()).unwrap_or(24.0);
                            let txt = match mv {
                                Some(m) => format!("{g}  \u{b1}{m:.1}% {}", horizon_label(hours).to_lowercase()),
                                None => g.clone(),
                            };
                            ui.label(RichText::new(txt).color(if g.is_empty() { ui.visuals().text_color() }
                                                              else { gauge_color(&g) }));
                            if ui.add_enabled(self.busy.is_none(), egui::Button::new("View")).clicked() {
                                if let Some(ts) = a.get("candle_ts").and_then(|x| x.as_i64()) {
                                    view = Some((s("symbol"), s("interval"), ts));
                                }
                            }
                            ui.end_row();
                        }
                    });
                    if shown == 0 {
                        ui.label(RichText::new("None yet. Each Analyze is saved here.").weak());
                    }
                    ui.add_space(10.0);
                    ui.label(RichText::new("Backtests").size(15.0).strong());
                    let list = h.get("backtests").and_then(|a| a.as_array()).cloned().unwrap_or_default();
                    let mut shown = 0;
                    egui::Grid::new("hist-b").striped(true).num_columns(4).spacing([12.0, 4.0]).show(ui, |ui| {
                        for b in &list {
                            let s = |k: &str| b.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
                            if !keep(&s("symbol")) {
                                continue;
                            }
                            shown += 1;
                            ui.label(s("created_utc").replace('T', " ").trim_end_matches('Z').to_string());
                            ui.label(RichText::new(format!("#{} {} {}", b.get("run_id").and_then(|x| x.as_i64())
                                .unwrap_or(0), s("symbol"), s("interval"))).strong());
                            let what = if s("target") == "volatility" { "move size" } else { "direction" };
                            let done = b.get("finished").and_then(|x| x.as_bool()).unwrap_or(true);
                            ui.label(if done { what.to_string() } else { format!("{what} (did not finish)") });
                            match b.get("report_path").and_then(|x| x.as_str()) {
                                Some(path) => if ui.button("Open report").clicked() {
                                    let _ = open::that(path);
                                },
                                None => { ui.label(RichText::new("no report").weak()); }
                            }
                            ui.end_row();
                        }
                    });
                    if shown == 0 {
                        ui.label(RichText::new("None yet.").weak());
                    }
                });
            });
        self.show_history = open;
        if refresh {
            self.start("Loading history", engine::history);
        }
        if let Some((sym, iv, ts)) = view {
            self.saved.symbol = sym.split('-').next().unwrap_or(&sym).to_string();
            self.saved.interval = iv;
            let req = self.request();
            self.forecast = None;
            self.track = None;
            self.verdicts = [("volatility".into(), None), ("return".into(), None)];
            self.start("Opening the saved analysis", move |s, tx| engine::load_saved(s, req, Some(ts), tx));
        }
    }

    fn about_window(&mut self, ctx: &egui::Context) {
        let mut open = self.show_about;
        egui::Window::new("About").open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                if let Some(logo) = &self.logo {
                    ui.add(egui::Image::new(logo).fit_to_exact_size(egui::Vec2::splat(72.0)).corner_radius(12.0));
                    ui.add_space(4.0);
                }
                ui.heading(APP_NAME);
                ui.label(format!("Version {VERSION}"));
                ui.add_space(6.0);
                ui.set_max_width(340.0);
                ui.label("Forecasts how big crypto price moves will be with time-series and deep-learning \
                          models, and tests every model against the naive forecast before trusting it.");
                ui.add_space(6.0);
                ui.hyperlink_to("vtech-software.github.io", WEBSITE);
                ui.add_space(6.0);
                ui.label(COPYRIGHT);
                ui.label(RichText::new("Research tool only, not financial advice.").weak());
            });
        });
        self.show_about = open;
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll(ctx);
        self.poll_status(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(4.0);
            self.top_bar(ui);
            ui.add_space(2.0);
            self.plan_line(ui);
            ui.add_space(4.0);
        });
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.add_space(3.0);
            self.status_bar(ui);
            ui.add_space(3.0);
        });
        egui::CentralPanel::default().show(ui, |ui| self.main_view(ui));
        self.settings_window(&ctx);
        self.history_window(&ctx);
        self.about_window(&ctx);
        if self.first_frame {
            self.first_frame = false;
            if !std::path::Path::new(&self.saved.settings.engine_dir).join("vtcf").exists() {
                self.status = "Engine folder not found - open Settings and set it.".into();
                self.status_is_error = true;
            } else if self.auto_analyze {
                self.analyze();
            } else if !self.saved.symbol.trim().is_empty() {
                // pick up where you left off: show the last coin's saved analysis straight away
                let req = self.request();
                self.start("Opening your last analysis", move |s, tx| engine::load_saved(s, req, None, tx));
            }
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.saved);
    }
}

// ---------------------------------------------------------------- cards

fn section(ui: &mut egui::Ui, title: &str, body: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style()).inner_margin(10.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new(title).size(16.0).strong());
        ui.add_space(4.0);
        body(ui);
    });
}

fn plain_card(ui: &mut egui::Ui, pl: &engine::Plain) {
    let accent = if pl.gauge.is_empty() { Color32::from_rgb(37, 99, 235) } else { gauge_color(&pl.gauge) };
    egui::Frame::group(ui.style())
        .fill(accent.gamma_multiply(0.10))
        .stroke(egui::Stroke::new(1.5, accent))
        .inner_margin(12.0)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("What this means right now").small().weak());
            ui.label(RichText::new(&pl.headline).size(17.0).strong().color(accent));
            ui.add_space(4.0);
            for para in &pl.paragraphs {
                if para.contains("not financial advice") {
                    continue;
                }
                ui.label(para);
                ui.add_space(3.0);
            }
        });
}

/// True when an engine timestamp like 2026-12-09T17:39:02Z is within the last hour.
fn recent(iso: &str) -> bool {
    chrono::NaiveDateTime::parse_from_str(iso.trim_end_matches('Z'), "%Y-%m-%dT%H:%M:%S")
        .map(|t| (chrono::Utc::now().naive_utc() - t).num_minutes() < 60)
        .unwrap_or(false)
}

fn horizon_label(hours: f64) -> String {
    if hours >= 24.0 && (hours % 24.0).abs() < 1e-9 {
        let d = (hours / 24.0) as u32;
        format!("Next {d} day{}", if d == 1 { "" } else { "s" })
    } else {
        let h = hours.round() as u32;
        format!("Next {h} hour{}", if h == 1 { "" } else { "s" })
    }
}

/// The V-tech logo as a texture for the toolbar and About box (None if the image cannot be read).
fn load_logo(ctx: &egui::Context, name: &str, png: &[u8]) -> Option<egui::TextureHandle> {
    let icon = eframe::icon_data::from_png_bytes(png).ok()?;
    let image = egui::ColorImage::from_rgba_unmultiplied([icon.width as usize, icon.height as usize], &icon.rgba);
    Some(ctx.load_texture(name, image, egui::TextureOptions::LINEAR))
}

/// A coin's chart data from its overview row; the color follows its box at the top (1st box blue, ...).
fn coin_series(index: usize, r: &serde_json::Value) -> chart::CoinSeries {
    let sym = r.get("symbol").and_then(|x| x.as_str()).unwrap_or("");
    let a = r.get("analysis").filter(|x| !x.is_null());
    let arr = |k: &str| a.and_then(|a| a.get(k)).and_then(|x| x.as_array()).cloned().unwrap_or_default();
    let num = |v: &serde_json::Value, i: usize| v.get(i).and_then(|x| x.as_f64());
    chart::CoinSeries {
        coin: sym.split('-').next().unwrap_or(sym).to_string(),
        color: chart::COIN_COLORS[index % 4],
        history: arr("history").iter().filter_map(|p| Some((num(p, 0)? as i64, num(p, 1)?))).collect(),
        ranges: arr("ranges").iter().filter_map(|p| Some((num(p, 0)?, num(p, 1)?, num(p, 2)?))).collect(),
    }
}

/// One card of the 2x2 grid. Returns the coin when the card is clicked.
fn coin_card(ui: &mut egui::Ui, r: &serde_json::Value, s: &chart::CoinSeries, width: f32,
             showing: bool, busy: bool) -> Option<String> {
    let a = r.get("analysis").filter(|x| !x.is_null());
    let f = |k: &str| a.and_then(|a| a.get(k)).and_then(|x| x.as_f64());
    let st = |k: &str| a.and_then(|a| a.get(k)).and_then(|x| x.as_str()).unwrap_or("").to_string();
    let gauge = st("gauge");
    let border = if gauge.is_empty() { ui.visuals().widgets.noninteractive.bg_stroke.color } else { gauge_color(&gauge) };
    let mut clicked = false;
    let frame = egui::Frame::NONE
        .fill(ui.visuals().extreme_bg_color)
        .stroke(egui::Stroke::new(if showing { 2.5 } else { 1.5 }, border))
        .corner_radius(8.0)
        .inner_margin(8.0);
    let resp = frame.show(ui, |ui| ui.vertical(|ui| {
        ui.set_width(width - 16.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new(&s.coin).size(16.0).strong().color(s.color));
            ui.label(RichText::new(f("last_close").map(chart::fmt_price).unwrap_or_else(|| "\u{2013}".into())).size(15.0));
            if showing {
                ui.label(RichText::new("showing below").small().weak());
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !gauge.is_empty() {
                    ui.label(RichText::new(&gauge).color(gauge_color(&gauge)).strong());
                }
            });
        });
        if chart::mini_chart(ui, s, egui::Vec2::new(width - 16.0, 120.0)).clicked() {
            clicked = true;
        }
        ui.horizontal(|ui| {
            match (f("move_pct"), f("hours")) {
                (Some(m), Some(h)) => ui.label(RichText::new(format!("\u{b1}{m:.1}% {}", horizon_label(h).to_lowercase()))
                    .color(Color32::from_rgb(234, 88, 12))),
                _ => ui.label(RichText::new("not analyzed yet").weak()),
            };
            let d = r.get("direction").and_then(|x| x.as_str()).unwrap_or("");
            ui.label(match d {
                "edge found" => RichText::new("\u{b7} direction: edge found").color(Color32::from_rgb(22, 163, 74)),
                "no edge" => RichText::new("\u{b7} direction: coin flip").weak(),
                other => RichText::new(format!("\u{b7} direction: {other}")).weak(),
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let made = st("made_utc");
                if !made.is_empty() {
                    ui.label(RichText::new(made.replace('T', " ").trim_end_matches('Z').to_string()).small().weak());
                }
            });
        });
    }));
    let can = a.is_some() && !busy && !showing;
    let card = ui.interact(resp.response.rect, ui.make_persistent_id(("coin card", &s.coin)), egui::Sense::click());
    if can && card.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    (can && (clicked || card.clicked())).then(|| s.coin.clone())
}

fn gauge_color(label: &str) -> Color32 {
    match label {
        "Calm" => Color32::from_rgb(22, 163, 74),
        "Normal" => Color32::from_rgb(37, 99, 235),
        "Turbulent" => Color32::from_rgb(234, 88, 12),
        _ => Color32::from_rgb(220, 38, 38),
    }
}

fn vol_cards(ui: &mut egui::Ui, fc: &Forecast) {
    ui.label(RichText::new("Typical size of the move, either way, and where that puts the price.").weak());
    ui.add_space(4.0);
    for v in &fc.volatility {
        vol_card(ui, v);
    }
}

fn vol_card(ui: &mut egui::Ui, v: &VolForecast) {
    ui.group(|ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new(horizon_label(v.hours)).strong());
            ui.label(RichText::new(format!("\u{b1}{:.2}%", v.move_pct)).size(18.0).strong());
            if let Some(g) = &v.gauge {
                ui.label(RichText::new(g).color(gauge_color(g)).strong());
            }
        });
        ui.label(format!("Typical range {} \u{2013} {}", chart::fmt_price(v.low), chart::fmt_price(v.high)));
        if let Some(p) = v.percentile_1y {
            let bar = egui::ProgressBar::new((p / 100.0) as f32)
                .text(format!("Busier than {p:.0}% of the past year"))
                .fill(gauge_color(v.gauge.as_deref().unwrap_or("Normal")).gamma_multiply(0.8));
            ui.add(bar);
        }
        let model = model_label(&v.model);
        let note = if v.model_proven { "proven in backtest" } else { "default; run a backtest to choose" };
        ui.label(RichText::new(format!("Recent move {:.2}%   \u{b7}   {model}, {note}", v.recent_move_pct))
            .small().weak());
    });
}

fn dir_cards(ui: &mut egui::Ui, fc: &Forecast) {
    let any = fc.direction.iter().any(|d| d.model.is_some());
    let untested = fc.direction.iter().all(|d| d.note.as_deref() == Some("No backtest yet"));
    if !any {
        let msg = if untested {
            "No forecast yet. Run a direction backtest below first. For BTC, no model has beaten \
             'the price stays the same', so expect a coin flip."
        } else {
            "No forecast. No model beat 'the price stays the same' in the direction backtest for this \
             coin, so a guess here would be a coin flip."
        };
        ui.label(RichText::new(msg).color(Color32::from_rgb(217, 119, 6)));
        ui.add_space(4.0);
    }
    let hours_of = |h: u32| fc.volatility.iter().find(|v| v.horizon == h).map_or(h as f64, |v| v.hours);
    for d in &fc.direction {
        dir_card(ui, d, hours_of(d.horizon));
    }
}

fn dir_card(ui: &mut egui::Ui, d: &DirForecast, hours: f64) {
    ui.group(|ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new(horizon_label(hours)).strong());
            match (&d.call, d.expected_return_pct) {
                (Some(call), Some(r)) => {
                    let (txt, col) = if call == "up" { ("UP", Color32::from_rgb(22, 163, 74)) }
                                     else { ("DOWN", Color32::from_rgb(220, 38, 38)) };
                    ui.label(RichText::new(txt).color(col).size(18.0).strong());
                    ui.label(format!("{r:+.2}%"));
                }
                _ => {
                    ui.label(RichText::new("no reliable forecast").weak());
                }
            }
        });
        if let Some(m) = &d.model {
            ui.label(RichText::new(format!("{}, adjusted p {:.3} in backtest", model_label(m),
                                           d.dm_p.unwrap_or(f64::NAN))).small().weak());
        } else if let Some(n) = &d.note {
            ui.label(RichText::new(n).small().weak());
        }
    });
}

fn model_label(name: &str) -> &str {
    match name {
        "naive" => "Naive",
        "drift" => "Drift",
        "arima" => "ARIMA",
        "har" => "HAR-RV",
        "lgbm" => "LightGBM",
        "lstm" => "LSTM",
        "tcn" => "TCN",
        "patchtst" => "PatchTST",
        other => other,
    }
}
