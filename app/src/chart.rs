//! Price chart with the forecast range drawn ahead of the last candle.
//!
//! (c) 2026 V-tech Software LLC. Licensed under the MIT License.

use crate::engine::Forecast;
use chrono::{TimeZone, Utc};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};

pub fn price_chart(ui: &mut egui::Ui, fc: &Forecast, height: f32) {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
    let painter = ui.painter_at(rect);
    let visuals = ui.visuals();
    let text = visuals.text_color();
    let weak = visuals.weak_text_color();
    let grid = visuals.widgets.noninteractive.bg_stroke.color;
    painter.rect_filled(rect, 6.0, visuals.extreme_bg_color);

    if fc.history.len() < 2 {
        painter.text(rect.center(), Align2::CENTER_CENTER, "No price history", FontId::proportional(14.0), weak);
        return;
    }
    let longest = fc.volatility.iter().max_by(|a, b| a.hours.total_cmp(&b.hours));
    let t0 = fc.history[0].0 as f64;
    let t_last = fc.history[fc.history.len() - 1].0 as f64;
    let t_end = t_last + longest.map_or(0.0, |v| v.hours * 3600.0);
    let mut lo = fc.history.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let mut hi = fc.history.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    if let Some(v) = longest {
        lo = lo.min(v.low);
        hi = hi.max(v.high);
    }
    let pad = (hi - lo).max(1e-9) * 0.06;
    lo -= pad;
    hi += pad;

    let plot = Rect::from_min_max(rect.min + Vec2::new(70.0, 12.0), rect.max - Vec2::new(14.0, 26.0));
    let x = |t: f64| plot.left() + ((t - t0) / (t_end - t0).max(1.0)) as f32 * plot.width();
    let y = |p: f64| plot.bottom() - ((p - lo) / (hi - lo)) as f32 * plot.height();

    // grid and price labels
    for k in 0..=4 {
        let p = lo + (hi - lo) * k as f64 / 4.0;
        let yy = y(p);
        painter.line_segment([Pos2::new(plot.left(), yy), Pos2::new(plot.right(), yy)], Stroke::new(1.0, grid));
        painter.text(Pos2::new(plot.left() - 6.0, yy), Align2::RIGHT_CENTER, fmt_price(p),
                     FontId::proportional(11.0), weak);
    }
    // date labels
    for k in 0..=3 {
        let t = t0 + (t_last - t0) * k as f64 / 3.0;
        let label = Utc.timestamp_opt(t as i64, 0).single().map(|d| d.format("%b %d").to_string())
            .unwrap_or_default();
        painter.text(Pos2::new(x(t), plot.bottom() + 6.0), Align2::CENTER_TOP, label,
                     FontId::proportional(11.0), weak);
    }

    // forecast cone: from the last close to the typical range at each horizon
    let accent = Color32::from_rgb(234, 88, 12);
    let last_p = Pos2::new(x(t_last), y(fc.last_close));
    let mut vols: Vec<_> = fc.volatility.iter().collect();
    vols.sort_by(|a, b| a.hours.total_cmp(&b.hours));
    let mut upper = vec![last_p];
    let mut lower = vec![last_p];
    for v in &vols {
        let tx = x(t_last + v.hours * 3600.0);
        upper.push(Pos2::new(tx, y(v.high)));
        lower.push(Pos2::new(tx, y(v.low)));
    }
    if vols.len() >= 1 {
        let mut poly = upper.clone();
        poly.extend(lower.iter().rev().cloned());
        painter.add(Shape::convex_polygon(poly, accent.gamma_multiply(0.15), Stroke::NONE));
        painter.add(Shape::line(upper, Stroke::new(1.2, accent)));
        painter.add(Shape::line(lower, Stroke::new(1.2, accent)));
        painter.line_segment([Pos2::new(last_p.x, plot.top()), Pos2::new(last_p.x, plot.bottom())],
                             Stroke::new(1.0, weak.gamma_multiply(0.5)));
        painter.text(Pos2::new(last_p.x - 4.0, plot.top()), Align2::RIGHT_TOP, "forecast range \u{2192}",
                     FontId::proportional(11.0), accent);
    }

    // price line
    let step = (fc.history.len() / 1500).max(1);
    let pts: Vec<Pos2> = fc.history.iter().step_by(step).map(|(t, p)| Pos2::new(x(*t as f64), y(*p))).collect();
    painter.add(Shape::line(pts, Stroke::new(1.6, Color32::from_rgb(37, 99, 235))));
    painter.circle_filled(last_p, 3.5, Color32::from_rgb(37, 99, 235));

    // hover read-out
    if let Some(pos) = response.hover_pos() {
        if pos.x <= last_p.x && pos.x >= plot.left() {
            let t = t0 + ((pos.x - plot.left()) / plot.width()) as f64 * (t_end - t0);
            let i = fc.history.partition_point(|p| (p.0 as f64) < t).min(fc.history.len() - 1);
            let (ts, price) = fc.history[i];
            let p = Pos2::new(x(ts as f64), y(price));
            painter.line_segment([Pos2::new(p.x, plot.top()), Pos2::new(p.x, plot.bottom())],
                                 Stroke::new(1.0, weak));
            painter.circle_filled(p, 3.0, text);
            let when = Utc.timestamp_opt(ts, 0).single().map(|d| d.format("%b %d %H:%M UTC").to_string())
                .unwrap_or_default();
            painter.text(Pos2::new(plot.left() + 6.0, plot.top() + 2.0), Align2::LEFT_TOP,
                         format!("{when}   {}", fmt_price(price)), FontId::proportional(12.0), text);
        }
    }
}

pub fn fmt_price(p: f64) -> String {
    let decimals = if p >= 1000.0 { 0 } else if p >= 1.0 { 2 } else { 6 };
    let s = format!("{p:.decimals$}");
    let (int, frac) = s.split_once('.').map_or((s.as_str(), None), |(a, b)| (a, Some(b)));
    let neg = int.starts_with('-');
    let digits: Vec<char> = int.trim_start_matches('-').chars().collect();
    let mut out = String::new();
    for (i, c) in digits.iter().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(*c);
    }
    format!("{}{}{}", if neg { "-" } else { "" }, out, frac.map(|f| format!(".{f}")).unwrap_or_default())
}

/// Paper account value against buy and hold. points: (time, account, buy and hold)
pub fn paper_chart(ui: &mut egui::Ui, points: &[(f64, f64, f64)], height: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
    let painter = ui.painter_at(rect);
    let visuals = ui.visuals();
    painter.rect_filled(rect, 6.0, visuals.extreme_bg_color);
    let weak = visuals.weak_text_color();
    if points.len() < 2 {
        painter.text(rect.center(), Align2::CENTER_CENTER, "The chart starts after the second update",
                     FontId::proportional(12.0), weak);
        return;
    }
    let (t0, t1) = (points[0].0, points[points.len() - 1].0);
    let lo = points.iter().map(|p| p.1.min(p.2)).fold(f64::INFINITY, f64::min);
    let hi = points.iter().map(|p| p.1.max(p.2)).fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = if hi - lo < 1e-9 { (lo - 1.0, hi + 1.0) } else { (lo, hi) };
    let plot = Rect::from_min_max(rect.min + Vec2::new(70.0, 8.0), rect.max - Vec2::new(150.0, 8.0));
    let x = |t: f64| plot.left() + ((t - t0) / (t1 - t0).max(1.0)) as f32 * plot.width();
    let y = |v: f64| plot.bottom() - ((v - lo) / (hi - lo)) as f32 * plot.height();
    for v in [lo, hi] {
        painter.text(Pos2::new(plot.left() - 6.0, y(v)), Align2::RIGHT_CENTER, format!("${}", fmt_price(v)),
                     FontId::proportional(11.0), weak);
    }
    let acct = Color32::from_rgb(22, 163, 74);
    let bh = Color32::from_gray(140);
    let line = |f: &dyn Fn(&(f64, f64, f64)) -> f64| points.iter().map(|p| Pos2::new(x(p.0), y(f(p)))).collect::<Vec<_>>();
    painter.add(Shape::dashed_line(&line(&|p| p.2), Stroke::new(1.2, bh), 5.0, 4.0));
    painter.add(Shape::line(line(&|p| p.1), Stroke::new(1.8, acct)));
    let last = points[points.len() - 1];
    painter.text(Pos2::new(plot.right() + 8.0, y(last.1)), Align2::LEFT_CENTER, "Following forecasts",
                 FontId::proportional(11.0), acct);
    painter.text(Pos2::new(plot.right() + 8.0, y(last.2) + if (y(last.2) - y(last.1)).abs() < 14.0 { 14.0 } else { 0.0 }),
                 Align2::LEFT_CENTER, "Buy and hold", FontId::proportional(11.0), bh);
}

/// One coin's recent prices and forecast ranges, as the coin summary gives them.
pub struct CoinSeries {
    pub coin: String,
    pub color: Color32,
    /// (unix time, close)
    pub history: Vec<(i64, f64)>,
    /// (hours ahead, low, high), shortest first
    pub ranges: Vec<(f64, f64, f64)>,
}

/// Fixed colors for the four coin boxes, so a coin keeps its color in both views.
pub const COIN_COLORS: [Color32; 4] = [
    Color32::from_rgb(37, 99, 235),   // blue
    Color32::from_rgb(147, 51, 234),  // purple
    Color32::from_rgb(13, 148, 136),  // teal
    Color32::from_rgb(219, 39, 119),  // pink
];

fn cone(painter: &egui::Painter, last: Pos2, pts: &[(f32, f32, f32)], color: Color32, fill: f32) {
    // pts: (x, y of high, y of low)
    if pts.is_empty() {
        return;
    }
    let mut upper = vec![last];
    let mut lower = vec![last];
    for &(x, yh, yl) in pts {
        upper.push(Pos2::new(x, yh));
        lower.push(Pos2::new(x, yl));
    }
    // fill as quads so a bent cone still fills correctly
    for i in 0..upper.len() - 1 {
        let quad = vec![upper[i], upper[i + 1], lower[i + 1], lower[i]];
        painter.add(Shape::convex_polygon(quad, color.gamma_multiply(fill), Stroke::NONE));
    }
    painter.add(Shape::line(upper, Stroke::new(1.1, color)));
    painter.add(Shape::line(lower, Stroke::new(1.1, color)));
}

/// A small price chart on its own scale, with the forecast range ahead. Hover shows the price.
pub fn mini_chart(ui: &mut egui::Ui, s: &CoinSeries, size: Vec2) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let painter = ui.painter_at(rect);
    let weak = ui.visuals().weak_text_color();
    let text = ui.visuals().text_color();
    if s.history.len() < 2 {
        painter.text(rect.center(), Align2::CENTER_CENTER, "No chart yet: run Analyze",
                     FontId::proportional(12.0), weak);
        return response;
    }
    let accent = Color32::from_rgb(234, 88, 12);
    let t0 = s.history[0].0 as f64;
    let (t_last, last) = (s.history[s.history.len() - 1].0 as f64, s.history[s.history.len() - 1].1);
    let ahead_h = s.ranges.last().map_or(0.0, |r| r.0);
    let mut lo = s.history.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let mut hi = s.history.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    for r in &s.ranges {
        lo = lo.min(r.1);
        hi = hi.max(r.2);
    }
    let pad = (hi - lo).max(1e-12) * 0.08;
    let (lo, hi) = (lo - pad, hi + pad);
    let plot = Rect::from_min_max(rect.min + Vec2::new(4.0, 4.0), rect.max - Vec2::new(4.0, 14.0));
    // past prices fill 80% of the width; the forecast is stretched over the last 20% so a
    // one-day range stays readable next to a month of prices (the label says how far ahead)
    let split = plot.left() + plot.width() * if ahead_h > 0.0 { 0.8 } else { 1.0 };
    let x = |t: f64| plot.left() + ((t - t0) / (t_last - t0).max(1.0)) as f32 * (split - plot.left());
    let xf = |h: f64| split + (h / ahead_h.max(1e-9)) as f32 * (plot.right() - split);
    let y = |p: f64| plot.bottom() - ((p - lo) / (hi - lo)) as f32 * plot.height();
    let last_p = Pos2::new(x(t_last), y(last));

    // the forecast area gets a faint band so "the future" reads at a glance
    painter.rect_filled(Rect::from_min_max(Pos2::new(last_p.x, plot.top()), plot.right_bottom()), 0.0,
                        accent.gamma_multiply(0.05));
    let pts: Vec<_> = s.ranges.iter().map(|r| (xf(r.0), y(r.2), y(r.1))).collect();
    cone(&painter, last_p, &pts, accent, 0.18);
    let line: Vec<Pos2> = s.history.iter().map(|(t, p)| Pos2::new(x(*t as f64), y(*p))).collect();
    painter.add(Shape::line(line, Stroke::new(1.5, s.color)));
    painter.circle_filled(last_p, 3.0, s.color);

    let day = |t: f64| Utc.timestamp_opt(t as i64, 0).single().map(|d| d.format("%b %d").to_string()).unwrap_or_default();
    painter.text(Pos2::new(plot.left(), plot.bottom() + 2.0), Align2::LEFT_TOP, day(t0), FontId::proportional(10.0), weak);
    painter.text(Pos2::new(last_p.x, plot.bottom() + 2.0), Align2::CENTER_TOP, "now", FontId::proportional(10.0), weak);
    if ahead_h > 0.0 {
        let far = if ahead_h >= 24.0 { format!("+{:.0}d", ahead_h / 24.0) } else { format!("+{:.0}h", ahead_h) };
        painter.text(Pos2::new(plot.right(), plot.bottom() + 2.0), Align2::RIGHT_TOP, far, FontId::proportional(10.0), accent);
    }

    if let Some(pos) = response.hover_pos() {
        if pos.x <= last_p.x && pos.x >= plot.left() {
            let t = t0 + ((pos.x - plot.left()) / (split - plot.left()).max(1.0)) as f64 * (t_last - t0);
            let i = s.history.partition_point(|p| (p.0 as f64) < t).min(s.history.len() - 1);
            let (ts, price) = s.history[i];
            let p = Pos2::new(x(ts as f64), y(price));
            painter.line_segment([Pos2::new(p.x, plot.top()), Pos2::new(p.x, plot.bottom())], Stroke::new(1.0, weak));
            painter.circle_filled(p, 2.5, text);
            let when = Utc.timestamp_opt(ts, 0).single().map(|d| d.format("%b %d %H:%M").to_string()).unwrap_or_default();
            painter.text(Pos2::new(plot.left() + 2.0, plot.top()), Align2::LEFT_TOP,
                         format!("{when}  {}", fmt_price(price)), FontId::proportional(11.0), text);
        }
    }
    response
}

/// All coins on one chart in percent, each starting at 0% on the first shared day,
/// with each coin's forecast range drawn ahead in its own color.
pub fn compare_chart(ui: &mut egui::Ui, series: &[CoinSeries], height: f32) {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
    let painter = ui.painter_at(rect);
    let visuals = ui.visuals();
    let (text, weak) = (visuals.text_color(), visuals.weak_text_color());
    let grid = visuals.widgets.noninteractive.bg_stroke.color;
    painter.rect_filled(rect, 6.0, visuals.extreme_bg_color);
    let series: Vec<&CoinSeries> = series.iter().filter(|s| s.history.len() >= 2).collect();
    if series.is_empty() {
        painter.text(rect.center(), Align2::CENTER_CENTER, "Analyze your coins to compare them here",
                     FontId::proportional(13.0), weak);
        return;
    }
    // shared start so every line begins at 0% on the same day
    let t0 = series.iter().map(|s| s.history[0].0).max().unwrap_or(0) as f64;
    let t_last = series.iter().map(|s| s.history[s.history.len() - 1].0).max().unwrap_or(0) as f64;
    let ahead = series.iter().filter_map(|s| s.ranges.last().map(|r| r.0)).fold(0.0, f64::max) * 3600.0;
    let t_end = t_last + ahead.max((t_last - t0) * 0.15);

    struct Line { pts: Vec<(f64, f64)>, last: (f64, f64), cone: Vec<(f64, f64, f64)> }
    let lines: Vec<Line> = series.iter().map(|s| {
        let i0 = s.history.partition_point(|p| (p.0 as f64) < t0).min(s.history.len() - 1);
        let base = s.history[i0].1.max(1e-12);
        let pct = |p: f64| (p / base - 1.0) * 100.0;
        let pts: Vec<(f64, f64)> = s.history[i0..].iter().map(|(t, p)| (*t as f64, pct(*p))).collect();
        let last = *pts.last().unwrap();
        let cone = s.ranges.iter().map(|r| (last.0 + r.0 * 3600.0, pct(r.1), pct(r.2))).collect();
        Line { pts, last, cone }
    }).collect();

    let mut lo = 0.0_f64;
    let mut hi = 0.0_f64;
    for l in &lines {
        for p in &l.pts { lo = lo.min(p.1); hi = hi.max(p.1); }
        for c in &l.cone { lo = lo.min(c.1); hi = hi.max(c.2); }
    }
    let pad = (hi - lo).max(1.0) * 0.06;
    let (lo, hi) = (lo - pad, hi + pad);
    let plot = Rect::from_min_max(rect.min + Vec2::new(54.0, 14.0), rect.max - Vec2::new(110.0, 26.0));
    let x = |t: f64| plot.left() + ((t - t0) / (t_end - t0).max(1.0)) as f32 * plot.width();
    let y = |v: f64| plot.bottom() - ((v - lo) / (hi - lo)) as f32 * plot.height();

    // percent grid at round steps
    let span = hi - lo;
    let step = [1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0].into_iter().find(|s| span / s <= 6.0).unwrap_or(200.0);
    let mut v = (lo / step).ceil() * step;
    while v <= hi {
        let zero = v.abs() < 1e-9;
        painter.line_segment([Pos2::new(plot.left(), y(v)), Pos2::new(plot.right(), y(v))],
                             Stroke::new(if zero { 1.4 } else { 1.0 }, if zero { weak } else { grid }));
        painter.text(Pos2::new(plot.left() - 6.0, y(v)), Align2::RIGHT_CENTER, format!("{v:+.0}%"),
                     FontId::proportional(11.0), weak);
        v += step;
    }
    for k in 0..=3 {
        let t = t0 + (t_last - t0) * k as f64 / 3.0;
        let label = Utc.timestamp_opt(t as i64, 0).single().map(|d| d.format("%b %d").to_string()).unwrap_or_default();
        painter.text(Pos2::new(x(t), plot.bottom() + 6.0), Align2::CENTER_TOP, label, FontId::proportional(11.0), weak);
    }
    let now_x = x(t_last);
    painter.line_segment([Pos2::new(now_x, plot.top()), Pos2::new(now_x, plot.bottom())],
                         Stroke::new(1.0, weak.gamma_multiply(0.5)));
    painter.text(Pos2::new(now_x + 4.0, plot.top() - 2.0), Align2::LEFT_BOTTOM, "forecast ranges \u{2192}",
                 FontId::proportional(11.0), weak);

    for (s, l) in series.iter().zip(&lines) {
        let last_p = Pos2::new(x(l.last.0), y(l.last.1));
        let pts: Vec<_> = l.cone.iter().map(|c| (x(c.0), y(c.2), y(c.1))).collect();
        cone(&painter, last_p, &pts, s.color, 0.10);
    }
    for (s, l) in series.iter().zip(&lines) {
        let pts: Vec<Pos2> = l.pts.iter().map(|p| Pos2::new(x(p.0), y(p.1))).collect();
        painter.add(Shape::line(pts, Stroke::new(1.7, s.color)));
        painter.circle_filled(Pos2::new(x(l.last.0), y(l.last.1)), 3.0, s.color);
    }
    // labels at the right edge, nudged apart so they don't overlap
    let mut labels: Vec<(f32, String, Color32)> = series.iter().zip(&lines).map(|(s, l)| {
        let mid = l.cone.last().map_or(l.last.1, |c| (c.1 + c.2) / 2.0);
        let width = l.cone.last().map(|c| format!("  \u{b1}{:.1}%", (c.2 - c.1) / 2.0)).unwrap_or_default();
        (y(mid), format!("{} {:+.1}%{width}", s.coin, l.last.1), s.color)
    }).collect();
    labels.sort_by(|a, b| a.0.total_cmp(&b.0));
    for i in 1..labels.len() {
        if labels[i].0 - labels[i - 1].0 < 15.0 {
            labels[i].0 = labels[i - 1].0 + 15.0;
        }
    }
    for (yy, label, color) in labels {
        painter.text(Pos2::new(plot.right() + 8.0, yy), Align2::LEFT_CENTER, label, FontId::proportional(12.0), color);
    }

    // hover: each coin's change since the start at that moment
    if let Some(pos) = response.hover_pos() {
        if pos.x >= plot.left() && pos.x <= now_x {
            let t = t0 + ((pos.x - plot.left()) / plot.width()) as f64 * (t_end - t0);
            painter.line_segment([Pos2::new(pos.x, plot.top()), Pos2::new(pos.x, plot.bottom())], Stroke::new(1.0, weak));
            let when = Utc.timestamp_opt(t as i64, 0).single().map(|d| d.format("%b %d %H:%M").to_string()).unwrap_or_default();
            let mut row = vec![(when, text)];
            for (s, l) in series.iter().zip(&lines) {
                let i = l.pts.partition_point(|p| p.0 < t).min(l.pts.len() - 1);
                row.push((format!("{} {:+.1}%", s.coin, l.pts[i].1), s.color));
            }
            let mut xx = plot.left() + 6.0;
            for (s, c) in row {
                let r = painter.text(Pos2::new(xx, plot.top() + 2.0), Align2::LEFT_TOP, s, FontId::proportional(12.0), c);
                xx = r.right() + 12.0;
            }
        }
    }
}
