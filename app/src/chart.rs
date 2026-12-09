//! Price chart with the forecast range drawn ahead of the last candle.
//!
//! (c) 2026 V-tech Software LLC. All rights reserved.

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
