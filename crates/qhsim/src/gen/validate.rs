//! Does the generator reproduce the market? (distributional and
//! conditional comparisons, and how the error grows with rollout length.)
//!
//! A passive `Observer` follows the 15-minute markets and, once a second, samples each
//! valid book as delivered: time-to-close bucket, spread (local ticks), best-level sizes,
//! distance of the mid from the fair value implied by the delivered CF prints; it also
//! counts trade volume and measures how informed the takers were: the fair value's move
//! 2 s and 10 s after each trade, signed so + favours the taker and weighted by contracts
//! (real takers trade ahead of the index; that is the adverse selection resting orders
//! face). The same held-out period is run once as recorded and once per
//! takeover horizon in reactive mode (same CF path, generated books), and the per-bucket
//! distributions are compared with the two-sample Kolmogorov–Smirnov statistic (0 =
//! identical, 1 = disjoint) and medians side by side.

use std::collections::{BTreeMap, HashMap};

use qhsim_core::{
    fair::{p_yes, Volatility, WindowState},
    market::{Family, MarketMeta},
    units::E10_SCALE,
};

use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::Us,
};

use super::state::{tick_at, TAU_EDGES_S};

pub const SAMPLE_EVERY_US: Us = 1_000_000;

#[derive(Debug, Default, Clone)]
pub struct Samples {
    pub spread_ticks: Vec<f64>,
    pub best_qty: Vec<f64>,
    pub gap_cents: Vec<f64>,
    pub mid: Vec<f64>,
    /// Trade volume (contracts) per market-second, accumulated per bucket.
    pub volume: f64,
    /// Market-seconds in the bucket (every followed market, two-sided book or not).
    pub seconds: f64,
    /// Market-seconds with a two-sided book.
    pub two_sided: f64,
    /// Market-seconds with no usable book at all (dark).
    pub dark: f64,
    /// Per trade: (contracts, the fair value's move after it in cents, + = the taker's
    /// way), at 2 s / 10 s.
    pub informed: [Vec<(f64, f64)>; 2],
}

const INFORMED_AFTER_MS: [i64; 2] = [2_000, 10_000];

struct Followed {
    market: u32,
    at_ms: i64,
    taker_yes: bool,
    qty: f64,
    fair: f64,
    bucket: usize,
    done: usize,
}

/// Samples per time-to-close bucket.
pub struct Observer {
    /// Only sample from this many ms before close (the takeover horizon), so replay and
    /// reactive runs compare the same stretch of each market.
    pub from_tau_ms: i64,
    pub buckets: BTreeMap<usize, Samples>,
    vol: HashMap<String, Volatility>,
    trades: Vec<Followed>,
}

impl Observer {
    pub fn new(from_tau_ms: i64) -> Self {
        Self { from_tau_ms, buckets: BTreeMap::new(), vol: HashMap::new(), trades: Vec::new() }
    }

    fn bucket(tau_s: f64) -> usize {
        TAU_EDGES_S.iter().position(|edge| tau_s < *edge).unwrap_or(TAU_EDGES_S.len())
    }

    fn fair(&self, ctx: &Ctx, meta: &MarketMeta, now_ms: i64) -> Option<f64> {
        let index = meta.index_id.as_ref()?;
        let vol = self.vol.get(index)?;
        let series = ctx.index(index)?;
        let close = meta.close_ms?;
        let (count, sum) = series.window(close);
        let state = WindowState { now_ms, close_ms: close, in_window: (count as u32, sum as f64 / E10_SCALE as f64), latest: vol.latest()?.1, sigma: vol.sigma()?, decimals: meta.decimals? };
        Some(p_yes(meta.rule?, &state))
    }
}

impl Strategy for Observer {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family == Some(Family::Up15m)
    }

    fn on_start(&mut self, ctx: &mut Ctx) {
        let next = (ctx.now_us() / SAMPLE_EVERY_US + 1) * SAMPLE_EVERY_US;
        ctx.timer_at(next, 0);
    }

    fn on_event(&mut self, event: &Event, ctx: &mut Ctx) {
        match event {
            Event::Index { index, src_ms, value } => {
                let name = ctx.index_name(*index).to_owned();
                self.vol.entry(name).or_default().observe(*src_ms, *value as f64 / E10_SCALE as f64);
            }
            Event::Trade { market, qty, taker_yes, .. } => {
                let meta = ctx.meta(*market).clone();
                let Some(close) = meta.close_ms else { return };
                let now_ms = ctx.now_ms();
                let tau = close - now_ms;
                if tau > 0 && tau <= self.from_tau_ms {
                    let bucket = Self::bucket(tau as f64 / 1000.0);
                    self.buckets.entry(bucket).or_default().volume += *qty as f64 / 100.0;
                    if let Some(fair) = self.fair(ctx, &meta, now_ms) {
                        self.trades.push(Followed { market: *market, at_ms: now_ms, taker_yes: *taker_yes, qty: *qty as f64 / 100.0, fair, bucket, done: 0 });
                    }
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, _tag: u64, ctx: &mut Ctx) {
        let now_ms = ctx.now_ms();
        // Followed trades whose horizons have passed (before close only).
        let mut trades = std::mem::take(&mut self.trades);
        for trade in &mut trades {
            let meta = ctx.meta(trade.market).clone();
            while trade.done < INFORMED_AFTER_MS.len() && now_ms >= trade.at_ms + INFORMED_AFTER_MS[trade.done] {
                if meta.close_ms.is_some_and(|close| now_ms < close) {
                    if let Some(fair) = self.fair(ctx, &meta, now_ms) {
                        let sign = if trade.taker_yes { 1.0 } else { -1.0 };
                        self.buckets.entry(trade.bucket).or_default().informed[trade.done].push((trade.qty, sign * (fair - trade.fair) * 100.0));
                    }
                }
                trade.done += 1;
            }
        }
        trades.retain(|trade| trade.done < INFORMED_AFTER_MS.len() && ctx.meta(trade.market).close_ms.is_some_and(|close| now_ms < close));
        self.trades = trades;
        for market in 0..ctx.market_count() as u32 {
            let meta = ctx.meta(market).clone();
            let Some(close) = meta.close_ms else { continue };
            let tau = close - now_ms;
            if tau <= 0 || tau > self.from_tau_ms {
                continue;
            }
            let bucket = Self::bucket(tau as f64 / 1000.0);
            self.buckets.entry(bucket).or_default().seconds += 1.0;
            let Some(book) = ctx.book(market) else {
                self.buckets.entry(bucket).or_default().dark += 1.0;
                continue;
            };
            let (Some((bid, bid_qty)), Some((ask, ask_qty))) = (book.best_bid(), book.best_ask()) else { continue };
            let grid: Vec<_> = meta.price_ranges.iter().map(|range| (range.start, range.end, range.step)).collect();
            let grid = if grid.is_empty() { super::fit::grid_for(&meta) } else { grid };
            let tick = tick_at(&grid, bid).max(1);
            let mid = (bid + ask) as f64 / 20_000.0;
            let fair = self.fair(ctx, &meta, now_ms);
            let samples = self.buckets.entry(Self::bucket(tau as f64 / 1000.0)).or_default();
            samples.spread_ticks.push(((ask - bid) / tick) as f64);
            samples.best_qty.push((bid_qty + ask_qty) as f64 / 200.0);
            samples.mid.push(mid);
            samples.two_sided += 1.0;
            if let Some(fair) = fair {
                samples.gap_cents.push((mid - fair).abs() * 100.0);
            }
        }
        ctx.timer_at(ctx.now_us() + SAMPLE_EVERY_US, 0);
    }
}

/// Two-sample Kolmogorov–Smirnov statistic.
pub fn ks(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() < 20 || b.len() < 20 {
        return None;
    }
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    a.sort_by(|x, y| x.total_cmp(y));
    b.sort_by(|x, y| x.total_cmp(y));
    let (mut i, mut j, mut d) = (0, 0, 0.0_f64);
    while i < a.len() && j < b.len() {
        let x = a[i].min(b[j]);
        while i < a.len() && a[i] <= x {
            i += 1;
        }
        while j < b.len() && b[j] <= x {
            j += 1;
        }
        d = d.max((i as f64 / a.len() as f64 - j as f64 / b.len() as f64).abs());
    }
    Some(d)
}

pub fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|x, y| x.total_cmp(y));
    Some(sorted[sorted.len() / 2])
}

/// One comparison table: recorded vs generated, per τ bucket.
pub fn render(label: &str, real: &Observer, generated: &Observer) -> String {
    let fmt = |value: Option<f64>| value.map(|v| format!("{v:.2}")).unwrap_or_else(|| "—".into());
    let mut out = format!("### {label}\n\n| τ bucket | two-sided (dark) share real/gen | spread ticks: median real/gen · KS | best size: median · KS | |mid − fair| ¢: median · KS | contracts traded per market-minute real/gen | taker's fair-value gain ¢ per contract, +2 s real/gen · +10 s real/gen |\n|---|---|---|---|---|---|---|\n");
    // Contract-weighted: what a resting order filled by these takers would face.
    let mean = |values: &[(f64, f64)]| {
        let volume: f64 = values.iter().map(|(qty, _)| qty).sum();
        if values.len() < 20 || volume <= 0.0 {
            "—".to_owned()
        } else {
            format!("{:+.2}", values.iter().map(|(qty, gain)| qty * gain).sum::<f64>() / volume)
        }
    };
    for (bucket, samples) in &real.buckets {
        let Some(other) = generated.buckets.get(bucket) else { continue };
        let label = match *bucket {
            0 => format!("< {} s", TAU_EDGES_S[0]),
            b if b == TAU_EDGES_S.len() => format!("≥ {} s", TAU_EDGES_S[b - 1]),
            b => format!("{}–{} s", TAU_EDGES_S[b - 1], TAU_EDGES_S[b]),
        };
        let per_minute = |s: &Samples| if s.seconds > 0.0 { s.volume / s.seconds * 60.0 } else { 0.0 };
        out.push_str(&format!(
            "| {label} | {:.0}% ({:.0}%)/{:.0}% ({:.0}%) | {}/{} · {} | {}/{} · {} | {}/{} · {} | {:.1}/{:.1} | {}/{} · {}/{} |\n",
            100.0 * samples.two_sided / samples.seconds.max(1.0),
            100.0 * samples.dark / samples.seconds.max(1.0),
            100.0 * other.two_sided / other.seconds.max(1.0),
            100.0 * other.dark / other.seconds.max(1.0),
            fmt(median(&samples.spread_ticks)),
            fmt(median(&other.spread_ticks)),
            fmt(ks(&samples.spread_ticks, &other.spread_ticks)),
            fmt(median(&samples.best_qty)),
            fmt(median(&other.best_qty)),
            fmt(ks(&samples.best_qty, &other.best_qty)),
            fmt(median(&samples.gap_cents)),
            fmt(median(&other.gap_cents)),
            fmt(ks(&samples.gap_cents, &other.gap_cents)),
            per_minute(samples),
            per_minute(other),
            mean(&samples.informed[0]),
            mean(&other.informed[0]),
            mean(&samples.informed[1]),
            mean(&other.informed[1])
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ks_statistic_bounds() {
        let a: Vec<f64> = (0..100).map(f64::from).collect();
        assert_eq!(ks(&a, &a), Some(0.0));
        let b: Vec<f64> = (1000..1100).map(f64::from).collect();
        assert_eq!(ks(&a, &b), Some(1.0));
        let c: Vec<f64> = (50..150).map(f64::from).collect();
        assert!((ks(&a, &c).unwrap() - 0.5).abs() < 0.02);
    }
}
