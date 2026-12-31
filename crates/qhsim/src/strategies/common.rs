//! Shared pieces for the strategies: per-index volatility and the fair
//! value of a market from the delivered CF prints, price-grid helpers, the favoured side,
//! taker fees in pips, and an exposure tracker every strategy reports in its summary.
//!
//! Nothing here reads anything the engine hides: fair values use only delivered prints
//! and the public rule (a 15-minute strike is `None` until Kalshi announces it).
#![allow(dead_code)]

use std::collections::HashMap;

use qhsim_core::{
    book::{Book, Side},
    fair::{p_yes, Volatility, WindowState},
    market::{Family, MarketMeta},
    units::{Px, Qty, E10_SCALE},
};
use rust_decimal::Decimal;

use super::Params;
use crate::sim::{
    strategy::Ctx,
    types::{MarketId, OrderUpdate},
};

/// Reads a `families` list ("15m", "hourly", "range", "cross").
pub fn families(params: &mut Params, key: &str, default: &[&str]) -> anyhow::Result<Vec<Family>> {
    params
        .strings(key, default)?
        .iter()
        .map(|name| match name.as_str() {
            "15m" => Ok(Family::Up15m),
            "hourly" => Ok(Family::HourAbove),
            "range" => Ok(Family::HourRange),
            "cross" => Ok(Family::Cross15m),
            other => anyhow::bail!("{key}: unknown family {other:?} (15m, hourly, range, cross)"),
        })
        .collect()
}

/// How stale the strategy's own picture is. Feed lag is measurable live (every book
/// frame carries Kalshi's `ts_ms`), so gating on it is a fair rule: live
/// connections show spikes of tens of seconds during which quotes and prints
/// the strategy sees are long gone.
#[derive(Default)]
pub struct Freshness {
    lag_ms: HashMap<MarketId, i64>,
    pub max_lag_ms: i64,
    pub stale_skips: u64,
    /// Book events by lag bucket: ≤ 100 ms, ≤ 500, ≤ 1500, ≤ 5000, ≤ 30000, more.
    pub lag_hist: [u64; 6],
    pub worst_lag_ms: i64,
    pub worst_lag_at_ms: i64,
}

impl Freshness {
    pub fn new(max_lag_ms: i64) -> Self {
        Self { lag_ms: HashMap::new(), max_lag_ms, stale_skips: 0, lag_hist: [0; 6], worst_lag_ms: 0, worst_lag_at_ms: 0 }
    }

    /// Call on every `Event::Book`.
    pub fn on_book(&mut self, market: MarketId, exchange_ms: i64, now_ms: i64) {
        let lag = (now_ms - exchange_ms).max(0);
        self.lag_ms.insert(market, lag);
        let bucket = match lag {
            0..=100 => 0,
            101..=500 => 1,
            501..=1500 => 2,
            1501..=5000 => 3,
            5001..=30_000 => 4,
            _ => 5,
        };
        self.lag_hist[bucket] += 1;
        if lag > self.worst_lag_ms {
            self.worst_lag_ms = lag;
            self.worst_lag_at_ms = now_ms;
        }
    }

    pub fn lag_ms(&self, market: MarketId) -> i64 {
        self.lag_ms.get(&market).copied().unwrap_or(0)
    }

    /// True when the market's book is fresh enough to act on (counts the skips).
    pub fn fresh(&mut self, market: MarketId) -> bool {
        let ok = self.max_lag_ms <= 0 || self.lag_ms(market) <= self.max_lag_ms;
        if !ok {
            self.stale_skips += 1;
        }
        ok
    }
}

/// Per-index volatility from delivered prints, and the fair value of any market now.
pub struct Fairs {
    vol: HashMap<u16, Volatility>,
    pub fresh: Freshness,
    /// A fair value is refused when the newest print is older than this.
    pub max_print_age_ms: i64,
    pub stale_print_skips: u64,
}

impl Default for Fairs {
    fn default() -> Self {
        Self { vol: HashMap::new(), fresh: Freshness::new(1500), max_print_age_ms: 2500, stale_print_skips: 0 }
    }
}

impl Fairs {
    /// Reads `max_lag_ms` (1500) and `max_print_age_ms` (2500) from the parameters.
    pub fn from_params(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self { vol: HashMap::new(), fresh: Freshness::new(params.i64("max_lag_ms", 1500)?), max_print_age_ms: params.i64("max_print_age_ms", 2500)?, stale_print_skips: 0 })
    }

    /// Call on every `Event::Index`.
    pub fn observe(&mut self, index: u16, src_ms: i64, value: i64) {
        self.vol.entry(index).or_default().observe(src_ms, value as f64 / E10_SCALE as f64);
    }

    /// Call on every `Event::Book`.
    pub fn on_book(&mut self, market: MarketId, exchange_ms: i64, now_ms: i64) {
        self.fresh.on_book(market, exchange_ms, now_ms);
    }

    /// Both the book and the prints of this market are fresh enough to act on.
    pub fn usable(&mut self, ctx: &Ctx, market: MarketId) -> bool {
        if !self.fresh.fresh(market) {
            return false;
        }
        if self.max_print_age_ms > 0 {
            let age = ctx.meta(market).index_id.as_deref().and_then(|name| ctx.index_last(name)).map(|(src_ms, ..)| ctx.now_ms() - src_ms);
            if age.is_none_or(|age| age > self.max_print_age_ms) {
                self.stale_print_skips += 1;
                return false;
            }
        }
        true
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "stale_book_skips": self.fresh.stale_skips,
            "stale_print_skips": self.stale_print_skips,
            "book_lag_hist_le100_500_1500_5000_30000_more": self.fresh.lag_hist,
            "worst_book_lag_ms": self.fresh.worst_lag_ms,
            "worst_book_lag_at": qhsim_core::time::utc_stamp(self.fresh.worst_lag_at_ms),
        })
    }

    pub fn sigma(&self, index: u16) -> Option<f64> {
        self.vol.get(&index)?.sigma()
    }

    /// P(YES) of `market` from the prints delivered so far (None: rule not public yet,
    /// σ not warm — 300 prints —, no print, or the strategy's picture is stale).
    pub fn p_yes(&mut self, ctx: &Ctx, market: MarketId) -> Option<f64> {
        if !self.usable(ctx, market) {
            return None;
        }
        let meta = ctx.meta(market);
        let rule = meta.rule?;
        let close = meta.close_ms?;
        let decimals = meta.decimals?;
        let name = meta.index_id.as_deref()?;
        let index = ctx.registry.index_id(name)?;
        let sigma = self.sigma(index)?;
        let series = ctx.index(name)?;
        let now = ctx.now_ms();
        let (_, latest) = series.latest_until(now)?;
        let (count, sum) = series.window_until(close, now);
        let state = WindowState { now_ms: now, close_ms: close, in_window: (count as u32, sum as f64 / E10_SCALE as f64), latest: latest as f64 / E10_SCALE as f64, sigma, decimals };
        Some(p_yes(rule, &state))
    }

    /// The latest delivered print of the market's index (source ms, value).
    pub fn latest(&self, ctx: &Ctx, market: MarketId) -> Option<(i64, f64)> {
        let name = ctx.meta(market).index_id.as_deref()?;
        let (at, value, _) = ctx.index_last(name)?;
        Some((at, value as f64 / E10_SCALE as f64))
    }
}

/// The market's tick grid: its listing's `price_ranges`, else the family default (15m:
/// 0.001 outside 0.10–0.90, 0.01 inside; ladders: 0.01).
pub fn grid(meta: &MarketMeta) -> Vec<(Px, Px, Px)> {
    if !meta.price_ranges.is_empty() {
        return meta.price_ranges.iter().map(|range| (range.start, range.end, range.step)).collect();
    }
    match meta.family {
        Some(Family::Up15m) => vec![(0, 1000, 10), (1000, 9000, 100), (9000, 10_000, 10)],
        _ => vec![(0, 10_000, 100)],
    }
}

/// The tick (step) in force at `px` for a grid from `grid()`.
pub fn tick_in(grid: &[(Px, Px, Px)], px: Px) -> Px {
    grid.iter().find(|(start, end, _)| px >= *start && px <= *end).map(|(.., step)| *step).unwrap_or(100).max(10)
}

pub fn on_grid(meta: &MarketMeta, px: Px) -> bool {
    (1..10_000).contains(&px) && grid(meta).iter().any(|(start, end, step)| px >= *start && px <= *end && (px - start) % step == 0)
}

/// Largest on-grid price ≤ px (px may be any pip; the finest grid step is 10 pips).
pub fn snap_down(meta: &MarketMeta, px: Px) -> Option<Px> {
    let mut p = (px.min(9_999)).div_euclid(10) * 10;
    while p >= 10 {
        if on_grid(meta, p) {
            return Some(p);
        }
        p -= 10;
    }
    None
}

/// Smallest on-grid price ≥ px (px may be any pip).
pub fn snap_up(meta: &MarketMeta, px: Px) -> Option<Px> {
    let mut p = (px.max(1) + 9).div_euclid(10) * 10;
    while p <= 9_990 {
        if on_grid(meta, p) {
            return Some(p);
        }
        p += 10;
    }
    None
}

/// Largest on-grid price strictly below px.
pub fn tick_below(meta: &MarketMeta, px: Px) -> Option<Px> {
    snap_down(meta, px - 10)
}

/// Smallest on-grid price strictly above px.
pub fn tick_above(meta: &MarketMeta, px: Px) -> Option<Px> {
    snap_up(meta, px + 10)
}

/// The side to buy given P(YES), and that side's probability.
pub fn favored(p: f64) -> (Side, f64) {
    if p >= 0.5 {
        (Side::Bid, p)
    } else {
        (Side::Ask, 1.0 - p)
    }
}

/// Price paid per contract (pips) when buying `side` at YES price `px`.
pub fn paid(side: Side, px: Px) -> Px {
    match side {
        Side::Bid => px,
        Side::Ask => 10_000 - px,
    }
}

/// YES price at which buying `side` pays `paid` pips.
pub fn yes_px_for_paid(side: Side, paid: Px) -> Px {
    match side {
        Side::Bid => paid,
        Side::Ask => 10_000 - paid,
    }
}

/// The level a taker buying `side` hits (YES price, size).
pub fn best_to_take(book: &Book, side: Side) -> Option<(Px, Qty)> {
    match side {
        Side::Bid => book.best_ask(),
        Side::Ask => book.best_bid(),
    }
}

/// The level a maker buying `side` joins (YES price, size).
pub fn best_to_join(book: &Book, side: Side) -> Option<(Px, Qty)> {
    match side {
        Side::Bid => book.best_bid(),
        Side::Ask => book.best_ask(),
    }
}

/// One tick toward the opposite side from `px` for a maker buying `side` (improving the
/// quote), still strictly inside the spread; None if it would cross or leave the grid.
pub fn improve(meta: &MarketMeta, book: &Book, side: Side, px: Px) -> Option<Px> {
    match side {
        Side::Bid => {
            let candidate = tick_above(meta, px)?;
            (book.best_ask().is_none_or(|(ask, _)| candidate < ask)).then_some(candidate)
        }
        Side::Ask => {
            let candidate = tick_below(meta, px)?;
            (book.best_bid().is_none_or(|(bid, _)| candidate > bid)).then_some(candidate)
        }
    }
}

/// Kalshi taker fee per contract, in pips, at a paid price of `paid` pips: 0.07·P·(1−P).
pub fn taker_fee_pips(paid: Px) -> f64 {
    let p = paid as f64 / 10_000.0;
    0.07 * p * (1.0 - p) * 10_000.0
}

/// Cash and fill accounting every strategy reports.
#[derive(Default)]
pub struct Exposure {
    start: Option<Decimal>,
    min_cash: Option<Decimal>,
    pub fills: u64,
    pub maker_fills: u64,
    pub taker_fills: u64,
    pub contracts: Qty,
    pub placed: u64,
    pub rejected: HashMap<String, u64>,
    pub cancelled: u64,
    pub cancel_too_late: u64,
}

impl Exposure {
    pub fn on_start(&mut self, ctx: &Ctx) {
        self.start = Some(ctx.cash());
        self.min_cash = Some(ctx.cash());
    }

    pub fn placed(&mut self) {
        self.placed += 1;
    }

    pub fn on_order(&mut self, update: &OrderUpdate, ctx: &Ctx) {
        match update {
            OrderUpdate::Fill(fill) => {
                self.fills += 1;
                self.contracts += fill.qty;
                if fill.taker {
                    self.taker_fills += 1;
                } else {
                    self.maker_fills += 1;
                }
                let cash = ctx.cash();
                self.min_cash = Some(self.min_cash.map_or(cash, |m| m.min(cash)));
            }
            OrderUpdate::Rejected { reason, .. } => *self.rejected.entry(format!("{reason:?}")).or_default() += 1,
            OrderUpdate::Cancelled { .. } => self.cancelled += 1,
            OrderUpdate::CancelTooLate { .. } => self.cancel_too_late += 1,
            OrderUpdate::Accepted { .. } => {}
        }
    }

    /// Peak cash in use (start − lowest cash seen at a fill), dollars.
    pub fn peak_in_use(&self) -> f64 {
        match (self.start, self.min_cash) {
            (Some(start), Some(min)) => (start - min).try_into().unwrap_or(0.0),
            _ => 0.0,
        }
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "fills": self.fills,
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "contracts": self.contracts as f64 / 100.0,
            "orders_placed": self.placed,
            "rejected": self.rejected,
            "cancelled": self.cancelled,
            "cancel_too_late": self.cancel_too_late,
            "peak_cash_in_use": self.peak_in_use(),
        })
    }
}
