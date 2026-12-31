//! Early deep-in-the-money carry (term / jump premium).
//!
//! Mechanism: strikes the index-path model puts at p ≥ `min_p` trade below 1 for tens of
//! minutes before close because holders bear jump risk and tie up capital. Scan every
//! followed ladder (and 15-minute market) every `recheck_s` seconds while the time to
//! close is within [`enter_to_s`, `enter_from_s`]; buy the favoured side of the strikes
//! with the largest edge (model p − price paid), as maker (post-only at the best bid,
//! capped at `max_px`) or taker (IOC at the ask, if the edge survives the fee), at most
//! `max_open` positions per event (ladder) at a time. Hold to settlement; a resting order
//! is cancelled if its p falls below `exit_p`.
//!
//! Parameters: `families` (["hourly"]), `enter_from_s` (3300), `enter_to_s` (600),
//! `recheck_s` (10), `min_p` (0.99), `max_px` (0.98), `buffer` (0.0), `maker` (true),
//! `taker` (false), `max_open` (3), `exit_p` (0.97), `qty` (1.0).

use std::collections::{HashMap, HashSet};

use qhsim_core::{
    book::Side,
    market::{Family, MarketMeta},
    units::{Px, Qty},
};

use super::{common, Params};
use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::{MarketId, OrderId, OrderRequest, OrderUpdate, Settlement, Tif},
};

const TICK: u64 = 1;

#[derive(Default)]
struct MState {
    resting: Option<(OrderId, Side, Px)>,
    filled: Qty,
}

pub struct Carry {
    families: Vec<Family>,
    enter_from_ms: i64,
    enter_to_ms: i64,
    recheck_us: i64,
    min_p: f64,
    max_px: Px,
    /// Lowest price paid worth resting at (placeholder quotes far below fair never fill).
    min_px: Px,
    /// Rest at the cap (or one tick inside the opposite best) instead of merely joining
    /// a best bid far below fair.
    improve_to_cap: bool,
    buffer: f64,
    maker: bool,
    taker: bool,
    max_open: usize,
    exit_p: f64,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    order_market: HashMap<OrderId, MarketId>,
    /// Markets of each event that currently hold a position or a resting order.
    open_by_event: HashMap<String, HashSet<MarketId>>,
    scans: u64,
    candidates: u64,
    settled: u64,
}

impl Carry {
    /// The YES price to rest at for a maker buying `side`: the cap (or one tick inside the
    /// opposite best when the cap would cross), never below the current best bid of that
    /// side; None when the price paid would be below `min_px` or off the book.
    fn maker_px(max_px: Px, min_px: Px, improve_to_cap: bool, meta: &MarketMeta, book: &qhsim_core::book::Book, side: Side) -> Option<Px> {
        let (join_px, _) = common::best_to_join(book, side)?;
        let cap_yes = common::yes_px_for_paid(side, max_px);
        let cap_yes = match side {
            Side::Bid => common::snap_down(meta, cap_yes),
            Side::Ask => common::snap_up(meta, cap_yes),
        }?;
        let mut px = if improve_to_cap {
            match side {
                Side::Bid => join_px.max(cap_yes),
                Side::Ask => join_px.min(cap_yes),
            }
        } else {
            match side {
                Side::Bid => join_px.min(cap_yes),
                Side::Ask => join_px.max(cap_yes),
            }
        };
        match side {
            Side::Bid => {
                if let Some((ask, _)) = book.best_ask() {
                    if px >= ask {
                        px = common::tick_below(meta, ask)?;
                    }
                }
            }
            Side::Ask => {
                if let Some((bid, _)) = book.best_bid() {
                    if px <= bid {
                        px = common::tick_above(meta, bid)?;
                    }
                }
            }
        }
        let paid = common::paid(side, px);
        (paid >= min_px && paid <= max_px && (1..10_000).contains(&px)).then_some(px)
    }

    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            families: common::families(params, "families", &["hourly"])?,
            enter_from_ms: (params.f64("enter_from_s", 3300.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 600.0)? * 1000.0) as i64,
            recheck_us: (params.f64("recheck_s", 10.0)? * 1_000_000.0) as i64,
            min_p: params.f64("min_p", 0.99)?,
            max_px: (params.f64("max_px", 0.98)? * 10_000.0).round() as Px,
            min_px: (params.f64("min_px", 0.90)? * 10_000.0).round() as Px,
            improve_to_cap: params.bool("improve_to_cap", true)?,
            buffer: params.f64("buffer", 0.0)?,
            maker: params.bool("maker", true)?,
            taker: params.bool("taker", false)?,
            max_open: params.i64("max_open", 3)? as usize,
            exit_p: params.f64("exit_p", 0.97)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            order_market: HashMap::new(),
            open_by_event: HashMap::new(),
            scans: 0,
            candidates: 0,
            settled: 0,
        })
    }

    fn scan(&mut self, ctx: &mut Ctx) {
        self.scans += 1;
        let now = ctx.now_ms();
        // Candidates per event: (edge, market, side, p).
        let mut per_event: HashMap<String, Vec<(f64, MarketId, Side, f64)>> = HashMap::new();
        for market in 0..ctx.market_count() as MarketId {
            let meta = ctx.meta(market);
            if !self.interest(meta) {
                continue;
            }
            let Some(close) = meta.close_ms else { continue };
            let left = close - now;
            let in_window = (self.enter_to_ms..=self.enter_from_ms).contains(&left);
            // Resting orders: cancel when the edge is gone (also outside the window).
            if let Some((id, side, _)) = self.states.get(&market).and_then(|state| state.resting) {
                if let Some(p) = self.fairs.p_yes(ctx, market) {
                    let (fav, p_side) = common::favored(p);
                    if (fav != side || p_side < self.exit_p || left <= 0) && ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                        ctx.cancel(id);
                        let ticker = ctx.ticker(market).to_owned();
                        ctx.note(|| format!("carry: cancel {} p {p_side:.4}", ticker));
                    }
                }
                continue;
            }
            if !in_window || self.states.get(&market).is_some_and(|state| state.filled > 0) {
                continue;
            }
            let Some(p) = self.fairs.p_yes(ctx, market) else { continue };
            let (side, p_side) = common::favored(p);
            if p_side < self.min_p {
                continue;
            }
            let Some(book) = ctx.book(market) else { continue };
            let px = if self.taker {
                match common::best_to_take(book, side) {
                    Some((px, _)) if common::paid(side, px) <= self.max_px => px,
                    _ => continue,
                }
            } else {
                match Self::maker_px(self.max_px, self.min_px, self.improve_to_cap, meta, book, side) {
                    Some(px) => px,
                    None => continue,
                }
            };
            let paid = common::paid(side, px);
            let fee = if self.taker { common::taker_fee_pips(paid) / 10_000.0 } else { 0.0 };
            let edge = p_side - paid as f64 / 10_000.0 - fee - self.buffer;
            if edge > 0.0 {
                per_event.entry(meta.event.clone()).or_default().push((edge, market, side, p_side));
            }
        }
        for (event, mut candidates) in per_event {
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            let open = self.open_by_event.entry(event.clone()).or_default();
            for (edge, market, side, p_side) in candidates {
                if open.len() >= self.max_open {
                    break;
                }
                self.candidates += 1;
                let meta = ctx.meta(market);
                let Some(book) = ctx.book(market) else { continue };
                let left = meta.close_ms.unwrap_or(now) - now;
                if !self.taker && !self.maker {
                    break;
                }
                if self.taker {
                    let Some((ask_px, _)) = common::best_to_take(book, side) else { continue };
                    if common::paid(side, ask_px) > self.max_px {
                        continue;
                    }
                    if !(1..10_000).contains(&ask_px) {
                        continue;
                    }
                    let id = ctx.place(OrderRequest { market, side, px: ask_px, qty: self.qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 2 });
                    self.order_market.insert(id, market);
                    self.exposure.placed();
                    self.states.entry(market).or_default();
                    open.insert(market);
                    let ticker = ctx.ticker(market).to_owned();
                    ctx.note(|| format!("carry: TAKE {} {:?} yes_px {ask_px} p {p_side:.4} edge {edge:.4} left {left} ms", ticker, side));
                } else {
                    let Some(px) = Self::maker_px(self.max_px, self.min_px, self.improve_to_cap, meta, book, side) else { continue };
                    if !(1..10_000).contains(&px) {
                        continue;
                    }
                    let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif: Tif::Gtc, post_only: true, expire_ms: None, tag: 1 });
                    self.order_market.insert(id, market);
                    self.exposure.placed();
                    self.states.entry(market).or_default().resting = Some((id, side, px));
                    open.insert(market);
                    let ticker = ctx.ticker(market).to_owned();
                    ctx.note(|| format!("carry: REST {} {:?} yes_px {px} p {p_side:.4} edge {edge:.4} left {left} ms", ticker, side));
                }
            }
        }
    }
}

impl Strategy for Carry {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family.is_some_and(|family| self.families.contains(&family))
    }

    fn on_start(&mut self, ctx: &mut Ctx) {
        self.exposure.on_start(ctx);
        ctx.timer_at(ctx.now_us() + self.recheck_us, TICK);
    }

    fn on_event(&mut self, event: &Event, ctx: &mut Ctx) {
        match event {
            Event::Index { index, src_ms, value } => self.fairs.observe(*index, *src_ms, *value),
            Event::Book { market, exchange_ms } => self.fairs.on_book(*market, *exchange_ms, ctx.now_ms()),
            _ => {}
        }
    }

    fn on_timer(&mut self, tag: u64, ctx: &mut Ctx) {
        if tag == TICK {
            self.scan(ctx);
            ctx.timer_at(ctx.now_us() + self.recheck_us, TICK);
        }
    }

    fn on_order(&mut self, update: &OrderUpdate, ctx: &mut Ctx) {
        self.exposure.on_order(update, ctx);
        let id = match update {
            OrderUpdate::Accepted { id, .. } | OrderUpdate::Rejected { id, .. } | OrderUpdate::Cancelled { id, .. } | OrderUpdate::CancelTooLate { id } => *id,
            OrderUpdate::Fill(fill) => fill.id,
        };
        let Some(market) = self.order_market.get(&id).copied() else { return };
        let event = ctx.meta(market).event.clone();
        if let OrderUpdate::Fill(fill) = update {
            self.states.entry(market).or_default().filled += fill.qty;
        }
        let done = match update {
            OrderUpdate::Rejected { .. } | OrderUpdate::Cancelled { .. } | OrderUpdate::CancelTooLate { .. } => true,
            OrderUpdate::Fill(_) => ctx.open_order(id).is_none(),
            OrderUpdate::Accepted { .. } => false,
        };
        if done {
            let state = self.states.entry(market).or_default();
            if state.resting.is_some_and(|(rest, ..)| rest == id) {
                state.resting = None;
            }
            // A position keeps its slot until settlement; an unfilled order frees it.
            if state.filled == 0 {
                if let Some(open) = self.open_by_event.get_mut(&event) {
                    open.remove(&market);
                }
            }
            self.order_market.remove(&id);
        }
    }

    fn on_settlement(&mut self, settlement: &Settlement, ctx: &mut Ctx) {
        self.settled += 1;
        let event = ctx.meta(settlement.market).event.clone();
        if let Some(open) = self.open_by_event.get_mut(&event) {
            open.remove(&settlement.market);
        }
    }

    fn summary(&self) -> serde_json::Value {
        let mut out = self.exposure.json();
        out["freshness"] = self.fairs.json();
        out["scans"] = self.scans.into();
        out["candidates"] = self.candidates.into();
        out["markets_filled"] = self.states.values().filter(|state| state.filled > 0).count().into();
        out["settlements"] = self.settled.into();
        out
    }
}
