//! Early one-sided fair-value maker (queue priority).
//!
//! Mechanism: a fair value from the index path (the same window arithmetic as the lock,
//! minutes before close) beats the resting quotes; rest on the favoured side at
//! fair − `margin` while the time to close is within [`enter_to_s`, `enter_from_s`] and
//! the favoured side's p is within [`p_min`, `p_max`] (the mid-probability band; the
//! deep-in-the-money band belongs to approaches 1 and 2). Earn the spread plus the model
//! edge from noise flow, and hold queue priority when the lock forms later. One position
//! per market, held to settlement; optional stop (`stop_p`): flatten at market when the
//! model's p for our side falls below it.
//!
//! `placement`: "join" rests at the best bid when that already pays ≤ target, else at the
//! target (deeper in the book); "target" rests exactly at the target even inside the
//! spread (never crossing). Requotes when the target moves ≥ `requote_ticks` ticks, at
//! most every `requote_s` seconds.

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

#[derive(Default)]
struct MState {
    resting: Option<(OrderId, Side, Px)>,
    placements: u32,
    last_eval_us: i64,
    stopped: bool,
    filled: bool,
}

pub struct Early {
    families: Vec<Family>,
    enter_from_ms: i64,
    enter_to_ms: i64,
    p_min: f64,
    p_max: f64,
    margin: f64,
    join: bool,
    requote_us: i64,
    requote_ticks: i64,
    stop_p: f64,
    qty: Qty,
    max_placements: u32,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    active: HashSet<MarketId>,
    order_market: HashMap<OrderId, MarketId>,
    stops: u64,
    settled: u64,
}

impl Early {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let placement = params.strings("placement", &["join"])?;
        let join = match placement.first().map(String::as_str) {
            Some("join") | None => true,
            Some("target") => false,
            Some(other) => anyhow::bail!("placement: {other:?} (join, target)"),
        };
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            enter_from_ms: (params.f64("enter_from_s", 600.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 120.0)? * 1000.0) as i64,
            p_min: params.f64("p_min", 0.60)?,
            p_max: params.f64("p_max", 0.97)?,
            margin: params.f64("margin", 0.03)?,
            join,
            requote_us: (params.f64("requote_s", 5.0)? * 1_000_000.0) as i64,
            requote_ticks: params.i64("requote_ticks", 2)?,
            stop_p: params.f64("stop_p", 0.0)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            max_placements: params.i64("max_placements", 30)? as u32,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            active: HashSet::new(),
            order_market: HashMap::new(),
            stops: 0,
            settled: 0,
        })
    }

    fn cancel_resting(&mut self, market: MarketId, ctx: &mut Ctx, why: &str) {
        if let Some((id, ..)) = self.states.get(&market).and_then(|state| state.resting) {
            if ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                ctx.cancel(id);
                let ticker = ctx.ticker(market).to_owned();
                ctx.note(|| format!("early: cancel {ticker} ({why})"));
            }
        }
    }

    fn evaluate(&mut self, market: MarketId, ctx: &mut Ctx, force: bool) {
        let Some(close) = ctx.meta(market).close_ms else { return };
        let now_ms = ctx.now_ms();
        let left = close - now_ms;
        if left <= 0 {
            self.active.remove(&market);
            return;
        }
        if left > self.enter_from_ms {
            return;
        }
        let state = self.states.entry(market).or_default();
        if !force && ctx.now_us() - state.last_eval_us < self.requote_us {
            return;
        }
        state.last_eval_us = ctx.now_us();
        let Some(p) = self.fairs.p_yes(ctx, market) else { return };
        let position = ctx.position(market);
        // A position: only the stop applies.
        if position != 0 {
            let p_ours = if position > 0 { p } else { 1.0 - p };
            if self.stop_p > 0.0 && p_ours < self.stop_p && !state.stopped {
                let Some(book) = ctx.book(market) else { return };
                let exit = if position > 0 { book.best_bid().map(|(px, _)| (Side::Ask, px)) } else { book.best_ask().map(|(px, _)| (Side::Bid, px)) };
                if let Some((side, px)) = exit {
                    state.stopped = true;
                    self.stops += 1;
                    if !(1..10_000).contains(&px) {
                        return;
                    }
                    let id = ctx.place(OrderRequest { market, side, px, qty: position.abs(), tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 3 });
                    self.order_market.insert(id, market);
                    self.exposure.placed();
                    let ticker = ctx.ticker(market).to_owned();
                    ctx.note(|| format!("early: STOP {ticker} p_ours {p_ours:.3} at {px}"));
                }
            }
            self.active.remove(&market);
            return;
        }
        if state.filled {
            return;
        }
        self.active.insert(market);
        let (side, p_side) = common::favored(p);
        if left < self.enter_to_ms || !(self.p_min..=self.p_max).contains(&p_side) {
            self.cancel_resting(market, ctx, "out of band");
            if left < self.enter_to_ms {
                self.active.remove(&market);
            }
            return;
        }
        let Some(book) = ctx.book(market) else { return };
        let meta: &MarketMeta = ctx.meta(market);
        let target_paid = ((p_side - self.margin) * 10_000.0).floor() as Px;
        if target_paid < 100 {
            return;
        }
        let target_px = common::yes_px_for_paid(side, target_paid);
        let mut px = match side {
            Side::Bid => common::snap_down(meta, target_px),
            Side::Ask => common::snap_up(meta, target_px),
        }
        .unwrap_or(target_px);
        if self.join {
            if let Some((best, _)) = common::best_to_join(book, side) {
                px = match side {
                    Side::Bid => px.min(best),
                    Side::Ask => px.max(best),
                };
            }
        }
        // Never cross the other side.
        match side {
            Side::Bid => {
                if let Some((ask, _)) = book.best_ask() {
                    if px >= ask {
                        px = common::tick_below(meta, ask).unwrap_or(px);
                    }
                }
            }
            Side::Ask => {
                if let Some((bid, _)) = book.best_bid() {
                    if px <= bid {
                        px = common::tick_above(meta, bid).unwrap_or(px);
                    }
                }
            }
        }
        let state = self.states.get_mut(&market).expect("state");
        if let Some((id, rest_side, rest_px)) = state.resting {
            let tick = meta.tick_at(rest_px).unwrap_or(100).max(10);
            let moved = rest_side != side || (rest_px - px).abs() >= self.requote_ticks * tick;
            if moved && ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                ctx.cancel(id);
                let ticker = ctx.ticker(market).to_owned();
                ctx.note(|| format!("early: requote {ticker} {rest_px} -> {px}"));
            }
            return;
        }
        if state.placements >= self.max_placements {
            return;
        }
        if !(1..10_000).contains(&px) {
            return;
        }
        let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif: Tif::Gtc, post_only: true, expire_ms: None, tag: 1 });
        state.placements += 1;
        state.resting = Some((id, side, px));
        self.order_market.insert(id, market);
        self.exposure.placed();
        let ticker = ctx.ticker(market).to_owned();
        ctx.note(|| format!("early: REST {ticker} {side:?} yes_px {px} p_side {p_side:.3} left {left} ms"));
    }
}

impl Strategy for Early {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family.is_some_and(|family| self.families.contains(&family))
    }

    fn on_start(&mut self, ctx: &mut Ctx) {
        self.exposure.on_start(ctx);
    }

    fn on_event(&mut self, event: &Event, ctx: &mut Ctx) {
        match event {
            Event::Book { market, exchange_ms } => {
                self.fairs.on_book(*market, *exchange_ms, ctx.now_ms());
                self.evaluate(*market, ctx, false)
            }
            Event::Index { index, src_ms, value } => {
                self.fairs.observe(*index, *src_ms, *value);
                let name = ctx.index_name(*index).to_owned();
                let due: Vec<MarketId> = self.active.iter().copied().filter(|market| ctx.meta(*market).index_id.as_deref() == Some(name.as_str())).collect();
                for market in due {
                    self.evaluate(market, ctx, false);
                }
            }
            _ => {}
        }
    }

    fn on_order(&mut self, update: &OrderUpdate, ctx: &mut Ctx) {
        self.exposure.on_order(update, ctx);
        let id = match update {
            OrderUpdate::Accepted { id, .. } | OrderUpdate::Rejected { id, .. } | OrderUpdate::Cancelled { id, .. } | OrderUpdate::CancelTooLate { id } => *id,
            OrderUpdate::Fill(fill) => fill.id,
        };
        let Some(market) = self.order_market.get(&id).copied() else { return };
        let state = self.states.entry(market).or_default();
        if let OrderUpdate::Fill(fill) = update {
            if fill.tag == 1 {
                state.filled = true;
            }
        }
        let done = match update {
            OrderUpdate::Rejected { .. } | OrderUpdate::Cancelled { .. } | OrderUpdate::CancelTooLate { .. } => true,
            OrderUpdate::Fill(_) => ctx.open_order(id).is_none(),
            OrderUpdate::Accepted { .. } => false,
        };
        if done {
            if state.resting.is_some_and(|(rest, ..)| rest == id) {
                state.resting = None;
            }
            self.order_market.remove(&id);
            // Re-evaluate at once after a requote cancel (the next book event would also do).
            if matches!(update, OrderUpdate::Cancelled { .. }) && !state.filled {
                self.evaluate(market, ctx, true);
            }
        }
    }

    fn on_settlement(&mut self, _settlement: &Settlement, _ctx: &mut Ctx) {
        self.settled += 1;
    }

    fn summary(&self) -> serde_json::Value {
        let mut out = self.exposure.json();
        out["freshness"] = self.fairs.json();
        out["stops"] = self.stops.into();
        out["markets_filled"] = self.states.values().filter(|state| state.filled).count().into();
        out["settlements"] = self.settled.into();
        out
    }
}
