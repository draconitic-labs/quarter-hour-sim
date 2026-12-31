//! Two-sided market making with inventory skew.
//!
//! Mechanism: earn the bid–ask spread from uninformed round-trips. Quote a YES bid at
//! fair − `half_spread` and a YES ask at fair + `half_spread` (post-only, on the grid,
//! never crossing the other side), skewed by −`skew` × inventory (contracts), while the
//! time to close is within [`enter_to_s`, `enter_from_s`] and the fair value is within
//! [`p_lo`, `p_hi`] (nothing to earn at the extremes). Stop adding to a side once
//! |inventory| ≥ `max_inv`. Requote when fair moves the target by ≥ `requote_ticks`
//! ticks, at most every `requote_s` seconds. Inventory left at `enter_to_s` is held to
//! settlement (`flatten = true` sells it at market instead).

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
    bid: Option<(OrderId, Px)>,
    ask: Option<(OrderId, Px)>,
    last_eval_us: i64,
    flattened: bool,
    placements: u32,
}

pub struct Mm {
    families: Vec<Family>,
    enter_from_ms: i64,
    enter_to_ms: i64,
    p_lo: f64,
    p_hi: f64,
    half_spread: f64,
    skew: f64,
    max_inv: Qty,
    requote_us: i64,
    requote_ticks: i64,
    flatten: bool,
    qty: Qty,
    max_placements: u32,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    active: HashSet<MarketId>,
    order_market: HashMap<OrderId, MarketId>,
    round_trips: u64,
    settled: u64,
}

impl Mm {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            enter_from_ms: (params.f64("enter_from_s", 840.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 60.0)? * 1000.0) as i64,
            p_lo: params.f64("p_lo", 0.10)?,
            p_hi: params.f64("p_hi", 0.90)?,
            half_spread: params.f64("half_spread", 0.03)?,
            skew: params.f64("skew", 0.01)?,
            max_inv: (params.f64("max_inv", 3.0)? * 100.0).round() as Qty,
            requote_us: (params.f64("requote_s", 2.0)? * 1_000_000.0) as i64,
            requote_ticks: params.i64("requote_ticks", 1)?,
            flatten: params.bool("flatten", false)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            max_placements: params.i64("max_placements", 400)? as u32,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            active: HashSet::new(),
            order_market: HashMap::new(),
            round_trips: 0,
            settled: 0,
        })
    }

    fn cancel(&mut self, market: MarketId, ctx: &mut Ctx, which: Side) {
        let Some(state) = self.states.get_mut(&market) else { return };
        let slot = match which {
            Side::Bid => state.bid,
            Side::Ask => state.ask,
        };
        if let Some((id, _)) = slot {
            if ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                ctx.cancel(id);
            }
        }
    }

    fn evaluate(&mut self, market: MarketId, ctx: &mut Ctx, force: bool) {
        let Some(close) = ctx.meta(market).close_ms else { return };
        let left = close - ctx.now_ms();
        if left <= 0 {
            self.active.remove(&market);
            return;
        }
        if left > self.enter_from_ms {
            return;
        }
        let now_us = ctx.now_us();
        {
            let state = self.states.entry(market).or_default();
            if !force && now_us - state.last_eval_us < self.requote_us {
                return;
            }
            state.last_eval_us = now_us;
        }
        let position = ctx.position(market);
        if left < self.enter_to_ms {
            self.cancel(market, ctx, Side::Bid);
            self.cancel(market, ctx, Side::Ask);
            self.active.remove(&market);
            if self.flatten && position != 0 && !self.states[&market].flattened {
                let Some(book) = ctx.book(market) else { return };
                let exit = if position > 0 { book.best_bid().map(|(px, _)| (Side::Ask, px)) } else { book.best_ask().map(|(px, _)| (Side::Bid, px)) };
                if let Some((side, px)) = exit {
                    self.states.get_mut(&market).expect("state").flattened = true;
                    if !(1..10_000).contains(&px) {
                        return;
                    }
                    let id = ctx.place(OrderRequest { market, side, px, qty: position.abs(), tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 3 });
                    self.order_market.insert(id, market);
                    self.exposure.placed();
                }
            }
            return;
        }
        self.active.insert(market);
        let Some(p) = self.fairs.p_yes(ctx, market) else { return };
        if !(self.p_lo..=self.p_hi).contains(&p) {
            self.cancel(market, ctx, Side::Bid);
            self.cancel(market, ctx, Side::Ask);
            return;
        }
        let Some(book) = ctx.book(market) else { return };
        let meta: &MarketMeta = ctx.meta(market);
        let inv = position as f64 / 100.0;
        let centre = p - self.skew * inv;
        let bid_target = ((centre - self.half_spread) * 10_000.0).floor() as Px;
        let ask_target = ((centre + self.half_spread) * 10_000.0).ceil() as Px;
        let mut bid_px = common::snap_down(meta, bid_target);
        let mut ask_px = common::snap_up(meta, ask_target);
        if let (Some(b), Some((ask, _))) = (bid_px, book.best_ask()) {
            if b >= ask {
                bid_px = common::tick_below(meta, ask);
            }
        }
        if let (Some(a), Some((bid, _))) = (ask_px, book.best_bid()) {
            if a <= bid {
                ask_px = common::tick_above(meta, bid);
            }
        }
        let grid = common::grid(meta);
        let want_bid = position < self.max_inv;
        let want_ask = position > -self.max_inv;
        let plan = [(Side::Bid, want_bid, bid_px), (Side::Ask, want_ask, ask_px)];
        for (side, want, px) in plan {
            let state = self.states.get_mut(&market).expect("state");
            let slot = match side {
                Side::Bid => state.bid,
                Side::Ask => state.ask,
            };
            match (want, px, slot) {
                (false, _, Some(_)) | (true, None, Some(_)) => self.cancel(market, ctx, side),
                (true, Some(px), Some((id, rest_px))) => {
                    let tick = common::tick_in(&grid, rest_px);
                    if (rest_px - px).abs() >= self.requote_ticks * tick && ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                        ctx.cancel(id);
                    }
                }
                (true, Some(px), None) => {
                    if state.placements >= self.max_placements || !(1..10_000).contains(&px) {
                        continue;
                    }
                    if !(1..10_000).contains(&px) {
                        continue;
                    }
                    let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif: Tif::Gtc, post_only: true, expire_ms: None, tag: 1 });
                    state.placements += 1;
                    match side {
                        Side::Bid => state.bid = Some((id, px)),
                        Side::Ask => state.ask = Some((id, px)),
                    }
                    self.order_market.insert(id, market);
                    self.exposure.placed();
                }
                _ => {}
            }
        }
    }
}

impl Strategy for Mm {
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
        if let OrderUpdate::Fill(fill) = update {
            // A fill that reduces inventory completes a round trip.
            let position = ctx.position(market);
            let before = match fill.side {
                Side::Bid => position - fill.qty,
                Side::Ask => position + fill.qty,
            };
            if before.signum() != 0 && position.abs() < before.abs() {
                self.round_trips += 1;
            }
        }
        let done = match update {
            OrderUpdate::Rejected { .. } | OrderUpdate::Cancelled { .. } | OrderUpdate::CancelTooLate { .. } => true,
            OrderUpdate::Fill(_) => ctx.open_order(id).is_none(),
            OrderUpdate::Accepted { .. } => false,
        };
        if done {
            let state = self.states.entry(market).or_default();
            if state.bid.is_some_and(|(b, _)| b == id) {
                state.bid = None;
            }
            if state.ask.is_some_and(|(a, _)| a == id) {
                state.ask = None;
            }
            self.order_market.remove(&id);
            self.evaluate(market, ctx, true);
        }
    }

    fn on_settlement(&mut self, _settlement: &Settlement, _ctx: &mut Ctx) {
        self.settled += 1;
    }

    fn summary(&self) -> serde_json::Value {
        let mut out = self.exposure.json();
        out["freshness"] = self.fairs.json();
        out["round_trips"] = self.round_trips.into();
        out["settlements"] = self.settled.into();
        out
    }
}
