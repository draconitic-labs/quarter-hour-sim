//! Demand-shock liquidity provision (dislocations).
//!
//! Mechanism: takers who must trade now push a price past the model's fair value;
//! providing liquidity to them earns the liquidity premium. Two ways, chosen by `mode`:
//!
//! - `"taker"`: when the favoured side's ask pays ≤ p_side − `shock_edge` (the market is
//!   dislocated against the fair value), buy it at once with an IOC (reacting to every
//!   book change and trade print the feed delivers).
//! - `"stink"`: rest a post-only bid on the favoured side at p_side − `stink_depth`,
//!   requoted as the fair moves, so that a sweep fills it.
//!
//! Both while the time to close is within [`enter_to_s`, `enter_from_s`] and p_side ≥
//! `p_min`. Positions are held to settlement, or sold back when the favoured side's bid
//! recovers to p_side − `take_profit` (`take_profit` > 0). One entry per market.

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
    entered: bool,
    exited: bool,
    placements: u32,
    last_eval_us: i64,
}

pub struct Shock {
    families: Vec<Family>,
    taker: bool,
    enter_from_ms: i64,
    enter_to_ms: i64,
    p_min: f64,
    shock_edge: f64,
    stink_depth: f64,
    take_profit: f64,
    max_px: Px,
    requote_us: i64,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    active: HashSet<MarketId>,
    order_market: HashMap<OrderId, MarketId>,
    signals: u64,
    exits: u64,
    settled: u64,
}

impl Shock {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let mode = params.strings("mode", &["taker"])?;
        let taker = match mode.first().map(String::as_str) {
            Some("taker") | None => true,
            Some("stink") => false,
            Some(other) => anyhow::bail!("mode: {other:?} (taker, stink)"),
        };
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            taker,
            enter_from_ms: (params.f64("enter_from_s", 600.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 2.0)? * 1000.0) as i64,
            p_min: params.f64("p_min", 0.70)?,
            shock_edge: params.f64("shock_edge", 0.08)?,
            stink_depth: params.f64("stink_depth", 0.12)?,
            take_profit: params.f64("take_profit", 0.0)?,
            max_px: (params.f64("max_px", 0.95)? * 10_000.0).round() as Px,
            requote_us: (params.f64("requote_s", 2.0)? * 1_000_000.0) as i64,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            active: HashSet::new(),
            order_market: HashMap::new(),
            signals: 0,
            exits: 0,
            settled: 0,
        })
    }

    fn evaluate(&mut self, market: MarketId, ctx: &mut Ctx) {
        let Some(close) = ctx.meta(market).close_ms else { return };
        let left = close - ctx.now_ms();
        if left <= 0 || left > self.enter_from_ms {
            self.active.remove(&market);
            return;
        }
        self.active.insert(market);
        let Some(p) = self.fairs.p_yes(ctx, market) else { return };
        let Some(book) = ctx.book(market) else { return };
        let position = ctx.position(market);
        let state = self.states.entry(market).or_default();
        // Exit: sell back when the favoured side's bid has recovered.
        if position != 0 {
            if self.take_profit > 0.0 && !state.exited {
                let (p_ours, exit) = if position > 0 { (p, book.best_bid().map(|(px, _)| (Side::Ask, px, px))) } else { (1.0 - p, book.best_ask().map(|(px, _)| (Side::Bid, px, 10_000 - px))) };
                if let Some((side, px, recv)) = exit {
                    if recv as f64 / 10_000.0 >= p_ours - self.take_profit {
                        state.exited = true;
                        self.exits += 1;
                        if !(1..10_000).contains(&px) {
                            return;
                        }
                        let id = ctx.place(OrderRequest { market, side, px, qty: position.abs(), tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 3 });
                        self.order_market.insert(id, market);
                        self.exposure.placed();
                        let ticker = ctx.ticker(market).to_owned();
                        ctx.note(|| format!("shock: EXIT {ticker} receive {recv} p_ours {p_ours:.3}"));
                    }
                }
            }
            return;
        }
        if state.entered || left < self.enter_to_ms {
            if left < self.enter_to_ms {
                if let Some((id, ..)) = state.resting {
                    if ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                        ctx.cancel(id);
                    }
                }
            }
            return;
        }
        let (side, p_side) = common::favored(p);
        let meta: &MarketMeta = ctx.meta(market);
        if self.taker {
            if p_side < self.p_min {
                return;
            }
            let Some((ask_px, _)) = common::best_to_take(book, side) else { return };
            let paid = common::paid(side, ask_px);
            let edge = p_side - paid as f64 / 10_000.0 - common::taker_fee_pips(paid) / 10_000.0;
            if paid <= self.max_px && edge >= self.shock_edge {
                self.signals += 1;
                state.entered = true;
                state.placements += 1;
                if !(1..10_000).contains(&ask_px) {
                    return;
                }
                let id = ctx.place(OrderRequest { market, side, px: ask_px, qty: self.qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 2 });
                self.order_market.insert(id, market);
                self.exposure.placed();
                let ticker = ctx.ticker(market).to_owned();
                ctx.note(|| format!("shock: TAKE {ticker} {side:?} yes_px {ask_px} paid {paid} p_side {p_side:.3} edge {edge:.3} left {left} ms"));
            }
            return;
        }
        // Stink bid: rest deep below the fair value of the favoured side.
        if ctx.now_us() - state.last_eval_us < self.requote_us {
            return;
        }
        state.last_eval_us = ctx.now_us();
        if p_side < self.p_min {
            if let Some((id, ..)) = state.resting {
                if ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                    ctx.cancel(id);
                }
            }
            return;
        }
        let target_paid = ((p_side - self.stink_depth) * 10_000.0).floor() as Px;
        if target_paid < 100 {
            return;
        }
        let target_px = common::yes_px_for_paid(side, target_paid);
        let mut px = match side {
            Side::Bid => common::snap_down(meta, target_px),
            Side::Ask => common::snap_up(meta, target_px),
        }
        .unwrap_or(target_px);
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
        if let Some((id, rest_side, rest_px)) = state.resting {
            let tick = meta.tick_at(rest_px).unwrap_or(100).max(10);
            if (rest_side != side || (rest_px - px).abs() >= 2 * tick) && ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                ctx.cancel(id);
            }
            return;
        }
        if state.placements >= 60 {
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
    }
}

impl Strategy for Shock {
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
                self.evaluate(*market, ctx)
            }
            Event::Trade { market, .. } => self.evaluate(*market, ctx),
            Event::Index { index, src_ms, value } => {
                self.fairs.observe(*index, *src_ms, *value);
                let name = ctx.index_name(*index).to_owned();
                let due: Vec<MarketId> = self.active.iter().copied().filter(|market| ctx.meta(*market).index_id.as_deref() == Some(name.as_str())).collect();
                for market in due {
                    self.evaluate(market, ctx);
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
                state.entered = true;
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
        }
    }

    fn on_settlement(&mut self, _settlement: &Settlement, _ctx: &mut Ctx) {
        self.settled += 1;
    }

    fn summary(&self) -> serde_json::Value {
        let mut out = self.exposure.json();
        out["freshness"] = self.fairs.json();
        out["signals"] = self.signals.into();
        out["exits"] = self.exits.into();
        out["markets_entered"] = self.states.values().filter(|state| state.entered).count().into();
        out["settlements"] = self.settled.into();
        out
    }
}
