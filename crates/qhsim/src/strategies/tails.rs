//! Tail premium (sign chosen by parameter, decided by the data).
//!
//! Mechanism: far strikes are mispriced by lottery demand (tails too dear → sell them) or
//! by crash fear/neglect (tails too cheap → buy them). Every `recheck_s` seconds, for each
//! followed market whose time to close is within [`enter_to_s`, `enter_from_s`]:
//!
//! - `direction = "sell"`: when the model's p for a side is ≤ `p_tail` but that side's
//!   bid pays ≥ `min_price` (the market pays more for the unlikely side than the model
//!   says it is worth), sell it: buy the *other* side at 1 − bid (taker) or rest an ask one
//!   tick inside (maker). Profit = the premium collected; loss = 1 − premium if the tail
//!   happens.
//! - `direction = "buy"`: when the model's p for a side is ≥ market ask + `edge` with the
//!   ask ≤ `max_price` (a cheap tail the model values more), buy it.
//!
//! At most `max_open` positions per event (ladder) at a time, held to settlement.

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
    resting: Option<OrderId>,
    filled: bool,
}

pub struct Tails {
    families: Vec<Family>,
    sell: bool,
    taker: bool,
    enter_from_ms: i64,
    enter_to_ms: i64,
    recheck_us: i64,
    p_tail: f64,
    min_price: Px,
    edge: f64,
    max_price: Px,
    max_open: usize,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    order_market: HashMap<OrderId, MarketId>,
    open_by_event: HashMap<String, HashSet<MarketId>>,
    scans: u64,
    signals: u64,
    settled: u64,
}

impl Tails {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let direction = params.strings("direction", &["sell"])?;
        let sell = match direction.first().map(String::as_str) {
            Some("sell") | None => true,
            Some("buy") => false,
            Some(other) => anyhow::bail!("direction: {other:?} (sell, buy)"),
        };
        Ok(Self {
            families: common::families(params, "families", &["hourly"])?,
            sell,
            taker: params.bool("taker", true)?,
            enter_from_ms: (params.f64("enter_from_s", 3300.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 900.0)? * 1000.0) as i64,
            recheck_us: (params.f64("recheck_s", 15.0)? * 1_000_000.0) as i64,
            p_tail: params.f64("p_tail", 0.02)?,
            min_price: (params.f64("min_price", 0.04)? * 10_000.0).round() as Px,
            edge: params.f64("edge", 0.03)?,
            max_price: (params.f64("max_price", 0.10)? * 10_000.0).round() as Px,
            max_open: params.i64("max_open", 4)? as usize,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            order_market: HashMap::new(),
            open_by_event: HashMap::new(),
            scans: 0,
            signals: 0,
            settled: 0,
        })
    }

    fn scan(&mut self, ctx: &mut Ctx) {
        self.scans += 1;
        let now = ctx.now_ms();
        // (score, market, side to buy, YES px to send, taker?)
        let mut per_event: HashMap<String, Vec<(f64, MarketId, Side, Px)>> = HashMap::new();
        for market in 0..ctx.market_count() as MarketId {
            let meta = ctx.meta(market);
            if !self.interest(meta) {
                continue;
            }
            let Some(close) = meta.close_ms else { continue };
            let left = close - now;
            if !(self.enter_to_ms..=self.enter_from_ms).contains(&left) {
                if left < self.enter_to_ms {
                    if let Some(id) = self.states.get(&market).and_then(|state| state.resting) {
                        if ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                            ctx.cancel(id);
                        }
                    }
                }
                continue;
            }
            if self.states.get(&market).is_some_and(|state| state.filled || state.resting.is_some()) {
                continue;
            }
            let Some(p) = self.fairs.p_yes(ctx, market) else { continue };
            let Some(book) = ctx.book(market) else { continue };
            let event = meta.event.clone();
            // Both sides are candidates: YES (p) and NO (1 − p).
            for (side_of_tail, p_tail_side) in [(Side::Bid, p), (Side::Ask, 1.0 - p)] {
                if self.sell {
                    // Sell the tail side = buy the other side.
                    if p_tail_side > self.p_tail {
                        continue;
                    }
                    let Some((bid_px, _)) = common::best_to_join(book, side_of_tail) else { continue };
                    let premium = common::paid(side_of_tail, bid_px);
                    if premium < self.min_price {
                        continue;
                    }
                    let buy_side = side_of_tail.opposite();
                    // Taker: hit the tail's bid (pay 1 − premium for the other side). Maker:
                    // rest one tick inside the tail's bid as an ask on the tail (= a bid on
                    // the other side one tick better than the best).
                    let px = if self.taker { bid_px } else { common::improve(ctx.meta(market), book, buy_side, common::best_to_join(book, buy_side).map(|(px, _)| px).unwrap_or(bid_px)).unwrap_or(bid_px) };
                    let score = premium as f64 / 10_000.0 - p_tail_side;
                    per_event.entry(event.clone()).or_default().push((score, market, buy_side, px));
                } else {
                    // Buy the tail when the model says it is worth more than the ask.
                    if p_tail_side > 0.5 {
                        continue;
                    }
                    let Some((ask_px, _)) = common::best_to_take(book, side_of_tail) else { continue };
                    let paid = common::paid(side_of_tail, ask_px);
                    if paid > self.max_price {
                        continue;
                    }
                    let fee = if self.taker { common::taker_fee_pips(paid) / 10_000.0 } else { 0.0 };
                    let edge = p_tail_side - paid as f64 / 10_000.0 - fee;
                    if edge < self.edge {
                        continue;
                    }
                    let px = if self.taker { ask_px } else { common::best_to_join(book, side_of_tail).map(|(px, _)| px).unwrap_or(ask_px) };
                    per_event.entry(event.clone()).or_default().push((edge, market, side_of_tail, px));
                }
            }
        }
        for (event, mut candidates) in per_event {
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            let open = self.open_by_event.entry(event).or_default();
            for (score, market, side, px) in candidates {
                if open.len() >= self.max_open || open.contains(&market) {
                    continue;
                }
                self.signals += 1;
                let tif = if self.taker { Tif::Ioc } else { Tif::Gtc };
                if !(1..10_000).contains(&px) {
                    continue;
                }
                let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif, post_only: !self.taker, expire_ms: None, tag: if self.taker { 2 } else { 1 } });
                self.order_market.insert(id, market);
                self.exposure.placed();
                let state = self.states.entry(market).or_default();
                if !self.taker {
                    state.resting = Some(id);
                }
                open.insert(market);
                let ticker = ctx.ticker(market).to_owned();
                ctx.note(|| format!("tails: {} {ticker} {side:?} yes_px {px} score {score:.4}", if self.taker { "TAKE" } else { "REST" }));
            }
        }
    }
}

impl Strategy for Tails {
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
        let state = self.states.entry(market).or_default();
        if let OrderUpdate::Fill(_) = update {
            state.filled = true;
        }
        let done = match update {
            OrderUpdate::Rejected { .. } | OrderUpdate::Cancelled { .. } | OrderUpdate::CancelTooLate { .. } => true,
            OrderUpdate::Fill(_) => ctx.open_order(id).is_none(),
            OrderUpdate::Accepted { .. } => false,
        };
        if done {
            if state.resting == Some(id) {
                state.resting = None;
            }
            if !state.filled {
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
        out["signals"] = self.signals.into();
        out["markets_filled"] = self.states.values().filter(|state| state.filled).count().into();
        out["settlements"] = self.settled.into();
        out
    }
}
