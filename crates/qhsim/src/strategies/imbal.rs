//! Book-imbalance signal.
//!
//! Mechanism: the queue imbalance at the top of the book predicts the next price move
//! (the queue-reactive core of the fitted generator). Imbalance I = (B − A) / (B + A)
//! over the best `levels` levels' sizes (B = YES bids, A = YES asks). When I ≥ `theta`
//! buy YES at the ask (IOC); when I ≤ −`theta` buy NO (sell YES at the bid). Only while
//! the time to close is within [`enter_to_s`, `enter_from_s`], the mid is within
//! [`p_lo`, `p_hi`] and the spread ≤ `max_spread`. Hold `hold_s` seconds, then sell at
//! the bid (`0`: to settlement). One entry per market per `cooldown_s`. With
//! `with_model = true` the trade is skipped when the model's fair value disagrees with
//! the imbalance's direction by more than `model_tol`.

use std::collections::HashMap;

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
    last_entry_ms: i64,
    entries: u32,
}

pub struct Imbal {
    families: Vec<Family>,
    enter_from_ms: i64,
    enter_to_ms: i64,
    levels: usize,
    theta: f64,
    p_lo: f64,
    p_hi: f64,
    max_spread: Px,
    hold_us: i64,
    cooldown_ms: i64,
    with_model: bool,
    model_tol: f64,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    order_market: HashMap<OrderId, MarketId>,
    signals: u64,
    exits: u64,
    settled: u64,
}

impl Imbal {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            enter_from_ms: (params.f64("enter_from_s", 840.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 90.0)? * 1000.0) as i64,
            levels: params.i64("levels", 1)? as usize,
            theta: params.f64("theta", 0.7)?,
            p_lo: params.f64("p_lo", 0.15)?,
            p_hi: params.f64("p_hi", 0.85)?,
            max_spread: (params.f64("max_spread", 0.03)? * 10_000.0).round() as Px,
            hold_us: (params.f64("hold_s", 20.0)? * 1_000_000.0) as i64,
            cooldown_ms: (params.f64("cooldown_s", 60.0)? * 1000.0) as i64,
            with_model: params.bool("with_model", false)?,
            model_tol: params.f64("model_tol", 0.03)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            order_market: HashMap::new(),
            signals: 0,
            exits: 0,
            settled: 0,
        })
    }

    fn evaluate(&mut self, market: MarketId, ctx: &mut Ctx) {
        let Some(close) = ctx.meta(market).close_ms else { return };
        let now_ms = ctx.now_ms();
        let left = close - now_ms;
        if left <= 0 || left > self.enter_from_ms || left < self.enter_to_ms {
            return;
        }
        if ctx.position(market) != 0 || self.states.get(&market).is_some_and(|state| now_ms - state.last_entry_ms < self.cooldown_ms) {
            return;
        }
        if !self.fairs.usable(ctx, market) {
            return;
        }
        let Some(book) = ctx.book(market) else { return };
        let (Some((bid, _)), Some((ask, _))) = (book.best_bid(), book.best_ask()) else { return };
        if ask - bid > self.max_spread {
            return;
        }
        let mid = (bid + ask) as f64 / 20_000.0;
        if !(self.p_lo..=self.p_hi).contains(&mid) {
            return;
        }
        let b: i64 = book.bids.iter().rev().take(self.levels).map(|(_, q)| q).sum();
        let a: i64 = book.asks.iter().take(self.levels).map(|(_, q)| q).sum();
        if a + b <= 0 {
            return;
        }
        let imbalance = (b - a) as f64 / (a + b) as f64;
        let side = if imbalance >= self.theta {
            Side::Bid
        } else if imbalance <= -self.theta {
            Side::Ask
        } else {
            return;
        };
        if self.with_model {
            let Some(p) = self.fairs.p_yes(ctx, market) else { return };
            let against = match side {
                Side::Bid => mid - p,
                Side::Ask => p - mid,
            };
            if against > self.model_tol {
                return;
            }
        }
        let px = match side {
            Side::Bid => ask,
            Side::Ask => bid,
        };
        self.signals += 1;
        let state = self.states.entry(market).or_default();
        state.last_entry_ms = now_ms;
        state.entries += 1;
        if !(1..10_000).contains(&px) {
            return;
        }
        let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 2 });
        self.order_market.insert(id, market);
        self.exposure.placed();
        if self.hold_us > 0 {
            ctx.timer_at(ctx.now_us() + self.hold_us, u64::from(market));
        }
        let ticker = ctx.ticker(market).to_owned();
        ctx.note(|| format!("imbal: TAKE {ticker} {side:?} yes_px {px} I {imbalance:+.2} left {left} ms"));
    }

    fn exit(&mut self, market: MarketId, ctx: &mut Ctx) {
        let position = ctx.position(market);
        if position == 0 {
            return;
        }
        let Some(book) = ctx.book(market) else { return };
        let exit = if position > 0 { book.best_bid().map(|(px, _)| (Side::Ask, px)) } else { book.best_ask().map(|(px, _)| (Side::Bid, px)) };
        if let Some((side, px)) = exit {
            self.exits += 1;
            if !(1..10_000).contains(&px) {
                return;
            }
            let id = ctx.place(OrderRequest { market, side, px, qty: position.abs(), tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 3 });
            self.order_market.insert(id, market);
            self.exposure.placed();
        }
    }
}

impl Strategy for Imbal {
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
            Event::Index { index, src_ms, value } => self.fairs.observe(*index, *src_ms, *value),
            _ => {}
        }
    }

    fn on_timer(&mut self, tag: u64, ctx: &mut Ctx) {
        self.exit(tag as MarketId, ctx);
    }

    fn on_order(&mut self, update: &OrderUpdate, ctx: &mut Ctx) {
        self.exposure.on_order(update, ctx);
        let id = match update {
            OrderUpdate::Accepted { id, .. } | OrderUpdate::Rejected { id, .. } | OrderUpdate::Cancelled { id, .. } | OrderUpdate::CancelTooLate { id } => *id,
            OrderUpdate::Fill(fill) => fill.id,
        };
        if matches!(update, OrderUpdate::Rejected { .. } | OrderUpdate::Cancelled { .. }) || (matches!(update, OrderUpdate::Fill(_)) && ctx.open_order(id).is_none()) {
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
        out["settlements"] = self.settled.into();
        out
    }
}
