//! Index time-series predictability.
//!
//! Mechanism: the underlying's returns are predictable at short horizons. Two horizons:
//!
//! - `horizon = "window"`: right after a 15-minute market opens (strike announced, price
//!   near 50 ¢), the index's return over the previous `lookback_s` seconds decides the
//!   side: `sign = 1` follows it (momentum), `sign = -1` fades it (reversal). Entry as
//!   maker at the favoured side's best bid (`taker = false`) or IOC at the ask, held to
//!   settlement. P&L against ~50 ¢ measures 15-minute predictability directly.
//! - `horizon = "short"`: mid-window, when the index moved by at least `min_sigmas` ×
//!   σ × √lookback over the last `lookback_s` seconds, buy the side that gains if the
//!   move continues (`sign = 1`) or reverses (`sign = -1`) with an IOC, hold `hold_s`
//!   seconds and sell at the bid. Only while the time to close is within
//!   [`enter_to_s`, `enter_from_s`] and the mid is within [`p_lo`, `p_hi`].

use std::collections::{HashMap, VecDeque};

use qhsim_core::{
    book::Side,
    market::{Family, MarketMeta},
    units::{Qty, E10_SCALE},
};

use super::{common, Params};
use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::{MarketId, OrderId, OrderRequest, OrderUpdate, Settlement, Tif},
};

#[derive(Default)]
struct MState {
    entered: bool,
    last_entry_ms: i64,
    resting: Option<OrderId>,
}

pub struct Tsp {
    families: Vec<Family>,
    window: bool,
    sign: f64,
    lookback_ms: i64,
    min_sigmas: f64,
    taker: bool,
    enter_from_ms: i64,
    enter_to_ms: i64,
    open_delay_ms: i64,
    p_lo: f64,
    p_hi: f64,
    hold_us: i64,
    cooldown_ms: i64,
    min_abs_ret: f64,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    hist: HashMap<String, VecDeque<(i64, f64)>>,
    states: HashMap<MarketId, MState>,
    order_market: HashMap<OrderId, MarketId>,
    signals: u64,
    exits: u64,
    settled: u64,
}

impl Tsp {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let horizon = params.strings("horizon", &["window"])?;
        let window = match horizon.first().map(String::as_str) {
            Some("window") | None => true,
            Some("short") => false,
            Some(other) => anyhow::bail!("horizon: {other:?} (window, short)"),
        };
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            window,
            sign: params.f64("sign", 1.0)?,
            lookback_ms: (params.f64("lookback_s", 900.0)? * 1000.0) as i64,
            min_sigmas: params.f64("min_sigmas", 2.0)?,
            taker: params.bool("taker", false)?,
            enter_from_ms: (params.f64("enter_from_s", 840.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 120.0)? * 1000.0) as i64,
            open_delay_ms: (params.f64("open_delay_s", 10.0)? * 1000.0) as i64,
            p_lo: params.f64("p_lo", 0.30)?,
            p_hi: params.f64("p_hi", 0.70)?,
            hold_us: (params.f64("hold_s", 60.0)? * 1_000_000.0) as i64,
            cooldown_ms: (params.f64("cooldown_s", 120.0)? * 1000.0) as i64,
            min_abs_ret: params.f64("min_abs_ret", 0.0)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            hist: HashMap::new(),
            states: HashMap::new(),
            order_market: HashMap::new(),
            signals: 0,
            exits: 0,
            settled: 0,
        })
    }

    fn ret(&self, name: &str, now_ms: i64) -> Option<f64> {
        let h = self.hist.get(name)?;
        let (_, now_v) = *h.iter().rev().find(|(at, _)| *at <= now_ms)?;
        let (_, then_v) = *h.iter().rev().find(|(at, _)| *at <= now_ms - self.lookback_ms)?;
        Some((now_v / then_v).ln())
    }

    fn evaluate(&mut self, market: MarketId, ctx: &mut Ctx) {
        let meta = ctx.meta(market);
        let (Some(open), Some(close)) = (meta.open_ms, meta.close_ms) else { return };
        let Some(name) = meta.index_id.clone() else { return };
        let now_ms = ctx.now_ms();
        let left = close - now_ms;
        if left <= 0 || ctx.position(market) != 0 {
            return;
        }
        let state = self.states.entry(market).or_default();
        if self.window {
            if state.entered || state.resting.is_some() || now_ms < open + self.open_delay_ms || now_ms > open + self.open_delay_ms + 60_000 {
                return;
            }
            if ctx.meta(market).rule.is_none() {
                return; // the strike is not announced yet
            }
        } else {
            if left > self.enter_from_ms || left < self.enter_to_ms || now_ms - state.last_entry_ms < self.cooldown_ms {
                return;
            }
        }
        let Some(r) = self.ret(&name, now_ms) else { return };
        if r.abs() < self.min_abs_ret {
            return;
        }
        if !self.window {
            let Some(index) = ctx.registry.index_id(&name) else { return };
            let Some(sigma) = self.fairs.sigma(index) else { return };
            let Some((_, latest)) = self.fairs.latest(ctx, market) else { return };
            let threshold = self.min_sigmas * sigma * (self.lookback_ms as f64 / 1000.0).sqrt() / latest;
            if r.abs() < threshold {
                return;
            }
        }
        let up = (r * self.sign) > 0.0;
        let side = if up { Side::Bid } else { Side::Ask };
        let Some(book) = ctx.book(market) else { return };
        let (Some((bid, _)), Some((ask, _))) = (book.best_bid(), book.best_ask()) else { return };
        let mid = (bid + ask) as f64 / 20_000.0;
        if !(self.p_lo..=self.p_hi).contains(&mid) {
            return;
        }
        self.signals += 1;
        let state = self.states.entry(market).or_default();
        state.last_entry_ms = now_ms;
        let ticker = ctx.ticker(market).to_owned();
        if self.taker || !self.window {
            state.entered = true;
            let px = match side {
                Side::Bid => ask,
                Side::Ask => bid,
            };
            if !(1..10_000).contains(&px) {
                return;
            }
            let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 2 });
            self.order_market.insert(id, market);
            self.exposure.placed();
            if !self.window && self.hold_us > 0 {
                ctx.timer_at(ctx.now_us() + self.hold_us, u64::from(market));
            }
            ctx.note(|| format!("tsp: TAKE {ticker} {side:?} yes_px {px} r {r:+.5} left {left} ms"));
        } else {
            let px = match side {
                Side::Bid => bid,
                Side::Ask => ask,
            };
            if !(1..10_000).contains(&px) {
                return;
            }
            let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif: Tif::Gtc, post_only: true, expire_ms: None, tag: 1 });
            state.resting = Some(id);
            self.order_market.insert(id, market);
            self.exposure.placed();
            ctx.note(|| format!("tsp: REST {ticker} {side:?} yes_px {px} r {r:+.5} left {left} ms"));
        }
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

impl Strategy for Tsp {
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
            Event::Index { index, src_ms, value } => {
                self.fairs.observe(*index, *src_ms, *value);
                let name = ctx.index_name(*index).to_owned();
                let h = self.hist.entry(name).or_default();
                h.push_back((*src_ms, *value as f64 / E10_SCALE as f64));
                while h.front().is_some_and(|(at, _)| *at < src_ms - self.lookback_ms - 120_000) {
                    h.pop_front();
                }
            }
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
            if state.resting == Some(id) {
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
        out["settlements"] = self.settled.into();
        out
    }
}
