//! Listing / strike-announcement pricing.
//!
//! Mechanism: a 15-minute market's strike is the half-up average of the 60 CF prints
//! before its open — public prints and a public rule — so it can be computed the moment
//! the open passes, before Kalshi's announcement reaches the book and before the book
//! reprices from its 50 ¢ seed. In the first `window_s` seconds after open, compute the
//! strike from the delivered prints (the announced rule is not used until it arrives; the
//! strategy counts how often its own strike matched the announcement), the fair value
//! from the current index, and trade the favoured side when it pays ≤ p − `edge` after
//! the taker fee (`mode = "taker"`, IOC) or rest at p − `margin` (`mode = "maker"`,
//! post-only, cancelled at the end of the window). Only when the favoured p is within
//! [`p_min`, `p_max`]. Hold `hold_s` seconds then sell at the bid (`0`: to settlement).
//! With `families = ["hourly"]` the ladder's listed rule is used (nothing to compute) and
//! the window starts at the ladder's open.

use std::collections::HashMap;

use qhsim_core::{
    book::Side,
    fair::{p_yes, WindowState},
    market::{Family, MarketMeta, Rule},
    settle::average_rounded,
    store::Life,
    units::{Px, Qty, E10_SCALE},
};

use super::{common, Params};
use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::{MarketId, OrderId, OrderRequest, OrderUpdate, Settlement, Tif},
};

#[derive(Default)]
struct MState {
    computed: Option<Rule>,
    entered: bool,
    resting: Option<OrderId>,
    exit_armed: bool,
}

pub struct Listing {
    families: Vec<Family>,
    window_ms: i64,
    taker: bool,
    edge: f64,
    margin: f64,
    p_min: f64,
    p_max: f64,
    max_px: Px,
    hold_us: i64,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    order_market: HashMap<OrderId, MarketId>,
    strike_match: u64,
    strike_mismatch: u64,
    signals: u64,
    exits: u64,
    settled: u64,
}

impl Listing {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let mode = params.strings("mode", &["taker"])?;
        let taker = match mode.first().map(String::as_str) {
            Some("taker") | None => true,
            Some("maker") => false,
            Some(other) => anyhow::bail!("mode: {other:?} (taker, maker)"),
        };
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            window_ms: (params.f64("window_s", 60.0)? * 1000.0) as i64,
            taker,
            edge: params.f64("edge", 0.03)?,
            margin: params.f64("margin", 0.02)?,
            p_min: params.f64("p_min", 0.55)?,
            p_max: params.f64("p_max", 0.95)?,
            max_px: (params.f64("max_px", 0.90)? * 10_000.0).round() as Px,
            hold_us: (params.f64("hold_s", 0.0)? * 1_000_000.0) as i64,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            order_market: HashMap::new(),
            strike_match: 0,
            strike_mismatch: 0,
            signals: 0,
            exits: 0,
            settled: 0,
        })
    }

    /// The rule the strategy uses: the listed one for ladders; for 15-minute markets the
    /// strike computed from the 60 prints before open (once all 60 are delivered).
    fn rule(&mut self, ctx: &Ctx, market: MarketId) -> Option<Rule> {
        let meta = ctx.meta(market);
        if meta.family != Some(Family::Up15m) {
            return meta.rule;
        }
        if let Some(rule) = self.states.get(&market).and_then(|state| state.computed) {
            return Some(rule);
        }
        let open = meta.open_ms?;
        let decimals = meta.strike_decimals.or(meta.decimals)?;
        let series = ctx.index(meta.index_id.as_deref()?)?;
        let (count, sum) = series.window(open);
        if count != 60 {
            return None;
        }
        let rule = Rule::AtLeast(average_rounded(sum, 60, decimals));
        self.states.entry(market).or_default().computed = Some(rule);
        Some(rule)
    }

    fn evaluate(&mut self, market: MarketId, ctx: &mut Ctx) {
        let meta = ctx.meta(market);
        let (Some(open), Some(close), Some(decimals)) = (meta.open_ms.or_else(|| meta.close_ms.map(|c| c - 3_600_000)), meta.close_ms, meta.decimals) else { return };
        let now_ms = ctx.now_ms();
        if now_ms < open || now_ms > open + self.window_ms {
            if now_ms > open + self.window_ms {
                if let Some(id) = self.states.get(&market).and_then(|state| state.resting) {
                    if ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                        ctx.cancel(id);
                    }
                }
            }
            return;
        }
        if self.states.get(&market).is_some_and(|state| state.entered) {
            return;
        }
        if !self.fairs.usable(ctx, market) {
            return;
        }
        let Some(rule) = self.rule(ctx, market) else { return };
        let meta = ctx.meta(market);
        let name = meta.index_id.clone().unwrap_or_default();
        let Some(index) = ctx.registry.index_id(&name) else { return };
        let Some(sigma) = self.fairs.sigma(index) else { return };
        let Some(series) = ctx.index(&name) else { return };
        let Some((_, latest)) = series.latest_until(now_ms) else { return };
        let (count, sum) = series.window_until(close, now_ms);
        let state = WindowState { now_ms, close_ms: close, in_window: (count as u32, sum as f64 / E10_SCALE as f64), latest: latest as f64 / E10_SCALE as f64, sigma, decimals };
        let p = p_yes(rule, &state);
        let (side, p_side) = common::favored(p);
        if !(self.p_min..=self.p_max).contains(&p_side) {
            return;
        }
        let Some(book) = ctx.book(market) else { return };
        let meta: &MarketMeta = ctx.meta(market);
        if self.taker {
            let Some((ask_px, _)) = common::best_to_take(book, side) else { return };
            let paid = common::paid(side, ask_px);
            let edge = p_side - paid as f64 / 10_000.0 - common::taker_fee_pips(paid) / 10_000.0;
            if paid > self.max_px || edge < self.edge {
                return;
            }
            self.signals += 1;
            let st = self.states.entry(market).or_default();
            st.entered = true;
            if !(1..10_000).contains(&ask_px) {
                return;
            }
            let id = ctx.place(OrderRequest { market, side, px: ask_px, qty: self.qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 2 });
            self.order_market.insert(id, market);
            self.exposure.placed();
            if self.hold_us > 0 {
                ctx.timer_at(ctx.now_us() + self.hold_us, u64::from(market));
            }
            let ticker = ctx.ticker(market).to_owned();
            ctx.note(|| format!("listing: TAKE {ticker} {side:?} yes_px {ask_px} p_side {p_side:.3} {} ms after open", now_ms - open));
        } else {
            if self.states.get(&market).is_some_and(|state| state.resting.is_some()) {
                return;
            }
            let target_paid = ((p_side - self.margin) * 10_000.0).floor() as Px;
            let target = common::yes_px_for_paid(side, target_paid);
            let mut px = match side {
                Side::Bid => common::snap_down(meta, target),
                Side::Ask => common::snap_up(meta, target),
            }
            .unwrap_or(target);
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
            if !(1..10_000).contains(&px) {
                return;
            }
            self.signals += 1;
            if !(1..10_000).contains(&px) {
                return;
            }
            let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif: Tif::Gtc, post_only: true, expire_ms: None, tag: 1 });
            self.states.entry(market).or_default().resting = Some(id);
            self.order_market.insert(id, market);
            self.exposure.placed();
            let ticker = ctx.ticker(market).to_owned();
            ctx.note(|| format!("listing: REST {ticker} {side:?} yes_px {px} p_side {p_side:.3} {} ms after open", now_ms - open));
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

impl Strategy for Listing {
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
            Event::Lifecycle { market, what } => {
                if let Life::Strike { strike_type, floor, cap } = what {
                    if let (Some(announced), Some(mine)) = (Rule::from_kalshi(strike_type, *floor, *cap), self.states.get(market).and_then(|state| state.computed)) {
                        if announced == mine {
                            self.strike_match += 1;
                        } else {
                            self.strike_mismatch += 1;
                            let ticker = ctx.ticker(*market).to_owned();
                            ctx.note(|| format!("listing: strike mismatch {ticker} mine {mine:?} announced {announced:?}"));
                        }
                    }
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
            if fill.tag == 1 && !state.entered {
                state.entered = true;
                if self.hold_us > 0 && !state.exit_armed {
                    state.exit_armed = true;
                    ctx.timer_at(ctx.now_us() + self.hold_us, u64::from(market));
                }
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
        out["strike_match"] = self.strike_match.into();
        out["strike_mismatch"] = self.strike_mismatch.into();
        out["signals"] = self.signals.into();
        out["exits"] = self.exits.into();
        out["settlements"] = self.settled.into();
        out
    }
}
