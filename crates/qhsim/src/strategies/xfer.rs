//! Price-discovery transfer.
//!
//! Mechanism: the deep hourly directional ladder is the best-priced market of its coin and
//! close; the range bands and the 15-minute market of the same close are thin. Read the
//! ladder's survival function F(x) = P(V ≥ x) from its quoted mids, price every thin
//! market's interval as F(lo) − F(hi + unit), and quote the thin market two-sided around
//! that implied value (bid at p − `margin`, ask at p + `margin`, post-only, inventory cap
//! `max_inv`, skew `skew` per contract). Only when the ladder's quotes around the
//! interval are tight (`max_spread` in pips) and the implied p is within [`p_lo`, `p_hi`].
//! Requotes when the target moves ≥ 1 tick, at most every `requote_s`. Inventory is held
//! to settlement (the ladder's fair is the thin market's fair at settlement too).

use std::collections::{HashMap, HashSet};

use qhsim_core::{
    book::Side,
    market::{Family, MarketMeta},
    units::{Px, Qty},
};

use super::{common, ladder, Params};
use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::{MarketId, OrderId, OrderRequest, OrderUpdate, Settlement, Tif},
};

#[derive(Default)]
struct MState {
    bid: Option<(OrderId, Px)>,
    ask: Option<(OrderId, Px)>,
    last_eval_us: i64,
    placements: u32,
}

pub struct Xfer {
    quote_families: Vec<Family>,
    enter_from_ms: i64,
    enter_to_ms: i64,
    margin: f64,
    skew: f64,
    max_inv: Qty,
    max_spread: Px,
    p_lo: f64,
    p_hi: f64,
    requote_us: i64,
    one_sided: bool,
    qty: Qty,
    groups: ladder::Groups,
    fresh: common::Freshness,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    order_market: HashMap<OrderId, MarketId>,
    priced: u64,
    unpriced: u64,
    settled: u64,
    quoted_markets: HashSet<MarketId>,
}

impl Xfer {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            quote_families: common::families(params, "quote_families", &["range", "15m"])?,
            enter_from_ms: (params.f64("enter_from_s", 3300.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 30.0)? * 1000.0) as i64,
            margin: params.f64("margin", 0.02)?,
            skew: params.f64("skew", 0.01)?,
            max_inv: (params.f64("max_inv", 3.0)? * 100.0).round() as Qty,
            max_spread: (params.f64("max_spread", 0.04)? * 10_000.0).round() as Px,
            p_lo: params.f64("p_lo", 0.05)?,
            p_hi: params.f64("p_hi", 0.95)?,
            requote_us: (params.f64("requote_s", 2.0)? * 1_000_000.0) as i64,
            one_sided: params.bool("one_sided", false)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            groups: ladder::Groups::default(),
            fresh: common::Freshness::new(params.i64("max_lag_ms", 1500)?),
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            order_market: HashMap::new(),
            priced: 0,
            unpriced: 0,
            settled: 0,
            quoted_markets: HashSet::new(),
        })
    }

    fn cancel_slot(&mut self, market: MarketId, which: Side, ctx: &mut Ctx) {
        let Some(state) = self.states.get(&market) else { return };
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

    /// Re-prices every thin market of the group from the ladder.
    fn requote_group(&mut self, key: &(String, i64), ctx: &mut Ctx, force: bool) {
        let members: Vec<MarketId> = self.groups.members(key).to_vec();
        let max_lag = self.fresh.max_lag_ms;
        let mut quotes = ladder::quoted(ctx, &members);
        quotes.retain(|q| max_lag <= 0 || self.fresh.lag_ms(q.market) <= max_lag);
        let survival = ladder::Survival::from_quoted(&quotes, self.max_spread);
        if survival.points.len() < 2 {
            return;
        }
        let now_ms = ctx.now_ms();
        let now_us = ctx.now_us();
        let thin: Vec<ladder::Quoted> = quotes.iter().copied().filter(|q| self.quote_families.contains(&q.family)).collect();
        for q in &thin {
            let market = q.market;
            let meta: &MarketMeta = ctx.meta(market);
            let Some(close) = meta.close_ms else { continue };
            let left = close - now_ms;
            let state = self.states.entry(market).or_default();
            if !force && now_us - state.last_eval_us < self.requote_us {
                continue;
            }
            state.last_eval_us = now_us;
            if left > self.enter_from_ms {
                continue;
            }
            if left < self.enter_to_ms {
                self.cancel_slot(market, Side::Bid, ctx);
                self.cancel_slot(market, Side::Ask, ctx);
                continue;
            }
            let unit = meta.decimals.map(ladder::unit_of).unwrap_or(1);
            let Some(p) = survival.prob(&q.interval, unit) else {
                self.unpriced += 1;
                self.cancel_slot(market, Side::Bid, ctx);
                self.cancel_slot(market, Side::Ask, ctx);
                continue;
            };
            self.priced += 1;
            if !(self.p_lo..=self.p_hi).contains(&p) {
                self.cancel_slot(market, Side::Bid, ctx);
                self.cancel_slot(market, Side::Ask, ctx);
                continue;
            }
            let position = ctx.position(market);
            let centre = p - self.skew * position as f64 / 100.0;
            let grid = common::grid(meta);
            let mut bid_px = common::snap_down(meta, ((centre - self.margin) * 10_000.0).floor() as Px);
            let mut ask_px = common::snap_up(meta, ((centre + self.margin) * 10_000.0).ceil() as Px);
            if let (Some(b), Some((ask, _))) = (bid_px, q.ask) {
                if b >= ask {
                    bid_px = common::tick_below(meta, ask);
                }
            }
            if let (Some(a), Some((bid, _))) = (ask_px, q.bid) {
                if a <= bid {
                    ask_px = common::tick_above(meta, bid);
                }
            }
            // One-sided: quote only the side the current book under-prices (bid when the
            // book's ask is above our ask target would mean selling; keep it simple: bid
            // only if the book's best bid < our bid target, ask only if best ask > target).
            let want_bid = position < self.max_inv && (!self.one_sided || q.bid.is_none_or(|(b, _)| bid_px.is_some_and(|px| px >= b)));
            let want_ask = position > -self.max_inv && (!self.one_sided || q.ask.is_none_or(|(a, _)| ask_px.is_some_and(|px| px <= a)));
            for (side, want, px) in [(Side::Bid, want_bid, bid_px), (Side::Ask, want_ask, ask_px)] {
                let state = self.states.get_mut(&market).expect("state");
                let slot = match side {
                    Side::Bid => state.bid,
                    Side::Ask => state.ask,
                };
                match (want, px, slot) {
                    (false, _, Some(_)) | (true, None, Some(_)) => self.cancel_slot(market, side, ctx),
                    (true, Some(px), Some((id, rest_px))) => {
                        let tick = common::tick_in(&grid, rest_px);
                        if (rest_px - px).abs() >= tick && ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                            ctx.cancel(id);
                        }
                    }
                    (true, Some(px), None) => {
                        if state.placements >= 600 || !(1..10_000).contains(&px) {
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
                        self.quoted_markets.insert(market);
                    }
                    _ => {}
                }
            }
        }
    }
}

impl Strategy for Xfer {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family.is_some_and(|family| family == Family::HourAbove || self.quote_families.contains(&family))
    }

    fn on_start(&mut self, ctx: &mut Ctx) {
        self.exposure.on_start(ctx);
    }

    fn on_event(&mut self, event: &Event, ctx: &mut Ctx) {
        if let Event::Book { market, exchange_ms } = event {
            self.fresh.on_book(*market, *exchange_ms, ctx.now_ms());
            if !self.fresh.fresh(*market) {
                return;
            }
            if let Some(key) = self.groups.add(ctx, *market) {
                self.requote_group(&key, ctx, false);
            }
        }
    }

    fn on_order(&mut self, update: &OrderUpdate, ctx: &mut Ctx) {
        self.exposure.on_order(update, ctx);
        let id = match update {
            OrderUpdate::Accepted { id, .. } | OrderUpdate::Rejected { id, .. } | OrderUpdate::Cancelled { id, .. } | OrderUpdate::CancelTooLate { id } => *id,
            OrderUpdate::Fill(fill) => fill.id,
        };
        let Some(market) = self.order_market.get(&id).copied() else { return };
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
            if let Some(key) = self.groups.key(market).cloned() {
                self.requote_group(&key, ctx, true);
            }
        }
    }

    fn on_settlement(&mut self, _settlement: &Settlement, _ctx: &mut Ctx) {
        self.settled += 1;
    }

    fn summary(&self) -> serde_json::Value {
        let mut out = self.exposure.json();
        out["stale_book_skips"] = self.fresh.stale_skips.into();
        out["priced"] = self.priced.into();
        out["unpriced"] = self.unpriced.into();
        out["markets_quoted"] = self.quoted_markets.len().into();
        out["settlements"] = self.settled.into();
        out
    }
}
