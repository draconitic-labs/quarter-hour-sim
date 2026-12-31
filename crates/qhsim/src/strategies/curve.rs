//! Intra-ladder relative value.
//!
//! Mechanism: the directional ladder's prices should lie on a smooth, monotone implied
//! distribution; a local kink (one strike priced off the line through its neighbours)
//! reverts or is simply wrong at settlement. Model-free: no index, no volatility.
//! For every adjacent pair of quoted strikes (i, i+1) the spread "above(K_i) −
//! above(K_{i+1})" is the range (K_i, K_{i+1}]; its fair width is read from the line
//! through the outer neighbours (i−1, i+2) (locally flat density). Buy the spread (buy
//! YES at ask_i, sell YES at bid_{i+1}) when its cost ≤ fair − `edge`; sell it (sell at
//! bid_i, buy at ask_{i+1}) when the proceeds ≥ fair + `edge`. Both legs IOC, held to
//! settlement (payoff 0 or 1 per spread). Only strikes with two-sided quotes and spread
//! ≤ `max_spread`; only pairs whose fair width is within [`w_lo`, `w_hi`]; time to close
//! within [`enter_to_s`, `enter_from_s`]; one trade per pair.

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

pub struct Curve {
    enter_from_ms: i64,
    enter_to_ms: i64,
    edge: f64,
    max_spread: Px,
    w_lo: f64,
    w_hi: f64,
    qty: Qty,
    groups: ladder::Groups,
    fresh: common::Freshness,
    exposure: common::Exposure,
    done_pairs: HashSet<(MarketId, MarketId)>,
    last_scan: HashMap<(String, i64), i64>,
    order_market: HashMap<OrderId, MarketId>,
    scans: u64,
    signals: u64,
    settled: u64,
}

impl Curve {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            enter_from_ms: (params.f64("enter_from_s", 3300.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 300.0)? * 1000.0) as i64,
            edge: params.f64("edge", 0.03)?,
            max_spread: (params.f64("max_spread", 0.04)? * 10_000.0).round() as Px,
            w_lo: params.f64("w_lo", 0.03)?,
            w_hi: params.f64("w_hi", 0.40)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            groups: ladder::Groups::default(),
            fresh: common::Freshness::new(params.i64("max_lag_ms", 1500)?),
            exposure: common::Exposure::default(),
            done_pairs: HashSet::new(),
            last_scan: HashMap::new(),
            order_market: HashMap::new(),
            scans: 0,
            signals: 0,
            settled: 0,
        })
    }

    fn scan(&mut self, key: (String, i64), ctx: &mut Ctx) {
        let now = ctx.now_ms();
        let left = key.1 - now;
        if left > self.enter_from_ms || left < self.enter_to_ms {
            return;
        }
        if self.last_scan.get(&key).is_some_and(|at| now - at < 500) {
            return;
        }
        self.last_scan.insert(key.clone(), now);
        self.scans += 1;
        let members: Vec<MarketId> = self.groups.members(&key).to_vec();
        let max_lag = self.fresh.max_lag_ms;
        let mut quotes: Vec<ladder::Quoted> = ladder::quoted(ctx, &members).into_iter().filter(|q| (max_lag <= 0 || self.fresh.lag_ms(q.market) <= max_lag) && q.family == Family::HourAbove && q.interval.is_upper_tail() && q.bid.is_some() && q.ask.is_some() && q.ask.unwrap().0 - q.bid.unwrap().0 <= self.max_spread).collect();
        quotes.sort_by_key(|q| q.interval.lo);
        if quotes.len() < 4 {
            return;
        }
        let mid = |q: &ladder::Quoted| (q.bid.unwrap().0 + q.ask.unwrap().0) as f64 / 20_000.0;
        for i in 1..quotes.len() - 2 {
            let (outer_lo, a, b, outer_hi) = (&quotes[i - 1], &quotes[i], &quotes[i + 1], &quotes[i + 2]);
            if self.done_pairs.contains(&(a.market, b.market)) {
                continue;
            }
            // Line through the outer neighbours, evaluated at the pair's strikes.
            let (x0, x3) = (outer_lo.interval.lo.unwrap() as f64, outer_hi.interval.lo.unwrap() as f64);
            let (x1, x2) = (a.interval.lo.unwrap() as f64, b.interval.lo.unwrap() as f64);
            if x3 <= x0 {
                continue;
            }
            let (y0, y3) = (mid(outer_lo), mid(outer_hi));
            let line = |x: f64| y0 + (y3 - y0) * (x - x0) / (x3 - x0);
            let fair = line(x1) - line(x2);
            if !(self.w_lo..=self.w_hi).contains(&fair) {
                continue;
            }
            let (ask_a, s_ask_a) = a.ask.unwrap();
            let (bid_a, s_bid_a) = a.bid.unwrap();
            let (ask_b, s_ask_b) = b.ask.unwrap();
            let (bid_b, s_bid_b) = b.bid.unwrap();
            let fee = |side: Side, px: Px| common::taker_fee_pips(common::paid(side, px)) / 10_000.0;
            // Buy the spread: long a at ask, short b at bid.
            let cost = (ask_a - bid_b) as f64 / 10_000.0 + fee(Side::Bid, ask_a) + fee(Side::Ask, bid_b);
            // Sell the spread: short a at bid, long b at ask.
            let proceeds = (bid_a - ask_b) as f64 / 10_000.0 - fee(Side::Ask, bid_a) - fee(Side::Bid, ask_b);
            let legs = if cost <= fair - self.edge {
                Some(("buy", vec![(a.market, Side::Bid, ask_a, s_ask_a), (b.market, Side::Ask, bid_b, s_bid_b)], fair - cost))
            } else if proceeds >= fair + self.edge {
                Some(("sell", vec![(a.market, Side::Ask, bid_a, s_bid_a), (b.market, Side::Bid, ask_b, s_ask_b)], proceeds - fair))
            } else {
                None
            };
            let Some((what, legs, gain)) = legs else { continue };
            let qty = legs.iter().map(|leg| leg.3).min().unwrap_or(0).min(self.qty);
            if qty <= 0 {
                continue;
            }
            self.done_pairs.insert((a.market, b.market));
            self.signals += 1;
            let tickers = format!("{} / {}", ctx.ticker(a.market), ctx.ticker(b.market));
            for (market, side, px, _) in legs {
                if !(1..10_000).contains(&px) {
                    continue;
                }
                let id = ctx.place(OrderRequest { market, side, px, qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 7 });
                self.order_market.insert(id, market);
                self.exposure.placed();
            }
            ctx.note(|| format!("curve: {what} spread {tickers} fair {fair:.3} gain {gain:.3} left {left} ms"));
        }
    }
}

impl Strategy for Curve {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family == Some(Family::HourAbove)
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
                self.scan(key, ctx);
            }
        }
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
        out["stale_book_skips"] = self.fresh.stale_skips.into();
        out["scans"] = self.scans.into();
        out["signals"] = self.signals.into();
        out["settlements"] = self.settled.into();
        out
    }
}
