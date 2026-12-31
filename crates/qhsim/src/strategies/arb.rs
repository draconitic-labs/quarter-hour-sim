//! Cross-market consistency arbitrage (version 2).
//!
//! Mechanism: every market of one coin and close settles on the same number V, so YES
//! contracts are indicators of intervals of V, and exact identities hold between them.
//! Three checks run on each group's book changes (throttled to one scan per
//! `scan_ms`), all with IOC legs of `qty` contracts, fired only when every leg's best
//! level shows at least that size:
//!
//! 1. **Dominance** (ladder monotonicity, tail-vs-directional duplicates, the
//!    15-minute-vs-ladder box): if X ⊇ Y (X pays whenever Y pays), buying X at its ask and
//!    selling Y at its bid never loses; profit = bid_Y − ask_X − fees. Found with prefix
//!    minima over the intervals sorted by their bounds (O(n log n) per scan).
//! 2. **Range vs synthetic**: range [a, b] = above(a − unit) − above(b): forward (buy the
//!    range, sell the low strike, buy the high strike: payoff 0) and reverse (payoff 2).
//! 3. **Partition**: the range ladder's bands plus tails partition the line: buy every
//!    band when Σ asks < 1 − fees; sell every band when Σ bids > 1 + fees.
//!
//! Version 1 re-fired the same box every second while stale quotes persisted and built a
//! naked position when a leg did not fill. Now: one box in flight per group (no scan
//! while a leg is pending), a market that already holds a position is never a leg again,
//! and a fired set of legs is not repeated within `repeat_ms`. Legs that do not fill are
//! reported (`legs_unfilled`); the position they leave is held to settlement.

use std::collections::{HashMap, HashSet};

use qhsim_core::{
    book::Side,
    market::{Family, MarketMeta},
    units::{Px, Qty, E10},
};

use super::{common, ladder, Params};
use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::{MarketId, OrderId, OrderRequest, OrderUpdate, Settlement, Tif},
};

type Key = (String, i64);

pub struct Arb {
    families: Vec<Family>,
    dominance: bool,
    synthetic: bool,
    partition: bool,
    min_profit: f64,
    qty: Qty,
    scan_ms: i64,
    repeat_ms: i64,
    max_boxes: u32,
    groups: ladder::Groups,
    fresh: common::Freshness,
    exposure: common::Exposure,
    last_scan: HashMap<Key, i64>,
    pending: HashMap<Key, HashSet<OrderId>>,
    fired: HashMap<Vec<(MarketId, u8, Px)>, i64>,
    boxes: u32,
    order_market: HashMap<OrderId, MarketId>,
    order_key: HashMap<OrderId, Key>,
    scans: u64,
    best_seen: f64,
    near_misses: u64,
    legs_filled: u64,
    legs_unfilled: u64,
    settled: u64,
    by_kind: HashMap<String, u32>,
}

#[derive(Clone)]
struct Leg {
    market: MarketId,
    side: Side,
    px: Px,
    avail: Qty,
}

/// Fee per contract (probability units) of a taker buying `side` at YES price px.
fn fee(side: Side, px: Px) -> f64 {
    common::taker_fee_pips(common::paid(side, px)) / 10_000.0
}

impl Arb {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            families: common::families(params, "families", &["15m", "hourly", "range"])?,
            dominance: params.bool("dominance", true)?,
            synthetic: params.bool("synthetic", true)?,
            partition: params.bool("partition", true)?,
            min_profit: params.f64("min_profit", 0.005)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            scan_ms: params.i64("scan_ms", 100)?,
            repeat_ms: params.i64("repeat_ms", 60_000)?,
            max_boxes: params.i64("max_boxes", 1000)? as u32,
            groups: ladder::Groups::default(),
            fresh: common::Freshness::new(params.i64("max_lag_ms", 1500)?),
            exposure: common::Exposure::default(),
            last_scan: HashMap::new(),
            pending: HashMap::new(),
            fired: HashMap::new(),
            boxes: 0,
            order_market: HashMap::new(),
            order_key: HashMap::new(),
            scans: 0,
            best_seen: f64::NEG_INFINITY,
            near_misses: 0,
            legs_filled: 0,
            legs_unfilled: 0,
            settled: 0,
            by_kind: HashMap::new(),
        })
    }

    fn fire(&mut self, key: &Key, legs: Vec<Leg>, profit: f64, what: &str, ctx: &mut Ctx) {
        let mut sig: Vec<(MarketId, u8, Px)> = legs.iter().map(|leg| (leg.market, u8::from(leg.side == Side::Ask), leg.px)).collect();
        sig.sort();
        self.fired.insert(sig, ctx.now_ms());
        self.boxes += 1;
        *self.by_kind.entry(what.split(' ').next().unwrap_or(what).to_owned()).or_default() += 1;
        let tickers: Vec<String> = legs.iter().map(|leg| ctx.ticker(leg.market).to_owned()).collect();
        let pending = self.pending.entry(key.clone()).or_default();
        for leg in &legs {
            let id = ctx.place(OrderRequest { market: leg.market, side: leg.side, px: leg.px, qty: self.qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 7 });
            self.order_market.insert(id, leg.market);
            self.order_key.insert(id, key.clone());
            pending.insert(id);
            self.exposure.placed();
        }
        ctx.note(|| format!("arb: {what} profit {profit:.4}/contract legs {}", tickers.join(" ")));
    }

    fn scan(&mut self, key: Key, ctx: &mut Ctx) {
        let now = ctx.now_ms();
        if self.pending.get(&key).is_some_and(|set| !set.is_empty()) || self.boxes >= self.max_boxes {
            return;
        }
        if self.last_scan.get(&key).is_some_and(|at| now - at < self.scan_ms) {
            return;
        }
        self.last_scan.insert(key.clone(), now);
        self.scans += 1;
        let members: Vec<MarketId> = self.groups.members(&key).to_vec();
        let max_lag = self.fresh.max_lag_ms;
        let mut quotes = ladder::quoted(ctx, &members);
        // Stale books and markets already holding a position are not legs.
        quotes.retain(|q| (max_lag <= 0 || self.fresh.lag_ms(q.market) <= max_lag) && ctx.position(q.market) == 0);
        if quotes.len() < 2 {
            return;
        }
        let unit = ctx.meta(quotes[0].market).decimals.map(ladder::unit_of).unwrap_or(1);
        let qty = self.qty;
        let mut best: Option<(f64, Vec<Leg>, String)> = None;
        let mut consider = |profit: f64, legs: Vec<Leg>, what: String| {
            if legs.iter().all(|leg| leg.avail >= qty) && best.as_ref().is_none_or(|(p, ..)| profit > *p) {
                best = Some((profit, legs, what));
            }
        };
        if self.dominance {
            // Upper tails sorted by lo: X ⊇ Y iff lo_X ≤ lo_Y. Two cheapest asks so far
            // (so Y itself can be excluded).
            let mut upper: Vec<&ladder::Quoted> = quotes.iter().filter(|q| q.interval.is_upper_tail()).collect();
            upper.sort_by_key(|q| q.interval.lo);
            let mut best_two: Vec<(Px, usize)> = Vec::new(); // (ask, index into upper)
            let mut i = 0;
            while i < upper.len() {
                // All quotes with this lo are candidates X for each other and for later Y.
                let lo = upper[i].interval.lo;
                let mut j = i;
                while j < upper.len() && upper[j].interval.lo == lo {
                    j += 1;
                }
                for y_index in i..j {
                    let y = upper[y_index];
                    let Some((bid_y, size_y)) = y.bid else { continue };
                    // Cheapest X among those with lo_X ≤ lo_Y, X ≠ Y (same-lo peers included).
                    let mut candidates: Vec<(Px, usize)> = best_two.clone();
                    for x_index in i..j {
                        if x_index != y_index {
                            if let Some((ask_x, _)) = upper[x_index].ask {
                                candidates.push((ask_x, x_index));
                            }
                        }
                    }
                    candidates.sort();
                    for (ask_x, x_index) in candidates.into_iter().take(2) {
                        if x_index == y_index {
                            continue;
                        }
                        let x = upper[x_index];
                        let size_x = x.ask.map(|(_, s)| s).unwrap_or(0);
                        let profit = (bid_y - ask_x) as f64 / 10_000.0 - fee(Side::Bid, ask_x) - fee(Side::Ask, bid_y);
                        if profit > self.min_profit - 0.02 {
                            consider(profit, vec![Leg { market: x.market, side: Side::Bid, px: ask_x, avail: size_x }, Leg { market: y.market, side: Side::Ask, px: bid_y, avail: size_y }], format!("dominance {} ⊇ {}", ctx.ticker(x.market), ctx.ticker(y.market)));
                        }
                        break;
                    }
                }
                for x_index in i..j {
                    if let Some((ask_x, _)) = upper[x_index].ask {
                        best_two.push((ask_x, x_index));
                        best_two.sort();
                        best_two.truncate(2);
                    }
                }
                i = j;
            }
            // Lower tails sorted by hi descending: X ⊇ Y iff hi_X ≥ hi_Y.
            let mut lower: Vec<&ladder::Quoted> = quotes.iter().filter(|q| q.interval.is_lower_tail()).collect();
            lower.sort_by_key(|q| std::cmp::Reverse(q.interval.hi));
            let mut best_two: Vec<(Px, usize)> = Vec::new();
            let mut i = 0;
            while i < lower.len() {
                let hi = lower[i].interval.hi;
                let mut j = i;
                while j < lower.len() && lower[j].interval.hi == hi {
                    j += 1;
                }
                for y_index in i..j {
                    let y = lower[y_index];
                    let Some((bid_y, size_y)) = y.bid else { continue };
                    let mut candidates: Vec<(Px, usize)> = best_two.clone();
                    for x_index in i..j {
                        if x_index != y_index {
                            if let Some((ask_x, _)) = lower[x_index].ask {
                                candidates.push((ask_x, x_index));
                            }
                        }
                    }
                    candidates.sort();
                    if let Some((ask_x, x_index)) = candidates.into_iter().find(|(_, x_index)| *x_index != y_index) {
                        let x = lower[x_index];
                        let size_x = x.ask.map(|(_, s)| s).unwrap_or(0);
                        let profit = (bid_y - ask_x) as f64 / 10_000.0 - fee(Side::Bid, ask_x) - fee(Side::Ask, bid_y);
                        if profit > self.min_profit - 0.02 {
                            consider(profit, vec![Leg { market: x.market, side: Side::Bid, px: ask_x, avail: size_x }, Leg { market: y.market, side: Side::Ask, px: bid_y, avail: size_y }], format!("dominance {} ⊇ {}", ctx.ticker(x.market), ctx.ticker(y.market)));
                        }
                    }
                }
                for x_index in i..j {
                    if let Some((ask_x, _)) = lower[x_index].ask {
                        best_two.push((ask_x, x_index));
                        best_two.sort();
                        best_two.truncate(2);
                    }
                }
                i = j;
            }
            // Bounded Y: the cheapest upper tail with lo_X ≤ lo_Y and the cheapest lower
            // tail with hi_X ≥ hi_Y.
            let mut upper_asks: Vec<(E10, Px, usize)> = upper.iter().enumerate().filter_map(|(index, q)| q.ask.map(|(ask, _)| (q.interval.lo.expect("upper"), ask, index))).collect();
            upper_asks.sort();
            let mut prefix_upper: Vec<(E10, Px, usize)> = Vec::with_capacity(upper_asks.len());
            for (lo, ask, index) in upper_asks {
                match prefix_upper.last() {
                    Some((_, best_ask, best_index)) if *best_ask <= ask => prefix_upper.push((lo, *best_ask, *best_index)),
                    _ => prefix_upper.push((lo, ask, index)),
                }
            }
            let mut lower_asks: Vec<(E10, Px, usize)> = lower.iter().enumerate().filter_map(|(index, q)| q.ask.map(|(ask, _)| (q.interval.hi.expect("lower"), ask, index))).collect();
            lower_asks.sort_by_key(|(hi, ..)| std::cmp::Reverse(*hi));
            let mut prefix_lower: Vec<(E10, Px, usize)> = Vec::with_capacity(lower_asks.len());
            for (hi, ask, index) in lower_asks {
                match prefix_lower.last() {
                    Some((_, best_ask, best_index)) if *best_ask <= ask => prefix_lower.push((hi, *best_ask, *best_index)),
                    _ => prefix_lower.push((hi, ask, index)),
                }
            }
            for y in quotes.iter().filter(|q| q.interval.is_bounded()) {
                let Some((bid_y, size_y)) = y.bid else { continue };
                let (lo_y, hi_y) = (y.interval.lo.expect("bounded"), y.interval.hi.expect("bounded"));
                let from_upper = {
                    let k = prefix_upper.partition_point(|(lo, ..)| *lo <= lo_y);
                    (k > 0).then(|| prefix_upper[k - 1]).map(|(_, ask, index)| (ask, upper[index]))
                };
                let from_lower = {
                    let k = prefix_lower.partition_point(|(hi, ..)| *hi >= hi_y);
                    (k > 0).then(|| prefix_lower[k - 1]).map(|(_, ask, index)| (ask, lower[index]))
                };
                for (ask_x, x) in [from_upper, from_lower].into_iter().flatten() {
                    let size_x = x.ask.map(|(_, s)| s).unwrap_or(0);
                    let profit = (bid_y - ask_x) as f64 / 10_000.0 - fee(Side::Bid, ask_x) - fee(Side::Ask, bid_y);
                    if profit > self.min_profit - 0.02 {
                        consider(profit, vec![Leg { market: x.market, side: Side::Bid, px: ask_x, avail: size_x }, Leg { market: y.market, side: Side::Ask, px: bid_y, avail: size_y }], format!("dominance {} ⊇ {}", ctx.ticker(x.market), ctx.ticker(y.market)));
                    }
                }
            }
        }
        if self.synthetic {
            let by_lo: HashMap<E10, &ladder::Quoted> = quotes.iter().filter(|q| q.family == Family::HourAbove && q.interval.is_upper_tail()).map(|q| (q.interval.lo.expect("upper"), q)).collect();
            for r in quotes.iter().filter(|q| q.family == Family::HourRange && q.interval.is_bounded()) {
                let (a, b) = (r.interval.lo.expect("bounded"), r.interval.hi.expect("bounded"));
                let (Some(low), Some(high)) = (by_lo.get(&a), by_lo.get(&(b + unit))) else { continue };
                if let (Some((ask_r, s_r)), Some((bid_l, s_l)), Some((ask_h, s_h))) = (r.ask, low.bid, high.ask) {
                    let profit = (bid_l - ask_h - ask_r) as f64 / 10_000.0 - fee(Side::Bid, ask_r) - fee(Side::Ask, bid_l) - fee(Side::Bid, ask_h);
                    if profit > self.min_profit - 0.02 {
                        consider(profit, vec![Leg { market: r.market, side: Side::Bid, px: ask_r, avail: s_r }, Leg { market: low.market, side: Side::Ask, px: bid_l, avail: s_l }, Leg { market: high.market, side: Side::Bid, px: ask_h, avail: s_h }], format!("synthetic-forward {}", ctx.ticker(r.market)));
                    }
                }
                if let (Some((bid_r, s_r)), Some((ask_l, s_l)), Some((bid_h, s_h))) = (r.bid, low.ask, high.bid) {
                    let profit = (bid_r + bid_h - ask_l) as f64 / 10_000.0 - fee(Side::Ask, bid_r) - fee(Side::Bid, ask_l) - fee(Side::Ask, bid_h);
                    if profit > self.min_profit - 0.02 {
                        consider(profit, vec![Leg { market: r.market, side: Side::Ask, px: bid_r, avail: s_r }, Leg { market: low.market, side: Side::Bid, px: ask_l, avail: s_l }, Leg { market: high.market, side: Side::Ask, px: bid_h, avail: s_h }], format!("synthetic-reverse {}", ctx.ticker(r.market)));
                    }
                }
            }
        }
        if self.partition {
            let mut bands: Vec<&ladder::Quoted> = quotes.iter().filter(|q| q.family == Family::HourRange).collect();
            bands.sort_by_key(|q| q.interval.lo.unwrap_or(i64::MIN));
            let complete = bands.first().is_some_and(|q| q.interval.lo.is_none()) && bands.last().is_some_and(|q| q.interval.hi.is_none()) && bands.windows(2).all(|pair| pair[0].interval.hi.is_some_and(|hi| pair[1].interval.lo == Some(hi + unit)));
            if complete && bands.len() >= 3 {
                if bands.iter().all(|q| q.ask.is_some()) {
                    let cost: f64 = bands.iter().map(|q| q.ask.expect("ask").0 as f64 / 10_000.0 + fee(Side::Bid, q.ask.expect("ask").0)).sum();
                    let profit = 1.0 - cost;
                    if profit > self.min_profit - 0.02 {
                        consider(profit, bands.iter().map(|q| Leg { market: q.market, side: Side::Bid, px: q.ask.expect("ask").0, avail: q.ask.expect("ask").1 }).collect(), format!("partition-buy {} bands", bands.len()));
                    }
                }
                if bands.iter().all(|q| q.bid.is_some()) {
                    let received: f64 = bands.iter().map(|q| q.bid.expect("bid").0 as f64 / 10_000.0 - fee(Side::Ask, q.bid.expect("bid").0)).sum();
                    let profit = received - 1.0;
                    if profit > self.min_profit - 0.02 {
                        consider(profit, bands.iter().map(|q| Leg { market: q.market, side: Side::Ask, px: q.bid.expect("bid").0, avail: q.bid.expect("bid").1 }).collect(), format!("partition-sell {} bands", bands.len()));
                    }
                }
            }
        }
        let Some((profit, legs, what)) = best else { return };
        if profit > self.best_seen {
            self.best_seen = profit;
        }
        if profit > self.min_profit - 0.01 {
            self.near_misses += 1;
        }
        if profit < self.min_profit {
            return;
        }
        let mut sig: Vec<(MarketId, u8, Px)> = legs.iter().map(|leg| (leg.market, u8::from(leg.side == Side::Ask), leg.px)).collect();
        sig.sort();
        if self.fired.get(&sig).is_some_and(|at| now - at < self.repeat_ms) {
            return;
        }
        self.fire(&key, legs, profit, &what, ctx);
    }
}

impl Strategy for Arb {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family.is_some_and(|family| self.families.contains(&family))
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
        let (id, terminal) = match update {
            OrderUpdate::Fill(fill) => {
                self.legs_filled += 1;
                (fill.id, ctx.open_order(fill.id).is_none())
            }
            OrderUpdate::Cancelled { id, remaining, .. } => {
                if *remaining > 0 {
                    self.legs_unfilled += 1;
                }
                (*id, true)
            }
            OrderUpdate::Rejected { id, .. } => {
                self.legs_unfilled += 1;
                (*id, true)
            }
            OrderUpdate::CancelTooLate { id } => (*id, true),
            OrderUpdate::Accepted { id, .. } => (*id, false),
        };
        if terminal {
            if let Some(key) = self.order_key.remove(&id) {
                if let Some(set) = self.pending.get_mut(&key) {
                    set.remove(&id);
                }
            }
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
        out["boxes_fired"] = self.boxes.into();
        out["boxes_by_kind"] = serde_json::json!(self.by_kind);
        out["best_profit_seen"] = if self.best_seen.is_finite() { self.best_seen.into() } else { serde_json::Value::Null };
        out["near_misses"] = self.near_misses.into();
        out["legs_filled"] = self.legs_filled.into();
        out["legs_unfilled"] = self.legs_unfilled.into();
        out["settlements"] = self.settled.into();
        out
    }
}
