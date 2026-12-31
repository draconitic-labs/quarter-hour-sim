//! The exchange side of a replay: recorded books, the simulated account's orders, and the
//! rules that decide when those orders fill.
//!
//! Recorded activity is fixed (it happened without us). Our orders interact with it in
//! four documented ways, each tagged on the fill (`FillHow`) for the fidelity report:
//!
//! 1. **Taking on arrival** — an order that crosses takes recorded resting liquidity,
//!    level by level up to its limit. What we take is remembered per level ("consumed",
//!    as in NautilusTrader) and subtracted from what later orders of ours can take, until
//!    the recorded level shrinks below it (those contracts left in the recording too).
//! 2. **Queue fills** — a resting order joins the back of its level; recorded trades at its
//!    price consume the queue ahead first (see `queue.rs`), then fill it.
//! 3. **Trade-through fills** — a recorded trade at a price worse for the taker than our
//!    resting price would have hit us first.
//! 4. **Crossed by an arrival** — a recorded order appearing at a price that crosses ours
//!    would have traded with us. This one is an assumption: the arriving order may have
//!    been post-only (rejected or repriced had we been there), so the risk-averse queue
//!    model does not use it.
//!
//! Recorded trades that would have hit contracts we already took are counted as
//! *displaced* (replay cannot say where they would have gone).

use std::collections::HashMap;

use qhsim_core::{
    book::{Book, Side},
    units::{Px, Qty},
};
use rust_decimal::Decimal;

use super::{
    account::Account,
    queue::QueueModel,
    types::{CancelReason, Fill, FillHow, MarketId, OrderId, OrderRequest, OrderUpdate, Reject, Tif},
};

#[derive(Debug, Default, Clone)]
pub struct WorldMarket {
    pub book: Book,
    pub valid: bool,
    pub closed: bool,
    /// Contracts we took from a recorded level, still unaccounted for by the recording.
    consumed: Vec<(Side, Px, Qty)>,
    /// Our resting orders here.
    resting: Vec<OrderId>,
    /// Valid tick grid: (start, end, step) in pips; empty = any pip.
    pub grid: Vec<(Px, Px, Px)>,
}

impl WorldMarket {
    fn consumed_at(&self, side: Side, px: Px) -> Qty {
        self.consumed.iter().find(|(s, p, _)| *s == side && *p == px).map(|(.., q)| *q).unwrap_or(0)
    }

    fn add_consumed(&mut self, side: Side, px: Px, qty: Qty) {
        match self.consumed.iter_mut().find(|(s, p, _)| *s == side && *p == px) {
            Some(entry) => entry.2 += qty,
            None => self.consumed.push((side, px, qty)),
        }
    }

    /// Caps consumed volume at what the recording still shows at that level.
    fn cap_consumed(&mut self, side: Side, px: Px) {
        let shown = self.book.qty_at(side, px);
        self.consumed.retain_mut(|(s, p, q)| {
            if *s == side && *p == px {
                *q = (*q).min(shown);
            }
            *q > 0
        });
    }

    fn on_grid(&self, px: Px) -> bool {
        if !(1..10_000).contains(&px) {
            return false;
        }
        self.grid.is_empty() || self.grid.iter().any(|(start, end, step)| px >= *start && px <= *end && (px - start) % step == 0)
    }
}

#[derive(Debug, Clone)]
pub struct LiveOrder {
    pub id: OrderId,
    pub req: OrderRequest,
    pub remaining: Qty,
    /// Estimated recorded volume ahead (contracts·100, fractional for probabilistic models).
    pub ahead: f64,
    /// Reductions of our level seen this millisecond, not yet claimed by a trade.
    pending: Qty,
    pub accepted_ms: i64,
    /// Collateral held for the resting remainder (Kalshi reserves it).
    reserve: Decimal,
}

/// Running counts for the fidelity report.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct ExchangeStats {
    pub orders: u64,
    pub rejected: u64,
    pub fills: u64,
    pub fills_by_how: HashMap<String, u64>,
    /// Recorded trade volume (centi) that would have hit contracts we had already taken.
    pub displaced_volume: Qty,
    /// Largest share of a level's displayed size our resting order represented.
    pub max_share_of_level: f64,
    /// Share of the level each resting order represented on arrival (for the median).
    #[serde(skip)]
    pub shares: Vec<f64>,
    /// Resting orders that were more than half of their level on arrival.
    pub majority_of_level: u64,
    /// First post-only rejections: (exchange ms, market, our px, opposite best px).
    pub post_only_examples: Vec<(i64, u32, i64, i64)>,
}

pub struct Exchange {
    pub markets: Vec<WorldMarket>,
    pub orders: HashMap<OrderId, LiveOrder>,
    pub queue: QueueModel,
    pub account: Account,
    /// Exchange millisecond of the reductions being held for trade attribution.
    pending_ms: i64,
    pending_orders: Vec<OrderId>,
    /// Updates produced, with their exchange time (ms); the engine delivers them.
    pub out: Vec<(i64, OrderUpdate)>,
    pub stats: ExchangeStats,
    /// Cash check on arrival (Kalshi rejects orders the balance cannot cover).
    pub check_funds: bool,
    /// Share of displayed size our orders can take (scenario "thinner books").
    pub depth: f64,
    /// Tape dataset (backfill): books are indicative top-of-book only. Taking is refused;
    /// resting orders fill only on trades through their price (plus at-price trades under
    /// the optimistic model) — the queue ahead is unknown.
    pub tape: bool,
}

impl Exchange {
    pub fn new(queue: QueueModel, account: Account) -> Self {
        Self {
            markets: Vec::new(),
            orders: HashMap::new(),
            queue,
            account,
            pending_ms: i64::MIN,
            pending_orders: Vec::new(),
            out: Vec::new(),
            stats: ExchangeStats::default(),
            check_funds: true,
            depth: 1.0,
            tape: false,
        }
    }

    pub fn ensure_market(&mut self, market: MarketId) {
        let index = market as usize;
        if self.markets.len() <= index {
            self.markets.resize_with(index + 1, WorldMarket::default);
        }
    }

    /// Advances the attribution clock: reductions of an earlier millisecond that no trade
    /// claimed are cancellations, allocated by the queue model.
    pub fn advance(&mut self, ex_ms: i64) {
        if ex_ms <= self.pending_ms {
            return;
        }
        self.pending_ms = ex_ms;
        if self.pending_orders.is_empty() {
            return;
        }
        for id in std::mem::take(&mut self.pending_orders) {
            let Some(order) = self.orders.get_mut(&id) else { continue };
            if order.pending <= 0 {
                continue;
            }
            let level_now = self.markets[order.req.market as usize].book.qty_at(order.req.side, order.req.px) as f64;
            order.ahead = self.queue.after_cancel(order.ahead, order.pending as f64, level_now);
            order.pending = 0;
        }
    }

    pub fn on_snapshot(&mut self, market: MarketId, bids: &[(Px, Qty)], asks: &[(Px, Qty)]) {
        self.ensure_market(market);
        let world = &mut self.markets[market as usize];
        world.book.set(bids, asks);
        world.valid = true;
        world.consumed.clear();
        // A fresh book bounds what can be ahead of our resting orders (not on a tape: its
        // sizes are nominal).
        if self.tape {
            return;
        }
        for id in world.resting.clone() {
            if let Some(order) = self.orders.get_mut(&id) {
                let shown = world.book.qty_at(order.req.side, order.req.px) as f64;
                order.ahead = order.ahead.min(shown);
                order.pending = 0;
            }
        }
    }

    pub fn darken(&mut self, market: MarketId) {
        self.ensure_market(market);
        self.markets[market as usize].valid = false;
    }

    pub fn darken_all(&mut self) {
        for world in &mut self.markets {
            world.valid = false;
        }
    }

    pub fn on_delta(&mut self, market: MarketId, side: Side, px: Px, dq: Qty, ex_ms: i64) {
        self.advance(ex_ms);
        self.ensure_market(market);
        let world = &mut self.markets[market as usize];
        if !world.valid {
            return;
        }
        if world.book.apply(side, px, dq).is_err() {
            world.valid = false;
            return;
        }
        if dq < 0 {
            world.cap_consumed(side, px);
            for id in &world.resting {
                if let Some(order) = self.orders.get_mut(id) {
                    if order.req.side == side && order.req.px == px {
                        order.pending += -dq;
                        if !self.pending_orders.contains(id) {
                            self.pending_orders.push(*id);
                        }
                    }
                }
            }
        } else if dq > 0 && self.queue != QueueModel::RiskAverse {
            // A recorded order arriving at a price that crosses one of ours would have
            // traded with us (recorded books never cross, so only our orders can).
            let crossing: Vec<OrderId> = world
                .resting
                .iter()
                .copied()
                .filter(|id| {
                    self.orders.get(id).is_some_and(|order| {
                        order.req.side == side.opposite()
                            && match order.req.side {
                                Side::Bid => order.req.px >= px,
                                Side::Ask => order.req.px <= px,
                            }
                    })
                })
                .collect();
            let mut left = dq - world.consumed_at(side, px);
            for id in crossing {
                if left <= 0 {
                    break;
                }
                let take = self.orders[&id].remaining.min(left);
                left -= take;
                self.markets[market as usize].add_consumed(side, px, take);
                self.maker_fill(id, take, ex_ms, FillHow::MakerCrossedByArrival);
            }
        }
    }

    pub fn on_trade(&mut self, market: MarketId, taker_yes: bool, px: Px, qty: Qty, ex_ms: i64) {
        self.advance(ex_ms);
        self.ensure_market(market);
        // The side the recorded taker consumed: a YES taker hits YES asks.
        let hit = if taker_yes { Side::Ask } else { Side::Bid };
        let world = &self.markets[market as usize];
        // Volume that would have hit contracts we already took.
        let consumed = world.consumed_at(hit, px);
        if consumed > 0 {
            self.stats.displaced_volume += consumed.min(qty);
        }
        let mut ours: Vec<OrderId> = world.resting.iter().copied().filter(|id| self.orders.get(id).is_some_and(|order| order.req.side == hit)).collect();
        // Price priority for the taker (lowest ask / highest bid first), then time.
        ours.sort_by_key(|id| {
            let order = &self.orders[id];
            let priority = match hit {
                Side::Ask => order.req.px,
                Side::Bid => -order.req.px,
            };
            (priority, order.accepted_ms, *id)
        });
        // The trade explains held reductions at its price first (they are not cancels).
        for id in &ours {
            if let Some(order) = self.orders.get_mut(id) {
                if order.req.px == px {
                    let claimed = order.pending.min(qty);
                    order.pending -= claimed;
                }
            }
        }
        // One volume budget: our better-priced orders are reached first (the taker would
        // have hit them before the recorded level), then the queue at the trade's price.
        let mut volume = qty as f64;
        for id in &ours {
            if volume <= 0.0 {
                break;
            }
            let Some(order) = self.orders.get_mut(id) else { continue };
            let through = match hit {
                Side::Ask => order.req.px < px,
                Side::Bid => order.req.px > px,
            };
            if through {
                order.ahead = 0.0;
                let take = order.remaining.min(volume.floor() as Qty);
                volume -= take as f64;
                self.maker_fill(*id, take, ex_ms, FillHow::MakerTradeThrough);
            } else if order.req.px == px {
                let ahead = order.ahead;
                if volume <= ahead {
                    order.ahead = ahead - volume;
                    volume = 0.0;
                } else {
                    order.ahead = 0.0;
                    let take = order.remaining.min((volume - ahead).floor() as Qty);
                    volume -= ahead + take as f64;
                    self.maker_fill(*id, take, ex_ms, FillHow::MakerQueue);
                }
            }
        }
    }

    fn maker_fill(&mut self, id: OrderId, qty: Qty, ex_ms: i64, how: FillHow) {
        if qty <= 0 {
            return;
        }
        let Some(order) = self.orders.get_mut(&id) else { return };
        // Release the filled part's collateral before paying for it.
        let release = if order.remaining > 0 { order.reserve * Decimal::from(qty) / Decimal::from(order.remaining) } else { order.reserve };
        order.reserve -= release;
        self.account.reserved -= release;
        order.remaining -= qty;
        let req = order.req.clone();
        let done = order.remaining <= 0;
        let fee = self.account.fill(id, req.market, req.side, req.px, qty, false);
        let cash_after = self.account.cash;
        self.record_fill(Fill { id, market: req.market, side: req.side, px: req.px, qty, taker: false, fee, exchange_ms: ex_ms, tag: req.tag, how, cash_after });
        if done {
            self.remove(id);
        }
    }

    fn record_fill(&mut self, fill: Fill) {
        self.stats.fills += 1;
        *self.stats.fills_by_how.entry(format!("{:?}", fill.how)).or_default() += 1;
        self.out.push((fill.exchange_ms, OrderUpdate::Fill(fill)));
    }

    fn remove(&mut self, id: OrderId) {
        if let Some(order) = self.orders.remove(&id) {
            self.account.reserved -= order.reserve;
            let world = &mut self.markets[order.req.market as usize];
            world.resting.retain(|other| *other != id);
            self.account.forget_order(id);
        }
    }

    /// An order reaches the exchange at `ex_ms`.
    pub fn arrive(&mut self, id: OrderId, req: OrderRequest, ex_ms: i64) {
        self.advance(ex_ms);
        self.ensure_market(req.market);
        self.stats.orders += 1;
        let reject = |this: &mut Self, reason: Reject| {
            this.stats.rejected += 1;
            this.out.push((ex_ms, OrderUpdate::Rejected { id, reason }));
        };
        let world = &self.markets[req.market as usize];
        if world.closed {
            return reject(self, Reject::MarketClosed);
        }
        if !world.valid {
            return reject(self, Reject::BookDark);
        }
        if !world.on_grid(req.px) {
            return reject(self, Reject::InvalidPrice);
        }
        if req.qty <= 0 {
            return reject(self, Reject::InvalidQty);
        }
        if self.check_funds && self.account.order_cost(req.side, req.px, req.qty) > self.account.cash - self.account.reserved {
            return reject(self, Reject::InsufficientFunds);
        }
        let opposite = req.side.opposite();
        let crosses = |book: &Book| match req.side {
            Side::Bid => book.best_ask().is_some_and(|(ask, _)| ask <= req.px),
            Side::Ask => book.best_bid().is_some_and(|(bid, _)| bid >= req.px),
        };
        if self.tape && crosses(&world.book) {
            return reject(self, Reject::NoDepth);
        }
        if req.post_only && crosses(&world.book) {
            if self.stats.post_only_examples.len() < 20 {
                let opposite_best = world.book.best(req.side.opposite()).map(|(px, _)| px).unwrap_or_default();
                self.stats.post_only_examples.push((ex_ms, req.market, req.px, opposite_best));
            }
            return reject(self, Reject::PostOnlyCross);
        }
        self.out.push((ex_ms, OrderUpdate::Accepted { id, exchange_ms: ex_ms }));
        // Take recorded liquidity up to the limit, best price first.
        let levels: Vec<(Px, Qty)> = match req.side {
            Side::Bid => world.book.asks.iter().copied().take_while(|(px, _)| *px <= req.px).collect(),
            Side::Ask => world.book.bids.iter().rev().copied().take_while(|(px, _)| *px >= req.px).collect(),
        };
        let mut remaining = req.qty;
        for (px, _) in levels {
            if remaining <= 0 {
                break;
            }
            let world = &self.markets[req.market as usize];
            let shown = (world.book.qty_at(opposite, px) as f64 * self.depth).floor() as Qty;
            let take = (shown - world.consumed_at(opposite, px)).max(0).min(remaining);
            if take <= 0 {
                continue;
            }
            remaining -= take;
            self.markets[req.market as usize].add_consumed(opposite, px, take);
            let fee = self.account.fill(id, req.market, req.side, px, take, true);
            let cash_after = self.account.cash;
            self.record_fill(Fill { id, market: req.market, side: req.side, px, qty: take, taker: true, fee, exchange_ms: ex_ms, tag: req.tag, how: FillHow::TakerRecorded, cash_after });
        }
        if remaining <= 0 {
            self.account.forget_order(id);
            return;
        }
        match req.tif {
            Tif::Ioc => {
                self.account.forget_order(id);
                self.out.push((ex_ms, OrderUpdate::Cancelled { id, remaining, reason: CancelReason::Ioc }));
            }
            Tif::Gtc => {
                let world = &mut self.markets[req.market as usize];
                let shown = world.book.qty_at(req.side, req.px);
                let share = remaining as f64 / (shown + remaining) as f64;
                self.stats.max_share_of_level = self.stats.max_share_of_level.max(share);
                self.stats.shares.push(share);
                if share > 0.5 {
                    self.stats.majority_of_level += 1;
                }
                world.resting.push(id);
                let reserve = self.account.order_cost(req.side, req.px, remaining);
                self.account.reserved += reserve;
                let ahead = match (self.tape, self.queue) {
                    (true, QueueModel::Optimistic) => 0.0,
                    (true, _) => f64::INFINITY,
                    (false, _) => shown as f64,
                };
                self.orders.insert(id, LiveOrder { id, req, remaining, ahead, pending: 0, accepted_ms: ex_ms, reserve });
            }
        }
    }

    /// A cancel reaches the exchange at `ex_ms`.
    pub fn cancel(&mut self, id: OrderId, ex_ms: i64, reason: CancelReason) {
        self.advance(ex_ms);
        match self.orders.get(&id) {
            Some(order) => {
                let remaining = order.remaining;
                self.remove(id);
                self.out.push((ex_ms, OrderUpdate::Cancelled { id, remaining, reason }));
            }
            None => self.out.push((ex_ms, OrderUpdate::CancelTooLate { id })),
        }
    }

    /// Expires resting orders whose expiry has passed.
    pub fn expire(&mut self, now_ms: i64) {
        let mut due: Vec<OrderId> = self.orders.values().filter(|order| order.req.expire_ms.is_some_and(|at| at <= now_ms)).map(|order| order.id).collect();
        due.sort_unstable();
        for id in due {
            self.cancel(id, now_ms, CancelReason::Expired);
        }
    }

    /// Trading ends at close: resting orders are cancelled.
    pub fn close_market(&mut self, market: MarketId, ex_ms: i64) {
        self.ensure_market(market);
        self.markets[market as usize].closed = true;
        for id in self.markets[market as usize].resting.clone() {
            self.cancel(id, ex_ms, CancelReason::MarketClosed);
        }
    }

    /// Takes what we took out of the book itself and forgets the overlay (a market about to
    /// be generated: no recording will show those levels shrink).
    pub fn absorb_consumed(&mut self, market: MarketId) {
        self.ensure_market(market);
        let world = &mut self.markets[market as usize];
        for (side, px, qty) in std::mem::take(&mut world.consumed) {
            let present = world.book.qty_at(side, px);
            let _ = world.book.apply(side, px, -qty.min(present));
        }
    }

    /// Forgets what we took from a market's levels (a generated book is reduced directly).
    pub fn clear_consumed(&mut self, market: MarketId) {
        self.ensure_market(market);
        self.markets[market as usize].consumed.clear();
    }

    /// Drops every resting order without notice (end of a replay period).
    pub fn drop_all_orders(&mut self) {
        for id in self.orders.keys().copied().collect::<Vec<_>>() {
            self.remove(id);
        }
    }

    /// Settles a market: pays the account.
    pub fn settle(&mut self, market: MarketId, yes_won: bool) -> (Qty, Decimal) {
        self.account.settle(market, yes_won)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn exchange(model: QueueModel) -> Exchange {
        let mut exchange = Exchange::new(model, Account::new(Decimal::from_str("1000").unwrap()));
        exchange.on_snapshot(0, &[(4800, 1000), (4700, 500)], &[(5200, 300), (5300, 400)]);
        exchange
    }

    fn order(side: Side, px: Px, qty: Qty, tif: Tif) -> OrderRequest {
        OrderRequest { market: 0, side, px, qty, tif, post_only: false, expire_ms: None, tag: 0 }
    }

    fn fills(exchange: &Exchange) -> Vec<(Px, Qty, bool, FillHow)> {
        exchange
            .out
            .iter()
            .filter_map(|(_, update)| match update {
                OrderUpdate::Fill(fill) => Some((fill.px, fill.qty, fill.taker, fill.how)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn taker_walks_levels_and_consumption_is_not_spent_twice() {
        let mut ex = exchange(QueueModel::RiskAverse);
        // Buy 5 YES up to 0.53: 3 at 0.52, 2 at 0.53 (×100).
        ex.arrive(1, order(Side::Bid, 5300, 500, Tif::Ioc), 10);
        assert_eq!(fills(&ex), vec![(5200, 300, true, FillHow::TakerRecorded), (5300, 200, true, FillHow::TakerRecorded)]);
        // A second order cannot take the same 0.52 contracts again.
        ex.out.clear();
        ex.arrive(2, order(Side::Bid, 5200, 100, Tif::Ioc), 11);
        assert!(fills(&ex).is_empty());
        assert!(matches!(ex.out.last(), Some((_, OrderUpdate::Cancelled { remaining: 100, reason: CancelReason::Ioc, .. }))));
        // The recording later shows the 0.52 level emptied (by someone else): consumption
        // is capped, and new liquidity there is fully available.
        ex.on_delta(0, Side::Ask, 5200, -300, 12);
        ex.on_delta(0, Side::Ask, 5200, 150, 13);
        ex.out.clear();
        ex.arrive(3, order(Side::Bid, 5200, 100, Tif::Ioc), 14);
        assert_eq!(fills(&ex), vec![(5200, 100, true, FillHow::TakerRecorded)]);
    }

    #[test]
    fn maker_fills_only_after_the_queue_ahead_trades() {
        let mut ex = exchange(QueueModel::RiskAverse);
        ex.arrive(1, order(Side::Bid, 4800, 200, Tif::Gtc), 10); // 1000 ahead
        assert_eq!(ex.orders.get(&1).map(|order| order.ahead), Some(1000.0));
        // A YES-selling taker trades 600 at 0.48: the reduction comes first, then the print.
        ex.on_delta(0, Side::Bid, 4800, -600, 20);
        ex.on_trade(0, false, 4800, 600, 20);
        assert_eq!(ex.orders.get(&1).map(|order| order.ahead), Some(400.0));
        assert!(fills(&ex).is_empty());
        // 100 cancelled (no trade): risk-averse does not advance, but caps at the level.
        ex.on_delta(0, Side::Bid, 4800, -100, 30);
        ex.advance(31);
        assert_eq!(ex.orders.get(&1).map(|order| order.ahead), Some(300.0));
        // A 450 trade: 300 ahead, then 150 of ours.
        ex.on_delta(0, Side::Bid, 4800, -300, 40);
        ex.on_trade(0, false, 4800, 450, 40);
        assert_eq!(fills(&ex), vec![(4800, 150, false, FillHow::MakerQueue)]);
        assert_eq!(ex.orders[&1].remaining, 50);
    }

    #[test]
    fn linear_model_advances_on_cancels() {
        let mut ex = exchange(QueueModel::Linear);
        ex.arrive(1, order(Side::Bid, 4800, 100, Tif::Gtc), 10); // 1000 ahead, then others join
        ex.on_delta(0, Side::Bid, 4800, 500, 11); // 500 behind
        ex.on_delta(0, Side::Bid, 4800, -150, 12); // 150 cancelled: 2/3 ahead → 100
        ex.advance(13);
        assert!((ex.orders.get(&1).map(|order| order.ahead).unwrap() - 900.0).abs() < 1e-9);
    }

    #[test]
    fn trade_through_and_crossing_arrivals_fill_resting_orders() {
        let mut ex = exchange(QueueModel::RiskAverse);
        // Our ask at 0.51 (between 0.48 and 0.52): a YES taker printing at 0.52 hits us first.
        ex.arrive(1, order(Side::Ask, 5100, 200, Tif::Gtc), 10);
        ex.on_delta(0, Side::Ask, 5200, -300, 20);
        ex.on_trade(0, true, 5200, 300, 20);
        assert_eq!(fills(&ex), vec![(5100, 200, false, FillHow::MakerTradeThrough)]);
        // Our bid at 0.50; a recorded YES ask appears at 0.49 → it trades with us — except
        // under the risk-averse model (the arriving order may have been post-only).
        ex.out.clear();
        ex.arrive(9, order(Side::Bid, 5000, 100, Tif::Gtc), 29);
        ex.on_delta(0, Side::Ask, 4900, 40, 29);
        assert!(fills(&ex).is_empty());
        ex.cancel(9, 29, CancelReason::Requested);
        ex.on_delta(0, Side::Ask, 4900, -40, 29);
        let mut ex = exchange(QueueModel::Linear);
        ex.arrive(2, order(Side::Bid, 5000, 100, Tif::Gtc), 30);
        ex.on_delta(0, Side::Ask, 4900, 40, 31);
        assert_eq!(fills(&ex), vec![(5000, 40, false, FillHow::MakerCrossedByArrival)]);
        assert_eq!(ex.orders[&2].remaining, 60);
    }

    #[test]
    fn post_only_rejects_crossing_and_cancels_race_fills() {
        let mut ex = exchange(QueueModel::RiskAverse);
        let mut crossing = order(Side::Bid, 5200, 100, Tif::Gtc);
        crossing.post_only = true;
        ex.arrive(1, crossing, 10);
        assert!(matches!(ex.out.last(), Some((_, OrderUpdate::Rejected { reason: Reject::PostOnlyCross, .. }))));
        // The research's cancellation race: accepted at 12, executed at 15, the cancel sent
        // at 18 arrives at 30 — too late.
        ex.arrive(2, order(Side::Ask, 5100, 100, Tif::Gtc), 12);
        ex.on_trade(0, true, 5200, 100, 15);
        ex.cancel(2, 30, CancelReason::Requested);
        assert!(matches!(ex.out.last(), Some((_, OrderUpdate::CancelTooLate { id: 2 }))));
    }

    #[test]
    fn one_trade_never_fills_more_than_its_volume() {
        // Review finding: asks at 0.51 and 0.52, a YES taker buys 100 at 0.52.
        let mut ex = exchange(QueueModel::RiskAverse);
        ex.arrive(1, order(Side::Ask, 5100, 10_000, Tif::Gtc), 10);
        ex.arrive(2, order(Side::Ask, 5200, 10_000, Tif::Gtc), 11);
        ex.on_delta(0, Side::Ask, 5200, -100, 20);
        ex.on_trade(0, true, 5200, 100, 20);
        let total: Qty = fills(&ex).iter().map(|fill| fill.1).sum();
        assert_eq!(total, 100);
        assert_eq!(fills(&ex)[0], (5100, 100, false, FillHow::MakerTradeThrough));
    }

    #[test]
    fn resting_orders_reserve_collateral() {
        // Review finding: a $10 account must not rest three $8.90 bids.
        let mut ex = Exchange::new(QueueModel::RiskAverse, Account::new(Decimal::from(10)));
        ex.on_snapshot(0, &[(4800, 1000)], &[(9000, 100)]);
        ex.arrive(1, order(Side::Bid, 8900, 1000, Tif::Gtc), 10);
        ex.arrive(2, order(Side::Bid, 8900, 1000, Tif::Gtc), 11);
        assert!(matches!(ex.out.last(), Some((_, OrderUpdate::Rejected { reason: Reject::InsufficientFunds, .. }))));
        // Cancelling releases it.
        ex.cancel(1, 12, CancelReason::Requested);
        assert_eq!(ex.account.reserved, Decimal::ZERO);
        ex.arrive(3, order(Side::Bid, 8900, 1000, Tif::Gtc), 13);
        assert!(ex.orders.contains_key(&3));
    }

    #[test]
    fn fills_reconcile_with_the_account() {
        let mut ex = exchange(QueueModel::RiskAverse);
        ex.arrive(1, order(Side::Bid, 5300, 500, Tif::Ioc), 10);
        let spent: Decimal = fills(&ex).iter().map(|(px, qty, ..)| Decimal::new(*px, 4) * Decimal::new(*qty, 2)).sum();
        let fees: Decimal = ex.out.iter().filter_map(|(_, update)| if let OrderUpdate::Fill(fill) = update { Some(fill.fee) } else { None }).sum();
        assert_eq!(ex.account.cash, Decimal::from_str("1000").unwrap() - spent - fees);
        assert_eq!(ex.account.positions[&0].net, 500);
    }
}
