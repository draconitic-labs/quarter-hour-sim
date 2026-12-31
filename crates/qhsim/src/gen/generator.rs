//! Generating a market's order flow once the run takes it over (reactive mode).
//!
//! From the takeover instant the market's background book is a copy of the recorded one;
//! afterwards every change is drawn from the fitted model, conditioned on the state of the
//! *effective* book (background plus the strategy's resting orders), on the fair value
//! implied by the recorded CF path, and on that fair value's move over the next `LEAD_MS`
//! of the path (informed flow: takers hit quotes the index is about to make stale, makers
//! pull them first — the strategy itself never sees ahead). The generator emits ordinary records (a level change,
//! then the trade print, as Kalshi does), so the exchange code that fills our orders in
//! replay fills them here too — the difference is that here the flow responds to us.
//!
//! - Market orders take a sampled multiple of the effective best queue, walking levels;
//!   at a level holding our order, the generator removes only the background part (the
//!   exchange fills ours from the queue estimate it shares with the generator).
//! - Adds inside the spread never cross our resting orders (a background maker would not
//!   trade with us by accident; a taker does that through a market order).
//! - Cancels only remove background size.
//! - After a market order a follow-on one comes with the fitted burst probability.
//! - With one side of the book empty, a quote appears near the fair value at the rate
//!   the model gives inside quotes for that (τ, p).

use std::collections::HashMap;

use qhsim_core::{
    book::{Book, Side},
    fair::Volatility,
    market::Rule,
    settle::IndexSeries,
    store::Body,
    units::{Px, Qty, E10_SCALE},
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::{
    model::Model,
    state::{lead_rel, orient, project, tick_at, EventKind, State},
};
use crate::sim::types::{MarketId, Us};

/// One of our resting orders as the generator must respect it (passed in the exchange's
/// time priority).
#[derive(Debug, Clone, Copy)]
pub struct Ours {
    pub side: Side,
    pub px: Px,
    pub remaining: Qty,
    /// Background volume ahead of it (the exchange's estimate).
    pub ahead: f64,
}

pub struct GenMarket {
    pub book: Book,
    pub grid: Vec<(Px, Px, Px)>,
    pub rule: Rule,
    pub decimals: u32,
    pub close_ms: i64,
    pub index: u16,
    /// The series' size scale (contracts): add sizes are drawn in these units.
    pub scale: f32,
    /// Invalidates scheduled events after a state change.
    pub epoch: u64,
    seq: u64,
    rng: ChaCha8Rng,
    follow: Option<(Us, Side)>,
}

#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct GenStats {
    pub takeovers: u64,
    pub events: HashMap<String, u64>,
    pub one_sided_quotes: u64,
    pub follow_ons: u64,
    /// Events after which the background book was found crossed (by kind); repaired.
    pub crossed_after: HashMap<String, u64>,
}

pub struct Generator {
    pub model: Model,
    pub markets: HashMap<MarketId, GenMarket>,
    pub vol: HashMap<u16, Volatility>,
    pub stats: GenStats,
    seed: u64,
}

/// Synthetic subscription id of generated records (never collides with Kalshi's).
pub const GEN_SID: u32 = u32::MAX;

impl Generator {
    pub fn new(model: Model, seed: u64) -> Self {
        Self { model, markets: HashMap::new(), vol: HashMap::new(), stats: GenStats::default(), seed }
    }

    /// Whether the fair value can be computed for markets on `index`.
    pub fn ready(&self, index: u16) -> bool {
        self.vol.get(&index).is_some_and(|vol| vol.sigma().is_some())
    }

    pub fn is_generated(&self, market: MarketId) -> bool {
        self.markets.contains_key(&market)
    }

    pub fn observe_cf(&mut self, index: u16, src_ms: i64, value: i64) {
        self.vol.entry(index).or_default().observe(src_ms, value as f64 / E10_SCALE as f64);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn takeover(&mut self, market: MarketId, series: &str, book: &Book, grid: Vec<(Px, Px, Px)>, rule: Rule, decimals: u32, close_ms: i64, index: u16) {
        let scale = self.model.scale_for(series);
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        rng.set_stream(1_000 + u64::from(market));
        self.stats.takeovers += 1;
        self.markets.insert(market, GenMarket { book: book.clone(), grid, rule, decimals, close_ms, index, scale, epoch: 0, seq: 0, rng, follow: None });
    }

    /// The fair value of a generated market at `now_ms` and its move over the next
    /// `LEAD_MS`, from the CF path (`cf` holds the prints read so far, a few seconds ahead
    /// of the world).
    pub fn fair(&self, market: MarketId, now_ms: i64, cf: &[IndexSeries]) -> Option<(f64, f64)> {
        let gen = self.markets.get(&market)?;
        let sigma = self.vol.get(&gen.index)?.sigma()?;
        super::fit::fair_and_lead(cf.get(gen.index as usize)?, sigma, gen.rule, gen.decimals, gen.close_ms, now_ms)
    }

    /// The effective book: background plus our resting orders.
    fn effective(book: &Book, ours: &[Ours]) -> Book {
        let mut effective = book.clone();
        for order in ours {
            let _ = effective.apply(order.side, order.px, order.remaining);
        }
        effective
    }

    /// Total event rate of a generated market now, and its state (None: one-sided book).
    pub fn rate(&self, market: MarketId, now_ms: i64, (fair, lead): (f64, f64), ours: &[Ours]) -> (f64, Option<State>) {
        let Some(gen) = self.markets.get(&market) else { return (0.0, None) };
        if now_ms >= gen.close_ms {
            return (0.0, None);
        }
        let effective = Self::effective(&gen.book, ours);
        let tau = (gen.close_ms - now_ms) as f64 / 1000.0;
        match project(&effective, fair, lead, tau, &gen.grid) {
            Some(state) => (self.model.total_rate(state.index), Some(state)),
            None => {
                // One side (or both) empty: the fitted rate of a quote appearing there.
                let missing_bid = effective.best_bid().is_none();
                let canonical_missing_ask = missing_bid == (fair > 0.5);
                let rate = if effective.best_bid().is_none() && effective.best_ask().is_none() { 1.0 } else { self.model.one_sided_rate(tau, fair, canonical_missing_ask) };
                (rate, None)
            }
        }
    }

    /// Time of the next event (µs), drawn afresh (exponential waits are memoryless).
    pub fn next_at(&mut self, market: MarketId, now_us: Us, rate: f64) -> Option<Us> {
        let gen = self.markets.get_mut(&market)?;
        gen.epoch += 1;
        let mut at = None;
        if rate > 0.0 {
            let wait = -(1.0 - gen.rng.gen::<f64>()).ln() / rate;
            at = Some(now_us + (wait * 1_000_000.0).max(1.0) as Us);
        }
        if let Some((follow_at, _)) = gen.follow {
            at = Some(at.map_or(follow_at, |at: Us| at.min(follow_at)));
        }
        at.filter(|at| *at < gen.close_ms * 1000)
    }

    pub fn epoch(&self, market: MarketId) -> u64 {
        self.markets.get(&market).map_or(0, |gen| gen.epoch)
    }

    /// Draws and applies one event; returns the records to feed through the world.
    pub fn step(&mut self, market: MarketId, now_us: Us, fair: (f64, f64), ours: &[Ours]) -> Vec<Body> {
        let (mut out, label) = self.step_inner(market, now_us, fair, ours);
        // Invariant: the background book never crosses. If an event broke it, the
        // crossing levels on the side that moved (the side the event added to; bids if
        // unknown) are withdrawn and the event is counted.
        let moved = out.iter().rev().find_map(|body| match body {
            Body::Delta { side, dq, .. } if *dq > 0 => Some(*side),
            _ => None,
        });
        if let Some(gen) = self.markets.get_mut(&market) {
            if gen.book.is_crossed() {
                *self.stats.crossed_after.entry(label).or_default() += 1;
                let side = moved.unwrap_or(Side::Bid);
                while gen.book.is_crossed() {
                    let Some((px, qty)) = gen.book.best(side) else { break };
                    if gen.book.apply(side, px, -qty).is_ok() {
                        let seq = next_seq(gen);
                        out.push(Body::Delta { m: 0, sid: GEN_SID, seq, side, px, dq: -qty });
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    fn step_inner(&mut self, market: MarketId, now_us: Us, (fair, lead): (f64, f64), ours: &[Ours]) -> (Vec<Body>, String) {
        let now_ms = now_us.div_euclid(1000);
        let model = &self.model;
        let Some(gen) = self.markets.get_mut(&market) else { return (Vec::new(), String::new()) };
        let effective = Self::effective(&gen.book, ours);
        let tau = (gen.close_ms - now_ms) as f64 / 1000.0;
        let mut out = Vec::new();
        // A due follow-on market order takes precedence.
        if let Some((follow_at, side)) = gen.follow {
            if follow_at <= now_us {
                gen.follow = None;
                self.stats.follow_ons += 1;
                let state = project(&effective, fair, lead, tau, &gen.grid);
                let kind = if side == Side::Bid { EventKind::MarketSell } else { EventKind::MarketBuy };
                market_order(model, gen, &effective, ours, state, kind, &mut out, now_us);
                record(&mut self.stats, kind);
                return (out, "follow-on".into());
            }
        }
        let Some(state) = project(&effective, fair, lead, tau, &gen.grid) else {
            // One side empty: a quote appears there near the fair value.
            self.stats.one_sided_quotes += 1;
            let side = if effective.best_bid().is_none() { Side::Bid } else { Side::Ask };
            let tick = tick_at(&gen.grid, (fair * 10_000.0) as Px).max(1);
            let fair_px = ((fair * 10_000.0) as Px / tick) * tick;
            let px = match side {
                Side::Bid => (fair_px - tick).min(effective.best_ask().map_or(Px::MAX, |(ask, _)| ask - tick)),
                Side::Ask => (fair_px + tick).max(effective.best_bid().map_or(0, |(bid, _)| bid + tick)),
            }
            .clamp(tick, 10_000 - tick);
            // Refill sizes are kept per canonical side and (τ, p) cell.
            let canonical_ask = (side == Side::Ask) != (fair > 0.5);
            let size = model.draw_refill(canonical_ask, super::state::size_cell(tau, fair), &mut gen.rng).unwrap_or(1.0) * gen.scale;
            add(gen, side, px, ((size * 100.0) as Qty).max(1), &mut out);
            return (out, "one-sided quote".into());
        };
        let canonical = model.draw_kind(state.index, &mut gen.rng);
        let kind = orient(canonical, state.mirrored);
        record(&mut self.stats, canonical);
        let side = kind.side();
        match kind {
            EventKind::MarketSell | EventKind::MarketBuy => market_order(model, gen, &effective, ours, Some(state), kind, &mut out, now_us),
            EventKind::AddBestBid | EventKind::AddBestAsk => {
                if let Some((px, _)) = effective.best(side) {
                    let size = model.draw_size(canonical, state.size_cell, &mut gen.rng).unwrap_or(1.0) * gen.scale;
                    add(gen, side, px, ((size * 100.0) as Qty).max(1), &mut out);
                }
            }
            EventKind::AddInsideBid | EventKind::AddInsideAsk => {
                // Makers re-quote around the fair value: the new quote's distance from it is
                // drawn from the recorded inside quotes, then kept strictly inside the
                // effective spread (or it joins the best when there is no room).
                let (Some((bid, _)), Some((ask, _))) = (effective.best_bid(), effective.best_ask()) else { return (out, format!("{canonical:?}")) };
                let tick = tick_at(&gen.grid, bid).max(1);
                let from_fair = model.draw_inside_from_fair(canonical.side() == Side::Ask, state.size_cell, &mut gen.rng) as f64;
                let fair_px = fair * 10_000.0;
                let target = match side {
                    Side::Bid => ((fair_px - from_fair * tick as f64) / tick as f64).floor() as Px * tick,
                    Side::Ask => ((fair_px + from_fair * tick as f64) / tick as f64).ceil() as Px * tick,
                };
                // No room inside a one-tick spread: the quote joins its side's best.
                let (low, high) = (bid + tick, ask - tick);
                let px = if low <= high { target.clamp(low, high) } else { effective.best(side).map_or(target, |(best, _)| best) };
                let size = model.draw_size(canonical, state.size_cell, &mut gen.rng).unwrap_or(1.0) * gen.scale;
                add(gen, side, px, ((size * 100.0) as Qty).max(1), &mut out);
            }
            EventKind::CancelBestBid | EventKind::CancelBestAsk => {
                if let Some((px, _)) = effective.best(side) {
                    let background = gen.book.qty_at(side, px);
                    let ratio = model.draw_size(canonical, state.size_cell, &mut gen.rng).unwrap_or(0.5);
                    let mut size = ((background as f32 * ratio).ceil() as Qty).clamp(0, background);
                    // Where the data shows (almost) no one-sided books, a cancel does not
                    // empty a side's last level.
                    let last_level = gen.book.side(side).len() == 1;
                    if last_level && model.one_sided_share(tau) < 0.02 {
                        size = size.min(background - 100);
                    }
                    remove(gen, side, px, size, &mut out);
                }
            }
            EventKind::AddDeepBid | EventKind::AddDeepAsk | EventKind::CancelDeepBid | EventKind::CancelDeepAsk => {
                let level = usize::from(model.draw_deep_level(canonical, &mut gen.rng)).max(2);
                let Some((best, _)) = effective.best(side) else { return (out, format!("{canonical:?}")) };
                let tick = tick_at(&gen.grid, best).max(1);
                let levels: Vec<Px> = match side {
                    Side::Bid => gen.book.bids.iter().rev().map(|(px, _)| *px).filter(|px| *px < best).collect(),
                    Side::Ask => gen.book.asks.iter().map(|(px, _)| *px).filter(|px| *px > best).collect(),
                };
                let adding = matches!(kind, EventKind::AddDeepBid | EventKind::AddDeepAsk);
                if adding {
                    // A recorded distance behind the best (fills holes as real deep orders
                    // do); the level index only when the cell has no samples.
                    let px = match model.draw_deep_ticks(canonical.side() == Side::Ask, state.size_cell, &mut gen.rng) {
                        Some(behind) => match side {
                            Side::Bid => best - Px::from(behind) * tick,
                            Side::Ask => best + Px::from(behind) * tick,
                        },
                        None => levels.get(level - 2).copied().unwrap_or(match side {
                            Side::Bid => best - (level as Px - 1) * tick,
                            Side::Ask => best + (level as Px - 1) * tick,
                        }),
                    };
                    if (1..10_000).contains(&px) {
                        let size = model.draw_size(canonical, state.size_cell, &mut gen.rng).unwrap_or(1.0) * gen.scale;
                        add(gen, side, px, ((size * 100.0) as Qty).max(1), &mut out);
                    }
                } else if let Some(px) = levels.get(level - 2).copied() {
                    // Only a level that exists at that depth (far resting liquidity is not
                    // erased because the generated book happens to be shallower).
                    let background = gen.book.qty_at(side, px);
                    let ratio = model.draw_size(canonical, state.size_cell, &mut gen.rng).unwrap_or(0.5);
                    let size = ((background as f32 * ratio).ceil() as Qty).clamp(0, background);
                    remove(gen, side, px, size, &mut out);
                }
            }
        }
        (out, format!("{canonical:?}"))
    }

    /// Our taker fill removed background size from a generated level: the generator's
    /// book loses it, and the returned deltas take it out of the world's book (and the
    /// strategy's view) as Kalshi would publish it.
    pub fn taken(&mut self, market: MarketId, side: Side, px: Px, qty: Qty) -> Vec<Body> {
        let mut out = Vec::new();
        if let Some(gen) = self.markets.get_mut(&market) {
            let present = gen.book.qty_at(side, px);
            remove(gen, side, px, qty.min(present), &mut out);
        }
        out
    }
}

fn record(stats: &mut GenStats, kind: EventKind) {
    *stats.events.entry(format!("{kind:?}")).or_default() += 1;
}

fn next_seq(gen: &mut GenMarket) -> u64 {
    gen.seq += 1;
    gen.seq
}

fn add(gen: &mut GenMarket, side: Side, px: Px, qty: Qty, out: &mut Vec<Body>) {
    if qty <= 0 || !(1..10_000).contains(&px) {
        return;
    }
    if gen.book.apply(side, px, qty).is_ok() {
        let seq = next_seq(gen);
        out.push(Body::Delta { m: 0, sid: GEN_SID, seq, side, px, dq: qty });
    }
}

fn remove(gen: &mut GenMarket, side: Side, px: Px, qty: Qty, out: &mut Vec<Body>) {
    if qty <= 0 {
        return;
    }
    if gen.book.apply(side, px, -qty).is_ok() {
        let seq = next_seq(gen);
        out.push(Body::Delta { m: 0, sid: GEN_SID, seq, side, px, dq: -qty });
    }
}

/// A market order: a sampled multiple of the effective best queue, walking levels. At a
/// level with our orders, only the background part leaves the generator's book.
#[allow(clippy::too_many_arguments)]
fn market_order(model: &Model, gen: &mut GenMarket, effective: &Book, ours: &[Ours], state: Option<State>, kind: EventKind, out: &mut Vec<Body>, now_us: Us) {
    // The side the taker hits: a market sell hits bids.
    let hit = if kind == EventKind::MarketSell { Side::Bid } else { Side::Ask };
    let Some((_, best_qty)) = effective.best(hit) else { return };
    let (canonical, cell, rel) = match state {
        Some(state) => {
            let canonical = orient(kind, state.mirrored);
            (canonical, state.size_cell, lead_rel(state.index, canonical))
        }
        None => (kind, 0, 1),
    };
    let units = model.draw_mo_size(canonical, cell, rel, &mut gen.rng).unwrap_or(0.5).max(0.0001);
    let _ = best_qty;
    let mut volume = ((units * gen.scale * 100.0).round() as Qty).max(1);
    let levels: Vec<(Px, Qty)> = match hit {
        Side::Bid => effective.bids.iter().rev().copied().collect(),
        Side::Ask => effective.asks.clone(),
    };
    let taker_yes = hit == Side::Ask;
    let last = levels.len().saturating_sub(1);
    for (index, (px, level_qty)) in levels.into_iter().enumerate() {
        if volume <= 0 {
            break;
        }
        // A taker's limit stops short of emptying the whole side.
        let available = if index == last { (level_qty - 100).max(0) } else { level_qty };
        let take = volume.min(available);
        if take <= 0 {
            break;
        }
        // Our fills at this level, exactly as the exchange will allocate this trade: in
        // time priority, each order behind the background volume ahead of it.
        let mut left = take as f64;
        let mut ours_here: Qty = 0;
        for order in ours.iter().filter(|order| order.side == hit && order.px == px) {
            if left <= order.ahead {
                break;
            }
            let fill = order.remaining.min((left - order.ahead).floor() as Qty);
            ours_here += fill;
            left -= order.ahead + fill as f64;
        }
        let background = (take - ours_here).clamp(0, gen.book.qty_at(hit, px));
        if background > 0 && gen.book.apply(hit, px, -background).is_ok() {
            let seq = next_seq(gen);
            out.push(Body::Delta { m: 0, sid: GEN_SID, seq, side: hit, px, dq: -background });
        }
        let seq = next_seq(gen);
        out.push(Body::Trade { m: 0, sid: GEN_SID, seq, taker_yes, px, q: take });
        volume -= take;
    }
    // A follow-on market order on the same side, with the fitted probability.
    let burst = &model.bursts[rel];
    if gen.rng.gen::<f64>() < burst.follow_share {
        let wait = -(1.0 - gen.rng.gen::<f64>()).ln() * burst.follow_mean_ms * 1000.0;
        gen.follow = Some((now_us + wait.max(1.0) as Us, hit));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::state::{N_KINDS, N_SIZE_CELLS};

    fn generator_with(book: &Book) -> Generator {
        let mut model = Model::empty();
        // Every market order takes one size unit; the series scale is 100 contracts.
        model.sizes = vec![vec![1.0]; N_KINDS * N_SIZE_CELLS];
        let mut generator = Generator::new(model, 1);
        generator.takeover(0, "KXTEST", book, vec![(0, 10_000, 100)], Rule::AtLeast(0), 2, i64::MAX, 0);
        generator.markets.get_mut(&0).expect("taken over").scale = 100.0;
        generator
    }

    #[test]
    fn market_orders_allocate_to_our_orders_as_the_exchange_does() {
        let mut book = Book::default();
        book.set(&[(4000, 1000), (3900, 5000)], &[(4200, 5000)]);
        let mut generator = generator_with(&book);
        // Two of our 50-lots at 0.40, each behind the 10 background contracts there.
        let ours = [Ours { side: Side::Bid, px: 4000, remaining: 5000, ahead: 1000.0 }, Ours { side: Side::Bid, px: 4000, remaining: 5000, ahead: 1000.0 }];
        let Generator { model, markets, .. } = &mut generator;
        let gen = markets.get_mut(&0).expect("taken over");
        let effective = Generator::effective(&gen.book, &ours);
        let mut out = Vec::new();
        market_order(model, gen, &effective, &ours, None, EventKind::MarketSell, &mut out, 0);
        // A 100-lot sell: the exchange fills the first order 50 and the second 30 (its 10
        // ahead counted again), so only 10 background contracts leave the level.
        assert_eq!(out.len(), 2, "{out:?}");
        assert!(matches!(out[0], Body::Delta { side: Side::Bid, px: 4000, dq: -1000, .. }), "{out:?}");
        assert!(matches!(out[1], Body::Trade { taker_yes: false, px: 4000, q: 10_000, .. }), "{out:?}");
        assert_eq!(gen.book.qty_at(Side::Bid, 4000), 0);
    }

    #[test]
    fn liquidity_we_take_leaves_the_book_as_deltas() {
        let mut book = Book::default();
        book.set(&[(4000, 1000)], &[(4200, 5000)]);
        let mut generator = generator_with(&book);
        let out = generator.taken(0, Side::Ask, 4200, 2000);
        assert!(matches!(out.as_slice(), [Body::Delta { side: Side::Ask, px: 4200, dq: -2000, .. }]), "{out:?}");
        assert_eq!(generator.markets[&0].book.qty_at(Side::Ask, 4200), 3000);
        // Never more than is there.
        let out = generator.taken(0, Side::Ask, 4200, 9000);
        assert!(matches!(out.as_slice(), [Body::Delta { dq: -3000, .. }]), "{out:?}");
    }
}
