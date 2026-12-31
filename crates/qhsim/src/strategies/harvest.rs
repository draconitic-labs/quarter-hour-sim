//! The harvest executor shared by the ten turn detectors (`eng1` to `eng10`).
//!
//! An engine turns the path into a target position q* ∈ [−Q, Q] (centi-contracts, YES
//! positive), a conviction c ∈ [0, 1], a continuation-safety factor s ∈ (0, 1] and a
//! state word. The executor is identical for every engine:
//!
//! - maker first: a post-only order at the best (one tick inside when the spread is wider
//!   than two ticks) toward the target, re-priced at most once per second;
//! - taker fallback only for a confirmed reversal whose resting exit has not filled within
//!   `fallback_s` (the cheap stop-flip);
//! - size q* = Q · c · s · g(τ), g tapering new entries in the last 60 s;
//! - always in: below conviction ε the current side is kept (flat is transitional);
//! - last 30 s: a position on the lock-favoured side (p ≥ 0.985) is held to settlement,
//!   any other is exited (resting, then IOC after 5 s);
//! - a per-market loss budget B (realised + marked at the mid) flattens the market;
//! - a ledger: state transitions, round trips, fills by kind, the two named failures.
//!
//! The path every engine reads is the standardised index distance from the strike
//! z = (I − K)/(σ√τ), supplied here with σ from the lock math's EWMA, plus the
//! raw index in σ-units for engines that want increments. Engines may also read the book
//! and the trade prints through their own callbacks.
#![allow(dead_code)]

use std::collections::HashMap;

use qhsim_core::{
    book::Side,
    fair::{p_yes, WindowState},
    market::{Family, MarketMeta},
    units::{Px, Qty, E10_SCALE},
};
use serde::Serialize;

use super::{common, Params};
use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::{MarketId, OrderId, OrderRequest, OrderUpdate, Settlement, Tif},
};

/// What an engine says about a market now.
#[derive(Debug, Clone, Copy, Default)]
pub struct Decision {
    /// Desired side and strength in [−1, 1] (sign = side, magnitude = conviction c).
    pub signal: f64,
    /// Continuation-safety factor for a turn trade, (0, 1].
    pub safety: f64,
    /// The engine's state word.
    pub state: StateWord,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
pub enum StateWord {
    #[default]
    Unknown,
    Onset,
    Continuation,
    Slowing,
    Exhaustion,
    Pause,
    FalsePause,
    ReversalAttempt,
    ConfirmedReversal,
    ResumedContinuation,
}

/// The path as the engines see it, per market, refreshed on every print and book event.
#[derive(Debug, Clone, Copy, Default)]
pub struct PathView {
    pub now_ms: i64,
    pub close_ms: i64,
    /// Seconds to close.
    pub tau_s: f64,
    /// Index level (index units).
    pub index: f64,
    /// σ per √second (index units); None until warm.
    pub sigma: Option<f64>,
    /// Strike (index units) once announced.
    pub strike: Option<f64>,
    /// z = (I − K)/(σ√τ) once σ and the strike are known.
    pub z: Option<f64>,
    /// The lock math's P(YES) (0..1) once available.
    pub p_fair: Option<f64>,
    /// ∂p/∂z (probability units per unit of z), a proxy for the contract's sensitivity.
    pub gamma: f64,
    /// Book mid in probability units, if two-sided.
    pub mid: Option<f64>,
    /// Best bid / ask (pips).
    pub bid: Option<(Px, Qty)>,
    pub ask: Option<(Px, Qty)>,
}

/// An engine: fed the path, asked for a decision.
pub trait Engine {
    fn name(&self) -> &'static str;
    /// Called on every CF print of the market's index (one per second), with the view
    /// already updated. `u` is the standardised increment ΔI/σ (0 when σ is not warm).
    fn on_print(&mut self, market: MarketId, view: &PathView, u: f64);
    /// Called on every book change.
    fn on_book(&mut self, _market: MarketId, _view: &PathView) {}
    /// Called on every trade print. `taker_yes`: the taker bought YES.
    fn on_trade(&mut self, _market: MarketId, _view: &PathView, _taker_yes: bool, _px: Px, _qty: Qty) {}
    /// The decision for the market now.
    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision;
    /// Forget a settled market.
    fn forget(&mut self, _market: MarketId) {}
    /// Engine-specific numbers for the report.
    fn summary(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
}

/// The shuffled-increment null (Part A.6): the engine is fed a surrogate path whose
/// increments are drawn at random from the market's own past increments (the marginal
/// distribution is kept, the serial structure is destroyed); execution stays on the real
/// book. Trade prints keep their times and sizes but their side is drawn from the running
/// buy share. Expected direction of the null: every engine's harvest falls to zero or below.
#[derive(Default)]
struct Surrogate {
    started: bool,
    index: f64,
    count: u32,
    sum: f64,
    buys: f64,
    trades: f64,
    u_buf: Vec<f64>,
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn uniform(state: &mut u64) -> f64 {
    (xorshift(state) >> 11) as f64 / (1u64 << 53) as f64
}

fn normal(state: &mut u64) -> f64 {
    let u1 = uniform(state).max(1e-12);
    let u2 = uniform(state);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[derive(Default)]
struct MarketState {
    view: PathView,
    /// The view the engine sees under the null (equal to `view` otherwise).
    null_view: PathView,
    surrogate: Option<Surrogate>,
    last_index: Option<(i64, f64)>,
    vol: qhsim_core::fair::Volatility,
    resting: Option<(OrderId, Side, Px, Qty, i64)>,
    /// A confirmed-reversal exit sent as maker at this ms (for the taker fallback).
    reversal_exit_ms: Option<i64>,
    last_place_ms: i64,
    last_state: StateWord,
    side_held: i64,
    /// Realised cash flow of the market (negative = paid), for the loss budget.
    cash_flow: f64,
    budget_hit: bool,
    /// Turn trades awaiting their 60-s verdict: (ms, side, z at trade).
    turns: Vec<(i64, i64, f64)>,
    /// z path samples (ms, z) of the last 90 s for the failure verdicts.
    z_hist: std::collections::VecDeque<(i64, f64)>,
    last_signal_sign: i64,
    last_refusal_ms: i64,
    /// Unacted opposite signals awaiting their 60-s verdict: (ms, sign, z at the signal).
    refusals: Vec<(i64, i64, f64)>,
    round_trips: u64,
    entered: bool,
}

#[derive(Default, Serialize)]
pub struct Ledger {
    pub transitions: HashMap<String, u64>,
    pub round_trips: u64,
    pub fills: u64,
    pub maker_fills: u64,
    pub taker_fills: u64,
    pub flips: u64,
    pub reversal_fallbacks: u64,
    pub turn_trades: u64,
    /// Turn trades followed within 60 s by a resumed move of ≥ 1 z-unit against them.
    pub buys_inside_collapse: u64,
    /// Opposite-sign signals that the engine did not act on (conviction below ε) and that
    /// were followed by a ≥ 1 z-unit move in the signal's direction within 60 s.
    pub refused_turns: u64,
    pub budget_stops: u64,
    pub held_to_settlement: u64,
    pub markets_entered: u64,
}

pub struct Harvest<E: Engine> {
    engine: E,
    families: Vec<Family>,
    q_max: Qty,
    eps: f64,
    fallback_ms: i64,
    budget: f64,
    taper_s: f64,
    endgame_s: f64,
    lock_p: f64,
    entry_band: f64,
    states: HashMap<MarketId, MarketState>,
    order_market: HashMap<OrderId, MarketId>,
    order_kind: HashMap<OrderId, u8>,
    exposure: common::Exposure,
    fresh: common::Freshness,
    ledger: Ledger,
    null_shuffle: bool,
    rng: u64,
}

impl<E: Engine> Harvest<E> {
    pub fn new(engine: E, params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            engine,
            families: common::families(params, "families", &["15m"])?,
            q_max: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            eps: params.f64("eps", 0.05)?,
            fallback_ms: (params.f64("fallback_s", 3.0)? * 1000.0) as i64,
            budget: params.f64("budget", 2.0)?,
            taper_s: params.f64("taper_s", 60.0)?,
            endgame_s: params.f64("endgame_s", 30.0)?,
            lock_p: params.f64("lock_p", 0.985)?,
            entry_band: params.f64("entry_band", 0.03)?,
            states: HashMap::new(),
            order_market: HashMap::new(),
            order_kind: HashMap::new(),
            exposure: common::Exposure::default(),
            fresh: common::Freshness::new(params.i64("max_lag_ms", 1500)?),
            ledger: Ledger::default(),
            null_shuffle: params.bool("null_shuffle", false)?,
            rng: (params.i64("null_seed", 1)? as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        })
    }

    /// Refreshes the market's view from the delivered prints and book.
    fn refresh(&mut self, market: MarketId, ctx: &Ctx) {
        let meta = ctx.meta(market);
        let Some(close) = meta.close_ms else { return };
        let now = ctx.now_ms();
        let state = self.states.entry(market).or_default();
        let mut view = state.view;
        view.now_ms = now;
        view.close_ms = close;
        view.tau_s = ((close - now) as f64 / 1000.0).max(0.0);
        if let Some(name) = meta.index_id.as_deref() {
            if let Some((_, value, _)) = ctx.index_last(name) {
                view.index = value as f64 / E10_SCALE as f64;
            }
        }
        view.sigma = state.vol.sigma();
        view.strike = meta.rule.map(|rule| rule.strikes().0 as f64 / E10_SCALE as f64);
        view.p_fair = None;
        view.z = None;
        view.gamma = 0.0;
        if let (Some(rule), Some(decimals), Some(sigma), Some(name)) = (meta.rule, meta.decimals, view.sigma, meta.index_id.as_deref()) {
            if let Some(series) = ctx.index(name) {
                if let Some((_, latest)) = series.latest_until(now) {
                    let (count, sum) = series.window_until(close, now);
                    let latest_f = latest as f64 / E10_SCALE as f64;
                    let ws = WindowState { now_ms: now, close_ms: close, in_window: (count as u32, sum as f64 / E10_SCALE as f64), latest: latest_f, sigma, decimals };
                    let p = p_yes(rule, &ws);
                    view.p_fair = Some(p);
                    if let Some(k) = view.strike {
                        let scale = sigma * view.tau_s.max(1.0).sqrt();
                        view.z = Some((view.index - k) / scale);
                        // Sensitivity: the probability change per unit of z, by a small bump.
                        let bumped = WindowState { latest: latest_f + 0.1 * scale, ..ws };
                        view.gamma = ((p_yes(rule, &bumped) - p) / 0.1).abs();
                    }
                }
            }
        }
        if let Some(book) = ctx.book(market) {
            view.bid = book.best_bid();
            view.ask = book.best_ask();
            view.mid = book.mid().map(|m| m / 10_000.0);
        }
        let mut null_view = view;
        if let Some(sur) = state.surrogate.as_ref() {
            null_view.index = sur.index;
            null_view.p_fair = None;
            null_view.z = None;
            null_view.gamma = 0.0;
            if let (Some(rule), Some(decimals), Some(sigma)) = (meta.rule, meta.decimals, view.sigma) {
                let ws = WindowState { now_ms: now, close_ms: close, in_window: (sur.count, sur.sum), latest: sur.index, sigma, decimals };
                let p = p_yes(rule, &ws);
                null_view.p_fair = Some(p);
                if let Some(k) = view.strike {
                    let scale = sigma * view.tau_s.max(1.0).sqrt();
                    null_view.z = Some((sur.index - k) / scale);
                    let bumped = WindowState { latest: sur.index + 0.1 * scale, ..ws };
                    null_view.gamma = ((p_yes(rule, &bumped) - p) / 0.1).abs();
                }
            }
        }
        state.null_view = null_view;
        state.view = view;
    }

    /// The view handed to the engine: the surrogate under the null, the real one otherwise.
    fn engine_view(&self, market: MarketId) -> PathView {
        let state = &self.states[&market];
        if self.null_shuffle { state.null_view } else { state.view }
    }

    fn record_state(&mut self, market: MarketId, word: StateWord) {
        let state = self.states.entry(market).or_default();
        if state.last_state != word {
            *self.ledger.transitions.entry(format!("{:?}->{:?}", state.last_state, word)).or_default() += 1;
            state.last_state = word;
        }
    }

    /// The executor: moves the position toward the engine's target.
    fn act(&mut self, market: MarketId, decision: Decision, ctx: &mut Ctx) {
        let now = ctx.now_ms();
        self.record_state(market, decision.state);
        let view = self.states[&market].view;
        let (best_bid, best_ask) = match ctx.book(market) {
            Some(book) => (book.best_bid(), book.best_ask()),
            None => return,
        };
        let meta: &MarketMeta = ctx.meta(market);
        let position = ctx.position(market);
        let state = self.states.get_mut(&market).expect("state");
        // Loss budget: realised cash flow plus the position marked at the mid.
        if let Some(mid) = view.mid {
            let value = if position >= 0 { position as f64 / 100.0 * mid } else { position.abs() as f64 / 100.0 * (1.0 - mid) };
            let marked = state.cash_flow + value;
            if marked < -self.budget && !state.budget_hit {
                state.budget_hit = true;
                self.ledger.budget_stops += 1;
            }
        }
        // Failure verdicts for turn trades older than 60 s.
        if let Some(z) = view.z {
            state.z_hist.push_back((now, z));
            while state.z_hist.front().is_some_and(|(at, _)| *at < now - 90_000) {
                state.z_hist.pop_front();
            }
            let mut keep = Vec::new();
            for (at, side, z0) in state.turns.drain(..) {
                if now - at < 60_000 {
                    keep.push((at, side, z0));
                    continue;
                }
                // Worst adverse z within the 60 s after the trade.
                let adverse = state.z_hist.iter().filter(|(t, _)| *t > at && *t <= at + 60_000).map(|(_, zz)| (z0 - zz) * side as f64).fold(0.0_f64, f64::max);
                if adverse >= 1.0 {
                    self.ledger.buys_inside_collapse += 1;
                }
            }
            state.turns = keep;
            // Refused turns: an opposite-sign signal the executor did not act on, followed
            // within 60 s by a move of ≥ 1 z-unit in the signal's direction.
            let mut keep = Vec::new();
            for (at, side, z0) in state.refusals.drain(..) {
                if now - at < 60_000 {
                    keep.push((at, side, z0));
                    continue;
                }
                let favourable = state.z_hist.iter().filter(|(t, _)| *t > at && *t <= at + 60_000).map(|(_, zz)| (zz - z0) * side as f64).fold(0.0_f64, f64::max);
                if favourable >= 1.0 {
                    self.ledger.refused_turns += 1;
                }
            }
            state.refusals = keep;
        }
        // Target.
        let taper = (view.tau_s / self.taper_s).clamp(0.0, 1.0);
        let sign = if decision.signal > 0.0 { 1 } else if decision.signal < 0.0 { -1 } else { 0 };
        let conviction = decision.signal.abs().min(1.0);
        let mut target: Qty = if conviction >= self.eps && sign != 0 {
            // Whole contracts; at least one once the conviction clears ε (always in).
            let contracts = (self.q_max as f64 / 100.0 * conviction * decision.safety.clamp(0.05, 1.0)).round().max(1.0);
            sign * (contracts as Qty) * 100
        } else {
            // Always in: keep the side held.
            position
        };
        // A new entry (from flat) is tapered by g(τ) and may round to nothing; a flip keeps its size.
        // No new entry on a contract priced beyond the entry band (p_fair outside [band, 1 − band]):
        // a contract at 0.99 has no swing to harvest (instrument selection, not a gate on calls).
        if position == 0 && target != 0 {
            target = ((target as f64 / 100.0) * taper).round() as Qty * 100;
            if view.p_fair.is_some_and(|p| p < self.entry_band || p > 1.0 - self.entry_band) {
                target = 0;
            }
        }
        // Endgame: hold the lock-favoured side, exit anything else.
        let endgame = view.tau_s <= self.endgame_s;
        if endgame {
            let favoured = view.p_fair.map(|p| if p >= self.lock_p { 1 } else if p <= 1.0 - self.lock_p { -1 } else { 0 }).unwrap_or(0);
            target = if position != 0 && favoured == position.signum() { position } else { 0 };
        }
        if state.budget_hit {
            target = 0;
        }
        // Unacted opposite signals (for the refused-turn count), at most one per 10 s per sign.
        if sign != 0 && position != 0 && sign != position.signum() && conviction < self.eps {
            if let Some(z) = view.z {
                if sign != state.last_signal_sign || now - state.last_refusal_ms >= 10_000 {
                    state.refusals.push((now, sign, z));
                    state.last_signal_sign = sign;
                    state.last_refusal_ms = now;
                }
            }
        }
        let pending: Qty = state.resting.map(|(_, side, _, qty, _)| if side == Side::Bid { qty } else { -qty }).unwrap_or(0);
        let delta = target - position - pending;
        if delta.abs() < 100 {
            // Taker fallback: a confirmed-reversal exit resting unfilled for fallback_s is taken
            // (the exit part only, up to the position); the new side stays a maker order.
            if let (Some((id, side, _, qty, placed_ms)), Some(exit_ms)) = (state.resting, state.reversal_exit_ms) {
                let still_opposite = position != 0 && ((side == Side::Ask && position > 0) || (side == Side::Bid && position < 0));
                if still_opposite && now - exit_ms >= self.fallback_ms && now - placed_ms >= self.fallback_ms && ctx.open_order(id).is_some_and(|o| !o.cancel_sent) {
                    ctx.cancel(id);
                    let exit_qty = qty.min(position.abs());
                    let px = match side {
                        Side::Bid => best_ask.map(|(p, _)| p),
                        Side::Ask => best_bid.map(|(p, _)| p),
                    };
                    if let Some(px) = px {
                        if exit_qty > 0 && (1..10_000).contains(&px) {
                            let oid = ctx.place(OrderRequest { market, side, px, qty: exit_qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 9 });
                            self.order_market.insert(oid, market);
                            self.order_kind.insert(oid, 2);
                            self.exposure.placed();
                            self.ledger.reversal_fallbacks += 1;
                        }
                    }
                    state.reversal_exit_ms = None;
                }
            }
            return;
        }
        // Re-price at most once per second; cancel a resting order on the wrong side or size.
        if let Some((id, side, px, qty, _)) = state.resting {
            let want_side = if delta > 0 { Side::Bid } else { Side::Ask };
            let best = match side {
                Side::Bid => best_bid.map(|(p, _)| p),
                Side::Ask => best_ask.map(|(p, _)| p),
            };
            let stale_px = best.is_some_and(|b| (b - px).abs() > 100);
            let wrong = side != want_side || (qty - delta.abs()).abs() >= 100;
            if (wrong || stale_px) && now - state.last_place_ms >= 1000 && ctx.open_order(id).is_some_and(|o| !o.cancel_sent) {
                ctx.cancel(id);
            }
            return;
        }
        if now - state.last_place_ms < 1000 {
            return;
        }
        let side = if delta > 0 { Side::Bid } else { Side::Ask };
        let qty = delta.abs().min(self.q_max * 2);
        let (Some((bid, _)), Some((ask, _))) = (best_bid, best_ask) else { return };
        let px = match side {
            Side::Bid => {
                if ask - bid > 200 { common::tick_above(meta, bid).unwrap_or(bid).min(common::tick_below(meta, ask).unwrap_or(bid)) } else { bid }
            }
            Side::Ask => {
                if ask - bid > 200 { common::tick_below(meta, ask).unwrap_or(ask).max(common::tick_above(meta, bid).unwrap_or(ask)) } else { ask }
            }
        };
        if !(1..10_000).contains(&px) {
            return;
        }
        let id = ctx.place(OrderRequest { market, side, px, qty, tif: Tif::Gtc, post_only: true, expire_ms: None, tag: 8 });
        self.order_market.insert(id, market);
        self.order_kind.insert(id, 1);
        self.exposure.placed();
        state.resting = Some((id, side, px, qty, now));
        state.last_place_ms = now;
        let reversal = decision.state == StateWord::ConfirmedReversal && position != 0 && sign != position.signum();
        state.reversal_exit_ms = if reversal { Some(now) } else { None };
        if reversal {
            self.ledger.flips += 1;
        }
        // A turn trade: entering against the side just held (or from flat after a leg).
        if sign != 0 && position.signum() != sign {
            if let Some(z) = view.z {
                state.turns.push((now, sign, z));
                self.ledger.turn_trades += 1;
            }
        }
        if !state.entered {
            state.entered = true;
            self.ledger.markets_entered += 1;
        }
    }

    fn step(&mut self, market: MarketId, ctx: &mut Ctx) {
        if !self.fresh.fresh(market) {
            return;
        }
        let Some(state) = self.states.get(&market) else { return };
        let real = state.view;
        let view = if self.null_shuffle { state.null_view } else { state.view };
        if real.close_ms == 0 || real.tau_s <= 0.0 {
            return;
        }
        let decision = self.engine.decide(market, &view);
        self.act(market, decision, ctx);
    }
}

impl<E: Engine> Strategy for Harvest<E> {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family.is_some_and(|family| self.families.contains(&family))
    }

    fn on_start(&mut self, ctx: &mut Ctx) {
        self.exposure.on_start(ctx);
    }

    fn on_event(&mut self, event: &Event, ctx: &mut Ctx) {
        match event {
            Event::Book { market, exchange_ms } => {
                self.fresh.on_book(*market, *exchange_ms, ctx.now_ms());
                self.refresh(*market, ctx);
                let view = self.engine_view(*market);
                self.engine.on_book(*market, &view);
                self.step(*market, ctx);
            }
            Event::Trade { market, taker_yes, px, qty, .. } => {
                self.refresh(*market, ctx);
                let view = self.engine_view(*market);
                let mut taker = *taker_yes;
                if self.null_shuffle {
                    let state = self.states.entry(*market).or_default();
                    let sur = state.surrogate.get_or_insert_with(Surrogate::default);
                    let p_buy = (sur.buys + 1.0) / (sur.trades + 2.0);
                    sur.trades += 1.0;
                    if *taker_yes {
                        sur.buys += 1.0;
                    }
                    taker = uniform(&mut self.rng) < p_buy;
                }
                self.engine.on_trade(*market, &view, taker, *px, *qty);
            }
            Event::Index { index, src_ms, value } => {
                let name = ctx.index_name(*index).to_owned();
                let value_f = *value as f64 / E10_SCALE as f64;
                let due: Vec<MarketId> = (0..ctx.market_count() as MarketId).filter(|m| ctx.meta(*m).index_id.as_deref() == Some(name.as_str()) && ctx.meta(*m).close_ms.is_some_and(|c| c > ctx.now_ms() && c - ctx.now_ms() < 4_000_000)).collect();
                for market in due {
                    let state = self.states.entry(market).or_default();
                    state.vol.observe(*src_ms, value_f);
                    let u = match (state.last_index, state.vol.sigma()) {
                        (Some((_, last)), Some(sigma)) if sigma > 0.0 => (value_f - last) / sigma,
                        _ => 0.0,
                    };
                    state.last_index = Some((*src_ms, value_f));
                    let mut u_engine = u;
                    if self.null_shuffle {
                        let sigma = state.vol.sigma();
                        let sur = state.surrogate.get_or_insert_with(Surrogate::default);
                        match sigma {
                            Some(sigma) if sur.started => {
                                let draw = if sur.u_buf.len() >= 30 { sur.u_buf[(xorshift(&mut self.rng) % sur.u_buf.len() as u64) as usize] } else { normal(&mut self.rng) };
                                sur.index += draw * sigma;
                                u_engine = draw;
                            }
                            _ => {
                                sur.index = value_f;
                                sur.started = true;
                                u_engine = 0.0;
                            }
                        }
                        if u != 0.0 && sur.u_buf.len() < 5000 {
                            sur.u_buf.push(u);
                        }
                        if let Some(close) = ctx.meta(market).close_ms {
                            if *src_ms >= close - 60_000 && *src_ms < close {
                                sur.count += 1;
                                sur.sum += sur.index;
                            }
                        }
                    }
                    self.refresh(market, ctx);
                    let view = self.engine_view(market);
                    self.engine.on_print(market, &view, u_engine);
                    self.step(market, ctx);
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
            self.ledger.fills += 1;
            if fill.taker {
                self.ledger.taker_fills += 1;
            } else {
                self.ledger.maker_fills += 1;
            }
            let paid = common::paid(fill.side, fill.px) as f64 / 10_000.0 * fill.qty as f64 / 100.0;
            // Cash flow: buying YES pays px; buying NO (YES ask) pays 1 − px; closing receives.
            let position_after = ctx.position(market);
            let before = match fill.side {
                Side::Bid => position_after - fill.qty,
                Side::Ask => position_after + fill.qty,
            };
            state.cash_flow -= paid + fill.fee.try_into().unwrap_or(0.0);
            if before != 0 && position_after.signum() != before.signum() {
                // Closed through zero (or to zero): a round trip, and the closed part is paid back.
                let closed = before.abs().min(fill.qty);
                let close_px = match fill.side {
                    Side::Bid => 1.0 - fill.px as f64 / 10_000.0,
                    Side::Ask => fill.px as f64 / 10_000.0,
                };
                // The closed contracts return their pair value (1): cash flow +1 per pair minus the paid part already counted.
                state.cash_flow += closed as f64 / 100.0 * (close_px + (1.0 - close_px));
                self.ledger.round_trips += 1;
                state.round_trips += 1;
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
                if !matches!(update, OrderUpdate::Cancelled { .. } | OrderUpdate::CancelTooLate { .. }) || ctx.position(market) == 0 {
                    state.reversal_exit_ms = None;
                }
            }
            self.order_market.remove(&id);
            self.order_kind.remove(&id);
            // Re-evaluate at once so a cancelled order is replaced without waiting for the next print.
            self.step(market, ctx);
        }
    }

    fn on_settlement(&mut self, settlement: &Settlement, _ctx: &mut Ctx) {
        if settlement.position != 0 {
            self.ledger.held_to_settlement += 1;
        }
        self.engine.forget(settlement.market);
        self.states.remove(&settlement.market);
    }

    fn summary(&self) -> serde_json::Value {
        let mut out = self.exposure.json();
        out["engine"] = self.engine.name().into();
        out["ledger"] = serde_json::to_value(&self.ledger).unwrap_or_default();
        out["engine_numbers"] = self.engine.summary();
        out["stale_book_skips"] = self.fresh.stale_skips.into();
        out["null"] = if self.null_shuffle { "shuffle" } else { "none" }.into();
        out
    }
}
