//! Late lock (settlement-certainty capture).
//!
//! Mechanism: in the final `band_s` seconds the 60-print average is mostly determined, so
//! the fair value of one side is ≥ `min_p` while quotes still sit below `max_px`. The
//! market lags the window arithmetic; buy the favoured side as maker (post-only at the
//! best bid, optionally improved by one tick) or as taker (IOC at the ask) when the edge
//! after fees and a buffer is positive. Hold to settlement (the exchange cancels resting
//! orders at close). This is the Harvest bot's Mode L shape, written against the simulator.
//!
//! Parameters (TOML): `families` (["15m"]), `band_s` (120), `stop_s` (3), `min_p`
//! (0.985), `buffer` (0.01), `w` (1.0: weight of the model vs the market's own price
//! in p_use), `maker` (true), `taker` (false), `max_px` (0.99: cap on the price paid),
//! `improve` (false), `requote` (true: if the best bid moves away from our resting
//! price, cancel and rejoin), `exit_p` (0.95: cancel a resting order when p_use falls
//! below), `qty` (1.0), `max_entries` (1 per market).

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

#[derive(Default)]
struct MState {
    /// Orders that got at least one fill.
    entries: u32,
    placements: u32,
    resting: Option<(OrderId, Side, Px)>,
    /// A taker order sent and not yet reported back.
    pending: Option<OrderId>,
    /// Last p_use seen (for the trace).
    last_p: f64,
}

pub struct Lock {
    families: Vec<Family>,
    band_ms: i64,
    stop_ms: i64,
    min_p: f64,
    buffer: f64,
    maker_buffer: f64,
    w: f64,
    maker: bool,
    taker: bool,
    max_px: Px,
    improve: bool,
    requote: bool,
    exit_p: f64,
    qty: Qty,
    max_entries: u32,
    max_placements: u32,
    /// Resting orders or positions allowed per event (ladder) at a time; 0 = no cap.
    max_open_per_event: usize,
    open_by_event: HashMap<String, HashSet<MarketId>>,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    /// Markets currently inside the band (re-evaluated on their index's prints).
    active: HashSet<MarketId>,
    order_market: HashMap<OrderId, MarketId>,
    evaluations: u64,
    signals: u64,
    settled: u64,
}

impl Lock {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            band_ms: (params.f64("band_s", 120.0)? * 1000.0) as i64,
            stop_ms: (params.f64("stop_s", 3.0)? * 1000.0) as i64,
            min_p: params.f64("min_p", 0.985)?,
            buffer: params.f64("buffer", 0.01)?,
            maker_buffer: params.f64("maker_buffer", 0.005)?,
            w: params.f64("w", 1.0)?,
            maker: params.bool("maker", true)?,
            taker: params.bool("taker", false)?,
            max_px: (params.f64("max_px", 0.99)? * 10_000.0).round() as Px,
            improve: params.bool("improve", false)?,
            requote: params.bool("requote", true)?,
            exit_p: params.f64("exit_p", 0.95)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            max_entries: params.i64("max_entries", 1)? as u32,
            max_placements: params.i64("max_placements", 10)? as u32,
            max_open_per_event: params.i64("max_open_per_event", 0)? as usize,
            open_by_event: HashMap::new(),
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            active: HashSet::new(),
            order_market: HashMap::new(),
            evaluations: 0,
            signals: 0,
            settled: 0,
        })
    }

    fn evaluate(&mut self, market: MarketId, ctx: &mut Ctx) {
        let Some(close) = ctx.meta(market).close_ms else { return };
        let left = close - ctx.now_ms();
        if left > self.band_ms || left <= 0 {
            self.active.remove(&market);
            return;
        }
        self.active.insert(market);
        self.evaluations += 1;
        let Some(p) = self.fairs.p_yes(ctx, market) else { return };
        let Some(book) = ctx.book(market) else { return };
        let (side, p_side) = common::favored(p);
        let state = self.states.entry(market).or_default();
        // The market's own view of the favoured side: the price a taker would pay.
        let market_p = common::best_to_take(book, side).map(|(px, _)| common::paid(side, px) as f64 / 10_000.0);
        let p_use = match market_p {
            Some(m) => self.w * p_side + (1.0 - self.w) * m,
            None => p_side,
        };
        state.last_p = p_use;
        // A resting order on the now-unfavoured side, or one whose edge is gone: cancel.
        if let Some((id, rest_side, rest_px)) = state.resting {
            let gone = rest_side != side || p_side < self.exit_p;
            let moved_away = self.requote
                && match rest_side {
                    Side::Bid => book.best_bid().is_some_and(|(bid, _)| bid > rest_px),
                    Side::Ask => book.best_ask().is_some_and(|(ask, _)| ask < rest_px),
                };
            if gone || moved_away {
                if ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                    ctx.cancel(id);
                    let ticker = ctx.ticker(market).to_owned();
                    ctx.note(|| format!("lock: cancel {} ({})", ticker, if gone { "edge gone" } else { "best moved away" }));
                }
            }
            return;
        }
        if left < self.stop_ms || state.entries >= self.max_entries || state.placements >= self.max_placements || p_side < self.min_p || state.pending.is_some() {
            return;
        }
        let meta: &MarketMeta = ctx.meta(market);
        let event = meta.event.clone();
        if self.max_open_per_event > 0 {
            let open = self.open_by_event.entry(event.clone()).or_default();
            if !open.contains(&market) && open.len() >= self.max_open_per_event {
                return;
            }
        }
        let state = self.states.get_mut(&market).expect("state");
        self.signals += 1;
        // Taker: pay the ask if the edge survives the fee and the buffer.
        if self.taker {
            if let Some((ask_px, _)) = common::best_to_take(book, side) {
                let paid = common::paid(side, ask_px);
                let edge = p_use - paid as f64 / 10_000.0 - common::taker_fee_pips(paid) / 10_000.0 - self.buffer;
                if paid <= self.max_px && edge > 0.0 {
                    if !(1..10_000).contains(&ask_px) {
                        return;
                    }
                    let id = ctx.place(OrderRequest { market, side, px: ask_px, qty: self.qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 2 });
                    self.order_market.insert(id, market);
                    self.exposure.placed();
                    state.placements += 1;
                    state.pending = Some(id);
                    self.open_by_event.entry(event.clone()).or_default().insert(market);
                    let ticker = ctx.ticker(market).to_owned();
                    ctx.note(|| format!("lock: TAKE {} {:?} yes_px {ask_px} paid {paid} p_use {p_use:.4} left {left} ms", ticker, side));
                    return;
                }
            }
        }
        if !self.maker {
            return;
        }
        // Maker: join (or improve) the best bid of the favoured side, capped at max_px.
        let Some((join_px, _)) = common::best_to_join(book, side) else { return };
        let mut px = join_px;
        if self.improve {
            if let Some(better) = common::improve(meta, book, side, px) {
                px = better;
            }
        }
        let mut paid = common::paid(side, px);
        if paid > self.max_px {
            paid = self.max_px;
            px = common::yes_px_for_paid(side, paid);
            px = match side {
                Side::Bid => common::snap_down(meta, px).unwrap_or(px),
                Side::Ask => common::snap_up(meta, px).unwrap_or(px),
            };
            paid = common::paid(side, px);
            // Capped below the best bid: we would be behind the market, pointless.
            let behind = match side {
                Side::Bid => book.best_bid().is_some_and(|(bid, _)| bid > px),
                Side::Ask => book.best_ask().is_some_and(|(ask, _)| ask < px),
            };
            if behind {
                return;
            }
        }
        let edge = p_use - paid as f64 / 10_000.0 - self.maker_buffer;
        if edge <= 0.0 {
            return;
        }
        if !(1..10_000).contains(&px) {
            return;
        }
        let id = ctx.place(OrderRequest { market, side, px, qty: self.qty, tif: Tif::Gtc, post_only: true, expire_ms: None, tag: 1 });
        self.order_market.insert(id, market);
        self.exposure.placed();
        state.placements += 1;
        state.resting = Some((id, side, px));
        self.open_by_event.entry(event).or_default().insert(market);
        let ticker = ctx.ticker(market).to_owned();
        ctx.note(|| format!("lock: REST {} {:?} yes_px {px} paid {paid} p_use {p_use:.4} left {left} ms", ticker, side));
    }
}

impl Strategy for Lock {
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
                let due: Vec<MarketId> = self.active.iter().copied().filter(|market| ctx.meta(*market).index_id.as_deref() == Some(name.as_str())).collect();
                for market in due {
                    self.evaluate(market, ctx);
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
        if let OrderUpdate::Fill(fill) = update {
            if ctx.open_order(id).is_none_or(|order| order.filled == fill.qty) {
                self.states.entry(market).or_default().entries += 1;
            }
        }
        let done = match update {
            OrderUpdate::Rejected { .. } | OrderUpdate::Cancelled { .. } | OrderUpdate::CancelTooLate { .. } => true,
            OrderUpdate::Fill(_) => ctx.open_order(id).is_none(),
            OrderUpdate::Accepted { .. } => false,
        };
        if done {
            if let Some(state) = self.states.get_mut(&market) {
                if state.resting.is_some_and(|(rest, ..)| rest == id) {
                    state.resting = None;
                }
                if state.pending == Some(id) {
                    state.pending = None;
                }
            }
            if ctx.position(market) == 0 {
                let event = ctx.meta(market).event.clone();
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
        out["evaluations"] = self.evaluations.into();
        out["signals"] = self.signals.into();
        out["markets_with_entries"] = self.states.values().filter(|state| state.entries > 0).count().into();
        out["settlements"] = self.settled.into();
        out
    }
}
