//! Cross-coin lead–lag.
//!
//! Mechanism: altcoin indices follow BTC with a lag. Watch the BTC index (`BRTI`): when
//! its log return over the last `lead_ms` is at least `min_move` (fraction, e.g. 0.0005 =
//! 5 bp), predict each alt's index as latest × (1 + `beta` × r_btc) — unless the alt's own
//! index already moved ≥ `done_frac` of that over the same span — compute the fair value
//! with the predicted level in place of the latest print, and buy the side it favours
//! with an IOC when that side is offered at ≤ p_pred − `edge` after the taker fee (paying
//! at most `max_px`). Hold `hold_s` seconds then sell at the bid (`0`: to settlement).
//! One entry per market per `cooldown_s`; only in [`enter_to_s`, `enter_from_s`].

use std::collections::{HashMap, HashSet, VecDeque};

use qhsim_core::{
    book::Side,
    fair::{p_yes, WindowState},
    market::{Family, MarketMeta},
    units::{Px, Qty, E10_SCALE},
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

pub struct XCoin {
    families: Vec<Family>,
    enter_from_ms: i64,
    enter_to_ms: i64,
    lead_ms: i64,
    min_move: f64,
    beta: f64,
    done_frac: f64,
    edge: f64,
    max_px: Px,
    hold_us: i64,
    cooldown_ms: i64,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    /// Recent prints per index name: (src ms, value).
    hist: HashMap<String, VecDeque<(i64, f64)>>,
    states: HashMap<MarketId, MState>,
    active: HashSet<MarketId>,
    order_market: HashMap<OrderId, MarketId>,
    signals: u64,
    btc_moves: u64,
    exits: u64,
    settled: u64,
}

impl XCoin {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            enter_from_ms: (params.f64("enter_from_s", 840.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 2.0)? * 1000.0) as i64,
            lead_ms: params.i64("lead_ms", 2000)?,
            min_move: params.f64("min_move", 0.0005)?,
            beta: params.f64("beta", 1.0)?,
            done_frac: params.f64("done_frac", 0.5)?,
            edge: params.f64("edge", 0.03)?,
            max_px: (params.f64("max_px", 0.95)? * 10_000.0).round() as Px,
            hold_us: (params.f64("hold_s", 20.0)? * 1_000_000.0) as i64,
            cooldown_ms: (params.f64("cooldown_s", 30.0)? * 1000.0) as i64,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            hist: HashMap::new(),
            states: HashMap::new(),
            active: HashSet::new(),
            order_market: HashMap::new(),
            signals: 0,
            btc_moves: 0,
            exits: 0,
            settled: 0,
        })
    }

    /// Log return of an index over the last `lead_ms` as of its newest print.
    fn ret(&self, name: &str) -> Option<(f64, i64)> {
        let h = self.hist.get(name)?;
        let (now_ms, now_v) = *h.back()?;
        let (_, then_v) = *h.iter().rev().find(|(at, _)| *at <= now_ms - self.lead_ms)?;
        Some(((now_v / then_v).ln(), now_ms))
    }

    fn p_with_latest(&self, ctx: &Ctx, market: MarketId, latest: f64) -> Option<f64> {
        let meta = ctx.meta(market);
        let rule = meta.rule?;
        let close = meta.close_ms?;
        let decimals = meta.decimals?;
        let name = meta.index_id.as_deref()?;
        let index = ctx.registry.index_id(name)?;
        let sigma = self.fairs.sigma(index)?;
        let series = ctx.index(name)?;
        let now = ctx.now_ms();
        let (count, sum) = series.window_until(close, now);
        let state = WindowState { now_ms: now, close_ms: close, in_window: (count as u32, sum as f64 / E10_SCALE as f64), latest, sigma, decimals };
        Some(p_yes(rule, &state))
    }

    fn evaluate(&mut self, market: MarketId, r_btc: f64, ctx: &mut Ctx) {
        let meta = ctx.meta(market);
        let Some(close) = meta.close_ms else { return };
        if meta.coin == "BTC" || meta.coin.is_empty() {
            return;
        }
        let Some(name) = meta.index_id.clone() else { return };
        let now_ms = ctx.now_ms();
        let left = close - now_ms;
        if left <= 0 || left > self.enter_from_ms || left < self.enter_to_ms {
            self.active.remove(&market);
            return;
        }
        self.active.insert(market);
        if ctx.position(market) != 0 {
            return;
        }
        if self.states.get(&market).is_some_and(|state| now_ms - state.last_entry_ms < self.cooldown_ms) {
            return;
        }
        // The alt's own move over the same span: skip when it has already followed.
        let own = self.ret(&name).map(|(r, _)| r).unwrap_or(0.0);
        if own.signum() == r_btc.signum() && own.abs() >= self.done_frac * self.beta * r_btc.abs() {
            return;
        }
        let Some((_, latest)) = self.fairs.latest(ctx, market) else { return };
        let predicted = latest * (1.0 + self.beta * r_btc);
        let Some(p_pred) = self.p_with_latest(ctx, market, predicted) else { return };
        let Some(p_now) = self.fairs.p_yes(ctx, market) else { return };
        let (side, p_side) = common::favored(p_pred);
        // Only when the prediction moves the fair value in the favoured direction.
        if (side == Side::Bid && p_pred <= p_now) || (side == Side::Ask && p_pred >= p_now) {
            return;
        }
        let Some(book) = ctx.book(market) else { return };
        let Some((ask_px, _)) = common::best_to_take(book, side) else { return };
        let paid = common::paid(side, ask_px);
        let edge = p_side - paid as f64 / 10_000.0 - common::taker_fee_pips(paid) / 10_000.0;
        if paid > self.max_px || edge < self.edge {
            return;
        }
        self.signals += 1;
        let state = self.states.entry(market).or_default();
        state.last_entry_ms = now_ms;
        state.entries += 1;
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
        ctx.note(|| format!("xcoin: TAKE {ticker} {side:?} yes_px {ask_px} r_btc {:.5} own {own:.5} p_pred {p_pred:.3} p_now {p_now:.3} left {left} ms", r_btc));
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

impl Strategy for XCoin {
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
                // Keep the active set current; entries are driven by BTC prints.
                let Some(close) = ctx.meta(*market).close_ms else { return };
                let left = close - ctx.now_ms();
                if left > 0 && left <= self.enter_from_ms && left >= self.enter_to_ms {
                    self.active.insert(*market);
                } else {
                    self.active.remove(market);
                }
            }
            Event::Index { index, src_ms, value } => {
                self.fairs.observe(*index, *src_ms, *value);
                let name = ctx.index_name(*index).to_owned();
                let h = self.hist.entry(name.clone()).or_default();
                h.push_back((*src_ms, *value as f64 / E10_SCALE as f64));
                while h.front().is_some_and(|(at, _)| *at < src_ms - 2 * self.lead_ms - 5000) {
                    h.pop_front();
                }
                if name != "BRTI" {
                    return;
                }
                let Some((r_btc, _)) = self.ret("BRTI") else { return };
                if r_btc.abs() < self.min_move {
                    return;
                }
                self.btc_moves += 1;
                let due: Vec<MarketId> = self.active.iter().copied().collect();
                for market in due {
                    self.evaluate(market, r_btc, ctx);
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
        out["btc_moves"] = self.btc_moves.into();
        out["signals"] = self.signals.into();
        out["exits"] = self.exits.into();
        out["settlements"] = self.settled.into();
        out
    }
}
