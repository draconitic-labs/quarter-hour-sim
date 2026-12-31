//! Informed-flow following.
//!
//! Mechanism: order flow leads the index (the fitted generator shows takers buy 1.7× as
//! often as they sell before a ≥ 3 ¢ rise of the fair value): a one-directional sweep is
//! information about the next seconds. Signal: within the last `window_ms` the net taker
//! volume in one direction is ≥ `min_qty` contracts and the taker side's price moved by
//! ≥ `min_move` (probability units) in that direction. With `confirm = true` the model's
//! fair value must also have moved ≥ `confirm_dp` the same way over the last
//! `confirm_ms` (the index is already following). Action: buy the swept side with an IOC
//! at the current ask (paying at most `max_px`), hold `hold_s` seconds and sell back at
//! the bid with an IOC (`hold_s = 0`: hold to settlement). One entry per market per
//! `cooldown_s`, while the time to close is within [`enter_to_s`, `enter_from_s`].

use std::collections::{HashMap, HashSet, VecDeque};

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
    trades: VecDeque<(i64, bool, Px, Qty)>,
    p_hist: VecDeque<(i64, f64)>,
    last_entry_ms: i64,
    entries: u32,
}

pub struct Flow {
    families: Vec<Family>,
    enter_from_ms: i64,
    enter_to_ms: i64,
    window_ms: i64,
    min_qty: Qty,
    min_move: f64,
    confirm: bool,
    confirm_ms: i64,
    confirm_dp: f64,
    max_px: Px,
    hold_us: i64,
    cooldown_ms: i64,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    active: HashSet<MarketId>,
    order_market: HashMap<OrderId, MarketId>,
    signals: u64,
    exits: u64,
    settled: u64,
}

impl Flow {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            enter_from_ms: (params.f64("enter_from_s", 840.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 90.0)? * 1000.0) as i64,
            window_ms: params.i64("window_ms", 2000)?,
            min_qty: (params.f64("min_qty", 20.0)? * 100.0).round() as Qty,
            min_move: params.f64("min_move", 0.02)?,
            confirm: params.bool("confirm", false)?,
            confirm_ms: params.i64("confirm_ms", 3000)?,
            confirm_dp: params.f64("confirm_dp", 0.01)?,
            max_px: (params.f64("max_px", 0.90)? * 10_000.0).round() as Px,
            hold_us: (params.f64("hold_s", 30.0)? * 1_000_000.0) as i64,
            cooldown_ms: (params.f64("cooldown_s", 60.0)? * 1000.0) as i64,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            active: HashSet::new(),
            order_market: HashMap::new(),
            signals: 0,
            exits: 0,
            settled: 0,
        })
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

    fn on_trade(&mut self, market: MarketId, taker_yes: bool, px: Px, qty: Qty, exchange_ms: i64, ctx: &mut Ctx) {
        let Some(close) = ctx.meta(market).close_ms else { return };
        let now_ms = ctx.now_ms();
        let left = close - now_ms;
        let state = self.states.entry(market).or_default();
        state.trades.push_back((exchange_ms, taker_yes, px, qty));
        while state.trades.front().is_some_and(|(at, ..)| *at < exchange_ms - self.window_ms) {
            state.trades.pop_front();
        }
        if left <= 0 || left > self.enter_from_ms || left < self.enter_to_ms {
            self.active.remove(&market);
            return;
        }
        self.active.insert(market);
        if ctx.position(market) != 0 || now_ms - state.last_entry_ms < self.cooldown_ms {
            return;
        }
        let (mut buy, mut sell) = (0, 0);
        let (mut first_buy_px, mut last_buy_px, mut first_sell_px, mut last_sell_px) = (None, None, None, None);
        for (_, yes, px, q) in &state.trades {
            if *yes {
                buy += q;
                first_buy_px.get_or_insert(*px);
                last_buy_px = Some(*px);
            } else {
                sell += q;
                first_sell_px.get_or_insert(*px);
                last_sell_px = Some(*px);
            }
        }
        let min_move = (self.min_move * 10_000.0) as Px;
        let signal = if buy - sell >= self.min_qty && last_buy_px.zip(first_buy_px).is_some_and(|(last, first)| last - first >= min_move) {
            Some(Side::Bid)
        } else if sell - buy >= self.min_qty && last_sell_px.zip(first_sell_px).is_some_and(|(last, first)| first - last >= min_move) {
            Some(Side::Ask)
        } else {
            None
        };
        let Some(side) = signal else { return };
        if !self.fairs.usable(ctx, market) {
            return;
        }
        if self.confirm {
            let now_p = state.p_hist.back().map(|(_, p)| *p);
            let then_p = state.p_hist.iter().rev().find(|(at, _)| *at <= now_ms - self.confirm_ms).map(|(_, p)| *p);
            let (Some(now_p), Some(then_p)) = (now_p, then_p) else { return };
            let moved = match side {
                Side::Bid => now_p - then_p,
                Side::Ask => then_p - now_p,
            };
            if moved < self.confirm_dp {
                return;
            }
        }
        let Some(book) = ctx.book(market) else { return };
        let Some((ask_px, _)) = common::best_to_take(book, side) else { return };
        let paid = common::paid(side, ask_px);
        if paid > self.max_px || paid < 500 {
            return;
        }
        self.signals += 1;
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
        ctx.note(|| format!("flow: FOLLOW {ticker} {side:?} yes_px {ask_px} net {} left {left} ms", (buy - sell) as f64 / 100.0));
    }
}

impl Strategy for Flow {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family.is_some_and(|family| self.families.contains(&family))
    }

    fn on_start(&mut self, ctx: &mut Ctx) {
        self.exposure.on_start(ctx);
    }

    fn on_event(&mut self, event: &Event, ctx: &mut Ctx) {
        match event {
            Event::Book { market, exchange_ms } => self.fairs.on_book(*market, *exchange_ms, ctx.now_ms()),
            Event::Trade { market, taker_yes, px, qty, exchange_ms } => self.on_trade(*market, *taker_yes, *px, *qty, *exchange_ms, ctx),
            Event::Index { index, src_ms, value } => {
                self.fairs.observe(*index, *src_ms, *value);
                if !self.confirm {
                    return;
                }
                let name = ctx.index_name(*index).to_owned();
                let due: Vec<MarketId> = self.active.iter().copied().filter(|market| ctx.meta(*market).index_id.as_deref() == Some(name.as_str())).collect();
                let now_ms = ctx.now_ms();
                for market in due {
                    if let Some(p) = self.fairs.p_yes(ctx, market) {
                        let state = self.states.entry(market).or_default();
                        state.p_hist.push_back((now_ms, p));
                        while state.p_hist.front().is_some_and(|(at, _)| *at < now_ms - 2 * self.confirm_ms - 2000) {
                            state.p_hist.pop_front();
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, tag: u64, ctx: &mut Ctx) {
        let market = tag as MarketId;
        self.exit(market, ctx);
    }

    fn on_order(&mut self, update: &OrderUpdate, ctx: &mut Ctx) {
        self.exposure.on_order(update, ctx);
        let id = match update {
            OrderUpdate::Accepted { id, .. } | OrderUpdate::Rejected { id, .. } | OrderUpdate::Cancelled { id, .. } | OrderUpdate::CancelTooLate { id } => *id,
            OrderUpdate::Fill(fill) => fill.id,
        };
        if self.order_market.contains_key(&id) && matches!(update, OrderUpdate::Rejected { .. } | OrderUpdate::Cancelled { .. }) || matches!(update, OrderUpdate::Fill(_)) && ctx.open_order(id).is_none() {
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
