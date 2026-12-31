//! Spot lead.
//!
//! Mechanism: Coinbase and Kraken print a move before the CF relay delivers it and before
//! the Kalshi quotes catch up. Keep the latest spot price per coin (`venue`: coinbase,
//! kraken, or the mean of both when `venue = "both"`), and compute the fair value twice:
//! with the CF latest print as the engine's "latest" (p_cf) and with the spot price in its
//! place (p_spot: the prints to come are assumed to arrive at spot). When
//! |p_spot − p_cf| ≥ `min_dp` and the favoured side (by p_spot) is offered at a price that
//! pays ≤ p_spot − `edge` after the taker fee, buy it with an IOC (paying at most
//! `max_px`). Hold `hold_s` seconds then sell at the bid (`hold_s = 0`: to settlement).
//! Only while the time to close is within [`enter_to_s`, `enter_from_s`]; one entry per
//! market per `cooldown_s`. Spot quotes older than `max_spot_age_ms` are ignored.

use std::collections::{HashMap, HashSet};

use qhsim_core::{
    book::Side,
    fair::{p_yes, WindowState},
    market::{Family, MarketMeta},
    store::Venue,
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

pub struct SpotLead {
    families: Vec<Family>,
    venues: Vec<Venue>,
    enter_from_ms: i64,
    enter_to_ms: i64,
    min_dp: f64,
    edge: f64,
    max_px: Px,
    hold_us: i64,
    cooldown_ms: i64,
    max_spot_age_ms: i64,
    qty: Qty,
    fairs: common::Fairs,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    active: HashSet<MarketId>,
    order_market: HashMap<OrderId, MarketId>,
    signals: u64,
    exits: u64,
    settled: u64,
    spot_seen: HashMap<String, u64>,
}

fn spot_symbol(venue: Venue, coin: &str) -> String {
    match venue {
        Venue::Coinbase => format!("{coin}-USD"),
        Venue::Kraken => format!("{coin}/USD"),
    }
}

impl SpotLead {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let venue = params.strings("venue", &["both"])?;
        let venues = match venue.first().map(String::as_str) {
            Some("coinbase") => vec![Venue::Coinbase],
            Some("kraken") => vec![Venue::Kraken],
            Some("both") | None => vec![Venue::Coinbase, Venue::Kraken],
            Some(other) => anyhow::bail!("venue: {other:?} (coinbase, kraken, both)"),
        };
        Ok(Self {
            families: common::families(params, "families", &["15m"])?,
            venues,
            enter_from_ms: (params.f64("enter_from_s", 600.0)? * 1000.0) as i64,
            enter_to_ms: (params.f64("enter_to_s", 2.0)? * 1000.0) as i64,
            min_dp: params.f64("min_dp", 0.05)?,
            edge: params.f64("edge", 0.03)?,
            max_px: (params.f64("max_px", 0.95)? * 10_000.0).round() as Px,
            hold_us: (params.f64("hold_s", 20.0)? * 1_000_000.0) as i64,
            cooldown_ms: (params.f64("cooldown_s", 30.0)? * 1000.0) as i64,
            max_spot_age_ms: params.i64("max_spot_age_ms", 3000)?,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            fairs: common::Fairs::from_params(params)?,
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            active: HashSet::new(),
            order_market: HashMap::new(),
            signals: 0,
            exits: 0,
            settled: 0,
            spot_seen: HashMap::new(),
        })
    }

    /// Mean of the venues' latest spot prices for the coin, if fresh.
    fn spot(&self, ctx: &Ctx, coin: &str) -> Option<f64> {
        let now = ctx.now_ms();
        let mut sum = 0.0;
        let mut n = 0.0;
        for venue in &self.venues {
            if let Some(quote) = ctx.spot(*venue, &spot_symbol(*venue, coin)) {
                if quote.px > 0 && now - quote.exchange_ms <= self.max_spot_age_ms {
                    sum += quote.px as f64 / E10_SCALE as f64;
                    n += 1.0;
                }
            }
        }
        (n > 0.0).then_some(sum / n)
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

    fn evaluate(&mut self, market: MarketId, ctx: &mut Ctx) {
        let meta = ctx.meta(market);
        let Some(close) = meta.close_ms else { return };
        let coin = meta.coin.clone();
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
        let state = self.states.entry(market).or_default();
        if now_ms - state.last_entry_ms < self.cooldown_ms {
            return;
        }
        let Some(p_cf) = self.fairs.p_yes(ctx, market) else { return };
        let Some(spot) = self.spot(ctx, &coin) else { return };
        let Some(p_spot) = self.p_with_latest(ctx, market, spot) else { return };
        if (p_spot - p_cf).abs() < self.min_dp {
            return;
        }
        let (side, p_side) = common::favored(p_spot);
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
        ctx.note(|| format!("spotlead: TAKE {ticker} {side:?} yes_px {ask_px} p_spot {p_spot:.3} p_cf {p_cf:.3} spot {spot:.4} left {left} ms"));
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

impl Strategy for SpotLead {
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
            Event::Spot { venue, symbol, .. } => {
                let name = ctx.symbol_name(*symbol).to_owned();
                *self.spot_seen.entry(format!("{venue:?}:{name}")).or_default() += 1;
                // Which coin: "BTC-USD" / "BTC/USD".
                let coin = name.split(['-', '/']).next().unwrap_or("").to_owned();
                let due: Vec<MarketId> = self.active.iter().copied().filter(|market| ctx.meta(*market).coin == coin).collect();
                for market in due {
                    self.evaluate(market, ctx);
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
        out["signals"] = self.signals.into();
        out["exits"] = self.exits.into();
        out["settlements"] = self.settled.into();
        out["spot_updates_seen"] = serde_json::json!(self.spot_seen);
        out
    }
}
