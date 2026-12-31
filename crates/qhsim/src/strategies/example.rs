//! API EXAMPLE — not a strategy candidate. It shows the moving parts a strategy uses:
//! market selection, reading the delivered book, the clock, the index feed, placing an
//! order, learning about fills, and settlement.
//!
//! Rule: in a followed market's last `window_s` seconds (`families`, default `["15m"]`;
//! also `"hourly"` and `"range"`), if one side's best ask is in
//! [`min_px`, `max_px`], buy `qty` contracts of it once with an IOC — or, with
//! `maker = true`, join that side's best bid with a post-only order and cancel it
//! `cancel_before_close_s` before close (shows resting orders, timers and cancels).

use std::collections::HashSet;

use qhsim_core::{
    book::Side,
    market::{Family, MarketMeta},
    units::{Px, Qty},
};

use super::Params;
use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::{OrderRequest, OrderUpdate, Settlement, Tif},
};

pub struct Example {
    families: Vec<Family>,
    window_ms: i64,
    min_px: Px,
    max_px: Px,
    qty: Qty,
    maker: bool,
    cancel_before_ms: i64,
    resting: std::collections::HashMap<u64, crate::sim::types::OrderId>,
    done: HashSet<u32>,
    fills: u64,
    settled: u64,
}

impl Example {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let families = params
            .strings("families", &["15m"])?
            .iter()
            .map(|name| match name.as_str() {
                "15m" => Ok(Family::Up15m),
                "hourly" => Ok(Family::HourAbove),
                "range" => Ok(Family::HourRange),
                other => anyhow::bail!("families: unknown {other:?} (15m, hourly, range)"),
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(Self {
            families,
            window_ms: (params.f64("window_s", 60.0)? * 1000.0) as i64,
            min_px: (params.f64("min_px", 0.90)? * 10_000.0).round() as Px,
            max_px: (params.f64("max_px", 0.97)? * 10_000.0).round() as Px,
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            maker: params.bool("maker", false)?,
            cancel_before_ms: (params.f64("cancel_before_close_s", 2.0)? * 1000.0) as i64,
            resting: std::collections::HashMap::new(),
            done: HashSet::new(),
            fills: 0,
            settled: 0,
        })
    }
}

impl Strategy for Example {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family.is_some_and(|family| self.families.contains(&family))
    }

    fn on_event(&mut self, event: &Event, ctx: &mut Ctx) {
        let Event::Book { market, .. } = event else { return };
        if self.done.contains(market) {
            return;
        }
        let Some(close) = ctx.meta(*market).close_ms else { return };
        let left = close - ctx.now_ms();
        if !(1_000..=self.window_ms).contains(&left) {
            return;
        }
        let Some(book) = ctx.book(*market) else { return };
        // Buying YES takes the best YES ask; buying NO takes the best YES bid (a NO
        // costs 1 − bid). Both expressed as the price paid.
        let yes = book.best_ask().map(|(px, _)| (Side::Bid, px, px));
        let no = book.best_bid().map(|(px, _)| (Side::Ask, px, 10_000 - px));
        for (side, limit, paid) in [yes, no].into_iter().flatten() {
            if !(self.min_px..=self.max_px).contains(&paid) {
                continue;
            }
            self.done.insert(*market);
            if self.maker {
                // Join our side's best bid: YES bid at the best bid; a NO bid is a YES ask
                // at the best ask.
                let join = match side {
                    Side::Bid => book.best_bid().map(|(px, _)| px),
                    Side::Ask => book.best_ask().map(|(px, _)| px),
                };
                let Some(px) = join else { break };
                let id = ctx.place(OrderRequest { market: *market, side, px, qty: self.qty, tif: Tif::Gtc, post_only: true, expire_ms: None, tag: 1 });
                let tag = u64::from(*market);
                self.resting.insert(tag, id);
                ctx.timer_at((close - self.cancel_before_ms) * 1000, tag);
                ctx.note(|| format!("example: rest {} at {px} pips, {left} ms left", if side == Side::Bid { "YES bid" } else { "NO bid (YES ask)" }));
            } else {
                ctx.place(OrderRequest { market: *market, side, px: limit, qty: self.qty, tif: Tif::Ioc, post_only: false, expire_ms: None, tag: 0 });
                ctx.note(|| format!("example: buy {} at {paid} pips, {left} ms left", if side == Side::Bid { "YES" } else { "NO" }));
            }
            break;
        }
    }

    fn on_timer(&mut self, tag: u64, ctx: &mut Ctx) {
        if let Some(id) = self.resting.remove(&tag) {
            if ctx.open_order(id).is_some() {
                ctx.cancel(id);
            }
        }
    }

    fn on_order(&mut self, update: &OrderUpdate, _ctx: &mut Ctx) {
        if let OrderUpdate::Fill(_) = update {
            self.fills += 1;
        }
    }

    fn on_settlement(&mut self, _settlement: &Settlement, _ctx: &mut Ctx) {
        self.settled += 1;
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({"markets_entered": self.done.len(), "fills": self.fills, "settlements": self.settled})
    }
}
