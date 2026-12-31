//! Parity: does the simulator reproduce what really happened to the bot's orders?
//!
//! Every order the Harvest bot placed is in its journal: Kalshi's own `user_order`
//! frames give the exact acceptance time, amends and cancellations; `fill` frames give
//! every execution. The bot's own effects on the recorded book (its resting size, the
//! liquidity it took, its cancels and amends) are removed from the replayed world as
//! footprints; `BotReplay` then re-sends each order at the end of Kalshi's acceptance
//! millisecond — after every other participant's event stamped in that millisecond, which
//! is what decides post-only crossings and lost races — and the comparison lines the
//! simulated fills up against the real ones.
//!
//! Delays are zero here on purpose: this isolates the exchange model (matching, queue,
//! post-only rule) from the latency model, which is calibrated separately.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::Path,
};

use qhsim_core::{
    book::Side,
    market::MarketMeta,
    store::{dataset_files, Body, Reader},
    units::{fmt_px, fmt_qty, parse_px, parse_qty, Px, Qty},
};
use serde::Serialize;
use serde_json::Value;

use crate::sim::{
    feed::{hour_of, Period},
    strategy::{Ctx, Event, Strategy},
    types::{OrderId, OrderRequest, OrderUpdate, Tif},
};

#[derive(Debug, Clone, Serialize)]
pub enum Step {
    /// Place at the recorded acceptance time.
    Place { at_ms: i64, px: Px, qty: Qty },
    /// Amend with a new price (priority lost): cancel + place.
    Amend { at_ms: i64, px: Px, qty: Qty },
    Cancel { at_ms: i64 },
}

#[derive(Debug, Clone, Serialize)]
pub struct BotOrder {
    pub order_id: String,
    pub ticker: String,
    pub side: Side,
    pub tif: Tif,
    pub post_only: bool,
    pub expire_ms: Option<i64>,
    pub steps: Vec<Step>,
    /// Real fills: (exchange ms, YES px, qty, taker).
    pub fills: Vec<(i64, Px, Qty, bool)>,
    pub final_reason: Option<String>,
}

/// Reads the bot's orders and fills from a dataset's notes within a period.
pub fn load_bot_orders(store: &Path, period: &Period) -> anyhow::Result<Vec<BotOrder>> {
    let mut posts: HashMap<String, (Tif, bool)> = HashMap::new();
    let mut frames: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut fills: HashMap<String, Vec<(i64, Px, Qty, bool)>> = HashMap::new();
    for path in dataset_files(store, &period.dataset)? {
        let Some(hour) = hour_of(&path) else { continue };
        if hour + 3_600_000 <= period.from_ms || hour >= period.to_ms {
            continue;
        }
        let mut reader = Reader::open(&path)?;
        while let Some(rec) = reader.next_rec()? {
            let Body::Note { kind, json } = &rec.body else { continue };
            match kind.as_str() {
                "rest" => {
                    let note: Value = serde_json::from_str(json)?;
                    let body = &note["body"];
                    if note["method"] == "POST" && body["time_in_force"].is_string() {
                        let tif = if body["time_in_force"] == "immediate_or_cancel" { Tif::Ioc } else { Tif::Gtc };
                        let post_only = body["post_only"].as_bool().unwrap_or(false);
                        for key in ["client_order_id", "updated_client_order_id"] {
                            if let Some(id) = body[key].as_str() {
                                posts.insert(id.to_owned(), (tif, post_only));
                            }
                        }
                    }
                }
                "user_order" => {
                    let frame: Value = serde_json::from_str(json)?;
                    if let Some(id) = frame["msg"]["order_id"].as_str() {
                        frames.entry(id.to_owned()).or_default().push(frame["msg"].clone());
                    }
                }
                "fill" => {
                    let frame: Value = serde_json::from_str(json)?;
                    let msg = &frame["msg"];
                    if let (Some(id), Some(at), Some(px), Some(qty)) = (msg["order_id"].as_str(), msg["ts_ms"].as_i64(), msg["yes_price_dollars"].as_str().and_then(parse_px), msg["count_fp"].as_str().and_then(parse_qty)) {
                        fills.entry(id.to_owned()).or_default().push((at, px, qty, msg["is_taker"].as_bool().unwrap_or(false)));
                    }
                }
                _ => {}
            }
        }
    }
    let mut orders = Vec::new();
    for (order_id, frames) in frames {
        let first = &frames[0];
        let (Some(ticker), Some(created), Some(px), Some(qty)) = (
            first["ticker"].as_str(),
            first["created_ts_ms"].as_i64(),
            first["yes_price_dollars"].as_str().and_then(parse_px),
            first["initial_count_fp"].as_str().and_then(parse_qty),
        ) else {
            continue;
        };
        let side = if first["book_side"] == "ask" { Side::Ask } else { Side::Bid };
        let client = first["client_order_id"].as_str().unwrap_or_default();
        let (tif, post_only) = posts.get(client).copied().unwrap_or((Tif::Gtc, false));
        let mut steps = vec![Step::Place { at_ms: created, px, qty }];
        let mut final_reason = None;
        for frame in &frames[1..] {
            let at = frame["last_updated_ts_ms"].as_i64().unwrap_or(created);
            let reason = frame["last_update_reason"].as_str().unwrap_or_default();
            match (frame["status"].as_str(), reason) {
                (Some("resting"), "Amend") => {
                    let new_px = frame["yes_price_dollars"].as_str().and_then(parse_px).unwrap_or(px);
                    let remaining = frame["remaining_count_fp"].as_str().and_then(parse_qty).unwrap_or(qty);
                    steps.push(Step::Amend { at_ms: at, px: new_px, qty: remaining });
                }
                (Some("canceled"), "Decrease") => steps.push(Step::Cancel { at_ms: at }),
                (Some(status), reason) if status != "resting" => final_reason = Some(format!("{status}/{reason}")),
                _ => {}
            }
        }
        if final_reason.is_none() {
            final_reason = frames.last().map(|frame| format!("{}/{}", frame["status"].as_str().unwrap_or("?"), frame["last_update_reason"].as_str().unwrap_or("")));
        }
        let mut order_fills = fills.remove(&order_id).unwrap_or_default();
        order_fills.sort_unstable();
        orders.push(BotOrder {
            order_id,
            ticker: ticker.to_owned(),
            side,
            tif,
            post_only,
            expire_ms: first["expiration_ts_ms"].as_i64(),
            steps,
            fills: order_fills,
            final_reason,
        });
    }
    orders.sort_by_key(|order| match order.steps[0] {
        Step::Place { at_ms, .. } => at_ms,
        _ => 0,
    });
    Ok(orders)
}

/// Re-sends the bot's orders at their recorded exchange times.
pub struct BotReplay {
    pub orders: Vec<BotOrder>,
    tickers: HashSet<String>,
    /// Simulated order id → bot order index.
    sim_to_bot: HashMap<OrderId, usize>,
    /// Bot order index → current simulated order id.
    current: HashMap<usize, OrderId>,
    /// Simulated outcome per bot order.
    pub outcome: Vec<SimOutcome>,
}

impl BotReplay {
    /// Bot order index of a simulated order id.
    pub fn bot_index(&self, id: OrderId) -> Option<usize> {
        self.sim_to_bot.get(&id).copied()
    }
}

/// One queue-position reading from Kalshi (via the recorder's sidecar): the real number of
/// contracts ahead of a resting bot order at `at_ms` (midpoint of request and reply).
#[derive(Debug, Clone, Serialize)]
pub struct QueueReading {
    pub at_ms: i64,
    pub order_id: String,
    pub ahead: Qty,
}

/// Kalshi's queue-position replies recorded by `qhsim-recorder` within a period.
pub fn load_queue_readings(store: &Path, period: &Period, dataset: &str) -> anyhow::Result<Vec<QueueReading>> {
    let mut readings = Vec::new();
    for path in dataset_files(store, dataset)? {
        let Some(hour) = hour_of(&path) else { continue };
        if hour + 3_600_000 <= period.from_ms || hour >= period.to_ms {
            continue;
        }
        let mut reader = Reader::open(&path)?;
        while let Some(rec) = reader.next_rec()? {
            let Body::Note { kind, json } = &rec.body else { continue };
            if kind != "queue_positions" {
                continue;
            }
            let note: Value = serde_json::from_str(json)?;
            let (Some(sent), Some(recv)) = (note["sent_ms"].as_i64(), note["recv_ms"].as_i64()) else { continue };
            for position in note["positions"].as_array().into_iter().flatten() {
                if let (Some(order_id), Some(ahead)) = (position["order_id"].as_str(), position["queue_position_fp"].as_str().and_then(parse_qty)) {
                    readings.push(QueueReading { at_ms: (sent + recv) / 2, order_id: order_id.to_owned(), ahead });
                }
            }
        }
    }
    readings.sort_by_key(|reading| reading.at_ms);
    Ok(readings)
}

/// Lines simulated queue estimates up against Kalshi's readings.
pub fn compare_queue(replay: &BotReplay, readings: &[QueueReading], probes: &[crate::sim::ProbeSnapshot]) -> Vec<(String, i64, Qty, Option<f64>)> {
    let mut rows = Vec::new();
    for (reading, probe) in readings.iter().zip(probes) {
        let bot = replay.orders.iter().position(|order| order.order_id == reading.order_id);
        let estimate = bot.and_then(|bot| probe.orders.iter().find(|(id, ..)| replay.bot_index(*id) == Some(bot)).map(|order| order.1));
        rows.push((reading.order_id.clone(), reading.at_ms, reading.ahead, estimate));
    }
    rows
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SimOutcome {
    pub fills: Vec<(i64, Px, Qty, bool, String)>,
    pub rejected: Option<String>,
    pub unseen_market: bool,
}

impl BotReplay {
    pub fn new(orders: Vec<BotOrder>) -> Self {
        let tickers = orders.iter().map(|order| order.ticker.clone()).collect();
        let outcome = vec![SimOutcome::default(); orders.len()];
        Self { orders, tickers, sim_to_bot: HashMap::new(), current: HashMap::new(), outcome }
    }
}

impl Strategy for BotReplay {
    fn interest(&self, meta: &MarketMeta) -> bool {
        self.tickers.contains(&meta.ticker)
    }

    fn on_start(&mut self, ctx: &mut Ctx) {
        for (index, order) in self.orders.iter().enumerate() {
            for (step_index, step) in order.steps.iter().enumerate() {
                let at_ms = match step {
                    Step::Place { at_ms, .. } | Step::Amend { at_ms, .. } | Step::Cancel { at_ms } => *at_ms,
                };
                // At the end of Kalshi's millisecond: after every other participant's event
                // stamped in it (the bot's own recorded effects are removed from the world
                // as footprints, so the replayed order does not meet itself).
                ctx.timer_at(at_ms * 1000 + 999, ((index as u64) << 8) | step_index as u64);
            }
        }
    }

    fn on_event(&mut self, _event: &Event, _ctx: &mut Ctx) {}

    fn on_timer(&mut self, tag: u64, ctx: &mut Ctx) {
        let (index, step_index) = ((tag >> 8) as usize, (tag & 0xff) as usize);
        let order = &self.orders[index];
        let Some(market) = ctx.market_id(&order.ticker) else {
            self.outcome[index].unseen_market = true;
            return;
        };
        let place = |ctx: &mut Ctx, px: Px, qty: Qty| {
            ctx.place(OrderRequest { market, side: order.side, px, qty, tif: order.tif, post_only: order.post_only, expire_ms: order.expire_ms, tag: index as u32 })
        };
        match &order.steps[step_index] {
            Step::Place { px, qty, .. } => {
                let id = place(ctx, *px, *qty);
                self.sim_to_bot.insert(id, index);
                self.current.insert(index, id);
            }
            Step::Amend { px, qty, .. } => {
                if let Some(old) = self.current.get(&index).copied() {
                    ctx.cancel(old);
                    let id = place(ctx, *px, *qty);
                    self.sim_to_bot.insert(id, index);
                    self.current.insert(index, id);
                }
            }
            Step::Cancel { .. } => {
                if let Some(id) = self.current.get(&index).copied() {
                    ctx.cancel(id);
                }
            }
        }
    }

    fn on_order(&mut self, update: &OrderUpdate, _ctx: &mut Ctx) {
        match update {
            OrderUpdate::Fill(fill) => {
                if let Some(index) = self.sim_to_bot.get(&fill.id) {
                    self.outcome[*index].fills.push((fill.exchange_ms, fill.px, fill.qty, fill.taker, format!("{:?}", fill.how)));
                }
            }
            OrderUpdate::Rejected { id, reason } => {
                if let Some(index) = self.sim_to_bot.get(id) {
                    self.outcome[*index].rejected = Some(format!("{reason:?}"));
                }
            }
            _ => {}
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityRow {
    pub order_id: String,
    pub ticker: String,
    pub kind: String,
    pub real_qty: Qty,
    pub sim_qty: Qty,
    pub real_avg_px: Option<f64>,
    pub sim_avg_px: Option<f64>,
    pub real_first_ms: Option<i64>,
    pub sim_first_ms: Option<i64>,
    pub real_end: String,
    pub sim_note: String,
    pub agree: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ParitySummary {
    pub orders: usize,
    pub agree: usize,
    pub real_filled_orders: usize,
    pub sim_filled_orders: usize,
    pub both_filled_same_qty: usize,
    pub real_only: usize,
    pub sim_only: usize,
    pub post_only_rejects_real: usize,
    pub post_only_rejects_sim_agree: usize,
    pub real_contracts: Qty,
    pub sim_contracts: Qty,
}

fn average(fills: impl Iterator<Item = (Px, Qty)>) -> Option<f64> {
    let (mut notional, mut qty) = (0_i128, 0_i128);
    for (px, q) in fills {
        notional += i128::from(px) * i128::from(q);
        qty += i128::from(q);
    }
    (qty > 0).then(|| notional as f64 / qty as f64)
}

pub fn compare(replay: &BotReplay) -> (Vec<ParityRow>, ParitySummary) {
    let mut rows = Vec::new();
    let mut summary = ParitySummary { orders: replay.orders.len(), ..Default::default() };
    for (order, sim) in replay.orders.iter().zip(&replay.outcome) {
        let real_qty: Qty = order.fills.iter().map(|fill| fill.2).sum();
        let sim_qty: Qty = sim.fills.iter().map(|fill| fill.2).sum();
        let kind = format!("{}{}{}", if order.tif == Tif::Ioc { "IOC" } else { "GTC" }, if order.post_only { " post-only" } else { "" }, if order.steps.iter().any(|step| matches!(step, Step::Amend { .. })) { " amended" } else { "" });
        let real_end = order.final_reason.clone().unwrap_or_default();
        let real_post_only_reject = real_end.contains("PostOnlyCross");
        let sim_post_only_reject = sim.rejected.as_deref() == Some("PostOnlyCross");
        // Agreement: the same post-only rejection, or the same filled quantity at the same
        // average price with the first fill in the same millisecond.
        let same_fill = average(order.fills.iter().map(|fill| (fill.1, fill.2))) == average(sim.fills.iter().map(|fill| (fill.1, fill.2)))
            && order.fills.first().map(|fill| fill.0) == sim.fills.first().map(|fill| fill.0);
        let agree = if real_post_only_reject { sim_post_only_reject } else { real_qty == sim_qty && sim.rejected.is_none() && same_fill };
        if real_post_only_reject {
            summary.post_only_rejects_real += 1;
            if sim_post_only_reject {
                summary.post_only_rejects_sim_agree += 1;
            }
        }
        if real_qty > 0 {
            summary.real_filled_orders += 1;
        }
        if sim_qty > 0 {
            summary.sim_filled_orders += 1;
        }
        if real_qty > 0 && real_qty == sim_qty {
            summary.both_filled_same_qty += 1;
        }
        if real_qty > 0 && sim_qty == 0 {
            summary.real_only += 1;
        }
        if real_qty == 0 && sim_qty > 0 {
            summary.sim_only += 1;
        }
        summary.real_contracts += real_qty;
        summary.sim_contracts += sim_qty;
        if agree {
            summary.agree += 1;
        }
        let sim_note = match (&sim.rejected, sim.unseen_market) {
            (_, true) => "market not in the recording".to_owned(),
            (Some(reason), _) => format!("rejected {reason}"),
            (None, _) => sim.fills.iter().map(|fill| fill.4.clone()).collect::<Vec<_>>().join(","),
        };
        rows.push(ParityRow {
            order_id: order.order_id.clone(),
            ticker: order.ticker.clone(),
            kind,
            real_qty,
            sim_qty,
            real_avg_px: average(order.fills.iter().map(|fill| (fill.1, fill.2))),
            sim_avg_px: average(sim.fills.iter().map(|fill| (fill.1, fill.2))),
            real_first_ms: order.fills.first().map(|fill| fill.0),
            sim_first_ms: sim.fills.first().map(|fill| fill.0),
            real_end,
            sim_note,
            agree,
        });
    }
    (rows, summary)
}

pub fn render(label: &str, rows: &[ParityRow], summary: &ParitySummary) -> String {
    let mut out = format!(
        "## Parity under {label}\n\n{} of {} orders agree (same filled quantity at the same average price with the first fill in the same millisecond, or the same post-only rejection). Real: {} orders filled, {} contracts. Simulated: {} orders filled, {} contracts. Filled only in reality: {}; only in simulation: {}. Post-only rejections: {} real, {} reproduced.\n\n",
        summary.agree,
        summary.orders,
        summary.real_filled_orders,
        fmt_qty(summary.real_contracts),
        summary.sim_filled_orders,
        fmt_qty(summary.sim_contracts),
        summary.real_only,
        summary.sim_only,
        summary.post_only_rejects_real,
        summary.post_only_rejects_sim_agree
    );
    out.push_str("| order | market | kind | real qty @ px | sim qty @ px | first fill Δ ms | real end | sim | agree |\n|---|---|---|---|---|---|---|---|---|\n");
    for row in rows {
        let px = |value: Option<f64>| value.map(|px| fmt_px(px.round() as Px)).unwrap_or_else(|| "—".into());
        let delta = match (row.real_first_ms, row.sim_first_ms) {
            (Some(real), Some(sim)) => format!("{}", sim - real),
            _ => "—".into(),
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} @ {} | {} @ {} | {} | {} | {} | {} |\n",
            &row.order_id[row.order_id.len().saturating_sub(8)..],
            row.ticker,
            row.kind,
            fmt_qty(row.real_qty),
            px(row.real_avg_px),
            fmt_qty(row.sim_qty),
            px(row.sim_avg_px),
            delta,
            row.real_end,
            row.sim_note,
            if row.agree { "yes" } else { "**no**" }
        ));
    }
    out
}

/// The bot's own recorded effects on the books, to remove from the replayed world.
pub fn footprints(orders: &[BotOrder]) -> Vec<crate::sim::Footprint> {
    use crate::sim::Footprint;
    let mut prints = Vec::new();
    for order in orders {
        let rejected = order.final_reason.as_deref().is_some_and(|reason| reason.contains("PostOnlyCross"));
        if rejected {
            continue;
        }
        let Some(Step::Place { at_ms: created, px, qty }) = order.steps.first().cloned() else { continue };
        let taken: Qty = order.fills.iter().filter(|fill| fill.3 && fill.0 == created).map(|fill| fill.2).sum();
        // Liquidity the bot took on arrival (opposite side, at each fill price).
        for fill in order.fills.iter().filter(|fill| fill.3) {
            prints.push(Footprint { ticker: order.ticker.clone(), ex_ms: fill.0, side: order.side.opposite(), px: fill.1, adjust: fill.2 });
        }
        if order.tif == Tif::Ioc {
            continue; // nothing rested
        }
        let mut resting_px = px;
        let mut resting = qty - taken;
        if resting > 0 {
            prints.push(Footprint { ticker: order.ticker.clone(), ex_ms: created, side: order.side, px: resting_px, adjust: -resting });
        }
        // Maker fills reduce the bot's resting size.
        let mut maker_fills: Vec<(i64, Px, Qty)> = order.fills.iter().filter(|fill| !fill.3).map(|fill| (fill.0, fill.1, fill.2)).collect();
        maker_fills.sort_unstable();
        let mut steps: Vec<(i64, Step)> = order.steps[1..].iter().map(|step| match step {
            Step::Amend { at_ms, .. } | Step::Cancel { at_ms } | Step::Place { at_ms, .. } => (*at_ms, step.clone()),
        }).collect();
        steps.sort_by_key(|(at, _)| *at);
        let mut fills = maker_fills.into_iter().peekable();
        for (at, step) in steps {
            while let Some((fill_at, _, fill_qty)) = fills.peek().copied() {
                if fill_at > at {
                    break;
                }
                prints.push(Footprint { ticker: order.ticker.clone(), ex_ms: fill_at, side: order.side, px: resting_px, adjust: fill_qty });
                resting -= fill_qty;
                fills.next();
            }
            match step {
                Step::Amend { px: new_px, qty: new_qty, .. } => {
                    prints.push(Footprint { ticker: order.ticker.clone(), ex_ms: at, side: order.side, px: resting_px, adjust: resting });
                    prints.push(Footprint { ticker: order.ticker.clone(), ex_ms: at, side: order.side, px: new_px, adjust: -new_qty });
                    resting_px = new_px;
                    resting = new_qty;
                }
                Step::Cancel { .. } => {
                    if resting > 0 {
                        prints.push(Footprint { ticker: order.ticker.clone(), ex_ms: at, side: order.side, px: resting_px, adjust: resting });
                    }
                    resting = 0;
                }
                Step::Place { .. } => {}
            }
        }
        for (fill_at, _, fill_qty) in fills {
            prints.push(Footprint { ticker: order.ticker.clone(), ex_ms: fill_at, side: order.side, px: resting_px, adjust: fill_qty });
        }
    }
    prints
}
