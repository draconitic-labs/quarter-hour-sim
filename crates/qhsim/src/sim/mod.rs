//! The replay engine: a discrete-event loop with two clocks.
//!
//! - The **world** (exchange side) processes recorded records at their exchange time, and
//!   our orders/cancels when they arrive (after the entry delay). `exchange.rs` decides
//!   fills; `account.rs` keeps the money.
//! - The **view** (strategy side) is what the strategy has been told: market data after
//!   the feed delay (in order), order updates after the response delay, settlements after
//!   Kalshi determines them.
//!
//! Ordering is deterministic: (time, class, sequence). Recorded data is processed before
//! anything else at the same microsecond — others act first; our order arrives into the
//! state they left — and every random draw comes from a counter-based stream per
//! component, so a run is reproducible from its seed and two strategies can be compared
//! on identical latency draws.

pub mod account;
pub mod exchange;
pub mod feed;
pub mod latency;
pub mod queue;
pub mod strategy;
pub mod synth;
pub mod types;

use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, VecDeque},
    path::PathBuf,
};

use qhsim_core::{
    market::{MarketMeta, Rule},
    settle::IndexSeries,
    store::{Body, Life},
};
use rust_decimal::Decimal;
use serde::Serialize;

use self::{
    account::Account,
    exchange::{Exchange, ExchangeStats},
    feed::{Feed, Item, Period},
    latency::Latency,
    queue::QueueModel,
    strategy::{AccountView, Action, Ctx, Event, OpenOrder, Registry, SpotQuote, Strategy, View},
    types::{CancelReason, Fill, MarketId, OrderId, OrderRequest, OrderUpdate, SettleSource, Settlement, Us},
};

/// When a market's result is not in the recording, settle this long after close.
const SETTLE_FALLBACK_MS: i64 = 120_000;
/// Reactive mode reads records this far ahead of the world (µs), so the generator knows
/// the CF path `LEAD_MS` ahead (prints reach the recorders up to ~1–2 s late).
const LOOKAHEAD_US: Us = (crate::gen::state::LEAD_MS + 3_000) * 1000;
/// Markout horizons after each fill (µs).
pub const MARKOUTS_US: [Us; 3] = [1_000_000, 10_000_000, 60_000_000];

/// A recorded effect of our own (real) orders to remove from the world: the delta at
/// (market, exchange ms, side, price) is moved toward zero by up to `adjust` (positive
/// undoes a reduction, negative undoes an addition). Used to replay the bot's orders
/// without the recording already containing them.
#[derive(Debug, Clone, Serialize)]
pub struct Footprint {
    pub ticker: String,
    pub ex_ms: i64,
    pub side: qhsim_core::book::Side,
    pub px: qhsim_core::units::Px,
    pub adjust: qhsim_core::units::Qty,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct FootprintStats {
    pub given: usize,
    pub applied_contracts: i64,
    pub left_contracts: i64,
}

/// Altered-replay conditions: recorded markets, changed circumstances.
#[derive(Debug, Clone, Default, Serialize, serde::Deserialize)]
pub struct Scenario {
    /// CF relay stalls: (stalls per hour, seconds each). Prints are withheld from the
    /// strategy and arrive in a burst when the stall ends; settlement is unaffected.
    pub cf_stall: Option<(f64, f64)>,
    /// Spot blackouts: (per hour, seconds each); spot updates are lost meanwhile.
    pub spot_blackout: Option<(f64, f64)>,
    /// Share of displayed size our orders can take (thinner books), 0 < f ≤ 1.
    pub depth: Option<f64>,
    /// Fee multiplier.
    pub fee_multiplier: Option<f64>,
}

impl Scenario {
    pub fn label(&self) -> String {
        let mut parts = Vec::new();
        if let Some((rate, secs)) = self.cf_stall {
            parts.push(format!("CF stalls {rate}/h × {secs}s"));
        }
        if let Some((rate, secs)) = self.spot_blackout {
            parts.push(format!("spot blackouts {rate}/h × {secs}s"));
        }
        if let Some(depth) = self.depth {
            parts.push(format!("depth ×{depth}"));
        }
        if let Some(fee) = self.fee_multiplier {
            parts.push(format!("fees ×{fee}"));
        }
        parts.join(", ")
    }
}

/// Deterministic outage windows: Poisson arrivals at `rate` per hour, each `secs` long,
/// over [from, to), from a seeded counter-based stream.
fn outage_windows(rate: f64, secs: f64, from_us: Us, to_us: Us, seed: u64, salt: u64) -> Vec<(Us, Us)> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(salt);
    let mut windows = Vec::new();
    if rate <= 0.0 {
        return windows;
    }
    let mut at = from_us as f64;
    loop {
        let gap: f64 = -(1.0 - rng.gen::<f64>()).ln() / rate * 3_600_000_000.0;
        at += gap;
        if at >= to_us as f64 {
            break;
        }
        windows.push((at as Us, at as Us + (secs * 1_000_000.0) as Us));
    }
    windows
}

fn in_window(windows: &[(Us, Us)], at: Us) -> Option<Us> {
    let index = windows.partition_point(|(start, _)| *start <= at);
    (index > 0 && at < windows[index - 1].1).then(|| windows[index - 1].1)
}

/// The engine's own view of our resting orders at a probe time (queue-truth checks).
#[derive(Debug, Clone, Serialize)]
pub struct ProbeSnapshot {
    pub at_us: Us,
    /// (order id, estimated volume ahead in hundredths, remaining, price)
    pub orders: Vec<(OrderId, f64, qhsim_core::units::Qty, qhsim_core::units::Px)>,
}

/// Reactive mode: markets are taken over `takeover_tau_s` before close and generated.
pub struct Reactive {
    pub takeover_tau_s: f64,
    pub model: crate::gen::model::Model,
    pub label: String,
}

/// A synthetic world instead of recorded periods (tier D).
pub struct Synthetic {
    pub spec: synth::SynthSpec,
    pub pool: std::sync::Arc<synth::ReturnPool>,
}

pub struct RunConfig {
    pub store: PathBuf,
    pub reactive: Option<Reactive>,
    pub synthetic: Option<Synthetic>,
    /// Times (µs) at which to snapshot our resting orders' queue estimates.
    pub probes: Vec<Us>,
    pub scenario: Scenario,
    pub seed: u64,
    pub footprints: Vec<Footprint>,
    pub periods: Vec<Period>,
    pub queue: QueueModel,
    pub latency: Latency,
    pub start_cash: Decimal,
    pub trace: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct FillRecord {
    pub fill: Fill,
    pub ticker: String,
    /// When the strategy learned of it (µs).
    pub delivered_us: Us,
    /// YES mid (pips) at fill + 1 s, 10 s, 60 s (world view), if the book was valid.
    pub mid_after: [Option<f64>; 3],
    /// 1 if YES won, 0 if NO, when settled.
    pub settled_yes: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MarketResult {
    pub ticker: String,
    pub close_ms: Option<i64>,
    pub yes_won: Option<bool>,
    pub source: Option<SettleSource>,
    pub net_at_settle: i64,
    pub cash_flow: Decimal,
    pub fees: Decimal,
    pub payout: Decimal,
    pub pnl: Decimal,
    pub contracts_traded: i64,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct OrderCounts {
    pub placed: u64,
    pub accepted: u64,
    pub rejected: HashMap<String, u64>,
    pub cancelled: HashMap<String, u64>,
    pub cancel_too_late: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunResult {
    pub periods: Vec<Period>,
    pub queue: String,
    pub seed: u64,
    /// Set when one report holds several seeds (rows are then labelled by seed).
    pub multi_seed: bool,
    pub latency: String,
    pub latency_provenance: String,
    pub scenario: String,
    pub records: u64,
    pub hours: usize,
    pub fills: Vec<FillRecord>,
    pub markets: Vec<MarketResult>,
    pub orders: OrderCounts,
    pub exchange: ExchangeStats,
    pub start_cash: Decimal,
    pub end_cash: Decimal,
    pub fees: Decimal,
    /// Cash tied up in markets that never settled within the run.
    pub unsettled_cost: Decimal,
    pub strategy: serde_json::Value,
    pub footprints: FootprintStats,
    pub probes: Vec<ProbeSnapshot>,
    /// Reactive mode: what was generated.
    pub reactive: Option<String>,
    /// Synthetic world description (tier D).
    pub synthetic: Option<String>,
    pub generated: Option<crate::gen::generator::GenStats>,
    pub trace: Vec<String>,
}

#[derive(Debug)]
enum Scheduled {
    /// Exchange side.
    Arrive(OrderId, OrderRequest),
    CancelArrive(OrderId),
    Close(MarketId),
    SettleFallback(MarketId),
    Probe,
    /// A generated market's next event (stale if its epoch moved on).
    Gen(MarketId, u64),
    /// Each whole second while markets are generated: their fair value (as of now, from
    /// prints up to now) and lead may have moved, so their rates are redrawn.
    GenTick,
    /// Strategy side.
    Update(OrderUpdate),
    Settled(Settlement),
    Timer(u64),
}

impl RunResult {
    /// The row label: the queue model, and the seed when a report holds several.
    pub fn label(&self) -> String {
        if self.multi_seed {
            format!("{} · seed {}", self.queue, self.seed)
        } else {
            self.queue.clone()
        }
    }

    /// The same, for file names.
    pub fn file_label(&self) -> String {
        if self.multi_seed {
            format!("{}-seed{}", self.queue, self.seed)
        } else {
            self.queue.clone()
        }
    }
}

impl Scheduled {
    /// Exchange-side events before deliveries at the same instant.
    fn class(&self) -> u8 {
        match self {
            Scheduled::Arrive(..) | Scheduled::CancelArrive(_) | Scheduled::Close(_) | Scheduled::SettleFallback(_) | Scheduled::Probe | Scheduled::Gen(..) | Scheduled::GenTick => 0,
            Scheduled::Update(_) | Scheduled::Settled(_) => 1,
            Scheduled::Timer(_) => 2,
        }
    }
}

struct Queued {
    at: Us,
    class: u8,
    seq: u64,
    what: Scheduled,
}

impl PartialEq for Queued {
    fn eq(&self, other: &Self) -> bool {
        (self.at, self.class, self.seq) == (other.at, other.class, other.seq)
    }
}
impl Eq for Queued {}
impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Queued {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.at, self.class, self.seq).cmp(&(other.at, other.class, other.seq))
    }
}

/// Market data waiting for delivery to the strategy (in order).
struct Pending {
    at: Us,
    ex_ms: i64,
    body: Body,
}

pub struct Engine<'s> {
    cfg: RunConfig,
    known: HashMap<String, MarketMeta>,
    registry: Registry,
    strategy: &'s mut dyn Strategy,
    exchange: Exchange,
    view: View,
    account_view: AccountView,
    heap: BinaryHeap<Reverse<Queued>>,
    seq: u64,
    /// One in-order delivery queue per connection: Kalshi market data, Kalshi's CF relay
    /// channel (it can stall on its own), and the spot venues.
    deliveries: [VecDeque<Pending>; 3],
    last_delivery: [Us; 3],
    cf_stalls: Vec<(Us, Us)>,
    spot_blackouts: Vec<(Us, Us)>,
    last_response: Us,
    /// Orders and cancels travel one connection: they reach the exchange in send order.
    last_entry: Us,
    actions: Vec<Action>,
    next_order: OrderId,
    trace: Vec<String>,
    /// World-side state.
    market_sid: Vec<u32>,
    last_seq: HashMap<u32, u64>,
    world_cf: Vec<IndexSeries>,
    /// Records read but not yet reached by the world (one, or `LOOKAHEAD_US` in reactive
    /// mode), and the CF prints read so far (the generator's view ahead).
    ahead: VecDeque<Item>,
    source_done: bool,
    lead_cf: Vec<IndexSeries>,
    scheduled_close: Vec<bool>,
    settled: Vec<Option<(bool, SettleSource)>>,
    probes: BinaryHeap<Reverse<(Us, usize, usize)>>,
    fills: Vec<FillRecord>,
    fill_index: HashMap<OrderId, Vec<usize>>,
    orders: OrderCounts,
    records: u64,
    hours: usize,
    world_now: Us,
    footprints: HashMap<(String, i64, qhsim_core::book::Side, qhsim_core::units::Px), qhsim_core::units::Qty>,
    footprint_ms: std::collections::HashSet<i64>,
    footprint_stats: FootprintStats,
    probe_snapshots: Vec<ProbeSnapshot>,
    generator: Option<crate::gen::generator::Generator>,
    takeover_tau_ms: i64,
    gen_ticking: bool,
}

impl<'s> Engine<'s> {
    pub fn new(cfg: RunConfig, known: HashMap<String, MarketMeta>, strategy: &'s mut dyn Strategy) -> Self {
        let mut footprints = HashMap::new();
        let mut footprint_ms = std::collections::HashSet::new();
        for print in &cfg.footprints {
            *footprints.entry((print.ticker.clone(), print.ex_ms, print.side, print.px)).or_insert(0) += print.adjust;
            footprint_ms.insert(print.ex_ms);
        }
        let footprint_stats = FootprintStats { given: cfg.footprints.len(), ..Default::default() };
        let exchange = Exchange::new(cfg.queue, Account::new(cfg.start_cash));
        let account_view = AccountView { cash: cfg.start_cash, ..Default::default() };
        Self {
            cfg,
            known,
            registry: Registry::default(),
            strategy,
            exchange,
            view: View::default(),
            account_view,
            heap: BinaryHeap::new(),
            seq: 0,
            deliveries: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            last_delivery: [i64::MIN; 3],
            cf_stalls: Vec::new(),
            spot_blackouts: Vec::new(),
            last_response: i64::MIN,
            last_entry: i64::MIN,
            actions: Vec::new(),
            next_order: 1,
            trace: Vec::new(),
            market_sid: Vec::new(),
            last_seq: HashMap::new(),
            world_cf: Vec::new(),
            ahead: VecDeque::new(),
            source_done: false,
            lead_cf: Vec::new(),
            scheduled_close: Vec::new(),
            settled: Vec::new(),
            probes: BinaryHeap::new(),
            fills: Vec::new(),
            fill_index: HashMap::new(),
            orders: OrderCounts::default(),
            records: 0,
            hours: 0,
            world_now: i64::MIN,
            footprints,
            footprint_ms,
            footprint_stats,
            probe_snapshots: Vec::new(),
            generator: None,
            takeover_tau_ms: 0,
            gen_ticking: false,
        }
    }

    fn schedule(&mut self, at: Us, what: Scheduled) {
        self.seq += 1;
        let class = what.class();
        self.heap.push(Reverse(Queued { at, class, seq: self.seq, what }));
    }

    pub fn run(mut self) -> anyhow::Result<RunResult> {
        let mut periods = self.cfg.periods.clone();
        periods.sort_by_key(|period| period.from_ms);
        for pair in periods.windows(2) {
            anyhow::ensure!(
                pair[1].from_ms >= pair[0].to_ms,
                "periods overlap ({} until {}, {} from {}): datasets recorded at the same time cannot be replayed together",
                pair[0].dataset,
                qhsim_core::time::utc_stamp(pair[0].to_ms),
                pair[1].dataset,
                qhsim_core::time::utc_stamp(pair[1].from_ms)
            );
        }
        let (from, to) = match &self.cfg.synthetic {
            Some(synthetic) => (synthetic.spec.start_ms * 1000, (synthetic.spec.start_ms + synthetic.spec.hours * 3_600_000) * 1000),
            None => (periods.iter().map(|p| p.from_ms).min().unwrap_or(0) * 1000, periods.iter().map(|p| p.to_ms).max().unwrap_or(0) * 1000),
        };
        if let Some((rate, secs)) = self.cfg.scenario.cf_stall {
            self.cf_stalls = outage_windows(rate, secs, from, to, self.cfg.seed, 21);
        }
        if let Some((rate, secs)) = self.cfg.scenario.spot_blackout {
            self.spot_blackouts = outage_windows(rate, secs, from, to, self.cfg.seed, 22);
        }
        if let Some(depth) = self.cfg.scenario.depth {
            self.exchange.depth = depth.clamp(0.0, 1.0);
        }
        if let Some(multiplier) = self.cfg.scenario.fee_multiplier {
            self.exchange.account.set_fee_multiplier(multiplier);
        }
        for at in std::mem::take(&mut self.cfg.probes) {
            self.schedule(at, Scheduled::Probe);
        }
        if let Some(reactive) = self.cfg.reactive.take() {
            self.takeover_tau_ms = (reactive.takeover_tau_s * 1000.0) as i64;
            self.generator = Some(crate::gen::generator::Generator::new(reactive.model, self.cfg.seed));
            self.cfg.reactive = Some(Reactive { takeover_tau_s: reactive.takeover_tau_s, model: crate::gen::model::Model::empty(), label: reactive.label });
        }
        let mut started = false;
        if let Some(synthetic) = &self.cfg.synthetic {
            let scale = self.generator.as_ref().map(|generator| generator.model.series_scale.clone().into_iter().collect()).unwrap_or_default();
            let mut source = synth::SynthSource::new(synthetic.spec.clone(), synthetic.pool.clone(), self.cfg.seed, scale);
            let end_us = (synthetic.spec.start_ms + synthetic.spec.hours * 3_600_000 + SETTLE_FALLBACK_MS + 60_000) * 1000;
            self.hours = synthetic.spec.hours as usize;
            self.read_ahead(|engine| Ok(engine.pull_synthetic(&mut source)))?;
            if let Some(item) = self.ahead.front() {
                let at = item.world_us;
                self.call(at, |strategy, ctx| strategy.on_start(ctx));
            }
            loop {
                let heap_at = self.heap.peek().map(|Reverse(queued)| queued.at);
                let (lane, delivery_at) = (0..3).filter_map(|lane| self.deliveries[lane].front().map(|pending| (lane, pending.at))).min_by_key(|(lane, at)| (*at, *lane)).map_or((0, None), |(lane, at)| (lane, Some(at)));
                let data_at = self.ahead.front().map(|item| item.world_us);
                let Some(now) = [data_at, heap_at, delivery_at].into_iter().flatten().min() else { break };
                if self.ahead.is_empty() && now > end_us {
                    break;
                }
                self.run_probes(now);
                if data_at == Some(now) {
                    let item = self.ahead.pop_front().expect("data at now");
                    self.world_now = now;
                    self.world(item);
                    self.read_ahead(|engine| Ok(engine.pull_synthetic(&mut source)))?;
                } else if heap_at == Some(now) {
                    let Reverse(queued) = self.heap.pop().expect("heap at now");
                    self.world_now = self.world_now.max(now);
                    self.scheduled(now, queued.what);
                } else {
                    let pending = self.deliveries[lane].pop_front().expect("delivery at now");
                    self.deliver(pending);
                }
            }
            return Ok(self.finish());
        }
        for period in &periods {
            let mut feed = Feed::open(&self.cfg.store, period)?;
            self.hours += feed.hours;
            // Each period starts from a clean slate: books dark until their snapshots.
            self.exchange.darken_all();
            self.exchange.tape = period.dataset == "bf";
            for view in &mut self.view.books {
                view.valid = false;
            }
            self.last_seq.clear();
            self.source_done = false;
            self.read_ahead(|engine| engine.pull(&mut feed))?;
            if !started {
                if let Some(item) = self.ahead.front() {
                    started = true;
                    let at = item.world_us;
                    self.call(at, |strategy, ctx| strategy.on_start(ctx));
                }
            }
            // After the data ends, scheduled events run until settlements are due, then the
            // period stops (a strategy re-arming timers cannot keep it alive).
            let end_us = (period.to_ms + SETTLE_FALLBACK_MS + 60_000) * 1000;
            loop {
                let heap_at = self.heap.peek().map(|Reverse(queued)| queued.at);
                let (lane, delivery_at) = (0..3).filter_map(|lane| self.deliveries[lane].front().map(|pending| (lane, pending.at))).min_by_key(|(lane, at)| (*at, *lane)).map_or((0, None), |(lane, at)| (lane, Some(at)));
                let data_at = self.ahead.front().map(|item| item.world_us);
                let earliest = [data_at, heap_at, delivery_at].into_iter().flatten().min();
                let Some(now) = earliest else { break };
                if self.ahead.is_empty() && now > end_us {
                    break;
                }
                // Probes due before this instant record the world mid.
                self.run_probes(now);
                if data_at == Some(now) {
                    let item = self.ahead.pop_front().expect("data at now");
                    self.world_now = now;
                    self.world(item);
                    self.read_ahead(|engine| engine.pull(&mut feed))?;
                } else if heap_at == Some(now) {
                    let Reverse(queued) = self.heap.pop().expect("heap at now");
                    self.world_now = self.world_now.max(now);
                    self.scheduled(now, queued.what);
                } else {
                    let pending = self.deliveries[lane].pop_front().expect("delivery at now");
                    self.deliver(pending);
                }
            }
            // The period is over: what is still pending (timers, orders in flight, resting
            // orders) does not carry into the next one.
            self.heap.clear();
            self.gen_ticking = false;
            for lane in &mut self.deliveries {
                lane.clear();
            }
            self.exchange.drop_all_orders();
            self.account_view.open.clear();
        }
        Ok(self.finish())
    }

    /// Reads records ahead of the world: one normally; in reactive mode until the buffer
    /// spans `LOOKAHEAD_US`. Order and timing of what the world processes are unchanged.
    fn read_ahead(&mut self, mut pull: impl FnMut(&mut Self) -> anyhow::Result<Option<Item>>) -> anyhow::Result<()> {
        let span = if self.generator.is_some() { LOOKAHEAD_US } else { 0 };
        while !self.source_done {
            if let (Some(front), Some(back)) = (self.ahead.front(), self.ahead.back()) {
                if back.world_us >= front.world_us + span {
                    break;
                }
            }
            match pull(self)? {
                Some(item) => {
                    if let Body::Cf { i, src_ms, v, .. } = &item.body {
                        let index = *i as usize;
                        if self.lead_cf.len() <= index {
                            self.lead_cf.resize_with(index + 1, IndexSeries::default);
                        }
                        self.lead_cf[index].insert(*src_ms, *v);
                        if self.lead_cf[index].len() > 20_000 {
                            self.lead_cf[index].prune_before(*src_ms - 7_200_000);
                        }
                    }
                    self.ahead.push_back(item);
                }
                None => self.source_done = true,
            }
        }
        Ok(())
    }

    fn pull(&mut self, feed: &mut Feed) -> anyhow::Result<Option<Item>> {
        let strategy = &mut *self.strategy;
        let mut interest = |meta: &MarketMeta| strategy.interest(meta);
        let item = feed.next(&mut self.registry, &self.known, &mut interest)?;
        self.records += u64::from(item.is_some());
        self.admit_new_markets();
        Ok(item)
    }

    fn pull_synthetic(&mut self, source: &mut synth::SynthSource) -> Option<Item> {
        let item = source.next(&mut self.registry);
        self.records += u64::from(item.is_some());
        self.admit_new_markets();
        item
    }

    /// Per-market state for markets registered since the last call, and their closes.
    fn admit_new_markets(&mut self) {
        while self.market_sid.len() < self.registry.tickers.len() {
            let market = self.market_sid.len() as MarketId;
            self.market_sid.push(0);
            self.scheduled_close.push(false);
            self.settled.push(None);
            self.view.ensure_market(market);
            self.exchange.ensure_market(market);
            let meta = &self.registry.metas[market as usize];
            self.exchange.markets[market as usize].grid = meta.price_ranges.iter().map(|range| (range.start, range.end, range.step)).collect();
            if let Some(close) = meta.close_ms {
                self.scheduled_close[market as usize] = true;
                // A market first seen after its close (e.g. only through a lifecycle result)
                // is closed and settled from now, never in the past.
                self.schedule((close * 1000).max(self.world_now), Scheduled::Close(market));
                self.schedule(((close + SETTLE_FALLBACK_MS) * 1000).max(self.world_now), Scheduled::SettleFallback(market));
            }
        }
    }

    /// A recorded record reaches the exchange side.
    fn world(&mut self, item: Item) {
        let Item { world_us, recorded_us, ex_ms, mut body, register } = item;
        // A followed market enters the run with its first record.
        if let Some(ticker) = register {
            let id = match self.registry.market_id(&ticker) {
                Some(id) => id,
                None => self.registry.market(&ticker, &self.known),
            };
            if let Body::Snapshot { m, .. } | Body::Delta { m, .. } | Body::Trade { m, .. } | Body::Life { m, .. } = &mut body {
                *m = id;
            }
            self.admit_new_markets();
        }
        // Reactive mode: a generated market's recorded book feed is no longer the world
        // (its sequence numbers still count for the subscription it shares).
        if let Some(generator) = &self.generator {
            let recorded_market = match &body {
                Body::Snapshot { m, sid, seq, .. } | Body::Delta { m, sid, seq, .. } | Body::Trade { m, sid, seq, .. } if *sid != crate::gen::generator::GEN_SID => Some((*m, *sid, *seq)),
                _ => None,
            };
            if let Some((m, sid, seq)) = recorded_market {
                if generator.is_generated(m) {
                    self.check_seq(sid, seq);
                    return;
                }
            }
        }
        // Orders whose expiry has passed leave before anything else happens to the book.
        self.exchange.expire(world_us.div_euclid(1000));
        // Remove our own real orders' recorded effects (parity replays).
        if self.footprint_ms.contains(&ex_ms) {
            if let Body::Delta { m, side, px, dq, .. } = &mut body {
                let key = (self.registry.tickers[*m as usize].clone(), ex_ms, *side, *px);
                if let Some(adjust) = self.footprints.get_mut(&key) {
                    let applied = if *dq < 0 && *adjust > 0 {
                        (*adjust).min(-*dq)
                    } else if *dq > 0 && *adjust < 0 {
                        -((-*adjust).min(*dq))
                    } else {
                        0
                    };
                    *dq += applied;
                    *adjust -= applied;
                    self.footprint_stats.applied_contracts += applied.abs();
                    if *adjust == 0 {
                        self.footprints.remove(&key);
                    }
                }
            }
        }
        // A delta our own footprint cancelled entirely still used its sequence number.
        if let Body::Delta { sid, seq, dq: 0, .. } = &body {
            let (sid, seq) = (*sid, *seq);
            self.check_seq(sid, seq);
            return;
        }
        let deliver = match &body {
            Body::Snapshot { m, sid, seq, bids, asks } => {
                if *sid != crate::gen::generator::GEN_SID {
                    self.check_seq(*sid, *seq);
                }
                self.market_sid[*m as usize] = *sid;
                self.exchange.on_snapshot(*m, bids, asks);
                true
            }
            Body::Delta { m, sid, seq, side, px, dq } => {
                if *sid != crate::gen::generator::GEN_SID {
                    self.check_seq(*sid, *seq);
                }
                self.exchange.on_delta(*m, *side, *px, *dq, ex_ms);
                true
            }
            Body::Trade { m, sid, seq, taker_yes, px, q } => {
                if *sid != crate::gen::generator::GEN_SID {
                    self.check_seq(*sid, *seq);
                }
                self.exchange.on_trade(*m, *taker_yes, *px, *q, ex_ms);
                true
            }
            Body::Seq { sid, seq } => {
                self.check_seq(*sid, *seq);
                false
            }
            Body::SubStart { sid, .. } => {
                self.last_seq.remove(sid);
                false
            }
            Body::SubEnd { sid, seq } => {
                self.check_seq(*sid, *seq);
                self.darken_sid(*sid);
                self.last_seq.remove(sid);
                true
            }
            Body::Reset => {
                // A recorded connection reset does not touch generated markets.
                for market in 0..self.exchange.markets.len() as MarketId {
                    if !self.generator.as_ref().is_some_and(|generator| generator.is_generated(market)) {
                        self.exchange.darken(market);
                    }
                }
                self.last_seq.clear();
                true
            }
            Body::Cf { i, src_ms, v, .. } => {
                let index = *i as usize;
                if self.world_cf.len() <= index {
                    self.world_cf.resize_with(index + 1, IndexSeries::default);
                }
                self.world_cf[index].insert(*src_ms, *v);
                // Settlement and fair values need the last minute or so; keep two hours.
                if self.world_cf[index].len() > 20_000 {
                    self.world_cf[index].prune_before(*src_ms - 7_200_000);
                }
                if let Some(generator) = &mut self.generator {
                    generator.observe_cf(*i, *src_ms, *v);
                }
                true
            }
            Body::Life { m, what } => {
                if let Life::Determined { yes } = what {
                    self.settle(*m, *yes, SettleSource::KalshiRecorded, world_us);
                }
                true
            }
            Body::Spot { .. } => true,
            Body::Note { .. } => false,
        };
        self.flush_exchange();
        // Reactive mode: what this record may trigger (acted on after its delivery is
        // queued, so a takeover snapshot never precedes a record it already contains).
        let trigger = match &body {
            Body::Snapshot { m, .. } | Body::Delta { m, .. } | Body::Trade { m, .. } if self.generator.is_some() => Some(*m),
            _ => None,
        };
        self.queue_delivery(deliver, world_us, recorded_us, ex_ms, body);
        if let Some(market) = trigger {
            if !self.generator.as_ref().is_some_and(|generator| generator.is_generated(market)) {
                self.maybe_takeover(market, world_us);
            }
        }
    }

    /// Queues a record for delivery to the strategy on its lane.
    fn queue_delivery(&mut self, deliver: bool, world_us: Us, recorded_us: Option<Us>, ex_ms: i64, body: Body) {
        if deliver {
            let lane = match body {
                Body::Cf { .. } => 1,
                Body::Spot { .. } => 2,
                _ => 0,
            };
            let mut at = self.cfg.latency.feed(world_us, recorded_us).max(world_us);
            if lane == 1 {
                if let Some(end) = in_window(&self.cf_stalls, at) {
                    at = end; // withheld until the relay recovers
                }
            }
            if lane == 2 && in_window(&self.spot_blackouts, at).is_some() {
                return; // lost
            }
            let at = at.max(self.last_delivery[lane]);
            self.last_delivery[lane] = at;
            self.deliveries[lane].push_back(Pending { at, ex_ms, body });
        }
    }

    /// Takes a market over once its book is valid and it is within the takeover horizon.
    fn maybe_takeover(&mut self, market: MarketId, now_us: Us) {
        let meta = &self.registry.metas[market as usize];
        let (Some(close), Some(rule), Some(decimals)) = (meta.close_ms, meta.rule, meta.decimals) else { return };
        let Some(index) = meta.index_id.as_deref().and_then(|name| self.registry.index_id(name)) else { return };
        let now_ms = now_us.div_euclid(1000);
        if now_ms < close - self.takeover_tau_ms || now_ms >= close {
            return;
        }
        let world = &self.exchange.markets[market as usize];
        if !world.valid || world.closed {
            return;
        }
        // Not before the fair value can be computed (the index's volatility has warmed up),
        // or the taken-over book would sit frozen.
        if !self.generator.as_ref().is_some_and(|generator| generator.ready(index)) {
            return;
        }
        // What we already took (still shown by the recording) is gone from the book the
        // generator starts from — and from the world's.
        self.exchange.absorb_consumed(market);
        let world = &self.exchange.markets[market as usize];
        let book = world.book.clone();
        let grid = if world.grid.is_empty() { crate::gen::fit::grid_for(meta) } else { world.grid.clone() };
        let meta_series = meta.series.clone();
        if let Some(generator) = &mut self.generator {
            generator.takeover(market, &meta_series, &book, grid, rule, decimals, close, index);
        }
        // It no longer belongs to a recorded subscription: their ends and gaps pass it by.
        self.market_sid[market as usize] = crate::gen::generator::GEN_SID;
        // The strategy's view starts from the same book the generator does (it may not
        // have received the recorded snapshot yet): a snapshot, in order on the Kalshi lane.
        let at = self.cfg.latency.feed(now_us, None).max(self.last_delivery[0]).max(now_us);
        self.last_delivery[0] = at;
        self.deliveries[0].push_back(Pending { at, ex_ms: now_ms, body: Body::Snapshot { m: market, sid: crate::gen::generator::GEN_SID, seq: 0, bids: book.bids.clone(), asks: book.asks.clone() } });
        self.reschedule_gen(market, now_us);
        if !self.gen_ticking {
            self.gen_ticking = true;
            self.schedule((now_us / 1_000_000 + 1) * 1_000_000, Scheduled::GenTick);
        }
    }

    /// Our resting orders on a market, as the generator must respect them.
    fn ours(&self, market: MarketId) -> Vec<crate::gen::generator::Ours> {
        let mut orders: Vec<_> = self.exchange.orders.values().filter(|order| order.req.market == market).collect();
        // The exchange's time priority (the generator allocates trades the same way).
        orders.sort_by_key(|order| (order.accepted_ms, order.id));
        orders.into_iter().map(|order| crate::gen::generator::Ours { side: order.req.side, px: order.req.px, remaining: order.remaining, ahead: order.ahead }).collect()
    }

    /// Redraws a generated market's next event from its current state.
    fn reschedule_gen(&mut self, market: MarketId, now_us: Us) {
        let ours = self.ours(market);
        let Some(generator) = &mut self.generator else { return };
        let now_ms = now_us.div_euclid(1000);
        let Some(fair) = generator.fair(market, now_ms, &self.lead_cf) else { return };
        let (rate, _) = generator.rate(market, now_ms, fair, &ours);
        if let Some(at) = generator.next_at(market, now_us, rate) {
            let epoch = generator.epoch(market);
            self.schedule(at, Scheduled::Gen(market, epoch));
        }
    }

    /// A generated market's event fires.
    fn generate(&mut self, market: MarketId, epoch: u64, now_us: Us) {
        // Held reductions of earlier milliseconds are cancels by now: our queue positions
        // must include them before the generator allocates a trade against them.
        self.exchange.advance(now_us.div_euclid(1000));
        let ours = self.ours(market);
        let Some(generator) = &mut self.generator else { return };
        if generator.epoch(market) != epoch {
            return; // superseded by a state change
        }
        let now_ms = now_us.div_euclid(1000);
        let Some(fair) = generator.fair(market, now_ms, &self.lead_cf) else { return };
        let records = generator.step(market, now_us, fair, &ours);
        for mut body in records {
            match &mut body {
                Body::Delta { m, .. } | Body::Trade { m, .. } => *m = market,
                _ => {}
            }
            self.world(Item { world_us: now_us, recorded_us: None, ex_ms: now_ms, body, register: None });
        }
        self.reschedule_gen(market, now_us);
    }

    fn check_seq(&mut self, sid: u32, seq: u64) {
        // sid 0: a sequence-free source (tape datasets).
        if sid == 0 {
            return;
        }
        if let Some(previous) = self.last_seq.insert(sid, seq) {
            if seq != previous + 1 {
                self.darken_sid(sid);
                // The strategy's view loses those books too (in order, on the Kalshi lane).
                let at = self.world_now.max(self.last_delivery[0]);
                self.last_delivery[0] = at;
                self.deliveries[0].push_back(Pending { at, ex_ms: at.div_euclid(1000), body: Body::SubEnd { sid, seq } });
            }
        }
    }

    fn darken_sid(&mut self, sid: u32) {
        for (market, market_sid) in self.market_sid.iter().enumerate() {
            if *market_sid == sid {
                self.exchange.darken(market as MarketId);
            }
        }
    }

    /// Sends the exchange's order updates to the strategy after the response delay.
    fn flush_exchange(&mut self) {
        for (ex_ms, update) in std::mem::take(&mut self.exchange.out) {
            // Never before the exchange's own present (some stamps run on other clocks).
            let at = self.response_at((ex_ms * 1000).max(self.world_now));
            if let OrderUpdate::Fill(fill) = &update {
                let index = self.fills.len();
                let ticker = self.registry.tickers[fill.market as usize].clone();
                self.fills.push(FillRecord { fill: fill.clone(), ticker, delivered_us: at, mid_after: [None; 3], settled_yes: None });
                self.fill_index.entry(fill.id).or_default().push(index);
                for (horizon, offset) in MARKOUTS_US.iter().enumerate() {
                    self.probes.push(Reverse((fill.exchange_ms * 1000 + offset, index, horizon)));
                }
            }
            self.schedule(at, Scheduled::Update(update));
        }
    }

    /// Exchange messages reach the strategy in order (one connection): delays are drawn
    /// per message, but a later message never overtakes an earlier one.
    fn response_at(&mut self, exchange_us: Us) -> Us {
        let at = self.cfg.latency.response(exchange_us).max(self.last_response);
        self.last_response = at;
        at
    }

    fn run_probes(&mut self, now: Us) {
        while let Some(Reverse((at, index, horizon))) = self.probes.peek().copied() {
            if at > now {
                break;
            }
            self.probes.pop();
            let market = self.fills[index].fill.market as usize;
            let world = &self.exchange.markets[market];
            // After close the book is cleared; the settlement markout covers that case.
            let open = self.registry.metas[market].close_ms.is_none_or(|close| at < close * 1000);
            if world.valid && open {
                self.fills[index].mid_after[horizon] = world.book.mid();
            }
        }
    }

    fn settle(&mut self, market: MarketId, yes_won: bool, source: SettleSource, at: Us) {
        let slot = &mut self.settled[market as usize];
        if slot.is_some() {
            return;
        }
        *slot = Some((yes_won, source));
        self.exchange.close_market(market, at.div_euclid(1000));
        self.flush_exchange();
        let (position, payout) = self.exchange.settle(market, yes_won);
        let cash_after = self.exchange.account.cash;
        for record in self.fills.iter_mut().filter(|record| record.fill.market == market) {
            record.settled_yes = Some(yes_won);
        }
        let deliver_at = self.response_at(at);
        self.schedule(deliver_at, Scheduled::Settled(Settlement { market, yes_won, position, payout, source, cash_after }));
    }

    /// Recomputes a result from the recorded CF prints when Kalshi's is not recorded.
    fn recompute(&self, market: MarketId) -> Option<bool> {
        let meta = &self.registry.metas[market as usize];
        let (close, decimals, rule) = (meta.close_ms?, meta.decimals?, meta.rule?);
        let index = self.registry.index_id(meta.index_id.as_deref()?)?;
        let value = self.world_cf.get(index as usize)?.settlement(close, decimals)?;
        Some(rule_yes(rule, value))
    }

    fn scheduled(&mut self, now: Us, what: Scheduled) {
        match what {
            Scheduled::Gen(market, epoch) => self.generate(market, epoch, now),
            Scheduled::GenTick => {
                let now_ms = now.div_euclid(1000);
                let mut open: Vec<MarketId> = self.generator.as_ref().map(|generator| generator.markets.iter().filter(|(_, gen)| gen.close_ms > now_ms).map(|(market, _)| *market).collect()).unwrap_or_default();
                open.sort_unstable();
                for market in &open {
                    self.reschedule_gen(*market, now);
                }
                if open.is_empty() {
                    self.gen_ticking = false;
                } else {
                    self.schedule(now + 1_000_000, Scheduled::GenTick);
                }
            }
            Scheduled::Arrive(id, request) => {
                self.exchange.expire(now.div_euclid(1000));
                let market = request.market;
                self.exchange.arrive(id, request, now.div_euclid(1000));
                // A generated book loses what we took (no overlay needed), and its flow
                // reacts to our new order.
                if self.generator.as_ref().is_some_and(|generator| generator.is_generated(market)) {
                    let taken: Vec<(qhsim_core::book::Side, qhsim_core::units::Px, qhsim_core::units::Qty)> = self
                        .exchange
                        .out
                        .iter()
                        .filter_map(|(_, update)| match update {
                            OrderUpdate::Fill(fill) if fill.taker && fill.market == market => Some((fill.side.opposite(), fill.px, fill.qty)),
                            _ => None,
                        })
                        .collect();
                    let mut records = Vec::new();
                    if let Some(generator) = &mut self.generator {
                        for (side, px, qty) in taken {
                            records.extend(generator.taken(market, side, px, qty));
                        }
                    }
                    // What we took leaves the world's book through ordinary deltas (not an
                    // overlay waiting for the recording to show it: there is no recording).
                    self.exchange.clear_consumed(market);
                    self.flush_exchange();
                    for mut body in records {
                        if let Body::Delta { m, .. } = &mut body {
                            *m = market;
                        }
                        self.world(Item { world_us: now, recorded_us: None, ex_ms: now.div_euclid(1000), body, register: None });
                    }
                    self.reschedule_gen(market, now);
                }
                self.flush_exchange();
            }
            Scheduled::CancelArrive(id) => {
                self.exchange.expire(now.div_euclid(1000));
                let market = self.exchange.orders.get(&id).map(|order| order.req.market);
                self.exchange.cancel(id, now.div_euclid(1000), CancelReason::Requested);
                if let Some(market) = market.filter(|market| self.generator.as_ref().is_some_and(|generator| generator.is_generated(*market))) {
                    self.reschedule_gen(market, now);
                }
                self.flush_exchange();
            }
            Scheduled::Close(market) => {
                self.exchange.close_market(market, now.div_euclid(1000));
                self.flush_exchange();
            }
            Scheduled::SettleFallback(market) => {
                if self.settled[market as usize].is_none() {
                    let meta = &self.registry.metas[market as usize];
                    if let Some(yes) = meta.result_yes {
                        self.settle(market, yes, SettleSource::KalshiRecorded, now);
                    } else if let Some(yes) = self.recompute(market) {
                        self.settle(market, yes, SettleSource::Recomputed, now);
                    }
                }
            }
            Scheduled::Probe => {
                let mut orders: Vec<_> = self.exchange.orders.values().map(|order| (order.id, order.ahead, order.remaining, order.req.px)).collect();
                orders.sort_by_key(|order| order.0);
                self.probe_snapshots.push(ProbeSnapshot { at_us: now, orders });
            }
            Scheduled::Update(update) => {
                self.apply_update(&update);
                self.call(now, |strategy, ctx| strategy.on_order(&update, ctx));
            }
            Scheduled::Settled(settlement) => {
                self.account_view.cash = settlement.cash_after;
                self.account_view.positions.remove(&settlement.market);
                self.call(now, |strategy, ctx| strategy.on_settlement(&settlement, ctx));
            }
            Scheduled::Timer(tag) => self.call(now, |strategy, ctx| strategy.on_timer(tag, ctx)),
        }
    }

    /// The strategy's account view follows delivered updates only.
    fn apply_update(&mut self, update: &OrderUpdate) {
        match update {
            OrderUpdate::Accepted { id, .. } => {
                self.orders.accepted += 1;
                if let Some(order) = self.account_view.open.get_mut(id) {
                    order.accepted = true;
                }
            }
            OrderUpdate::Rejected { id, reason } => {
                *self.orders.rejected.entry(format!("{reason:?}")).or_default() += 1;
                if self.cfg.trace {
                    if let Some(order) = self.account_view.open.get(id) {
                        let market = order.req.market as usize;
                        let view = &self.view.books[market].book;
                        let world = &self.exchange.markets[market].book;
                        self.trace.push(format!(
                            "{} REJECT {reason:?} {} {:?} @ {} · view bid/ask {:?}/{:?} · exchange now {:?}/{:?}",
                            qhsim_core::time::utc_stamp(self.world_now.div_euclid(1000)),
                            self.registry.tickers[market],
                            order.req.side,
                            order.req.px,
                            view.best_bid(),
                            view.best_ask(),
                            world.best_bid(),
                            world.best_ask()
                        ));
                    }
                }
                self.account_view.open.remove(id);
            }
            OrderUpdate::Fill(fill) => {
                let position = self.account_view.positions.entry(fill.market).or_default();
                match fill.side {
                    qhsim_core::book::Side::Bid => *position += fill.qty,
                    qhsim_core::book::Side::Ask => *position -= fill.qty,
                }
                self.account_view.fees += fill.fee;
                if let Some(order) = self.account_view.open.get_mut(&fill.id) {
                    order.filled += fill.qty;
                    if order.filled >= order.req.qty {
                        self.account_view.open.remove(&fill.id);
                    }
                }
                // Cash as of this fill (updates arrive in order, so this is never ahead).
                self.account_view.cash = fill.cash_after;
            }
            OrderUpdate::Cancelled { id, reason, .. } => {
                *self.orders.cancelled.entry(format!("{reason:?}")).or_default() += 1;
                self.account_view.open.remove(id);
            }
            OrderUpdate::CancelTooLate { id } => {
                self.orders.cancel_too_late += 1;
                self.account_view.open.remove(id);
            }
        }
    }

    /// Market data reaches the strategy.
    fn deliver(&mut self, pending: Pending) {
        let now = pending.at;
        let exchange_ms = pending.ex_ms;
        // Fallback when a recording lacks the announcement: 5 s after open.
        if let Body::Snapshot { m, .. } | Body::Delta { m, .. } | Body::Trade { m, .. } = &pending.body {
            let market = *m as usize;
            if self.registry.public[market].rule.is_none() {
                if let (Some(open), Some(rule)) = (self.registry.metas[market].open_ms, self.registry.metas[market].rule) {
                    if now >= (open + 5_000) * 1000 {
                        self.registry.public[market].rule = Some(rule);
                    }
                }
            }
        }
        match pending.body {
            Body::Snapshot { m, bids, asks, .. } => {
                let view = &mut self.view.books[m as usize];
                view.book.set(&bids, &asks);
                view.valid = true;
                view.updated_us = now;
                self.call(now, |strategy, ctx| strategy.on_event(&Event::Book { market: m, exchange_ms }, ctx));
            }
            Body::Delta { m, sid, side, px, dq, .. } => {
                let view = &mut self.view.books[m as usize];
                if !view.valid {
                    return;
                }
                if view.book.apply(side, px, dq).is_err() {
                    view.valid = false;
                    if std::env::var_os("KALSIM_DEBUG").is_some() {
                        eprintln!("view broke: market {} sid {sid} {side:?} {px} {dq} at {} generated={}", self.registry.tickers[m as usize], qhsim_core::time::utc_stamp(now / 1000), self.generator.as_ref().is_some_and(|g| g.is_generated(m)));
                    }
                    return;
                }
                view.updated_us = now;
                self.call(now, |strategy, ctx| strategy.on_event(&Event::Book { market: m, exchange_ms }, ctx));
            }
            Body::Trade { m, taker_yes, px, q, .. } => {
                self.call(now, |strategy, ctx| strategy.on_event(&Event::Trade { market: m, taker_yes, px, qty: q, exchange_ms }, ctx));
            }
            Body::Cf { i, src_ms, v, .. } => {
                self.view.ensure_index(i);
                self.view.index[i as usize].insert(src_ms, v);
                let newer = self.view.index_last[i as usize].is_none_or(|(at, ..)| src_ms > at);
                if newer {
                    self.view.index_last[i as usize] = Some((src_ms, v, now));
                }
                // Bounded memory: keep three hours of prints.
                if self.view.index[i as usize].len() > 12_000 {
                    self.view.index[i as usize].prune_before(src_ms - 3 * 3_600_000);
                }
                self.call(now, |strategy, ctx| strategy.on_event(&Event::Index { index: i, src_ms, value: v }, ctx));
            }
            Body::Spot { venue, s, kind, px, bid, ask, q } => {
                self.view.spot.insert((venue, s), SpotQuote { px, bid, ask, exchange_ms, delivered_us: now });
                self.call(now, |strategy, ctx| strategy.on_event(&Event::Spot { venue, symbol: s, kind, px, bid, ask, qty: q, exchange_ms }, ctx));
            }
            Body::Life { m, what } => {
                // A strike becomes public when Kalshi announces it.
                if let Life::Strike { strike_type, floor, cap } = &what {
                    if let Some(rule) = Rule::from_kalshi(strike_type, *floor, *cap) {
                        self.registry.public[m as usize].rule = Some(rule);
                    }
                }
                self.call(now, |strategy, ctx| strategy.on_event(&Event::Lifecycle { market: m, what: &what }, ctx));
            }
            Body::Reset => {
                for (market, view) in self.view.books.iter_mut().enumerate() {
                    if !self.generator.as_ref().is_some_and(|generator| generator.is_generated(market as MarketId)) {
                        view.valid = false;
                    }
                }
                self.call(now, |strategy, ctx| strategy.on_event(&Event::Dark, ctx));
            }
            Body::SubEnd { sid, .. } => {
                for (market, market_sid) in self.market_sid.iter().enumerate() {
                    if *market_sid == sid {
                        self.view.books[market].valid = false;
                    }
                }
            }
            _ => {}
        }
    }

    /// Runs a strategy callback at `now` and schedules what it asked for.
    fn call(&mut self, now: Us, f: impl FnOnce(&mut dyn Strategy, &mut Ctx)) {
        {
            let mut ctx = Ctx {
                now_us: now,
                view: &self.view,
                registry: &self.registry,
                account: &self.account_view,
                actions: &mut self.actions,
                next_order: &mut self.next_order,
                trace: &mut self.trace,
                tracing: self.cfg.trace,
            };
            f(&mut *self.strategy, &mut ctx);
        }
        for action in std::mem::take(&mut self.actions) {
            match action {
                Action::Place(id, request) => {
                    self.orders.placed += 1;
                    self.account_view.open.insert(id, OpenOrder { id, req: request.clone(), filled: 0, accepted: false, cancel_sent: false });
                    let at = (now + self.cfg.latency.compute_us + self.cfg.latency.entry()).max(self.last_entry);
                    self.last_entry = at;
                    self.schedule(at, Scheduled::Arrive(id, request));
                }
                Action::Cancel(id) => {
                    if let Some(order) = self.account_view.open.get_mut(&id) {
                        order.cancel_sent = true;
                    }
                    let at = (now + self.cfg.latency.compute_us + self.cfg.latency.entry()).max(self.last_entry);
                    self.last_entry = at;
                    self.schedule(at, Scheduled::CancelArrive(id));
                }
                Action::Timer(at, tag) => self.schedule(at, Scheduled::Timer(tag)),
            }
        }
    }

    fn finish(self) -> RunResult {
        let mut markets = Vec::new();
        let mut unsettled_cost = Decimal::ZERO;
        let mut ids: Vec<&MarketId> = self.exchange.account.positions.keys().collect();
        ids.sort();
        for market in ids {
            let position = &self.exchange.account.positions[market];
            let settled = self.settled[*market as usize];
            if !position.settled {
                unsettled_cost += position.cash_flow + position.fees;
            }
            markets.push(MarketResult {
                ticker: self.registry.tickers[*market as usize].clone(),
                close_ms: self.registry.metas[*market as usize].close_ms,
                yes_won: settled.map(|(yes, _)| yes),
                source: settled.map(|(_, source)| source),
                net_at_settle: position.net,
                cash_flow: position.cash_flow,
                fees: position.fees,
                payout: position.payout,
                pnl: if position.settled { position.pnl() } else { Decimal::ZERO },
                contracts_traded: position.contracts_traded,
            });
        }
        RunResult {
            periods: self.cfg.periods.clone(),
            queue: self.cfg.queue.label(),
            seed: self.cfg.seed,
            multi_seed: false,
            latency: self.cfg.latency.profile.label(),
            latency_provenance: self.cfg.latency.provenance().to_owned(),
            scenario: self.cfg.scenario.label(),
            records: self.records,
            hours: self.hours,
            fills: self.fills,
            markets,
            orders: self.orders,
            exchange: self.exchange.stats.clone(),
            start_cash: self.cfg.start_cash,
            end_cash: self.exchange.account.cash,
            fees: self.exchange.account.fees,
            unsettled_cost,
            strategy: self.strategy.summary(),
            footprints: FootprintStats { left_contracts: self.footprints.values().map(|left| left.abs()).sum(), ..self.footprint_stats },
            probes: self.probe_snapshots,
            reactive: self.cfg.reactive.as_ref().map(|reactive| reactive.label.clone()),
            synthetic: self.cfg.synthetic.as_ref().map(|synthetic| synthetic.spec.label()),
            generated: self.generator.as_ref().map(|generator| generator.stats.clone()),
            trace: self.trace,
        }
    }
}

fn rule_yes(rule: Rule, value: qhsim_core::units::E10) -> bool {
    rule.yes(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outage_windows_hold_deliveries_until_they_end() {
        // 6 stalls per hour of 20 s over 100 hours: about 600, each 20 s long, sorted.
        let windows = outage_windows(6.0, 20.0, 0, 100 * 3_600_000_000, 1, 21);
        assert!((500..700).contains(&windows.len()), "{}", windows.len());
        assert!(windows.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        assert!(windows.iter().all(|(start, end)| end - start == 20_000_000));
        assert!(outage_windows(0.0, 20.0, 0, 3_600_000_000, 1, 21).is_empty());
        // A delivery inside a window waits for its end; outside it is untouched.
        let windows = [(10, 20), (50, 60)];
        assert_eq!(in_window(&windows, 9), None);
        assert_eq!(in_window(&windows, 10), Some(20));
        assert_eq!(in_window(&windows, 19), Some(20));
        assert_eq!(in_window(&windows, 20), None);
        assert_eq!(in_window(&windows, 55), Some(60));
        assert_eq!(in_window(&windows, 70), None);
    }
}
