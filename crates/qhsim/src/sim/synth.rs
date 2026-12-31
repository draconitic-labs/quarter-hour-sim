//! Synthetic markets (tier D): conditions the recordings never contained.
//!
//! - **Index paths** for the chosen coins are built together, second by second, from
//!   blocks of recorded one-second CF log-returns (all coins taken from the same recorded
//!   seconds), so co-movement across coins and volatility clustering inside a block are
//!   those of the recordings. Options scale volatility (`vol_mult`) and inject joint
//!   crashes (Poisson times; every coin falls by `drop` over `seconds`).
//! - **15-minute markets** are listed for every coin at every quarter hour, with Kalshi's
//!   strike rule (the average of the 60 prints before open, rounded to the coin's
//!   decimals), announced at open; each starts from a typical book around the fair value
//!   and is generated from then on by the fitted model (reactive engine). Settlement is
//!   recomputed from the synthetic prints with the market's own rule.
//!
//! Nothing here is evidence about real markets: it tests whether a strategy survives
//! circumstances it has not seen. Reports mark such runs tier D.

use std::collections::HashMap;
use std::sync::Arc;

use qhsim_core::{
    market::{Family, MarketMeta, PriceRange, Rule},
    settle::average_rounded,
    store::{dataset_files, Body, Life, Reader},
    units::{E10, E10_SCALE},
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use super::{feed::Item, strategy::Registry};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthSpec {
    pub start_ms: i64,
    pub hours: i64,
    pub coins: Vec<String>,
    pub vol_mult: f64,
    /// (crashes per hour, total drop as a fraction, seconds to fall)
    pub crash: Option<(f64, f64, f64)>,
}

impl SynthSpec {
    pub fn label(&self) -> String {
        let mut text = format!("synthetic: {} h, coins {}, volatility ×{}", self.hours, self.coins.join("/"), self.vol_mult);
        if let Some((rate, drop, seconds)) = self.crash {
            text.push_str(&format!(", crashes {rate}/h of {} % over {seconds} s", (drop * 100_000.0).round() / 1000.0));
        }
        text
    }
}

/// Recorded per-second log-returns, one row per second, one column per coin.
#[derive(Serialize, Deserialize)]
pub struct ReturnPool {
    pub coins: Vec<String>,
    pub rows: Vec<Vec<f32>>,
    /// Starting levels (the last recorded value per coin).
    pub start: Vec<f64>,
    /// Settlement decimals per coin (from recorded markets).
    pub decimals: Vec<u32>,
}

const BLOCK_S: usize = 300;

/// Builds the pool from the CF prints of the given datasets (seconds where every coin
/// printed in consecutive seconds).
pub fn build_pool(store: &std::path::Path, datasets: &[&str], coins: &[String], known: &HashMap<String, MarketMeta>) -> anyhow::Result<ReturnPool> {
    let names: Vec<String> = coins.iter().map(|coin| qhsim_core::market::index_id(coin).unwrap_or_default()).collect();
    let mut rows = Vec::new();
    let mut start = vec![0.0; coins.len()];
    for dataset in datasets {
        let mut per_second: std::collections::BTreeMap<i64, Vec<Option<f64>>> = Default::default();
        for path in dataset_files(store, dataset)? {
            let mut reader = Reader::open(&path)?;
            let indices = reader.header.indices.clone();
            while let Some(rec) = reader.next_rec()? {
                if let Body::Cf { i, src_ms, v, .. } = rec.body {
                    if let Some(column) = names.iter().position(|name| *name == indices[i as usize]) {
                        let row = per_second.entry(src_ms.div_euclid(1000)).or_insert_with(|| vec![None; coins.len()]);
                        row[column] = Some(v as f64 / E10_SCALE as f64);
                    }
                }
            }
        }
        let mut previous: Option<(i64, Vec<f64>)> = None;
        for (second, values) in per_second {
            let Some(values) = values.into_iter().collect::<Option<Vec<f64>>>() else {
                previous = None;
                continue;
            };
            if let Some((last_second, last)) = &previous {
                if second == last_second + 1 {
                    rows.push(values.iter().zip(last).map(|(now, before)| (now / before).ln() as f32).collect());
                }
            }
            start = values.clone();
            previous = Some((second, values));
        }
    }
    anyhow::ensure!(rows.len() > BLOCK_S * 4, "too few recorded seconds with all of {coins:?} printing");
    let decimals = coins
        .iter()
        .map(|coin| known.values().find(|meta| meta.coin == *coin && meta.family == Some(Family::Up15m) && meta.decimals.is_some()).and_then(|meta| meta.decimals).unwrap_or(2))
        .collect();
    Ok(ReturnPool { coins: coins.to_vec(), rows, start, decimals })
}

/// Produces the synthetic world as a stream of records, in time order.
pub struct SynthSource {
    spec: SynthSpec,
    pool: Arc<ReturnPool>,
    rng: ChaCha8Rng,
    now_s: i64,
    end_s: i64,
    level: Vec<f64>,
    block: (usize, usize),
    crashes: Vec<(i64, i64)>,
    /// Prints of the last 60 s per coin (for strikes).
    recent: Vec<std::collections::VecDeque<(i64, E10)>>,
    pending: std::collections::VecDeque<Item>,
    pub metas: HashMap<String, MarketMeta>,
    scale: HashMap<String, f32>,
}

impl SynthSource {
    pub fn new(spec: SynthSpec, pool: Arc<ReturnPool>, seed: u64, scale: HashMap<String, f32>) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        rng.set_stream(31);
        let start_s = spec.start_ms.div_euclid(1000);
        let end_s = start_s + spec.hours * 3600;
        let mut crashes = Vec::new();
        if let Some((rate, _, seconds)) = spec.crash {
            let mut at = start_s as f64;
            loop {
                at += -(1.0 - rng.gen::<f64>()).ln() / rate * 3600.0;
                if at >= end_s as f64 {
                    break;
                }
                crashes.push((at as i64, at as i64 + seconds.max(1.0) as i64));
            }
        }
        let coins = pool.coins.len();
        Self {
            level: pool.start.clone(),
            block: (0, BLOCK_S),
            rng,
            // Ten minutes of prints before the first market: the fair value needs a warm
            // volatility estimate.
            now_s: start_s - 600,
            end_s,
            crashes,
            recent: vec![Default::default(); coins],
            pending: Default::default(),
            metas: HashMap::new(),
            scale,
            spec,
            pool,
        }
    }

    pub fn next(&mut self, registry: &mut Registry) -> Option<Item> {
        loop {
            if let Some(item) = self.pending.pop_front() {
                return Some(item);
            }
            if self.now_s >= self.end_s {
                return None;
            }
            self.second(registry);
        }
    }

    /// Advances one second: index prints, then any listing/announcement due.
    fn second(&mut self, registry: &mut Registry) {
        let t = self.now_s;
        self.now_s += 1;
        // Index step from the current block.
        if self.block.1 >= BLOCK_S {
            self.block = (self.rng.gen_range(0..self.pool.rows.len() - BLOCK_S), 0);
        }
        let row = &self.pool.rows[self.block.0 + self.block.1];
        self.block.1 += 1;
        let crash = self.spec.crash.map(|(_, drop, seconds)| (drop, seconds));
        for (coin, ret) in row.iter().enumerate() {
            let mut step = f64::from(*ret) * self.spec.vol_mult;
            if let Some((drop, seconds)) = crash {
                if self.crashes.iter().any(|(from, to)| t >= *from && t < *to) {
                    step += (1.0 - drop).ln() / seconds.max(1.0);
                }
            }
            self.level[coin] *= step.exp();
        }
        let ms = t * 1000;
        for coin in 0..self.pool.coins.len() {
            let name = qhsim_core::market::index_id(&self.pool.coins[coin]).unwrap_or_default();
            let index = registry.index(&name);
            let value = (self.level[coin] * E10_SCALE as f64).round() as E10;
            self.recent[coin].push_back((ms, value));
            while self.recent[coin].front().is_some_and(|(at, _)| *at < ms - 61_000) {
                self.recent[coin].pop_front();
            }
            self.pending.push_back(Item { world_us: ms * 1000, recorded_us: None, ex_ms: ms, body: Body::Cf { i: index, src_ms: ms, v: value, relay_ms: ms }, register: None });
        }
        // A quarter hour begins: list and open each coin's 15-minute market.
        let open_ms = (t + 1) * 1000;
        if open_ms % 900_000 == 0 && open_ms >= self.spec.start_ms && t + 1 < self.end_s {
            for coin in 0..self.pool.coins.len() {
                self.list(registry, coin, open_ms);
            }
        }
    }

    fn list(&mut self, registry: &mut Registry, coin: usize, open_ms: i64) {
        let name = &self.pool.coins[coin];
        let decimals = self.pool.decimals[coin];
        let window: Vec<E10> = self.recent[coin].iter().filter(|(at, _)| *at >= open_ms - 60_000 && *at < open_ms).map(|(_, v)| *v).collect();
        if window.len() != 60 {
            return;
        }
        let strike = average_rounded(window.iter().map(|v| i128::from(*v)).sum(), 60, decimals);
        let close = open_ms + 900_000;
        let series = format!("KX{name}15M");
        let ticker = format!("{series}-SYN{close}-00");
        let mut meta = MarketMeta::new(&ticker);
        meta.series = series.clone();
        meta.event = format!("{series}-SYN{close}");
        meta.family = Some(Family::Up15m);
        meta.coin = name.clone();
        meta.index_id = qhsim_core::market::index_id(name);
        meta.open_ms = Some(open_ms);
        meta.close_ms = Some(close);
        meta.rule = Some(Rule::AtLeast(strike));
        meta.decimals = Some(decimals);
        meta.price_ranges = vec![PriceRange { start: 0, end: 1000, step: 10 }, PriceRange { start: 1000, end: 9000, step: 100 }, PriceRange { start: 9000, end: 10_000, step: 10 }];
        meta.note_source("synthetic");
        self.metas.insert(ticker.clone(), meta.clone());
        let known: HashMap<String, MarketMeta> = std::iter::once((ticker.clone(), meta)).collect();
        let m = registry.market(&ticker, &known);
        // Kalshi announces the strike at open; a typical book appears around 50¢ (the
        // strike is the current average, so the fair value starts near one half).
        let scale = (self.scale.get(&series).copied().unwrap_or(50.0) * 100.0) as i64;
        let bids: Vec<(i64, i64)> = (0..6).map(|k| (4900 - 100 * k, scale.max(100))).collect();
        let asks: Vec<(i64, i64)> = (0..6).map(|k| (5100 + 100 * k, scale.max(100))).collect();
        let at = open_ms * 1000;
        self.pending.push_back(Item { world_us: at, recorded_us: None, ex_ms: open_ms, body: Body::Life { m, what: Life::Strike { strike_type: "greater_or_equal".into(), floor: Some(strike), cap: None } }, register: None });
        self.pending.push_back(Item { world_us: at, recorded_us: None, ex_ms: open_ms, body: Body::Snapshot { m, sid: crate::gen::generator::GEN_SID, seq: 0, bids, asks }, register: None });
    }
}

pub fn pool_path(store: &std::path::Path) -> std::path::PathBuf {
    store.join("calib").join("returns.bin")
}

pub fn save_pool(store: &std::path::Path, pool: &ReturnPool) -> anyhow::Result<()> {
    let path = pool_path(store);
    let bytes = bincode::serialize(pool)?;
    std::fs::write(path.with_extension("bin.partial"), zstd::stream::encode_all(&bytes[..], 3)?)?;
    std::fs::rename(path.with_extension("bin.partial"), &path)?;
    Ok(())
}

pub fn load_pool(store: &std::path::Path) -> anyhow::Result<ReturnPool> {
    let path = pool_path(store);
    if !path.exists() {
        return Ok(starter_pool());
    }
    let bytes = zstd::stream::decode_all(std::fs::File::open(path)?)?;
    Ok(bincode::deserialize(&bytes)?)
}

/// Made-up returns, used until `qhsim calibrate returns` has read your own recordings: two
/// days of one-second moves with fat tails (Student t, 4 degrees of freedom), volatility
/// that drifts over minutes, and one factor shared by every coin.
fn starter_pool() -> ReturnPool {
    // Coin, settlement decimals, starting level, volatility per second, weight on the shared factor.
    const COINS: [(&str, u32, f64, f64, f64); 7] = [
        ("BTC", 2, 60_000.0, 0.8e-4, 0.85),
        ("ETH", 2, 2_000.0, 1.2e-4, 0.8),
        ("SOL", 4, 100.0, 1.4e-4, 0.75),
        ("XRP", 5, 1.5, 1.3e-4, 0.7),
        ("DOGE", 5, 0.1, 1.6e-4, 0.7),
        ("BNB", 3, 700.0, 0.9e-4, 0.65),
        ("HYPE", 4, 40.0, 2.0e-4, 0.5),
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(15);
    let mut normal = move || (-2.0 * (1.0 - rng.gen::<f64>()).ln()).sqrt() * (std::f64::consts::TAU * rng.gen::<f64>()).cos();
    let mut log_vol = 0.0f64;
    let rows = (0..48 * 3600)
        .map(|_| {
            log_vol = 0.999 * log_vol + 0.02 * normal();
            let chi: f64 = (0..4).map(|_| normal().powi(2)).sum::<f64>() / 4.0;
            // Unit variance: a t with 4 degrees of freedom has variance 2.
            let common = log_vol.exp() / (2.0 * chi.max(0.02)).sqrt();
            let shared = normal();
            COINS.iter().map(|(.., vol, weight)| (vol * common * (weight * shared + (1.0 - weight * weight).sqrt() * normal())) as f32).collect()
        })
        .collect();
    ReturnPool { coins: COINS.iter().map(|coin| coin.0.to_owned()).collect(), rows, start: COINS.iter().map(|coin| coin.2).collect(), decimals: COINS.iter().map(|coin| coin.1).collect() }
}
