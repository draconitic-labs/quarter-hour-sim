//! Reads a dataset's store files for a period as one stream with run-wide ids.

use std::{collections::HashMap, path::{Path, PathBuf}};

use qhsim_core::{
    market::MarketMeta,
    store::{dataset_files, Body, Reader},
};

use super::{
    strategy::Registry,
    types::{MarketId, Us},
};

/// A stretch of recorded time from one dataset (hour-aligned).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Period {
    pub dataset: String,
    pub from_ms: i64,
    pub to_ms: i64,
}

pub struct Item {
    /// Exchange-side processing time (monotone within the stream).
    pub world_us: Us,
    /// Faithful local arrival, when the dataset has one.
    pub recorded_us: Option<Us>,
    pub ex_ms: i64,
    /// The record, with run-wide market/index/symbol ids.
    pub body: Body,
    /// A followed market not registered yet: the world registers it when it reaches this
    /// record (the body's market id is `PENDING` until then). Records are read ahead of
    /// the world, and a market must not become visible before its first record happens.
    pub register: Option<String>,
}

/// Placeholder market id of a record whose market the world has yet to register.
pub const PENDING: MarketId = MarketId::MAX;

pub struct Feed {
    files: Vec<PathBuf>,
    next_file: usize,
    reader: Option<Reader>,
    trusted: bool,
    /// Per market of the open file: whether the strategy follows it (None: not asked yet)
    /// and its run-wide id once registered.
    markets: Vec<Option<bool>>,
    ids: Vec<Option<MarketId>>,
    names: Vec<String>,
    indices: Vec<u16>,
    symbols: Vec<u16>,
    last_world_us: Us,
    last_hour: Option<i64>,
    pub records: u64,
    pub skipped: u64,
    pub hours: usize,
}

impl Feed {
    pub fn open(store: &Path, period: &Period) -> anyhow::Result<Self> {
        let files: Vec<PathBuf> = dataset_files(store, &period.dataset)?
            .into_iter()
            .filter(|path| hour_of(path).is_some_and(|hour| hour + 3_600_000 > period.from_ms && hour < period.to_ms))
            .collect();
        anyhow::ensure!(!files.is_empty(), "no store hours for {} in the requested period", period.dataset);
        let hours = files.len();
        Ok(Self { files, next_file: 0, reader: None, trusted: false, markets: Vec::new(), ids: Vec::new(), names: Vec::new(), indices: Vec::new(), symbols: Vec::new(), last_world_us: i64::MIN, last_hour: None, records: 0, skipped: 0, hours })
    }

    /// Maps the newly opened file's tables onto run-wide ids. Markets are registered only
    /// when their first record is reached: a file's header lists every market recorded
    /// anywhere in its hour, and a market appearing in the run before its time would say
    /// which markets get recorded later (e.g. the strikes a bot picks late in the hour).
    fn adopt(&mut self, registry: &mut Registry) {
        let Some(reader) = &self.reader else { return };
        self.trusted = reader.header.recv_trusted;
        self.names = reader.header.markets.clone();
        self.markets = vec![None; self.names.len()];
        self.ids = vec![None; self.names.len()];
        self.indices = reader.header.indices.iter().map(|name| registry.index(name)).collect();
        self.symbols = reader.header.symbols.iter().map(|name| registry.symbol(name)).collect();
    }

    /// The next record, or None at the end of the period.
    pub fn next(&mut self, registry: &mut Registry, known: &HashMap<String, MarketMeta>, interest: &mut dyn FnMut(&MarketMeta) -> bool) -> anyhow::Result<Option<Item>> {
        loop {
            if self.reader.is_none() {
                let Some(path) = self.files.get(self.next_file).cloned() else { return Ok(None) };
                self.next_file += 1;
                // A missing hour: nothing recorded carries over it.
                let hour = hour_of(&path);
                let broken = matches!((self.last_hour, hour), (Some(last), Some(hour)) if hour != last + 3_600_000);
                self.last_hour = hour;
                if broken {
                    self.reader = Some(Reader::open(&path)?);
                    self.adopt(registry);
                    let at = hour.unwrap_or_default();
                    self.last_world_us = self.last_world_us.max(at * 1000);
                    return Ok(Some(Item { world_us: self.last_world_us, recorded_us: None, ex_ms: at, body: Body::Reset, register: None }));
                }
                self.reader = Some(Reader::open(&path)?);
                self.adopt(registry);
                continue;
            }
            let Some(rec) = self.reader.as_mut().and_then(|reader| reader.next_rec().transpose()).transpose()? else {
                self.reader = None;
                continue;
            };
            let mut register: Option<String> = None;
            let mut map = |m: u32, feed: &mut Self| -> Option<MarketId> {
                let index = m as usize;
                if let Some(id) = *feed.ids.get(index)? {
                    return Some(id);
                }
                let ticker = &feed.names[index];
                let followed = match feed.markets[index] {
                    Some(followed) => followed,
                    None => {
                        let meta = known.get(ticker).cloned().unwrap_or_else(|| MarketMeta::new(ticker));
                        let followed = registry.market_id(ticker).is_some() || interest(&super::strategy::public_meta(&meta));
                        feed.markets[index] = Some(followed);
                        followed
                    }
                };
                if !followed {
                    return None;
                }
                match registry.market_id(ticker) {
                    Some(id) => {
                        feed.ids[index] = Some(id);
                        Some(id)
                    }
                    None => {
                        register = Some(ticker.clone());
                        Some(PENDING)
                    }
                }
            };
            let body = match rec.body {
                Body::Snapshot { m, sid, seq, bids, asks } => match map(m, self) {
                    Some(m) => Body::Snapshot { m, sid, seq, bids, asks },
                    None => Body::Seq { sid, seq },
                },
                Body::Delta { m, sid, seq, side, px, dq } => match map(m, self) {
                    Some(m) => Body::Delta { m, sid, seq, side, px, dq },
                    None => Body::Seq { sid, seq },
                },
                Body::Trade { m, sid, seq, taker_yes, px, q } => match map(m, self) {
                    Some(m) => Body::Trade { m, sid, seq, taker_yes, px, q },
                    None => Body::Seq { sid, seq },
                },
                Body::Life { m, what } => match map(m, self) {
                    Some(m) => Body::Life { m, what },
                    None => {
                        self.skipped += 1;
                        continue;
                    }
                },
                Body::Cf { i, src_ms, v, relay_ms } => Body::Cf { i: self.indices[i as usize], src_ms, v, relay_ms },
                Body::Spot { venue, s, kind, px, bid, ask, q } => Body::Spot { venue, s: self.symbols[s as usize], kind, px, bid, ask, q },
                Body::Note { .. } => {
                    self.skipped += 1;
                    continue;
                }
                other => other,
            };
            self.records += 1;
            // World time is Kalshi's clock: its own stamps, kept monotone (cross-channel
            // stamps can step back a millisecond; arrival order is Kalshi's send order).
            // CF and spot records carry other venues' clocks, which can run ahead of
            // Kalshi's; they are placed at the current Kalshi time instead of moving it.
            let kalshi_clock = !matches!(body, Body::Cf { .. } | Body::Spot { .. });
            let world_us = if kalshi_clock || self.last_world_us == i64::MIN { (rec.ex_ms * 1000).max(self.last_world_us) } else { self.last_world_us };
            self.last_world_us = world_us;
            let recorded_us = self.trusted.then_some(rec.recv_ms * 1000);
            return Ok(Some(Item { world_us, recorded_us, ex_ms: rec.ex_ms, body, register }));
        }
    }
}

pub fn hour_of(path: &Path) -> Option<i64> {
    let hour: i64 = path.file_stem()?.to_str()?.parse().ok()?;
    let day = path.parent()?.file_name()?.to_str()?;
    Some(qhsim_core::time::parse_rfc3339_ms(&format!("{day}T00:00:00Z"))? + hour * 3_600_000)
}
