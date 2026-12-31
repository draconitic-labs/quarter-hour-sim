//! Raw recordings → the compact event store.
//!
//! Datasets (each kept separately; a replay chooses one per period):
//!
//! | dataset | source | receive times |
//! |---|---|---|
//! | `harvest` | the Harvest bot's journal, `raw/bot` | faithful |
//! | `rec` | `qhsim-recorder`, `raw/recorder` | faithful |
//! | `aug15m` | the Python all-15-minute recorder, `raw/all-15m` | not faithful (it can run seconds behind) |
//! | `bf` | `qhsim-recorder backfill`, `raw/backfill`: past hourly markets, minute candles and trades, no depth | none (exchange stamps only) |
//!
//! Every Kalshi frame keeps its subscription id and sequence number; control frames that
//! consume a sequence number are kept as `Seq`; subscription starts and connection
//! boundaries become `SubStart` / `Reset`, so the verifier and the replay engine can tell
//! exactly when a book is trustworthy. Market metadata found anywhere (listings, lifecycle
//! frames, bot notes) is written next to each hour as `<HH>.meta.json`.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    io::BufRead,
    path::{Path, PathBuf},
};

use qhsim_core::{
    book::Side,
    market::{parse_price_ranges, parse_rounding_decimals, MarketMeta, Rule},
    store::{hour_file, Body, Channel, Header, Life, Rec, SpotKind, Venue, Writer, STORE_VERSION},
    time::parse_rfc3339_ms,
    units::{f64_to_e10, parse_e10, parse_px, parse_qty, E10},
};
use serde::{Deserialize, Serialize};
use serde_json::{value::RawValue, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// `{"r":…,"s":…,"f"|"n":…}` lines (the Harvest bot and qhsim-recorder).
    Journal,
    /// The August Python recorder's envelopes.
    August,
    /// Backfilled past hourly events (`<series>/<event>.json.zst`: listings, one-minute
    /// candles, trade tape). No depth: a "tape" dataset.
    Backfill,
}

#[derive(Debug, Clone)]
pub struct Dataset {
    pub name: &'static str,
    pub root: PathBuf,
    pub format: Format,
    pub recv_trusted: bool,
}

/// The datasets a store can hold. Raw recordings go under `<store>/raw/`.
pub fn datasets(store: &Path) -> Vec<Dataset> {
    let raw = store.join("raw");
    vec![
        Dataset { name: "harvest", root: raw.join("bot"), format: Format::Journal, recv_trusted: true },
        Dataset { name: "rec", root: raw.join("recorder"), format: Format::Journal, recv_trusted: true },
        Dataset { name: "aug15m", root: raw.join("all-15m"), format: Format::August, recv_trusted: false },
        Dataset { name: "bf", root: raw.join("backfill"), format: Format::Backfill, recv_trusted: false },
    ]
}

/// Hours of data before close fetched per backfilled event (`qhsim-recorder backfill`).
const BACKFILL_WINDOW_H: i64 = 2;
/// Displayed size given to a backfilled candle's top of book (it has no depth).
const TAPE_NOMINAL_QTY: i64 = 100;

/// One output hour and the source files (in order) that make it.
#[derive(Debug, Clone)]
pub struct Unit {
    pub hour_ms: i64,
    pub sources: Vec<PathBuf>,
}

/// Finds a dataset's complete source hours. Journals: `YYYY-MM-DD/HH.jsonl.zst` (the live
/// hour is still plain `.jsonl` and is skipped). August: `YYYY-MM-DD/HHMM[-NNN].jsonl` or `YYYY-MM-DD/HH.jsonl.zst`
/// parts, ordered by their first `record_sequence`.
pub fn units(dataset: &Dataset) -> anyhow::Result<Vec<Unit>> {
    let mut by_hour: BTreeMap<i64, Vec<PathBuf>> = BTreeMap::new();
    if !dataset.root.exists() {
        return Ok(Vec::new());
    }
    if dataset.format == Format::Backfill {
        // An event's data spans up to BACKFILL_WINDOW_H hours before its close (the
        // ticker's date code gives the close): it feeds each of those hours.
        for series in std::fs::read_dir(&dataset.root)?.flatten() {
            if !series.path().is_dir() {
                continue;
            }
            for file in std::fs::read_dir(series.path())?.flatten() {
                let name = file.file_name().to_string_lossy().to_string();
                let Some(event) = name.strip_suffix(".json.zst") else { continue };
                let Some(close) = event.split('-').nth(1).and_then(qhsim_core::time::event_code_close_ms) else { continue };
                let last_hour = (close - 1).div_euclid(3_600_000) * 3_600_000;
                for back in 0..BACKFILL_WINDOW_H {
                    let hour = last_hour - back * 3_600_000;
                    if hour + 3_600_000 > close - BACKFILL_WINDOW_H * 3_600_000 {
                        by_hour.entry(hour).or_default().push(file.path());
                    }
                }
            }
        }
        return Ok(by_hour.into_iter().map(|(hour_ms, mut sources)| {
            sources.sort();
            Unit { hour_ms, sources }
        }).collect());
    }
    for day in std::fs::read_dir(&dataset.root)?.flatten() {
        let day_name = day.file_name().to_string_lossy().to_string();
        let Some(day_ms) = parse_rfc3339_ms(&format!("{day_name}T00:00:00Z")) else { continue };
        for file in std::fs::read_dir(day.path())?.flatten() {
            let name = file.file_name().to_string_lossy().to_string();
            let hour = match dataset.format {
                Format::Journal => name.strip_suffix(".jsonl.zst").and_then(|hour| hour.parse::<i64>().ok()),
                Format::August => name.strip_suffix(".zst").unwrap_or(&name).strip_suffix(".jsonl").and_then(|stem| stem.get(0..2)).and_then(|hour| hour.parse::<i64>().ok()),
                Format::Backfill => None, // handled above
            };
            if let Some(hour) = hour.filter(|hour| (0..24).contains(hour)) {
                by_hour.entry(day_ms + hour * 3_600_000).or_default().push(file.path());
            }
        }
    }
    let mut units = Vec::new();
    for (hour_ms, mut sources) in by_hour {
        if dataset.format == Format::August {
            sources.sort_by_key(|path| first_record_sequence(path).unwrap_or(u64::MAX));
        }
        units.push(Unit { hour_ms, sources });
    }
    Ok(units)
}

fn first_record_sequence(path: &Path) -> Option<u64> {
    let file = std::fs::File::open(path).ok()?;
    let reader: Box<dyn std::io::Read> = if path.extension().is_some_and(|ext| ext == "zst") { Box::new(zstd::stream::Decoder::new(file).ok()?) } else { Box::new(file) };
    for line in std::io::BufReader::new(reader).lines().take(5) {
        let value: Value = serde_json::from_str(&line.ok()?).ok()?;
        if let Some(sequence) = value["record_sequence"].as_u64() {
            return Some(sequence);
        }
    }
    None
}

/// Counts kept per hour (written into the meta file; summed by `qhsim store status`).
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct IngestStats {
    pub lines: u64,
    pub records: u64,
    pub snapshots: u64,
    pub deltas: u64,
    pub trades: u64,
    pub cf: u64,
    /// CF prints with more than 10 decimals, rounded (no market here settles on those).
    pub cf_rounded: u64,
    pub spot: u64,
    pub notes: u64,
    pub resets: u64,
    pub parse_errors: u64,
    pub skipped: u64,
    pub first_error: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct HourMeta {
    pub dataset: String,
    pub hour_ms: i64,
    pub sources: Vec<String>,
    pub stats: IngestStats,
    pub markets: Vec<MarketMeta>,
}

/// Interning tables of one output file.
#[derive(Default)]
struct Tables {
    markets: HashMap<String, u32>,
    market_names: Vec<String>,
    indices: HashMap<String, u16>,
    index_names: Vec<String>,
    symbols: HashMap<String, u16>,
    symbol_names: Vec<String>,
}

impl Tables {
    fn market(&mut self, ticker: &str) -> u32 {
        if let Some(id) = self.markets.get(ticker) {
            return *id;
        }
        let id = self.market_names.len() as u32;
        self.market_names.push(ticker.to_owned());
        self.markets.insert(ticker.to_owned(), id);
        id
    }

    fn index(&mut self, name: &str) -> u16 {
        if let Some(id) = self.indices.get(name) {
            return *id;
        }
        let id = self.index_names.len() as u16;
        self.index_names.push(name.to_owned());
        self.indices.insert(name.to_owned(), id);
        id
    }

    fn symbol(&mut self, name: &str) -> u16 {
        if let Some(id) = self.symbols.get(name) {
            return *id;
        }
        let id = self.symbol_names.len() as u16;
        self.symbol_names.push(name.to_owned());
        self.symbols.insert(name.to_owned(), id);
        id
    }
}

/// Which clock a record's time comes from.
#[derive(Debug, Clone, Copy)]
enum Stamp {
    /// Kalshi's own stamp (`ts_ms`, `sending_ts_ms`).
    Kalshi(i64),
    /// Another venue's clock (CF source time, Coinbase/Kraken time).
    Venue(i64),
    /// Only the local arrival time is known.
    Local,
}

fn kalshi_stamp(ex: Option<i64>) -> Stamp {
    ex.map_or(Stamp::Local, Stamp::Kalshi)
}

struct Ctx<'w> {
    dataset: &'static str,
    trusted: bool,
    deferred: Vec<(i64, Option<i64>, Body)>,
    writer: &'w mut Writer,
    tables: Tables,
    stats: IngestStats,
    meta: HashMap<String, MarketMeta>,
    /// Highest sid seen on the current connection (0 right after a reset).
    max_sid: u64,
}

impl Ctx<'_> {
    /// Queues a record. With faithful receive times it is written at once. Without them
    /// (the August recorder ran a 15–30 s backlog), a Kalshi frame that carries no Kalshi
    /// timestamp would be stamped with that late arrival and drag the exchange clock
    /// forward; such records wait and take the stamp of the next Kalshi-stamped record,
    /// which is where they sat in Kalshi's stream. Order is preserved throughout.
    fn push(&mut self, recv_ms: i64, stamp: Stamp, body: Body) -> anyhow::Result<()> {
        if self.trusted {
            let ex = match stamp {
                Stamp::Kalshi(ex) | Stamp::Venue(ex) => ex,
                Stamp::Local => recv_ms,
            };
            return self.write(recv_ms, ex, body);
        }
        match stamp {
            Stamp::Kalshi(ex) => {
                self.flush_deferred(Some(ex))?;
                self.write(recv_ms, ex, body)
            }
            Stamp::Venue(ex) if self.deferred.is_empty() => self.write(recv_ms, ex, body),
            Stamp::Venue(ex) => {
                self.deferred.push((recv_ms, Some(ex), body));
                Ok(())
            }
            Stamp::Local => {
                self.deferred.push((recv_ms, None, body));
                if self.deferred.len() > 200_000 {
                    self.flush_deferred(None)?;
                }
                Ok(())
            }
        }
    }

    /// Writes deferred records; unstamped ones take `ex` (or their arrival if None).
    fn flush_deferred(&mut self, ex: Option<i64>) -> anyhow::Result<()> {
        for (recv, own, body) in std::mem::take(&mut self.deferred) {
            let stamp = own.or(ex).unwrap_or(recv);
            self.write(recv, stamp, body)?;
        }
        Ok(())
    }

    fn write(&mut self, recv_ms: i64, ex_ms: i64, body: Body) -> anyhow::Result<()> {
        match &body {
            Body::Snapshot { .. } => self.stats.snapshots += 1,
            Body::Delta { .. } => self.stats.deltas += 1,
            Body::Trade { .. } => self.stats.trades += 1,
            Body::Cf { .. } => self.stats.cf += 1,
            Body::Spot { .. } => self.stats.spot += 1,
            Body::Note { .. } => self.stats.notes += 1,
            Body::Reset => self.stats.resets += 1,
            _ => {}
        }
        self.stats.records += 1;
        self.writer.push(&Rec { recv_ms, ex_ms, body })
    }

    /// Interns a market and makes sure it has metadata (from its ticker at least).
    fn market(&mut self, ticker: &str) -> u32 {
        if !self.tables.markets.contains_key(ticker) {
            self.meta(ticker);
        }
        self.tables.market(ticker)
    }

    fn error(&mut self, what: String) {
        self.stats.parse_errors += 1;
        if self.stats.first_error.is_none() {
            self.stats.first_error = Some(what);
        }
    }

    fn meta(&mut self, ticker: &str) -> &mut MarketMeta {
        let dataset = self.dataset;
        self.meta.entry(ticker.to_owned()).or_insert_with(|| {
            let mut meta = MarketMeta::new(ticker);
            meta.note_source(dataset);
            meta
        })
    }

    fn reset(&mut self, recv_ms: i64) -> anyhow::Result<()> {
        self.max_sid = 0;
        self.push(recv_ms, Stamp::Local, Body::Reset)
    }
}

/// Builds one output hour. Returns its metadata (also written as `<HH>.meta.json`).
pub fn ingest_unit(store: &Path, dataset: &Dataset, unit: &Unit) -> anyhow::Result<HourMeta> {
    let path = hour_file(store, dataset.name, unit.hour_ms);
    let mut writer = Writer::create(&path)?;
    let mut ctx = Ctx { dataset: dataset.name, trusted: dataset.recv_trusted, deferred: Vec::new(), writer: &mut writer, tables: Tables::default(), stats: IngestStats::default(), meta: HashMap::new(), max_sid: 0 };
    if dataset.format == Format::Backfill {
        backfill_hour(unit, &mut ctx)?;
    }
    // Each hour starts from a clean slate: books are dark until a snapshot in this file
    // or the replay carries them over from the previous hour of the same dataset.
    for source in unit.sources.iter().filter(|_| dataset.format != Format::Backfill) {
        let reader: Box<dyn BufRead> = if source.extension().is_some_and(|ext| ext == "zst") {
            Box::new(std::io::BufReader::with_capacity(1 << 20, zstd::stream::Decoder::new(std::fs::File::open(source)?)?))
        } else {
            Box::new(std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(source)?))
        };
        for line in reader.lines() {
            // A read error (truncated or corrupt file) fails the whole hour: a short hour
            // must never be stored as if it were complete.
            let line = line.map_err(|error| anyhow::anyhow!("{}: read error {error}", source.display()))?;
            ctx.stats.lines += 1;
            if line.trim().is_empty() {
                continue;
            }
            let outcome = match dataset.format {
                Format::Journal => journal_line(&line, &mut ctx),
                Format::August => august_line(&line, &mut ctx),
                Format::Backfill => Ok(()),
            };
            if let Err(error) = outcome {
                ctx.error(format!("{}: {error:#}: {}", source.display(), line.chars().take(200).collect::<String>()));
            }
        }
    }
    ctx.flush_deferred(None)?;
    let Ctx { tables, stats, meta, .. } = ctx;
    let sources: Vec<String> = unit.sources.iter().map(|source| source.strip_prefix(&dataset.root).unwrap_or(source).display().to_string()).collect();
    let header = Header {
        version: STORE_VERSION,
        dataset: dataset.name.to_owned(),
        sources: sources.clone(),
        markets: tables.market_names,
        indices: tables.index_names,
        symbols: tables.symbol_names,
        recv_trusted: dataset.recv_trusted,
    };
    writer.finish(&header)?;
    let mut markets: Vec<MarketMeta> = meta.into_values().collect();
    markets.sort_by(|a, b| a.ticker.cmp(&b.ticker));
    let hour = HourMeta { dataset: dataset.name.to_owned(), hour_ms: unit.hour_ms, sources, stats, markets };
    std::fs::write(path.with_extension("meta.json"), serde_json::to_vec(&hour)?)?;
    Ok(hour)
}

#[derive(Deserialize)]
struct JournalLine<'a> {
    r: i64,
    #[serde(borrow)]
    s: Cow<'a, str>,
    #[serde(borrow)]
    f: Option<&'a RawValue>,
    #[serde(borrow)]
    n: Option<&'a RawValue>,
}

fn journal_line(line: &str, ctx: &mut Ctx) -> anyhow::Result<()> {
    let parsed: JournalLine = serde_json::from_str(line)?;
    let recv = parsed.r;
    match (parsed.s.as_ref(), parsed.f, parsed.n) {
        ("kalshi", Some(frame), _) => kalshi_frame(frame, recv, ctx),
        ("coinbase", Some(frame), _) => coinbase_frame(frame, recv, ctx),
        ("kraken", Some(frame), _) => kraken_frame(frame, recv, ctx),
        (kind, None, Some(note)) => journal_note(kind, note, recv, ctx),
        _ => {
            ctx.stats.skipped += 1;
            Ok(())
        }
    }
}

/// Notes of the bot and the recorder. Metadata-bearing ones also feed `MarketMeta`.
fn journal_note(kind: &str, note: &RawValue, recv: i64, ctx: &mut Ctx) -> anyhow::Result<()> {
    match kind {
        // Recorder: a full market listing, and the post-close listing with results.
        "market" => {
            let value: Value = serde_json::from_str(note.get())?;
            market_object(&value, ctx);
            ctx.stats.skipped += 1;
            return Ok(());
        }
        "event_markets" => {
            let value: Value = serde_json::from_str(note.get())?;
            for market in value["markets"].as_array().into_iter().flatten() {
                market_object(market, ctx);
            }
            ctx.stats.skipped += 1;
            return Ok(());
        }
        // Recorder session boundaries: the connection (and every book) starts over.
        "ws_disconnected" | "ws_connected" | "session_start" | "session_stop" => return ctx.reset(recv),
        // Bot: settlement and strike checks carry Kalshi's posted values.
        "settled" | "settle_check" | "strike_check" => {
            let value: Value = serde_json::from_str(note.get())?;
            if let Some(ticker) = value["ticker"].as_str() {
                let meta = ctx.meta(ticker);
                if let Some(text) = value["expiration_value"].as_str() {
                    meta.expiration_value = meta.expiration_value.or(parse_e10(text));
                    if meta.decimals.is_none() {
                        meta.decimals = text.split_once('.').map(|(_, fraction)| fraction.len() as u32).or(Some(0));
                    }
                }
                if let Some(result) = value["result"].as_str() {
                    meta.result_yes = meta.result_yes.or(Some(result == "yes"));
                }
                if let Some(decimals) = value["decimals"].as_u64() {
                    meta.decimals = Some(decimals as u32);
                }
            }
        }
        // Recorder bookkeeping that the replay never needs.
        "health" | "ws_cmd" | "spot_cmd" | "spot_disconnected" | "rest_error" => {
            ctx.stats.skipped += 1;
            return Ok(());
        }
        _ => {}
    }
    ctx.push(recv, Stamp::Local, Body::Note { kind: kind.to_owned(), json: note.get().to_owned() })
}

/// A Kalshi market object (REST listing) → metadata.
fn market_object(market: &Value, ctx: &mut Ctx) {
    let Some(ticker) = market["ticker"].as_str() else { return };
    let meta = ctx.meta(ticker);
    if meta.family.is_none() {
        return;
    }
    meta.open_ms = market["open_time"].as_str().and_then(parse_rfc3339_ms).or(meta.open_ms);
    meta.close_ms = market["close_time"].as_str().and_then(parse_rfc3339_ms).or(meta.close_ms);
    let floor = exact_strike(market, "floor_strike");
    let cap = exact_strike(market, "cap_strike");
    if let Some(rule) = market["strike_type"].as_str().and_then(|kind| Rule::from_kalshi(kind, floor, cap)) {
        meta.rule = Some(rule);
    }
    if let Some(decimals) = market["rules_secondary"].as_str().and_then(parse_rounding_decimals) {
        meta.decimals = Some(decimals);
    }
    if let Some(digits) = market["custom_strike"]["round_digits"].as_str().and_then(|text| text.parse::<u32>().ok()) {
        meta.strike_decimals = Some(digits);
    }
    let ranges = parse_price_ranges(&market["price_ranges"]);
    if !ranges.is_empty() {
        meta.price_ranges = ranges;
    }
    match market["result"].as_str() {
        Some("yes") => meta.result_yes = Some(true),
        Some("no") => meta.result_yes = Some(false),
        _ => {}
    }
    if let Some(text) = market["expiration_value"].as_str().filter(|text| !text.is_empty()) {
        if let Some(value) = parse_e10(text) {
            meta.expiration_value = Some(value);
            // Listings that do not state their rounding show it in the posted value.
            if meta.decimals.is_none() {
                meta.decimals = Some(text.split_once('.').map_or(0, |(_, fraction)| fraction.len() as u32));
            }
        }
    }
}

#[derive(Deserialize)]
struct AugustLine<'a> {
    #[serde(borrow)]
    kind: Option<Cow<'a, str>>,
    #[serde(borrow)]
    source: Option<Cow<'a, str>>,
    #[serde(borrow)]
    payload: Option<&'a RawValue>,
    received_unix_ms: Option<i64>,
}

fn august_line(line: &str, ctx: &mut Ctx) -> anyhow::Result<()> {
    let parsed: AugustLine = serde_json::from_str(line)?;
    let recv = parsed.received_unix_ms.unwrap_or_default();
    let (Some(kind), Some(payload)) = (parsed.kind.as_deref(), parsed.payload) else {
        ctx.stats.skipped += 1;
        return Ok(());
    };
    match (kind, parsed.source.as_deref()) {
        ("stream_event", Some("kalshi")) => kalshi_frame(payload, recv, ctx),
        ("stream_event", Some("coinbase-spot")) => coinbase_frame(payload, recv, ctx),
        ("stream_event", Some("kraken-spot")) => kraken_frame(payload, recv, ctx),
        ("connection", Some("kalshi")) => {
            let value: Value = serde_json::from_str(payload.get())?;
            if value["status"].as_str() == Some("reconnecting") {
                ctx.reset(recv)
            } else {
                ctx.stats.skipped += 1;
                Ok(())
            }
        }
        _ => {
            ctx.stats.skipped += 1;
            Ok(())
        }
    }
}

#[derive(Deserialize)]
struct KFrame<'a> {
    #[serde(rename = "type", borrow)]
    kind: Option<Cow<'a, str>>,
    sid: Option<u64>,
    seq: Option<u64>,
    #[serde(borrow)]
    msg: Option<&'a RawValue>,
    sending_ts_ms: Option<i64>,
}

#[derive(Deserialize)]
struct DeltaMsg<'a> {
    #[serde(borrow)]
    market_ticker: Cow<'a, str>,
    #[serde(borrow)]
    price_dollars: Cow<'a, str>,
    #[serde(borrow)]
    delta_fp: Cow<'a, str>,
    #[serde(borrow)]
    side: Cow<'a, str>,
    ts_ms: Option<i64>,
}

#[derive(Deserialize)]
struct SnapMsg<'a> {
    #[serde(borrow)]
    market_ticker: Cow<'a, str>,
    #[serde(borrow, default)]
    yes_dollars_fp: Vec<(Cow<'a, str>, Cow<'a, str>)>,
    #[serde(borrow, default)]
    no_dollars_fp: Vec<(Cow<'a, str>, Cow<'a, str>)>,
}

#[derive(Deserialize)]
struct TradeMsg<'a> {
    #[serde(borrow)]
    market_ticker: Cow<'a, str>,
    #[serde(borrow)]
    yes_price_dollars: Cow<'a, str>,
    #[serde(borrow)]
    count_fp: Cow<'a, str>,
    #[serde(borrow)]
    taker_side: Option<Cow<'a, str>>,
    #[serde(borrow)]
    taker_outcome_side: Option<Cow<'a, str>>,
    ts_ms: Option<i64>,
    ts: Option<i64>,
}

#[derive(Deserialize)]
struct CfMsg<'a> {
    #[serde(borrow)]
    index_id: Cow<'a, str>,
    received_at: Option<i64>,
    #[serde(borrow)]
    data: Cow<'a, str>,
}

#[derive(Deserialize)]
struct CfData<'a> {
    time: i64,
    #[serde(borrow)]
    value: Cow<'a, str>,
}

fn levels(raw: &[(Cow<str>, Cow<str>)]) -> anyhow::Result<Vec<(i64, i64)>> {
    raw.iter()
        .map(|(px, qty)| Ok((parse_px(px).ok_or_else(|| anyhow::anyhow!("bad price {px}"))?, parse_qty(qty).ok_or_else(|| anyhow::anyhow!("bad qty {qty}"))?)))
        .collect()
}

fn kalshi_frame(frame: &RawValue, recv: i64, ctx: &mut Ctx) -> anyhow::Result<()> {
    let parsed: KFrame = serde_json::from_str(frame.get())?;
    let kind = parsed.kind.as_deref().unwrap_or_default();
    let sid = parsed.sid.unwrap_or_default() as u32;
    let seq = parsed.seq.unwrap_or_default();
    let msg = parsed.msg.map(RawValue::get).unwrap_or("null");
    match kind {
        "orderbook_delta" => {
            let delta: DeltaMsg = serde_json::from_str(msg)?;
            let side = Side::from_feed(&delta.side).ok_or_else(|| anyhow::anyhow!("bad side {}", delta.side))?;
            let px = parse_px(&delta.price_dollars).ok_or_else(|| anyhow::anyhow!("bad price"))?;
            let dq = parse_qty(&delta.delta_fp).ok_or_else(|| anyhow::anyhow!("bad delta"))?;
            let m = ctx.market(&delta.market_ticker);
            ctx.push(recv, kalshi_stamp(delta.ts_ms.or(parsed.sending_ts_ms)), Body::Delta { m, sid, seq, side, px, dq })
        }
        "orderbook_snapshot" => {
            let snap: SnapMsg = serde_json::from_str(msg)?;
            let bids = levels(&snap.yes_dollars_fp)?;
            let asks = levels(&snap.no_dollars_fp)?;
            let m = ctx.market(&snap.market_ticker);
            ctx.push(recv, kalshi_stamp(parsed.sending_ts_ms), Body::Snapshot { m, sid, seq, bids, asks })
        }
        "trade" => {
            let trade: TradeMsg = serde_json::from_str(msg)?;
            let taker = trade.taker_outcome_side.as_deref().or(trade.taker_side.as_deref()).unwrap_or_default();
            let taker_yes = match taker {
                "yes" => true,
                "no" => false,
                other => anyhow::bail!("bad taker side {other}"),
            };
            let px = parse_px(&trade.yes_price_dollars).ok_or_else(|| anyhow::anyhow!("bad price"))?;
            let q = parse_qty(&trade.count_fp).ok_or_else(|| anyhow::anyhow!("bad count"))?;
            let m = ctx.market(&trade.market_ticker);
            let ex = trade.ts_ms.or(trade.ts.map(|seconds| seconds * 1000)).or(parsed.sending_ts_ms);
            ctx.push(recv, kalshi_stamp(ex), Body::Trade { m, sid, seq, taker_yes, px, q })
        }
        "cfbenchmarks_value" => {
            let cf: CfMsg = serde_json::from_str(msg)?;
            let data: CfData = serde_json::from_str(&cf.data)?;
            let (v, rounded) = qhsim_core::units::parse_e10_rounding(&data.value).ok_or_else(|| anyhow::anyhow!("bad CF value {}", data.value))?;
            if rounded {
                ctx.stats.cf_rounded += 1;
            }
            let i = ctx.tables.index(&cf.index_id);
            ctx.push(recv, Stamp::Venue(data.time), Body::Cf { i, src_ms: data.time, v, relay_ms: cf.received_at.unwrap_or_default() })
        }
        "market_lifecycle_v2" | "event_lifecycle" => lifecycle(msg, recv, parsed.sending_ts_ms, ctx),
        "subscribed" => {
            let value: Value = serde_json::from_str(msg)?;
            let new_sid = value["sid"].as_u64().unwrap_or_default();
            // Kalshi numbers subscriptions from 1 on each connection, so sid 1 means a new
            // connection (acknowledgements of one connection can arrive out of order, so
            // "a lower sid than before" is not evidence; and the hour file may start mid-
            // connection, so no state from earlier records is needed). Explicit connection
            // records (recorder notes, the August recorder's `connection` lines) reset too.
            // (A reset right after another one is harmless: both precede the snapshots.)
            if new_sid == 1 {
                ctx.reset(recv)?;
            }
            ctx.max_sid = ctx.max_sid.max(new_sid);
            let channel = match value["channel"].as_str() {
                Some("orderbook_delta") => Channel::Book,
                Some("trade") => Channel::Trade,
                _ => Channel::Other,
            };
            ctx.push(recv, kalshi_stamp(parsed.sending_ts_ms), Body::SubStart { sid: new_sid as u32, channel })
        }
        "unsubscribed" => ctx.push(recv, kalshi_stamp(parsed.sending_ts_ms), Body::SubEnd { sid, seq }),
        "ok" | "error" => {
            if parsed.sid.is_some() && parsed.seq.is_some() {
                ctx.push(recv, kalshi_stamp(parsed.sending_ts_ms), Body::Seq { sid, seq })
            } else {
                ctx.stats.skipped += 1;
                Ok(())
            }
        }
        "user_order" | "fill" | "market_position" | "order_group_updates" => {
            ctx.push(recv, kalshi_stamp(parsed.sending_ts_ms), Body::Note { kind: kind.to_owned(), json: frame.get().to_owned() })
        }
        _ => {
            ctx.stats.skipped += 1;
            Ok(())
        }
    }
}

fn lifecycle(msg: &str, recv: i64, sending: Option<i64>, ctx: &mut Ctx) -> anyhow::Result<()> {
    let value: Value = serde_json::from_str(msg)?;
    let Some(ticker) = value["market_ticker"].as_str() else {
        ctx.stats.skipped += 1;
        return Ok(());
    };
    // The lifecycle channel is exchange-wide in some recordings: keep crypto families only.
    if qhsim_core::market::parse_ticker(ticker).and_then(|parts| parts.family).is_none() {
        ctx.stats.skipped += 1;
        return Ok(());
    }
    let event = value["event_type"].as_str().unwrap_or_default();
    let what = match event {
        "created" | "metadata_updated" => {
            let source = if event == "created" { &value["additional_metadata"] } else { &value };
            let floor = exact_strike(source, "floor_strike");
            let cap = exact_strike(source, "cap_strike");
            let declared = source["strike_type"].as_str().map(str::to_owned);
            let meta = ctx.meta(ticker);
            let strike_type = declared.clone().unwrap_or_else(|| infer_strike_type(meta, floor, cap));
            if let Some(rule) = Rule::from_kalshi(&strike_type, floor, cap) {
                if declared.is_some() || meta.rule.is_none() {
                    meta.rule = Some(rule);
                }
            }
            if let Some(decimals) = source["rules_secondary"].as_str().and_then(parse_rounding_decimals) {
                meta.decimals = Some(decimals);
            }
            if let Some(digits) = source["custom_strike"]["round_digits"].as_str().and_then(|text| text.parse::<u32>().ok()) {
                meta.strike_decimals = Some(digits);
            }
            if let Some(close) = source["expected_expiration_ts"].as_i64() {
                meta.close_ms = meta.close_ms.or(Some(close * 1000));
            }
            Life::Strike { strike_type, floor, cap }
        }
        "determined" => {
            let yes = value["result"].as_str() == Some("yes");
            ctx.meta(ticker).result_yes = Some(yes);
            Life::Determined { yes }
        }
        "settled" => Life::Settled,
        "deactivated" | "close_date_updated" => Life::Deactivated,
        _ => {
            ctx.stats.skipped += 1;
            return Ok(());
        }
    };
    let m = ctx.tables.market(ticker);
    ctx.push(recv, kalshi_stamp(sending), Body::Life { m, what })
}

/// A strike, exactly: `custom_strike.<key>` is a decimal string with every digit (DOGE
/// "0.0844038"), while the top-level number is cut to 6 decimals (0.084403). Kalshi
/// displays and settles on the exact one (verified against recomputed averages).
fn exact_strike(source: &Value, key: &str) -> Option<E10> {
    source["custom_strike"][key].as_str().and_then(parse_e10).or_else(|| source[key].as_f64().and_then(f64_to_e10))
}

/// When a lifecycle frame names strikes but no `strike_type`: the family decides.
fn infer_strike_type(meta: &MarketMeta, floor: Option<E10>, cap: Option<E10>) -> String {
    use qhsim_core::market::Family;
    match (meta.family, floor, cap) {
        (_, Some(_), Some(_)) => "between",
        (Some(Family::Up15m), Some(_), None) => "greater_or_equal",
        (_, Some(_), None) => "greater",
        (_, None, Some(_)) => "less",
        _ => "",
    }
    .to_owned()
}

#[derive(Deserialize)]
struct CoinbaseTicker<'a> {
    #[serde(rename = "type", borrow)]
    kind: Option<Cow<'a, str>>,
    #[serde(borrow)]
    product_id: Option<Cow<'a, str>>,
    #[serde(borrow)]
    price: Option<Cow<'a, str>>,
    #[serde(borrow)]
    best_bid: Option<Cow<'a, str>>,
    #[serde(borrow)]
    best_ask: Option<Cow<'a, str>>,
    #[serde(borrow)]
    last_size: Option<Cow<'a, str>>,
    #[serde(borrow)]
    time: Option<Cow<'a, str>>,
}

fn coinbase_frame(frame: &RawValue, recv: i64, ctx: &mut Ctx) -> anyhow::Result<()> {
    let ticker: CoinbaseTicker = serde_json::from_str(frame.get())?;
    // The August recorder also stored typeless status stubs; only tickers are kept.
    if ticker.kind.as_deref() != Some("ticker") {
        ctx.stats.skipped += 1;
        return Ok(());
    }
    let (Some(product), Some(price)) = (ticker.product_id, ticker.price.as_deref().and_then(parse_e10)) else {
        ctx.stats.skipped += 1;
        return Ok(());
    };
    let e10 = |text: &Option<Cow<str>>| text.as_deref().and_then(parse_e10).unwrap_or_default();
    let q = ticker.last_size.as_deref().and_then(|text| qhsim_core::units::parse_scaled(text, 8)).unwrap_or_default();
    let ex = ticker.time.as_deref().and_then(parse_rfc3339_ms).unwrap_or(recv);
    let s = ctx.tables.symbol(&product);
    let (bid, ask) = (e10(&ticker.best_bid), e10(&ticker.best_ask));
    ctx.push(recv, Stamp::Venue(ex), Body::Spot { venue: Venue::Coinbase, s, kind: SpotKind::Quote, px: price, bid, ask, q })
}

fn kraken_frame(frame: &RawValue, recv: i64, ctx: &mut Ctx) -> anyhow::Result<()> {
    let value: Value = serde_json::from_str(frame.get())?;
    let channel = value["channel"].as_str().unwrap_or_default();
    if !matches!(channel, "ticker" | "trade") {
        ctx.stats.skipped += 1;
        return Ok(());
    }
    for item in value["data"].as_array().into_iter().flatten() {
        let Some(symbol) = item["symbol"].as_str() else { continue };
        let num = |key: &str| item[key].as_f64().and_then(f64_to_e10).unwrap_or_default();
        let ex = item["timestamp"].as_str().and_then(parse_rfc3339_ms).unwrap_or(recv);
        let s = ctx.tables.symbol(symbol);
        let body = if channel == "ticker" {
            Body::Spot { venue: Venue::Kraken, s, kind: SpotKind::Quote, px: num("last"), bid: num("bid"), ask: num("ask"), q: 0 }
        } else {
            let q = item["qty"].as_f64().map(|qty| (qty * 1e8).round() as i64).unwrap_or_default();
            let px = num("price");
            Body::Spot { venue: Venue::Kraken, s, kind: SpotKind::Trade, px, bid: px, ask: px, q }
        };
        ctx.push(recv, Stamp::Venue(ex), body)?;
    }
    Ok(())
}

/// One hour of backfilled events: candles become indicative top-of-book snapshots (a
/// nominal size: there is no depth), trades come from the tape, listings give strikes
/// and results. Records are sorted by exchange time. Sequence-free (sid 0).
fn backfill_hour(unit: &Unit, ctx: &mut Ctx) -> anyhow::Result<()> {
    let (start, end) = (unit.hour_ms, unit.hour_ms + 3_600_000);
    let mut records: Vec<(i64, u8, Body)> = Vec::new();
    for source in &unit.sources {
        let bytes = zstd::stream::decode_all(std::fs::File::open(source)?)?;
        let event: Value = serde_json::from_slice(&bytes)?;
        ctx.stats.lines += 1;
        let close = event["close_ms"].as_i64().unwrap_or_default();
        let window_start = event["window_start_ms"].as_i64().unwrap_or(close - 3_600_000);
        for market in event["markets"].as_array().into_iter().flatten() {
            market_object(market, ctx);
            let Some(ticker) = market["ticker"].as_str() else { continue };
            let floor = exact_strike(market, "floor_strike");
            let cap = exact_strike(market, "cap_strike");
            let strike_type = market["strike_type"].as_str().unwrap_or_default().to_owned();
            // The strike is part of the listing: announce it when the data starts.
            let first = window_start.max(start);
            if first < end && first < close {
                let m = ctx.market(ticker);
                records.push((first, 0, Body::Life { m, what: Life::Strike { strike_type, floor, cap } }));
            }
            if let Some(result) = market["result"].as_str().filter(|result| matches!(*result, "yes" | "no")) {
                let at = close + 1_000;
                if (start..end).contains(&at) {
                    let m = ctx.market(ticker);
                    records.push((at, 3, Body::Life { m, what: Life::Determined { yes: result == "yes" } }));
                }
            }
        }
        for (ticker, candles) in event["candles"].as_object().into_iter().flatten() {
            for candle in candles.as_array().into_iter().flatten() {
                let Some(at) = candle["end_period_ts"].as_i64().map(|seconds| seconds * 1000) else { continue };
                if !(start..end).contains(&at) {
                    continue;
                }
                let level = |key: &str| candle[key]["close_dollars"].as_str().and_then(parse_px).filter(|px| (1..10_000).contains(px));
                let bids: Vec<(i64, i64)> = level("yes_bid").map(|px| vec![(px, TAPE_NOMINAL_QTY)]).unwrap_or_default();
                let asks: Vec<(i64, i64)> = level("yes_ask").map(|px| vec![(px, TAPE_NOMINAL_QTY)]).unwrap_or_default();
                let m = ctx.market(ticker);
                records.push((at, 1, Body::Snapshot { m, sid: 0, seq: 0, bids, asks }));
            }
        }
        for (ticker, trades) in event["trades"].as_object().into_iter().flatten() {
            for trade in trades.as_array().into_iter().flatten() {
                let Some(at) = trade["created_time"].as_str().and_then(parse_rfc3339_ms) else { continue };
                if !(start..end).contains(&at) {
                    continue;
                }
                let (Some(px), Some(q)) = (trade["yes_price_dollars"].as_str().and_then(parse_px), trade["count_fp"].as_str().and_then(parse_qty)) else { continue };
                let taker_yes = trade["taker_outcome_side"].as_str().or(trade["taker_side"].as_str()) == Some("yes");
                let m = ctx.market(ticker);
                records.push((at, 2, Body::Trade { m, sid: 0, seq: 0, taker_yes, px, q }));
            }
        }
    }
    records.sort_by_key(|(at, order, _)| (*at, *order));
    for (at, _, body) in records {
        ctx.write(at, at, body)?;
    }
    Ok(())
}
