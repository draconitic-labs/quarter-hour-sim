//! The compact event store.
//!
//! One file per (dataset, UTC hour): `<store>/events/<dataset>/<YYYY-MM-DD>/<HH>.kev`, a
//! zstd stream of bincode values: a [`Header`] (string tables, provenance) followed by
//! [`Rec`]s in **arrival order** (the order the recording connection received them, which
//! preserves Kalshi's per-subscription `seq` order). Each record carries both the
//! exchange-side time and the local receive time; [`Header::recv_trusted`] says whether
//! the receive time reflects real latency (it does not for the August recorder, which ran
//! a 15-second backlog).
//!
//! Market, index and symbol names are interned per file (`m`, `i`, `s` are indices into
//! the header tables), so files are independent of each other.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    book::Side,
    units::{Px, Qty, E10},
};

pub const STORE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub version: u32,
    pub dataset: String,
    /// Source files this hour was built from (paths relative to the dataset root).
    pub sources: Vec<String>,
    pub markets: Vec<String>,
    pub indices: Vec<String>,
    pub symbols: Vec<String>,
    /// Whether `recv_ms` is a faithful local arrival time.
    pub recv_trusted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Venue {
    Coinbase,
    Kraken,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpotKind {
    /// Best bid/offer update (Coinbase `ticker` also carries the last trade).
    Quote,
    Trade,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Channel {
    Book,
    Trade,
    Other,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Life {
    /// Strike/metadata set or changed (`metadata_updated`, `created`).
    Strike { strike_type: String, floor: Option<E10>, cap: Option<E10> },
    /// `determined`: Kalshi's result.
    Determined { yes: bool },
    Settled,
    /// Trading halted/closed for the market (`deactivated`, close updates).
    Deactivated,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Body {
    /// Full book of market `m` (resets it).
    Snapshot { m: u32, sid: u32, seq: u64, bids: Vec<(Px, Qty)>, asks: Vec<(Px, Qty)> },
    /// Signed size change at one level.
    Delta { m: u32, sid: u32, seq: u64, side: Side, px: Px, dq: Qty },
    /// A public trade. `px` is the YES price; `taker_yes` = the taker bought YES (so it
    /// consumed YES asks at `px`); otherwise it bought NO (consumed YES bids at `px`).
    Trade { m: u32, sid: u32, seq: u64, taker_yes: bool, px: Px, q: Qty },
    /// A control frame (`ok`, `unsubscribed`, `error`) that used a sequence number.
    Seq { sid: u32, seq: u64 },
    /// A subscription started (its markets' snapshots follow on the same sid). A new sid
    /// does not darken other books: recorders open one per batch of new markets.
    SubStart { sid: u32, channel: Channel },
    /// The connection ended (or the recording paused): every book is dark until its next
    /// snapshot, and sequence tracking restarts.
    Reset,
    /// One CF Benchmarks print: source time, value, Kalshi relay receive time.
    Cf { i: u16, src_ms: i64, v: E10, relay_ms: i64 },
    /// Spot venue update (prices E10, size in 10⁻⁸ units of the coin).
    Spot { venue: Venue, s: u16, kind: SpotKind, px: E10, bid: E10, ask: E10, q: i64 },
    Life { m: u32, what: Life },
    /// Anything kept verbatim for parity and queue-truth work: the bot's own orders,
    /// fills, decisions; queue-position replies; market listings. `kind` names it.
    Note { kind: String, json: String },
    /// A subscription ended (`unsubscribed`): books carried only by it go dark.
    /// (Appended last so earlier store files keep their encoding.)
    SubEnd { sid: u32, seq: u64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rec {
    /// Local receive time (Unix ms).
    pub recv_ms: i64,
    /// Exchange-side time (Unix ms): Kalshi's `ts_ms` for book/trade, CF source time for
    /// prints, venue time for spot; the sending time when nothing better exists.
    pub ex_ms: i64,
    pub body: Body,
}

/// Path of the store file for `dataset` at the hour containing `hour_ms`.
pub fn hour_file(store: &Path, dataset: &str, hour_ms: i64) -> PathBuf {
    let date = crate::time::utc_date(hour_ms);
    let hour = hour_ms.div_euclid(3_600_000).rem_euclid(24);
    store.join("events").join(dataset).join(date).join(format!("{hour:02}.kev"))
}

pub struct Writer {
    encoder: Option<zstd::stream::Encoder<'static, BufWriter<File>>>,
    body: PathBuf,
    temp: PathBuf,
    path: PathBuf,
    pub records: u64,
}

impl Writer {
    /// Starts a file. Records stream into a temporary body; `finish` writes the header
    /// (whose string tables are only known at the end) as a first zstd frame, appends the
    /// body frame and renames — zstd decodes concatenated frames as one stream. A crash
    /// or an error never leaves a half file under the real name.
    pub fn create(path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let body = path.with_extension("kev.body.partial");
        let temp = path.with_extension("kev.partial");
        let file = BufWriter::with_capacity(1 << 20, File::create(&body)?);
        let encoder = zstd::stream::Encoder::new(file, 3)?;
        Ok(Self { encoder: Some(encoder), body, temp, path: path.to_owned(), records: 0 })
    }

    pub fn push(&mut self, rec: &Rec) -> anyhow::Result<()> {
        let encoder = self.encoder.as_mut().ok_or_else(|| anyhow::anyhow!("writer already finished"))?;
        bincode::serialize_into(encoder, rec)?;
        self.records += 1;
        Ok(())
    }

    /// Ends the body, writes header + body under the real name (errors surface here).
    pub fn finish(mut self, header: &Header) -> anyhow::Result<u64> {
        let encoder = self.encoder.take().ok_or_else(|| anyhow::anyhow!("writer already finished"))?;
        let mut body = encoder.finish()?;
        body.flush()?;
        drop(body);
        {
            let mut out = BufWriter::with_capacity(1 << 20, File::create(&self.temp)?);
            let mut head = zstd::stream::Encoder::new(&mut out, 3)?;
            bincode::serialize_into(&mut head, header)?;
            head.finish()?;
            std::io::copy(&mut BufReader::new(File::open(&self.body)?), &mut out)?;
            out.flush()?;
        }
        std::fs::remove_file(&self.body)?;
        std::fs::rename(&self.temp, &self.path)?;
        Ok(self.records)
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        // An unfinished writer leaves no partial files behind.
        if self.encoder.take().is_some() {
            let _ = std::fs::remove_file(&self.body);
            let _ = std::fs::remove_file(&self.temp);
        }
    }
}

pub struct Reader {
    decoder: zstd::stream::Decoder<'static, BufReader<BufReader<File>>>,
    pub header: Header,
}

impl Reader {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = BufReader::with_capacity(1 << 20, File::open(path)?);
        let mut decoder = zstd::stream::Decoder::new(file)?;
        let header: Header = bincode::deserialize_from(&mut decoder)?;
        anyhow::ensure!(header.version == STORE_VERSION, "{}: store version {} (expected {STORE_VERSION})", path.display(), header.version);
        Ok(Self { decoder, header })
    }

    /// The next record, or None at the end of the file.
    pub fn next_rec(&mut self) -> anyhow::Result<Option<Rec>> {
        match bincode::deserialize_from::<_, Rec>(&mut self.decoder) {
            Ok(rec) => Ok(Some(rec)),
            Err(error) => match *error {
                bincode::ErrorKind::Io(ref io) if io.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
                _ => Err(error.into()),
            },
        }
    }
}

impl Iterator for Reader {
    type Item = anyhow::Result<Rec>;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_rec().transpose()
    }
}

/// Reads a whole file's header without decoding records.
pub fn read_header(path: &Path) -> anyhow::Result<Header> {
    Ok(Reader::open(path)?.header)
}

/// Lists a dataset's hour files in time order.
pub fn dataset_files(store: &Path, dataset: &str) -> anyhow::Result<Vec<PathBuf>> {
    let root = store.join("events").join(dataset);
    let mut files = Vec::new();
    if !root.exists() {
        return Ok(files);
    }
    let mut days: Vec<_> = std::fs::read_dir(&root)?.flatten().map(|entry| entry.path()).filter(|path| path.is_dir()).collect();
    days.sort();
    for day in days {
        let mut hours: Vec<_> = std::fs::read_dir(&day)?.flatten().map(|entry| entry.path()).filter(|path| path.extension().is_some_and(|ext| ext == "kev")).collect();
        hours.sort();
        files.extend(hours);
    }
    Ok(files)
}

/// Read raw bytes helper for tests.
#[allow(dead_code)]
fn read_all(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_preserves_every_record() {
        let dir = std::env::temp_dir().join(format!("qhsim-store-test-{}", std::process::id()));
        let path = dir.join("x.kev");
        let header = Header {
            version: STORE_VERSION,
            dataset: "test".into(),
            sources: vec!["a".into()],
            markets: vec!["KXBTC15M-26OCT100615-15".into()],
            indices: vec!["BRTI".into()],
            symbols: vec![],
            recv_trusted: true,
        };
        let recs = vec![
            Rec { recv_ms: 1, ex_ms: 0, body: Body::Snapshot { m: 0, sid: 3, seq: 1, bids: vec![(4800, 100)], asks: vec![(5200, 7)] } },
            Rec { recv_ms: 2, ex_ms: 1, body: Body::Delta { m: 0, sid: 3, seq: 2, side: Side::Ask, px: 5200, dq: -7 } },
            Rec { recv_ms: 3, ex_ms: 2, body: Body::Trade { m: 0, sid: 4, seq: 1, taker_yes: true, px: 5200, q: 7 } },
            Rec { recv_ms: 4, ex_ms: 3, body: Body::Cf { i: 0, src_ms: 3, v: 828_167_300_000_000, relay_ms: 4 } },
            Rec { recv_ms: 5, ex_ms: 4, body: Body::Note { kind: "x".into(), json: "{}".into() } },
        ];
        let mut writer = Writer::create(&path).unwrap();
        for rec in &recs {
            writer.push(rec).unwrap();
        }
        assert_eq!(writer.finish(&header).unwrap(), 5);
        assert!(!path.with_extension("kev.body.partial").exists());
        let reader = Reader::open(&path).unwrap();
        assert_eq!(reader.header, header);
        let back: Vec<Rec> = reader.map(Result::unwrap).collect();
        assert_eq!(back, recs);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
