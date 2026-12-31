//! Journal: raw frames + receive time + source id, one JSON line each, hourly files
//! (`<dir>/YYYY-MM-DD/HH.jsonl`, UTC), zstd-compressed when the hour rotates. The line
//! format is the same as the Harvest bot's journal, so one ingest reads both:
//!
//! - `{"r":<recv ms>,"s":"<source>","f":<raw frame>}` for venue frames;
//! - `{"r":<ms>,"s":"<kind>","n":<body>}` for the recorder's own notes.
//!
//! The queue is bounded. A full queue drops the record and counts it; a write error is
//! kept and reported in the health note: both are visible, never silent. One recorder
//! journals into a directory at a time (an exclusive lock file).

use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender, TrySendError},
        Arc, Mutex,
    },
    time::Duration,
};

use crate::util::{civil_from_days, now_ms};

const QUEUE: usize = 262_144;

enum Record {
    Frame { source: &'static str, recv_ms: i64, raw: String },
    Note { kind: &'static str, recv_ms: i64, body: serde_json::Value },
    Flush(SyncSender<()>),
}

#[derive(Default)]
struct Stats {
    records: AtomicU64,
    bytes: AtomicU64,
    drops: AtomicU64,
    error: Mutex<Option<String>>,
    file: Mutex<Option<String>>,
}

#[derive(Clone)]
pub struct Journal {
    tx: SyncSender<Record>,
    stats: Arc<Stats>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct JournalView {
    pub file: Option<String>,
    pub records: u64,
    pub bytes: u64,
    pub drops: u64,
    pub error: Option<String>,
}

impl Journal {
    /// Starts the writer thread. Fails if another recorder holds the directory lock.
    pub fn start(dir: PathBuf) -> anyhow::Result<Self> {
        let lock = lock_dir(&dir).map_err(|error| anyhow::anyhow!(error))?;
        let (tx, rx) = mpsc::sync_channel(QUEUE);
        let stats = Arc::new(Stats::default());
        let writer_stats = stats.clone();
        std::thread::Builder::new().name("journal".into()).spawn(move || writer(dir, rx, writer_stats, lock))?;
        Ok(Self { tx, stats })
    }

    /// A raw venue frame. `raw` must be one JSON value.
    pub fn frame(&self, source: &'static str, recv_ms: i64, raw: &str) {
        self.push(Record::Frame { source, recv_ms, raw: raw.to_owned() });
    }

    /// A structured note (discovery listings, queue positions, gaps, health).
    pub fn note(&self, kind: &'static str, body: serde_json::Value) {
        self.push(Record::Note { kind, recv_ms: now_ms(), body });
    }

    /// A note stamped with a caller-supplied time (e.g. the request time of a REST call).
    pub fn note_at(&self, kind: &'static str, recv_ms: i64, body: serde_json::Value) {
        self.push(Record::Note { kind, recv_ms, body });
    }

    fn push(&self, record: Record) {
        if let Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) = self.tx.try_send(record) {
            self.stats.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Writes out everything queued so far; waits at most `timeout` (used at quit).
    pub fn flush(&self, timeout: Duration) {
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let deadline = std::time::Instant::now() + timeout;
        let mut record = Record::Flush(done_tx);
        loop {
            match self.tx.try_send(record) {
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => return,
                Err(TrySendError::Full(back)) => {
                    if std::time::Instant::now() >= deadline {
                        return;
                    }
                    record = back;
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
        let _ = done_rx.recv_timeout(deadline.saturating_duration_since(std::time::Instant::now()));
    }

    pub fn view(&self) -> JournalView {
        JournalView {
            file: self.stats.file.lock().map(|file| file.clone()).unwrap_or_default(),
            records: self.stats.records.load(Ordering::Relaxed),
            bytes: self.stats.bytes.load(Ordering::Relaxed),
            drops: self.stats.drops.load(Ordering::Relaxed),
            error: self.stats.error.lock().map(|error| error.clone()).unwrap_or_default(),
        }
    }
}

fn hour_path(dir: &Path, ms: i64) -> PathBuf {
    let seconds = ms.div_euclid(1000);
    let (year, month, day) = civil_from_days(seconds.div_euclid(86_400));
    let hour = seconds.rem_euclid(86_400) / 3600;
    dir.join(format!("{year:04}-{month:02}-{day:02}")).join(format!("{hour:02}.jsonl"))
}

fn writer(dir: PathBuf, rx: mpsc::Receiver<Record>, stats: Arc<Stats>, _lock: File) {
    let mut current: Option<(PathBuf, BufWriter<File>)> = None;
    let mut retry_after_ms = 0_i64;
    let mut last_flush = std::time::Instant::now();
    compress_leftovers(&dir, &hour_path(&dir, now_ms()), &stats);
    loop {
        let record = match rx.recv_timeout(Duration::from_secs(1)) {
            Ok(record) => Some(record),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if last_flush.elapsed() >= Duration::from_secs(1) {
            if let Some((path, file)) = current.as_mut() {
                if let Err(error) = file.flush() {
                    set(&stats.error, Some(format!("write to {} failed: {error}", path.display())));
                    if let Some((_, file)) = current.take() {
                        abandon(file, &stats);
                    }
                    retry_after_ms = now_ms() + 10_000;
                }
            }
            last_flush = std::time::Instant::now();
        }
        let now = now_ms();
        let wanted = hour_path(&dir, now);
        // Rotate only forward: a clock stepping back must not compress the live file.
        if current.as_ref().is_some_and(|(path, _)| *path < wanted) {
            if let Some((path, mut file)) = current.take() {
                let _ = file.flush();
                drop(file);
                spawn_compress(path, stats.clone());
            }
        }
        if current.is_none() && now >= retry_after_ms {
            match open(&wanted) {
                Ok(file) => {
                    set(&stats.file, Some(wanted.display().to_string()));
                    set(&stats.error, None);
                    current = Some((wanted, file));
                }
                Err(error) => {
                    set(&stats.error, Some(format!("cannot open {}: {error}", wanted.display())));
                    retry_after_ms = now + 10_000;
                }
            }
        }
        let record = match record {
            None => continue,
            Some(Record::Flush(done)) => {
                if let Some((_, file)) = current.as_mut() {
                    let _ = file.flush();
                }
                let _ = done.send(());
                continue;
            }
            Some(record) => record,
        };
        let Some((path, file)) = current.as_mut() else {
            stats.drops.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let line = match record {
            Record::Frame { source, recv_ms, raw } => format!("{{\"r\":{recv_ms},\"s\":\"{source}\",\"f\":{}}}\n", raw.trim()),
            Record::Note { kind, recv_ms, body } => format!("{{\"r\":{recv_ms},\"s\":\"{kind}\",\"n\":{body}}}\n"),
            Record::Flush(_) => unreachable!("handled above"),
        };
        if let Err(error) = file.write_all(line.as_bytes()) {
            set(&stats.error, Some(format!("write to {} failed: {error}", path.display())));
            stats.drops.fetch_add(1, Ordering::Relaxed);
            if let Some((_, file)) = current.take() {
                abandon(file, &stats);
            }
            retry_after_ms = now + 10_000;
            continue;
        }
        stats.records.fetch_add(1, Ordering::Relaxed);
        stats.bytes.fetch_add(line.len() as u64, Ordering::Relaxed);
    }
    if let Some((_, mut file)) = current.take() {
        let _ = file.flush();
    }
}

/// After a write error the buffered lines are lost: count exactly those as dropped.
fn abandon(file: BufWriter<File>, stats: &Stats) {
    let lost = file.buffer().iter().filter(|byte| **byte == b'\n').count() as u64;
    stats.drops.fetch_add(lost, Ordering::Relaxed);
    let _ = stats.records.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |records| Some(records.saturating_sub(lost)));
    let (_file, _unwritten) = file.into_parts();
}

fn lock_dir(dir: &Path) -> Result<File, String> {
    use fs2::FileExt;
    fs::create_dir_all(dir).map_err(|error| format!("cannot create {}: {error}", dir.display()))?;
    let path = dir.join(".recorder.lock");
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(&path).map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    file.try_lock_exclusive().map_err(|_| format!("another recorder is journaling into {}", dir.display()))?;
    Ok(file)
}

fn open(path: &Path) -> std::io::Result<BufWriter<File>> {
    use std::io::{Read, Seek, SeekFrom};
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).read(true).append(true).open(path)?;
    // A write error (disk full) can leave half a line; start the next one on its own line.
    if file.metadata()?.len() > 0 {
        let mut last = [0_u8; 1];
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
        if last[0] != b'\n' {
            file.write_all(b"\n")?;
        }
    }
    Ok(BufWriter::with_capacity(1 << 20, file))
}

fn set(slot: &Mutex<Option<String>>, value: Option<String>) {
    if let Ok(mut slot) = slot.lock() {
        *slot = value;
    }
}

fn spawn_compress(path: PathBuf, stats: Arc<Stats>) {
    std::thread::spawn(move || {
        if let Err(error) = compress(&path) {
            set(&stats.error, Some(format!("compressing {} failed: {error}", path.display())));
        }
    });
}

/// `HH.jsonl` → `HH.jsonl.zst` (written under a temporary name and renamed, so a crash
/// never leaves a truncated `.zst` that looks complete), then removes the plain file.
fn compress(path: &Path) -> std::io::Result<()> {
    let target = path.with_extension("jsonl.zst");
    let temp = path.with_extension("jsonl.zst.partial");
    let mut input = File::open(path)?;
    let output = File::create(&temp)?;
    let mut encoder = zstd::stream::Encoder::new(output, 9)?;
    std::io::copy(&mut input, &mut encoder)?;
    encoder.finish()?.sync_all()?;
    fs::rename(&temp, &target)?;
    fs::remove_file(path)
}

/// Plain hour files left by an earlier run (other than the current hour) get compressed.
fn compress_leftovers(dir: &Path, current: &Path, stats: &Arc<Stats>) {
    let Ok(days) = fs::read_dir(dir) else { return };
    for day in days.flatten() {
        let Ok(files) = fs::read_dir(day.path()) else { continue };
        for file in files.flatten() {
            let path = file.path();
            if path.extension().is_some_and(|ext| ext == "jsonl") && path != current {
                spawn_compress(path, stats.clone());
            }
        }
    }
}
