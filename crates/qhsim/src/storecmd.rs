//! `qhsim store …`: build the store, merge market metadata, verify, report coverage.

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use qhsim_core::{market::MarketMeta, store::hour_file, time::utc_stamp};
use rayon::prelude::*;

use crate::{
    ingest::{datasets, ingest_unit, units, Dataset, HourMeta},
    verify::{render, verify_dataset},
};

/// Where the store lives without `--store`: `$QHSIM_STORE`, or `qhsim` in the user's data folder.
pub fn default_store() -> PathBuf {
    if let Some(path) = std::env::var_os("QHSIM_STORE") {
        return PathBuf::from(path);
    }
    let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(|home| PathBuf::from(home).join(".local").join("share")));
    data.unwrap_or_else(|| PathBuf::from(".")).join("qhsim")
}

fn selected(store: &Path, names: &[String]) -> Vec<Dataset> {
    datasets(store).into_iter().filter(|dataset| names.is_empty() || names.iter().any(|name| name == dataset.name)).collect()
}

/// Whether an output hour is newer than every source it was built from.
fn up_to_date(output: &Path, sources: &[PathBuf]) -> bool {
    let Ok(built) = std::fs::metadata(output).and_then(|meta| meta.modified()) else { return false };
    if !output.with_extension("meta.json").exists() {
        return false;
    }
    sources.iter().all(|source| std::fs::metadata(source).and_then(|meta| meta.modified()).is_ok_and(|modified| modified <= built))
}

pub fn ingest(store: &Path, names: &[String], threads: usize, force: bool) -> anyhow::Result<()> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build()?;
    let mut failures = Vec::new();
    for dataset in selected(store, names) {
        let all = units(&dataset)?;
        let todo: Vec<_> = all.iter().filter(|unit| force || !up_to_date(&hour_file(store, dataset.name, unit.hour_ms), &unit.sources)).cloned().collect();
        println!("{}: {} source hours, {} to build", dataset.name, all.len(), todo.len());
        let done = AtomicUsize::new(0);
        let started = std::time::Instant::now();
        let results: Vec<anyhow::Result<HourMeta>> = pool.install(|| {
            todo.par_iter()
                .map(|unit| {
                    let result = ingest_unit(store, &dataset, unit);
                    let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
                    match &result {
                        Ok(meta) => println!(
                            "  [{finished}/{}] {} {}: {} lines → {} records ({} parse errors) {:.0}s",
                            todo.len(),
                            dataset.name,
                            utc_stamp(unit.hour_ms),
                            meta.stats.lines,
                            meta.stats.records,
                            meta.stats.parse_errors,
                            started.elapsed().as_secs_f64()
                        ),
                        Err(error) => println!("  [{finished}/{}] {} {}: FAILED {error:#}", todo.len(), dataset.name, utc_stamp(unit.hour_ms)),
                    }
                    result
                })
                .collect()
        });
        let failed = results.iter().filter(|result| result.is_err()).count();
        if failed > 0 {
            failures.push(format!("{failed} hours of {}", dataset.name));
        }
    }
    // Runs read listings and results from the merged file, so keep it in step (also after
    // a failure: the hours that did build are in the store).
    merge_meta(store)?;
    anyhow::ensure!(failures.is_empty(), "failed to build: {}", failures.join("; "));
    Ok(())
}

/// Merges every hour's market metadata into `meta/markets.json` (+ conflicts list).
pub fn merge_meta(store: &Path) -> anyhow::Result<HashMap<String, MarketMeta>> {
    let mut merged: HashMap<String, MarketMeta> = HashMap::new();
    let mut conflicts: Vec<String> = Vec::new();
    let events = store.join("events");
    let mut metas: Vec<PathBuf> = Vec::new();
    if events.exists() {
        for dataset in std::fs::read_dir(&events)?.flatten() {
            for day in std::fs::read_dir(dataset.path())?.flatten() {
                for file in std::fs::read_dir(day.path())?.flatten() {
                    if file.file_name().to_string_lossy().ends_with(".meta.json") {
                        metas.push(file.path());
                    }
                }
            }
        }
    }
    metas.sort();
    for path in metas {
        let hour: HourMeta = serde_json::from_slice(&std::fs::read(&path)?)?;
        for market in hour.markets {
            match merged.get_mut(&market.ticker) {
                Some(existing) => conflicts.extend(existing.merge(&market)),
                None => {
                    merged.insert(market.ticker.clone(), market);
                }
            }
        }
    }
    infer_series_defaults(&mut merged);
    let dir = store.join("meta");
    std::fs::create_dir_all(&dir)?;
    let mut sorted: Vec<&MarketMeta> = merged.values().collect();
    sorted.sort_by(|a, b| a.ticker.cmp(&b.ticker));
    // Written aside then renamed: a run reading it meanwhile sees the old or the new file.
    std::fs::write(dir.join("markets.json.partial"), serde_json::to_vec(&sorted)?)?;
    std::fs::rename(dir.join("markets.json.partial"), dir.join("markets.json"))?;
    conflicts.sort();
    conflicts.dedup();
    std::fs::write(dir.join("market-conflicts.txt"), conflicts.join("\n"))?;
    println!("markets: {} merged, {} metadata conflicts (meta/market-conflicts.txt)", merged.len(), conflicts.len());
    Ok(merged)
}

/// Fills what Kalshi did not state for a market from what is certain about its series:
/// settlement decimals (and strike decimals) when every market of the series that states
/// them agrees, and the "above K" rule of directional-ladder tickers (`…-T82999.99`).
/// Each filled field is listed in `inferred`; the verifier checks inferred markets against
/// Kalshi's results like any other.
fn infer_series_defaults(markets: &mut HashMap<String, MarketMeta>) {
    use qhsim_core::market::{Family, Rule};
    let mut decimals: HashMap<String, std::collections::BTreeSet<u32>> = HashMap::new();
    let mut strike_decimals: HashMap<String, std::collections::BTreeSet<u32>> = HashMap::new();
    for market in markets.values() {
        if let Some(value) = market.decimals {
            decimals.entry(market.series.clone()).or_default().insert(value);
        }
        if let Some(value) = market.strike_decimals {
            strike_decimals.entry(market.series.clone()).or_default().insert(value);
        }
    }
    // Settlement decimals are a property of the index average, so a coin's directional
    // and range ladders share them with its 15-minute series when they state nothing.
    let mut by_coin: HashMap<String, std::collections::BTreeSet<u32>> = HashMap::new();
    for market in markets.values() {
        if let (Some(value), false) = (market.decimals, market.coin.is_empty()) {
            by_coin.entry(market.coin.clone()).or_default().insert(value);
        }
    }
    for market in markets.values_mut() {
        if market.decimals.is_none() {
            let single = |set: Option<&std::collections::BTreeSet<u32>>| set.filter(|set| set.len() == 1).and_then(|set| set.iter().next().copied());
            if let Some(value) = single(decimals.get(&market.series)).or_else(|| single(by_coin.get(&market.coin))) {
                market.decimals = Some(value);
                market.inferred.push("decimals".into());
            }
        }
        if market.strike_decimals.is_none() {
            if let Some(set) = strike_decimals.get(&market.series).filter(|set| set.len() == 1) {
                market.strike_decimals = set.iter().next().copied();
                market.inferred.push("strike_decimals".into());
            }
        }
        if market.rule.is_none() && market.family == Some(Family::HourAbove) {
            let suffix = market.ticker.rsplit('-').next().unwrap_or_default();
            if let Some(strike) = suffix.strip_prefix('T').and_then(qhsim_core::units::parse_e10) {
                market.rule = Some(Rule::Above(strike));
                market.inferred.push("rule".into());
            }
        }
    }
}

pub fn load_meta(store: &Path) -> anyhow::Result<HashMap<String, MarketMeta>> {
    let path = store.join("meta").join("markets.json");
    // Nothing recorded yet: synthetic runs list their own markets.
    if !path.exists() {
        return Ok(HashMap::new());
    }
    let list: Vec<MarketMeta> = serde_json::from_slice(&std::fs::read(path)?)?;
    Ok(list.into_iter().map(|market| (market.ticker.clone(), market)).collect())
}

pub fn verify(store: &Path, names: &[String]) -> anyhow::Result<()> {
    let meta = merge_meta(store)?;
    let datasets = selected(store, names);
    let reports: Vec<_> = datasets.par_iter().map(|dataset| verify_dataset(store, dataset.name, &meta)).collect();
    let mut markdown = format!("# Store verification — {}\n\n", utc_stamp(qhsim_core_now()));
    let dir = store.join("reports");
    std::fs::create_dir_all(&dir)?;
    for report in reports {
        let report = report?;
        markdown.push_str(&render(&report));
        markdown.push('\n');
        std::fs::write(dir.join(format!("verify-{}.json", report.dataset)), serde_json::to_vec_pretty(&report)?)?;
    }
    std::fs::write(dir.join("verify.md"), &markdown)?;
    println!("{markdown}");
    Ok(())
}

/// Coverage per dataset and day: hours, records, markets by family.
pub fn status(store: &Path) -> anyhow::Result<()> {
    let meta = load_meta(store).unwrap_or_default();
    let mut rows: BTreeMap<(String, String), (u64, u64, u64, u64)> = BTreeMap::new();
    let events = store.join("events");
    if events.exists() {
        for dataset in std::fs::read_dir(&events)?.flatten() {
            for day in std::fs::read_dir(dataset.path())?.flatten() {
                for file in std::fs::read_dir(day.path())?.flatten() {
                    if !file.file_name().to_string_lossy().ends_with(".meta.json") {
                        continue;
                    }
                    let hour: HourMeta = serde_json::from_slice(&std::fs::read(file.path())?)?;
                    let row = rows.entry((hour.dataset.clone(), day.file_name().to_string_lossy().to_string())).or_default();
                    row.0 += 1;
                    row.1 += hour.stats.records;
                    row.2 += hour.stats.deltas;
                    row.3 += hour.stats.trades;
                }
            }
        }
    }
    println!("{:<8} {:<10} {:>5} {:>13} {:>13} {:>10}", "dataset", "day", "hours", "records", "book deltas", "trades");
    for ((dataset, day), (hours, records, deltas, trades)) in rows {
        println!("{dataset:<8} {day:<10} {hours:>5} {records:>13} {deltas:>13} {trades:>10}");
    }
    let mut families: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for market in meta.values() {
        let entry = families.entry(market.family.map(|family| family.label().to_owned()).unwrap_or_else(|| "other".into())).or_default();
        entry.0 += 1;
        if market.result_yes.is_some() {
            entry.1 += 1;
        }
    }
    println!("\nmarkets known: {}", meta.len());
    for (family, (count, settled)) in families {
        println!("  {family:<14} {count:>7} ({settled} with a Kalshi result)");
    }
    Ok(())
}

fn qhsim_core_now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|duration| duration.as_millis() as i64).unwrap_or_default()
}

/// Prints a store file's header and records (optionally only some kinds) as text.
pub fn dump(path: &Path, limit: usize, kinds: &[String], market: Option<&str>, around: Option<(i64, i64)>) -> anyhow::Result<()> {
    let mut reader = qhsim_core::store::Reader::open(path)?;
    let header = reader.header.clone();
    println!("# dataset {} · {} markets · {} indices · {} symbols · receive times {} · sources {:?}", header.dataset, header.markets.len(), header.indices.len(), header.symbols.len(), if header.recv_trusted { "faithful" } else { "NOT faithful" }, header.sources);
    let mut shown = 0;
    while let Some(rec) = reader.next_rec()? {
        let text = format!("{:?}", rec.body);
        let kind = text.split([' ', '{', '(']).next().unwrap_or_default().to_owned();
        if !kinds.is_empty() && !kinds.contains(&kind) {
            continue;
        }
        if around.is_some_and(|(at, radius)| (rec.ex_ms - at).abs() > radius) {
            continue;
        }
        let named = match &rec.body {
            qhsim_core::store::Body::Snapshot { m, .. } | qhsim_core::store::Body::Delta { m, .. } | qhsim_core::store::Body::Trade { m, .. } | qhsim_core::store::Body::Life { m, .. } => format!(" [{}]", header.markets[*m as usize]),
            qhsim_core::store::Body::Cf { i, .. } => format!(" [{}]", header.indices[*i as usize]),
            _ => String::new(),
        };
        if market.is_some_and(|wanted| !named.contains(wanted)) {
            continue;
        }
        use std::io::Write;
        if writeln!(std::io::stdout().lock(), "{} ex {} {}{}", qhsim_core::time::utc_stamp(rec.recv_ms), qhsim_core::time::utc_stamp(rec.ex_ms), text.chars().take(300).collect::<String>(), named).is_err() {
            break; // reader closed the pipe
        }
        shown += 1;
        if shown >= limit {
            break;
        }
    }
    Ok(())
}
