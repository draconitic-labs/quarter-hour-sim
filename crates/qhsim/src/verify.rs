//! Store verification: does the stored record of each dataset reproduce Kalshi?
//!
//! Replays a dataset's hours in order with the same `Book` the simulator uses and checks:
//!
//! 1. **Book reconstruction** — whenever Kalshi sends a snapshot for a market whose book
//!    we have been maintaining from deltas, the two must be identical.
//! 2. **Sequence continuity** — every subscription's `seq` (including control frames).
//! 3. **Book sanity** — no level ever goes negative; how often the best bid meets or
//!    crosses the best ask.
//! 4. **Trade attribution** — each trade group (market, millisecond, level) should match
//!    a same-millisecond reduction of that level of exactly the traded size. This is what
//!    lets the replay tell trades from cancellations when estimating queue position.
//! 5. **Settlement** — strikes and settlement values recomputed from the stored CF
//!    prints (`[T−60 s, T)`, half-up) against Kalshi's posted values and results.

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

use qhsim_core::{
    book::{Book, Side},
    market::{Family, MarketMeta, Rule},
    settle::{average_rounded, average_truncated, IndexSeries},
    store::{dataset_files, Body, Channel, Reader},
    time::utc_stamp,
    units::fmt_e10,
};
use serde::Serialize;

#[derive(Debug, Default, Serialize)]
pub struct VerifyReport {
    pub dataset: String,
    pub files: usize,
    pub first_hour: Option<String>,
    pub last_hour: Option<String>,
    pub records: u64,
    pub resets: u64,
    pub hour_breaks: u64,
    pub snapshots: u64,
    pub snapshot_checks: u64,
    pub snapshot_mismatches: u64,
    pub mismatch_examples: Vec<String>,
    /// Snapshots of a live book at or after the market's close (Kalshi clears books).
    pub closing_snapshots: u64,
    /// Snapshots after a subscription restart compared with the book as it stood.
    pub resync_checks: u64,
    pub resync_differences: u64,
    pub deltas: u64,
    pub deltas_while_dark: u64,
    /// Hours with the most deltas arriving while their book was dark: (hour, dark, all).
    pub darkest_hours: Vec<(String, u64, u64)>,
    /// Why books went dark: resets, subscription ends, sequence gaps.
    pub darkened_by: BTreeMap<String, u64>,
    pub negative_levels: u64,
    pub crossed_updates: u64,
    pub crossed_markets: u64,
    pub book_seq_gaps: u64,
    pub trade_seq_gaps: u64,
    pub trades: u64,
    pub trade_groups: u64,
    pub trade_groups_exact: u64,
    pub trade_groups_covered: u64,
    pub trade_groups_unmatched: u64,
    pub trade_groups_dark: u64,
    pub cf_prints: u64,
    pub cf_conflicts: u64,
    pub settlement: SettleReport,
}

#[derive(Debug, Default, Serialize)]
pub struct SettleReport {
    pub markets_checked: u64,
    pub value_matches: u64,
    pub value_mismatches: u64,
    pub result_matches: u64,
    pub result_mismatches: u64,
    /// 15-minute strikes: the posted strike vs the average before open, rounded to the
    /// strike's decimals half-up and truncated (both are tested; Kalshi's own rule is
    /// whichever matches).
    pub strike_checks: u64,
    pub strike_half_up: u64,
    pub strike_truncated: u64,
    pub strike_neither: u64,
    pub missing_prints: u64,
    pub missing_decimals: u64,
    pub missing_rule: u64,
    pub by_family: BTreeMap<String, (u64, u64)>,
    pub examples: Vec<String>,
}

struct BookState {
    book: Book,
    valid: bool,
    /// Was valid until a subscription restart or connection reset; the next snapshot is
    /// compared with it (a "resync"), but deltas lost in between can explain a difference.
    stale: bool,
    sid: u32,
}

/// Marks every valid book stale (subscription restart, connection reset, gap, hour break).
fn darken(books: &mut HashMap<String, BookState>, only_sid: Option<u32>) {
    for state in books.values_mut().filter(|state| only_sid.is_none_or(|sid| state.sid == sid)) {
        if state.valid {
            state.stale = true;
        }
        state.valid = false;
    }
}

#[derive(Default)]
struct Attribution {
    /// (ticker, ex_ms, side, px) → (reduction from deltas, traded size, any dark).
    open: HashMap<(u32, i64, Side, i64), (i64, i64, bool)>,
}

pub fn verify_dataset(store: &Path, dataset: &str, meta: &HashMap<String, MarketMeta>) -> anyhow::Result<VerifyReport> {
    let files = dataset_files(store, dataset)?;
    let mut report = VerifyReport { dataset: dataset.to_owned(), files: files.len(), ..Default::default() };
    let mut books: HashMap<String, BookState> = HashMap::new();
    let mut last_seq: HashMap<u32, u64> = HashMap::new();
    let mut sid_channel: HashMap<u32, Channel> = HashMap::new();
    let mut crossed_markets: std::collections::HashSet<String> = Default::default();
    let mut cf: HashMap<String, IndexSeries> = HashMap::new();
    let mut attribution = Attribution::default();
    // Global market ids for attribution keys across files.
    let mut global_ids: HashMap<String, u32> = HashMap::new();
    let mut previous_hour: Option<i64> = None;
    let mut covered_hours: Vec<i64> = Vec::new();
    // Exchange clock from book and trade records only (other records can carry a local
    // time, which in the August data runs 15 s ahead).
    let mut clock = i64::MIN;

    let mut hour_dark: Vec<(String, u64, u64)> = Vec::new();
    for path in &files {
        let (dark_before, deltas_before) = (report.deltas_while_dark, report.deltas);
        let hour_ms = hour_of(path);
        if let (Some(previous), Some(hour)) = (previous_hour, hour_ms) {
            if hour != previous + 3_600_000 {
                // A missing hour: nothing carries over.
                report.hour_breaks += 1;
                for state in books.values_mut() {
                    state.valid = false;
                    state.stale = false;
                }
                last_seq.clear();
            }
        }
        previous_hour = hour_ms;
        if let Some(hour) = hour_ms {
            covered_hours.push(hour);
            report.first_hour.get_or_insert_with(|| utc_stamp(hour));
            report.last_hour = Some(utc_stamp(hour));
        }
        let mut reader = Reader::open(path)?;
        let names = reader.header.markets.clone();
        let indices = reader.header.indices.clone();
        let ids: Vec<u32> = names
            .iter()
            .map(|name| {
                let next = global_ids.len() as u32;
                *global_ids.entry(name.clone()).or_insert(next)
            })
            .collect();
        while let Some(rec) = reader.next_rec()? {
            report.records += 1;
            if matches!(rec.body, Body::Delta { .. } | Body::Trade { .. } | Body::Snapshot { .. }) {
                clock = clock.max(rec.ex_ms);
            }
            // Attribution keys older than 2 s of exchange time are final.
            if report.records % 4096 == 0 {
                flush_attribution(&mut attribution, clock.saturating_sub(2_000), &mut report);
            }
            match rec.body {
                Body::Reset => {
                    report.resets += 1;
                    *report.darkened_by.entry("reset".into()).or_default() += 1;
                    darken(&mut books, None);
                    last_seq.clear();
                }
                Body::SubStart { sid, channel } => {
                    sid_channel.insert(sid, channel);
                    last_seq.remove(&sid);
                }
                Body::SubEnd { sid, seq } => {
                    check_seq(sid, seq, &mut last_seq, &sid_channel, &mut books, &mut report);
                    if sid_channel.get(&sid) != Some(&Channel::Trade) {
                        *report.darkened_by.entry("subscription end".into()).or_default() += 1;
                        darken(&mut books, Some(sid));
                    }
                    last_seq.remove(&sid);
                }
                Body::Seq { sid, seq } => check_seq(sid, seq, &mut last_seq, &sid_channel, &mut books, &mut report),
                Body::Snapshot { m, sid, seq, bids, asks } => {
                    sid_channel.entry(sid).or_insert(Channel::Book);
                    check_seq(sid, seq, &mut last_seq, &sid_channel, &mut books, &mut report);
                    report.snapshots += 1;
                    let ticker = &names[m as usize];
                    let state = books.entry(ticker.clone()).or_insert(BookState { book: Book::default(), valid: false, stale: false, sid });
                    let mut fresh = Book::default();
                    fresh.set(&bids, &asks);
                    if state.stale && !state.valid {
                        report.resync_checks += 1;
                        if state.book != fresh {
                            report.resync_differences += 1;
                        }
                    }
                    let close = meta.get(ticker).and_then(|market| market.close_ms).or_else(|| MarketMeta::new(ticker).close_ms);
                    let closed = close.is_some_and(|close| rec.ex_ms >= close);
                    if state.valid && closed {
                        // Kalshi clears a market's book at close; the snapshot is empty.
                        report.closing_snapshots += 1;
                    } else if state.valid {
                        report.snapshot_checks += 1;
                        if state.book != fresh {
                            report.snapshot_mismatches += 1;
                            if report.mismatch_examples.len() < 10 {
                                report.mismatch_examples.push(format!("{} {}: {}", utc_stamp(rec.ex_ms), ticker, first_difference(&state.book, &fresh)));
                            }
                        }
                    }
                    state.book = fresh;
                    state.valid = true;
                    state.stale = false;
                    state.sid = sid;
                }
                Body::Delta { m, sid, seq, side, px, dq } => {
                    check_seq(sid, seq, &mut last_seq, &sid_channel, &mut books, &mut report);
                    report.deltas += 1;
                    let ticker = &names[m as usize];
                    let Some(state) = books.get_mut(ticker).filter(|state| state.valid) else {
                        report.deltas_while_dark += 1;
                        if dq < 0 {
                            attribution.open.entry((ids[m as usize], rec.ex_ms, side, px)).or_default().2 = true;
                        }
                        continue;
                    };
                    if state.book.apply(side, px, dq).is_err() {
                        report.negative_levels += 1;
                        state.valid = false;
                        state.stale = false;
                        continue;
                    }
                    if state.book.is_crossed() {
                        report.crossed_updates += 1;
                        crossed_markets.insert(ticker.clone());
                    }
                    if dq < 0 {
                        attribution.open.entry((ids[m as usize], rec.ex_ms, side, px)).or_default().0 += -dq;
                    }
                }
                Body::Trade { m, sid, seq, taker_yes, px, q } => {
                    sid_channel.entry(sid).or_insert(Channel::Trade);
                    check_seq(sid, seq, &mut last_seq, &sid_channel, &mut books, &mut report);
                    report.trades += 1;
                    // A YES taker consumed YES asks at px; a NO taker consumed YES bids.
                    let side = if taker_yes { Side::Ask } else { Side::Bid };
                    let entry = attribution.open.entry((ids[m as usize], rec.ex_ms, side, px)).or_default();
                    entry.1 += q;
                    if !books.get(&names[m as usize]).is_some_and(|state| state.valid) {
                        entry.2 = true;
                    }
                }
                Body::Cf { i, src_ms, v, .. } => {
                    report.cf_prints += 1;
                    let series = cf.entry(indices[i as usize].clone()).or_default();
                    series.insert(src_ms, v);
                }
                _ => {}
            }
        }
        hour_dark.push((hour_ms.map(utc_stamp).unwrap_or_default(), report.deltas_while_dark - dark_before, report.deltas - deltas_before));
    }
    flush_attribution(&mut attribution, i64::MAX, &mut report);
    hour_dark.sort_by(|a, b| b.1.cmp(&a.1));
    report.darkest_hours = hour_dark.into_iter().take(8).collect();
    report.crossed_markets = crossed_markets.len() as u64;
    report.cf_conflicts = cf.values().map(|series| series.conflicts).sum();

    // Settlement over markets whose whole settlement minute lies inside covered hours.
    let covered: std::collections::BTreeSet<i64> = covered_hours.into_iter().collect();
    let inside = |at: i64| covered.contains(&(at.div_euclid(3_600_000) * 3_600_000));
    let mut tickers: Vec<&String> = meta.keys().collect();
    tickers.sort();
    for ticker in tickers {
        let market = &meta[ticker];
        let (Some(close), Some(index)) = (market.close_ms, market.index_id.as_ref()) else { continue };
        if !(inside(close - 60_000) && inside(close - 1)) {
            continue;
        }
        let Some(series) = cf.get(index) else { continue };
        settle_check(market, series, close, &mut report.settlement);
    }
    Ok(report)
}

fn settle_check(market: &MarketMeta, series: &IndexSeries, close: i64, report: &mut SettleReport) {
    let mut family = market.family.map(Family::label).unwrap_or("other").to_owned();
    if !market.inferred.is_empty() {
        family.push_str(&format!(" (inferred {})", market.inferred.join("+")));
    }
    let Some(decimals) = market.decimals else {
        report.missing_decimals += 1;
        return;
    };
    let Some(value) = series.settlement(close, decimals) else {
        report.missing_prints += 1;
        return;
    };
    report.markets_checked += 1;
    let mut ok = true;
    if let Some(posted) = market.expiration_value {
        if posted == value {
            report.value_matches += 1;
        } else {
            report.value_mismatches += 1;
            ok = false;
            example(report, format!("{} value: ours {} posted {}", market.ticker, fmt_e10(value), fmt_e10(posted)));
        }
    }
    match (market.rule, market.result_yes) {
        (Some(rule), Some(result)) => {
            if rule.yes(value) == result {
                report.result_matches += 1;
            } else {
                report.result_mismatches += 1;
                ok = false;
                example(report, format!("{} result: ours {} Kalshi {} (value {}, rule {:?})", market.ticker, rule.yes(value), result, fmt_e10(value), rule));
            }
        }
        (None, Some(_)) => report.missing_rule += 1,
        _ => {}
    }
    // 15-minute strike = the same average before open, at the strike's decimals.
    if let (Some(Family::Up15m), Some(Rule::AtLeast(strike)), Some(open)) = (market.family, market.rule, market.open_ms) {
        let (count, sum) = series.window(open);
        if count == 60 {
            let digits = market.strike_decimals.unwrap_or(decimals);
            let half_up = average_rounded(sum, count, digits);
            let truncated = average_truncated(sum, count, digits);
            report.strike_checks += 1;
            match (half_up == strike, truncated == strike) {
                (true, true) => {
                    report.strike_half_up += 1;
                    report.strike_truncated += 1;
                }
                (true, false) => report.strike_half_up += 1,
                (false, true) => report.strike_truncated += 1,
                (false, false) => {
                    report.strike_neither += 1;
                    ok = false;
                    example(report, format!("{} strike: half-up {} truncated {} posted {}", market.ticker, fmt_e10(half_up), fmt_e10(truncated), fmt_e10(strike)));
                }
            }
        }
    }
    let entry = report.by_family.entry(family).or_default();
    if ok {
        entry.0 += 1;
    } else {
        entry.1 += 1;
    }
}

fn example(report: &mut SettleReport, text: String) {
    if report.examples.len() < 20 {
        report.examples.push(text);
    }
}

fn check_seq(sid: u32, seq: u64, last_seq: &mut HashMap<u32, u64>, sid_channel: &HashMap<u32, Channel>, books: &mut HashMap<String, BookState>, report: &mut VerifyReport) {
    if sid == 0 {
        return; // sequence-free source (tape datasets)
    }
    if let Some(previous) = last_seq.insert(sid, seq) {
        if seq != previous + 1 {
            match sid_channel.get(&sid) {
                Some(Channel::Trade) => report.trade_seq_gaps += 1,
                _ => {
                    report.book_seq_gaps += 1;
                    *report.darkened_by.entry("sequence gap".into()).or_default() += 1;
                    darken(books, Some(sid));
                }
            }
        }
    }
}

fn flush_attribution(attribution: &mut Attribution, before_ex_ms: i64, report: &mut VerifyReport) {
    attribution.open.retain(|(_, ex_ms, ..), (reduction, traded, dark)| {
        if *ex_ms >= before_ex_ms {
            return true;
        }
        if *traded > 0 {
            report.trade_groups += 1;
            if *dark {
                report.trade_groups_dark += 1;
            } else if *reduction == *traded {
                report.trade_groups_exact += 1;
            } else if *reduction >= *traded {
                report.trade_groups_covered += 1;
            } else {
                report.trade_groups_unmatched += 1;
            }
        }
        false
    });
}

/// The first level where two books differ, best prices first.
fn first_difference(rebuilt: &Book, snapshot: &Book) -> String {
    for (side, name) in [(Side::Bid, "bid"), (Side::Ask, "ask")] {
        let mut prices: Vec<i64> = rebuilt.side(side).iter().chain(snapshot.side(side)).map(|(px, _)| *px).collect();
        prices.sort_unstable();
        prices.dedup();
        if side == Side::Bid {
            prices.reverse();
        }
        for px in prices {
            let (ours, theirs) = (rebuilt.qty_at(side, px), snapshot.qty_at(side, px));
            if ours != theirs {
                return format!("{name} {px} pips: rebuilt {ours} vs snapshot {theirs} (levels {}/{} vs {}/{})", rebuilt.bids.len(), rebuilt.asks.len(), snapshot.bids.len(), snapshot.asks.len());
            }
        }
    }
    "identical".into()
}

fn hour_of(path: &Path) -> Option<i64> {
    let hour: i64 = path.file_stem()?.to_str()?.parse().ok()?;
    let day = path.parent()?.file_name()?.to_str()?;
    Some(qhsim_core::time::parse_rfc3339_ms(&format!("{day}T00:00:00Z"))? + hour * 3_600_000)
}

/// Markdown summary of a report.
pub fn render(report: &VerifyReport) -> String {
    let pct = |part: u64, whole: u64| if whole == 0 { "—".to_owned() } else { format!("{:.2}%", 100.0 * part as f64 / whole as f64) };
    let settle = &report.settlement;
    let mut out = String::new();
    out.push_str(&format!("## Dataset `{}`\n\n", report.dataset));
    out.push_str(&format!("- Hours: {} ({} → {}), {} breaks in the hour sequence; {} records; {} connection resets.\n", report.files, report.first_hour.as_deref().unwrap_or("—"), report.last_hour.as_deref().unwrap_or("—"), report.hour_breaks, report.records, report.resets));
    // A tape (backfill) has candle tops and a trade tape, no deltas or sequence numbers:
    // the book and trade-matching checks do not apply. Its listings (results, settlement
    // values) are checked against the CF prints of the datasets that recorded those hours
    // (their Settlement lines include every listed market they cover).
    if report.dataset == "bf" {
        out.push_str(&format!(
            "- Tape dataset: {} one-minute candle tops and {} trade prints; no deltas or sequence numbers, so book rebuilds and trade/reduction matching do not apply. Its listings' results and settlement values are checked in the `harvest` and `rec` Settlement lines (markets whose hours those datasets recorded).\n",
            report.snapshots, report.trades
        ));
        return out;
    }
    out.push_str(&format!(
        "- Books: {} snapshots, {} compared with a live book rebuilt from deltas → **{} mismatches** ({} more were Kalshi's empty book at close); {} resync snapshots compared with the book before a restart ({} differ — deltas lost during the restart can explain these); {} deltas ({} while dark); {} negative levels; {} crossed updates in {} markets.\n",
        report.snapshots, report.snapshot_checks, report.snapshot_mismatches, report.closing_snapshots, report.resync_checks, report.resync_differences, report.deltas, report.deltas_while_dark, report.negative_levels, report.crossed_updates, report.crossed_markets
    ));
    out.push_str(&format!("- Sequence gaps: {} book, {} trade. Books darkened by: {:?}.\n", report.book_seq_gaps, report.trade_seq_gaps, report.darkened_by));
    if report.deltas_while_dark > 0 {
        let hours: Vec<String> = report.darkest_hours.iter().filter(|(_, dark, _)| *dark > 0).map(|(hour, dark, all)| format!("{hour} {dark}/{all}")).collect();
        out.push_str(&format!("- Darkest hours (deltas while dark / all): {}.\n", hours.join("; ")));
    }
    let lit = report.trade_groups - report.trade_groups_dark;
    out.push_str(&format!(
        "- Trades: {} prints in {} level groups; of {} groups on a live book, {} ({}) match a same-ms reduction exactly, {} more are covered by a larger reduction, {} unmatched; {} groups fell while the book was dark.\n",
        report.trades,
        report.trade_groups,
        lit,
        report.trade_groups_exact,
        pct(report.trade_groups_exact, lit),
        report.trade_groups_covered,
        report.trade_groups_unmatched,
        report.trade_groups_dark
    ));
    out.push_str(&format!("- CF prints: {} ({} conflicting duplicates).\n", report.cf_prints, report.cf_conflicts));
    out.push_str(&format!(
        "- Settlement: {} markets recomputed; values {} match / {} differ; results {} / {}; 15-minute strikes {} checked: {} equal the half-up average, {} the truncated average, {} neither; skipped: {} missing prints, {} unknown decimals, {} unknown rule.\n",
        settle.markets_checked, settle.value_matches, settle.value_mismatches, settle.result_matches, settle.result_mismatches, settle.strike_checks, settle.strike_half_up, settle.strike_truncated, settle.strike_neither, settle.missing_prints, settle.missing_decimals, settle.missing_rule
    ));
    for (family, (good, bad)) in &settle.by_family {
        out.push_str(&format!("  - {family}: {good} fully consistent, {bad} with a difference\n"));
    }
    if !report.mismatch_examples.is_empty() {
        out.push_str("\nBook mismatches (first 10):\n\n");
        for example in &report.mismatch_examples {
            out.push_str(&format!("- {example}\n"));
        }
    }
    if !settle.examples.is_empty() {
        out.push_str("\nSettlement differences (first 20):\n\n");
        for example in &settle.examples {
            out.push_str(&format!("- {example}\n"));
        }
    }
    out
}
