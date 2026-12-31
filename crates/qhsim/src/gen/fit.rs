//! Fitting the order-flow tables from the store (counts over exposure).
//!
//! The recordings are replayed market by market with the same `Book` the simulator uses.
//! For every book change, the state just before it (`state::project`) and the event type
//! are recorded; between changes, the time spent in each state accumulates as exposure,
//! so λ̂_e(x) = N_e(x) / T(x). Reductions of a level are held until their millisecond is
//! over and matched with that millisecond's trade prints first (97–99 % of trade groups
//! match exactly, `qhsim store verify`): matched volume is a market order, the rest is a
//! cancellation. Counts and exposure are kept per UTC day, so parameter uncertainty can be
//! estimated by resampling days (`model.rs`), and named days can be held out entirely for
//! validation.
//!
//! The state includes the fair value's move over the next `LEAD_MS` (`state.rs`), so
//! records are processed a few seconds behind reading: every CF print is known
//! `LOOKAHEAD_MS` before the records around it are counted.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use qhsim_core::{
    book::{Book, Side},
    fair::{p_yes, Volatility, WindowState},
    market::{Family, MarketMeta},
    settle::IndexSeries,
    store::{dataset_files, Body, Reader},
    time::utc_date,
    units::{Px, Qty, E10_SCALE},
};
use serde::{Deserialize, Serialize};

use super::state::{lead_rel, orient, project, tick_at, EventKind, State, LEAD_MS, N_KINDS, N_SIZE_CELLS, N_STATES};

/// Records are counted this long (exchange time) after they are read, so prints up to
/// `LEAD_MS` ahead have arrived (CF prints reach the recorders up to ~1–2 s late).
const LOOKAHEAD_MS: i64 = LEAD_MS + 3_000;

/// Reservoir size per sample cell.
const RESERVOIR: usize = 4000;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DayTable {
    pub counts: Vec<[f64; N_KINDS]>,
    pub exposure: Vec<f64>,
}

impl DayTable {
    fn new() -> Self {
        Self { counts: vec![[0.0; N_KINDS]; N_STATES], exposure: vec![0.0; N_STATES] }
    }
}

/// Everything fitted: per-day count/exposure tables and pooled size samples.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Fitted {
    pub days: BTreeMap<String, DayTable>,
    /// Per (kind × size cell): market orders and best-level cancels as a ratio of the best
    /// level's size before the event; adds as contracts; deep cancels as a ratio of their
    /// level.
    pub sizes: Vec<Vec<f32>>,
    /// Per (side × size cell): where a new inside quote sat relative to the fair value, in
    /// local ticks on its own side (bid: fair − price; ask: price − fair; canonical side).
    /// Makers re-quote around the fair value, not around the old best.
    pub inside_fair: Vec<Vec<f32>>,
    /// Per deep kind: the level (2 = second best, …) deep events touched.
    pub deep_levels: Vec<Vec<u8>>,
    /// Gaps between consecutive market orders in one market (ms), for the burst kernel.
    pub mo_gaps_ms: Vec<f32>,
    /// Market order sizes (series size units) per (canonical sell/buy × lead class ×
    /// size cell): informed orders (`state::lead_rel` 0) can be larger.
    pub mo_sizes: Vec<Vec<f32>>,
    /// The same gaps, by the lead class of the earlier market order.
    pub mo_gaps_by_rel: Vec<Vec<f32>>,
    /// Per (canonical side × size cell): how many local ticks behind the best a new deep
    /// order sat (deep orders fill holes behind the best as often as they join levels).
    pub deep_add_ticks: Vec<Vec<u16>>,
    /// Size of the best level that appears after a best level is emptied (contracts),
    /// per side × size cell (replenishment).
    pub refill: Vec<Vec<f32>>,
    /// Typical best-level size per series (median, contracts): add sizes are stored in
    /// these units (queue quantities normalized by a size scale).
    pub series_scale: BTreeMap<String, f32>,
    /// One-sided books: per (τ bucket × p bucket × missing side), exposure (s) and how
    /// often a quote appeared on the empty side.
    pub one_sided: Vec<(f64, f64)>,
    pub events: u64,
    pub sources: Vec<String>,
    pub held_out: Vec<String>,
    #[serde(skip)]
    seen: Vec<u64>,
    #[serde(skip)]
    seen_mo: Vec<u64>,
    #[serde(skip)]
    seen_deep: Vec<u64>,
    /// While true (records of a held-out day) no samples are kept.
    #[serde(skip)]
    frozen: bool,
    #[serde(skip)]
    best_sizes: HashMap<String, (Vec<f32>, u64)>,
}

impl Fitted {
    fn new() -> Self {
        Self {
            sizes: vec![Vec::new(); N_KINDS * N_SIZE_CELLS],
            inside_fair: vec![Vec::new(); 2 * N_SIZE_CELLS],
            deep_levels: vec![Vec::new(); N_KINDS],
            refill: vec![Vec::new(); 2 * N_SIZE_CELLS],
            mo_sizes: vec![Vec::new(); 2 * 3 * N_SIZE_CELLS],
            mo_gaps_by_rel: vec![Vec::new(); 3],
            deep_add_ticks: vec![Vec::new(); 2 * N_SIZE_CELLS],
            seen_deep: vec![0; 2 * N_SIZE_CELLS],
            seen_mo: vec![0; 2 * 3 * N_SIZE_CELLS + 3],
            one_sided: vec![(0.0, 0.0); N_SIZE_CELLS * 2],
            seen: vec![0; N_KINDS * N_SIZE_CELLS + 2 * N_SIZE_CELLS * 2 + N_KINDS + 1],
            ..Default::default()
        }
    }

    /// Deterministic reservoir sampling (a hash of the running count decides).
    fn sample<T: Copy>(list: &mut Vec<T>, seen: &mut u64, value: T) {
        *seen += 1;
        if list.len() < RESERVOIR {
            list.push(value);
            return;
        }
        let mut x = seen.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        let slot = (x % *seen) as usize;
        if slot < RESERVOIR {
            list[slot] = value;
        }
    }

    fn size(&mut self, kind: EventKind, cell: usize, value: f32) {
        if self.frozen {
            return;
        }
        let index = kind.index() * N_SIZE_CELLS + cell;
        Self::sample(&mut self.sizes[index], &mut self.seen[index], value);
    }

    fn inside(&mut self, side: Side, cell: usize, ticks_from_fair: f32) {
        if self.frozen {
            return;
        }
        let index = usize::from(side == Side::Ask) * N_SIZE_CELLS + cell;
        let seen = N_KINDS * N_SIZE_CELLS + index;
        Self::sample(&mut self.inside_fair[index], &mut self.seen[seen], ticks_from_fair);
    }

    fn refill_sample(&mut self, side: Side, cell: usize, size: f32) {
        if self.frozen {
            return;
        }
        let index = usize::from(side == Side::Ask) * N_SIZE_CELLS + cell;
        let seen = N_KINDS * N_SIZE_CELLS + 2 * N_SIZE_CELLS + index;
        Self::sample(&mut self.refill[index], &mut self.seen[seen], size);
    }

    fn deep(&mut self, kind: EventKind, level: u8) {
        if self.frozen {
            return;
        }
        let seen = N_KINDS * N_SIZE_CELLS + 4 * N_SIZE_CELLS + kind.index();
        Self::sample(&mut self.deep_levels[kind.index()], &mut self.seen[seen], level);
    }

    /// Records a best-level size of `series` (for its size scale).
    fn best_size(&mut self, series: &str, size: f32) {
        if self.frozen {
            return;
        }
        let entry = self.best_sizes.entry(series.to_owned()).or_default();
        let (list, seen) = entry;
        Self::sample(list, seen, size);
    }

    /// The series' size scale so far (None until enough samples).
    fn scale(&self, series: &str) -> Option<f32> {
        let (list, _) = self.best_sizes.get(series)?;
        if list.len() < 500 {
            return None;
        }
        let mut sorted = list.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        Some(sorted[sorted.len() / 2].max(0.01))
    }

    fn mo_gap(&mut self, gap_ms: f32, rel: usize) {
        if self.frozen {
            return;
        }
        let last = self.seen.len() - 1;
        Self::sample(&mut self.mo_gaps_ms, &mut self.seen[last], gap_ms);
        let seen = 2 * 3 * N_SIZE_CELLS + rel;
        Self::sample(&mut self.mo_gaps_by_rel[rel], &mut self.seen_mo[seen], gap_ms);
    }

    fn deep_add(&mut self, side: Side, cell: usize, ticks: u16) {
        if self.frozen {
            return;
        }
        let index = usize::from(side == Side::Ask) * N_SIZE_CELLS + cell;
        Self::sample(&mut self.deep_add_ticks[index], &mut self.seen_deep[index], ticks);
    }

    /// A market order's size (series units), canonical kind, by lead class.
    fn mo_size(&mut self, canonical: EventKind, rel: usize, cell: usize, units: f32) {
        if self.frozen {
            return;
        }
        let index = (usize::from(canonical == EventKind::MarketBuy) * 3 + rel) * N_SIZE_CELLS + cell;
        Self::sample(&mut self.mo_sizes[index], &mut self.seen_mo[index], units);
    }
}

#[derive(Debug, Clone, Copy)]
struct Reduction {
    side: Side,
    px: Px,
    qty: Qty,
    state: State,
    best: bool,
    level_before: Qty,
    depth: u8,
    claimed: Qty,
}

struct Track {
    meta: MarketMeta,
    index: Option<String>,
    grid: Vec<(Px, Px, Px)>,
    book: Book,
    valid: bool,
    sid: u32,
    p_star: Option<f64>,
    /// The fair value's move over the next `LEAD_MS` (probability, YES orientation).
    lead: f64,
    /// The second `p_star` and `lead` were computed for (prints are whole seconds).
    fair_second: i64,
    state: Option<State>,
    since_ms: i64,
    pending_ms: i64,
    pending: Vec<Reduction>,
    /// The last market order: (ms, lead class).
    last_mo: Option<(i64, usize)>,
    /// One-sided exposure key while the book has one side empty.
    one_sided: Option<usize>,
    scale: Option<f32>,
    scale_age: u32,
}

/// A market's tick grid: its listing's, else the family default.
pub fn grid_for(meta: &MarketMeta) -> Vec<(Px, Px, Px)> {
    default_grid(meta)
}

/// Default grid when a market's listing did not state one.
fn default_grid(meta: &MarketMeta) -> Vec<(Px, Px, Px)> {
    if !meta.price_ranges.is_empty() {
        return meta.price_ranges.iter().map(|range| (range.start, range.end, range.step)).collect();
    }
    match meta.family {
        // 15-minute series: 0.001 outside 0.10–0.90, 0.01 inside.
        Some(Family::Up15m) => vec![(0, 1000, 10), (1000, 9000, 100), (9000, 10_000, 10)],
        _ => vec![(0, 10_000, 100)],
    }
}

struct Fitter<'a> {
    known: &'a HashMap<String, MarketMeta>,
    held_out: &'a BTreeSet<String>,
    fitted: Fitted,
    tracks: HashMap<String, Track>,
    indices: HashMap<String, (IndexSeries, Volatility, Vec<String>)>,
    /// Markets already fitted from an earlier (preferred) dataset: two recorders that ran
    /// at the same time must not count the same order flow twice.
    skip: std::collections::HashSet<String>,
    /// (UTC day number, held out?) of the record being processed.
    day: (i64, bool),
}

impl Fitter<'_> {
    fn track(&mut self, ticker: &str) -> Option<&mut Track> {
        if !self.tracks.contains_key(ticker) {
            if self.skip.contains(ticker) {
                return None;
            }
            let meta = self.known.get(ticker).cloned().unwrap_or_else(|| MarketMeta::new(ticker));
            if !matches!(meta.family, Some(Family::Up15m | Family::HourAbove | Family::HourRange)) || meta.rule.is_none() || meta.decimals.is_none() || meta.close_ms.is_none() {
                return None;
            }
            let index = meta.index_id.clone();
            if let Some(name) = &index {
                self.indices.entry(name.clone()).or_default().2.push(ticker.to_owned());
            }
            let grid = default_grid(&meta);
            self.tracks.insert(ticker.to_owned(), Track { meta, index, grid, book: Book::default(), valid: false, sid: 0, p_star: None, lead: 0.0, fair_second: i64::MIN, state: None, since_ms: 0, pending_ms: i64::MIN, pending: Vec::new(), last_mo: None, one_sided: None, scale: None, scale_age: 0 });
        }
        self.tracks.get_mut(ticker)
    }

    /// Fair value of a track at `now_ms`, and its move over the next `LEAD_MS`, from the
    /// index's prints (the series already holds those ahead; volatility is as of now).
    fn fair(indices: &HashMap<String, (IndexSeries, Volatility, Vec<String>)>, track: &Track, now_ms: i64) -> Option<(f64, f64)> {
        let (series, vol, _) = indices.get(track.index.as_ref()?)?;
        fair_and_lead(series, vol.sigma()?, track.meta.rule?, track.meta.decimals?, track.meta.close_ms?, now_ms)
    }

    /// Moves a track's clock to `now_ms`, never backwards (records reach the fitter in
    /// arrival order and CF prints carry their own clock), splitting its exposure at every
    /// whole second on the way: there the fair value as of then (prints with source time ≤
    /// then) and its lead are recomputed — the definition the generator uses.
    fn advance(&mut self, ticker: &str, now_ms: i64) {
        loop {
            let Some(track) = self.tracks.get(ticker) else { return };
            let since = track.since_ms;
            let now = now_ms.max(since);
            let boundary = (since.div_euclid(1000) + 1) * 1000;
            let accruing = track.state.is_some() || track.one_sided.is_some();
            if boundary > now || !accruing || now - since > 3_600_000 {
                self.step_to(ticker, now);
                return;
            }
            self.step_to(ticker, boundary);
        }
    }

    /// Ends the current exposure interval of a track at `now_ms`, then re-projects.
    fn step_to(&mut self, ticker: &str, now_ms: i64) {
        let Some(track) = self.tracks.get_mut(ticker) else { return };
        let day = utc_date(now_ms);
        let held_out = self.held_out.contains(&day);
        let dt = (now_ms - track.since_ms).max(0) as f64 / 1000.0;
        if let Some(state) = track.state {
            if dt > 0.0 && !held_out {
                self.fitted.days.entry(day).or_insert_with(DayTable::new).exposure[state.index] += dt;
            }
        }
        if let Some(key) = track.one_sided {
            if dt > 0.0 && !held_out {
                self.fitted.one_sided[key].0 += dt;
            }
        }
        let second = now_ms.div_euclid(1000);
        if second != track.fair_second {
            let fair = Self::fair(&self.indices, track, now_ms);
            track.p_star = fair.map(|(p, _)| p);
            track.lead = fair.map_or(0.0, |(_, lead)| lead);
            track.fair_second = second;
        }
        track.since_ms = now_ms;
        let close = track.meta.close_ms.unwrap_or(i64::MAX);
        let tau = (close - now_ms) as f64 / 1000.0;
        track.state = if track.valid && now_ms < close {
            track.p_star.and_then(|p| project(&track.book, p, track.lead, tau, &track.grid))
        } else {
            None
        };
        // One side empty (the other present): its own exposure, keyed like size cells.
        track.one_sided = match (track.valid && now_ms < close, track.p_star, track.book.best_bid(), track.book.best_ask()) {
            (true, Some(p), None, Some(_)) | (true, Some(p), Some(_), None) => {
                let missing_bid = track.book.best_bid().is_none();
                let mirrored = p > 0.5;
                let canonical_missing_ask = missing_bid == mirrored;
                Some(one_sided_key(tau, p, canonical_missing_ask))
            }
            _ => None,
        };
        // Best-level sizes for the series' size scale (and refresh the cached scale).
        if track.state.is_some() {
            let series = track.meta.series.clone();
            let sizes = [track.book.best_bid(), track.book.best_ask()];
            track.scale_age += 1;
            let refresh = track.scale.is_none() || track.scale_age > 5000;
            for (_, qty) in sizes.into_iter().flatten() {
                self.fitted.best_size(&series, qty as f32 / 100.0);
            }
            if refresh {
                let scale = self.fitted.scale(&series);
                if let Some(track) = self.tracks.get_mut(ticker) {
                    track.scale = scale;
                    track.scale_age = 0;
                }
            }
        }
    }

    fn count(&mut self, kind: EventKind, state: State, at_ms: i64) {
        let day = utc_date(at_ms);
        if self.held_out.contains(&day) {
            return;
        }
        self.fitted.events += 1;
        self.fitted.days.entry(day).or_insert_with(DayTable::new).counts[state.index][orient(kind, state.mirrored).index()] += 1.0;
    }

    /// Finalizes a track's held reductions: trade-claimed volume becomes market orders,
    /// the rest cancellations.
    fn flush(&mut self, ticker: &str) {
        let Some(track) = self.tracks.get_mut(ticker) else { return };
        if track.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut track.pending);
        let at = track.pending_ms;
        // These reductions belong to their own millisecond's day (held-out or not).
        let frozen = std::mem::replace(&mut self.fitted.frozen, self.held_out.contains(&utc_date(at)));
        self.flush_reductions(ticker, pending, at);
        self.fitted.frozen = frozen;
    }

    fn flush_reductions(&mut self, ticker: &str, pending: Vec<Reduction>, at: i64) {
        let mut market: [Option<(State, Qty, Qty)>; 2] = [None, None];
        let mut cancels = Vec::new();
        for reduction in pending {
            let side_index = usize::from(reduction.side == Side::Ask);
            if reduction.claimed > 0 {
                let entry = market[side_index].get_or_insert((reduction.state, 0, if reduction.best { reduction.level_before } else { 0 }));
                entry.1 += reduction.claimed;
            }
            if reduction.qty > reduction.claimed {
                cancels.push(Reduction { qty: reduction.qty - reduction.claimed, ..reduction });
            }
        }
        let mut first_rel = None;
        for (side_index, group) in market.iter().enumerate() {
            let Some((state, volume, best_before)) = *group else { continue };
            // A YES-taker lifts asks (MarketBuy); a NO-taker hits bids (MarketSell).
            let kind = if side_index == 1 { EventKind::MarketBuy } else { EventKind::MarketSell };
            self.count(kind, state, at);
            let canonical = orient(kind, state.mirrored);
            let rel = lead_rel(state.index, canonical);
            first_rel.get_or_insert(rel);
            // Market order size in the series' size units (a ratio to the best queue has
            // huge outliers when a sweep meets a tiny best level).
            let _ = best_before;
            if let Some(scale) = self.tracks.get(ticker).and_then(|track| track.scale) {
                let units = volume as f32 / 100.0 / scale;
                self.fitted.size(canonical, state.size_cell, units);
                self.fitted.mo_size(canonical, rel, state.size_cell, units);
            }
        }
        if let Some(rel) = first_rel {
            if let Some(track) = self.tracks.get_mut(ticker) {
                if let Some((last, last_rel)) = track.last_mo.replace((at, rel)) {
                    let gap = (at - last) as f32;
                    self.fitted.mo_gap(gap, last_rel);
                }
            }
        }
        for cancel in cancels {
            let kind = match (cancel.side, cancel.best) {
                (Side::Bid, true) => EventKind::CancelBestBid,
                (Side::Ask, true) => EventKind::CancelBestAsk,
                (Side::Bid, false) => EventKind::CancelDeepBid,
                (Side::Ask, false) => EventKind::CancelDeepAsk,
            };
            self.count(kind, cancel.state, at);
            let canonical = orient(kind, cancel.state.mirrored);
            if cancel.level_before > 0 {
                self.fitted.size(canonical, cancel.state.size_cell, cancel.qty as f32 / cancel.level_before as f32);
            }
            if !cancel.best {
                self.fitted.deep(canonical, cancel.depth);
            }
        }
    }

    fn on_delta(&mut self, ticker: &str, side: Side, px: Px, dq: Qty, ex_ms: i64) {
        let Some(track) = self.track(ticker) else { return };
        if !track.valid {
            return;
        }
        let pending_ms = track.pending_ms;
        if ex_ms > pending_ms && !track.pending.is_empty() {
            self.flush(ticker);
        }
        self.advance(ticker, ex_ms);
        let track = self.tracks.get_mut(ticker).expect("tracked");
        track.pending_ms = ex_ms;
        let state = track.state;
        let best_bid = track.book.best_bid().map(|(px, _)| px);
        let best_ask = track.book.best_ask().map(|(px, _)| px);
        let best = match side {
            Side::Bid => best_bid,
            Side::Ask => best_ask,
        };
        let level_before = track.book.qty_at(side, px);
        let depth = track.book.side(side).iter().filter(|(level, _)| match side {
            Side::Bid => *level >= px,
            Side::Ask => *level <= px,
        }).count() as u8;
        let tick = tick_at(&track.grid, px).max(1);
        if track.book.apply(side, px, dq).is_err() {
            track.valid = false;
            track.state = None;
            track.one_sided = None;
            return;
        }
        let emptied_best = dq < 0 && best == Some(px) && track.book.qty_at(side, px) == 0;
        // A quote on an empty side while the other side stands: the one-sided refill event.
        if dq > 0 && best.is_none() {
            if let Some(key) = track.one_sided {
                if !self.held_out.contains(&utc_date(ex_ms)) {
                    self.fitted.one_sided[key].1 += 1.0;
                }
            }
        }
        let new_best_qty = track.book.best(side).map(|(_, qty)| qty);
        let Some(state) = state else {
            self.advance(ticker, ex_ms);
            return;
        };
        if dq > 0 {
            let kind = match (side, best) {
                (Side::Bid, Some(b)) if px > b => EventKind::AddInsideBid,
                (Side::Ask, Some(a)) if px < a => EventKind::AddInsideAsk,
                (Side::Bid, Some(b)) if px == b => EventKind::AddBestBid,
                (Side::Ask, Some(a)) if px == a => EventKind::AddBestAsk,
                (Side::Bid, None) => EventKind::AddInsideBid,
                (Side::Ask, None) => EventKind::AddInsideAsk,
                (Side::Bid, _) => EventKind::AddDeepBid,
                (Side::Ask, _) => EventKind::AddDeepAsk,
            };
            self.count(kind, state, ex_ms);
            let canonical = orient(kind, state.mirrored);
            if let Some(scale) = self.tracks.get(ticker).and_then(|track| track.scale) {
                self.fitted.size(canonical, state.size_cell, dq as f32 / 100.0 / scale);
            }
            match kind {
                EventKind::AddInsideBid | EventKind::AddInsideAsk => {
                    if let Some(fair) = self.tracks.get(ticker).and_then(|track| track.p_star) {
                        let fair_px = fair * 10_000.0;
                        let ticks = match side {
                            Side::Bid => (fair_px - px as f64) / tick as f64,
                            Side::Ask => (px as f64 - fair_px) / tick as f64,
                        };
                        self.fitted.inside(canonical.side(), state.size_cell, ticks as f32);
                    }
                    let _ = best;
                }
                EventKind::AddDeepBid | EventKind::AddDeepAsk => {
                    self.fitted.deep(canonical, depth.max(2));
                    if let Some(best) = best {
                        let behind = match side {
                            Side::Bid => best - px,
                            Side::Ask => px - best,
                        } / tick;
                        if behind >= 1 {
                            self.fitted.deep_add(canonical.side(), state.size_cell, behind.min(u16::MAX as Px) as u16);
                        }
                    }
                }
                _ => {}
            }
        } else if dq < 0 {
            let track = self.tracks.get_mut(ticker).expect("tracked");
            track.pending.push(Reduction { side, px, qty: -dq, state, best: best == Some(px), level_before, depth: depth.max(1), claimed: 0 });
            if emptied_best {
                if let (Some(size), Some(scale)) = (new_best_qty, self.tracks.get(ticker).and_then(|track| track.scale)) {
                    let canonical_side = if state.mirrored { side.opposite() } else { side };
                    self.fitted.refill_sample(canonical_side, state.size_cell, size as f32 / 100.0 / scale);
                }
            }
        }
        self.advance(ticker, ex_ms);
    }

    fn on_trade(&mut self, ticker: &str, taker_yes: bool, px: Px, qty: Qty, ex_ms: i64) {
        let Some(track) = self.track(ticker) else { return };
        let hit = if taker_yes { Side::Ask } else { Side::Bid };
        let mut left = qty;
        for reduction in track.pending.iter_mut().filter(|reduction| reduction.side == hit && reduction.px == px) {
            let take = (reduction.qty - reduction.claimed).min(left);
            reduction.claimed += take;
            left -= take;
            if left == 0 {
                break;
            }
        }
        let _ = ex_ms;
    }

    /// A print is read (`LOOKAHEAD_MS` before the records around it are counted).
    fn read_cf(&mut self, index: &str, src_ms: i64, value: i64) {
        let entry = self.indices.entry(index.to_owned()).or_default();
        entry.0.insert(src_ms, value);
        if entry.0.len() > 20_000 {
            entry.0.prune_before(src_ms - 3_600_000 * 3);
        }
    }

    /// A print is reached (in arrival order): it updates the volatility estimate and moves
    /// its markets' clocks (never backwards); fair values follow the prints' own clock in
    /// `advance`.
    fn on_cf(&mut self, index: &str, src_ms: i64, value: i64) {
        let entry = self.indices.entry(index.to_owned()).or_default();
        entry.1.observe(src_ms, value as f64 / E10_SCALE as f64);
        // Quiet markets keep accruing exposure (their state moves with the fair value even
        // when their book does not).
        // Markets an hour past close leave the index's list.
        let tracks = &self.tracks;
        entry.2.retain(|ticker| tracks.get(ticker).is_some_and(|track| track.meta.close_ms.is_none_or(|close| close + 3_600_000 > src_ms)));
        let markets = entry.2.clone();
        for ticker in markets {
            if self.tracks.get(&ticker).is_some_and(|track| track.valid && track.meta.close_ms.is_some_and(|close| src_ms <= close + 1000)) {
                self.advance(&ticker, src_ms);
            }
        }
    }

    /// Books go dark at `now_ms`: exposure accrues up to then, nothing after.
    fn darken(&mut self, sid: Option<u32>, now_ms: i64) {
        let mut tickers: Vec<String> = self.tracks.iter().filter(|(_, track)| sid.is_none_or(|sid| track.sid == sid)).map(|(ticker, _)| ticker.clone()).collect();
        tickers.sort_unstable();
        for ticker in tickers {
            self.flush(&ticker);
            self.advance(&ticker, now_ms);
            if let Some(track) = self.tracks.get_mut(&ticker) {
                // Nothing accrues while dark.
                track.valid = false;
                track.state = None;
                track.one_sided = None;
            }
        }
    }
}

fn check_gap(fitter: &mut Fitter, last_seq: &mut HashMap<u32, u64>, sid: u32, seq: u64, now_ms: i64) {
    if let Some(previous) = last_seq.insert(sid, seq) {
        if seq != previous + 1 {
            fitter.darken(Some(sid), now_ms);
        }
    }
}

/// Fair value at `now_ms` and its move over the next `LEAD_MS` (capped at close), both
/// from `series` as known at those times.
pub fn fair_and_lead(series: &IndexSeries, sigma: f64, rule: qhsim_core::market::Rule, decimals: u32, close_ms: i64, now_ms: i64) -> Option<(f64, f64)> {
    let at = |t: i64| -> Option<f64> {
        let (_, latest) = series.latest_until(t)?;
        let (count, sum) = series.window_until(close_ms, t);
        let state = WindowState { now_ms: t, close_ms, in_window: (count as u32, sum as f64 / E10_SCALE as f64), latest: latest as f64 / E10_SCALE as f64, sigma, decimals };
        Some(p_yes(rule, &state))
    };
    let now = at(now_ms)?;
    let ahead = at((now_ms + LEAD_MS).min(close_ms)).unwrap_or(now);
    Some((now, ahead - now))
}

/// Replays `datasets` and fits the tables, skipping `held_out` days entirely.
pub fn fit(store: &Path, datasets: &[String], known: &HashMap<String, MarketMeta>, held_out: &BTreeSet<String>) -> anyhow::Result<Fitted> {
    let mut fitter = Fitter { known, held_out, fitted: Fitted::new(), tracks: HashMap::new(), indices: HashMap::new(), skip: Default::default(), day: (i64::MIN, false) };
    fitter.fitted.held_out = held_out.iter().cloned().collect();
    for dataset in datasets {
        fitter.tracks.clear();
        fitter.indices.clear();
        let files = dataset_files(store, dataset)?;
        fitter.fitted.sources.push(format!("{dataset}: {} hours", files.len()));
        let mut last_seq: HashMap<u32, u64> = HashMap::new();
        // Market and index names, global across hour files (records wait in `pending`
        // across file boundaries).
        let mut names: Vec<String> = Vec::new();
        let mut name_ids: HashMap<String, u32> = HashMap::new();
        let mut index_names: Vec<String> = Vec::new();
        let mut pending: std::collections::VecDeque<(i64, Body)> = Default::default();
        let mut newest_ms = i64::MIN;
        for path in files {
            let mut reader = Reader::open(&path)?;
            let local_markets: Vec<u32> = reader
                .header
                .markets
                .iter()
                .map(|name| {
                    *name_ids.entry(name.clone()).or_insert_with(|| {
                        names.push(name.clone());
                        (names.len() - 1) as u32
                    })
                })
                .collect();
            let local_indices: Vec<u16> = reader
                .header
                .indices
                .iter()
                .map(|name| {
                    if let Some(id) = index_names.iter().position(|known| known == name) {
                        id as u16
                    } else {
                        index_names.push(name.clone());
                        (index_names.len() - 1) as u16
                    }
                })
                .collect();
            while let Some(rec) = reader.next_rec()? {
                let mut body = rec.body;
                match &mut body {
                    Body::Snapshot { m, .. } | Body::Delta { m, .. } | Body::Trade { m, .. } | Body::Life { m, .. } => *m = local_markets[*m as usize],
                    Body::Cf { i, src_ms, v, .. } => {
                        *i = local_indices[*i as usize];
                        fitter.read_cf(&index_names[*i as usize], *src_ms, *v);
                    }
                    _ => {}
                }
                newest_ms = newest_ms.max(rec.ex_ms);
                pending.push_back((rec.ex_ms, body));
                while pending.front().is_some_and(|(at, _)| *at <= newest_ms - LOOKAHEAD_MS) {
                    let (ex_ms, body) = pending.pop_front().expect("front");
                    process(&mut fitter, &mut last_seq, &names, &index_names, ex_ms, body);
                }
            }
        }
        while let Some((ex_ms, body)) = pending.pop_front() {
            process(&mut fitter, &mut last_seq, &names, &index_names, ex_ms, body);
        }
        let mut tickers: Vec<String> = fitter.tracks.keys().cloned().collect();
        tickers.sort_unstable();
        for ticker in &tickers {
            fitter.flush(ticker);
            fitter.advance(ticker, newest_ms);
        }
        fitter.skip.extend(tickers);
    }
    let series: Vec<String> = fitter.fitted.best_sizes.keys().cloned().collect();
    for name in series {
        if let Some(scale) = fitter.fitted.scale(&name) {
            fitter.fitted.series_scale.insert(name, scale);
        }
    }
    Ok(fitter.fitted)
}

/// One record, in arrival order (market and index ids global).
fn process(fitter: &mut Fitter, last_seq: &mut HashMap<u32, u64>, names: &[String], indices: &[String], ex_ms: i64, body: Body) {
    let day = ex_ms.div_euclid(86_400_000);
    if day != fitter.day.0 {
        fitter.day = (day, fitter.held_out.contains(&utc_date(ex_ms)));
    }
    fitter.fitted.frozen = fitter.day.1;
    match body {
        Body::Reset => {
            fitter.darken(None, ex_ms);
            last_seq.clear();
        }
        Body::SubEnd { sid, .. } => {
            fitter.darken(Some(sid), ex_ms);
            last_seq.remove(&sid);
        }
        Body::SubStart { sid, .. } => {
            last_seq.remove(&sid);
        }
        Body::Seq { sid, seq } => check_gap(fitter, last_seq, sid, seq, ex_ms),
        Body::Snapshot { m, sid, seq, bids, asks } => {
            check_gap(fitter, last_seq, sid, seq, ex_ms);
            let ticker = &names[m as usize];
            fitter.flush(ticker);
            if fitter.track(ticker).is_some() {
                // The time since the last record belongs to the book before the snapshot.
                fitter.advance(ticker, ex_ms);
                let track = fitter.tracks.get_mut(ticker).expect("tracked");
                track.book.set(&bids, &asks);
                track.valid = true;
                track.sid = sid;
                track.fair_second = i64::MIN;
                fitter.advance(ticker, ex_ms);
            }
        }
        Body::Delta { m, sid, seq, side, px, dq } => {
            check_gap(fitter, last_seq, sid, seq, ex_ms);
            fitter.on_delta(&names[m as usize], side, px, dq, ex_ms);
        }
        Body::Trade { m, sid, seq, taker_yes, px, q } => {
            check_gap(fitter, last_seq, sid, seq, ex_ms);
            fitter.on_trade(&names[m as usize], taker_yes, px, q, ex_ms);
        }
        Body::Cf { i, src_ms, v, .. } => fitter.on_cf(&indices[i as usize], src_ms, v),
        _ => {}
    }
}

/// Key of a one-sided state: (τ bucket, p bucket after mirroring, missing side).
pub fn one_sided_key(tau_s: f64, p: f64, canonical_missing_ask: bool) -> usize {
    use super::state::{N_P, P_EDGES, TAU_EDGES_S};
    let p = if p > 0.5 { 1.0 - p } else { p };
    let tau = TAU_EDGES_S.iter().position(|edge| tau_s < *edge).unwrap_or(TAU_EDGES_S.len());
    let pb = P_EDGES.iter().position(|edge| p < *edge).unwrap_or(P_EDGES.len());
    (tau * N_P + pb) * 2 + usize::from(canonical_missing_ask)
}
