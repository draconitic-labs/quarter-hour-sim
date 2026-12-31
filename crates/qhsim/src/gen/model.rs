//! The fitted order-flow model: event rates per state, with shrinkage, plus samplers.
//!
//! Rates are counts over exposure (λ̂ = N/T). Fine states can be thinly observed, so each
//! rate leans on the next-coarser state in proportion to how little exposure it has
//! (λ = (N + k·λ_parent) / (T + k), k = `prior_s` seconds), along the hierarchy
//! full → without imbalance → without spread → (τ, p, lead) → (τ, p) → τ → global
//! (pool where data is thin, never memorize trajectories). The lead (the
//! index's next seconds) sits high in the hierarchy: it is the informed-flow signal and is
//! estimated from plenty of data before finer cells adjust it.
//!
//! Bursts: market orders cluster — after a sweep, others pick up the
//! dislocation within milliseconds. The gaps between consecutive market orders in one
//! market are fitted as a two-part mixture: a "follow-on" part (exponential, mean τ_f) and
//! the state-driven background. The generator schedules a follow-on market order with
//! probability π after each one.
//!
//! An ensemble is built by refitting on days resampled with replacement, so a reactive run
//! can carry parameter uncertainty.

use rand::Rng;
use serde::{Deserialize, Serialize};

use super::{
    fit::{DayTable, Fitted},
    state::{lead_rel, EventKind, N_GAP, N_IMB, N_KINDS, N_LEAD, N_P, N_SIZE_CELLS, N_SPREAD, N_STATES, N_TAU},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Burst {
    /// Share of market orders followed by a follow-on market order.
    pub follow_share: f64,
    /// Mean delay of a follow-on (ms).
    pub follow_mean_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    /// Events per second, per state and kind (canonical orientation), after shrinkage.
    pub rates: Vec<[f64; N_KINDS]>,
    /// Exposure behind each state (seconds), for reporting how much a rate rests on data.
    pub exposure: Vec<f64>,
    pub sizes: Vec<Vec<f32>>,
    pub inside_fair: Vec<Vec<f32>>,
    pub deep_levels: Vec<Vec<u8>>,
    pub deep_add_ticks: Vec<Vec<u16>>,
    pub refill: Vec<Vec<f32>>,
    /// Size scale per series (median best-level size, contracts) and a default.
    pub series_scale: std::collections::BTreeMap<String, f32>,
    pub default_scale: f32,
    /// One-sided books: (exposure s, quotes on the empty side) per key (`fit::one_sided_key`).
    pub one_sided: Vec<(f64, f64)>,
    pub burst: Burst,
    /// Bursts after a market order of each lead class (`state::lead_rel`).
    pub bursts: [Burst; 3],
    pub mo_sizes: Vec<Vec<f32>>,
    pub days: Vec<String>,
    pub prior_s: f64,
}

/// Components of a state index: (τ, p, lead, gap, spread, imbalance).
fn split(index: usize) -> (usize, usize, usize, usize, usize, usize) {
    let imb = index % N_IMB;
    let rest = index / N_IMB;
    let spread = rest % N_SPREAD;
    let rest = rest / N_SPREAD;
    let gap = rest % N_GAP;
    let rest = rest / N_GAP;
    let lead = rest % N_LEAD;
    let rest = rest / N_LEAD;
    (rest / N_P, rest % N_P, lead, gap, spread, imb)
}

const BASE_TP: usize = 1 + N_TAU;
const BASE_LEAD: usize = BASE_TP + N_TAU * N_P;
const BASE_GAP: usize = BASE_LEAD + N_TAU * N_P * N_LEAD;
const BASE_SPREAD: usize = BASE_GAP + N_TAU * N_P * N_LEAD * N_GAP;
const N_PARENT_KEYS: usize = BASE_SPREAD + N_TAU * N_P * N_LEAD * N_GAP * N_SPREAD;

/// Keys of a state at each level of the hierarchy (coarse to fine, excluding the full).
fn parents(index: usize) -> [usize; 6] {
    let (tau, p, lead, gap, spread, _) = split(index);
    let tp = tau * N_P + p;
    let tpl = tp * N_LEAD + lead;
    let tplg = tpl * N_GAP + gap;
    [
        0,                          // global
        1 + tau,                    // τ
        BASE_TP + tp,               // (τ, p)
        BASE_LEAD + tpl,            // (τ, p, lead)
        BASE_GAP + tplg,            // (τ, p, lead, gap)
        BASE_SPREAD + tplg * N_SPREAD + spread, // (τ, p, lead, gap, spread)
    ]
}

impl Model {
    /// Builds a model from the fitted tables of `days` (repeats allowed: a bootstrap draw).
    pub fn build(fitted: &Fitted, days: &[String], prior_s: f64) -> Self {
        let mut counts = vec![[0.0; N_KINDS]; N_STATES];
        let mut exposure = vec![0.0; N_STATES];
        for day in days {
            let Some(table): Option<&DayTable> = fitted.days.get(day) else { continue };
            for state in 0..N_STATES {
                exposure[state] += table.exposure[state];
                for kind in 0..N_KINDS {
                    counts[state][kind] += table.counts[state][kind];
                }
            }
        }
        // Aggregate counts and exposure at every parent level.
        let mut parent_counts = vec![[0.0; N_KINDS]; N_PARENT_KEYS];
        let mut parent_exposure = vec![0.0; N_PARENT_KEYS];
        for state in 0..N_STATES {
            for key in parents(state) {
                parent_exposure[key] += exposure[state];
                for kind in 0..N_KINDS {
                    parent_counts[key][kind] += counts[state][kind];
                }
            }
        }
        let mut rates = vec![[0.0; N_KINDS]; N_STATES];
        for state in 0..N_STATES {
            let keys = parents(state);
            for kind in 0..N_KINDS {
                // Global rate first, then shrink down the hierarchy.
                let global = parent_counts[0][kind] / parent_exposure[0].max(1e-9);
                let mut rate = global;
                for key in &keys[1..] {
                    rate = (parent_counts[*key][kind] + prior_s * rate) / (parent_exposure[*key] + prior_s);
                }
                rates[state][kind] = (counts[state][kind] + prior_s * rate) / (exposure[state] + prior_s);
            }
        }
        // The observed market-order rates include follow-ons. Each market order brings a
        // follow-on with probability π (geometric bursts of mean 1/(1−π)), so the state-
        // driven part is (1 − π) of the observed rate; together they reproduce it.
        // Informed orders bring more follow-ons: π is fitted per lead class (the overall
        // fit where a class has too few gaps).
        let burst = fit_burst(&fitted.mo_gaps_ms);
        let bursts: [Burst; 3] = std::array::from_fn(|rel| {
            let gaps = fitted.mo_gaps_by_rel.get(rel).map_or(&[][..], Vec::as_slice);
            if gaps.len() >= 1000 {
                fit_burst(gaps)
            } else {
                burst.clone()
            }
        });
        for state in 0..N_STATES {
            for kind in [EventKind::MarketSell, EventKind::MarketBuy] {
                rates[state][kind.index()] *= 1.0 - bursts[lead_rel(state, kind)].follow_share;
            }
        }
        Self {
            rates,
            exposure,
            sizes: fitted.sizes.clone(),
            inside_fair: fitted.inside_fair.clone(),
            deep_levels: fitted.deep_levels.clone(),
            deep_add_ticks: fitted.deep_add_ticks.clone(),
            refill: fitted.refill.clone(),
            series_scale: fitted.series_scale.clone(),
            default_scale: {
                let mut scales: Vec<f32> = fitted.series_scale.values().copied().collect();
                scales.sort_by(|a, b| a.total_cmp(b));
                scales.get(scales.len() / 2).copied().unwrap_or(50.0)
            },
            one_sided: fitted.one_sided.clone(),
            burst,
            bursts,
            mo_sizes: fitted.mo_sizes.clone(),
            days: days.to_vec(),
            prior_s,
        }
    }

    /// A placeholder (no data); used where the model has been moved out.
    pub fn empty() -> Self {
        Self { rates: Vec::new(), exposure: Vec::new(), sizes: Vec::new(), inside_fair: Vec::new(), deep_levels: Vec::new(), deep_add_ticks: Vec::new(), refill: Vec::new(), series_scale: Default::default(), default_scale: 50.0, one_sided: Vec::new(), burst: Burst { follow_share: 0.0, follow_mean_ms: 10.0 }, bursts: std::array::from_fn(|_| Burst { follow_share: 0.0, follow_mean_ms: 10.0 }), mo_sizes: Vec::new(), days: Vec::new(), prior_s: 0.0 }
    }

    pub fn scale_for(&self, series: &str) -> f32 {
        self.series_scale.get(series).copied().unwrap_or(self.default_scale)
    }

    /// Rate of the first quote on an empty side (per second), shrunk to the global rate.
    pub fn one_sided_rate(&self, tau_s: f64, p: f64, canonical_missing_ask: bool) -> f64 {
        let (exposure, count): (f64, f64) = self.one_sided.iter().fold((0.0, 0.0), |acc, cell| (acc.0 + cell.0, acc.1 + cell.1));
        let global = if exposure > 0.0 { count / exposure } else { 0.5 };
        let key = super::fit::one_sided_key(tau_s, p, canonical_missing_ask);
        let (own_exposure, own_count) = self.one_sided.get(key).copied().unwrap_or((0.0, 0.0));
        (own_count + self.prior_s * global) / (own_exposure + self.prior_s)
    }

    /// Share of observed time with one side of the book empty, for the τ bucket of
    /// `tau_s` (from the fitted exposures).
    pub fn one_sided_share(&self, tau_s: f64) -> f64 {
        use super::state::TAU_EDGES_S;
        let tau = TAU_EDGES_S.iter().position(|edge| tau_s < *edge).unwrap_or(TAU_EDGES_S.len());
        let per_tau = N_STATES / N_TAU;
        let two_sided: f64 = self.exposure[tau * per_tau..(tau + 1) * per_tau].iter().sum();
        let one_sided: f64 = (0..N_P * 2).map(|offset| self.one_sided.get(tau * N_P * 2 + offset).map_or(0.0, |cell| cell.0)).sum();
        one_sided / (one_sided + two_sided).max(1e-9)
    }

    pub fn total_rate(&self, state: usize) -> f64 {
        self.rates[state].iter().sum()
    }

    /// Draws an event kind in state `state` (canonical orientation).
    pub fn draw_kind(&self, state: usize, rng: &mut impl Rng) -> EventKind {
        let total = self.total_rate(state);
        let mut pick = rng.gen::<f64>() * total;
        for (index, rate) in self.rates[state].iter().enumerate() {
            pick -= rate;
            if pick <= 0.0 {
                return super::state::KINDS[index];
            }
        }
        super::state::KINDS[N_KINDS - 1]
    }

    /// A size sample for `kind` in size cell `cell` (falling back to the τ row, then any).
    pub fn draw_size(&self, kind: EventKind, cell: usize, rng: &mut impl Rng) -> Option<f32> {
        let row = &self.sizes[kind.index() * N_SIZE_CELLS + cell];
        if !row.is_empty() {
            return Some(row[rng.gen_range(0..row.len())]);
        }
        let tau = cell / N_P;
        for p in 0..N_P {
            let row = &self.sizes[kind.index() * N_SIZE_CELLS + tau * N_P + p];
            if !row.is_empty() {
                return Some(row[rng.gen_range(0..row.len())]);
            }
        }
        (0..N_SIZE_CELLS).map(|cell| &self.sizes[kind.index() * N_SIZE_CELLS + cell]).find(|row| !row.is_empty()).map(|row| row[rng.gen_range(0..row.len())])
    }

    /// A market order's size (series units) for canonical `kind` in lead class `rel`
    /// (falling back to the class-free samples when the class row is thin).
    pub fn draw_mo_size(&self, kind: EventKind, cell: usize, rel: usize, rng: &mut impl Rng) -> Option<f32> {
        let index = (usize::from(kind == EventKind::MarketBuy) * 3 + rel) * N_SIZE_CELLS + cell;
        match self.mo_sizes.get(index) {
            Some(row) if row.len() >= 50 => Some(row[rng.gen_range(0..row.len())]),
            _ => self.draw_size(kind, cell, rng),
        }
    }

    /// Where a new inside quote sits relative to the fair value (ticks on its own side).
    pub fn draw_inside_from_fair(&self, ask: bool, cell: usize, rng: &mut impl Rng) -> f32 {
        let row = &self.inside_fair[usize::from(ask) * N_SIZE_CELLS + cell];
        if row.is_empty() {
            1.0
        } else {
            row[rng.gen_range(0..row.len())]
        }
    }

    pub fn draw_deep_level(&self, kind: EventKind, rng: &mut impl Rng) -> u8 {
        let row = &self.deep_levels[kind.index()];
        if row.is_empty() {
            2
        } else {
            row[rng.gen_range(0..row.len())].max(2)
        }
    }

    /// Local ticks behind the best for a new deep order (None: no samples).
    pub fn draw_deep_ticks(&self, ask: bool, cell: usize, rng: &mut impl Rng) -> Option<u16> {
        let row = self.deep_add_ticks.get(usize::from(ask) * N_SIZE_CELLS + cell)?;
        (!row.is_empty()).then(|| row[rng.gen_range(0..row.len())])
    }

    pub fn draw_refill(&self, ask: bool, cell: usize, rng: &mut impl Rng) -> Option<f32> {
        let row = &self.refill[usize::from(ask) * N_SIZE_CELLS + cell];
        (!row.is_empty()).then(|| row[rng.gen_range(0..row.len())])
    }
}

/// Two-part exponential mixture on the gaps between consecutive market orders (EM).
fn fit_burst(gaps: &[f32]) -> Burst {
    let gaps: Vec<f64> = gaps.iter().map(|gap| f64::from(*gap).max(0.5)).collect();
    if gaps.len() < 100 {
        return Burst { follow_share: 0.0, follow_mean_ms: 10.0 };
    }
    let (mut share, mut fast, mut slow) = (0.3, 20.0, gaps.iter().sum::<f64>() / gaps.len() as f64);
    for _ in 0..200 {
        let (mut w_sum, mut w_fast, mut w_slow, mut n_slow) = (0.0, 0.0, 0.0, 0.0);
        for gap in &gaps {
            let a = share * (-gap / fast).exp() / fast;
            let b = (1.0 - share) * (-gap / slow).exp() / slow;
            let w = if a + b > 0.0 { a / (a + b) } else { 0.0 };
            w_sum += w;
            w_fast += w * gap;
            w_slow += (1.0 - w) * gap;
            n_slow += 1.0 - w;
        }
        share = (w_sum / gaps.len() as f64).clamp(1e-6, 1.0 - 1e-6);
        fast = (w_fast / w_sum.max(1e-9)).max(0.5);
        slow = (w_slow / n_slow.max(1e-9)).max(fast);
    }
    Burst { follow_share: share, follow_mean_ms: fast }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hierarchy_keys_are_in_range_and_shrinkage_falls_back_to_parents() {
        for state in [0, N_STATES / 2, N_STATES - 1] {
            assert!(parents(state).iter().all(|key| *key < N_PARENT_KEYS));
        }
        // One day: state 7 saw 10 market buys in 10 s; everything else nothing in 990 s.
        let mut table = DayTable { counts: vec![[0.0; N_KINDS]; N_STATES], exposure: vec![0.0; N_STATES] };
        table.counts[7][1] = 10.0;
        table.exposure[7] = 10.0;
        table.exposure[8] = 990.0;
        let mut fitted = Fitted::default();
        fitted.sizes = vec![Vec::new(); N_KINDS * N_SIZE_CELLS];
        fitted.inside_fair = vec![Vec::new(); 2 * N_SIZE_CELLS];
        fitted.deep_levels = vec![Vec::new(); N_KINDS];
        fitted.refill = vec![Vec::new(); 2 * N_SIZE_CELLS];
        fitted.days.insert("d".into(), table);
        let model = Model::build(&fitted, &["d".into()], 100.0);
        let observed = model.rates[7][1];
        assert!(observed > 0.0 && observed < 1.0, "shrunk toward the 0.01/s parent: {observed}");
        assert!(model.rates[8][1] > 0.0 && model.rates[8][1] < observed);
        // An unobserved far state falls back to the global rate (10 events / 1000 s).
        assert!((model.rates[N_STATES - 1][1] - 0.01).abs() < 1e-9);
    }

    #[test]
    fn burst_mixture_finds_the_fast_part() {
        let mut gaps = Vec::new();
        for i in 0..3000 {
            gaps.push(if i % 3 == 0 { 8.0 + (i % 7) as f32 } else { 4000.0 + (i % 997) as f32 * 3.0 });
        }
        let burst = fit_burst(&gaps);
        assert!((burst.follow_share - 1.0 / 3.0).abs() < 0.05, "{burst:?}");
        assert!(burst.follow_mean_ms < 50.0);
    }
}
