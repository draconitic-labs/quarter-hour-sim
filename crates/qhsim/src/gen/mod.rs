//! The reactive market generator: order flow fitted from the recordings,
//! conditioned on the recorded CF path, reacting to the strategy's orders.
//!
//! - `state`: the projection of a book + fair value onto the conditioning state.
//! - `fit`: counts, exposure and samples from the store (per day; held-out days skipped).
//! - `model`: rates with hierarchical shrinkage, size/offset samplers, burst mixture, and
//!   day-bootstrap ensembles.

pub mod fit;
pub mod generator;
pub mod model;
pub mod state;
pub mod validate;

use std::path::Path;

/// Where the fitted tables live.
pub fn fitted_path(store: &Path) -> std::path::PathBuf {
    store.join("calib").join("generator.bin")
}

pub fn save(store: &Path, fitted: &fit::Fitted) -> anyhow::Result<()> {
    let path = fitted_path(store);
    std::fs::create_dir_all(path.parent().expect("calib dir"))?;
    let temp = path.with_extension("bin.partial");
    let file = std::io::BufWriter::new(std::fs::File::create(&temp)?);
    let mut encoder = zstd::stream::Encoder::new(file, 3)?.auto_finish();
    bincode::serialize_into(&mut encoder, fitted)?;
    drop(encoder);
    std::fs::rename(&temp, &path)?;
    Ok(())
}

pub fn load(store: &Path) -> anyhow::Result<fit::Fitted> {
    let path = fitted_path(store);
    if !path.exists() {
        return Ok(bincode::deserialize_from(zstd::stream::Decoder::new(STARTER)?)?);
    }
    let file = std::io::BufReader::new(std::fs::File::open(path)?);
    Ok(bincode::deserialize_from(zstd::stream::Decoder::new(file)?)?)
}

/// The order-flow model used until `qhsim calibrate generator` has fitted one to your own
/// recordings: rates per state and distribution quantiles (`condense`), no recorded values.
const STARTER: &[u8] = include_bytes!("../../starter/generator.bin");

/// The same fit in a form that can be shared: all days added into one table, and every
/// list of samples replaced by a smoothed quantile curve of its distribution.
pub fn condense(fitted: &fit::Fitted) -> fit::Fitted {
    let mut out = fitted.clone();
    let mut total: Option<fit::DayTable> = None;
    for table in fitted.days.values() {
        match &mut total {
            None => total = Some(table.clone()),
            Some(sum) => {
                sum.exposure.iter_mut().zip(&table.exposure).for_each(|(a, b)| *a += b);
                sum.counts.iter_mut().zip(&table.counts).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(a, b)| *a += b));
            }
        }
    }
    out.days = total.into_iter().map(|table| ("starter".to_owned(), table)).collect();
    for lists in [&mut out.sizes, &mut out.inside_fair, &mut out.mo_sizes, &mut out.refill] {
        lists.iter_mut().for_each(|list| *list = quantiles(list, 65));
    }
    out.mo_gaps_ms = quantiles(&out.mo_gaps_ms, 1025);
    out.mo_gaps_by_rel.iter_mut().for_each(|list| *list = quantiles(list, 1025));
    for list in &mut out.deep_levels {
        let wide: Vec<f32> = list.iter().map(|value| f32::from(*value)).collect();
        *list = quantiles(&wide, 65).iter().map(|value| value.round() as u8).collect();
    }
    for list in &mut out.deep_add_ticks {
        let wide: Vec<f32> = list.iter().map(|value| f32::from(*value)).collect();
        *list = quantiles(&wide, 65).iter().map(|value| value.round() as u16).collect();
    }
    out
}

/// `n` points of a distribution, each the mean of its slice of the sorted samples, to three
/// significant digits. Lists too short to describe a distribution are left out.
fn quantiles(values: &[f32], n: usize) -> Vec<f32> {
    if values.len() < 200 {
        return Vec::new();
    }
    let n = n.min(values.len() / 3);
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    (0..n)
        .map(|slot| {
            let slice = &sorted[slot * sorted.len() / n..(slot + 1) * sorted.len() / n];
            let mean = slice.iter().map(|value| f64::from(*value)).sum::<f64>() / slice.len() as f64;
            if mean == 0.0 {
                return 0.0;
            }
            let unit = 10f64.powf(2.0 - mean.abs().log10().floor());
            ((mean * unit).round() / unit) as f32
        })
        .collect()
}

/// Markdown summary of a fit: coverage, rates by kind and τ, burst parameters.
pub fn summarize(fitted: &fit::Fitted, model: &model::Model) -> String {
    use state::{KINDS, N_P, N_STATES, N_TAU, TAU_EDGES_S};
    let mut out = format!(
        "# Generator fit\n\nSources: {}. Held out (not fitted): {}. Days fitted: {}. Events: {}. Shrinkage prior: {} s.\n\n",
        fitted.sources.join("; "),
        if fitted.held_out.is_empty() { "none".into() } else { fitted.held_out.join(", ") },
        model.days.join(", "),
        fitted.events,
        model.prior_s
    );
    let total_exposure: f64 = model.exposure.iter().sum();
    let covered = model.exposure.iter().filter(|seconds| **seconds >= model.prior_s).count();
    out.push_str(&format!(
        "Exposure: {:.0} market-hours across {} states; {} of {} states have at least {} s of their own data (the rest lean on coarser states).\n\n",
        total_exposure / 3600.0,
        N_STATES,
        covered,
        N_STATES,
        model.prior_s
    ));
    out.push_str("## Exposure-weighted rates by time to close (events per market-minute)\n\n| τ bucket | market-hours |");
    for kind in KINDS {
        out.push_str(&format!(" {kind:?} |"));
    }
    out.push_str("\n|---|---|");
    for _ in KINDS {
        out.push_str("---|");
    }
    out.push('\n');
    for tau in 0..N_TAU {
        let label = match tau {
            0 => format!("< {} s", TAU_EDGES_S[0]),
            t if t == N_TAU - 1 => format!("≥ {} s", TAU_EDGES_S[N_TAU - 2]),
            t => format!("{}–{} s", TAU_EDGES_S[t - 1], TAU_EDGES_S[t]),
        };
        let states: Vec<usize> = (0..N_STATES).filter(|state| state / (N_STATES / N_TAU) == tau).collect();
        let exposure: f64 = states.iter().map(|state| model.exposure[*state]).sum();
        out.push_str(&format!("| {label} | {:.1} |", exposure / 3600.0));
        for kind in 0..KINDS.len() {
            let weighted: f64 = states.iter().map(|state| model.rates[*state][kind] * model.exposure[*state]).sum();
            out.push_str(&format!(" {:.2} |", if exposure > 0.0 { weighted / exposure * 60.0 } else { 0.0 }));
        }
        out.push('\n');
    }
    let _ = N_P;
    // Informed flow: the same rates by the index's next `LEAD_MS` (canonical orientation:
    // + = the fair value of the side shown as YES is about to rise).
    use state::{EventKind, LEAD_EDGES_CENTS, LEAD_MS, N_GAP, N_IMB, N_LEAD, N_SPREAD};
    out.push_str(&format!("\n## Informed flow: rates by the fair value's move over the next {} s (events per market-minute)\n\n| lead bucket (¢) | market-hours | MarketSell | MarketBuy | CancelBestBid | CancelBestAsk | AddInsideBid | AddInsideAsk |\n|---|---|---|---|---|---|---|---|\n", LEAD_MS / 1000));
    let kinds = [EventKind::MarketSell, EventKind::MarketBuy, EventKind::CancelBestBid, EventKind::CancelBestAsk, EventKind::AddInsideBid, EventKind::AddInsideAsk];
    for lead in 0..N_LEAD {
        let label = match lead {
            0 => format!("< {}", LEAD_EDGES_CENTS[0]),
            l if l == N_LEAD - 1 => format!("≥ {}", LEAD_EDGES_CENTS[N_LEAD - 2]),
            l => format!("{} … {}", LEAD_EDGES_CENTS[l - 1], LEAD_EDGES_CENTS[l]),
        };
        let states: Vec<usize> = (0..N_STATES).filter(|state| (state / (N_GAP * N_SPREAD * N_IMB)) % N_LEAD == lead).collect();
        let exposure: f64 = states.iter().map(|state| model.exposure[*state]).sum();
        out.push_str(&format!("| {label} | {:.1} |", exposure / 3600.0));
        for kind in kinds {
            let weighted: f64 = states.iter().map(|state| model.rates[*state][kind.index()] * model.exposure[*state]).sum();
            out.push_str(&format!(" {:.2} |", if exposure > 0.0 { weighted / exposure * 60.0 } else { 0.0 }));
        }
        out.push('\n');
    }
    out.push_str("\n## Market orders by what the index does next (canonical sell/buy pooled)\n\n| class | orders sampled | median size (series units) | mean size | follow-on share | follow-on mean ms |\n|---|---|---|---|---|---|\n");
    for (rel, label) in ["moves the taker's way", "no clear move", "moves against the taker"].iter().enumerate() {
        let sizes: Vec<f32> = (0..2).flat_map(|kind| (0..state::N_SIZE_CELLS).flat_map(move |cell| fitted.mo_sizes[(kind * 3 + rel) * state::N_SIZE_CELLS + cell].iter().copied())).collect();
        let mut sorted = sizes.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        let mean = if sizes.is_empty() { 0.0 } else { sizes.iter().sum::<f32>() / sizes.len() as f32 };
        out.push_str(&format!("| {label} | {} | {median:.3} | {mean:.3} | {:.1} % | {:.1} |\n", sizes.len(), 100.0 * model.bursts[rel].follow_share, model.bursts[rel].follow_mean_ms));
    }
    out.push_str(&format!(
        "\n## Bursts\n\nGaps between consecutive market orders in one market: a share of {:.1} % follow the previous one after a mean {:.1} ms (follow-on liquidity taking); the rest follow the state-driven rates.\n",
        100.0 * model.burst.follow_share,
        model.burst.follow_mean_ms
    ));
    out
}
