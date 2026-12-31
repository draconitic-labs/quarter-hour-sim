//! qhsim — a Kalshi crypto market simulator.
//!
//! `qhsim store …` builds and checks the event store, `qhsim run` puts a strategy through
//! it, and `qhsim calibrate …` fits the generator, the returns and the delays.

mod calib;
mod gen;
mod ingest;
mod parity;
mod report;
mod sim;
mod strategies;
mod storecmd;
mod verify;

use std::path::PathBuf;

fn usage() -> ! {
    eprintln!(
        "usage:
  qhsim store ingest [--dataset NAME]... [--threads N] [--force]   (also refreshes meta/markets.json)
  qhsim store meta
  qhsim store verify [--dataset NAME]...
  qhsim store status
  qhsim store dump FILE.kev [--limit N] [--kinds Reset,SubStart,…] [--market TICKER] [--around EXCHANGE_MS[,RADIUS_MS]]
  qhsim run --strategy NAME [--params FILE.toml] [--dataset NAME]… [--from YYYY-MM-DDTHH] [--to YYYY-MM-DDTHH]
             [--queue MODEL[,MODEL…]] [--latency home|vps|xF|fixed:FEED,ENTRY,RESPONSE] [--compute-ms MS]
             [--seed N] [--seeds COUNT] [--cash DOLLARS] [--trace] [--out DIR] [--threads N]
             reactive:   [--reactive TAKEOVER_SECONDS_BEFORE_CLOSE] [--bootstrap]
             synthetic:  [--synthetic HOURS] [--coins BTC,ETH,…] [--vol-mult K] [--crash PER_HOUR,DROP_PCT,SECONDS]
             conditions: [--cf-stall PER_HOUR,SECONDS] [--spot-blackout PER_HOUR,SECONDS] [--depth F] [--fee-mult M]
  qhsim strategies
  qhsim calibrate latency
  qhsim calibrate generator [--dataset NAME]… [--holdout DAY[,DAY…]] [--prior SECONDS]
  qhsim calibrate returns [--coins BTC,ETH,…]
  qhsim calibrate condense --out FILE   (the fit as rates and quantiles only, for sharing)
  qhsim validate generator --dataset NAME --from YYYY-MM-DDTHH --to YYYY-MM-DDTHH [--tau S[,S…]] [--bootstrap]
  qhsim parity [--dataset harvest] [--queue MODEL[,MODEL…]]
options: --store PATH (default {}, or $QHSIM_STORE)",
        storecmd::default_store().display()
    );
    std::process::exit(2)
}

struct Args {
    synthetic_hours: Option<i64>,
    /// Run seeds seed, seed+1, … (reactive and synthetic results are draws).
    seeds: u64,
    coins: Vec<String>,
    vol_mult: f64,
    crash: Option<(f64, f64, f64)>,
    taus: Vec<f64>,
    reactive: Option<f64>,
    bootstrap: bool,
    holdout: Vec<String>,
    prior: f64,
    scenario: sim::Scenario,
    strategy: Option<String>,
    params: Option<PathBuf>,
    from: Option<String>,
    to: Option<String>,
    latency: String,
    compute_ms: f64,
    seed: u64,
    cash: i64,
    trace: bool,
    out: Option<PathBuf>,
    market: Option<String>,
    around: Option<(i64, i64)>,
    limit: usize,
    kinds: Vec<String>,
    queue: Vec<String>,
    words: Vec<String>,
    datasets: Vec<String>,
    threads: usize,
    force: bool,
    store: PathBuf,
}

/// "RATE,SECONDS" → (rate per hour, seconds).
fn pair(text: &str) -> (f64, f64) {
    let mut parts = text.split(',').map(|part| part.parse::<f64>().unwrap_or_else(|_| usage()));
    let (Some(rate), Some(secs)) = (parts.next(), parts.next()) else { usage() };
    (rate, secs)
}

fn parse() -> Args {
    let mut args = Args { seeds: 1, synthetic_hours: None, coins: Vec::new(), vol_mult: 1.0, crash: None, taus: Vec::new(), reactive: None, bootstrap: false, holdout: Vec::new(), prior: 120.0, scenario: sim::Scenario::default(), strategy: None, params: None, from: None, to: None, latency: "home".into(), compute_ms: 0.0, seed: 1, cash: 1000, trace: false, out: None, market: None, around: None, limit: usize::MAX, kinds: Vec::new(), queue: Vec::new(), words: Vec::new(), datasets: Vec::new(), threads: 4, force: false, store: storecmd::default_store() };
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--dataset" => args.datasets.push(iter.next().unwrap_or_else(|| usage())),
            "--threads" => args.threads = iter.next().and_then(|n| n.parse().ok()).unwrap_or_else(|| usage()),
            "--force" => args.force = true,
            "--strategy" => args.strategy = Some(iter.next().unwrap_or_else(|| usage())),
            "--params" => args.params = Some(PathBuf::from(iter.next().unwrap_or_else(|| usage()))),
            "--from" => args.from = Some(iter.next().unwrap_or_else(|| usage())),
            "--to" => args.to = Some(iter.next().unwrap_or_else(|| usage())),
            "--latency" => args.latency = iter.next().unwrap_or_else(|| usage()),
            "--compute-ms" => args.compute_ms = iter.next().and_then(|n| n.parse().ok()).unwrap_or_else(|| usage()),
            "--seed" => args.seed = iter.next().and_then(|n| n.parse().ok()).unwrap_or_else(|| usage()),
            "--cash" => args.cash = iter.next().and_then(|n| n.parse().ok()).unwrap_or_else(|| usage()),
            "--trace" => args.trace = true,
            "--reactive" => args.reactive = Some(iter.next().and_then(|n| n.parse().ok()).filter(|tau: &f64| *tau > 0.0).unwrap_or_else(|| usage())),
            "--bootstrap" => args.bootstrap = true,
            "--seeds" => args.seeds = iter.next().and_then(|n| n.parse().ok()).filter(|n: &u64| *n >= 1).unwrap_or_else(|| usage()),
            "--synthetic" => args.synthetic_hours = Some(iter.next().and_then(|n| n.parse().ok()).filter(|h: &i64| *h > 0).unwrap_or_else(|| usage())),
            "--coins" => args.coins.extend(iter.next().unwrap_or_else(|| usage()).split(',').map(str::to_owned)),
            "--vol-mult" => args.vol_mult = iter.next().and_then(|n| n.parse().ok()).filter(|k: &f64| *k > 0.0).unwrap_or_else(|| usage()),
            "--crash" => {
                let parts: Vec<f64> = iter.next().unwrap_or_else(|| usage()).split(',').map(|part| part.parse().unwrap_or_else(|_| usage())).collect();
                if parts.len() != 3 {
                    usage();
                }
                args.crash = Some((parts[0], parts[1] / 100.0, parts[2]));
            }
            "--tau" => args.taus.extend(iter.next().unwrap_or_else(|| usage()).split(',').map(|t| t.parse::<f64>().unwrap_or_else(|_| usage()))),
            "--holdout" => args.holdout.extend(iter.next().unwrap_or_else(|| usage()).split(',').map(str::to_owned)),
            "--prior" => args.prior = iter.next().and_then(|n| n.parse().ok()).unwrap_or_else(|| usage()),
            "--cf-stall" => args.scenario.cf_stall = Some(pair(&iter.next().unwrap_or_else(|| usage()))),
            "--spot-blackout" => args.scenario.spot_blackout = Some(pair(&iter.next().unwrap_or_else(|| usage()))),
            "--depth" => args.scenario.depth = Some(iter.next().and_then(|n| n.parse().ok()).filter(|f: &f64| *f > 0.0 && *f <= 1.0).unwrap_or_else(|| usage())),
            "--fee-mult" => args.scenario.fee_multiplier = Some(iter.next().and_then(|n| n.parse().ok()).unwrap_or_else(|| usage())),
            "--out" => args.out = Some(PathBuf::from(iter.next().unwrap_or_else(|| usage()))),
            "--market" => args.market = Some(iter.next().unwrap_or_else(|| usage())),
            "--around" => {
                // MS[,RADIUS_MS]: exchange time window
                let text = iter.next().unwrap_or_else(|| usage());
                let mut parts = text.split(',').map(|p| p.parse::<i64>().unwrap_or_else(|_| usage()));
                let at = parts.next().unwrap_or_else(|| usage());
                args.around = Some((at, parts.next().unwrap_or(50)));
            }
            "--limit" => args.limit = iter.next().and_then(|n| n.parse().ok()).unwrap_or_else(|| usage()),
            "--kinds" => args.kinds.extend(iter.next().unwrap_or_else(|| usage()).split(',').map(str::to_owned)),
            "--queue" => args.queue.extend(iter.next().unwrap_or_else(|| usage()).split(',').map(str::to_owned)),
            "--store" => args.store = PathBuf::from(iter.next().unwrap_or_else(|| usage())),
            "-h" | "--help" => usage(),
            _ => args.words.push(arg),
        }
    }
    args
}

/// "YYYY-MM-DDTHH" (UTC) → Unix ms.
fn parse_hour(text: &str) -> anyhow::Result<i64> {
    let full = if text.len() == 13 { format!("{text}:00:00Z") } else if text.len() == 10 { format!("{text}T00:00:00Z") } else { text.to_owned() };
    qhsim_core::time::parse_rfc3339_ms(&full).ok_or_else(|| anyhow::anyhow!("bad time {text}: use YYYY-MM-DD or YYYY-MM-DDTHH (UTC)"))
}

fn run_strategy(args: &Args) -> anyhow::Result<()> {
    use rayon::prelude::*;
    use sim::{feed::Period, latency::{Latency, LatencyProfile, LatencySamples}, queue::QueueModel, Engine, RunConfig};
    let name = args.strategy.clone().ok_or_else(|| anyhow::anyhow!("--strategy is required (see `qhsim strategies`)"))?;
    let params_text = match &args.params {
        Some(path) => std::fs::read_to_string(path).map_err(|error| anyhow::anyhow!("{}: {error}", path.display()))?,
        None => String::new(),
    };
    let params: toml::Table = toml::from_str(&params_text)?;
    strategies::make(&name, &params)?; // validate parameters before any work
    let synthetic_spec = args.synthetic_hours.map(|hours| sim::synth::SynthSpec {
        // A fixed Monday start, far from the recordings, so nothing is confused with them.
        start_ms: qhsim_core::time::parse_rfc3339_ms("2030-01-07T00:00:00Z").expect("constant"),
        hours,
        coins: if args.coins.is_empty() { ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "HYPE"].iter().map(|coin| (*coin).to_owned()).collect() } else { args.coins.clone() },
        vol_mult: args.vol_mult,
        crash: args.crash,
    });
    let returns = match &synthetic_spec {
        Some(spec) => {
            let pool = sim::synth::load_pool(&args.store)?;
            anyhow::ensure!(spec.coins.iter().all(|coin| pool.coins.contains(coin)), "the return pool has coins {:?}; rebuild it with `qhsim calibrate returns --coins …`", pool.coins);
            // Keep the requested coins' columns, in order.
            let columns: Vec<usize> = spec.coins.iter().map(|coin| pool.coins.iter().position(|known| known == coin).expect("checked")).collect();
            Some(std::sync::Arc::new(sim::synth::ReturnPool {
                coins: spec.coins.clone(),
                rows: pool.rows.iter().map(|row| columns.iter().map(|column| row[*column]).collect()).collect(),
                start: columns.iter().map(|column| pool.start[*column]).collect(),
                decimals: columns.iter().map(|column| pool.decimals[*column]).collect(),
            }))
        }
        None => None,
    };
    let datasets = if args.datasets.is_empty() { vec!["rec".to_owned()] } else { args.datasets.clone() };
    let from = args.from.as_deref().map(parse_hour).transpose()?;
    let to = args.to.as_deref().map(parse_hour).transpose()?;
    let mut periods = Vec::new();
    let mut trusted = true;
    for dataset in datasets.iter().filter(|_| synthetic_spec.is_none()) {
        let files = qhsim_core::store::dataset_files(&args.store, dataset)?;
        let hours: Vec<i64> = files.iter().filter_map(|path| sim::feed::hour_of(path)).collect();
        anyhow::ensure!(!hours.is_empty(), "no recordings of {dataset} in {}. Record some with qhsim-recorder and run `qhsim store ingest`, or add --synthetic HOURS to run without any", args.store.display());
        if let Some(first) = files.first() {
            trusted &= qhsim_core::store::read_header(first)?.recv_trusted;
        }
        let start = from.unwrap_or(hours[0]).max(hours[0]);
        let end = to.unwrap_or(hours[hours.len() - 1] + 3_600_000).min(hours[hours.len() - 1] + 3_600_000);
        if start < end {
            periods.push(Period { dataset: dataset.clone(), from_ms: start, to_ms: end });
        }
    }
    anyhow::ensure!(!periods.is_empty() || synthetic_spec.is_some(), "no data in the requested period");
    let models: Vec<QueueModel> = if args.queue.is_empty() {
        vec![QueueModel::RiskAverse, QueueModel::Linear, QueueModel::Optimistic]
    } else {
        args.queue.iter().map(|text| QueueModel::parse(text).ok_or_else(|| anyhow::anyhow!("unknown queue model {text}"))).collect::<anyhow::Result<_>>()?
    };
    let scenario = args.scenario.clone();
    let profile = LatencyProfile::parse(&args.latency).ok_or_else(|| anyhow::anyhow!("bad latency profile {}", args.latency))?;
    let samples = LatencySamples::load(&args.store.join("calib").join("latency.json")).unwrap_or_else(|_| LatencySamples::fallback());
    let known = storecmd::load_meta(&args.store)?;
    let fitted = if args.reactive.is_some() || synthetic_spec.is_some() { gen::load(&args.store)? } else { gen::fit::Fitted::default() };
    let started = std::time::Instant::now();
    let jobs: Vec<(QueueModel, u64)> = models.iter().flat_map(|model| (0..args.seeds).map(move |offset| (*model, args.seed + offset))).collect();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(args.threads.clamp(1, jobs.len())).build()?;
    let results: Vec<anyhow::Result<(sim::RunResult, report::Summary)>> = pool.install(|| {
        jobs
            .par_iter()
            .map(|(model, seed)| {
                let (model, seed) = (model, *seed);
                let mut strategy = strategies::make(&name, &params)?;
                let latency = Latency::new(profile.clone(), samples.clone(), seed, (args.compute_ms * 1000.0) as i64);
                // Synthetic worlds are generated from listing (takeover at the full 15 min).
                let takeover = if synthetic_spec.is_some() { Some(900.0) } else { args.reactive };
                let reactive = takeover.map(|tau| sim::Reactive { takeover_tau_s: tau, model: model_for(&fitted, args.bootstrap, seed, args.prior), label: format!("reactive: books generated from {tau} s before close{}", if args.bootstrap { " (day-bootstrap model draw)" } else { "" }) });
                let synthetic = synthetic_spec.clone().map(|spec| sim::Synthetic { spec, pool: returns.clone().expect("return pool loaded for synthetic runs") });
                let cfg = RunConfig {
                    store: args.store.clone(),
                    reactive,
                    synthetic,
                    probes: Vec::new(),
                    scenario: scenario.clone(),
                    seed,
                    footprints: Vec::new(),
                    periods: periods.clone(),
                    queue: *model,
                    latency,
                    start_cash: rust_decimal::Decimal::from(args.cash),
                    trace: args.trace,
                };
                let mut result = Engine::new(cfg, known.clone(), strategy.as_mut()).run()?;
                result.multi_seed = args.seeds > 1;
                let summary = report::summarize(&result, trusted, seed);
                Ok((result, summary))
            })
            .collect()
    });
    let results: Vec<(sim::RunResult, report::Summary)> = results.into_iter().collect::<anyhow::Result<_>>()?;
    let stamp = chrono_free_stamp();
    let out = args.out.clone().unwrap_or_else(|| args.store.join("runs").join(format!("{stamp}-{name}")));
    report::write(&out, &name, &params_text, &results)?;
    let manifest = serde_json::json!({
        "strategy": name,
        "params": params_text,
        "periods": periods,
        "queue_models": models.iter().map(|model| model.label()).collect::<Vec<_>>(),
        "latency": args.latency,
        "scenario": scenario,
        "reactive": args.reactive,
        "synthetic": synthetic_spec,
        "bootstrap": args.bootstrap,
        "compute_ms": args.compute_ms,
        "seed": args.seed,
        "seeds": args.seeds,
        "cash": args.cash,
        "binary_sha256": binary_hash(),
        "store": args.store,
        "command": std::env::args().collect::<Vec<_>>(),
    });
    std::fs::write(out.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    for (result, summary) in &results {
        println!("{:<12} tier {} · P&L ${:.2} · fills {} · contracts {:.2} · markets {}", result.label(), summary.tier, summary.pnl, summary.fills, summary.contracts, summary.markets_traded);
    }
    println!("{} records per model in {:.1}s → {}", results[0].0.records, started.elapsed().as_secs_f64(), out.join("report.md").display());
    Ok(())
}

/// Recorded vs generated books on a (held-out) period, per takeover horizon.
fn validate_generator(args: &Args) -> anyhow::Result<()> {
    use rayon::prelude::*;
    use sim::{feed::Period, latency::{Latency, LatencyProfile, LatencySamples}, queue::QueueModel, Engine, RunConfig};
    let dataset = args.datasets.first().cloned().ok_or_else(|| anyhow::anyhow!("--dataset is required"))?;
    let (Some(from), Some(to)) = (args.from.as_deref(), args.to.as_deref()) else { anyhow::bail!("--from and --to are required (use held-out days)") };
    let period = Period { dataset: dataset.clone(), from_ms: parse_hour(from)?, to_ms: parse_hour(to)? };
    let taus = if args.taus.is_empty() { vec![900.0, 300.0, 120.0] } else { args.taus.clone() };
    let known = storecmd::load_meta(&args.store)?;
    let fitted = gen::load(&args.store)?;
    let held_out = fitted.held_out.clone();
    let samples = LatencySamples::load(&args.store.join("calib").join("latency.json")).unwrap_or_else(|_| LatencySamples::fallback());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(args.threads.max(1)).build()?;
    let jobs: Vec<(f64, bool)> = taus.iter().flat_map(|tau| [(*tau, false), (*tau, true)]).collect();
    let started = std::time::Instant::now();
    let observers: Vec<anyhow::Result<(gen::validate::Observer, Option<gen::generator::GenStats>)>> = pool.install(|| {
        jobs.par_iter()
            .map(|(tau, generated)| {
                let mut observer = gen::validate::Observer::new((*tau * 1000.0) as i64);
                let reactive = generated.then(|| sim::Reactive { takeover_tau_s: *tau, model: model_for(&fitted, args.bootstrap, args.seed, args.prior), label: format!("reactive {tau} s") });
                let cfg = RunConfig {
                    store: args.store.clone(),
                    reactive,
                    synthetic: None,
                    probes: Vec::new(),
                    scenario: Default::default(),
                    seed: args.seed,
                    footprints: Vec::new(),
                    periods: vec![period.clone()],
                    queue: QueueModel::RiskAverse,
                    latency: Latency::new(LatencyProfile::Home, samples.clone(), args.seed, 0),
                    start_cash: rust_decimal::Decimal::from(1000),
                    trace: false,
                };
                let result = Engine::new(cfg, known.clone(), &mut observer).run()?;
                Ok((observer, result.generated))
            })
            .collect()
    });
    let observers: Vec<(gen::validate::Observer, Option<gen::generator::GenStats>)> = observers.into_iter().collect::<anyhow::Result<_>>()?;
    let in_holdout = held_out.iter().any(|day| from.starts_with(day.as_str()));
    let mut markdown = format!(
        "# Generator validation — {dataset} {from} → {to}\n\nThe generator was fitted on {} with {} held out; this period is {}. Each horizon: the same period with books generated from that many seconds before close (same CF path), against the recorded books over the same stretch. KS = two-sample Kolmogorov–Smirnov statistic (0 identical, 1 disjoint).\n\n",
        fitted.sources.join("; "),
        if held_out.is_empty() { "nothing".into() } else { held_out.join(", ") },
        if in_holdout { "**held out** (an honest test)" } else { "**not held out** (in-sample: optimistic)" }
    );
    for (index, tau) in taus.iter().enumerate() {
        markdown.push_str(&gen::validate::render(&format!("Takeover {tau} s before close"), &observers[2 * index].0, &observers[2 * index + 1].0));
        if let Some(stats) = &observers[2 * index + 1].1 {
            let mut events: Vec<String> = stats.events.iter().map(|(kind, count)| format!("{kind} {count}")).collect();
            events.sort();
            markdown.push_str(&format!("\nGenerated: {} takeovers; events {}; follow-ons {}; one-sided quotes {}; repaired crossings {:?}.\n", stats.takeovers, events.join(", "), stats.follow_ons, stats.one_sided_quotes, stats.crossed_after));
        }
        markdown.push('\n');
    }
    let dir = args.store.join("reports");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("generator-validation-{dataset}-{}.md", from.replace(':', "")));
    std::fs::write(&path, &markdown)?;
    println!("{markdown}\n{:.0}s → {}", started.elapsed().as_secs_f64(), path.display());
    Ok(())
}

/// The generator model for a run: all fitted days, or a day-bootstrap draw (seeded).
fn model_for(fitted: &gen::fit::Fitted, bootstrap: bool, seed: u64, prior: f64) -> gen::model::Model {
    let days: Vec<String> = fitted.days.keys().cloned().collect();
    let chosen = if bootstrap && !days.is_empty() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ 0xD4A5);
        (0..days.len()).map(|_| days[rng.gen_range(0..days.len())].clone()).collect()
    } else {
        days
    };
    gen::model::Model::build(fitted, &chosen, prior)
}

fn chrono_free_stamp() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|duration| duration.as_millis() as i64).unwrap_or_default();
    let stamp = qhsim_core::time::utc_stamp(now);
    stamp[..19].replace([' ', ':'], "-")
}

fn binary_hash() -> String {
    use sha2::Digest;
    std::env::current_exe().ok().and_then(|path| std::fs::read(path).ok()).map(|bytes| format!("{:x}", sha2::Sha256::digest(bytes))).unwrap_or_default()
}

fn run_parity(args: &Args) -> anyhow::Result<()> {
    use sim::{feed::Period, latency::{Latency, LatencyProfile, LatencySamples}, queue::QueueModel, Engine, RunConfig};
    let dataset = args.datasets.first().cloned().unwrap_or_else(|| "harvest".into());
    let files = qhsim_core::store::dataset_files(&args.store, &dataset)?;
    let hours: Vec<i64> = files.iter().filter_map(|path| sim::feed::hour_of(path)).collect();
    anyhow::ensure!(!hours.is_empty(), "dataset {dataset} has no store hours");
    let period = Period { dataset: dataset.clone(), from_ms: hours[0], to_ms: hours[hours.len() - 1] + 3_600_000 };
    let known = storecmd::load_meta(&args.store)?;
    let models: Vec<QueueModel> = if args.queue.is_empty() {
        vec![QueueModel::RiskAverse, QueueModel::Linear, QueueModel::Optimistic]
    } else {
        args.queue.iter().map(|name| QueueModel::parse(name).ok_or_else(|| anyhow::anyhow!("unknown queue model {name}"))).collect::<anyhow::Result<_>>()?
    };
    let mut markdown = format!("# Parity — simulated vs real fills of the bot's orders ({dataset}, {} → {})\n\nThe bot's own recorded effects on the books are removed from the replayed world; each order then reaches the simulated exchange at the end of Kalshi's acceptance millisecond (after every other participant's event stamped in it); amends and cancels the same way; delays zero (this tests the exchange model, not latency).\n\n", qhsim_core::time::utc_stamp(period.from_ms), qhsim_core::time::utc_stamp(period.to_ms));
    let mut json = Vec::new();
    for model in models {
        let orders = parity::load_bot_orders(&args.store, &period)?;
        let footprints = parity::footprints(&orders);
        let readings = parity::load_queue_readings(&args.store, &period, "rec").unwrap_or_default();
        let probes: Vec<i64> = readings.iter().map(|reading| reading.at_ms * 1000).collect();
        let mut replay = parity::BotReplay::new(orders);
        let latency = Latency::new(LatencyProfile::Fixed { feed_us: 0, entry_us: 0, response_us: 0 }, LatencySamples::fallback(), 1, 0);
        let cfg = RunConfig { store: args.store.clone(), reactive: None, synthetic: None, probes, scenario: Default::default(), seed: 1, footprints, periods: vec![period.clone()], queue: model, latency, start_cash: rust_decimal::Decimal::from(1_000_000), trace: false };
        let started = std::time::Instant::now();
        let result = Engine::new(cfg, known.clone(), &mut replay).run()?;
        let (rows, summary) = parity::compare(&replay);
        println!("{}: {} of {} orders agree ({} records in {:.1}s; footprints {} given, {} contracts removed, {} unmatched)", model.label(), summary.agree, summary.orders, result.records, started.elapsed().as_secs_f64(), result.footprints.given, qhsim_core::units::fmt_qty(result.footprints.applied_contracts), qhsim_core::units::fmt_qty(result.footprints.left_contracts));
        markdown.push_str(&parity::render(&model.label(), &rows, &summary));
        markdown.push('\n');
        let queue_rows = parity::compare_queue(&replay, &readings, &result.probes);
        let matched: Vec<_> = queue_rows.iter().filter_map(|(_, _, real, est)| est.map(|est| (*real as f64, est))).collect();
        if !readings.is_empty() {
            let mae = matched.iter().map(|(real, est)| (real - est).abs()).sum::<f64>() / matched.len().max(1) as f64 / 100.0;
            let bias = matched.iter().map(|(real, est)| est - real).sum::<f64>() / matched.len().max(1) as f64 / 100.0;
            markdown.push_str(&format!("Queue truth ({}): {} readings from Kalshi of the real contracts ahead of a resting bot order; {} matched to a simulated order; mean absolute error {:.2} contracts, mean bias {:+.2} (estimate − real).\n\n", model.label(), readings.len(), matched.len(), mae, bias));
        }
        json.push(serde_json::json!({"queue": model.label(), "summary": summary, "rows": rows, "exchange": result.exchange, "queue_truth": parity::compare_queue(&replay, &readings, &result.probes)}));
    }
    let dir = args.store.join("reports");
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(format!("parity-{dataset}.md")), &markdown)?;
    std::fs::write(dir.join(format!("parity-{dataset}.json")), serde_json::to_vec_pretty(&json)?)?;
    println!("report: {}", dir.join(format!("parity-{dataset}.md")).display());
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args = parse();
    let words: Vec<&str> = args.words.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["store", "ingest"] => storecmd::ingest(&args.store, &args.datasets, args.threads, args.force),
        ["store", "meta"] => storecmd::merge_meta(&args.store).map(|_| ()),
        ["store", "verify"] => storecmd::verify(&args.store, &args.datasets),
        ["store", "status"] => storecmd::status(&args.store),
        ["store", "dump", file] => storecmd::dump(std::path::Path::new(file), args.limit, &args.kinds, args.market.as_deref(), args.around),
        ["calibrate", "latency"] => {
            let samples = calib::latency(&args.store, &["harvest", "rec"])?;
            let dir = args.store.join("calib");
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("latency.json"), serde_json::to_vec(&samples)?)?;
            println!("{}", samples.provenance);
            Ok(())
        }
        ["calibrate", "returns"] => {
            let coins: Vec<String> = if args.coins.is_empty() { ["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "HYPE"].iter().map(|coin| (*coin).to_owned()).collect() } else { args.coins.clone() };
            let known = storecmd::load_meta(&args.store)?;
            let pool = sim::synth::build_pool(&args.store, &["aug15m", "harvest"], &coins, &known)?;
            sim::synth::save_pool(&args.store, &pool)?;
            println!("return pool: {} seconds × {} coins ({:?}), decimals {:?} → {}", pool.rows.len(), pool.coins.len(), pool.coins, pool.decimals, sim::synth::pool_path(&args.store).display());
            Ok(())
        }
        ["calibrate", "generator"] => {
            // In order of preference: a market recorded by several datasets is fitted from the
            // first that has it.
            let datasets = if args.datasets.is_empty() { vec!["rec".to_owned(), "harvest".to_owned(), "aug15m".to_owned()] } else { args.datasets.clone() };
            let held_out: std::collections::BTreeSet<String> = args.holdout.iter().cloned().collect();
            let known = storecmd::load_meta(&args.store)?;
            let started = std::time::Instant::now();
            let fitted = gen::fit::fit(&args.store, &datasets, &known, &held_out)?;
            gen::save(&args.store, &fitted)?;
            let days: Vec<String> = fitted.days.keys().cloned().collect();
            let model = gen::model::Model::build(&fitted, &days, args.prior);
            let summary = gen::summarize(&fitted, &model);
            std::fs::write(args.store.join("calib").join("generator.md"), &summary)?;
            println!("{summary}\nfitted in {:.0}s → {}", started.elapsed().as_secs_f64(), gen::fitted_path(&args.store).display());
            Ok(())
        }
        ["calibrate", "condense"] => {
            let out = args.out.clone().ok_or_else(|| anyhow::anyhow!("--out FILE is required"))?;
            let bytes = bincode::serialize(&gen::condense(&gen::load(&args.store)?))?;
            std::fs::write(&out, zstd::stream::encode_all(&bytes[..], 19)?)?;
            println!("{}", out.display());
            Ok(())
        }
        ["parity"] => run_parity(&args),
        ["run"] => run_strategy(&args),
        ["validate", "generator"] => validate_generator(&args),
        ["strategies"] => {
            for (name, about) in strategies::LIST {
                println!("{name:<12} {about}");
            }
            Ok(())
        }
        _ => usage(),
    }
}
