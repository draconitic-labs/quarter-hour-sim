//! qhsim-recorder — read-only recorder feeding the qhsim simulator.
//!
//! Records, for every configured Kalshi crypto series (15-minute and hourly directional
//! and range ladders), each market's full order book (snapshot + deltas) and trades from
//! two minutes before open to two minutes after close; all relayed CF Benchmarks prints;
//! market lifecycle; Coinbase and Kraken spot; and, as the queue-truth sidecar, the
//! queue position of every resting order on the account. It uses a read-only market-data
//! key and contains no order endpoint.
//!
//! Usage: `qhsim-recorder run --config <path>`, `qhsim-recorder probe --config <path>`,
//! or `qhsim-recorder backfill --config <path> [--since YYYY-MM-DD] [--rate-ms N]`
//! (past hourly markets: listings, one-minute candles, trades; see `backfill.rs`).

mod auth;
mod backfill;
mod config;
mod discovery;
mod journal;
mod kalshi_ws;
mod queue;
mod rest;
mod spot;
mod util;

use std::{path::PathBuf, sync::Arc, time::Duration};

use serde_json::json;

use crate::{
    auth::Signer,
    config::Config,
    discovery::{DiscoveryStats, Wanted},
    journal::Journal,
    kalshi_ws::WsStats,
    queue::QueueStats,
    rest::Rest,
    spot::{SpotStats, Venue},
};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let command = args.get(1).map(String::as_str).unwrap_or_default();
    let config_path = args.iter().position(|arg| arg == "--config").and_then(|index| args.get(index + 1)).map(PathBuf::from);
    let (Some(config_path), "run" | "probe" | "backfill") = (config_path, command) else {
        eprintln!("usage: qhsim-recorder <run|probe|backfill> --config <path> [--since YYYY-MM-DD] [--rate-ms N]");
        std::process::exit(2);
    };
    let flag = |name: &str| args.iter().position(|arg| arg == name).and_then(|index| args.get(index + 1)).cloned();
    let config = Arc::new(Config::load(&config_path)?);
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    match command {
        "probe" => runtime.block_on(probe(config)),
        "backfill" => {
            let since = flag("--since").unwrap_or_else(|| "2026-08-11".into());
            let since_ms = qhsim_core::time::parse_rfc3339_ms(&format!("{since}T00:00:00Z")).ok_or_else(|| anyhow::anyhow!("bad --since {since}"))?;
            let rate_ms: u64 = flag("--rate-ms").and_then(|text| text.parse().ok()).unwrap_or(1000);
            let out_dir = config.out_dir.parent().map(|parent| parent.join("backfill")).unwrap_or_else(|| config.out_dir.join("backfill"));
            let series: Vec<String> = config.series.iter().filter(|series| !series.ends_with("15M")).cloned().collect();
            let signer = Arc::new(Signer::load(&config.key_id_json, &config.private_key_pem).map_err(|error| anyhow::anyhow!(error))?);
            let rest = Rest::new(&config.rest_base_url, signer, Duration::from_millis(rate_ms))?;
            let backfill = backfill::BackfillConfig { out_dir, series, since_ms, trade_markets: 12, trade_share: 0.01, window_hours: 2 };
            runtime.block_on(backfill::run(&rest, &backfill))
        }
        _ => runtime.block_on(run(config)),
    }
}

async fn run(config: Arc<Config>) -> anyhow::Result<()> {
    let signer = Arc::new(Signer::load(&config.key_id_json, &config.private_key_pem).map_err(|error| anyhow::anyhow!(error))?);
    let journal = Journal::start(config.out_dir.clone())?;
    journal.note(
        "session_start",
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "series": config.series,
            "horizon_minutes": config.horizon_minutes,
            "chunk_size": config.chunk_size,
            "coinbase_products": config.coinbase_products,
            "kraken_symbols": config.kraken_symbols,
            "queue_poll_ms": config.queue_poll_ms,
            "book_convention": "orderbook_delta with use_yes_price=true (no-side levels are YES asks)",
        }),
    );
    let rest = Arc::new(Rest::new(&config.rest_base_url, signer.clone(), Duration::from_millis(config.rest_spacing_ms))?);
    let (wanted_tx, wanted_rx) = tokio::sync::watch::channel(Wanted::new());
    let (nudge_tx, nudge_rx) = tokio::sync::mpsc::channel(256);
    let (order_tx, order_rx) = tokio::sync::mpsc::channel(4096);
    let discovery_stats = Arc::new(DiscoveryStats::default());
    let ws_stats = Arc::new(WsStats::default());
    let queue_stats = Arc::new(QueueStats::default());
    let spot_stats = Arc::new(SpotStats::default());

    tokio::spawn(discovery::run(config.clone(), rest.clone(), journal.clone(), wanted_tx, nudge_rx, discovery_stats.clone()));
    tokio::spawn(kalshi_ws::run(config.clone(), signer.clone(), journal.clone(), wanted_rx, nudge_tx, order_tx, ws_stats.clone()));
    tokio::spawn(queue::run(config.queue_poll_ms, rest.clone(), journal.clone(), order_rx, queue_stats.clone()));
    tokio::spawn(spot::run(Venue::Coinbase, config.coinbase_products.clone(), journal.clone(), spot_stats.clone()));
    tokio::spawn(spot::run(Venue::Kraken, config.kraken_symbols.clone(), journal.clone(), spot_stats.clone()));

    let mut health = tokio::time::interval(Duration::from_secs(60));
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    loop {
        tokio::select! {
            _ = health.tick() => {
                let load = |counter: &std::sync::atomic::AtomicU64| counter.load(std::sync::atomic::Ordering::Relaxed);
                let status = json!({
                    "at_ms": util::now_ms(),
                    "journal": journal.view(),
                    "discovery": {"polls": load(&discovery_stats.polls), "errors": load(&discovery_stats.errors), "markets_seen": load(&discovery_stats.markets_seen), "wanted": load(&discovery_stats.wanted)},
                    "kalshi_ws": {
                        "connects": load(&ws_stats.connects), "frames": load(&ws_stats.frames), "book_frames": load(&ws_stats.book_frames),
                        "trades": load(&ws_stats.trades), "cf_prints": load(&ws_stats.cf_prints), "seq_gaps": load(&ws_stats.seq_gaps),
                        "trade_gaps": load(&ws_stats.trade_gaps), "command_errors": load(&ws_stats.command_errors), "subscribed_markets": load(&ws_stats.subscribed_markets),
                        "private_refused": load(&ws_stats.private_refused), "subscriptions_lost": load(&ws_stats.subscriptions_lost),
                    },
                    "queue": {"polls": load(&queue_stats.polls), "with_positions": load(&queue_stats.replies_with_positions), "resting": load(&queue_stats.resting), "errors": load(&queue_stats.errors), "refused": load(&queue_stats.refused)},
                    "spot": {"coinbase_frames": load(&spot_stats.coinbase_frames), "kraken_frames": load(&spot_stats.kraken_frames), "reconnects": load(&spot_stats.reconnects)},
                });
                journal.note("health", status.clone());
                write_status(&config.out_dir, &status);
            }
            _ = tokio::signal::ctrl_c() => break,
            _ = terminate.recv() => break,
        }
    }
    journal.note("session_stop", json!({}));
    journal.flush(Duration::from_secs(5));
    Ok(())
}

/// `status.json` next to the journal, replaced atomically (for monitoring by hand).
fn write_status(dir: &std::path::Path, status: &serde_json::Value) {
    let temp = dir.join(".status.json.tmp");
    if std::fs::write(&temp, serde_json::to_vec_pretty(status).unwrap_or_default()).is_ok() {
        let _ = std::fs::rename(&temp, dir.join("status.json"));
    }
}

/// Checks the read-only key and the endpoints the recorder needs, and prints only status
/// codes and counts (no key material, no balances).
async fn probe(config: Arc<Config>) -> anyhow::Result<()> {
    let signer = Arc::new(Signer::load(&config.key_id_json, &config.private_key_pem).map_err(|error| anyhow::anyhow!(error))?);
    let rest = Rest::new(&config.rest_base_url, signer.clone(), Duration::from_millis(config.rest_spacing_ms))?;
    let reply = rest.get("/exchange/status", false).await?;
    println!("exchange/status: HTTP {} {}", reply.status, reply.body.chars().take(120).collect::<String>());
    let reply = rest.get("/portfolio/balance", true).await?;
    println!("portfolio/balance (signed, read-only key): HTTP {}", reply.status);
    let reply = rest.get("/portfolio/orders?limit=50", true).await?;
    if reply.status == 200 {
        let body: serde_json::Value = serde_json::from_str(&reply.body)?;
        let orders = body["orders"].as_array().cloned().unwrap_or_default();
        let harvest = orders.iter().filter(|order| order["client_order_id"].as_str().is_some_and(|id| id.starts_with("kh-"))).count();
        println!("portfolio/orders: HTTP 200, {} recent orders, {} placed by the Harvest bot (client id kh-…)", orders.len(), harvest);
    } else {
        println!("portfolio/orders: HTTP {}", reply.status);
    }
    let reply = rest.get("/portfolio/orders/queue_positions", true).await?;
    println!("portfolio/orders/queue_positions: HTTP {} {}", reply.status, reply.body.chars().take(200).collect::<String>());
    Ok(())
}
