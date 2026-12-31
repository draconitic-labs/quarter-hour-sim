//! Backfill of past hourly crypto markets from Kalshi's public REST API (read-only).
//!
//! The live recorder has full order-book depth only from 2026-10-10 23:00 on. For the
//! hourly families before that, Kalshi still serves, per event: the market listing (strike,
//! rules, result, expiration value, volume), one-minute candlesticks for every market
//! (YES bid/ask open-high-low-close, traded price, volume, open interest), and every
//! public trade. This fetches those, newest events first, and writes one file per event:
//! `<out>/<series>/<event>.json.zst`. Existing files are skipped, so it resumes.
//!
//! Limits respected: unauthenticated requests, one at a time, `rate_ms` apart, with the
//! shared exponential back-off on 429. Trades come from the live endpoint, which holds
//! trades created after Kalshi's historical cutoff (2026-08-11).

use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};

use qhsim_core::time::{event_code_close_ms, parse_rfc3339_ms, utc_stamp};
use serde_json::{json, Value};

use crate::rest::Rest;

pub struct BackfillConfig {
    pub out_dir: PathBuf,
    pub series: Vec<String>,
    pub since_ms: i64,
    /// Markets per event whose trades are fetched (by volume), and the volume floor as a
    /// share of the event's most-traded market.
    pub trade_markets: usize,
    pub trade_share: f64,
    /// Candlestick window before close for events whose markets were listed long before
    /// (daily/weekly events in hourly series): only the final hours are fetched.
    pub window_hours: i64,
}

struct Event {
    series: String,
    ticker: String,
    close_ms: i64,
}

pub async fn run(rest: &Rest, config: &BackfillConfig) -> anyhow::Result<()> {
    let mut events = Vec::new();
    for series in &config.series {
        let listed = list_settled_events(rest, series, config.since_ms).await?;
        println!("{series}: {} settled events since {}", listed.len(), utc_stamp(config.since_ms));
        events.extend(listed);
    }
    // Newest first, across all series.
    events.sort_by(|a, b| b.close_ms.cmp(&a.close_ms).then_with(|| a.series.cmp(&b.series)));
    let total = events.len();
    let mut done = 0_usize;
    let mut fetched = 0_usize;
    for event in events {
        done += 1;
        let path = config.out_dir.join(&event.series).join(format!("{}.json.zst", event.ticker));
        if path.exists() {
            continue;
        }
        let started = std::time::Instant::now();
        match fetch_event(rest, config, &event).await {
            Ok((body, calls)) => {
                write_zst(&path, &body)?;
                fetched += 1;
                println!("[{done}/{total}] {} ({}) {} calls, {:.0}s", event.ticker, utc_stamp(event.close_ms), calls, started.elapsed().as_secs_f64());
            }
            Err(error) => println!("[{done}/{total}] {} FAILED: {error:#}", event.ticker),
        }
    }
    println!("backfill complete: {fetched} events fetched, {total} considered");
    Ok(())
}

async fn get_json(rest: &Rest, path: &str, calls: &mut usize) -> anyhow::Result<Value> {
    for attempt in 0..6 {
        *calls += 1;
        let reply = rest.get(path, false).await?;
        match reply.status {
            200 => return Ok(serde_json::from_str(&reply.body)?),
            429 | 500..=599 => tokio::time::sleep(Duration::from_secs(2 << attempt)).await,
            status => anyhow::bail!("{path}: HTTP {status}: {}", reply.body.chars().take(200).collect::<String>()),
        }
    }
    anyhow::bail!("{path}: gave up after repeated 429/5xx")
}

async fn list_settled_events(rest: &Rest, series: &str, since_ms: i64) -> anyhow::Result<Vec<Event>> {
    let mut events = Vec::new();
    let mut cursor = String::new();
    let mut calls = 0;
    loop {
        let body = get_json(rest, &format!("/events?series_ticker={series}&status=settled&limit=200{cursor}"), &mut calls).await?;
        let mut older = false;
        for event in body["events"].as_array().into_iter().flatten() {
            let Some(ticker) = event["event_ticker"].as_str() else { continue };
            let Some(close_ms) = ticker.split('-').nth(1).and_then(event_code_close_ms) else { continue };
            if close_ms < since_ms {
                older = true;
                continue;
            }
            events.push(Event { series: series.to_owned(), ticker: ticker.to_owned(), close_ms });
        }
        match body["cursor"].as_str() {
            Some(next) if !next.is_empty() && !older => cursor = format!("&cursor={next}"),
            _ => break,
        }
    }
    Ok(events)
}

async fn fetch_event(rest: &Rest, config: &BackfillConfig, event: &Event) -> anyhow::Result<(Value, usize)> {
    let mut calls = 0;
    let listing = get_json(rest, &format!("/markets?event_ticker={}&limit=1000", event.ticker), &mut calls).await?;
    let markets = listing["markets"].as_array().cloned().unwrap_or_default();
    let open_ms = markets.iter().filter_map(|market| market["open_time"].as_str().and_then(parse_rfc3339_ms)).min().unwrap_or(event.close_ms - 3_600_000);
    let start_ms = open_ms.max(event.close_ms - config.window_hours * 3_600_000);
    // One-minute candles for every market, paged (Kalshi caps candles per call and
    // returns `adjusted_end_ts`).
    let mut candles: serde_json::Map<String, Value> = serde_json::Map::new();
    let mut start = start_ms / 1000;
    let end = event.close_ms / 1000;
    let mut guard = 0;
    while start < end && guard < 400 {
        guard += 1;
        let body = get_json(rest, &format!("/series/{}/events/{}/candlesticks?start_ts={start}&end_ts={end}&period_interval=1", event.series, event.ticker), &mut calls).await?;
        let tickers = body["market_tickers"].as_array().cloned().unwrap_or_default();
        let rows = body["market_candlesticks"].as_array().cloned().unwrap_or_default();
        for (ticker, row) in tickers.iter().zip(rows) {
            let Some(ticker) = ticker.as_str() else { continue };
            let entry = candles.entry(ticker.to_owned()).or_insert_with(|| json!([]));
            if let (Some(list), Some(row)) = (entry.as_array_mut(), row.as_array()) {
                for candle in row {
                    let end_ts = candle["end_period_ts"].as_i64();
                    if !list.iter().any(|known| known["end_period_ts"].as_i64() == end_ts) {
                        list.push(candle.clone());
                    }
                }
            }
        }
        let adjusted = body["adjusted_end_ts"].as_i64().unwrap_or(end);
        if adjusted >= end || adjusted <= start {
            break;
        }
        start = adjusted;
    }
    // Trades of the most-traded markets.
    let volume = |market: &Value| market["volume_fp"].as_str().and_then(|v| v.parse::<f64>().ok()).or_else(|| market["volume"].as_f64()).unwrap_or(0.0);
    let mut ranked: Vec<&Value> = markets.iter().filter(|market| volume(market) > 0.0).collect();
    ranked.sort_by(|a, b| volume(b).total_cmp(&volume(a)));
    let top = ranked.first().map(|market| volume(market)).unwrap_or(0.0);
    let mut trades: serde_json::Map<String, Value> = serde_json::Map::new();
    for market in ranked.iter().take(config.trade_markets).filter(|market| volume(market) >= top * config.trade_share) {
        let Some(ticker) = market["ticker"].as_str() else { continue };
        let mut list = Vec::new();
        let mut cursor = String::new();
        for _ in 0..200 {
            let body = get_json(rest, &format!("/markets/trades?ticker={ticker}&min_ts={}&max_ts={}&limit=1000{cursor}", start_ms / 1000 - 60, event.close_ms / 1000 + 120), &mut calls).await?;
            list.extend(body["trades"].as_array().cloned().unwrap_or_default());
            match body["cursor"].as_str() {
                Some(next) if !next.is_empty() => cursor = format!("&cursor={next}"),
                _ => break,
            }
        }
        trades.insert(ticker.to_owned(), Value::Array(list));
    }
    let body = json!({
        "series": event.series,
        "event_ticker": event.ticker,
        "close_ms": event.close_ms,
        "window_start_ms": start_ms,
        "fetched_ms": qhsim_core_now(),
        "markets": markets,
        "candles": candles,
        "trades": trades,
    });
    Ok((body, calls))
}

fn qhsim_core_now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|duration| duration.as_millis() as i64).unwrap_or_default()
}

/// Writes atomically (temporary name, then rename).
fn write_zst(path: &Path, body: &Value) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension("partial");
    {
        let file = std::fs::File::create(&temp)?;
        let mut encoder = zstd::stream::Encoder::new(file, 9)?;
        encoder.write_all(&serde_json::to_vec(body)?)?;
        encoder.finish()?.sync_all()?;
    }
    std::fs::rename(&temp, path)?;
    Ok(())
}
