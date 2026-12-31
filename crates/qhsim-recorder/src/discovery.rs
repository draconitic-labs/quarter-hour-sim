//! Market discovery over public REST.
//!
//! Markets are listed (status `initialized`) about an hour before they open, so steady
//! polling of each series finds every market long before its subscription starts; there
//! is no burst at quarter-hour boundaries (Kalshi's public rate limit is tight).
//!
//! Each configured series is listed with `min_close_ts`/`max_close_ts` so only markets
//! closing within the horizon come back (the far daily/weekly events of the hourly series
//! are left out until their last hour). A market is *wanted* — its book and trades get
//! subscribed — from two minutes before it opens until two minutes after it closes.
//!
//! Every market is journaled once in full (`market` note: strike, rules, tick grid, times),
//! and every event is fetched again after close (`event_markets` note: results and
//! expiration values), so the store is self-describing.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use serde_json::{json, Value};
use tokio::sync::{mpsc, watch};

use crate::{config::Config, journal::Journal, rest::Rest, util::{now_ms, parse_rfc3339_utc_ms}};

/// ticker → close time (Unix ms).
pub type Wanted = BTreeMap<String, i64>;

const PRE_OPEN_MS: i64 = 120_000;
const POST_CLOSE_MS: i64 = 120_000;
/// Settlement re-fetches after close.
const SETTLE_FETCH_AFTER_MS: [i64; 2] = [90_000, 900_000];
/// Retry delay after a failed listing.
const FAILED_RETRY_MS: i64 = 5_000;

#[derive(Default)]
pub struct DiscoveryStats {
    pub polls: AtomicU64,
    pub errors: AtomicU64,
    pub markets_seen: AtomicU64,
    pub wanted: AtomicU64,
}

struct SeriesState {
    name: String,
    next_poll_ms: i64,
    last_poll_ms: i64,
}

struct Market {
    open_ms: i64,
    close_ms: i64,
}

struct EventState {
    close_ms: i64,
    fetches: usize,
    failures: usize,
}

pub async fn run(config: Arc<Config>, rest: Arc<Rest>, journal: Journal, wanted_tx: watch::Sender<Wanted>, mut nudges: mpsc::Receiver<String>, stats: Arc<DiscoveryStats>) {
    // Staggered first listings: no burst at start-up.
    let start = now_ms();
    let spacing = i64::try_from(config.rest_spacing_ms).unwrap_or(500) * 2;
    let mut series: Vec<SeriesState> = config
        .series
        .iter()
        .enumerate()
        .map(|(index, name)| SeriesState { name: name.clone(), next_poll_ms: start + index as i64 * spacing, last_poll_ms: 0 })
        .collect();
    let mut markets: HashMap<String, Market> = HashMap::new();
    let mut events: BTreeMap<String, EventState> = BTreeMap::new();
    let mut tick = tokio::time::interval(Duration::from_millis(200));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        let now = now_ms();
        while let Ok(name) = nudges.try_recv() {
            if let Some(state) = series.iter_mut().find(|state| state.name == name) {
                if now - state.last_poll_ms > 2_000 {
                    state.next_poll_ms = state.next_poll_ms.min(now);
                }
            }
        }
        // One due series per tick (REST pacing is enforced in `Rest` as well).
        if let Some(state) = series.iter_mut().filter(|state| state.next_poll_ms <= now).min_by_key(|state| state.next_poll_ms) {
            let outcome = poll_series(&config, &rest, &journal, &state.name, &mut markets, &mut events, &stats).await;
            let now = now_ms();
            state.last_poll_ms = now;
            // A failed listing (429, timeout) is retried soon; it says nothing about activity.
            state.next_poll_ms = now
                + match outcome {
                    Some(true) => i64::try_from(config.active_poll_seconds).unwrap_or(20) * 1000,
                    Some(false) => i64::try_from(config.idle_poll_seconds).unwrap_or(180) * 1000,
                    None => FAILED_RETRY_MS,
                };
        }

        // Settlement re-fetches.
        let now = now_ms();
        let due: Option<String> = events
            .iter()
            .find(|(_, event)| event.fetches < SETTLE_FETCH_AFTER_MS.len() && now >= event.close_ms + SETTLE_FETCH_AFTER_MS[event.fetches])
            .map(|(name, _)| name.clone());
        if let Some(name) = due {
            let ok = fetch_event(&rest, &journal, &name, &stats).await;
            if let Some(event) = events.get_mut(&name) {
                // A failed fetch is retried (up to 10 times) rather than counted as done.
                if ok {
                    event.fetches += 1;
                } else {
                    event.failures += 1;
                    if event.failures >= 10 {
                        event.fetches += 1;
                        event.failures = 0;
                    }
                }
            }
        }
        events.retain(|_, event| event.fetches < SETTLE_FETCH_AFTER_MS.len());

        // Wanted set: from two minutes before open until two minutes after close.
        let now = now_ms();
        markets.retain(|_, market| market.close_ms + 86_400_000 > now);
        let wanted: Wanted = markets
            .iter()
            .filter(|(_, market)| market.open_ms - PRE_OPEN_MS <= now && now <= market.close_ms + POST_CLOSE_MS)
            .map(|(ticker, market)| (ticker.clone(), market.close_ms))
            .collect();
        stats.wanted.store(wanted.len() as u64, Ordering::Relaxed);
        wanted_tx.send_if_modified(|current| {
            if *current != wanted {
                *current = wanted;
                true
            } else {
                false
            }
        });
    }
}

/// Lists one series' markets closing within the horizon. Returns whether any came back,
/// or `None` if the listing failed.
async fn poll_series(
    config: &Config,
    rest: &Rest,
    journal: &Journal,
    series: &str,
    markets: &mut HashMap<String, Market>,
    events: &mut BTreeMap<String, EventState>,
    stats: &DiscoveryStats,
) -> Option<bool> {
    let now_s = now_ms() / 1000;
    let max_close = now_s + config.horizon_minutes * 60;
    let mut cursor = String::new();
    let mut any = false;
    for _page in 0..10 {
        let path = format!("/markets?series_ticker={series}&min_close_ts={now_s}&max_close_ts={max_close}&limit=1000{cursor}");
        stats.polls.fetch_add(1, Ordering::Relaxed);
        let reply = match rest.get(&path, false).await {
            Ok(reply) => reply,
            Err(error) => {
                stats.errors.fetch_add(1, Ordering::Relaxed);
                journal.note("rest_error", json!({"path": path, "error": format!("{error:#}")}));
                return None;
            }
        };
        if reply.status != 200 {
            stats.errors.fetch_add(1, Ordering::Relaxed);
            journal.note_at("rest_error", reply.sent_ms, json!({"path": path, "status": reply.status, "body": reply.body.chars().take(300).collect::<String>()}));
            return None;
        }
        let Ok(body) = serde_json::from_str::<Value>(&reply.body) else {
            stats.errors.fetch_add(1, Ordering::Relaxed);
            journal.note("rest_error", json!({"path": path, "error": "reply is not JSON"}));
            return None;
        };
        for market in body["markets"].as_array().into_iter().flatten() {
            let Some(ticker) = market["ticker"].as_str() else { continue };
            let (Some(open_ms), Some(close_ms)) = (
                market["open_time"].as_str().and_then(parse_rfc3339_utc_ms),
                market["close_time"].as_str().and_then(parse_rfc3339_utc_ms),
            ) else {
                continue;
            };
            any = true;
            if let Some(event) = market["event_ticker"].as_str() {
                events.entry(event.to_owned()).or_insert(EventState { close_ms, fetches: 0, failures: 0 }).close_ms = close_ms;
            }
            match markets.get_mut(ticker) {
                Some(known) => {
                    known.open_ms = open_ms;
                    known.close_ms = close_ms;
                }
                None => {
                    stats.markets_seen.fetch_add(1, Ordering::Relaxed);
                    journal.note_at("market", reply.recv_ms, market.clone());
                    markets.insert(ticker.to_owned(), Market { open_ms, close_ms });
                }
            }
        }
        match body["cursor"].as_str() {
            Some(next) if !next.is_empty() => cursor = format!("&cursor={next}"),
            _ => break,
        }
    }
    Some(any)
}

async fn fetch_event(rest: &Rest, journal: &Journal, event: &str, stats: &DiscoveryStats) -> bool {
    let path = format!("/markets?event_ticker={event}&limit=1000");
    stats.polls.fetch_add(1, Ordering::Relaxed);
    match rest.get(&path, false).await {
        Ok(reply) if reply.status == 200 => {
            let body: Value = serde_json::from_str(&reply.body).unwrap_or(Value::Null);
            journal.note_at("event_markets", reply.recv_ms, json!({"event_ticker": event, "markets": body["markets"]}));
            true
        }
        Ok(reply) => {
            stats.errors.fetch_add(1, Ordering::Relaxed);
            journal.note_at("rest_error", reply.sent_ms, json!({"path": path, "status": reply.status, "body": reply.body.chars().take(300).collect::<String>()}));
            false
        }
        Err(error) => {
            stats.errors.fetch_add(1, Ordering::Relaxed);
            journal.note("rest_error", json!({"path": path, "error": format!("{error:#}")}));
            false
        }
    }
}
