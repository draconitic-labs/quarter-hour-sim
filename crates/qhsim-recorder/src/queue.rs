//! Queue-truth sidecar: while the account has resting orders (the live bot's maker
//! orders), poll Kalshi's queue-position endpoint and journal every reply.
//!
//! `GET /portfolio/orders/queue_positions` returns, for each resting order, the number of
//! contracts that must trade before it gets any fill (price-time priority). These replies
//! are the only ground truth for the simulator's queue-position estimator.
//!
//! Resting orders are learned from the `user_orders` websocket channel and reconciled
//! every minute with `GET /portfolio/orders?status=resting`. Read-only: GET requests only.

use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::{journal::Journal, kalshi_ws::OrderEvent, rest::Rest};

const RECONCILE_EVERY: Duration = Duration::from_secs(60);
/// After a refusal (no permission), wait this long before trying again.
const REFUSED_WAIT: Duration = Duration::from_secs(600);

#[derive(Default)]
pub struct QueueStats {
    pub polls: AtomicU64,
    pub replies_with_positions: AtomicU64,
    pub resting: AtomicU64,
    pub errors: AtomicU64,
    pub refused: AtomicU64,
}

pub async fn run(poll_ms: u64, rest: Arc<Rest>, journal: Journal, mut orders: mpsc::Receiver<OrderEvent>, stats: Arc<QueueStats>) {
    if poll_ms == 0 {
        // Drain so the websocket never blocks on a full channel.
        while orders.recv().await.is_some() {}
        return;
    }
    let mut resting: BTreeMap<String, String> = BTreeMap::new();
    let mut poll = tokio::time::interval(Duration::from_millis(poll_ms));
    poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut reconcile = tokio::time::interval(RECONCILE_EVERY);
    let mut refused_until: Option<tokio::time::Instant> = None;
    loop {
        tokio::select! {
            event = orders.recv() => {
                let Some(event) = event else { return };
                if event.status == "resting" {
                    resting.insert(event.order_id, event.ticker);
                } else {
                    resting.remove(&event.order_id);
                }
            }
            _ = reconcile.tick() => {
                if refused_until.is_some_and(|until| tokio::time::Instant::now() < until) {
                    continue;
                }
                match rest.get("/portfolio/orders?status=resting&limit=200", true).await {
                    Ok(reply) if reply.status == 200 => {
                        let body: Value = serde_json::from_str(&reply.body).unwrap_or(Value::Null);
                        resting = body["orders"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|order| Some((order["order_id"].as_str()?.to_owned(), order["ticker"].as_str()?.to_owned())))
                            .collect();
                        journal.note_at("resting_orders", reply.recv_ms, json!({"count": resting.len(), "orders": resting}));
                    }
                    Ok(reply) => {
                        if matches!(reply.status, 401 | 403) {
                            stats.refused.fetch_add(1, Ordering::Relaxed);
                            refused_until = Some(tokio::time::Instant::now() + REFUSED_WAIT);
                        }
                        stats.errors.fetch_add(1, Ordering::Relaxed);
                        journal.note_at("queue_error", reply.sent_ms, json!({"path": "/portfolio/orders", "status": reply.status, "body": reply.body.chars().take(300).collect::<String>()}));
                    }
                    Err(error) => {
                        stats.errors.fetch_add(1, Ordering::Relaxed);
                        journal.note("queue_error", json!({"path": "/portfolio/orders", "error": format!("{error:#}")}));
                    }
                }
            }
            _ = poll.tick() => {
                stats.resting.store(resting.len() as u64, Ordering::Relaxed);
                if resting.is_empty() || refused_until.is_some_and(|until| tokio::time::Instant::now() < until) {
                    continue;
                }
                let mut tickers: Vec<&str> = resting.values().map(String::as_str).collect();
                tickers.sort_unstable();
                tickers.dedup();
                let path = format!("/portfolio/orders/queue_positions?market_tickers={}", tickers.join(","));
                stats.polls.fetch_add(1, Ordering::Relaxed);
                match rest.get(&path, true).await {
                    Ok(reply) if reply.status == 200 => {
                        let body: Value = serde_json::from_str(&reply.body).unwrap_or(Value::Null);
                        if body["queue_positions"].as_array().is_some_and(|positions| !positions.is_empty()) {
                            stats.replies_with_positions.fetch_add(1, Ordering::Relaxed);
                        }
                        journal.note_at("queue_positions", reply.recv_ms, json!({"sent_ms": reply.sent_ms, "recv_ms": reply.recv_ms, "positions": body["queue_positions"]}));
                    }
                    Ok(reply) => {
                        if matches!(reply.status, 401 | 403) {
                            stats.refused.fetch_add(1, Ordering::Relaxed);
                            refused_until = Some(tokio::time::Instant::now() + REFUSED_WAIT);
                        }
                        stats.errors.fetch_add(1, Ordering::Relaxed);
                        journal.note_at("queue_error", reply.sent_ms, json!({"path": path, "status": reply.status, "body": reply.body.chars().take(300).collect::<String>()}));
                    }
                    Err(error) => {
                        stats.errors.fetch_add(1, Ordering::Relaxed);
                        journal.note("queue_error", json!({"path": path, "error": format!("{error:#}")}));
                    }
                }
            }
        }
    }
}
