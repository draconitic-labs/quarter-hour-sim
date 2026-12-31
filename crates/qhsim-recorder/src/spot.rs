//! Public spot feeds: Coinbase `ticker` and Kraken v2 `ticker` + `trade`. Raw frames are
//! journaled (`coinbase`, `kraken`); Kraken heartbeats are counted, not journaled.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tokio_tungstenite::tungstenite::Message;

use crate::{journal::Journal, util::now_ms};

const COINBASE_URL: &str = "wss://ws-feed.exchange.coinbase.com";
const KRAKEN_URL: &str = "wss://ws.kraken.com/v2";
const SILENCE: Duration = Duration::from_secs(30);

#[derive(Default)]
pub struct SpotStats {
    pub coinbase_frames: AtomicU64,
    pub kraken_frames: AtomicU64,
    pub reconnects: AtomicU64,
}

#[derive(Clone, Copy)]
pub enum Venue {
    Coinbase,
    Kraken,
}

impl Venue {
    fn source(self) -> &'static str {
        match self {
            Venue::Coinbase => "coinbase",
            Venue::Kraken => "kraken",
        }
    }
}

pub async fn run(venue: Venue, symbols: Vec<String>, journal: Journal, stats: Arc<SpotStats>) {
    if symbols.is_empty() {
        return;
    }
    let mut backoff = Duration::from_secs(1);
    loop {
        let started = Instant::now();
        let reason = match connect(venue, &symbols, &journal, &stats).await {
            Ok(reason) => reason,
            Err(error) => format!("{error:#}"),
        };
        stats.reconnects.fetch_add(1, Ordering::Relaxed);
        journal.note("spot_disconnected", json!({"venue": venue.source(), "reason": reason}));
        if started.elapsed() > Duration::from_secs(60) {
            backoff = Duration::from_secs(1);
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(30));
    }
}

async fn connect(venue: Venue, symbols: &[String], journal: &Journal, stats: &SpotStats) -> anyhow::Result<String> {
    let url = match venue {
        Venue::Coinbase => COINBASE_URL,
        Venue::Kraken => KRAKEN_URL,
    };
    let (mut ws, _) = tokio::time::timeout(Duration::from_secs(15), tokio_tungstenite::connect_async_with_config(url, None, true))
        .await
        .map_err(|_| anyhow::anyhow!("connect timed out"))??;
    let commands = match venue {
        Venue::Coinbase => vec![json!({"type": "subscribe", "product_ids": symbols, "channels": ["ticker"]})],
        Venue::Kraken => vec![
            json!({"method": "subscribe", "params": {"channel": "ticker", "symbol": symbols, "event_trigger": "bbo"}}),
            json!({"method": "subscribe", "params": {"channel": "trade", "symbol": symbols, "snapshot": false}}),
        ],
    };
    for command in commands {
        journal.note("spot_cmd", json!({"venue": venue.source(), "command": command}));
        ws.send(Message::Text(command.to_string().into())).await?;
    }
    let mut last_data = Instant::now();
    let mut watchdog = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            message = ws.next() => {
                let Some(message) = message else { return Ok("server closed the connection".into()) };
                match message? {
                    Message::Text(text) => {
                        let recv_ms = now_ms();
                        let text = text.as_str();
                        let heartbeat = match venue {
                            Venue::Coinbase => text.contains("\"type\":\"heartbeat\""),
                            Venue::Kraken => text.contains("\"channel\":\"heartbeat\"") || text.contains("\"channel\":\"status\""),
                        };
                        if !heartbeat {
                            journal.frame(venue.source(), recv_ms, text);
                            last_data = Instant::now();
                            match venue {
                                Venue::Coinbase => stats.coinbase_frames.fetch_add(1, Ordering::Relaxed),
                                Venue::Kraken => stats.kraken_frames.fetch_add(1, Ordering::Relaxed),
                            };
                        }
                    }
                    Message::Ping(payload) => ws.send(Message::Pong(payload)).await?,
                    Message::Close(_) => return Ok("server sent close".into()),
                    _ => {}
                }
            }
            _ = watchdog.tick() => {
                if last_data.elapsed() > SILENCE {
                    return Ok(format!("no data for {} s", SILENCE.as_secs()));
                }
            }
        }
    }
}
