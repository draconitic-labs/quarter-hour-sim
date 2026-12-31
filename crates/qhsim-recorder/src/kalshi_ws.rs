//! The recorder's one authenticated Kalshi websocket (read-only key).
//!
//! - Global channels: `cfbenchmarks_value` (all relayed indices), `market_lifecycle_v2`
//!   (exchange-wide; only frames of the recorded series are kept), and the account's
//!   `user_orders` and `fill` (the queue-truth sidecar learns about resting orders here).
//! - Books and trades: Kalshi keeps ONE subscription per channel per connection — a second
//!   `subscribe` is merged into the first and answered with `ok` (measured 2026-10-10). So
//!   there is one `orderbook_delta` subscription (with `use_yes_price: true`, the convention
//!   of every other recording on this machine) and one `trade` subscription, and markets
//!   are added and removed with `update_subscription` (`add_markets` / `delete_markets`)
//!   in batches. Existing books are never disturbed by a rollover.
//! - Every kept frame is journaled raw with its receive time before anything else.
//! - `seq` is checked per subscription over every frame that carries one (`ok` and
//!   `unsubscribed` replies use sequence numbers too). A book gap asks Kalshi for fresh
//!   snapshots of every subscribed market (`get_snapshot`) and is journaled as a
//!   `seq_gap` note; a trade gap is journaled.
//! - Every 10 minutes the recorder asks for checkpoint snapshots of every subscribed book
//!   (`get_snapshot`), journaled with a `checkpoint` note, for continuous verification.
//! - Recovery: no frame for 25 s, or no CF print for 45 s → reconnect. Kalshi ending a book
//!   or trade subscription on its own (`unsubscribed`, or a sid-level `error` such as code 25
//!   "Subscription buffer overflow" when the recorder falls behind), or answering an add/delete
//!   with "Unknown subscription ID" → reconnect (fresh subscriptions and snapshots; the ingest
//!   marks books dark across the reconnect). Backstop:
//!   no book frame for 5 minutes while books are subscribed → reconnect.

use std::{
    collections::{BTreeSet, HashMap},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use anyhow::Context;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::{client::IntoClientRequest, http::HeaderValue, Message};

use crate::{auth::Signer, config::Config, discovery::Wanted, journal::Journal, util::now_ms};

const FRAME_SILENCE: Duration = Duration::from_secs(25);
const CF_SILENCE: Duration = Duration::from_secs(45);
const BOOK_SILENCE: Duration = Duration::from_secs(300);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(15);
const RETRY_AFTER: Duration = Duration::from_secs(5);
/// Every this often, Kalshi is asked for fresh snapshots of every subscribed book. They
/// arrive in-stream, so the verifier can compare each one with the book rebuilt from
/// deltas (the only continuous check of reconstruction against Kalshi's own books).
const CHECKPOINT_EVERY: Duration = Duration::from_secs(600);

#[derive(Debug, Clone)]
pub struct OrderEvent {
    pub order_id: String,
    pub ticker: String,
    pub status: String,
}

#[derive(Default)]
pub struct WsStats {
    pub connects: AtomicU64,
    pub frames: AtomicU64,
    pub book_frames: AtomicU64,
    pub trades: AtomicU64,
    pub cf_prints: AtomicU64,
    pub seq_gaps: AtomicU64,
    pub trade_gaps: AtomicU64,
    pub subscribed_markets: AtomicU64,
    pub command_errors: AtomicU64,
    pub private_refused: AtomicU64,
    pub subscriptions_lost: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Channel {
    Book,
    Trade,
}

impl Channel {
    fn name(self) -> &'static str {
        match self {
            Channel::Book => "orderbook_delta",
            Channel::Trade => "trade",
        }
    }
}

/// What an outstanding command was for.
#[derive(Debug, Clone)]
enum Pending {
    Subscribe(Channel, Vec<String>),
    Add(Channel, Vec<String>),
    Delete(Channel, Vec<String>),
    Global(&'static str),
}

/// One market-scoped channel (books or trades).
#[derive(Default)]
struct MarketSub {
    sid: Option<u64>,
    /// Markets Kalshi has confirmed (or that are in a confirmed subscribe).
    confirmed: BTreeSet<String>,
    /// Markets in an outstanding command (subscribe/add/delete).
    in_flight: BTreeSet<String>,
    subscribe_pending: bool,
    retry_at: Option<Instant>,
}

struct Session<'a> {
    config: &'a Config,
    journal: &'a Journal,
    stats: &'a WsStats,
    next_id: u64,
    outbox: Vec<Value>,
    pending: HashMap<u64, (Pending, Instant)>,
    global_sids: HashMap<u64, &'static str>,
    last_seq: HashMap<u64, u64>,
    book: MarketSub,
    trade: MarketSub,
    wanted: BTreeSet<String>,
    /// Set when Kalshi ended a market-scoped subscription: the session reconnects.
    lost: Option<String>,
    last_book_frame: Instant,
}

impl Session<'_> {
    fn command(&mut self, cmd: &str, params: Value, pending: Option<Pending>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        if let Some(pending) = pending {
            self.pending.insert(id, (pending, Instant::now()));
        }
        let command = json!({"id": id, "cmd": cmd, "params": params});
        // Ticker lists are long; the journal keeps the command with its ticker count.
        let mut logged = command.clone();
        if let Some(tickers) = logged["params"]["market_tickers"].as_array().map(Vec::len) {
            logged["params"]["market_tickers_count"] = json!(tickers);
        }
        self.journal.note("ws_cmd", logged);
        self.outbox.push(command);
        id
    }

    fn sub(&mut self, channel: Channel) -> &mut MarketSub {
        match channel {
            Channel::Book => &mut self.book,
            Channel::Trade => &mut self.trade,
        }
    }

    /// Sends whatever subscribe/add/delete commands bring both channels to `wanted`.
    fn reconcile(&mut self) {
        let batch = self.config.chunk_size;
        for channel in [Channel::Book, Channel::Trade] {
            let wanted = self.wanted.clone();
            let sub = self.sub(channel);
            if sub.subscribe_pending || sub.retry_at.is_some_and(|at| Instant::now() < at) {
                continue;
            }
            sub.retry_at = None;
            let known: BTreeSet<String> = sub.confirmed.union(&sub.in_flight).cloned().collect();
            let add: Vec<String> = wanted.difference(&known).cloned().collect();
            let remove: Vec<String> = sub.confirmed.difference(&wanted).filter(|ticker| !sub.in_flight.contains(*ticker)).cloned().collect();
            let sid = sub.sid;
            match sid {
                None => {
                    if add.is_empty() {
                        continue;
                    }
                    // First batch subscribes; the rest is added once the sid is known.
                    let first: Vec<String> = add.iter().take(batch).cloned().collect();
                    let sub = self.sub(channel);
                    sub.subscribe_pending = true;
                    sub.in_flight.extend(first.iter().cloned());
                    let params = match channel {
                        Channel::Book => json!({"channels": ["orderbook_delta"], "market_tickers": first, "use_yes_price": true}),
                        Channel::Trade => json!({"channels": ["trade"], "market_tickers": first}),
                    };
                    self.command("subscribe", params, Some(Pending::Subscribe(channel, first)));
                }
                Some(sid) => {
                    for tickers in add.chunks(batch) {
                        self.sub(channel).in_flight.extend(tickers.iter().cloned());
                        self.command(
                            "update_subscription",
                            json!({"sid": sid, "market_tickers": tickers, "action": "add_markets"}),
                            Some(Pending::Add(channel, tickers.to_vec())),
                        );
                    }
                    for tickers in remove.chunks(batch) {
                        self.sub(channel).in_flight.extend(tickers.iter().cloned());
                        self.command(
                            "update_subscription",
                            json!({"sid": sid, "market_tickers": tickers, "action": "delete_markets"}),
                            Some(Pending::Delete(channel, tickers.to_vec())),
                        );
                    }
                }
            }
        }
        self.stats.subscribed_markets.store(self.book.confirmed.len() as u64, Ordering::Relaxed);
    }

    /// A book gap: ask for fresh snapshots of every subscribed market.
    fn resnapshot_books(&mut self) {
        let Some(sid) = self.book.sid else { return };
        let tickers: Vec<String> = self.book.confirmed.iter().cloned().collect();
        for batch in tickers.chunks(self.config.chunk_size) {
            // Kalshi answers with the snapshots themselves (no `ok`), so it is not tracked.
            self.command("update_subscription", json!({"sid": sid, "market_tickers": batch, "action": "get_snapshot"}), None);
        }
    }

    /// Kalshi no longer knows the channel's sid (code 7): the subscription is gone.
    fn check_unknown_sid(&mut self, channel: Channel, error: &Value) {
        if error["code"].as_u64() == Some(7) {
            self.lose(channel, format!("{} sid unknown to Kalshi: {error}", channel.name()));
        }
    }

    /// Records that a market-scoped subscription ended; the session reconnects.
    fn lose(&mut self, channel: Channel, reason: String) {
        if self.lost.is_none() {
            self.stats.subscriptions_lost.fetch_add(1, Ordering::Relaxed);
            self.journal.note("subscription_lost", json!({"channel": channel.name(), "sid": self.sub(channel).sid, "reason": reason}));
            self.lost = Some(reason);
        }
    }

    /// Settles a command's outcome. `ok` false means Kalshi refused it.
    fn settle(&mut self, id: u64, ok: bool, sid: Option<u64>, error: &Value) {
        let Some((pending, _)) = self.pending.remove(&id) else { return };
        match pending {
            Pending::Subscribe(channel, tickers) => {
                let sub = self.sub(channel);
                sub.subscribe_pending = false;
                for ticker in &tickers {
                    sub.in_flight.remove(ticker);
                }
                if ok {
                    sub.sid = sid.or(sub.sid);
                    sub.confirmed.extend(tickers);
                } else {
                    sub.retry_at = Some(Instant::now() + RETRY_AFTER);
                }
            }
            Pending::Add(channel, tickers) => {
                let sub = self.sub(channel);
                for ticker in &tickers {
                    sub.in_flight.remove(ticker);
                }
                if ok {
                    sub.confirmed.extend(tickers);
                } else {
                    sub.retry_at = Some(Instant::now() + RETRY_AFTER);
                    self.check_unknown_sid(channel, error);
                }
            }
            Pending::Delete(channel, tickers) => {
                if !ok {
                    self.check_unknown_sid(channel, error);
                }
                let sub = self.sub(channel);
                for ticker in &tickers {
                    sub.in_flight.remove(ticker);
                    if ok {
                        sub.confirmed.remove(ticker);
                    }
                }
                if !ok {
                    sub.retry_at = Some(Instant::now() + RETRY_AFTER);
                }
            }
            Pending::Global(channel) => {
                if ok {
                    if let Some(sid) = sid {
                        self.global_sids.insert(sid, channel);
                    }
                } else if matches!(channel, "user_orders" | "fill") {
                    self.stats.private_refused.fetch_add(1, Ordering::Relaxed);
                    self.journal.note("private_channel_refused", json!({"channel": channel, "error": error}));
                }
            }
        }
        if !ok {
            self.stats.command_errors.fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub async fn run(
    config: Arc<Config>,
    signer: Arc<Signer>,
    journal: Journal,
    mut wanted: watch::Receiver<Wanted>,
    nudges: mpsc::Sender<String>,
    orders: mpsc::Sender<OrderEvent>,
    stats: Arc<WsStats>,
) {
    let mut backoff = Duration::from_secs(1);
    loop {
        let started = Instant::now();
        stats.connects.fetch_add(1, Ordering::Relaxed);
        let reason = match session(&config, &signer, &journal, &mut wanted, &nudges, &orders, &stats).await {
            Ok(reason) => reason,
            Err(error) => format!("{error:#}"),
        };
        journal.note("ws_disconnected", json!({"reason": reason}));
        if started.elapsed() > Duration::from_secs(60) {
            backoff = Duration::from_secs(1);
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(30));
    }
}

async fn session(
    config: &Config,
    signer: &Signer,
    journal: &Journal,
    wanted: &mut watch::Receiver<Wanted>,
    nudges: &mpsc::Sender<String>,
    orders: &mpsc::Sender<OrderEvent>,
    stats: &WsStats,
) -> anyhow::Result<String> {
    let ws_path = reqwest::Url::parse(&config.ws_url)?.path().to_owned();
    let timestamp = now_ms().to_string();
    let auth = signer.sign(&timestamp, "GET", &ws_path);
    let mut request = config.ws_url.as_str().into_client_request()?;
    let headers = request.headers_mut();
    for (name, value) in [("KALSHI-ACCESS-KEY", auth.key_id), ("KALSHI-ACCESS-TIMESTAMP", auth.timestamp_ms), ("KALSHI-ACCESS-SIGNATURE", auth.signature)] {
        let mut value = HeaderValue::from_str(&value).context("auth header")?;
        value.set_sensitive(true);
        headers.insert(name, value);
    }
    let (mut ws, _) = tokio::time::timeout(Duration::from_secs(15), tokio_tungstenite::connect_async_with_config(request, None, true))
        .await
        .context("connect timed out")?
        .map_err(|error| anyhow::anyhow!("connect failed: {error}"))?;
    journal.note("ws_connected", json!({}));

    let mut state = Session {
        config,
        journal,
        stats,
        next_id: 1,
        outbox: Vec::new(),
        pending: HashMap::new(),
        global_sids: HashMap::new(),
        last_seq: HashMap::new(),
        book: MarketSub::default(),
        trade: MarketSub::default(),
        wanted: wanted.borrow_and_update().keys().cloned().collect(),
        lost: None,
        last_book_frame: Instant::now(),
    };
    state.command("subscribe", json!({"channels": ["cfbenchmarks_value"], "index_ids": ["all"]}), Some(Pending::Global("cfbenchmarks_value")));
    state.command("subscribe", json!({"channels": ["market_lifecycle_v2"]}), Some(Pending::Global("market_lifecycle_v2")));
    for channel in ["user_orders", "fill"] {
        state.command("subscribe", json!({"channels": [channel]}), Some(Pending::Global(channel)));
    }
    state.reconcile();

    let connected = Instant::now();
    let mut last_frame = Instant::now();
    let mut last_cf = Instant::now();
    let mut watchdog = tokio::time::interval(Duration::from_secs(1));
    let mut checkpoint = tokio::time::interval_at(tokio::time::Instant::now() + CHECKPOINT_EVERY, CHECKPOINT_EVERY);
    loop {
        for command in std::mem::take(&mut state.outbox) {
            ws.send(Message::Text(command.to_string().into())).await?;
        }
        tokio::select! {
            changed = wanted.changed() => {
                changed.context("discovery stopped")?;
                state.wanted = wanted.borrow_and_update().keys().cloned().collect();
                state.reconcile();
            }
            message = ws.next() => {
                let Some(message) = message else { return Ok("Kalshi closed the connection".into()) };
                let recv_ms = now_ms();
                last_frame = Instant::now();
                match message.context("websocket read")? {
                    Message::Text(text) => {
                        if handle_text(text.as_str(), recv_ms, &mut state, nudges, orders) {
                            last_cf = Instant::now();
                        }
                        if let Some(reason) = state.lost.take() {
                            return Ok(format!("subscription lost: {reason}"));
                        }
                    }
                    Message::Ping(payload) => ws.send(Message::Pong(payload)).await?,
                    Message::Close(frame) => return Ok(format!("Kalshi sent close {frame:?}")),
                    _ => {}
                }
            }
            _ = checkpoint.tick() => {
                journal.note("checkpoint", json!({"markets": state.book.confirmed.len()}));
                state.resnapshot_books();
            }
            _ = watchdog.tick() => {
                if last_frame.elapsed() > FRAME_SILENCE {
                    return Ok(format!("no frames for {} s", FRAME_SILENCE.as_secs()));
                }
                if connected.elapsed() > CF_SILENCE && last_cf.elapsed() > CF_SILENCE {
                    return Ok(format!("no CF print for {} s", CF_SILENCE.as_secs()));
                }
                if !state.book.confirmed.is_empty() && state.last_book_frame.elapsed() > BOOK_SILENCE {
                    state.stats.subscriptions_lost.fetch_add(1, Ordering::Relaxed);
                    return Ok(format!("no book frame for {} s with {} books subscribed", BOOK_SILENCE.as_secs(), state.book.confirmed.len()));
                }
                // A command Kalshi never answered is treated as refused (and retried).
                let stale: Vec<u64> = state.pending.iter().filter(|(_, (_, at))| at.elapsed() > COMMAND_TIMEOUT).map(|(id, _)| *id).collect();
                for id in stale {
                    journal.note("ws_command_timeout", json!({"id": id}));
                    state.settle(id, false, None, &Value::Null);
                }
                state.reconcile();
            }
        }
    }
}

/// Journals and handles one text frame. Returns true for a CF print.
fn handle_text(text: &str, recv_ms: i64, state: &mut Session<'_>, nudges: &mpsc::Sender<String>, orders: &mpsc::Sender<OrderEvent>) -> bool {
    state.stats.frames.fetch_add(1, Ordering::Relaxed);
    let Ok(envelope) = serde_json::from_str::<Value>(text) else {
        state.journal.note("bad_frame", json!({"recv_ms": recv_ms, "text": text.chars().take(500).collect::<String>()}));
        return false;
    };
    let kind = envelope["type"].as_str().unwrap_or_default();
    if matches!(kind, "market_lifecycle_v2" | "event_lifecycle") {
        let msg = &envelope["msg"];
        let ticker = msg["market_ticker"].as_str().or_else(|| msg["event_ticker"].as_str()).unwrap_or_default();
        let Some(series) = state.config.series_of(ticker) else { return false };
        state.journal.frame("kalshi", recv_ms, text);
        if matches!(msg["event_type"].as_str(), Some("created" | "activated")) {
            let _ = nudges.try_send(series.to_owned());
        }
        return false;
    }
    state.journal.frame("kalshi", recv_ms, text);

    // Sequence check over every frame of a market-scoped subscription.
    if let (Some(sid), Some(seq)) = (envelope["sid"].as_u64(), envelope["seq"].as_u64()) {
        let channel = if state.book.sid == Some(sid) {
            Some(Channel::Book)
        } else if state.trade.sid == Some(sid) {
            Some(Channel::Trade)
        } else {
            None
        };
        if let Some(channel) = channel {
            if let Some(previous) = state.last_seq.insert(sid, seq) {
                if seq != previous + 1 {
                    state.journal.note("seq_gap", json!({"sid": sid, "channel": channel.name(), "expected": previous + 1, "got": seq}));
                    match channel {
                        Channel::Book => {
                            state.stats.seq_gaps.fetch_add(1, Ordering::Relaxed);
                            state.resnapshot_books();
                        }
                        Channel::Trade => {
                            state.stats.trade_gaps.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }

    // Kalshi ending one of the market-scoped subscriptions on its own.
    if let Some(sid) = envelope["sid"].as_u64() {
        let channel = if state.book.sid == Some(sid) {
            Some(Channel::Book)
        } else if state.trade.sid == Some(sid) {
            Some(Channel::Trade)
        } else {
            None
        };
        if let Some(channel) = channel {
            if kind == "unsubscribed" || (kind == "error" && envelope["id"].is_null()) {
                state.lose(channel, format!("{kind} on {} sid {sid}: {}", channel.name(), envelope["msg"]));
            }
        }
    }

    let id = envelope["id"].as_u64();
    match kind {
        "subscribed" => {
            if let Some(id) = id {
                let sid = envelope["msg"]["sid"].as_u64();
                state.settle(id, true, sid, &Value::Null);
            }
        }
        "ok" => {
            if let Some(id) = id {
                state.settle(id, true, envelope["sid"].as_u64(), &Value::Null);
            }
        }
        "error" => {
            if let Some(id) = id {
                state.settle(id, false, None, &envelope["msg"]);
            }
        }
        "orderbook_snapshot" | "orderbook_delta" => {
            state.stats.book_frames.fetch_add(1, Ordering::Relaxed);
            state.last_book_frame = Instant::now();
        }
        "trade" => {
            state.stats.trades.fetch_add(1, Ordering::Relaxed);
        }
        "cfbenchmarks_value" => {
            state.stats.cf_prints.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        "user_order" => {
            let msg = &envelope["msg"];
            if let (Some(order_id), Some(ticker), Some(status)) = (msg["order_id"].as_str(), msg["ticker"].as_str(), msg["status"].as_str()) {
                let _ = orders.try_send(OrderEvent { order_id: order_id.to_owned(), ticker: ticker.to_owned(), status: status.to_owned() });
            }
        }
        _ => {}
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        toml::from_str(
            r#"
            rest_base_url = "https://example.invalid"
            ws_url = "wss://example.invalid/trade-api/ws/v2"
            key_id_json = "/nonexistent"
            private_key_pem = "/nonexistent"
            out_dir = "/nonexistent"
            series = ["KXBTC15M", "KXBNB"]
            horizon_minutes = 90
            chunk_size = 100
            active_poll_seconds = 10
            idle_poll_seconds = 60
            rest_spacing_ms = 100
            coinbase_products = []
            kraken_symbols = []
            queue_poll_ms = 0
            "#,
        )
        .unwrap()
    }

    /// A session as it stood on 2026-10-12 22:33 UTC: books on sid 5, trades on sid 6.
    fn with_session(test: impl FnOnce(&mut Session<'_>, &mpsc::Sender<String>, &mpsc::Sender<OrderEvent>)) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!("qhsim-recorder-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        let journal = Journal::start(dir.clone()).unwrap();
        let config = config();
        let stats = WsStats::default();
        let mut state = Session {
            config: &config,
            journal: &journal,
            stats: &stats,
            next_id: 2083,
            outbox: Vec::new(),
            pending: HashMap::new(),
            global_sids: HashMap::new(),
            last_seq: HashMap::new(),
            book: MarketSub { sid: Some(5), confirmed: ["KXBTC15M-26OCT121845-45".to_owned()].into(), ..MarketSub::default() },
            trade: MarketSub { sid: Some(6), confirmed: ["KXBTC15M-26OCT121845-45".to_owned()].into(), ..MarketSub::default() },
            wanted: BTreeSet::new(),
            lost: None,
            last_book_frame: Instant::now(),
        };
        let (nudges, _nudge_rx) = mpsc::channel(8);
        let (orders, _order_rx) = mpsc::channel(8);
        test(&mut state, &nudges, &orders);
        drop(state);
        journal.flush(Duration::from_secs(2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Frames as journaled at 2026-10-12 22:33:20 UTC (raw/recorder/2026-10-12/22.jsonl.zst).
    const OVERFLOW: &str = r#"{"type":"error","sid":5,"seq":115491696,"msg":{"code":25,"msg":"Subscription buffer overflow"},"sending_ts_ms":1791844358818}"#;
    const UNSUBSCRIBED: &str = r#"{"type":"unsubscribed","sid":5,"seq":115491697,"sending_ts_ms":1791844358818}"#;
    const UNKNOWN_SID: &str = r#"{"type":"error","id":2083,"msg":{"code":7,"msg":"Unknown subscription ID"},"sending_ts_ms":1791844362393}"#;
    const DELTA: &str = r#"{"type":"orderbook_delta","sid":5,"seq":115491695,"msg":{"market_ticker":"KXBTC15M-26OCT121845-45","price_dollars":"0.5600","delta_fp":"10.00","side":"yes"}}"#;
    const TRADE_OK: &str = r#"{"type":"ok","id":2084,"sid":6,"seq":3405456,"msg":{"market_tickers":["KXBNB-26OCT1219-B567"]}}"#;

    #[test]
    fn buffer_overflow_and_unsubscribed_end_the_session() {
        with_session(|state, nudges, orders| {
            handle_text(DELTA, 0, state, nudges, orders);
            assert!(state.lost.is_none(), "an ordinary delta is not a loss");
            handle_text(OVERFLOW, 0, state, nudges, orders);
            assert!(state.lost.as_deref().is_some_and(|reason| reason.contains("orderbook_delta") && reason.contains("overflow")), "{:?}", state.lost);
            state.lost = None;
            handle_text(UNSUBSCRIBED, 0, state, nudges, orders);
            assert!(state.lost.as_deref().is_some_and(|reason| reason.contains("unsubscribed")), "{:?}", state.lost);
            assert_eq!(state.stats.subscriptions_lost.load(Ordering::Relaxed), 2);
        });
    }

    #[test]
    fn unknown_sid_on_add_ends_the_session() {
        with_session(|state, nudges, orders| {
            state.pending.insert(2083, (Pending::Add(Channel::Book, vec!["KXBNB-26OCT1308-B572".into()]), Instant::now()));
            state.pending.insert(2084, (Pending::Add(Channel::Trade, vec!["KXBNB-26OCT1219-B567".into()]), Instant::now()));
            handle_text(TRADE_OK, 0, state, nudges, orders);
            assert!(state.lost.is_none(), "a confirmed trade add is not a loss");
            handle_text(UNKNOWN_SID, 0, state, nudges, orders);
            assert!(state.lost.as_deref().is_some_and(|reason| reason.contains("sid unknown")), "{:?}", state.lost);
        });
    }

    #[test]
    fn errors_of_other_subscriptions_are_not_losses() {
        with_session(|state, nudges, orders| {
            // A global channel's sid (e.g. cfbenchmarks_value) and a refused command on it.
            state.global_sids.insert(1, "cfbenchmarks_value");
            handle_text(r#"{"type":"error","sid":1,"msg":{"code":25,"msg":"Subscription buffer overflow"}}"#, 0, state, nudges, orders);
            state.pending.insert(2090, (Pending::Global("fill"), Instant::now()));
            handle_text(r#"{"type":"error","id":2090,"msg":{"code":7,"msg":"Unknown subscription ID"}}"#, 0, state, nudges, orders);
            assert!(state.lost.is_none(), "{:?}", state.lost);
        });
    }
}
