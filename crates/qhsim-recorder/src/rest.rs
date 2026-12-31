//! One paced REST client shared by discovery and the queue poller. GET only: the
//! recorder never sends anything that changes the account.

use std::{sync::Arc, time::Duration};

use tokio::{sync::Mutex, time::Instant};

use crate::{auth::Signer, util::now_ms};

pub struct Rest {
    client: reqwest::Client,
    base: String,
    /// Path prefix the signature covers ("/trade-api/v2").
    sign_prefix: String,
    signer: Arc<Signer>,
    spacing: Duration,
    /// Earliest instant the next request may start (pacing and 429 back-off).
    next_at: Mutex<Instant>,
    backoff: Mutex<Duration>,
}

pub struct Reply {
    pub status: u16,
    pub body: String,
    /// When the request was sent and when the reply arrived (Unix ms).
    pub sent_ms: i64,
    pub recv_ms: i64,
}

impl Rest {
    pub fn new(base: &str, signer: Arc<Signer>, spacing: Duration) -> anyhow::Result<Self> {
        let base = base.trim_end_matches('/').to_owned();
        let sign_prefix = reqwest::Url::parse(&base)?.path().trim_end_matches('/').to_owned();
        let client = reqwest::Client::builder().timeout(Duration::from_secs(15)).user_agent("qhsim-recorder/0.1 (read-only)").build()?;
        Ok(Self { client, base, sign_prefix, signer, spacing, next_at: Mutex::new(Instant::now()), backoff: Mutex::new(Duration::ZERO) })
    }

    /// GET `path_and_query` (relative to the base, e.g. "/markets?series_ticker=KXBTCD").
    /// `signed` adds the key headers (portfolio endpoints need them).
    pub async fn get(&self, path_and_query: &str, signed: bool) -> anyhow::Result<Reply> {
        {
            let mut next_at = self.next_at.lock().await;
            let now = Instant::now();
            if *next_at > now {
                tokio::time::sleep_until(*next_at).await;
            }
            *next_at = Instant::now() + self.spacing;
        }
        let url = format!("{}{path_and_query}", self.base);
        let mut request = self.client.get(&url);
        if signed {
            let timestamp = now_ms().to_string();
            let path = format!("{}{}", self.sign_prefix, path_and_query);
            let auth = self.signer.sign(&timestamp, "GET", &path);
            request = request
                .header("KALSHI-ACCESS-KEY", auth.key_id)
                .header("KALSHI-ACCESS-TIMESTAMP", auth.timestamp_ms)
                .header("KALSHI-ACCESS-SIGNATURE", auth.signature);
        }
        let sent_ms = now_ms();
        let response = request.send().await?;
        let status = response.status().as_u16();
        let body = response.text().await?;
        let recv_ms = now_ms();
        let mut backoff = self.backoff.lock().await;
        if status == 429 {
            // Exponential back-off shared by every caller (Kalshi sends no Retry-After).
            // Capped at 20 s: discovery must keep the wanted set moving (markets open on
            // a schedule whether or not the API is slow).
            *backoff = (*backoff * 2).clamp(Duration::from_secs(2), Duration::from_secs(20));
            *self.next_at.lock().await = Instant::now() + *backoff;
        } else {
            *backoff = Duration::ZERO;
        }
        Ok(Reply { status, body, sent_ms, recv_ms })
    }
}
