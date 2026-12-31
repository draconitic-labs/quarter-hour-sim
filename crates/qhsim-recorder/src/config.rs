//! Recorder configuration (TOML; unknown keys are rejected so typos are caught).
//! Credentials are read by path; nothing in the config contains a secret.

use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub rest_base_url: String,
    pub ws_url: String,
    /// JSON file holding `{"key_id": …}` of the READ-ONLY market-data key.
    pub key_id_json: PathBuf,
    pub private_key_pem: PathBuf,
    /// Hourly journal files go to `<out_dir>/YYYY-MM-DD/HH.jsonl(.zst)`.
    pub out_dir: PathBuf,
    /// Series recorded (15-minute and hourly crypto families).
    pub series: Vec<String>,
    /// Books and trades are subscribed for markets closing within this many minutes.
    pub horizon_minutes: i64,
    /// Market tickers per book/trade subscription.
    pub chunk_size: usize,
    /// REST market listing cadence for series with markets in the horizon / without.
    pub active_poll_seconds: u64,
    pub idle_poll_seconds: u64,
    /// Minimum spacing between any two REST requests (ms).
    pub rest_spacing_ms: u64,
    pub coinbase_products: Vec<String>,
    pub kraken_symbols: Vec<String>,
    /// Queue-position poll period while the account has resting orders (ms). 0 disables.
    pub queue_poll_ms: u64,
}

impl Config {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|error| anyhow::anyhow!("cannot read config {}: {error}", path.display()))?;
        let mut config: Config = toml::from_str(&text).map_err(|error| anyhow::anyhow!("config {}: {error}", path.display()))?;
        for path in [&mut config.key_id_json, &mut config.private_key_pem, &mut config.out_dir] {
            if let (Ok(rest), Some(home)) = (path.strip_prefix("~"), std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))) {
                *path = PathBuf::from(home).join(rest);
            }
        }
        anyhow::ensure!(config.chunk_size > 0 && config.chunk_size <= 1000, "chunk_size must be 1..=1000");
        anyhow::ensure!(config.horizon_minutes > 0, "horizon_minutes must be positive");
        anyhow::ensure!(config.rest_spacing_ms >= 50, "rest_spacing_ms must be at least 50");
        Ok(config)
    }

    /// The series whose tickers start with `ticker`'s prefix ("KXBTCD-26OCT1019-T…" → "KXBTCD").
    pub fn series_of(&self, ticker: &str) -> Option<&str> {
        let prefix = ticker.split('-').next()?;
        self.series.iter().find(|series| series.as_str() == prefix).map(String::as_str)
    }
}
