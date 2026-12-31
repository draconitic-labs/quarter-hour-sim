//! Latency: four separate delays, as the research recommends (ABIDES, HftBacktest) —
//! a single number cannot reproduce races.
//!
//! - **feed**: exchange event → the strategy sees it. Recorded datasets with faithful
//!   receive times use the recorded arrival (this machine's real feed, spikes included);
//!   otherwise one delay is drawn per simulated second from the measured per-second
//!   medians — delays move together over seconds, and independent per-message draws on
//!   an in-order stream would let one outlier hold up everything behind it. Delivery
//!   stays in order (one TCP stream).
//! - **entry**: the strategy decides → the exchange accepts the order (or cancel); drawn
//!   per order from the bot's measured REST orders (tight: 9–15 ms).
//! - **response**: the exchange acts → the strategy hears about it. Order updates travel
//!   on the same websocket as market data, so they take its current delay: the last
//!   observed recorded lag when there is one, else the same per-second draw.
//! - **compute**: the strategy's own decision time, added before entry.
//!
//! Samples come from `<store>/calib/latency.json` (`qhsim calibrate latency`, measured
//! from the bot's real orders and the recorded feed); a profile can scale them (e.g. a
//! VPS beside the exchange) or replace them with fixed values.

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use super::types::Us;

/// Measured delay samples, microseconds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LatencySamples {
    pub entry_us: Vec<Us>,
    pub response_us: Vec<Us>,
    pub feed_us: Vec<Us>,
    /// What they were measured from.
    pub provenance: String,
}

impl LatencySamples {
    pub fn load(path: &std::path::Path) -> anyhow::Result<Self> {
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }

    /// Fallback when no calibration exists: the medians measured on 2026-10-10 from the
    /// bot's 70 orders (entry 12 ms, response 12 ms) and a 10 ms feed.
    pub fn fallback() -> Self {
        Self { entry_us: vec![12_000], response_us: vec![12_000], feed_us: vec![10_000], provenance: "fallback medians".into() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LatencyProfile {
    /// Recorded feed arrival where faithful; entry/response drawn from measured samples.
    Home,
    /// Every delay multiplied by `factor` (e.g. 0.1 ≈ a VPS near the exchange).
    Scaled(f64),
    /// Fixed delays in microseconds (feed, entry, response); the feed ignores recordings.
    Fixed { feed_us: Us, entry_us: Us, response_us: Us },
}

impl LatencyProfile {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "home" | "recorded" => Some(LatencyProfile::Home),
            "vps" => Some(LatencyProfile::Scaled(0.1)),
            _ => {
                if let Some(factor) = text.strip_prefix("x").and_then(|f| f.parse::<f64>().ok()) {
                    return Some(LatencyProfile::Scaled(factor));
                }
                let parts: Vec<f64> = text.strip_prefix("fixed:")?.split(',').filter_map(|p| p.parse().ok()).collect();
                (parts.len() == 3).then(|| LatencyProfile::Fixed { feed_us: (parts[0] * 1000.0) as Us, entry_us: (parts[1] * 1000.0) as Us, response_us: (parts[2] * 1000.0) as Us })
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            LatencyProfile::Home => "home".into(),
            LatencyProfile::Scaled(factor) => format!("x{factor}"),
            LatencyProfile::Fixed { feed_us, entry_us, response_us } => format!("fixed:{},{},{}", *feed_us as f64 / 1000.0, *entry_us as f64 / 1000.0, *response_us as f64 / 1000.0),
        }
    }
}

pub struct Latency {
    pub profile: LatencyProfile,
    samples: LatencySamples,
    seed: u64,
    /// The feed's most recently observed recorded lag (µs), when recordings are faithful.
    observed_lag: Option<Us>,
    /// Entry delays: their own random stream, so other draws never shift them (the feed
    /// and response regimes are counter-based: a pure function of seed and second).
    entry_rng: ChaCha8Rng,
    /// Strategy compute delay added before entry (µs).
    pub compute_us: Us,
}

fn stream(seed: u64, id: u64) -> ChaCha8Rng {
    use rand::SeedableRng;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(id);
    rng
}

impl Latency {
    pub fn new(profile: LatencyProfile, samples: LatencySamples, seed: u64, compute_us: Us) -> Self {
        Self { profile, samples, seed, observed_lag: None, entry_rng: stream(seed, 11), compute_us }
    }

    fn draw(rng: &mut ChaCha8Rng, samples: &[Us]) -> Us {
        if samples.is_empty() {
            return 0;
        }
        samples[rng.gen_range(0..samples.len())]
    }

    fn scale(&self, value: Us) -> Us {
        match self.profile {
            LatencyProfile::Scaled(factor) => (value as f64 * factor).round() as Us,
            _ => value,
        }
    }

    pub fn entry(&mut self) -> Us {
        match self.profile {
            LatencyProfile::Fixed { entry_us, .. } => entry_us,
            _ => {
                let value = Self::draw(&mut self.entry_rng, &self.samples.entry_us);
                self.scale(value)
            }
        }
    }

    /// The feed delay in force during simulated second `second` (deterministic per seed).
    fn regime(&self, second: i64) -> Us {
        let samples = &self.samples.feed_us;
        if samples.is_empty() {
            return 0;
        }
        // A counter-based draw: the same second always gets the same delay.
        let mut x = (second as u64) ^ self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^= x >> 33;
        samples[(x % samples.len() as u64) as usize]
    }

    /// When an exchange message created at `exchange_us` reaches the strategy.
    pub fn response(&mut self, exchange_us: Us) -> Us {
        match self.profile {
            LatencyProfile::Fixed { response_us, .. } => exchange_us + response_us,
            LatencyProfile::Home if self.observed_lag.is_some() => exchange_us + self.observed_lag.unwrap_or(0),
            LatencyProfile::Scaled(factor) if self.observed_lag.is_some() => exchange_us + (self.observed_lag.unwrap_or(0) as f64 * factor).round() as Us,
            _ => {
                let value = self.regime(exchange_us.div_euclid(1_000_000));
                exchange_us + self.scale(value)
            }
        }
    }

    /// Delivery time of a market event. `recorded` is the faithful local arrival, if any.
    pub fn feed(&mut self, exchange_us: Us, recorded: Option<Us>) -> Us {
        if let Some(arrival) = recorded {
            self.observed_lag = Some((arrival - exchange_us).max(0));
        }
        match (&self.profile, recorded) {
            (LatencyProfile::Home, Some(arrival)) => arrival.max(exchange_us),
            (LatencyProfile::Fixed { feed_us, .. }, _) => exchange_us + feed_us,
            (LatencyProfile::Scaled(factor), Some(arrival)) => exchange_us + ((arrival - exchange_us).max(0) as f64 * factor).round() as Us,
            _ => {
                let value = self.regime(exchange_us.div_euclid(1_000_000));
                exchange_us + self.scale(value)
            }
        }
    }

    pub fn provenance(&self) -> &str {
        &self.samples.provenance
    }
}
