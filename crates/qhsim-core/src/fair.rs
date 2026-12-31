//! Fair value of a CF-settled binary from the index path so far.
//!
//! The settlement value is the mean of the 60 one-second prints in `[T−60 s, T)`. With
//! m prints already in that window (sum S) and n = 60 − m to come, a threshold K' is met
//! iff the remaining prints average at least R = (60·K' − S) / n. The remaining prints are
//! modelled as the latest print x plus a random walk with per-second volatility σ; their
//! mean then has variance σ²·(a + (n+1)(2n+1)/(6n)), where a is the time until the window
//! starts. This is the Harvest bot's lock math (verified live), here
//! used with a Student-t (ν = 3) distribution for P(YES) — fat-tailed, never Gaussian —
//! and extended to "above", "at least" and "between" rules.
//!
//! σ comes from `Volatility`, an EWMA of squared one-second changes (fast and slow
//! half-lives, the larger wins), also as in the bot.

use crate::{
    market::Rule,
    units::{E10, E10_SCALE},
};

/// Student-t CDF with ν = 3 (closed form).
pub fn t3_cdf(t: f64) -> f64 {
    let s = t / 3_f64.sqrt();
    0.5 + (s / (1.0 + s * s) + s.atan()) / std::f64::consts::PI
}

/// Variance factor of the mean of the remaining prints (units of σ²).
pub fn variance_factor(a: f64, n: u32) -> f64 {
    let n = f64::from(n.max(1));
    a.max(0.0) + (n + 1.0) * (2.0 * n + 1.0) / (6.0 * n)
}

/// What is known about a settlement window at some moment.
#[derive(Debug, Clone, Copy)]
pub struct WindowState {
    pub now_ms: i64,
    pub close_ms: i64,
    /// Prints already inside `[T−60 s, T)`: count and sum (index units, f64).
    pub in_window: (u32, f64),
    /// Latest print value.
    pub latest: f64,
    /// σ per √second.
    pub sigma: f64,
    pub decimals: u32,
}

/// P(settlement value ≥ k) where `k` is the effective threshold already adjusted for
/// rounding and strictness.
fn prob_at_least(state: &WindowState, k: f64) -> f64 {
    let (m, sum) = state.in_window;
    let m = m.min(60);
    let n = 60 - m;
    if n == 0 {
        let value = sum / 60.0;
        return if value >= k { 1.0 } else { 0.0 };
    }
    let a = ((state.close_ms - 60_000 - state.now_ms) as f64 / 1000.0).max(0.0);
    let required = (60.0 * k - sum) / f64::from(n);
    let sd = state.sigma * variance_factor(a, n).sqrt();
    if !(sd.is_finite() && sd > 0.0) {
        return if state.latest >= required { 1.0 } else { 0.0 };
    }
    t3_cdf((state.latest - required) / sd)
}

/// P(YES) for a market rule given the window state. Rounding: the settlement value is
/// rounded half-up to `decimals`, so "rounded ≥ K" ⟺ "raw ≥ K − ½·10⁻ᴺ", and
/// "rounded > K" ⟺ "raw ≥ K + ½·10⁻ᴺ" on the decimal grid.
pub fn p_yes(rule: Rule, state: &WindowState) -> f64 {
    let half = 0.5 * 10_f64.powi(-(state.decimals as i32));
    let value = |k: E10| k as f64 / E10_SCALE as f64;
    match rule {
        Rule::AtLeast(k) => prob_at_least(state, value(k) - half),
        Rule::Above(k) => prob_at_least(state, value(k) + half),
        Rule::Below(k) => 1.0 - prob_at_least(state, value(k) - half),
        Rule::AtMost(k) => 1.0 - prob_at_least(state, value(k) + half),
        Rule::Between(a, b) => (prob_at_least(state, value(a) - half) - prob_at_least(state, value(b) + half)).clamp(0.0, 1.0),
    }
}

/// Per-second index volatility: EWMAs of squared one-second changes with a fast and a slow
/// half-life (in prints), bias-corrected; the larger is used (conservative).
#[derive(Debug, Clone)]
pub struct Volatility {
    fast: f64,
    slow: f64,
    prints: u32,
    last: Option<(i64, f64)>,
    fast_half_life: f64,
    slow_half_life: f64,
}

impl Default for Volatility {
    fn default() -> Self {
        Self { fast: 0.0, slow: 0.0, prints: 0, last: None, fast_half_life: 60.0, slow_half_life: 900.0 }
    }
}

impl Volatility {
    pub fn observe(&mut self, at_ms: i64, value: f64) {
        if let Some((previous_at, previous)) = self.last {
            if at_ms <= previous_at {
                return;
            }
            let seconds = ((at_ms - previous_at) as f64 / 1000.0).max(1.0);
            if seconds <= 10.0 {
                let observed = (value - previous).powi(2) / seconds;
                let blend = |var: f64, half_life: f64| var + (1.0 - 0.5_f64.powf(1.0 / half_life)) * (observed - var);
                self.fast = blend(self.fast, self.fast_half_life);
                self.slow = blend(self.slow, self.slow_half_life);
                self.prints = self.prints.saturating_add(1);
            }
        }
        self.last = Some((at_ms, value));
    }

    /// σ per √second once 300 prints have been seen.
    pub fn sigma(&self) -> Option<f64> {
        if self.prints < 300 {
            return None;
        }
        let corrected = |var: f64, half_life: f64| var / (1.0 - 0.5_f64.powf(f64::from(self.prints) / half_life));
        Some(corrected(self.fast, self.fast_half_life).max(corrected(self.slow, self.slow_half_life)).sqrt())
    }

    pub fn latest(&self) -> Option<(i64, f64)> {
        self.last
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::parse_e10;

    fn state(now: i64, m: u32, sum: f64, x: f64) -> WindowState {
        WindowState { now_ms: now, close_ms: 900_000, in_window: (m, sum), latest: x, sigma: 0.05, decimals: 2 }
    }

    #[test]
    fn matches_the_bots_lock_math() {
        // 50 prints at 101 in, 10 to come, K = 100: locked YES.
        let k = parse_e10("100").unwrap();
        assert!(p_yes(Rule::AtLeast(k), &state(890_000, 50, 5050.0, 101.0)) > 0.99999);
        // At the threshold with the whole minute to come: a coin flip.
        let p = p_yes(Rule::AtLeast(k), &state(840_000, 0, 0.0, 99.995));
        assert!((p - 0.5).abs() < 1e-9, "{p}");
        // Before the final minute the extra time widens the distribution.
        let early = p_yes(Rule::AtLeast(k), &state(780_000, 0, 0.0, 100.10));
        let late = p_yes(Rule::AtLeast(k), &state(840_000, 0, 0.0, 100.10));
        assert!(early < late && early > 0.5);
    }

    #[test]
    fn rules_are_consistent() {
        let s = state(840_000, 0, 0.0, 100.0);
        let (a, b) = (parse_e10("99.9").unwrap(), parse_e10("100.1").unwrap());
        let between = p_yes(Rule::Between(a, b), &s);
        let above_a = p_yes(Rule::AtLeast(a), &s);
        let above_b = p_yes(Rule::Above(b), &s);
        assert!((between - (above_a - above_b)).abs() < 1e-12);
        assert!((p_yes(Rule::Below(a), &s) + above_a - 1.0).abs() < 1e-12);
        // Settled arithmetic: all 60 prints in.
        let done = WindowState { now_ms: 900_000, in_window: (60, 6000.0 + 0.6), ..s };
        assert_eq!(p_yes(Rule::Above(parse_e10("100").unwrap()), &done), 1.0);
    }

    #[test]
    fn volatility_warms_up_to_the_plain_average() {
        let mut vol = Volatility::default();
        let mut value = 1000.0;
        vol.observe(0, value);
        for second in 1..=301 {
            value += if second % 2 == 0 { 10.0 } else { -10.0 };
            vol.observe(second * 1000, value);
        }
        let sigma = vol.sigma().unwrap();
        assert!((sigma - 10.0).abs() < 0.2, "{sigma}");
    }
}
