//! Turn detector 1: sequential Bayesian turn detector.
//!
//! A two-state hidden drift sign with hazard h, a mixture over drift magnitudes δ ∈ G,
//! the Shiryaev forward filter per δ, Bayesian model averaging over δ, and a flip rule on
//! the posterior odds with a threshold computed from the flip cost, the believed drift,
//! the contract's sensitivity and the mean leg length.

use std::collections::HashMap;

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

#[derive(Clone)]
struct MState {
    /// Posterior P(drift sign = +1) per δ.
    pi: Vec<f64>,
    /// Model weights over δ (sum to 1).
    omega: Vec<f64>,
    side: i64,
    last_flip_ms: i64,
    prints: u64,
    prev_state: StateWord,
    attempt: bool,
}

pub struct Eng1 {
    grid: Vec<f64>,
    hazard: f64,
    hazard_floor: f64,
    hazard_ceil: f64,
    cost_flip: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    attempts: u64,
    /// Exponential average of the leg length (ms) between the engine's own confirmed reversals
    /// (smoke fix: measured between posterior sign wobbles it collapsed to 8 s).
    leg_ms: f64,
}

impl Eng1 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let grid: Vec<f64> = params.strings("grid", &["0.05", "0.1", "0.2", "0.4"])?.iter().map(|g| g.parse::<f64>().unwrap_or(0.1)).collect();
        Ok(Self {
            grid,
            hazard: 1.0 / params.f64("leg_s", 180.0)?,
            hazard_floor: 1.0 / 600.0,
            hazard_ceil: 1.0 / 20.0,
            cost_flip: params.f64("cost_flip", 0.005)?,
            states: HashMap::new(),
            flips: 0,
            attempts: 0,
            leg_ms: params.f64("leg_s", 180.0)? * 1000.0,
        })
    }

    fn state(&mut self, market: MarketId) -> &mut MState {
        let n = self.grid.len();
        self.states.entry(market).or_insert_with(|| MState { pi: vec![0.5; n], omega: vec![1.0 / n as f64; n], side: 0, last_flip_ms: 0, prints: 0, prev_state: StateWord::Unknown, attempt: false })
    }
}

impl Engine for Eng1 {
    fn name(&self) -> &'static str {
        "eng1-sequential-bayesian"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, u: f64) {
        let h = self.hazard;
        let grid = self.grid.clone();
        let st = self.state(market);
        st.prints += 1;
        if view.sigma.is_none() {
            return;
        }
        let mut marginal = vec![0.0; grid.len()];
        for (k, &delta) in grid.iter().enumerate() {
            let prior = st.pi[k] * (1.0 - h) + (1.0 - st.pi[k]) * h;
            let lp = (delta * u - delta * delta / 2.0).exp();
            let lm = (-delta * u - delta * delta / 2.0).exp();
            let num = prior * lp;
            let den = num + (1.0 - prior) * lm;
            st.pi[k] = if den > 0.0 { num / den } else { 0.5 };
            marginal[k] = den; // the predictive density ratio of u under this δ-model (common factor dropped)
        }
        // Bayesian model average over δ, with a mild forgetting toward uniform.
        let mut total = 0.0;
        for k in 0..grid.len() {
            st.omega[k] = (0.98 * st.omega[k] + 0.02 / grid.len() as f64) * marginal[k];
            total += st.omega[k];
        }
        if total > 0.0 {
            for w in &mut st.omega {
                *w /= total;
            }
        }
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let grid = self.grid.clone();
        let cost = self.cost_flip;
        let leg_s = self.leg_ms / 1000.0;
        let hazard = self.hazard;
        let st = self.state(market);
        let (Some(sigma), Some(_)) = (view.sigma, view.z) else {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        };
        let pi_bar: f64 = st.pi.iter().zip(&st.omega).map(|(p, w)| p * w).sum();
        let delta_bar: f64 = grid.iter().zip(&st.omega).map(|(d, w)| d * w).sum();
        let delta_max = grid.iter().cloned().fold(0.0, f64::max);
        // Threshold on the odds against the held side: cost over the gain missed per leg.
        // The gain per second of a true drift in probability units: δ̄·σ (index units/s) × γ/(σ√τ) … the
        // view's gamma is per unit of z, and one second of drift moves z by δ̄/√τ.
        let gain_per_s = delta_bar * view.gamma / view.tau_s.max(1.0).sqrt();
        let a_t = if gain_per_s > 0.0 { (cost / (gain_per_s * leg_s.min(view.tau_s.max(1.0)))).max(1.0) } else { f64::INFINITY };
        let odds_up = pi_bar / (1.0 - pi_bar).max(1e-9);
        let odds_down = (1.0 - pi_bar) / pi_bar.max(1e-9);
        let _ = sigma;
        let _ = hazard;
        // Side logic.
        let word;
        let mut flipped = false;
        let mut new_attempt = false;
        if st.side == 0 {
            if odds_up >= a_t {
                st.side = 1;
                flipped = true;
            } else if odds_down >= a_t {
                st.side = -1;
                flipped = true;
            }
            if flipped {
                word = StateWord::Onset;
            } else {
                word = StateWord::Pause;
            }
        } else {
            let against = if st.side == 1 { odds_down } else { odds_up };
            let on_side = if st.side == 1 { pi_bar > 0.5 } else { pi_bar < 0.5 };
            if against >= a_t {
                st.side = -st.side;
                flipped = true;
                word = StateWord::ConfirmedReversal;
                st.attempt = false;
            } else if !on_side {
                word = StateWord::ReversalAttempt;
                if !st.attempt {
                    st.attempt = true;
                    new_attempt = true;
                }
            } else if st.attempt {
                word = StateWord::ResumedContinuation;
                st.attempt = false;
            } else {
                let small = st.omega[0] > 0.6; // weight on the smallest δ
                let strength = (2.0 * pi_bar - 1.0).abs();
                word = if small && strength < 0.4 {
                    StateWord::Exhaustion
                } else if small {
                    StateWord::Slowing
                } else if strength < 0.1 {
                    StateWord::Pause
                } else {
                    StateWord::Continuation
                };
            }
        }
        let mut leg_update = None;
        if flipped {
            if st.last_flip_ms > 0 && word == StateWord::ConfirmedReversal {
                let leg = (view.now_ms - st.last_flip_ms) as f64;
                if leg > 0.0 {
                    leg_update = Some(leg);
                }
            }
            st.last_flip_ms = view.now_ms;
        }
        st.prev_state = word;
        let side = st.side;
        let conviction = (2.0 * pi_bar - 1.0).abs();
        let safety = (delta_bar / delta_max).clamp(0.05, 1.0);
        if flipped {
            self.flips += 1;
        }
        if let Some(leg) = leg_update {
            // Hazard from the empirical leg length between confirmed reversals.
            self.leg_ms = 0.9 * self.leg_ms + 0.1 * leg;
            self.hazard = (1000.0 / self.leg_ms).clamp(self.hazard_floor, self.hazard_ceil);
        }
        if new_attempt {
            self.attempts += 1;
        }
        Decision { signal: side as f64 * conviction, safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({"flips": self.flips, "attempts": self.attempts, "hazard_per_s": self.hazard, "leg_s": self.leg_ms / 1000.0})
    }
}
