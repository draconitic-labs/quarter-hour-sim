//! Turn detector 6: excursion engine.
//!
//! The path relative to a level is a sequence of excursions. For a driftless walk the
//! probability of a new excursion maximum before a return to the level is the retrace
//! ratio a/M (gambler's ruin); with a learned drift μ it tilts to the exponential form.
//! Hold the excursion's side while the expected harvest of holding beats flipping; flip
//! when the retrace is deep. Child excursions (from the parent's extremum) are the turn
//! trades; the parent's remaining probability sizes them.

use std::collections::HashMap;

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

#[derive(Clone, Default)]
struct MState {
    /// Parent excursion: sign, start ms, running max height, last record ms, height now.
    sign: i64,
    start_ms: i64,
    max_h: f64,
    last_record_ms: i64,
    height: f64,
    /// Drift estimate within the excursion (z-units per second), shrunk toward 0.
    drift_sum: f64,
    drift_n: f64,
    last_z: Option<f64>,
    side: i64,
    attempt: bool,
    /// Typical record waiting time (ms), exponential average.
    rec_wait_ms: f64,
}

pub struct Eng6 {
    cost_flip: f64,
    noise_mult: f64,
    shrink_n: f64,
    n_ref_s: f64,
    use_level_strike: bool,
    states: HashMap<MarketId, MState>,
    flips: u64,
    crossings: u64,
}

impl Eng6 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            cost_flip: params.f64("cost_flip", 0.005)?,
            noise_mult: params.f64("noise_mult", 1.0)?,
            shrink_n: params.f64("shrink_n", 60.0)?,
            n_ref_s: params.f64("n_ref_s", 120.0)?,
            use_level_strike: params.bool("level_strike", true)?,
            states: HashMap::new(),
            flips: 0,
            crossings: 0,
        })
    }
}

impl Engine for Eng6 {
    fn name(&self) -> &'static str {
        "eng6-excursion"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, _u: f64) {
        let Some(z) = view.z else { return };
        let _ = self.use_level_strike;
        let st = self.states.entry(market).or_default();
        let now = view.now_ms;
        // Level: the strike (z = 0). The excursion sign is the sign of z.
        let sign = if z > 0.0 { 1 } else if z < 0.0 { -1 } else { st.sign };
        if st.sign == 0 || sign != st.sign {
            // A crossing: a new parent excursion.
            if st.sign != 0 {
                self.crossings += 1;
            }
            st.sign = sign;
            st.start_ms = now;
            st.max_h = z.abs().max(1e-6);
            st.last_record_ms = now;
            st.drift_sum = 0.0;
            st.drift_n = 0.0;
            st.attempt = false;
        }
        st.height = (z * sign as f64).max(0.0);
        if st.height > st.max_h {
            let wait = (now - st.last_record_ms) as f64;
            st.rec_wait_ms = if st.rec_wait_ms > 0.0 { 0.9 * st.rec_wait_ms + 0.1 * wait } else { wait.max(1000.0) };
            st.max_h = st.height;
            st.last_record_ms = now;
        }
        if let Some(last) = st.last_z {
            st.drift_sum += (z - last) * sign as f64;
            st.drift_n += 1.0;
        }
        st.last_z = Some(z);
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let cost = self.cost_flip;
        let shrink = self.shrink_n;
        let n_ref = self.n_ref_s;
        let noise_mult = self.noise_mult;
        let st = self.states.entry(market).or_default();
        if view.z.is_none() || st.sign == 0 || st.max_h <= 0.0 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        let a = st.height;
        let m = st.max_h;
        let age_s = ((view.now_ms - st.start_ms) as f64 / 1000.0).max(1.0);
        // Drift per second (z-units), shrunk toward zero with prior weight `shrink` seconds.
        let mu = st.drift_sum / (st.drift_n + shrink);
        // Continuation probability: new maximum before a return to the level.
        let p_cont = if mu.abs() < 1e-6 {
            (a / m).clamp(0.0, 1.0)
        } else {
            // Unit-variance walk in z per second: the tilt uses 2μ/σ² with σ = 1 per √s.
            let k = 2.0 * mu;
            let num = 1.0 - (-k * a).exp();
            let den = 1.0 - (-k * m).exp();
            if den.abs() < 1e-9 { (a / m).clamp(0.0, 1.0) } else { (num / den).clamp(0.0, 1.0) }
        };
        // Flip threshold: hold while E[hold] ≥ E[flip]: p ≥ ½ + cost/(2γM).
        let gamma = view.gamma.max(1e-6);
        let threshold = (0.5 + cost / (2.0 * gamma * m.max(0.05))).min(0.95);
        let retrace = 1.0 - a / m;
        let noise = noise_mult * (age_s.min(60.0)).sqrt() * 0.1; // child onset scale in z-units (≈ σ√n scaled to z)
        let since_record_s = (view.now_ms - st.last_record_ms) as f64 / 1000.0;
        let paused = st.rec_wait_ms > 0.0 && since_record_s * 1000.0 > 2.0 * st.rec_wait_ms && retrace < 0.1;
        let word;
        let parent_side = st.sign;
        let mut side = st.side;
        let mut flipped = false;
        if p_cont >= threshold {
            // Hold or (re)enter the parent side.
            if side != parent_side {
                side = parent_side;
                flipped = st.side != 0;
                word = if st.side == 0 { StateWord::Onset } else { StateWord::ResumedContinuation };
            } else if since_record_s < 2.0 {
                word = StateWord::Continuation;
            } else if paused {
                word = StateWord::Pause;
            } else if retrace > noise {
                word = StateWord::ReversalAttempt;
                st.attempt = true;
            } else if st.attempt {
                word = StateWord::FalsePause;
                st.attempt = false;
            } else {
                word = StateWord::Slowing;
            }
        } else {
            // Deep retrace: the child side.
            if side != -parent_side {
                side = -parent_side;
                flipped = st.side != 0;
                word = StateWord::ConfirmedReversal;
            } else {
                word = StateWord::Exhaustion;
            }
        }
        if flipped {
            self.flips += 1;
        }
        st.side = side;
        let conviction = (2.0 * p_cont - 1.0).abs().max(0.1);
        // Lindy factor for parent trades; the parent's weakness sizes child trades.
        let safety = if side == parent_side { (age_s / n_ref).clamp(0.2, 1.0) } else { (1.0 - p_cont).clamp(0.05, 1.0) };
        if word == StateWord::Pause {
            // No new size during a pause: keep the side, low conviction.
            return Decision { signal: side as f64 * 0.04, safety, state: word };
        }
        Decision { signal: side as f64 * conviction, safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({"flips": self.flips, "crossings": self.crossings})
    }
}
