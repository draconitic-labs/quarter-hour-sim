//! Turn detector 5: multiscale persistence engine.
//!
//! Variance ratios of the standardised path at scales 2…128 prints (each print is one
//! unit of variance time) with exponential forgetting; the local persistence spectrum
//! H_k; each scale votes with its last move (persistent) or against it
//! (anti-persistent), weighted by its departure from unity and its significance.

use std::collections::{HashMap, VecDeque};

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

const SCALES: [usize; 7] = [2, 4, 8, 16, 32, 64, 128];

#[derive(Clone)]
struct MState {
    y: f64,
    hist: VecDeque<f64>,
    var_k: [f64; 7],
    var_1: f64,
    last_r: [f64; 7],
    side: i64,
    attempt: bool,
    prints: u64,
}

impl Default for MState {
    fn default() -> Self {
        Self { y: 0.0, hist: VecDeque::new(), var_k: [1.0; 7], var_1: 1.0, last_r: [0.0; 7], side: 0, attempt: false, prints: 0 }
    }
}

pub struct Eng5 {
    cost_flip: f64,
    sig_z: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    significant_prints: u64,
    prints: u64,
}

fn phi(x: f64) -> f64 {
    // Standard normal CDF via erf approximation (Abramowitz–Stegun 7.1.26).
    let t = 1.0 / (1.0 + 0.3275911 * x.abs() / std::f64::consts::SQRT_2);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x / 2.0).exp();
    if x >= 0.0 { 0.5 + 0.5 * y } else { 0.5 - 0.5 * y }
}

impl Eng5 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self { cost_flip: params.f64("cost_flip", 0.005)?, sig_z: params.f64("sig_z", 2.0)?, states: HashMap::new(), flips: 0, significant_prints: 0, prints: 0 })
    }
}

impl Engine for Eng5 {
    fn name(&self) -> &'static str {
        "eng5-persistence"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, u: f64) {
        let st = self.states.entry(market).or_default();
        if view.sigma.is_none() {
            return;
        }
        st.prints += 1;
        st.y += u;
        st.hist.push_back(st.y);
        while st.hist.len() > 130 {
            st.hist.pop_front();
        }
        let n = st.hist.len();
        st.var_1 = 0.9 * st.var_1 + 0.1 * u * u;
        for (i, &k) in SCALES.iter().enumerate() {
            if n > k {
                let r = st.hist[n - 1] - st.hist[n - 1 - k];
                st.last_r[i] = r;
                let alpha = 1.0 - 0.5_f64.powf(1.0 / (4.0 * k as f64));
                st.var_k[i] = (1.0 - alpha) * st.var_k[i] + alpha * r * r;
            }
        }
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let cost = self.cost_flip;
        let sig_z = self.sig_z;
        let st = self.states.entry(market).or_default();
        if view.sigma.is_none() || st.prints < 16 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        self.prints += 1;
        let mut votes = 0.0;
        let mut weight = 0.0;
        let mut max_z: f64 = 0.0;
        let mut leg_scale_persist = 0.0; // weight of persistent long scales (≥ 32)
        let mut short_anti = 0.0;
        let mut ratios = [1.0; 7];
        for (i, &k) in SCALES.iter().enumerate() {
            if st.prints as usize <= k {
                continue;
            }
            let vr = st.var_k[i] / (k as f64 * st.var_1.max(1e-9));
            ratios[i] = vr;
            let n_eff = 5.8 * k as f64;
            let var_vr = 2.0 * (2.0 * k as f64 - 1.0) * (k as f64 - 1.0) / (3.0 * k as f64 * n_eff);
            let z = (vr - 1.0) / var_vr.sqrt().max(1e-9);
            max_z = max_z.max(z.abs());
            let sign_r = if st.last_r[i] > 0.0 { 1.0 } else if st.last_r[i] < 0.0 { -1.0 } else { 0.0 };
            let s_k = sign_r * (vr - 1.0).signum();
            let w_k = (vr - 1.0).abs() * phi(z.abs());
            let e_abs = (2.0 / std::f64::consts::PI).sqrt() * st.var_k[i].sqrt();
            votes += w_k * s_k * e_abs;
            weight += w_k;
            if k >= 32 && vr > 1.0 {
                leg_scale_persist += w_k;
            }
            if k <= 8 && vr < 1.0 {
                short_anti += w_k;
            }
        }
        if weight <= 0.0 {
            return Decision { signal: st.side as f64 * 0.02, safety: 1.0, state: StateWord::Pause };
        }
        let f = votes / weight; // z-units of expected move at the voting scales
        let significant = max_z > sig_z;
        if significant {
            self.significant_prints += 1;
        }
        let f_cost = cost / view.gamma.max(1e-6); // z-units needed to pay a flip
        let conviction = (f.abs() / f_cost.max(1e-6)).min(1.0);
        let sign = if f > 0.0 { 1 } else if f < 0.0 { -1 } else { 0 };
        let word;
        let mut flipped = false;
        if !significant || sign == 0 {
            word = StateWord::Pause;
        } else if st.side == 0 {
            st.side = sign;
            word = StateWord::Onset;
        } else if sign != st.side {
            if conviction >= 0.5 {
                st.side = sign;
                flipped = true;
                st.attempt = false;
                word = StateWord::ConfirmedReversal;
            } else {
                st.attempt = true;
                word = StateWord::ReversalAttempt;
            }
        } else if st.attempt {
            st.attempt = false;
            word = StateWord::ResumedContinuation;
        } else if short_anti > leg_scale_persist && leg_scale_persist > 0.0 {
            word = StateWord::Slowing;
        } else if short_anti > 0.0 && leg_scale_persist == 0.0 {
            word = StateWord::Exhaustion;
        } else {
            word = StateWord::Continuation;
        }
        if flipped {
            self.flips += 1;
        }
        let safety = (1.0 - leg_scale_persist / weight).clamp(0.05, 1.0);
        let _ = ratios;
        Decision { signal: st.side as f64 * conviction.max(if st.side != 0 { 0.02 } else { 0.0 }), safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({"flips": self.flips, "significant_share": if self.prints > 0 { self.significant_prints as f64 / self.prints as f64 } else { 0.0 }})
    }
}
