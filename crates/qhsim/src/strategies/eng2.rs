//! Turn detector 2: inertial Langevin engine.
//!
//! The path y (the cumulative standardised increments, a unit-variance walk per print)
//! is a particle in a noisy, dissipative medium: ẏ = v, v̇ = −γ v − κ (y − ȳ) + ξ. A
//! one-sided regularised quadratic fit gives the jet (y, v, a); recursive least squares
//! identifies γ and κ; the temperature is the long-run mean of v² (equipartition — the
//! fluctuation–dissipation form resid_var / 2γ was unusable because γ is poorly identified;
//! smoke). Kinetic energy above the thermal level with aligned drive is a leg; velocity through zero with the restoring
//! force behind it is a turn; a pause is a particle at rest in a well that has moved with it.

use std::collections::{HashMap, VecDeque};

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

#[derive(Clone)]
struct MState {
    y: f64,
    hist: VecDeque<(f64, f64)>, // (t seconds, y)
    v: f64,
    a: f64,
    well: f64,
    // RLS for a = −γ v − κ (y − well): parameters θ = (γ, κ), covariance P (2×2).
    theta: [f64; 2],
    p: [[f64; 2]; 2],
    resid_var: f64,
    /// Long-run mean of v² (the temperature, by equipartition).
    v2_ew: f64,
    amp: f64,
    side: i64,
    p_cont_old: f64,
    attempt: bool,
    prints: u64,
}

impl Default for MState {
    fn default() -> Self {
        Self { y: 0.0, hist: VecDeque::new(), v: 0.0, a: 0.0, well: 0.0, theta: [0.05, 0.01], p: [[1.0, 0.0], [0.0, 1.0]], resid_var: 1.0, v2_ew: 1.0, amp: 1.0, side: 0, p_cont_old: 0.0, attempt: false, prints: 0 }
    }
}

pub struct Eng2 {
    w_min: usize,
    w_max: usize,
    well_s: f64,
    forget: f64,
    tikhonov: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    r2_sum: f64,
    r2_n: f64,
}

impl Eng2 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            w_min: params.i64("w_min", 5)? as usize,
            w_max: params.i64("w_max", 60)? as usize,
            well_s: params.f64("well_s", 120.0)?,
            forget: params.f64("forget", 0.99)?,
            tikhonov: params.f64("tikhonov", 0.5)?,
            states: HashMap::new(),
            flips: 0,
            r2_sum: 0.0,
            r2_n: 0.0,
        })
    }

    /// One-sided quadratic fit over the last W samples, regularised toward (v_prev, a_prev).
    fn jet(hist: &VecDeque<(f64, f64)>, w: usize, v_prev: f64, a_prev: f64, lambda: f64) -> Option<(f64, f64)> {
        let n = hist.len();
        if n < 3 {
            return None;
        }
        let w = w.min(n);
        let t_end = hist[n - 1].0;
        // Normal equations for y = c0 + c1 s + c2 s² with s = t − t_end (s ≤ 0).
        let mut ata = [[0.0; 3]; 3];
        let mut atb = [0.0; 3];
        for i in n - w..n {
            let (t, y) = hist[i];
            let s = t - t_end;
            let row = [1.0, s, s * s];
            for r in 0..3 {
                for c in 0..3 {
                    ata[r][c] += row[r] * row[c];
                }
                atb[r] += row[r] * y;
            }
        }
        // Tikhonov pseudo-observations on c1 ≈ v_prev and 2 c2 ≈ a_prev.
        ata[1][1] += lambda;
        atb[1] += lambda * v_prev;
        ata[2][2] += lambda * 4.0;
        atb[2] += lambda * 2.0 * a_prev;
        // Solve 3×3 by Cramer's rule.
        let det = |m: &[[f64; 3]; 3]| m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let d = det(&ata);
        if d.abs() < 1e-12 {
            return None;
        }
        let mut m1 = ata;
        for r in 0..3 {
            m1[r][1] = atb[r];
        }
        let mut m2 = ata;
        for r in 0..3 {
            m2[r][2] = atb[r];
        }
        let c1 = det(&m1) / d;
        let c2 = det(&m2) / d;
        Some((c1, 2.0 * c2))
    }
}

impl Engine for Eng2 {
    fn name(&self) -> &'static str {
        "eng2-langevin"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, u: f64) {
        let (w_min, w_max, well_s, forget, tikhonov) = (self.w_min, self.w_max, self.well_s, self.forget, self.tikhonov);
        let st = self.states.entry(market).or_default();
        st.prints += 1;
        if view.sigma.is_none() {
            return;
        }
        let t = view.now_ms as f64 / 1000.0;
        st.y += u;
        st.hist.push_back((t, st.y));
        while st.hist.len() > w_max + 2 {
            st.hist.pop_front();
        }
        // Window: the number of prints over which the walk moves one typical amplitude.
        let w = ((st.amp * st.amp).round() as usize).clamp(w_min, w_max);
        if let Some((v, a)) = Self::jet(&st.hist, w, st.v, st.a, tikhonov) {
            // RLS update of (γ, κ) from a = −γ v − κ (y − well).
            let x = [-st.v, -(st.y - st.well)];
            let pred = st.theta[0] * x[0] + st.theta[1] * x[1];
            let err = a - pred;
            let px = [st.p[0][0] * x[0] + st.p[0][1] * x[1], st.p[1][0] * x[0] + st.p[1][1] * x[1]];
            let denom = forget + x[0] * px[0] + x[1] * px[1];
            if denom.abs() > 1e-12 {
                let k = [px[0] / denom, px[1] / denom];
                st.theta[0] += k[0] * err;
                st.theta[1] += k[1] * err;
                let mut np = st.p;
                for r in 0..2 {
                    for c in 0..2 {
                        np[r][c] = (st.p[r][c] - k[r] * (x[0] * st.p[0][c] + x[1] * st.p[1][c])) / forget;
                    }
                }
                st.p = np;
            }
            st.resid_var = 0.98 * st.resid_var + 0.02 * err * err;
            // Running R² proxy for the falsification test.
            let tot = a * a;
            if tot > 1e-9 {
                self.r2_sum += 1.0 - (err * err / tot).min(1.0);
                self.r2_n += 1.0;
            }
            st.v = v;
            st.a = a;
            let alpha_t = (1.0 / well_s).min(1.0);
            st.v2_ew += alpha_t * (v * v - st.v2_ew);
        }
        // The moving well and the typical amplitude.
        let alpha = (1.0 / well_s).min(1.0);
        st.well += alpha * (st.y - st.well);
        st.amp = 0.98 * st.amp + 0.02 * (st.y - st.well).abs().max(0.5);
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let st = self.states.entry(market).or_default();
        if view.sigma.is_none() || st.prints < 5 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        let gamma = st.theta[0].max(1e-4);
        let kappa = st.theta[1].max(0.0);
        let _ = gamma;
        let temp = st.v2_ew.max(1e-6);
        let k_e = 0.5 * st.v * st.v;
        let k_t = 0.5 * temp;
        let drive = st.a * st.v;
        let barrier = 0.5 * kappa * (2.0 * st.amp).powi(2);
        let p_cont = if k_e > k_t { 1.0 - (-(k_e - k_t) / barrier.max(1e-6)).exp() } else { 0.0 };
        let v_sign = if st.v > 0.0 { 1 } else if st.v < 0.0 { -1 } else { 0 };
        let word;
        let mut flipped = false;
        if k_e > k_t && v_sign != 0 {
            if st.side == 0 {
                st.side = v_sign;
                word = StateWord::Onset;
            } else if v_sign != st.side {
                // Velocity crossed zero and the new leg has energy: a confirmed reversal.
                if drive > 0.0 {
                    st.p_cont_old = p_cont;
                    st.side = v_sign;
                    flipped = true;
                    word = StateWord::ConfirmedReversal;
                    st.attempt = false;
                } else {
                    word = StateWord::ReversalAttempt;
                    st.attempt = true;
                }
            } else if st.attempt {
                st.attempt = false;
                word = StateWord::ResumedContinuation;
            } else if drive < 0.0 {
                word = StateWord::Slowing;
            } else {
                word = StateWord::Continuation;
            }
        } else {
            // Thermal motion.
            word = if (st.y - st.well).abs() < 0.5 * st.amp {
                StateWord::Pause
            } else if st.attempt {
                StateWord::FalsePause
            } else {
                StateWord::Exhaustion
            };
        }
        if flipped {
            self.flips += 1;
        }
        let conviction = ((k_e - k_t) / (k_e + k_t)).clamp(0.0, 1.0);
        let safety = if flipped || word == StateWord::Onset { (1.0 - st.p_cont_old).clamp(0.05, 1.0) } else { 1.0 };
        Decision { signal: st.side as f64 * conviction.max(if st.side != 0 { 0.02 } else { 0.0 }), safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({"flips": self.flips, "langevin_fit_r2_mean": if self.r2_n > 0.0 { self.r2_sum / self.r2_n } else { 0.0 }})
    }
}
