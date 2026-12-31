//! Turn detector 3: analytic-signal phase engine.
//!
//! The detrended, volatility-standardised path is treated as an oscillation with a
//! tracked dominant period T_c. A recursive least-squares fit of a local sinusoid gives a
//! causal amplitude A and phase θ (θ = π/2 at a peak, −π/2 at a trough); the phase drift
//! gives ω̂ (a phase-locked loop on T_c); the detrender's slope over one period against
//! A is the trend/oscillation discriminator R. Flips are placed ahead of the extremum
//! when the expected time to it is shorter than the resting-order fill time.

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

#[derive(Clone)]
struct MState {
    y: f64,
    ema: f64,
    ema_hist: VecDeque<(f64, f64)>,
    e_prev: f64,
    t0: Option<f64>,
    last_cross_t: Option<f64>,
    cross_intervals: VecDeque<f64>,
    t_c: f64,
    theta: [f64; 3],
    p: [[f64; 3]; 3],
    phase_prev: Option<(f64, f64)>,
    omega_hat: f64,
    dphi: VecDeque<(f64, f64)>,
    amp: f64,
    amp_prev: f64,
    phase: f64,
    b_trend: f64,
    coherence: f64,
    side: i64,
    attempt: bool,
    stalled: bool,
    prints: u64,
}

impl MState {
    fn new(t_c: f64) -> Self {
        Self {
            y: 0.0,
            ema: 0.0,
            ema_hist: VecDeque::new(),
            e_prev: 0.0,
            t0: None,
            last_cross_t: None,
            cross_intervals: VecDeque::new(),
            t_c,
            theta: [0.0; 3],
            p: [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            phase_prev: None,
            omega_hat: 2.0 * PI / t_c,
            dphi: VecDeque::new(),
            amp: 0.0,
            amp_prev: 0.0,
            phase: 0.0,
            b_trend: 0.0,
            coherence: 0.0,
            side: 0,
            attempt: false,
            stalled: false,
            prints: 0,
        }
    }
}

pub struct Eng3 {
    t_c_init: f64,
    t_c_min: f64,
    eps: f64,
    a_floor: f64,
    t_place: f64,
    coh_min: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    anticipated: u64,
    osc_mode_s: f64,
    total_s: f64,
}

fn wrap(x: f64) -> f64 {
    let mut x = (x + PI) % (2.0 * PI);
    if x < 0.0 {
        x += 2.0 * PI;
    }
    x - PI
}

impl Eng3 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            t_c_init: params.f64("t_c_init", 120.0)?,
            t_c_min: params.f64("t_c_min", 20.0)?,
            eps: params.f64("eps_phase", PI / 12.0)?,
            a_floor: params.f64("a_floor", 1.0)?,
            t_place: params.f64("t_place", 5.0)?,
            coh_min: params.f64("coh_min", 0.5)?,
            states: HashMap::new(),
            flips: 0,
            anticipated: 0,
            osc_mode_s: 0.0,
            total_s: 0.0,
        })
    }

    fn rls(st: &mut MState, s: f64, omega: f64, e: f64, lambda: f64) {
        let x = [(omega * s).cos(), (omega * s).sin(), 1.0];
        let pred: f64 = (0..3).map(|i| st.theta[i] * x[i]).sum();
        let err = e - pred;
        let mut px = [0.0; 3];
        for r in 0..3 {
            px[r] = (0..3).map(|c| st.p[r][c] * x[c]).sum();
        }
        let denom = lambda + (0..3).map(|i| x[i] * px[i]).sum::<f64>();
        if denom.abs() < 1e-12 {
            return;
        }
        let k: Vec<f64> = (0..3).map(|i| px[i] / denom).collect();
        for i in 0..3 {
            st.theta[i] += k[i] * err;
        }
        let mut np = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                let xp: f64 = (0..3).map(|i| x[i] * st.p[i][c]).sum();
                np[r][c] = (st.p[r][c] - k[r] * xp) / lambda;
            }
        }
        st.p = np;
    }
}

impl Engine for Eng3 {
    fn name(&self) -> &'static str {
        "eng3-phase"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, u: f64) {
        let (t_c_init, t_c_min) = (self.t_c_init, self.t_c_min);
        let st = self.states.entry(market).or_insert_with(|| MState::new(t_c_init));
        if view.sigma.is_none() {
            return;
        }
        st.prints += 1;
        let t = view.now_ms as f64 / 1000.0;
        let t0 = *st.t0.get_or_insert(t);
        let s = t - t0;
        st.y += u;
        // Detrender with time constant T_c/2.
        let alpha = (2.0 / st.t_c).min(1.0);
        if st.prints == 1 {
            st.ema = st.y;
        } else {
            st.ema += alpha * (st.y - st.ema);
        }
        st.ema_hist.push_back((t, st.ema));
        while st.ema_hist.len() > 1 && st.ema_hist[0].0 < t - 400.0 {
            st.ema_hist.pop_front();
        }
        let e = st.y - st.ema;
        // Zero crossings of the detrended path → period (half-period intervals ×2).
        if st.prints > 2 && (e > 0.0) != (st.e_prev > 0.0) {
            if let Some(last) = st.last_cross_t {
                let interval = t - last;
                if interval >= 2.0 {
                    st.cross_intervals.push_back(interval);
                    while st.cross_intervals.len() > 7 {
                        st.cross_intervals.pop_front();
                    }
                    let mut sorted: Vec<f64> = st.cross_intervals.iter().copied().collect();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let median = sorted[sorted.len() / 2];
                    let t_max = view.tau_s.max(t_c_min);
                    st.t_c = (0.7 * st.t_c + 0.3 * 2.0 * median).clamp(t_c_min, t_max.max(t_c_min));
                }
            }
            st.last_cross_t = Some(t);
        }
        st.e_prev = e;
        // Local sinusoid fit at ω = 2π/T_c with forgetting over 1.5 periods.
        let omega = 2.0 * PI / st.t_c;
        let lambda = (-1.0 / (1.5 * st.t_c)).exp();
        Self::rls(st, s, omega, e, lambda);
        let (a, b) = (st.theta[0], st.theta[1]);
        st.amp_prev = st.amp;
        st.amp = (a * a + b * b).sqrt();
        let phase = wrap(omega * s + a.atan2(b));
        // Phase drift → ω̂ (PLL) and coherence of the phase advance.
        if let Some((tp, php)) = st.phase_prev {
            let dt = t - tp;
            if dt > 0.0 {
                let dth = wrap(phase - php);
                st.omega_hat = 0.9 * st.omega_hat + 0.1 * (dth / dt);
                st.dphi.push_back((t, dth - omega * dt));
                while st.dphi.len() > 1 && st.dphi[0].0 < t - st.t_c {
                    st.dphi.pop_front();
                }
                let (mut cx, mut sy) = (0.0, 0.0);
                for &(_, x) in &st.dphi {
                    cx += x.cos();
                    sy += x.sin();
                }
                st.coherence = if st.dphi.is_empty() { 0.0 } else { (cx * cx + sy * sy).sqrt() / st.dphi.len() as f64 };
                if st.omega_hat > 1e-4 {
                    let t_from_pll = (2.0 * PI / st.omega_hat).clamp(t_c_min, view.tau_s.max(t_c_min));
                    st.t_c = 0.95 * st.t_c + 0.05 * t_from_pll;
                }
            }
        }
        st.phase_prev = Some((t, phase));
        st.phase = phase;
        // Trend slope over one period.
        let t_ago = t - st.t_c;
        let ema_ago = st.ema_hist.iter().find(|(ts, _)| *ts >= t_ago).map(|(_, v)| *v).unwrap_or(st.ema_hist[0].1);
        st.b_trend = (st.ema - ema_ago) / st.t_c;
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let (eps, a_floor, t_place, coh_min) = (self.eps, self.a_floor, self.t_place, self.coh_min);
        let t_c_init = self.t_c_init;
        let st = self.states.entry(market).or_insert_with(|| MState::new(t_c_init));
        if view.sigma.is_none() || st.prints < 10 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        let amp = st.amp.max(1e-6);
        let r = (st.b_trend * st.t_c).abs() / amp.max(0.05);
        let w_osc = 1.0 / (1.0 + r);
        let w_tr = r / (1.0 + r);
        let theta = st.phase;
        let rising = theta.cos() > 0.0;
        let mut osc_side: i64 = if rising { 1 } else { -1 };
        let omega = st.omega_hat.max(1e-4);
        // Time to the next extremum.
        let dt_star = if rising { wrap(PI / 2.0 - theta).rem_euclid(2.0 * PI) / omega } else { wrap(-PI / 2.0 - theta).rem_euclid(2.0 * PI) / omega };
        let mut anticipated = false;
        if dt_star < t_place && st.coherence >= coh_min {
            osc_side = -osc_side;
            anticipated = true;
        }
        let c_osc = st.coherence * (amp / a_floor).min(1.0);
        let trend_side: i64 = if st.b_trend > 0.0 { 1 } else if st.b_trend < 0.0 { -1 } else { 0 };
        let c_tr = r.min(1.0);
        let sig = w_osc * osc_side as f64 * c_osc + w_tr * trend_side as f64 * c_tr;
        let side_new: i64 = if sig > 0.02 { 1 } else if sig < -0.02 { -1 } else { st.side };
        let nominal_omega = 2.0 * PI / st.t_c;
        let stalled_now = st.omega_hat.abs() < 0.2 * nominal_omega || st.coherence < 0.3;
        // Distance to the extremum the current half-swing is heading to.
        let near_ext = dt_star * omega < eps;
        let word;
        let mut flipped = false;
        if st.side == 0 {
            st.side = side_new;
            word = if side_new == 0 { StateWord::Unknown } else { StateWord::Onset };
        } else if side_new != st.side {
            if st.amp >= 0.8 * st.amp_prev && st.coherence >= coh_min || w_tr > 0.5 {
                st.side = side_new;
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
        } else if stalled_now {
            word = StateWord::Pause;
        } else if st.stalled {
            word = StateWord::FalsePause;
        } else if near_ext && st.amp < st.amp_prev {
            word = StateWord::Slowing;
        } else if near_ext {
            word = StateWord::Exhaustion;
        } else {
            word = StateWord::Continuation;
        }
        st.stalled = stalled_now;
        let conviction = sig.abs().min(1.0);
        let safety = (1.0 / (1.0 + r)).clamp(0.05, 1.0);
        if flipped {
            self.flips += 1;
            if anticipated {
                self.anticipated += 1;
            }
        }
        self.total_s += 1.0;
        self.osc_mode_s += w_osc;
        Decision { signal: st.side as f64 * conviction.max(0.02), safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "flips": self.flips,
            "flips_anticipated_by_phase": self.anticipated,
            "oscillation_mode_share": if self.total_s > 0.0 { self.osc_mode_s / self.total_s } else { 0.0 },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_wraps_and_a_pure_sinusoid_is_tracked() {
        assert!((wrap(3.0 * PI) - PI).abs() < 1e-9 || (wrap(3.0 * PI) + PI).abs() < 1e-9);
        assert!((wrap(0.5) - 0.5).abs() < 1e-12);
        // Fit a sinusoid of period 100 s sampled each second: the phase must advance at ω.
        let mut st = MState::new(100.0);
        let omega = 2.0 * PI / 100.0;
        let lambda = (-1.0_f64 / 150.0).exp();
        let mut phases = Vec::new();
        for s in 0..400 {
            let e = 2.0 * (omega * s as f64).sin();
            Eng3::rls(&mut st, s as f64, omega, e, lambda);
            let (a, b) = (st.theta[0], st.theta[1]);
            phases.push(wrap(omega * s as f64 + a.atan2(b)));
        }
        let amp = (st.theta[0].powi(2) + st.theta[1].powi(2)).sqrt();
        assert!((amp - 2.0).abs() < 0.05, "amplitude {amp}");
        // θ = ωs + φ with y = A sin θ: at s = 25 (quarter period) the phase is π/2.
        let at_peak = phases[325];
        assert!((at_peak - PI / 2.0).abs() < 0.1, "phase at a peak {at_peak}");
    }
}
