//! Turn detector 9: critical-transition engine.
//!
//! A leg is a moving stable state: a causal local-linear trend line attracts the
//! standardised path. The residual's AR(1) coefficient φ (with forgetting) gives the
//! resilience r = 1 − φ; its variance and skew complete the early-warning indicators of
//! critical slowing down. Kendall's τ of φ and of the variance over the last half window,
//! through the Mann–Kendall normal approximation, gives the warning confidence w. The
//! leg side is the slope sign; the position is reduced as the leg loses resilience and the
//! first trade on a new leg is sized by the new leg's resilience.

use std::collections::{HashMap, VecDeque};

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

#[derive(Clone)]
struct MState {
    y: f64,
    hist: VecDeque<(f64, f64)>,
    w: f64,
    s_xx: f64,
    s_xy: f64,
    e_prev: Option<f64>,
    v: f64,
    m3: f64,
    phi: f64,
    phi_hist: VecDeque<f64>,
    v_hist: VecDeque<f64>,
    beta: f64,
    t_beta: f64,
    e_sign_prev: i64,
    last_cross: Option<f64>,
    intervals: VecDeque<f64>,
    side: i64,
    attempt: bool,
    paused: bool,
    r_leg: f64,
    warned_recently: bool,
    prints: u64,
    decides: u64,
}

impl MState {
    fn new(w: f64) -> Self {
        Self {
            y: 0.0,
            hist: VecDeque::new(),
            w,
            s_xx: 0.0,
            s_xy: 0.0,
            e_prev: None,
            v: 1.0,
            m3: 0.0,
            phi: 0.0,
            phi_hist: VecDeque::new(),
            v_hist: VecDeque::new(),
            beta: 0.0,
            t_beta: 0.0,
            e_sign_prev: 0,
            last_cross: None,
            intervals: VecDeque::new(),
            side: 0,
            attempt: false,
            paused: false,
            r_leg: 1.0,
            warned_recently: false,
            prints: 0,
            decides: 0,
        }
    }
}

pub struct Eng9 {
    w_init: f64,
    w_min: f64,
    w_max: f64,
    warn_threshold: f64,
    t_sticky: f64,
    t_confirm: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    turns_warned: u64,
    random_n: u64,
    random_warned: u64,
}

fn phi_cdf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs() / std::f64::consts::SQRT_2);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x / 2.0).exp();
    if x >= 0.0 { 0.5 + 0.5 * y } else { 0.5 - 0.5 * y }
}

/// Mann–Kendall confidence that the series is rising.
fn rising_confidence(xs: &VecDeque<f64>) -> f64 {
    let n = xs.len();
    if n < 8 {
        return 0.5;
    }
    // f64::signum gives +1 for a zero difference, so ties are scored explicitly as 0.
    let sign = |d: f64| if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 };
    let mut s = 0.0;
    for i in 0..n {
        for j in i + 1..n {
            s += sign(xs[j] - xs[i]);
        }
    }
    let var = n as f64 * (n as f64 - 1.0) * (2.0 * n as f64 + 5.0) / 18.0;
    let z = (s - sign(s)) / var.sqrt();
    phi_cdf(z)
}

impl Eng9 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            w_init: params.f64("w_init", 60.0)?,
            w_min: params.f64("w_min", 30.0)?,
            w_max: params.f64("w_max", 180.0)?,
            warn_threshold: params.f64("warn_threshold", 0.9)?,
            t_sticky: params.f64("t_sticky", 1.0)?,
            t_confirm: params.f64("t_confirm", 2.0)?,
            states: HashMap::new(),
            flips: 0,
            turns_warned: 0,
            random_n: 0,
            random_warned: 0,
        })
    }
}

impl Engine for Eng9 {
    fn name(&self) -> &'static str {
        "eng9-critical"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, u: f64) {
        let (w_init, w_min, w_max) = (self.w_init, self.w_min, self.w_max);
        let st = self.states.entry(market).or_insert_with(|| MState::new(w_init));
        if view.sigma.is_none() {
            return;
        }
        st.prints += 1;
        let t = view.now_ms as f64 / 1000.0;
        st.y += u;
        st.hist.push_back((t, st.y));
        while st.hist.len() > 1 && st.hist[0].0 < t - w_max - 1.0 {
            st.hist.pop_front();
        }
        // Causal local-linear fit over the last W seconds.
        let window: Vec<(f64, f64)> = st.hist.iter().copied().filter(|(ts, _)| *ts >= t - st.w).collect();
        let n = window.len() as f64;
        if n < 5.0 {
            return;
        }
        let t_mean = window.iter().map(|(ts, _)| ts).sum::<f64>() / n;
        let y_mean = window.iter().map(|(_, y)| y).sum::<f64>() / n;
        let sxx: f64 = window.iter().map(|(ts, _)| (ts - t_mean).powi(2)).sum();
        let sxy: f64 = window.iter().map(|(ts, y)| (ts - t_mean) * (y - y_mean)).sum();
        if sxx <= 0.0 {
            return;
        }
        let beta = sxy / sxx;
        let sse: f64 = window.iter().map(|(ts, y)| (y - y_mean - beta * (ts - t_mean)).powi(2)).sum();
        let s2 = sse / (n - 2.0).max(1.0);
        let se = (s2 / sxx).sqrt().max(1e-9);
        st.beta = beta;
        st.t_beta = beta / se;
        let e = st.y - (y_mean + beta * (t - t_mean));
        // AR(1) on the residual with half-life W.
        let lambda = 0.5_f64.powf(1.0 / st.w);
        if let Some(ep) = st.e_prev {
            st.s_xx = lambda * st.s_xx + ep * ep;
            st.s_xy = lambda * st.s_xy + ep * e;
            if st.s_xx > 1e-9 {
                st.phi = (st.s_xy / st.s_xx).clamp(-1.0, 1.0);
            }
        }
        st.e_prev = Some(e);
        st.v = lambda * st.v + (1.0 - lambda) * e * e;
        st.m3 = lambda * st.m3 + (1.0 - lambda) * e * e * e;
        st.phi_hist.push_back(st.phi);
        st.v_hist.push_back(st.v);
        let keep = (st.w / 2.0).round() as usize;
        while st.phi_hist.len() > keep.max(8) {
            st.phi_hist.pop_front();
            st.v_hist.pop_front();
        }
        // The swing period from residual zero crossings sets W.
        let e_sign = if e > 0.0 { 1 } else { -1 };
        if st.e_sign_prev != 0 && e_sign != st.e_sign_prev {
            if let Some(last) = st.last_cross {
                let interval = t - last;
                if interval >= 2.0 {
                    st.intervals.push_back(interval);
                    while st.intervals.len() > 7 {
                        st.intervals.pop_front();
                    }
                    let mut sorted: Vec<f64> = st.intervals.iter().copied().collect();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    st.w = (0.8 * st.w + 0.2 * 2.0 * sorted[sorted.len() / 2]).clamp(w_min, w_max);
                }
            }
            st.last_cross = Some(t);
        }
        st.e_sign_prev = e_sign;
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let (warn_threshold, t_sticky, t_confirm, w_init) = (self.warn_threshold, self.t_sticky, self.t_confirm, self.w_init);
        let st = self.states.entry(market).or_insert_with(|| MState::new(w_init));
        if view.sigma.is_none() || st.prints < 10 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        st.decides += 1;
        let r = (1.0 - st.phi).clamp(0.0, 1.0);
        let w_phi = rising_confidence(&st.phi_hist);
        let w_v = rising_confidence(&st.v_hist);
        let warn = 0.5 * (w_phi + w_v);
        let skew = if st.v > 1e-9 { st.m3 / st.v.powf(1.5) } else { 0.0 };
        let slope_sign: i64 = if st.beta > 0.0 { 1 } else if st.beta < 0.0 { -1 } else { 0 };
        let flicker = (-skew * slope_sign as f64).max(0.0);
        let t_abs = st.t_beta.abs();
        // Random-time base rate for the central test (every 60th decision).
        if st.decides % 60 == 0 {
            self.random_n += 1;
            if warn > 0.5 {
                self.random_warned += 1;
            }
        }
        st.warned_recently = warn > 0.5 || (st.warned_recently && t_abs < t_confirm);
        let word;
        let mut flipped = false;
        let mut safety = 1.0;
        let mut conviction = (t_abs / 3.0).min(1.0) * (1.0 - warn * (1.0 - r));
        if st.side == 0 {
            if slope_sign != 0 && t_abs >= t_sticky {
                st.side = slope_sign;
                st.r_leg = r;
                word = StateWord::Onset;
            } else {
                word = StateWord::Unknown;
            }
        } else if slope_sign != 0 && slope_sign != st.side {
            if t_abs >= t_confirm {
                safety = (1.0 - st.r_leg).clamp(0.05, 1.0);
                if st.warned_recently {
                    self.turns_warned += 1;
                }
                st.side = slope_sign;
                conviction *= r.max(0.2);
                st.r_leg = r;
                flipped = true;
                st.attempt = false;
                st.warned_recently = false;
                word = StateWord::ConfirmedReversal;
            } else if t_abs >= t_sticky || flicker > 0.5 {
                st.attempt = true;
                word = StateWord::ReversalAttempt;
            } else {
                word = if r > 0.5 { StateWord::Pause } else { StateWord::Exhaustion };
            }
        } else if st.attempt && t_abs >= t_sticky {
            st.attempt = false;
            word = StateWord::ResumedContinuation;
        } else if t_abs < t_sticky {
            word = if r > 0.5 { StateWord::Pause } else { StateWord::Exhaustion };
        } else if st.paused {
            word = StateWord::FalsePause;
        } else if r < 0.2 {
            word = StateWord::Exhaustion;
        } else if flicker > 0.5 && r < 0.7 {
            st.attempt = true;
            word = StateWord::ReversalAttempt;
        } else if warn >= warn_threshold {
            word = StateWord::Slowing;
        } else {
            st.r_leg = 0.9 * st.r_leg + 0.1 * r;
            word = StateWord::Continuation;
        }
        st.paused = word == StateWord::Pause;
        if flipped {
            self.flips += 1;
        }
        Decision { signal: st.side as f64 * conviction.clamp(0.02, 1.0), safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "flips": self.flips,
            "turns_preceded_by_warning_share": if self.flips > 0 { self.turns_warned as f64 / self.flips as f64 } else { 0.0 },
            "random_times_warned_share": if self.random_n > 0 { self.random_warned as f64 / self.random_n as f64 } else { 0.0 },
            "random_times": self.random_n,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mann_kendall_confidence_tracks_the_trend() {
        let rising: VecDeque<f64> = (0..30).map(|i| i as f64 * 0.01).collect();
        let falling: VecDeque<f64> = (0..30).map(|i| -(i as f64) * 0.01).collect();
        assert!(rising_confidence(&rising) > 0.99);
        assert!(rising_confidence(&falling) < 0.01);
        let flat: VecDeque<f64> = (0..30).map(|i| if i % 2 == 0 { 0.1 } else { -0.1 }).collect();
        let c = rising_confidence(&flat);
        assert!((0.2..0.8).contains(&c), "alternating series is undecided: {c}");
    }
}
