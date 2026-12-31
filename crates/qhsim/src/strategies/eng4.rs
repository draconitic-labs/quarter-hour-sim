//! Turn detector 4: Hawkes intensity engine.
//!
//! Kalshi trade prints are a bivariate (buy, sell) Hawkes process with exponential kernels
//! on a grid of decay rates; (μ, α) are fitted by online gradient ascent on the
//! log-likelihood per event and the decay-rate models are weighted by their recent
//! likelihood. Momentum is the imbalance of intensities I = (λ_b − λ_s)/Λ, exhaustion is
//! the cascade decaying to its baseline, a reversal is the opposite side's cascade; the
//! expected net flow over the fill horizon, times an online impact coefficient, is the
//! forecast of the mid move that must pay for a flip.

use std::collections::{HashMap, VecDeque};

use qhsim_core::units::{Px, Qty};

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

const BETAS: [f64; 3] = [0.2, 0.05, 1.0 / 60.0];
const HORIZON_S: f64 = 10.0;

#[derive(Clone, Copy)]
struct Model {
    beta: f64,
    mu: [f64; 2],
    alpha: [[f64; 2]; 2],
    r: [f64; 2],
    last_ms: Option<i64>,
    ll_ew: f64,
    ll_poisson_ew: f64,
}

impl Model {
    fn new(beta: f64) -> Self {
        Self { beta, mu: [1.0 / 60.0; 2], alpha: [[0.5 * beta, 0.1 * beta], [0.1 * beta, 0.5 * beta]], r: [0.0; 2], last_ms: None, ll_ew: 0.0, ll_poisson_ew: 0.0 }
    }

    fn intensities_at(&self, now_ms: i64) -> [f64; 2] {
        let decay = match self.last_ms {
            Some(last) => (-self.beta * ((now_ms - last).max(0) as f64 / 1000.0)).exp(),
            None => 1.0,
        };
        let r = [self.r[0] * decay, self.r[1] * decay];
        [self.mu[0] + self.alpha[0][0] * r[0] + self.alpha[0][1] * r[1], self.mu[1] + self.alpha[1][0] * r[0] + self.alpha[1][1] * r[1]]
    }

    /// Expected net (buy − sell) flow over h seconds from now, in event units.
    fn expected_net_flow(&self, now_ms: i64, h: f64) -> f64 {
        let decay = match self.last_ms {
            Some(last) => (-self.beta * ((now_ms - last).max(0) as f64 / 1000.0)).exp(),
            None => 1.0,
        };
        let r = [self.r[0] * decay, self.r[1] * decay];
        let g = (1.0 - (-self.beta * h).exp()) / self.beta;
        (self.mu[0] - self.mu[1]) * h + ((self.alpha[0][0] - self.alpha[1][0]) * r[0] + (self.alpha[0][1] - self.alpha[1][1]) * r[1]) * g
    }

    /// One event of type k (0 buy, 1 sell) with mark w at now_ms; online gradient step.
    fn event(&mut self, now_ms: i64, k: usize, w: f64, lr: f64, poisson_rate: [f64; 2]) {
        let dt = match self.last_ms {
            Some(last) => (now_ms - last).max(0) as f64 / 1000.0,
            None => 0.0,
        };
        let decay = (-self.beta * dt).exp();
        let r_start = self.r;
        let r_now = [self.r[0] * decay, self.r[1] * decay];
        let lam = [self.mu[0] + self.alpha[0][0] * r_now[0] + self.alpha[0][1] * r_now[1], self.mu[1] + self.alpha[1][0] * r_now[0] + self.alpha[1][1] * r_now[1]];
        let g = (1.0 - decay) / self.beta;
        // Log-likelihood increment and gradient.
        let mut ll = w * lam[k].max(1e-9).ln();
        for i in 0..2 {
            ll -= self.mu[i] * dt + (self.alpha[i][0] * r_start[0] + self.alpha[i][1] * r_start[1]) * g;
        }
        if self.last_ms.is_some() {
            self.ll_ew = 0.95 * self.ll_ew + 0.05 * ll;
            let llp = w * poisson_rate[k].max(1e-9).ln() - (poisson_rate[0] + poisson_rate[1]) * dt;
            self.ll_poisson_ew = 0.95 * self.ll_poisson_ew + 0.05 * llp;
        }
        // Steps in log μ and log α (d ll / d ln θ = θ · d ll / d θ): scale-free, parameters stay positive. The additive
        // step of the first version let μ jump to events-per-millisecond scales after a quiet stretch.
        for i in 0..2 {
            let own = if i == k { w / lam[k].max(1e-9) } else { 0.0 };
            let g_mu = (self.mu[i] * (own - dt)).clamp(-5.0, 5.0);
            self.mu[i] = (self.mu[i] * (lr * g_mu).exp()).clamp(1e-4, 10.0);
            for j in 0..2 {
                let grad = if i == k { w * r_now[j] / lam[k].max(1e-9) } else { 0.0 } - r_start[j] * g;
                let g_a = (self.alpha[i][j] * grad).clamp(-5.0, 5.0);
                self.alpha[i][j] = (self.alpha[i][j] * (lr * g_a).exp()).clamp(1e-4 * self.beta, 0.95 * self.beta);
            }
        }
        self.r = [r_now[0], r_now[1]];
        self.r[k] += w;
        self.last_ms = Some(now_ms);
    }
}

#[derive(Clone)]
struct MState {
    models: [Model; 3],
    rate: [f64; 2],
    rate_last_ms: Option<i64>,
    cum_net: f64,
    samples: VecDeque<(i64, f64, f64)>,
    k_imp: f64,
    k_n: f64,
    k_sxx: f64,
    k_sxy: f64,
    i_hist: VecDeque<(i64, f64)>,
    lam_ew: f64,
    eta_leg: f64,
    side: i64,
    attempt: bool,
    paused: bool,
    events: u64,
}

impl Default for MState {
    fn default() -> Self {
        Self {
            models: [Model::new(BETAS[0]), Model::new(BETAS[1]), Model::new(BETAS[2])],
            rate: [1.0 / 60.0; 2],
            rate_last_ms: None,
            cum_net: 0.0,
            samples: VecDeque::new(),
            k_imp: 0.0,
            k_n: 0.0,
            k_sxx: 0.0,
            k_sxy: 0.0,
            i_hist: VecDeque::new(),
            lam_ew: 0.0,
            eta_leg: 0.0,
            side: 0,
            attempt: false,
            paused: false,
            events: 0,
        }
    }
}

pub struct Eng4 {
    nu: f64,
    lr: f64,
    theta_i: f64,
    margin: f64,
    cost_flip: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    branching_sum: f64,
    branching_n: f64,
    ll_gain_sum: f64,
    ll_gain_n: f64,
    bucket_sum: [f64; 5],
    bucket_n: [f64; 5],
}

impl Eng4 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            nu: params.f64("nu", 0.5)?,
            lr: params.f64("lr", 0.01)?,
            theta_i: params.f64("theta_i", 0.3)?,
            margin: params.f64("margin_per_s", 1.0 / 30.0)?,
            cost_flip: params.f64("cost_flip", 0.005)?,
            states: HashMap::new(),
            flips: 0,
            branching_sum: 0.0,
            branching_n: 0.0,
            ll_gain_sum: 0.0,
            ll_gain_n: 0.0,
            bucket_sum: [0.0; 5],
            bucket_n: [0.0; 5],
        })
    }
}

impl Engine for Eng4 {
    fn name(&self) -> &'static str {
        "eng4-hawkes"
    }

    fn on_print(&mut self, _market: MarketId, _view: &PathView, _u: f64) {}

    fn on_trade(&mut self, market: MarketId, view: &PathView, taker_yes: bool, _px: Px, qty: Qty) {
        let (nu, lr) = (self.nu, self.lr);
        let st = self.states.entry(market).or_default();
        let w = (qty as f64 / 100.0).max(0.01).powf(nu);
        let k = if taker_yes { 0 } else { 1 };
        // Poisson baseline: exponentially weighted event rates per side.
        if let Some(last) = st.rate_last_ms {
            let dt = (view.now_ms - last).max(0) as f64 / 1000.0;
            let decay = (-dt / 300.0).exp();
            st.rate[0] *= decay;
            st.rate[1] *= decay;
        }
        st.rate[k] += w / 300.0;
        st.rate_last_ms = Some(view.now_ms);
        let poisson = [st.rate[0].max(1e-4), st.rate[1].max(1e-4)];
        for model in st.models.iter_mut() {
            model.event(view.now_ms, k, w, lr, poisson);
        }
        st.cum_net += if taker_yes { w } else { -w };
        st.events += 1;
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let (theta_i, margin, cost_flip) = (self.theta_i, self.margin, self.cost_flip);
        let st = self.states.entry(market).or_default();
        if st.events < 3 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        let now = view.now_ms;
        // Model weights by recent likelihood.
        let max_ll = st.models.iter().map(|m| m.ll_ew).fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = st.models.iter().map(|m| ((m.ll_ew - max_ll) * 20.0).exp()).collect();
        let wsum: f64 = weights.iter().sum::<f64>().max(1e-12);
        let (mut lam_b, mut lam_s, mut base, mut net_flow, mut branching, mut ll_gain) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (m, w) in st.models.iter().zip(&weights) {
            let w = w / wsum;
            let lam = m.intensities_at(now);
            lam_b += w * lam[0];
            lam_s += w * lam[1];
            base += w * (m.mu[0] + m.mu[1]);
            net_flow += w * m.expected_net_flow(now, HORIZON_S);
            branching += w * 0.5 * (m.alpha[0][0] + m.alpha[1][1]) / m.beta;
            ll_gain += w * (m.ll_ew - m.ll_poisson_ew);
        }
        self.branching_sum += branching;
        self.branching_n += 1.0;
        self.ll_gain_sum += ll_gain;
        self.ll_gain_n += 1.0;
        let total = (lam_b + lam_s).max(1e-9);
        let imb = (lam_b - lam_s) / total;
        let eta = (1.0 - base / total).clamp(0.0, 1.0);
        st.lam_ew = if st.lam_ew > 0.0 { 0.9 * st.lam_ew + 0.1 * total } else { total };
        // Impact coefficient (mid move per unit net flow over the horizon), by RLS.
        if let Some(mid) = view.mid {
            st.samples.push_back((now, mid, st.cum_net));
            while st.samples.len() > 1 && st.samples[0].0 < now - (HORIZON_S * 1000.0) as i64 {
                let (_, mid_then, cum_then) = st.samples.pop_front().unwrap();
                let x = st.cum_net - cum_then;
                let y = mid - mid_then;
                st.k_sxx = 0.99 * st.k_sxx + x * x;
                st.k_sxy = 0.99 * st.k_sxy + x * y;
                st.k_n += 1.0;
                if st.k_sxx > 1e-9 {
                    st.k_imp = st.k_sxy / st.k_sxx;
                }
                // Flow→price record: E[Δmid over 10 s | I bucket] with I from 10 s ago.
                if let Some(&(_, i_then)) = st.i_hist.front() {
                    let bucket = (((i_then + 1.0) / 2.0 * 5.0).floor() as usize).min(4);
                    self.bucket_sum[bucket] += y;
                    self.bucket_n[bucket] += 1.0;
                }
            }
        }
        st.i_hist.push_back((now, imb));
        while st.i_hist.len() > 1 && st.i_hist[0].0 < now - 10_000 {
            st.i_hist.pop_front();
        }
        let imb_then = st.i_hist.front().map(|(_, i)| *i).unwrap_or(imb);
        let forecast = st.k_imp * net_flow;
        let active_level = total > base + margin;
        let pays = st.k_n < 10.0 || forecast.abs() > cost_flip;
        let sign = if imb > 0.0 { 1 } else if imb < 0.0 { -1 } else { 0 };
        let strong = imb.abs() > theta_i && active_level && pays;
        let near_base = !active_level;
        let rising = total > st.lam_ew;
        let word;
        let mut flipped = false;
        let mut safety = 1.0;
        if st.side == 0 {
            if strong && sign != 0 {
                st.side = sign;
                st.eta_leg = eta;
                word = StateWord::Onset;
            } else {
                word = StateWord::Unknown;
            }
        } else if sign != st.side && sign != 0 && imb.abs() > theta_i {
            if rising && active_level && pays {
                safety = (1.0 - st.eta_leg).clamp(0.05, 1.0);
                st.side = sign;
                st.eta_leg = eta;
                flipped = true;
                st.attempt = false;
                word = StateWord::ConfirmedReversal;
            } else {
                st.attempt = true;
                word = StateWord::ReversalAttempt;
            }
        } else if st.attempt && sign == st.side && rising {
            st.attempt = false;
            word = StateWord::ResumedContinuation;
        } else if near_base && imb.abs() < theta_i / 2.0 {
            word = StateWord::Pause;
        } else if near_base {
            word = StateWord::Exhaustion;
        } else if st.paused && sign == st.side && rising {
            word = StateWord::FalsePause;
        } else if imb.abs() < 0.8 * imb_then.abs() && active_level {
            word = StateWord::Slowing;
        } else {
            st.eta_leg = 0.9 * st.eta_leg + 0.1 * eta;
            word = StateWord::Continuation;
        }
        st.paused = word == StateWord::Pause;
        if flipped {
            self.flips += 1;
        }
        let conviction = (imb.abs() * eta).clamp(0.0, 1.0);
        Decision { signal: st.side as f64 * conviction.max(if st.side != 0 { 0.02 } else { 0.0 }), safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        let buckets: Vec<f64> = (0..5).map(|b| if self.bucket_n[b] > 0.0 { self.bucket_sum[b] / self.bucket_n[b] } else { 0.0 }).collect();
        serde_json::json!({
            "flips": self.flips,
            "branching_ratio_mean": if self.branching_n > 0.0 { self.branching_sum / self.branching_n } else { 0.0 },
            "loglik_gain_over_poisson_mean": if self.ll_gain_n > 0.0 { self.ll_gain_sum / self.ll_gain_n } else { 0.0 },
            "mid_move_10s_by_imbalance_bucket": buckets,
            "bucket_counts": self.bucket_n,
        })
    }
}
