//! Turn detector 10: universal sequence predictor.
//!
//! The standardised increments are symbolised as U/D/F and fed to Context Tree
//! Weighting (depth 8, KT estimators, the β ratio form of Willems–Shtarkov–Tjalkens)
//! with count deflation for non-stationarity; three predictors at 1, 5 and 15 s
//! resolution are combined by multiplicative weights on their recent log-loss. The
//! compression gain (bits per symbol below log₂ 3) bounds the structure the engine may
//! claim, and sets its conviction.

use std::collections::{HashMap, VecDeque};

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

const SYMBOLS: usize = 3; // 0 = U, 1 = D, 2 = F
const HORIZONS: [usize; 3] = [1, 5, 15];

#[derive(Clone, Copy)]
struct Node {
    counts: [f64; SYMBOLS],
    beta: f64,
}

impl Node {
    fn kt(&self, a: usize) -> f64 {
        let n: f64 = self.counts.iter().sum();
        (self.counts[a] + 0.5) / (n + SYMBOLS as f64 / 2.0)
    }
}

#[derive(Clone)]
struct Ctw {
    depth: usize,
    deflate: f64,
    nodes: HashMap<u64, Node>,
    ctx: VecDeque<u8>,
    loss_ew: f64,
    bin_loss_ew: f64,
    n: u64,
    weight: f64,
    last_pred: [f64; SYMBOLS],
}

impl Ctw {
    fn new(depth: usize, deflate: f64) -> Self {
        Self { depth, deflate, nodes: HashMap::new(), ctx: VecDeque::new(), loss_ew: (SYMBOLS as f64).log2(), bin_loss_ew: 1.0, n: 0, weight: 1.0, last_pred: [1.0 / 3.0; 3] }
    }

    fn key(&self, d: usize) -> u64 {
        let mut code = 0u64;
        for i in 0..d {
            code = code * 3 + self.ctx[i] as u64;
        }
        (d as u64) * 100_000 + code
    }

    fn node(&self, d: usize) -> Node {
        self.nodes.get(&self.key(d)).copied().unwrap_or(Node { counts: [0.0; SYMBOLS], beta: 1.0 })
    }

    /// P(next = a) at the root, for every a.
    fn predict(&self) -> [f64; SYMBOLS] {
        let deepest = self.depth.min(self.ctx.len());
        let mut out = [0.0; SYMBOLS];
        for a in 0..SYMBOLS {
            let mut p = self.node(deepest).kt(a);
            for d in (0..deepest).rev() {
                let nd = self.node(d);
                p = (nd.beta * nd.kt(a) + p) / (nd.beta + 1.0);
            }
            out[a] = p;
        }
        let s: f64 = out.iter().sum();
        for v in out.iter_mut() {
            *v /= s.max(1e-12);
        }
        out
    }

    fn update(&mut self, a: usize) {
        let pred = self.predict();
        let p = pred[a].max(1e-9);
        let alpha = 1.0 / 200.0;
        self.loss_ew += alpha * (-p.log2() - self.loss_ew);
        if a < 2 {
            let pb = (pred[a] / (pred[0] + pred[1]).max(1e-12)).max(1e-9);
            self.bin_loss_ew += alpha * (-pb.log2() - self.bin_loss_ew);
        }
        self.n += 1;
        self.last_pred = pred;
        // β updates from the leaf up: β_d ← β_d · P_e(a | d) / P_w(a | child).
        let deepest = self.depth.min(self.ctx.len());
        let mut child_p = self.node(deepest).kt(a);
        let keys: Vec<u64> = (0..=deepest).map(|d| self.key(d)).collect();
        for d in (0..=deepest).rev() {
            let entry = self.nodes.entry(keys[d]).or_insert(Node { counts: [0.0; SYMBOLS], beta: 1.0 });
            let pe = entry.kt(a);
            if d < deepest {
                let pw = (entry.beta * pe + child_p) / (entry.beta + 1.0);
                entry.beta = (entry.beta * pe / child_p.max(1e-12)).clamp(1e-6, 1e6);
                child_p = pw;
            }
            for c in entry.counts.iter_mut() {
                *c *= self.deflate;
            }
            entry.counts[a] += 1.0;
        }
        self.ctx.push_front(a as u8);
        while self.ctx.len() > self.depth {
            self.ctx.pop_back();
        }
    }

    fn gain(&self) -> f64 {
        1.0 - self.loss_ew / (SYMBOLS as f64).log2()
    }
}

#[derive(Clone)]
struct Stream {
    acc: f64,
    n_acc: usize,
}

#[derive(Clone)]
struct MState {
    ctw: Vec<Ctw>,
    streams: Vec<Stream>,
    last_symbol: usize,
    belief_abs_ew: f64,
    side: i64,
    attempt: bool,
    paused: bool,
    prints: u64,
}

impl MState {
    fn new(depth: usize, deflate: f64) -> Self {
        Self {
            ctw: HORIZONS.iter().map(|_| Ctw::new(depth, deflate)).collect(),
            streams: HORIZONS.iter().map(|_| Stream { acc: 0.0, n_acc: 0 }).collect(),
            last_symbol: 2,
            belief_abs_ew: 0.0,
            side: 0,
            attempt: false,
            paused: false,
            prints: 0,
        }
    }
}

pub struct Eng10 {
    c: f64,
    depth: usize,
    deflate: f64,
    eta: f64,
    g_ref: f64,
    cost_flip: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    loss_sum: [f64; 3],
    loss_n: [f64; 3],
    bin_loss_sum: f64,
    bin_loss_n: f64,
}

impl Eng10 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            c: params.f64("c_sym", 0.3)?,
            depth: params.i64("depth", 8)? as usize,
            deflate: params.f64("deflate", 0.999)?,
            eta: params.f64("eta", 0.1)?,
            g_ref: params.f64("g_ref", 0.05)?,
            cost_flip: params.f64("cost_flip", 0.005)?,
            states: HashMap::new(),
            flips: 0,
            loss_sum: [0.0; 3],
            loss_n: [0.0; 3],
            bin_loss_sum: 0.0,
            bin_loss_n: 0.0,
        })
    }
}

impl Engine for Eng10 {
    fn name(&self) -> &'static str {
        "eng10-universal"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, u: f64) {
        let (c, depth, deflate, eta) = (self.c, self.depth, self.deflate, self.eta);
        let st = self.states.entry(market).or_insert_with(|| MState::new(depth, deflate));
        if view.sigma.is_none() {
            return;
        }
        st.prints += 1;
        for (h, &span) in HORIZONS.iter().enumerate() {
            let stream = &mut st.streams[h];
            stream.acc += u;
            stream.n_acc += 1;
            if stream.n_acc >= span {
                let threshold = c * (span as f64).sqrt();
                let symbol = if stream.acc > threshold { 0 } else if stream.acc < -threshold { 1 } else { 2 };
                stream.acc = 0.0;
                stream.n_acc = 0;
                let pred = st.ctw[h].predict();
                let loss = -pred[symbol].max(1e-9).log2();
                st.ctw[h].weight = (st.ctw[h].weight * (-eta * loss).exp()).max(1e-6);
                st.ctw[h].update(symbol);
                self.loss_sum[h] += loss;
                self.loss_n[h] += 1.0;
                if h == 0 {
                    st.last_symbol = symbol;
                    if symbol < 2 {
                        let pb = pred[symbol] / (pred[0] + pred[1]).max(1e-12);
                        self.bin_loss_sum += -pb.max(1e-9).log2();
                        self.bin_loss_n += 1.0;
                    }
                }
            }
        }
        // Keep the expert weights normalised.
        let wsum: f64 = st.ctw.iter().map(|c| c.weight).sum();
        if wsum > 0.0 {
            for ctw in st.ctw.iter_mut() {
                ctw.weight /= wsum;
            }
        }
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let (depth, deflate, g_ref, cost_flip) = (self.depth, self.deflate, self.g_ref, self.cost_flip);
        let st = self.states.entry(market).or_insert_with(|| MState::new(depth, deflate));
        if view.sigma.is_none() || st.prints < 30 || view.tau_s <= 0.0 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        // Horizon-weighted directional belief and compression gain.
        let (mut belief, mut gain, mut h_w, mut wsum) = (0.0, 0.0, 0.0, 0.0);
        let mut pi_old_side = 0.0;
        for (h, ctw) in st.ctw.iter().enumerate() {
            let pred = ctw.predict();
            let w = ctw.weight;
            belief += w * (pred[0] - pred[1]);
            gain += w * ctw.gain();
            h_w += w * HORIZONS[h] as f64;
            wsum += w;
            let old = if st.side > 0 { pred[0] } else if st.side < 0 { pred[1] } else { 0.0 };
            pi_old_side += w * old;
        }
        if wsum > 0.0 {
            belief /= wsum;
            gain /= wsum;
            h_w /= wsum;
            pi_old_side /= wsum;
        }
        st.belief_abs_ew = 0.95 * st.belief_abs_ew + 0.05 * belief.abs();
        // Expected gain of acting on the belief over the weighted horizon, in probability units.
        let e_move = (2.0 / std::f64::consts::PI).sqrt() * (h_w / view.tau_s.max(1.0)).sqrt() * view.gamma.max(1e-6);
        let expected = belief.abs() * e_move;
        let sign = if belief > 0.0 { 1 } else if belief < 0.0 { -1 } else { 0 };
        let acts = expected > cost_flip && sign != 0;
        let word;
        let mut flipped = false;
        let mut safety = 1.0;
        if st.side == 0 {
            if acts {
                st.side = sign;
                word = StateWord::Onset;
            } else {
                word = StateWord::Unknown;
            }
        } else if sign != 0 && sign != st.side {
            if acts {
                safety = (1.0 - pi_old_side).clamp(0.05, 1.0);
                st.side = sign;
                flipped = true;
                st.attempt = false;
                word = StateWord::ConfirmedReversal;
            } else {
                st.attempt = true;
                word = StateWord::ReversalAttempt;
            }
        } else if st.attempt && acts {
            st.attempt = false;
            word = StateWord::ResumedContinuation;
        } else if st.last_symbol == 2 && gain < 0.01 {
            word = StateWord::Pause;
        } else if st.paused && acts {
            word = StateWord::FalsePause;
        } else if belief.abs() < 0.05 && gain > 0.0 {
            word = StateWord::Exhaustion;
        } else if belief.abs() < 0.7 * st.belief_abs_ew {
            word = StateWord::Slowing;
        } else {
            word = StateWord::Continuation;
        }
        st.paused = word == StateWord::Pause;
        if flipped {
            self.flips += 1;
        }
        let conviction = (gain / g_ref).clamp(0.0, 1.0);
        Decision { signal: st.side as f64 * conviction.max(if st.side != 0 { 0.02 } else { 0.0 }), safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        let loss: Vec<f64> = (0..3).map(|h| if self.loss_n[h] > 0.0 { self.loss_sum[h] / self.loss_n[h] } else { 0.0 }).collect();
        serde_json::json!({
            "flips": self.flips,
            "mean_logloss_bits_by_horizon": loss,
            "symbols_by_horizon": self.loss_n,
            "log2_3": (3.0_f64).log2(),
            "binary_ud_logloss_bits_1s": if self.bin_loss_n > 0.0 { self.bin_loss_sum / self.bin_loss_n } else { 0.0 },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctw_predictions_normalise_and_learn_a_period() {
        let mut ctw = Ctw::new(8, 0.999);
        let p = ctw.predict();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!((p[0] - 1.0 / 3.0).abs() < 1e-9);
        // A deterministic period-3 sequence U D F U D F … must be compressed.
        for i in 0..600 {
            ctw.update(i % 3);
        }
        let next = ctw.predict();
        assert!(next[0] > 0.9, "after U D F … the next symbol is U: {next:?}");
        assert!(ctw.gain() > 0.5, "compression gain {}", ctw.gain());
    }

    #[test]
    fn ctw_stays_near_uniform_on_noise() {
        let mut ctw = Ctw::new(8, 0.999);
        let mut x: u64 = 12345;
        for _ in 0..3000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ctw.update((x % 3) as usize);
        }
        assert!(ctw.gain().abs() < 0.08, "gain on noise {}", ctw.gain());
    }
}
