//! Turn detector 7: irreversibility engine.
//!
//! Ordinal patterns of three consecutive path values; the Kullback–Leibler divergence
//! between the pattern distribution and its time reverse is a lower bound on the entropy
//! production (Roldán & Parrondo); its signed version over the monotone patterns is the
//! direction of the irreversible flow. Window chosen sequentially: the shortest window
//! at which the divergence is significant.

use std::collections::{HashMap, VecDeque};

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

const WINDOWS: [usize; 4] = [30, 60, 120, 240];
// Pattern codes by shape: 0 = up-up, 1 = down-down, 2 = up-down ending above the start,
// 4 = up-down ending below the start, 3 = down-up ending below the start, 5 = down-up ending
// above the start, 6 = flat/tied. Reading a shape backwards in time: up-up ↔ down-down;
// up-down ending above ↔ up-down ending below (2 ↔ 4); down-up ending below ↔ down-up ending
// above (3 ↔ 5). (The unit test below checks the table against the pattern function.)
const REVERSE: [usize; 6] = [1, 0, 4, 5, 2, 3];
const CHI2_95_3: f64 = 7.815;

#[derive(Clone)]
struct MState {
    y: f64,
    vals: VecDeque<f64>,
    patterns: VecDeque<usize>,
    counts: [[f64; 7]; 4],
    side: i64,
    attempt: bool,
    prints: u64,
}

impl Default for MState {
    fn default() -> Self {
        Self { y: 0.0, vals: VecDeque::new(), patterns: VecDeque::new(), counts: [[0.0; 7]; 4], side: 0, attempt: false, prints: 0 }
    }
}

pub struct Eng7 {
    c_flat: f64,
    d_ref: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    sig_windows: [u64; 4],
}

fn pattern(a: f64, b: f64, c: f64, flat: f64) -> usize {
    let ab = b - a;
    let bc = c - b;
    if ab.abs() < flat || bc.abs() < flat {
        return 6;
    }
    match (ab > 0.0, bc > 0.0, c > a) {
        (true, true, _) => 0,      // up-up
        (false, false, _) => 1,    // down-down
        (true, false, true) => 2,  // up then down, ends above the start
        (true, false, false) => 4, // up then down, ends below the start
        (false, true, false) => 3, // down then up, ends below the start
        (false, true, true) => 5,  // down then up, ends above the start
    }
}

impl Eng7 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self { c_flat: params.f64("c_flat", 0.3)?, d_ref: params.f64("d_ref", 0.1)?, states: HashMap::new(), flips: 0, sig_windows: [0; 4] })
    }

    /// (D, J) for window index w.
    fn divergence(counts: &[f64; 7], n: f64) -> (f64, f64) {
        if n < 10.0 {
            return (0.0, 0.0);
        }
        let mut d = 0.0;
        let mut j = 0.0;
        for p in 0..6 {
            let pp = (counts[p] + 0.5) / (n + 3.0);
            let pr = (counts[REVERSE[p]] + 0.5) / (n + 3.0);
            let term = pp * (pp / pr).ln();
            d += term;
            if p == 0 {
                j += term;
            } else if p == 1 {
                j -= term;
            }
        }
        (d.max(0.0), j)
    }
}

impl Engine for Eng7 {
    fn name(&self) -> &'static str {
        "eng7-irreversibility"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, u: f64) {
        let flat = self.c_flat;
        let st = self.states.entry(market).or_default();
        if view.sigma.is_none() {
            return;
        }
        st.prints += 1;
        st.y += u;
        st.vals.push_back(st.y);
        while st.vals.len() > 3 {
            st.vals.pop_front();
        }
        if st.vals.len() < 3 {
            return;
        }
        let p = pattern(st.vals[0], st.vals[1], st.vals[2], flat);
        st.patterns.push_back(p);
        for (w, &n) in WINDOWS.iter().enumerate() {
            st.counts[w][p] += 1.0;
            if st.patterns.len() > n {
                let out = st.patterns[st.patterns.len() - 1 - n];
                st.counts[w][out] -= 1.0;
            }
        }
        while st.patterns.len() > WINDOWS[3] + 1 {
            st.patterns.pop_front();
        }
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let d_ref = self.d_ref;
        let st = self.states.entry(market).or_default();
        if view.sigma.is_none() || st.patterns.len() < 10 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        // The shortest significant window.
        let mut chosen: Option<(usize, f64, f64)> = None;
        let mut d_long = 0.0;
        let mut j_long = 0.0;
        for (w, &n) in WINDOWS.iter().enumerate() {
            let avail = st.patterns.len().min(n) as f64;
            let non_flat: f64 = st.counts[w][..6].iter().sum();
            let (d, j) = Self::divergence(&st.counts[w], non_flat);
            let threshold = CHI2_95_3 / (2.0 * non_flat.max(1.0));
            if w == 2 {
                d_long = d;
                j_long = j;
            }
            if avail >= n as f64 * 0.8 && d > threshold && chosen.is_none() {
                chosen = Some((w, d, j));
            }
        }
        let word;
        let mut flipped = false;
        let mut signal;
        match chosen {
            None => {
                let flat_share = st.counts[1][6] / (st.patterns.len().min(60) as f64).max(1.0);
                word = if flat_share > 0.5 { StateWord::Pause } else if st.attempt { StateWord::FalsePause } else { StateWord::Exhaustion };
                signal = st.side as f64 * 0.02;
            }
            Some((w, d, j)) => {
                self.sig_windows[w] += 1;
                let sign = if j > 0.0 { 1 } else if j < 0.0 { -1 } else { 0 };
                let conviction = (d / d_ref).min(1.0);
                if sign == 0 {
                    word = StateWord::Slowing;
                    signal = st.side as f64 * conviction.min(0.2);
                } else if st.side == 0 {
                    st.side = sign;
                    word = StateWord::Onset;
                    signal = sign as f64 * conviction;
                } else if sign != st.side {
                    // Confirmed at window ≥ 60, an attempt at 30 only.
                    if w >= 1 {
                        st.side = sign;
                        flipped = true;
                        st.attempt = false;
                        word = StateWord::ConfirmedReversal;
                        signal = sign as f64 * conviction;
                    } else {
                        st.attempt = true;
                        word = StateWord::ReversalAttempt;
                        signal = st.side as f64 * 0.1;
                    }
                } else if st.attempt {
                    st.attempt = false;
                    word = StateWord::ResumedContinuation;
                    signal = sign as f64 * conviction;
                } else if d < d_long * 0.5 && j_long.signum() == j.signum() {
                    word = StateWord::Slowing;
                    signal = sign as f64 * conviction;
                } else {
                    word = StateWord::Continuation;
                    signal = sign as f64 * conviction;
                }
            }
        }
        if flipped {
            self.flips += 1;
        }
        let safety = (1.0 - (d_long / d_ref).min(1.0)).clamp(0.05, 1.0);
        if st.side != 0 && signal == 0.0 {
            signal = st.side as f64 * 0.02;
        }
        Decision { signal, safety, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({"flips": self.flips, "significant_by_window": self.sig_windows})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_patterns_pair_under_time_reversal() {
        // Rising 123 reverses to falling 321.
        assert_eq!(pattern(0.0, 1.0, 2.0, 0.1), 0);
        assert_eq!(pattern(2.0, 1.0, 0.0, 0.1), 1);
        // Every shape read backwards in time must land on its REVERSE partner.
        let shapes: [[f64; 3]; 6] = [[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 2.0, 0.0], [1.0, 0.0, 2.0], [2.0, 0.0, 1.0]];
        for s in shapes {
            let forward = pattern(s[0], s[1], s[2], 0.1);
            let backward = pattern(s[2], s[1], s[0], 0.1);
            assert_eq!(REVERSE[forward], backward, "shape {s:?}: forward {forward}, backward {backward}");
            assert_eq!(REVERSE[REVERSE[forward]], forward);
        }
        let seen: std::collections::BTreeSet<usize> = shapes.iter().map(|s| pattern(s[0], s[1], s[2], 0.1)).collect();
        assert_eq!(seen.len(), 6, "the six shapes get six distinct codes");
        assert_eq!(pattern(0.0, 0.05, 1.0, 0.1), 6);
    }

    #[test]
    fn divergence_is_zero_for_symmetric_counts_and_signed_for_a_trend() {
        let sym = [10.0, 10.0, 5.0, 5.0, 5.0, 5.0, 0.0];
        let (d, j) = Eng7::divergence(&sym, 40.0);
        assert!(d.abs() < 1e-9 && j.abs() < 1e-9);
        let up = [30.0, 5.0, 5.0, 5.0, 5.0, 5.0, 0.0];
        let (d, j) = Eng7::divergence(&up, 55.0);
        assert!(d > 0.1 && j > 0.0, "d {d} j {j}");
    }
}
