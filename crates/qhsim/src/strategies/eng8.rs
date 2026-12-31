//! Turn detector 8: receding-horizon control engine.
//!
//! The contract's fair probability p (the lock math's P(YES), the mid when it is not
//! available) is modelled as Δp = κ (m − p) + b + ε with a slow exponential centre m and
//! (κ, b) by recursive least squares with forgetting; the parameter covariance carries the
//! forecast uncertainty. Every second the engine solves, by dynamic programming over 21
//! position levels, the plan that maximises expected harvest minus trade costs minus a
//! variance penalty over a horizon of up to 120 s, with the close as the terminal
//! condition, and executes only the plan's first step.

use std::collections::{HashMap, VecDeque};

use super::{
    harvest::{Decision, Engine, PathView, StateWord},
    Params,
};
use crate::sim::types::MarketId;

const LEVELS: usize = 21;

#[derive(Clone)]
struct MState {
    p_prev: Option<f64>,
    m: f64,
    theta: [f64; 2],
    cov: [[f64; 2]; 2],
    sig2: f64,
    t_m: f64,
    dev_prev: f64,
    last_cross: Option<f64>,
    intervals: VecDeque<f64>,
    q0: f64,
    plan_prev: Vec<f64>,
    attempt: bool,
    paused: bool,
    pred_next: Option<f64>,
    prints: u64,
    /// Last plan time; the plan is reused until step_s has passed (design: re-plan every Δ).
    last_plan_ms: i64,
    word_prev: StateWord,
}

impl MState {
    fn new(t_m: f64) -> Self {
        Self {
            p_prev: None,
            m: 0.5,
            theta: [0.0, 0.0],
            cov: [[1.0, 0.0], [0.0, 1.0]],
            sig2: 1e-4,
            t_m,
            dev_prev: 0.0,
            last_cross: None,
            intervals: VecDeque::new(),
            q0: 0.0,
            plan_prev: Vec::new(),
            attempt: false,
            paused: false,
            pred_next: None,
            prints: 0,
            last_plan_ms: 0,
            word_prev: StateWord::Unknown,
        }
    }
}

pub struct Eng8 {
    step_s: f64,
    horizon_s: f64,
    forget: f64,
    t_m_init: f64,
    budget: f64,
    maker_cost: f64,
    lock_p: f64,
    states: HashMap<MarketId, MState>,
    flips: u64,
    plans: u64,
    sse: f64,
    sst: f64,
    dp_mean: f64,
    n_pred: f64,
}

impl Eng8 {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        Ok(Self {
            step_s: params.f64("step_s", 5.0)?,
            horizon_s: params.f64("horizon_s", 120.0)?,
            forget: params.f64("forget", 0.995)?,
            t_m_init: params.f64("t_m_init", 120.0)?,
            budget: params.f64("budget", 2.0)?,
            maker_cost: params.f64("maker_cost", 0.01)?,
            lock_p: params.f64("lock_p", 0.985)?,
            states: HashMap::new(),
            flips: 0,
            plans: 0,
            sse: 0.0,
            sst: 0.0,
            dp_mean: 0.0,
            n_pred: 0.0,
        })
    }

    /// Solve the plan; returns the position path (units of Q, in [−1, 1]) of length n.
    fn solve(q0: f64, de: &[f64], var: &[f64], c_unit: f64, lambda_r: f64, terminal: impl Fn(f64) -> f64) -> Vec<f64> {
        let n = de.len();
        let level = |i: usize| (i as f64 - 10.0) / 10.0;
        let i0 = ((q0 * 10.0).round() as i64 + 10).clamp(0, 20) as usize;
        let mut value = vec![f64::NEG_INFINITY; LEVELS];
        value[i0] = 0.0;
        let mut back: Vec<[usize; LEVELS]> = Vec::with_capacity(n);
        for k in 0..n {
            let mut next = vec![f64::NEG_INFINITY; LEVELS];
            let mut arg = [0usize; LEVELS];
            for i in 0..LEVELS {
                let q = level(i);
                let gain = q * de[k] - 0.5 * lambda_r * q * q * var[k];
                let mut best = f64::NEG_INFINITY;
                let mut best_j = i;
                for j in 0..LEVELS {
                    if value[j] == f64::NEG_INFINITY {
                        continue;
                    }
                    let v = value[j] - c_unit * (q - level(j)).abs();
                    if v > best {
                        best = v;
                        best_j = j;
                    }
                }
                next[i] = best + gain;
                arg[i] = best_j;
            }
            back.push(arg);
            value = next;
        }
        // Terminal cost and backtracking.
        let mut best_i = 0;
        let mut best = f64::NEG_INFINITY;
        for i in 0..LEVELS {
            let v = value[i] - terminal(level(i));
            if v > best {
                best = v;
                best_i = i;
            }
        }
        let mut path = vec![0.0; n];
        let mut i = best_i;
        for k in (0..n).rev() {
            path[k] = level(i);
            i = back[k][i];
        }
        path
    }
}

impl Engine for Eng8 {
    fn name(&self) -> &'static str {
        "eng8-mpc"
    }

    fn on_print(&mut self, market: MarketId, view: &PathView, _u: f64) {
        let (forget, t_m_init) = (self.forget, self.t_m_init);
        let Some(p) = view.p_fair.or(view.mid) else { return };
        let st = self.states.entry(market).or_insert_with(|| MState::new(t_m_init));
        st.prints += 1;
        let t = view.now_ms as f64 / 1000.0;
        if st.prints == 1 {
            st.m = p;
        }
        if let Some(pp) = st.p_prev {
            let dp = p - pp;
            // Forecast skill of the previous one-step prediction.
            if let Some(pred) = st.pred_next {
                self.n_pred += 1.0;
                self.dp_mean += (dp - self.dp_mean) / self.n_pred;
                self.sse += (dp - pred).powi(2);
                self.sst += (dp - self.dp_mean).powi(2);
            }
            let x = [st.m - pp, 1.0];
            let pred = st.theta[0] * x[0] + st.theta[1] * x[1];
            let err = dp - pred;
            let px = [st.cov[0][0] * x[0] + st.cov[0][1] * x[1], st.cov[1][0] * x[0] + st.cov[1][1] * x[1]];
            let denom = forget + x[0] * px[0] + x[1] * px[1];
            if denom.abs() > 1e-12 {
                let k = [px[0] / denom, px[1] / denom];
                st.theta[0] = (st.theta[0] + k[0] * err).clamp(-1.0, 1.0);
                st.theta[1] += k[1] * err;
                let mut nc = st.cov;
                for r in 0..2 {
                    for c in 0..2 {
                        nc[r][c] = (st.cov[r][c] - k[r] * (x[0] * st.cov[0][c] + x[1] * st.cov[1][c])) / forget;
                    }
                }
                st.cov = nc;
            }
            st.sig2 = 0.98 * st.sig2 + 0.02 * err * err;
        }
        // The slow centre and its swing period (zero crossings of p − m).
        let dev = p - st.m;
        if st.prints > 2 && (dev > 0.0) != (st.dev_prev > 0.0) {
            if let Some(last) = st.last_cross {
                let interval = t - last;
                if interval >= 2.0 {
                    st.intervals.push_back(interval);
                    while st.intervals.len() > 7 {
                        st.intervals.pop_front();
                    }
                    let mut sorted: Vec<f64> = st.intervals.iter().copied().collect();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    st.t_m = (0.7 * st.t_m + 0.3 * 2.0 * sorted[sorted.len() / 2]).clamp(30.0, 600.0);
                }
            }
            st.last_cross = Some(t);
        }
        st.dev_prev = dev;
        st.m += (p - st.m) / st.t_m;
        st.p_prev = Some(p);
        // The one-step forecast to be scored on the next print.
        st.pred_next = Some(st.theta[0] * (st.m - p) + st.theta[1]);
    }

    fn decide(&mut self, market: MarketId, view: &PathView) -> Decision {
        let (step_s, horizon_s, budget, maker_cost, lock_p, t_m_init) = (self.step_s, self.horizon_s, self.budget, self.maker_cost, self.lock_p, self.t_m_init);
        let Some(p_now) = view.p_fair.or(view.mid) else {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        };
        let st = self.states.entry(market).or_insert_with(|| MState::new(t_m_init));
        if st.prints < 10 || view.tau_s <= 0.0 {
            return Decision { signal: 0.0, safety: 1.0, state: StateWord::Unknown };
        }
        // Between plan times the previous plan stands (smoke fix: the DP was solved on every event).
        if st.last_plan_ms != 0 && view.now_ms - st.last_plan_ms < (step_s * 1000.0) as i64 && !st.plan_prev.is_empty() {
            return Decision { signal: st.q0.clamp(-1.0, 1.0), safety: 1.0, state: st.word_prev };
        }
        // Expected price path and forecast variance per plan step.
        let h = horizon_s.min(view.tau_s).max(step_s);
        let n = ((h / step_s).floor() as usize).max(1);
        let (kappa, b) = (st.theta[0], st.theta[1]);
        let se_b2 = (st.cov[1][1] * st.sig2).max(0.0);
        let mut de = Vec::with_capacity(n);
        let mut var = Vec::with_capacity(n);
        let (mut p, mut m) = (p_now, st.m);
        for k in 1..=n {
            let start = p;
            for _ in 0..(step_s.round() as usize).max(1) {
                p += kappa * (m - p) + b;
                m += (p - m) / st.t_m;
            }
            p = p.clamp(0.0, 1.0);
            de.push(p - start);
            let secs = k as f64 * step_s;
            var.push(st.sig2 * secs + se_b2 * secs * secs);
        }
        // Trade cost per unit position change, in probability units: the cheaper mode.
        let fee = 0.07 * p_now * (1.0 - p_now);
        let half_spread = match (view.bid, view.ask) {
            (Some((bid, _)), Some((ask, _))) => (ask as f64 - bid as f64) / 10_000.0 / 2.0,
            _ => 0.02,
        };
        let taker_cost = half_spread + fee;
        let c_unit = maker_cost.min(taker_cost);
        let lambda_r = 1.0 / budget.max(0.01);
        let reaches_close = n as f64 * step_s >= view.tau_s - step_s;
        let p_end = p;
        let terminal = move |q: f64| -> f64 {
            if !reaches_close {
                return 0.0;
            }
            let favoured = (q > 0.0 && p_end >= lock_p) || (q < 0.0 && p_end <= 1.0 - lock_p);
            if favoured { 0.0 } else { q.abs() * taker_cost }
        };
        let plan = Self::solve(st.q0, &de, &var, c_unit, lambda_r, terminal);
        self.plans += 1;
        let q1 = plan[0];
        let old_sign = if st.q0 > 0.0 { 1 } else if st.q0 < 0.0 { -1 } else { 0 };
        let new_sign = if q1 > 0.0 { 1 } else if q1 < 0.0 { -1 } else { 0 };
        // Read the state word from the plan.
        let crosses_zero = plan.iter().any(|q| q.signum() != q1.signum() && *q != 0.0);
        let constant = plan.iter().all(|q| (q - st.q0).abs() < 1e-9);
        let shrinks = plan.last().map(|q| q.abs() < q1.abs()).unwrap_or(false);
        let holds_side = plan.iter().filter(|q| q.signum() == q1.signum() && **q != 0.0).count() * 2 > plan.len();
        let word;
        let mut flipped = false;
        if old_sign == 0 && new_sign != 0 {
            word = StateWord::Onset;
        } else if new_sign != 0 && new_sign != old_sign {
            flipped = true;
            st.attempt = false;
            word = StateWord::ConfirmedReversal;
        } else if constant {
            word = StateWord::Pause;
        } else if st.paused && !constant && new_sign == old_sign {
            word = StateWord::FalsePause;
        } else if crosses_zero && !holds_side {
            word = StateWord::Exhaustion;
        } else if crosses_zero {
            st.attempt = true;
            word = StateWord::ReversalAttempt;
        } else if st.attempt {
            st.attempt = false;
            word = StateWord::ResumedContinuation;
        } else if shrinks {
            word = StateWord::Slowing;
        } else {
            word = StateWord::Continuation;
        }
        st.paused = constant;
        st.plan_prev = plan;
        st.q0 = q1;
        st.last_plan_ms = view.now_ms;
        st.word_prev = word;
        if flipped {
            self.flips += 1;
        }
        // The plan already contains size; the executor's safety factor is left at one.
        Decision { signal: q1.clamp(-1.0, 1.0), safety: 1.0, state: word }
    }

    fn forget(&mut self, market: MarketId) {
        self.states.remove(&market);
    }

    fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "flips": self.flips,
            "plans": self.plans,
            "one_step_forecast_r2": if self.sst > 0.0 { 1.0 - self.sse / self.sst } else { 0.0 },
            "forecasts_scored": self.n_pred,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_rides_a_drift_and_stays_put_without_one() {
        let de = vec![0.01; 12];
        let var = vec![1e-4; 12];
        let plan = Eng8::solve(0.0, &de, &var, 0.005, 0.5, |_| 0.0);
        assert!(plan[0] > 0.0, "positive expected moves → long at step 1: {plan:?}");
        let flat = Eng8::solve(0.0, &vec![0.0; 12], &var, 0.005, 0.5, |_| 0.0);
        assert!(flat.iter().all(|q| *q == 0.0), "no expected move → no trade: {flat:?}");
        let down = Eng8::solve(0.5, &vec![-0.01; 12], &var, 0.005, 0.5, |_| 0.0);
        assert!(down[0] < 0.0, "negative expected moves from a long → flip: {down:?}");
    }

    #[test]
    fn terminal_cost_closes_an_unfavoured_position() {
        let de = vec![0.0; 4];
        let var = vec![1e-4; 4];
        let plan = Eng8::solve(1.0, &de, &var, 0.001, 0.5, |q| q.abs() * 0.05);
        assert_eq!(*plan.last().unwrap(), 0.0, "unfavoured at the close → flat: {plan:?}");
    }
}
