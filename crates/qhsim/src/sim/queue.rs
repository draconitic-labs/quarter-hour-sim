//! Queue-position models for a simulated resting order.
//!
//! Kalshi's public feed is aggregate (L2): it says how much rests at a price, not in what
//! order. A simulated order joins the back of its level on acceptance, so the volume ahead
//! of it starts at the displayed size. From then on:
//!
//! - **Trades** at the level consume the queue from the front. In this data a trade's book
//!   reduction arrives in the same millisecond just before the trade print (97.3% exact
//!   match on 5.07 M trade groups, `qhsim store verify`), so the engine holds each
//!   reduction until the millisecond is over and lets matching trades claim it first. Only
//!   what no trade claims is treated as a cancellation — no reduction advances the queue
//!   twice (HftBacktest's probabilistic model does the same subtraction).
//! - **Cancellations** are ambiguous: the cancelled contracts may have been ahead of the
//!   order or behind it. The models below are the allocation rules of Rigtorp's estimator
//!   as implemented in HftBacktest (`models/queue.rs`): with A ahead and B behind, the
//!   expected share ahead is f(A) / (f(A) + f(B)).
//! - The estimate never exceeds the displayed size (a shrinking level proves those
//!   contracts left).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum QueueModel {
    /// Cancellations never move the order forward (HftBacktest's risk-averse model).
    RiskAverse,
    /// f(x) = x: cancellations are spread in proportion to the volume ahead and behind.
    Linear,
    /// f(x) = xⁿ (n > 1 puts cancellations further back, n < 1 further forward).
    Power(f64),
    /// f(x) = ln(1 + x).
    Log,
    /// Every cancellation is ahead of the order (an upper bound on fills).
    Optimistic,
}

impl QueueModel {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "risk-averse" => Some(QueueModel::RiskAverse),
            "linear" => Some(QueueModel::Linear),
            "log" => Some(QueueModel::Log),
            "optimistic" => Some(QueueModel::Optimistic),
            _ => text.strip_prefix("power").and_then(|n| n.parse::<f64>().ok()).filter(|n| *n > 0.0).map(QueueModel::Power),
        }
    }

    pub fn label(self) -> String {
        match self {
            QueueModel::RiskAverse => "risk-averse".into(),
            QueueModel::Linear => "linear".into(),
            QueueModel::Power(n) => format!("power{n}"),
            QueueModel::Log => "log".into(),
            QueueModel::Optimistic => "optimistic".into(),
        }
    }

    /// Expected share of `cancelled` volume that was ahead of the order, given `ahead`
    /// and `behind` (both in contracts, before the cancellation).
    pub fn share_ahead(self, ahead: f64, behind: f64) -> f64 {
        let ahead = ahead.max(0.0);
        let behind = behind.max(0.0);
        let weigh = |f: &dyn Fn(f64) -> f64| {
            let (a, b) = (f(ahead), f(behind));
            if a + b <= 0.0 {
                0.0
            } else {
                a / (a + b)
            }
        };
        match self {
            QueueModel::RiskAverse => 0.0,
            QueueModel::Optimistic => 1.0,
            QueueModel::Linear => weigh(&|x| x),
            QueueModel::Power(n) => weigh(&|x| x.powf(n)),
            QueueModel::Log => weigh(&|x| (1.0 + x).ln()),
        }
    }

    /// New volume ahead after `cancelled` contracts left a level that now displays
    /// `level_now` (others only). `ahead` is the estimate before.
    pub fn after_cancel(self, ahead: f64, cancelled: f64, level_now: f64) -> f64 {
        let level_before = level_now + cancelled;
        let behind = (level_before - ahead).max(0.0);
        let advanced = cancelled * self.share_ahead(ahead, behind);
        (ahead - advanced).clamp(0.0, level_now.max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rigtorps_linear_example() {
        // A = 100 ahead, B = 50 behind, 15 cancelled → expected 10 of them ahead.
        let model = QueueModel::Linear;
        assert!((model.share_ahead(100.0, 50.0) - 2.0 / 3.0).abs() < 1e-12);
        assert!((model.after_cancel(100.0, 15.0, 135.0) - 90.0).abs() < 1e-9);
    }

    #[test]
    fn bounds_and_caps() {
        // Risk-averse never advances, but the displayed size caps the estimate.
        assert_eq!(QueueModel::RiskAverse.after_cancel(100.0, 15.0, 135.0), 100.0);
        assert_eq!(QueueModel::RiskAverse.after_cancel(100.0, 60.0, 40.0), 40.0);
        // Optimistic: all cancellations were ahead.
        assert_eq!(QueueModel::Optimistic.after_cancel(100.0, 15.0, 135.0), 85.0);
        // At the front nothing changes.
        assert_eq!(QueueModel::Linear.after_cancel(0.0, 10.0, 50.0), 0.0);
        // A power above 1 moves less than linear when more is ahead than behind... and
        // the log weighting sits between.
        let linear = QueueModel::Linear.after_cancel(10.0, 5.0, 25.0);
        let power2 = QueueModel::Power(2.0).after_cancel(10.0, 5.0, 25.0);
        assert!(power2 > linear, "{power2} vs {linear}: with A < B, x² puts more of the cancel behind");
        assert_eq!(QueueModel::parse("power2"), Some(QueueModel::Power(2.0)));
        assert_eq!(QueueModel::parse("risk-averse"), Some(QueueModel::RiskAverse));
    }
}
