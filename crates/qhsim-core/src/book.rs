//! Aggregate (L2) order book of one binary market, in YES-price terms.
//!
//! Kalshi's feed (subscribed with `use_yes_price: true`, as every recording here was)
//! sends two sides: `yes` = YES bids, `no` = resting NO bids expressed as YES asks (a NO
//! bid at q is a YES ask at 1 − q, already converted by Kalshi). So a taker buying YES at
//! p consumes the `no` side at p. The book keeps both sides in YES pips:
//! `bids` ascending (best = last), `asks` ascending (best = first). Levels are sorted
//! vectors: books have tens of levels, so this is both compact and fast.

use serde::{Deserialize, Serialize};

use crate::units::{Px, Qty};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Side {
    /// YES bids (`yes` in the feed).
    Bid,
    /// YES asks (`no` in the feed with `use_yes_price`).
    Ask,
}

impl Side {
    pub fn from_feed(side: &str) -> Option<Self> {
        match side {
            "yes" => Some(Side::Bid),
            "no" => Some(Side::Ask),
            _ => None,
        }
    }

    pub fn opposite(self) -> Self {
        match self {
            Side::Bid => Side::Ask,
            Side::Ask => Side::Bid,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BookError {
    /// A delta took a level below zero (the level is clamped to zero).
    Negative { side: Side, px: Px, result: Qty },
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Book {
    pub bids: Vec<(Px, Qty)>,
    pub asks: Vec<(Px, Qty)>,
}

impl Book {
    /// Replaces the book with a snapshot (levels in any order; zero levels dropped).
    pub fn set(&mut self, bids: &[(Px, Qty)], asks: &[(Px, Qty)]) {
        self.bids = normalized(bids);
        self.asks = normalized(asks);
    }

    fn levels(&mut self, side: Side) -> &mut Vec<(Px, Qty)> {
        match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        }
    }

    pub fn side(&self, side: Side) -> &[(Px, Qty)] {
        match side {
            Side::Bid => &self.bids,
            Side::Ask => &self.asks,
        }
    }

    /// Applies a size change at one level. Returns an error (after clamping) if the
    /// level would go negative — a sign of a lost message or a bad reconstruction.
    pub fn apply(&mut self, side: Side, px: Px, delta: Qty) -> Result<(), BookError> {
        let levels = self.levels(side);
        match levels.binary_search_by_key(&px, |(level, _)| *level) {
            Ok(index) => {
                let result = levels[index].1 + delta;
                if result > 0 {
                    levels[index].1 = result;
                } else {
                    levels.remove(index);
                    if result < 0 {
                        return Err(BookError::Negative { side, px, result });
                    }
                }
            }
            Err(index) => {
                if delta > 0 {
                    levels.insert(index, (px, delta));
                } else if delta < 0 {
                    return Err(BookError::Negative { side, px, result: delta });
                }
            }
        }
        Ok(())
    }

    pub fn best_bid(&self) -> Option<(Px, Qty)> {
        self.bids.last().copied()
    }

    pub fn best_ask(&self) -> Option<(Px, Qty)> {
        self.asks.first().copied()
    }

    pub fn best(&self, side: Side) -> Option<(Px, Qty)> {
        match side {
            Side::Bid => self.best_bid(),
            Side::Ask => self.best_ask(),
        }
    }

    /// Size resting at exactly `px` on `side`.
    pub fn qty_at(&self, side: Side, px: Px) -> Qty {
        let levels = self.side(side);
        levels.binary_search_by_key(&px, |(level, _)| *level).map(|index| levels[index].1).unwrap_or(0)
    }

    /// Best bid at or above best ask.
    pub fn is_crossed(&self) -> bool {
        matches!((self.best_bid(), self.best_ask()), (Some((bid, _)), Some((ask, _))) if bid >= ask)
    }

    /// Mid in pips (None unless both sides exist).
    pub fn mid(&self) -> Option<f64> {
        Some((self.best_bid()?.0 + self.best_ask()?.0) as f64 / 2.0)
    }

    pub fn is_empty(&self) -> bool {
        self.bids.is_empty() && self.asks.is_empty()
    }

    /// Size available to a taker buying YES up to `limit` (asks ≤ limit), or selling YES
    /// down to `limit` (bids ≥ limit).
    pub fn depth_through(&self, taker_buys_yes: bool, limit: Px) -> Qty {
        if taker_buys_yes {
            self.asks.iter().take_while(|(px, _)| *px <= limit).map(|(_, qty)| qty).sum()
        } else {
            self.bids.iter().rev().take_while(|(px, _)| *px >= limit).map(|(_, qty)| qty).sum()
        }
    }
}

fn normalized(levels: &[(Px, Qty)]) -> Vec<(Px, Qty)> {
    let mut out: Vec<(Px, Qty)> = levels.iter().copied().filter(|(_, qty)| *qty > 0).collect();
    out.sort_unstable_by_key(|(px, _)| *px);
    // A repeated price in a snapshot is summed (never seen; defensive).
    out.dedup_by(|later, earlier| {
        if later.0 == earlier.0 {
            earlier.1 += later.1;
            true
        } else {
            false
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deltas_maintain_sorted_levels_and_best_prices() {
        let mut book = Book::default();
        book.set(&[(4800, 1000), (4700, 500), (10, 99)], &[(5300, 200), (9990, 1)]);
        assert_eq!(book.best_bid(), Some((4800, 1000)));
        assert_eq!(book.best_ask(), Some((5300, 200)));
        book.apply(Side::Ask, 5100, 50).unwrap();
        assert_eq!(book.best_ask(), Some((5100, 50)));
        book.apply(Side::Ask, 5100, -50).unwrap();
        assert_eq!(book.best_ask(), Some((5300, 200)));
        assert_eq!(book.qty_at(Side::Bid, 4700), 500);
        assert!(!book.is_crossed());
        book.apply(Side::Bid, 5300, 1).unwrap();
        assert!(book.is_crossed());
        assert_eq!(book.depth_through(true, 9990), 201);
        assert_eq!(book.depth_through(false, 4700), 1501);
    }

    #[test]
    fn negative_levels_are_reported_and_clamped() {
        let mut book = Book::default();
        book.set(&[(4800, 100)], &[]);
        assert!(matches!(book.apply(Side::Bid, 4800, -150), Err(BookError::Negative { result: -50, .. })));
        assert_eq!(book.qty_at(Side::Bid, 4800), 0);
        assert!(book.apply(Side::Bid, 4000, -1).is_err());
    }
}
