//! Settlement values from CF Benchmarks prints.
//!
//! The value of a market closing at T is the simple average of the 60 one-second prints
//! with source time in `[T−60 s, T)`, rounded half-up to the market's decimals. A 15-minute
//! market's strike is the same average for its open time. (Both conventions were measured
//! in the Harvest bot: start-inclusive matched every window; end-inclusive did not.)

use std::collections::BTreeMap;

use crate::units::E10;

/// Prints of one index, keyed by source time.
#[derive(Debug, Default, Clone)]
pub struct IndexSeries {
    prints: BTreeMap<i64, E10>,
    pub duplicates: u64,
    /// The same source time arrived again with a different value.
    pub conflicts: u64,
}

impl IndexSeries {
    pub fn insert(&mut self, src_ms: i64, value: E10) -> bool {
        match self.prints.get(&src_ms) {
            Some(existing) => {
                if *existing == value {
                    self.duplicates += 1;
                } else {
                    self.conflicts += 1;
                }
                false
            }
            None => {
                self.prints.insert(src_ms, value);
                true
            }
        }
    }

    /// (count, sum) of prints in `[close − 60 s, close)`.
    pub fn window(&self, close_ms: i64) -> (i64, i128) {
        let mut count = 0_i64;
        let mut sum = 0_i128;
        for (_, value) in self.prints.range(close_ms - 60_000..close_ms) {
            count += 1;
            sum += i128::from(*value);
        }
        (count, sum)
    }

    /// (count, sum) of the prints in `[close − 60 s, close)` known by `until_ms` (source
    /// time ≤ `until_ms`).
    pub fn window_until(&self, close_ms: i64, until_ms: i64) -> (i64, i128) {
        let end = close_ms.min(until_ms.saturating_add(1));
        let mut count = 0_i64;
        let mut sum = 0_i128;
        if end > close_ms - 60_000 {
            for (_, value) in self.prints.range(close_ms - 60_000..end) {
                count += 1;
                sum += i128::from(*value);
            }
        }
        (count, sum)
    }

    /// The last print with source time ≤ `until_ms`.
    pub fn latest_until(&self, until_ms: i64) -> Option<(i64, E10)> {
        self.prints.range(..=until_ms).next_back().map(|(at, value)| (*at, *value))
    }

    /// The settlement value at `close_ms`, if all 60 prints are present.
    pub fn settlement(&self, close_ms: i64, decimals: u32) -> Option<E10> {
        let (count, sum) = self.window(close_ms);
        (count == 60).then(|| average_rounded(sum, count, decimals))
    }

    /// Prints in a range of source times (for the lock math and replay).
    pub fn range(&self, from_ms: i64, to_ms: i64) -> impl Iterator<Item = (&i64, &E10)> {
        self.prints.range(from_ms..to_ms)
    }

    pub fn len(&self) -> usize {
        self.prints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prints.is_empty()
    }

    /// Drops prints older than `before_ms` (bounded memory over long replays).
    pub fn prune_before(&mut self, before_ms: i64) {
        self.prints = self.prints.split_off(&before_ms);
    }
}

/// `sum / count`, rounded half-up to `decimals` (≤ 10), exactly.
pub fn average_rounded(sum: i128, count: i64, decimals: u32) -> E10 {
    let unit = 10_i128.pow(10 - decimals.min(10));
    let denominator = i128::from(count) * unit;
    // Prices are positive; floor((2·sum + den) / (2·den)) is half-up.
    let quotient = (2 * sum + denominator).div_euclid(2 * denominator);
    (quotient * unit) as E10
}

/// `sum / count`, truncated (toward zero) to `decimals` (≤ 10), exactly.
pub fn average_truncated(sum: i128, count: i64, decimals: u32) -> E10 {
    let unit = 10_i128.pow(10 - decimals.min(10));
    let denominator = i128::from(count) * unit;
    (sum.div_euclid(denominator) * unit) as E10
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::parse_e10;

    #[test]
    fn window_is_start_inclusive_and_rounds_half_up() {
        let close = 1_800_000_000_000;
        let mut series = IndexSeries::default();
        for second in 0..=61 {
            // seconds T−61 … T, value = index (1..=62)
            series.insert(close - 61_000 + second * 1000, parse_e10(&second.to_string()).unwrap());
        }
        // [T−60, T) holds values 1..=60 → mean 30.5.
        assert_eq!(series.window(close).0, 60);
        assert_eq!(series.settlement(close, 0), Some(parse_e10("31").unwrap()), "30.5 rounds half-up to 31");
        assert_eq!(series.settlement(close, 1), Some(parse_e10("30.5").unwrap()));
        assert!(!series.insert(close, 1), "duplicate source time");
        assert_eq!(series.conflicts, 1);
        assert_eq!(average_rounded(i128::from(parse_e10("84.18705").unwrap()), 1, 4), parse_e10("84.1871").unwrap());
        assert_eq!(average_rounded(i128::from(parse_e10("84.18704999").unwrap()), 1, 4), parse_e10("84.187").unwrap());
    }
}
