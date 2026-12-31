//! Shared ladder machinery: every market settling on the same coin and close is a bet on
//! one number V (the 60-print average, rounded to the market's decimals), so each YES is
//! the indicator of an interval of V on the decimal grid. Groups markets by (coin, close),
//! turns rules into intervals, and builds the directional ladder's survival function
//! F(x) = P(V ≥ x) from quoted mids.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};

use qhsim_core::{
    book::Book,
    market::{Family, Rule},
    units::{Px, E10},
};

use crate::sim::{strategy::Ctx, types::MarketId};

/// YES pays iff lo ≤ V ≤ hi (None = unbounded).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub lo: Option<E10>,
    pub hi: Option<E10>,
}

impl Interval {
    /// `unit` is one step of the settlement grid (10^(10 − decimals)).
    pub fn from_rule(rule: Rule, unit: E10) -> Interval {
        match rule {
            Rule::AtLeast(k) => Interval { lo: Some(k), hi: None },
            Rule::Above(k) => Interval { lo: Some(k + unit), hi: None },
            Rule::Below(k) => Interval { lo: None, hi: Some(k - unit) },
            Rule::AtMost(k) => Interval { lo: None, hi: Some(k) },
            Rule::Between(a, b) => Interval { lo: Some(a), hi: Some(b) },
        }
    }

    /// self ⊇ other: whenever other pays, self pays.
    pub fn contains(&self, other: &Interval) -> bool {
        let lo_ok = match (self.lo, other.lo) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(a), Some(b)) => a <= b,
        };
        let hi_ok = match (self.hi, other.hi) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(a), Some(b)) => a >= b,
        };
        lo_ok && hi_ok
    }

    pub fn is_upper_tail(&self) -> bool {
        self.lo.is_some() && self.hi.is_none()
    }

    pub fn is_lower_tail(&self) -> bool {
        self.lo.is_none() && self.hi.is_some()
    }

    pub fn is_bounded(&self) -> bool {
        self.lo.is_some() && self.hi.is_some()
    }
}

pub fn unit_of(decimals: u32) -> E10 {
    10_i64.pow(10 - decimals.min(10))
}

/// Markets grouped by (coin, close): one settlement value per group.
#[derive(Default)]
pub struct Groups {
    by_key: HashMap<(String, i64), Vec<MarketId>>,
    key_of: HashMap<MarketId, (String, i64)>,
    seen: HashSet<MarketId>,
}

impl Groups {
    /// Registers a market the first time it is seen; returns its group key if it has a
    /// coin and a close.
    pub fn add(&mut self, ctx: &Ctx, market: MarketId) -> Option<(String, i64)> {
        if let Some(key) = self.key_of.get(&market) {
            return Some(key.clone());
        }
        if !self.seen.insert(market) {
            return None;
        }
        let meta = ctx.meta(market);
        if meta.coin.is_empty() {
            return None;
        }
        let close = meta.close_ms?;
        let key = (meta.coin.clone(), close);
        self.by_key.entry(key.clone()).or_default().push(market);
        self.key_of.insert(market, key.clone());
        Some(key)
    }

    pub fn key(&self, market: MarketId) -> Option<&(String, i64)> {
        self.key_of.get(&market)
    }

    pub fn members(&self, key: &(String, i64)) -> &[MarketId] {
        self.by_key.get(key).map(Vec::as_slice).unwrap_or(&[])
    }
}

/// A quoted market of a group as the arbitrage/transfer logic sees it.
#[derive(Debug, Clone, Copy)]
pub struct Quoted {
    pub market: MarketId,
    pub family: Family,
    pub interval: Interval,
    pub bid: Option<(Px, i64)>,
    pub ask: Option<(Px, i64)>,
}

/// The group's markets with a public rule and a valid book, as intervals with quotes.
pub fn quoted(ctx: &Ctx, members: &[MarketId]) -> Vec<Quoted> {
    let mut out = Vec::with_capacity(members.len());
    for &market in members {
        let meta = ctx.meta(market);
        let (Some(rule), Some(decimals), Some(family)) = (meta.rule, meta.decimals, meta.family) else { continue };
        let Some(book) = ctx.book(market) else { continue };
        out.push(Quoted { market, family, interval: Interval::from_rule(rule, unit_of(decimals)), bid: book.best_bid(), ask: book.best_ask() });
    }
    out
}

/// Survival function from the directional ladder: points (lo, p) with p = mid of the
/// market paying iff V ≥ lo, sorted by lo. Linear interpolation between points; 1 below
/// the lowest point only if its p ≥ 0.98, 0 above the highest only if its p ≤ 0.02.
pub struct Survival {
    pub points: Vec<(E10, f64)>,
}

impl Survival {
    pub fn from_quoted(quotes: &[Quoted], max_spread_pips: Px) -> Survival {
        let mut points: Vec<(E10, f64)> = quotes
            .iter()
            .filter(|q| q.family == Family::HourAbove && q.interval.is_upper_tail())
            .filter_map(|q| {
                let (bid, ask) = (q.bid?.0, q.ask?.0);
                (ask - bid <= max_spread_pips).then(|| (q.interval.lo.expect("upper tail"), (bid + ask) as f64 / 20_000.0))
            })
            .collect();
        points.sort_by_key(|(lo, _)| *lo);
        points.dedup_by_key(|(lo, _)| *lo);
        Survival { points }
    }

    /// P(V ≥ x) implied by the ladder, if x is inside (or just outside) the quoted range.
    pub fn at(&self, x: Option<E10>) -> Option<f64> {
        let x = match x {
            None => return Some(1.0),
            Some(x) => x,
        };
        let (first, last) = (self.points.first()?, self.points.last()?);
        if x <= first.0 {
            return (first.1 >= 0.98 || x == first.0).then_some(first.1.max(if x < first.0 { 0.99 } else { 0.0 }));
        }
        if x >= last.0 {
            return (last.1 <= 0.02 || x == last.0).then_some(last.1.min(if x > last.0 { 0.01 } else { 1.0 }));
        }
        let index = self.points.partition_point(|(lo, _)| *lo < x);
        let (x1, p1) = self.points[index - 1];
        let (x2, p2) = self.points[index];
        if x2 == x {
            return Some(p2);
        }
        let t = (x - x1) as f64 / (x2 - x1) as f64;
        Some(p1 + t * (p2 - p1))
    }

    /// P(lo ≤ V ≤ hi) implied by the ladder.
    pub fn prob(&self, interval: &Interval, unit: E10) -> Option<f64> {
        let upper = self.at(interval.lo)?;
        let above_hi = match interval.hi {
            None => 0.0,
            Some(hi) => self.at(Some(hi + unit))?,
        };
        Some((upper - above_hi).clamp(0.0, 1.0))
    }
}

/// Mid of a book in probability units.
pub fn mid_p(book: &Book) -> Option<f64> {
    book.mid().map(|m| m / 10_000.0)
}
