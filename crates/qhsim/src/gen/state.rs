//! The state a binary market's order flow is conditioned on (the queue-reactive
//! projection, adapted to expiring CF-settled contracts).
//!
//! | feature | why | buckets |
//! |---|---|---|
//! | time to close τ | finite lifetime: flow changes as settlement nears | 9 |
//! | fair value p* (from the CF path, `qhsim_core::fair`) | the external driver; price level | 7 |
//! | lead = p* in `LEAD_MS` − p* now (recorded CF path) | informed flow: fast traders see spot move before CF prints it, so takers hit quotes the index is about to make stale and makers pull them | 5 |
//! | gap = book mid − p* | stale quotes attract informed takers and get repriced | 5 |
//! | spread in local ticks | wide spreads invite inside quotes | 5 |
//! | best-level imbalance | queue-reactive core | 5 |
//!
//! **Mirroring.** A YES bid at b is the same economic object as a NO bid at 1 − b (a YES
//! ask). States with p* > 0.5 are mirrored onto p* < 0.5 with bid and ask swapped, so both
//! halves of the data fit one table (the symmetry is checked in validation).

use qhsim_core::{
    book::{Book, Side},
    units::Px,
};
use serde::{Deserialize, Serialize};

pub const TAU_EDGES_S: [f64; 8] = [5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0];
pub const P_EDGES: [f64; 6] = [0.005, 0.02, 0.05, 0.10, 0.20, 0.35];
pub const GAP_EDGES_CENTS: [f64; 4] = [-5.0, -1.5, 1.5, 5.0];
/// How far ahead the informed participants' view of the index reaches.
pub const LEAD_MS: i64 = 2_000;
pub const LEAD_EDGES_CENTS: [f64; 6] = [-3.0, -1.0, -0.2, 0.2, 1.0, 3.0];
pub const IMBALANCE_EDGES: [f64; 4] = [0.2, 0.4, 0.6, 0.8];

pub const N_TAU: usize = TAU_EDGES_S.len() + 1;
pub const N_P: usize = P_EDGES.len() + 1;
pub const N_LEAD: usize = LEAD_EDGES_CENTS.len() + 1;
pub const N_GAP: usize = GAP_EDGES_CENTS.len() + 1;
pub const N_SPREAD: usize = 5;
pub const N_IMB: usize = IMBALANCE_EDGES.len() + 1;
pub const N_STATES: usize = N_TAU * N_P * N_LEAD * N_GAP * N_SPREAD * N_IMB;

fn bucket(value: f64, edges: &[f64]) -> usize {
    edges.iter().position(|edge| value < *edge).unwrap_or(edges.len())
}

/// Order-flow event types, in mirrored (canonical) orientation: "bid" means the side
/// whose resting orders are YES bids after mirroring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub enum EventKind {
    /// Taker sells into the best bid (may sweep deeper).
    MarketSell,
    /// Taker buys from the best ask.
    MarketBuy,
    AddBestBid,
    AddBestAsk,
    /// A new bid level inside the spread (improves the best bid).
    AddInsideBid,
    AddInsideAsk,
    CancelBestBid,
    CancelBestAsk,
    AddDeepBid,
    AddDeepAsk,
    CancelDeepBid,
    CancelDeepAsk,
}

pub const KINDS: [EventKind; 12] = [
    EventKind::MarketSell,
    EventKind::MarketBuy,
    EventKind::AddBestBid,
    EventKind::AddBestAsk,
    EventKind::AddInsideBid,
    EventKind::AddInsideAsk,
    EventKind::CancelBestBid,
    EventKind::CancelBestAsk,
    EventKind::AddDeepBid,
    EventKind::AddDeepAsk,
    EventKind::CancelDeepBid,
    EventKind::CancelDeepAsk,
];
pub const N_KINDS: usize = KINDS.len();

impl EventKind {
    pub fn index(self) -> usize {
        KINDS.iter().position(|kind| *kind == self).expect("listed")
    }

    /// The same event seen in the other orientation.
    pub fn mirrored(self) -> Self {
        use EventKind::*;
        match self {
            MarketSell => MarketBuy,
            MarketBuy => MarketSell,
            AddBestBid => AddBestAsk,
            AddBestAsk => AddBestBid,
            AddInsideBid => AddInsideAsk,
            AddInsideAsk => AddInsideBid,
            CancelBestBid => CancelBestAsk,
            CancelBestAsk => CancelBestBid,
            AddDeepBid => AddDeepAsk,
            AddDeepAsk => AddDeepBid,
            CancelDeepBid => CancelDeepAsk,
            CancelDeepAsk => CancelDeepBid,
        }
    }

    /// The YES-book side this event touches, in canonical orientation.
    pub fn side(self) -> Side {
        use EventKind::*;
        match self {
            MarketSell | AddBestBid | AddInsideBid | CancelBestBid | AddDeepBid | CancelDeepBid => Side::Bid,
            MarketBuy | AddBestAsk | AddInsideAsk | CancelBestAsk | AddDeepAsk | CancelDeepAsk => Side::Ask,
        }
    }
}

/// A market's state, already bucketed, plus whether it was mirrored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub index: usize,
    pub mirrored: bool,
    /// Coarse cell for size distributions: (τ bucket, p bucket).
    pub size_cell: usize,
}

pub const N_SIZE_CELLS: usize = N_TAU * N_P;

/// Local tick at `px` (pips): the market's grid when known, else the family default.
pub fn tick_at(grid: &[(Px, Px, Px)], px: Px) -> Px {
    grid.iter().find(|(start, end, _)| px >= *start && px <= *end).map(|(.., step)| *step).unwrap_or(100)
}

/// How the index's next `LEAD_MS` treat a market order of canonical `kind` in state
/// `state_index`: 0 = they move the fair value the taker's way (an informed order),
/// 1 = no clear move, 2 = against the taker. Size and follow-ons are fitted per class.
pub fn lead_rel(state_index: usize, kind: EventKind) -> usize {
    let lead = (state_index / (N_GAP * N_SPREAD * N_IMB)) % N_LEAD;
    let middle = N_LEAD / 2;
    let buy = match kind {
        EventKind::MarketBuy => true,
        EventKind::MarketSell => false,
        _ => return 1,
    };
    match (lead.cmp(&middle), buy) {
        (std::cmp::Ordering::Equal, _) => 1,
        (std::cmp::Ordering::Greater, true) | (std::cmp::Ordering::Less, false) => 0,
        _ => 2,
    }
}

/// Size cell (τ bucket × p bucket after mirroring) for a market `tau_s` before close at
/// fair value `p_star`.
pub fn size_cell(tau_s: f64, p_star: f64) -> usize {
    let p = if p_star > 0.5 { 1.0 - p_star } else { p_star };
    bucket(tau_s, &TAU_EDGES_S) * N_P + bucket(p, &P_EDGES)
}

/// Bucket of a lead (cents of fair value, canonical orientation).
pub fn lead_bucket(lead_cents: f64) -> usize {
    bucket(lead_cents, &LEAD_EDGES_CENTS)
}

/// Projects a book, its fair value and the fair value's move over the next `LEAD_MS`
/// (`lead`, as a probability change) onto the state table. Returns None when the book has
/// no two-sided quote (the generator handles those separately).
pub fn project(book: &Book, p_star: f64, lead: f64, tau_s: f64, grid: &[(Px, Px, Px)]) -> Option<State> {
    let (bid, bid_qty) = book.best_bid()?;
    let (ask, ask_qty) = book.best_ask()?;
    let mirrored = p_star > 0.5;
    let p = if mirrored { 1.0 - p_star } else { p_star };
    let mid = (bid + ask) as f64 / 20_000.0;
    let gap = if mirrored { (1.0 - mid) - p } else { mid - p } * 100.0;
    let tick = tick_at(grid, bid.min(ask)).max(1);
    let spread_ticks = ((ask - bid) / tick).max(1);
    let spread = match spread_ticks {
        1 => 0,
        2 => 1,
        3..=5 => 2,
        6..=15 => 3,
        _ => 4,
    };
    let bid_share = bid_qty as f64 / (bid_qty + ask_qty).max(1) as f64;
    let imbalance = if mirrored { 1.0 - bid_share } else { bid_share };
    let lead = if mirrored { -lead } else { lead } * 100.0;
    let (t, pb, l, g, i) = (bucket(tau_s, &TAU_EDGES_S), bucket(p, &P_EDGES), lead_bucket(lead), bucket(gap, &GAP_EDGES_CENTS), bucket(imbalance, &IMBALANCE_EDGES));
    let index = ((((t * N_P + pb) * N_LEAD + l) * N_GAP + g) * N_SPREAD + spread) * N_IMB + i;
    Some(State { index, mirrored, size_cell: t * N_P + pb })
}

/// Maps a YES-book event to canonical orientation (or back).
pub fn orient(kind: EventKind, mirrored: bool) -> EventKind {
    if mirrored {
        kind.mirrored()
    } else {
        kind
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirroring_maps_a_book_onto_its_reflection() {
        // Book A: YES 0.20/0.22 with more on the bid; fair 0.21.
        let mut a = Book::default();
        a.set(&[(2000, 300)], &[(2200, 100)]);
        // Book B: its mirror — YES 0.78/0.80 with more on the ask; fair 0.79.
        let mut b = Book::default();
        b.set(&[(7800, 100)], &[(8000, 300)]);
        let grid = [(1, 9999, 100)];
        // The fair value is about to fall in A (and so to rise in its mirror B).
        let sa = project(&a, 0.21, -0.01, 100.0, &grid).unwrap();
        let sb = project(&b, 0.79, 0.01, 100.0, &grid).unwrap();
        assert_eq!(sa.index, sb.index);
        assert!(!sa.mirrored && sb.mirrored);
        assert_eq!(orient(EventKind::MarketSell, true), EventKind::MarketBuy);
    }
}
