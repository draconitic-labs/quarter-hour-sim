//! The simulated Kalshi account: cash, net positions, fees, settlement.
//!
//! Positions are net YES contracts (negative = NO), and cash moves the way Kalshi's does:
//! buying YES at p costs p; buying NO at 1 − p (a YES-book ask at p) costs 1 − p; a fill
//! against an existing opposite position closes it and releases its $1 pair. Fees follow
//! Kalshi's rounding exactly (`qhsim_core::fees`, ported from the Harvest bot):
//! taker 0.07·C·P·(1−P) per fill, maker 0 on these series, fee rounding through a
//! per-order accumulator at the account's $0.0001 balance step.

use std::collections::HashMap;

use qhsim_core::{
    book::Side,
    fees::{fill_money, FeeModel},
    units::{Px, Qty},
};
use rust_decimal::Decimal;
use serde::Serialize;

use super::types::{MarketId, OrderId};

#[derive(Debug, Clone, Default, Serialize)]
pub struct Position {
    /// Net YES contracts in hundredths (negative = NO).
    pub net: Qty,
    /// Cash spent on this market so far (negative = received), excluding fees.
    pub cash_flow: Decimal,
    pub fees: Decimal,
    pub contracts_traded: Qty,
    pub settled: bool,
    pub payout: Decimal,
}

impl Position {
    /// P&L once settled (payout − cost − fees).
    pub fn pnl(&self) -> Decimal {
        self.payout - self.cash_flow - self.fees
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Account {
    pub start_cash: Decimal,
    pub cash: Decimal,
    /// Collateral held by resting orders (not spendable).
    pub reserved: Decimal,
    pub fees: Decimal,
    pub positions: HashMap<MarketId, Position>,
    /// Balance step of the account ($0.0001).
    pub step: Decimal,
    #[serde(skip)]
    accumulators: HashMap<OrderId, Decimal>,
    #[serde(skip)]
    fee_model: FeeModel,
}

impl Account {
    pub fn new(start_cash: Decimal) -> Self {
        Self {
            start_cash,
            cash: start_cash,
            reserved: Decimal::ZERO,
            fees: Decimal::ZERO,
            positions: HashMap::new(),
            step: Decimal::new(1, 4),
            accumulators: HashMap::new(),
            fee_model: FeeModel::default(),
        }
    }

    pub fn set_fee_multiplier(&mut self, multiplier: f64) {
        self.fee_model.multiplier = Decimal::try_from(multiplier).unwrap_or(Decimal::ONE);
    }

    /// Worst-case cash an order can consume (price of what it buys, plus a taker fee).
    pub fn order_cost(&self, side: Side, px: Px, qty: Qty) -> Decimal {
        let price = Decimal::new(px, 4);
        let count = Decimal::new(qty, 2);
        let pay = match side {
            Side::Bid => price,
            Side::Ask => Decimal::ONE - price,
        };
        pay * count + self.fee_model.model_fee(true, count, price) + self.step
    }

    /// Applies one fill; returns the fee charged.
    pub fn fill(&mut self, order: OrderId, market: MarketId, side: Side, px: Px, qty: Qty, taker: bool) -> Decimal {
        let price = Decimal::new(px, 4);
        let count = Decimal::new(qty, 2);
        let position = self.positions.entry(market).or_default();
        // Cash paid (positive) or received (negative) for the contracts, Kalshi-style.
        let (opening, closing) = match side {
            Side::Bid => {
                let closing = qty.min((-position.net).max(0));
                (qty - closing, closing)
            }
            Side::Ask => {
                let closing = qty.min(position.net.max(0));
                (qty - closing, closing)
            }
        };
        let (open_price, close_price) = match side {
            // Buying YES: pay p per opened YES; closing NO pays back the pair: +(1 − p).
            Side::Bid => (price, Decimal::ONE - price),
            // Selling YES: buying NO costs 1 − p; closing YES receives p.
            Side::Ask => (Decimal::ONE - price, price),
        };
        let paid = open_price * Decimal::new(opening, 2) - close_price * Decimal::new(closing, 2);
        match side {
            Side::Bid => position.net += qty,
            Side::Ask => position.net -= qty,
        }
        position.contracts_traded += qty;
        // Fee: the model fee is symmetric in P·(1−P); rounding per Kalshi's accumulator.
        let model_fee = self.fee_model.model_fee(taker, count, price);
        let accumulator = self.accumulators.entry(order).or_default();
        let money = fill_money(-paid, model_fee, self.step, accumulator);
        // `balance_change` = −paid − net fee, aligned to the step.
        let fee = -paid - money.balance_change;
        position.cash_flow += paid;
        position.fees += fee;
        self.cash += money.balance_change;
        self.fees += fee;
        fee
    }

    /// Pays out a market. Returns (position, payout).
    pub fn settle(&mut self, market: MarketId, yes_won: bool) -> (Qty, Decimal) {
        let Some(position) = self.positions.get_mut(&market) else { return (0, Decimal::ZERO) };
        if position.settled {
            return (position.net, Decimal::ZERO);
        }
        let winners = if yes_won { position.net.max(0) } else { (-position.net).max(0) };
        let payout = Decimal::new(winners, 2);
        position.payout = payout;
        position.settled = true;
        self.cash += payout;
        (position.net, payout)
    }

    pub fn forget_order(&mut self, order: OrderId) {
        self.accumulators.remove(&order);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    fn d(text: &str) -> Decimal {
        Decimal::from_str(text).unwrap()
    }

    #[test]
    fn cash_follows_kalshi_and_pnl_reconciles() {
        let mut account = Account::new(d("100"));
        // Buy 10 YES at 0.90 as taker: cost 9.00 + fee ceil(0.07·10·0.9·0.1 = 0.063).
        let fee = account.fill(1, 7, Side::Bid, 9000, 1000, true);
        assert_eq!(fee, d("0.063"));
        assert_eq!(account.cash, d("90.937"));
        // Buy 5 NO at 0.20 (YES ask at 0.80) as maker: closes 5 YES, receiving 0.80 each.
        let fee = account.fill(2, 7, Side::Ask, 8000, 500, false);
        assert_eq!(fee, Decimal::ZERO);
        assert_eq!(account.cash, d("94.937"));
        assert_eq!(account.positions[&7].net, 500);
        // YES wins: 5 contracts pay $5.
        let (net, payout) = account.settle(7, true);
        assert_eq!((net, payout), (500, d("5")));
        assert_eq!(account.cash, d("99.937"));
        // P&L = 99.937 − 100 = −0.063 = payout − cash flow − fees.
        assert_eq!(account.positions[&7].pnl(), d("-0.063"));
        assert_eq!(account.cash - account.start_cash, account.positions[&7].pnl());
    }

    #[test]
    fn buying_no_costs_one_minus_price_and_pays_if_no_wins() {
        let mut account = Account::new(d("10"));
        account.fill(1, 3, Side::Ask, 300, 100, false); // buy 1 NO at 0.97
        assert_eq!(account.cash, d("9.03"));
        assert_eq!(account.positions[&3].net, -100);
        account.settle(3, false);
        assert_eq!(account.cash, d("10.03"));
        assert_eq!(account.positions[&3].pnl(), d("0.03"));
    }
}
