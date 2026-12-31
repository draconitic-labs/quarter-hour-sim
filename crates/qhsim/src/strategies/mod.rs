//! Strategies compiled into qhsim. Add a module here and a line in `make`.
//!
//! Parameters arrive as a TOML table (`--params file.toml`); read them with the helpers
//! below so a missing key falls back to a default and a typo is reported.

mod arb;
mod carry;
mod common;
mod curve;
mod early;
mod eng1;
mod eng10;
mod eng2;
mod eng3;
mod eng4;
mod eng5;
mod eng6;
mod eng7;
mod eng8;
mod eng9;
mod example;
mod flow;
mod harvest;
mod imbal;
mod itm;
mod ladder;
mod listing;
mod lock;
mod mm;
mod noop;
mod shock;
mod spotlead;
mod tails;
mod tsp;
mod xcoin;
mod xfer;

use std::collections::BTreeSet;

use crate::sim::strategy::Strategy;

/// Every strategy name `make` accepts, with a one-line description.
pub const LIST: &[(&str, &str)] = &[
    ("noop", "does nothing; measures replay throughput and data coverage"),
    ("example", "shows the interface: buys the favored 15-minute side as taker late in the window"),
    ("lock", "late lock — buy the near-certain side in the final band as maker/taker"),
    ("carry", "early deep-in-the-money carry on ladders — buy p≥min_p strikes minutes before close"),
    ("early", "early one-sided fair-value maker at fair − margin, queue priority"),
    ("mm", "two-sided market making around fair with inventory skew"),
    ("shock", "demand-shock liquidity provision — take or rest into dislocations vs fair"),
    ("flow", "informed-flow following — buy the swept side after a one-directional sweep"),
    ("arb", "cross-market consistency arbitrage — dominance, range-vs-synthetic, partition"),
    ("xfer", "price-discovery transfer — quote thin markets off the directional ladder's survival curve"),
    ("spotlead", "spot lead — take stale quotes when Coinbase/Kraken moved before CF"),
    ("xcoin", "cross-coin lead–lag — take stale alt quotes after a BTC index move"),
    ("listing", "listing pricing — compute the 15m strike from prints at open and trade before the book reprices"),
    ("tails", "tail premium — sell (or buy) far strikes vs the model"),
    ("imbal", "book-imbalance signal — take in the direction of the heavy side"),
    ("curve", "intra-ladder relative value — trade adjacent-strike spreads off the local line"),
    ("tsp", "index time-series predictability — momentum/reversal at 15-minute and short horizons"),
    ("itm", "condition follower: hold the side while the index and its window average are both past the strike; sell when either fails; cross-market filters"),
    ("eng1", "turn detector 1: sequential Bayesian turn detector on the drift sign"),
    ("eng2", "turn detector 2: inertial Langevin (kinetic energy vs thermal level)"),
    ("eng3", "turn detector 3: analytic-signal phase of the dominant swing"),
    ("eng4", "turn detector 4: Hawkes intensity imbalance of trade prints"),
    ("eng5", "turn detector 5: multiscale variance-ratio persistence votes"),
    ("eng6", "turn detector 6: excursion geometry (retrace ratio, gambler's ruin)"),
    ("eng7", "turn detector 7: ordinal-pattern irreversibility (entropy production)"),
    ("eng8", "turn detector 8: receding-horizon control plan by dynamic programming"),
    ("eng9", "turn detector 9: critical-slowing-down resilience of the trend line"),
    ("eng10", "turn detector 10: context-tree-weighting universal predictor"),
];

pub fn make(name: &str, params: &toml::Table) -> anyhow::Result<Box<dyn Strategy>> {
    let mut reader = Params::new(params);
    let strategy: Box<dyn Strategy> = match name {
        "noop" => Box::new(noop::Noop),
        "example" => Box::new(example::Example::new(&mut reader)?),
        "lock" => Box::new(lock::Lock::new(&mut reader)?),
        "carry" => Box::new(carry::Carry::new(&mut reader)?),
        "early" => Box::new(early::Early::new(&mut reader)?),
        "mm" => Box::new(mm::Mm::new(&mut reader)?),
        "shock" => Box::new(shock::Shock::new(&mut reader)?),
        "flow" => Box::new(flow::Flow::new(&mut reader)?),
        "arb" => Box::new(arb::Arb::new(&mut reader)?),
        "xfer" => Box::new(xfer::Xfer::new(&mut reader)?),
        "spotlead" => Box::new(spotlead::SpotLead::new(&mut reader)?),
        "xcoin" => Box::new(xcoin::XCoin::new(&mut reader)?),
        "listing" => Box::new(listing::Listing::new(&mut reader)?),
        "tails" => Box::new(tails::Tails::new(&mut reader)?),
        "imbal" => Box::new(imbal::Imbal::new(&mut reader)?),
        "curve" => Box::new(curve::Curve::new(&mut reader)?),
        "tsp" => Box::new(tsp::Tsp::new(&mut reader)?),
        "itm" => Box::new(itm::Itm::new(&mut reader)?),
        "eng1" => Box::new(harvest::Harvest::new(eng1::Eng1::new(&mut reader)?, &mut reader)?),
        "eng6" => Box::new(harvest::Harvest::new(eng6::Eng6::new(&mut reader)?, &mut reader)?),
        "eng2" => Box::new(harvest::Harvest::new(eng2::Eng2::new(&mut reader)?, &mut reader)?),
        "eng3" => Box::new(harvest::Harvest::new(eng3::Eng3::new(&mut reader)?, &mut reader)?),
        "eng4" => Box::new(harvest::Harvest::new(eng4::Eng4::new(&mut reader)?, &mut reader)?),
        "eng5" => Box::new(harvest::Harvest::new(eng5::Eng5::new(&mut reader)?, &mut reader)?),
        "eng7" => Box::new(harvest::Harvest::new(eng7::Eng7::new(&mut reader)?, &mut reader)?),
        "eng8" => Box::new(harvest::Harvest::new(eng8::Eng8::new(&mut reader)?, &mut reader)?),
        "eng9" => Box::new(harvest::Harvest::new(eng9::Eng9::new(&mut reader)?, &mut reader)?),
        "eng10" => Box::new(harvest::Harvest::new(eng10::Eng10::new(&mut reader)?, &mut reader)?),
        _ => anyhow::bail!("unknown strategy {name}; known: {}", LIST.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(", ")),
    };
    reader.finish()?;
    Ok(strategy)
}

/// Typed access to a strategy's TOML parameters; unknown keys are an error.
#[allow(dead_code)] // the full set of readers is for strategies to come
pub struct Params<'a> {
    table: &'a toml::Table,
    used: BTreeSet<String>,
}

#[allow(dead_code)]
impl<'a> Params<'a> {
    pub fn new(table: &'a toml::Table) -> Self {
        Self { table, used: BTreeSet::new() }
    }

    pub fn f64(&mut self, key: &str, default: f64) -> anyhow::Result<f64> {
        self.used.insert(key.to_owned());
        match self.table.get(key) {
            None => Ok(default),
            Some(toml::Value::Float(value)) => Ok(*value),
            Some(toml::Value::Integer(value)) => Ok(*value as f64),
            Some(other) => anyhow::bail!("parameter {key}: expected a number, got {other}"),
        }
    }

    pub fn i64(&mut self, key: &str, default: i64) -> anyhow::Result<i64> {
        self.used.insert(key.to_owned());
        match self.table.get(key) {
            None => Ok(default),
            Some(toml::Value::Integer(value)) => Ok(*value),
            Some(other) => anyhow::bail!("parameter {key}: expected an integer, got {other}"),
        }
    }

    pub fn bool(&mut self, key: &str, default: bool) -> anyhow::Result<bool> {
        self.used.insert(key.to_owned());
        match self.table.get(key) {
            None => Ok(default),
            Some(toml::Value::Boolean(value)) => Ok(*value),
            Some(other) => anyhow::bail!("parameter {key}: expected true/false, got {other}"),
        }
    }

    pub fn strings(&mut self, key: &str, default: &[&str]) -> anyhow::Result<Vec<String>> {
        self.used.insert(key.to_owned());
        match self.table.get(key) {
            None => Ok(default.iter().map(|text| (*text).to_owned()).collect()),
            Some(toml::Value::Array(values)) => values.iter().map(|value| value.as_str().map(str::to_owned).ok_or_else(|| anyhow::anyhow!("parameter {key}: expected strings"))).collect(),
            Some(other) => anyhow::bail!("parameter {key}: expected a list of strings, got {other}"),
        }
    }

    fn finish(self) -> anyhow::Result<()> {
        let unknown: Vec<&String> = self.table.keys().filter(|key| !self.used.contains(*key)).collect();
        anyhow::ensure!(unknown.is_empty(), "unknown parameters: {unknown:?}");
        Ok(())
    }
}
