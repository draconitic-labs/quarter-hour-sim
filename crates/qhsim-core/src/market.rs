//! Kalshi crypto market families, tickers and settlement rules.
//!
//! Every family here settles on CF Benchmarks' real-time index: the simple average of the
//! 60 one-second prints in `[T−60 s, T)` before the close T, rounded half-up to the
//! market's stated decimals (matched 279/279 windows and 687/687 HYPE windows in
//! the Harvest bot). The families differ only in how that value is compared:
//!
//! | family | series | YES iff |
//! |---|---|---|
//! | 15-minute up/down | `KXBTC15M` … | value ≥ K15 (the same average before open) |
//! | hourly directional | `KXBTCD` … | value > K ("above") |
//! | hourly range | `KXBTC` … | A ≤ value ≤ B ("between"), plus "above"/"below" tails |
//!
//! The comparison comes from the market's own `strike_type`; this table only supplies the
//! family, the coin and the index as a fallback when metadata is missing.

use serde::{Deserialize, Serialize};

use crate::{
    time::event_code_close_ms,
    units::{E10, E10_SCALE},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub enum Family {
    /// 15-minute up/down (strike = the average before open).
    Up15m,
    /// Hourly (and daily/weekly) directional ladder, "above K".
    HourAbove,
    /// Hourly range ladder, "between A and B" with tail markets.
    HourRange,
    /// 15-minute coin race / comparison (cross-coin; not settled by one index).
    Cross15m,
}

impl Family {
    pub fn label(self) -> &'static str {
        match self {
            Family::Up15m => "15m",
            Family::HourAbove => "hourly-above",
            Family::HourRange => "hourly-range",
            Family::Cross15m => "15m-cross",
        }
    }
}

/// (series, family, coin). The index id is derived from the coin (`index_id`).
pub const SERIES: &[(&str, Family, &str)] = &[
    ("KXBTC15M", Family::Up15m, "BTC"),
    ("KXETH15M", Family::Up15m, "ETH"),
    ("KXSOL15M", Family::Up15m, "SOL"),
    ("KXXRP15M", Family::Up15m, "XRP"),
    ("KXDOGE15M", Family::Up15m, "DOGE"),
    ("KXBNB15M", Family::Up15m, "BNB"),
    ("KXHYPE15M", Family::Up15m, "HYPE"),
    ("KXNEAR15M", Family::Up15m, "NEAR"),
    ("KXZEC15M", Family::Up15m, "ZEC"),
    ("KXADA15M", Family::Up15m, "ADA"),
    ("KXBCH15M", Family::Up15m, "BCH"),
    ("KXTON15M", Family::Up15m, "TON"),
    ("KXCRYPTOLEAD15M", Family::Cross15m, ""),
    ("KXCRYPTOCOMP15M", Family::Cross15m, ""),
    ("KXBTCD", Family::HourAbove, "BTC"),
    ("KXETHD", Family::HourAbove, "ETH"),
    ("KXSOLD", Family::HourAbove, "SOL"),
    ("KXXRPD", Family::HourAbove, "XRP"),
    ("KXDOGED", Family::HourAbove, "DOGE"),
    ("KXBNBD", Family::HourAbove, "BNB"),
    ("KXHYPED", Family::HourAbove, "HYPE"),
    ("KXNEARD", Family::HourAbove, "NEAR"),
    ("KXNEARH", Family::HourAbove, "NEAR"),
    ("KXZECD", Family::HourAbove, "ZEC"),
    ("KXZECH", Family::HourAbove, "ZEC"),
    ("KXTOND", Family::HourAbove, "TON"),
    ("KXTONH", Family::HourAbove, "TON"),
    ("KXBTC", Family::HourRange, "BTC"),
    ("KXETH", Family::HourRange, "ETH"),
    ("KXSOL", Family::HourRange, "SOL"),
    ("KXSOLE", Family::HourRange, "SOL"),
    ("KXXRP", Family::HourRange, "XRP"),
    ("KXRIPPLE", Family::HourRange, "XRP"),
    ("KXDOGE", Family::HourRange, "DOGE"),
    ("KXBNB", Family::HourRange, "BNB"),
    ("KXHYPE", Family::HourRange, "HYPE"),
    ("KXNEAR", Family::HourRange, "NEAR"),
    ("KXZEC", Family::HourRange, "ZEC"),
    ("KXTON", Family::HourRange, "TON"),
];

/// CF Benchmarks index id as Kalshi's websocket names it ("BRTI", "ETHUSD_RTI", …).
pub fn index_id(coin: &str) -> Option<String> {
    match coin {
        "" => None,
        "BTC" => Some("BRTI".to_owned()),
        coin => Some(format!("{coin}USD_RTI")),
    }
}

/// The parts of a crypto ticker: "KXBTCD-26OCT1011-T82999.99" → series "KXBTCD",
/// event "KXBTCD-26OCT1011", close from the date code, strike token "T82999.99".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TickerParts {
    pub series: String,
    pub event: String,
    pub close_ms: Option<i64>,
    pub family: Option<Family>,
    pub coin: String,
    pub suffix: String,
}

pub fn parse_ticker(ticker: &str) -> Option<TickerParts> {
    let mut parts = ticker.splitn(3, '-');
    let series = parts.next()?.to_owned();
    let code = parts.next()?;
    let suffix = parts.next().unwrap_or_default().to_owned();
    let (family, coin) = SERIES.iter().find(|(name, ..)| *name == series).map(|(_, family, coin)| (Some(*family), (*coin).to_owned())).unwrap_or((None, String::new()));
    Some(TickerParts { event: format!("{series}-{code}"), close_ms: event_code_close_ms(code), series, family, coin, suffix })
}

/// How a market's settlement value decides YES.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Rule {
    /// value ≥ K (`greater_or_equal`; the 15-minute families).
    AtLeast(E10),
    /// value > K (`greater`; ladder "above").
    Above(E10),
    /// value < K (`less`).
    Below(E10),
    /// value ≤ K (`less_or_equal`).
    AtMost(E10),
    /// A ≤ value ≤ B (`between`).
    Between(E10, E10),
}

impl Rule {
    /// From Kalshi's `strike_type` with `floor_strike` / `cap_strike`.
    pub fn from_kalshi(strike_type: &str, floor: Option<E10>, cap: Option<E10>) -> Option<Self> {
        match strike_type {
            "greater_or_equal" => floor.map(Rule::AtLeast),
            "greater" => floor.map(Rule::Above),
            "less" => cap.or(floor).map(Rule::Below),
            "less_or_equal" => cap.or(floor).map(Rule::AtMost),
            "between" => Some(Rule::Between(floor?, cap?)),
            _ => None,
        }
    }

    pub fn yes(self, value: E10) -> bool {
        match self {
            Rule::AtLeast(k) => value >= k,
            Rule::Above(k) => value > k,
            Rule::Below(k) => value < k,
            Rule::AtMost(k) => value <= k,
            Rule::Between(a, b) => a <= value && value <= b,
        }
    }

    /// The strike(s) this rule compares against.
    pub fn strikes(self) -> (E10, Option<E10>) {
        match self {
            Rule::AtLeast(k) | Rule::Above(k) | Rule::Below(k) | Rule::AtMost(k) => (k, None),
            Rule::Between(a, b) => (a, Some(b)),
        }
    }
}

/// One price band of a market's tick grid (`price_ranges`), in pips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PriceRange {
    pub start: i64,
    pub end: i64,
    pub step: i64,
}

/// Everything the simulator knows about one market, merged from every source that
/// described it (recorder listings, lifecycle frames, bot notes, the archive).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MarketMeta {
    pub ticker: String,
    pub series: String,
    pub event: String,
    pub family: Option<Family>,
    pub coin: String,
    pub index_id: Option<String>,
    pub open_ms: Option<i64>,
    pub close_ms: Option<i64>,
    pub rule: Option<Rule>,
    /// Decimals the settlement value is rounded to.
    pub decimals: Option<u32>,
    /// Decimals of the posted 15-minute strike (`custom_strike.round_digits`); DOGE posts
    /// 6 while its settlement value has 7.
    #[serde(default)]
    pub strike_decimals: Option<u32>,
    /// Fields filled by inference rather than read from Kalshi (e.g. "decimals" from the
    /// series' other markets, "rule" from the ticker).
    #[serde(default)]
    pub inferred: Vec<String>,
    pub price_ranges: Vec<PriceRange>,
    /// Kalshi's result: true = YES won.
    pub result_yes: Option<bool>,
    /// Kalshi's posted settlement (expiration) value, when known.
    pub expiration_value: Option<E10>,
    /// Which sources contributed (for provenance).
    pub sources: Vec<String>,
}

impl MarketMeta {
    pub fn new(ticker: &str) -> Self {
        let mut meta = MarketMeta { ticker: ticker.to_owned(), ..Default::default() };
        if let Some(parts) = parse_ticker(ticker) {
            meta.series = parts.series;
            meta.event = parts.event;
            meta.family = parts.family;
            meta.index_id = index_id(&parts.coin);
            meta.coin = parts.coin;
            meta.close_ms = parts.close_ms;
            if let Some(close) = parts.close_ms {
                meta.open_ms = match parts.family {
                    Some(Family::Up15m | Family::Cross15m) => Some(close - 900_000),
                    _ => None,
                };
            }
        }
        meta
    }

    /// Valid tick grid at `px` (pips): the step of the band containing it.
    pub fn tick_at(&self, px: i64) -> Option<i64> {
        self.price_ranges.iter().find(|range| px >= range.start && px <= range.end).map(|range| range.step)
    }

    pub fn note_source(&mut self, source: &str) {
        if !self.sources.iter().any(|known| known == source) {
            self.sources.push(source.to_owned());
        }
    }

    /// Fills fields this record lacks from `other` and reports conflicts on fields both
    /// have (they are kept as they were, never silently replaced).
    pub fn merge(&mut self, other: &MarketMeta) -> Vec<String> {
        let mut conflicts = Vec::new();
        macro_rules! take {
            ($field:ident) => {
                match (&self.$field, &other.$field) {
                    (None, Some(value)) => self.$field = Some(value.clone()),
                    (Some(mine), Some(theirs)) if mine != theirs => conflicts.push(format!("{}: {} {:?} vs {:?}", self.ticker, stringify!($field), mine, theirs)),
                    _ => {}
                }
            };
        }
        take!(open_ms);
        take!(close_ms);
        take!(rule);
        take!(decimals);
        take!(strike_decimals);
        take!(result_yes);
        take!(expiration_value);
        take!(index_id);
        if self.price_ranges.is_empty() {
            self.price_ranges = other.price_ranges.clone();
        }
        for source in &other.sources {
            self.note_source(source);
        }
        conflicts
    }
}

/// Settlement decimals from `rules_secondary` ("… rounded to the nearest 4 decimal places.").
pub fn parse_rounding_decimals(rules_secondary: &str) -> Option<u32> {
    let after = rules_secondary.split("rounded to the nearest ").nth(1)?;
    let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
    let decimals: u32 = digits.parse().ok()?;
    after[digits.len()..].trim_start().starts_with("decimal place").then_some(decimals)
}

/// `price_ranges` as Kalshi sends them (dollar strings) → pips.
pub fn parse_price_ranges(value: &serde_json::Value) -> Vec<PriceRange> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|range| {
            let px = |key: &str| range[key].as_str().and_then(crate::units::parse_px);
            Some(PriceRange { start: px("start")?, end: px("end")?, step: px("step")? })
        })
        .collect()
}

/// Rounds an E10 value half-up to `decimals` (≤ 10).
pub fn round_e10(value: E10, decimals: u32) -> E10 {
    let unit = 10_i64.pow(10 - decimals.min(10));
    let half = unit / 2;
    if unit == 1 {
        return value;
    }
    if value >= 0 {
        (value + half) / unit * unit
    } else {
        -((-value + half) / unit * unit)
    }
}

/// E10 → f64 (for statistics only, never for settlement).
pub fn e10_f64(value: E10) -> f64 {
    value as f64 / E10_SCALE as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::parse_e10;

    #[test]
    fn tickers_parse_into_family_coin_and_close() {
        let parts = parse_ticker("KXBTCD-26OCT1011-T82999.99").unwrap();
        assert_eq!(parts.series, "KXBTCD");
        assert_eq!(parts.event, "KXBTCD-26OCT1011");
        assert_eq!(parts.family, Some(Family::HourAbove));
        assert_eq!(parts.coin, "BTC");
        assert_eq!(parts.suffix, "T82999.99");
        assert_eq!(parts.close_ms, crate::time::parse_rfc3339_ms("2026-10-10T15:00:00Z"));
        let meta = MarketMeta::new("KXXRP15M-26OCT101230-30");
        assert_eq!(meta.family, Some(Family::Up15m));
        assert_eq!(meta.index_id.as_deref(), Some("XRPUSD_RTI"));
        assert_eq!(meta.open_ms.unwrap() + 900_000, meta.close_ms.unwrap());
        assert_eq!(MarketMeta::new("KXBTC-26OCT1016-B82950").family, Some(Family::HourRange));
    }

    #[test]
    fn rules_compare_like_kalshi() {
        let k = parse_e10("82999.99").unwrap();
        assert!(!Rule::Above(k).yes(k), "above is strict");
        assert!(Rule::AtLeast(k).yes(k), "at least includes the strike");
        let (a, b) = (parse_e10("82900").unwrap(), parse_e10("82999.99").unwrap());
        assert!(Rule::Between(a, b).yes(a) && Rule::Between(a, b).yes(b));
        assert_eq!(Rule::from_kalshi("between", Some(a), Some(b)), Some(Rule::Between(a, b)));
        assert_eq!(Rule::from_kalshi("greater", Some(k), None), Some(Rule::Above(k)));
    }

    #[test]
    fn half_up_rounding_and_rules_text() {
        assert_eq!(round_e10(parse_e10("1.005").unwrap(), 2), parse_e10("1.01").unwrap());
        assert_eq!(round_e10(parse_e10("84.18710167").unwrap(), 4), parse_e10("84.1871").unwrap());
        assert_eq!(round_e10(parse_e10("84.18705").unwrap(), 4), parse_e10("84.1871").unwrap());
        assert_eq!(parse_rounding_decimals("… rounded to the nearest 7 decimal places."), Some(7));
    }
}
