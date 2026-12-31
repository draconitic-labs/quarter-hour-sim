//! Condition follower on the 15-minute markets.
//!
//! The rule: buy YES only while the coin's price is above the
//! market's target (the strike) AND the average of the index over the window so far is
//! above the target; sell as soon as either stops being true. It is a rule on two
//! observable conditions with a fixed taker (or joining-maker) execution — not an engine.
//!
//! Variations, all parameters: the NO side mirrored (`sides`); margins in one-minute σ
//! units with hysteresis (`entry_z`, `entry_avg_z`, `exit_z`, `exit_avg_z`); which exit
//! condition (`exit_rule`: either fails / price fails / both fail); which price
//! (`price_src`: the CF print or Coinbase); which average (`avg`: since the window opened,
//! or trailing `avg_s` seconds); the entry price band (`min_px`, `max_px`, on the price
//! paid for the side bought); maker or taker entry (`entry`); a debounce (`confirm_s`).
//! Cross-market filters inform the decision while each market is traded on its own:
//! `breadth_min` / `breadth_exit` (how many of the other coins satisfy the same-side
//! condition for their own window), `leader` (another coin whose condition must agree),
//! `xz_min` / `xz_exit` (mean of the other coins' z of price vs their strikes);
//! `leader_self_breadth` is the breadth the leader coin itself needs.
//!
//! Not tail-oriented and never a lock: no entry with less than `last_entry_s` to close and
//! every position is sold `flatten_s` before close (default 60 s, i.e. nothing is held
//! into the settlement minute; a timer sells even when no market data arrives). Exits are
//! taker IOCs limited `exit_slip` below the best bid of the side held.

use std::collections::{HashMap, VecDeque};

use qhsim_core::{
    book::Side,
    fair::Volatility,
    market::{Family, MarketMeta, Rule},
    store::Venue,
    units::{Px, Qty, E10_SCALE},
};

use super::{common, Params};
use crate::sim::{
    strategy::{Ctx, Event, Strategy},
    types::{MarketId, OrderId, OrderRequest, OrderUpdate, Settlement, Tif},
};

const TAG_TAKE: u32 = 1;
const TAG_MAKE: u32 = 2;
const TAG_EXIT: u32 = 3;
const WINDOW_MS: i64 = 900_000;
const ALL_COINS: &[&str] = &["BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "HYPE", "NEAR", "ZEC"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum AvgMode {
    Window,
    Trail,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExitRule {
    Either,
    Price,
    Both,
}

#[derive(Default)]
struct CoinState {
    spot_symbol: String,
    last_src: i64,
    last_px: f64,
    vol: Volatility,
    win_close: i64,
    win_sum: f64,
    win_n: u32,
    trail: VecDeque<(i64, f64)>,
    trail_sum: f64,
    cur: Option<(MarketId, i64)>,
    /// Since when the own same-side entry condition has held (YES, NO).
    since: [Option<i64>; 2],
    traded: bool,
}

/// One coin's reading at the strategy's now: z of price and of the average vs the strike.
#[derive(Clone, Copy)]
struct Reading {
    zp: f64,
    za: f64,
}

#[derive(Default)]
struct MState {
    entry_fills: u32,
    last_exit_ms: i64,
    entry_ms: i64,
    maker: Option<OrderId>,
    timer_armed: bool,
}

#[derive(Default)]
struct Stats {
    entries_yes: u64,
    entries_no: u64,
    exits_price: u64,
    exits_avg: u64,
    exits_cross: u64,
    exits_flatten: u64,
    exits_unknown: u64,
    exits_on_stale_book: u64,
    exit_retries: u64,
    hold_ms_sum: i64,
    holds: u64,
    entry_left_hist: [u64; 4],
    entry_paid_hist: [u64; 5],
    settled_with_position: u64,
    settled_markets: u64,
}

pub struct Itm {
    coins: Vec<CoinState>,
    by_index: HashMap<String, usize>,
    by_coin: HashMap<String, usize>,
    sides: [bool; 2],
    use_spot: bool,
    avg: AvgMode,
    avg_ms: i64,
    entry_z: f64,
    entry_avg_z: f64,
    exit_z: f64,
    exit_avg_z: f64,
    exit_rule: ExitRule,
    min_elapsed_ms: i64,
    last_entry_ms: i64,
    flatten_ms: i64,
    min_px: Px,
    max_px: Px,
    maker: bool,
    cooldown_ms: i64,
    max_entries: u32,
    confirm_ms: i64,
    qty: Qty,
    max_spot_age_ms: i64,
    max_print_age_ms: i64,
    exit_slip: Px,
    breadth_min: i64,
    breadth_exit: i64,
    leader: Option<usize>,
    leader_exit: bool,
    leader_self_breadth: i64,
    xz_min: Option<f64>,
    xz_exit: Option<f64>,
    fresh: common::Freshness,
    exposure: common::Exposure,
    states: HashMap<MarketId, MState>,
    stats: Stats,
}

impl Itm {
    pub fn new(params: &mut Params) -> anyhow::Result<Self> {
        let traded = params.strings("coins", ALL_COINS)?;
        let info = params.strings("info_coins", ALL_COINS)?;
        let mut coins = Vec::new();
        let mut by_index = HashMap::new();
        let mut by_coin = HashMap::new();
        for name in ALL_COINS {
            let is_traded = traded.iter().any(|coin| coin == name);
            if !is_traded && !info.iter().any(|coin| coin == name) {
                continue;
            }
            let index_name = qhsim_core::market::index_id(name).unwrap_or_default();
            by_index.insert(index_name, coins.len());
            by_coin.insert((*name).to_owned(), coins.len());
            coins.push(CoinState { spot_symbol: format!("{name}-USD"), traded: is_traded, ..CoinState::default() });
        }
        for coin in traded.iter().chain(info.iter()) {
            anyhow::ensure!(ALL_COINS.contains(&coin.as_str()), "unknown coin {coin:?}");
        }
        let sides = match params.strings("sides", &["yes"])?.first().map(String::as_str) {
            Some("yes") | None => [true, false],
            Some("no") => [false, true],
            Some("both") => [true, true],
            Some(other) => anyhow::bail!("sides: {other:?} (yes, no, both)"),
        };
        let use_spot = match params.strings("price_src", &["cf"])?.first().map(String::as_str) {
            Some("cf") | None => false,
            Some("spot") => true,
            Some(other) => anyhow::bail!("price_src: {other:?} (cf, spot)"),
        };
        let avg = match params.strings("avg", &["window"])?.first().map(String::as_str) {
            Some("window") | None => AvgMode::Window,
            Some("trail") => AvgMode::Trail,
            Some(other) => anyhow::bail!("avg: {other:?} (window, trail)"),
        };
        let exit_rule = match params.strings("exit_rule", &["either"])?.first().map(String::as_str) {
            Some("either") | None => ExitRule::Either,
            Some("price") => ExitRule::Price,
            Some("both") => ExitRule::Both,
            Some(other) => anyhow::bail!("exit_rule: {other:?} (either, price, both)"),
        };
        let maker = match params.strings("entry", &["taker"])?.first().map(String::as_str) {
            Some("taker") | None => false,
            Some("maker") => true,
            Some(other) => anyhow::bail!("entry: {other:?} (taker, maker)"),
        };
        let leader = params.strings("leader", &[])?.first().cloned();
        let leader = match leader {
            None => None,
            Some(name) => Some(*by_coin.get(&name).ok_or_else(|| anyhow::anyhow!("leader {name:?} is not among the coins read"))?),
        };
        let secs = |value: f64| (value * 1000.0).round() as i64;
        let flatten_ms = secs(params.f64("flatten_s", 60.0)?);
        anyhow::ensure!(flatten_ms >= 60_000, "flatten_s must be ≥ 60: nothing is held into the settlement minute");
        let xz_min = params.f64("xz_min", f64::NAN)?;
        let xz_exit = params.f64("xz_exit", f64::NAN)?;
        Ok(Self {
            coins,
            by_index,
            by_coin,
            sides,
            use_spot,
            avg,
            avg_ms: secs(params.f64("avg_s", 300.0)?),
            entry_z: params.f64("entry_z", 0.0)?,
            entry_avg_z: params.f64("entry_avg_z", 0.0)?,
            exit_z: params.f64("exit_z", 0.0)?,
            exit_avg_z: params.f64("exit_avg_z", 0.0)?,
            exit_rule,
            min_elapsed_ms: secs(params.f64("min_elapsed_s", 30.0)?),
            last_entry_ms: secs(params.f64("last_entry_s", 180.0)?),
            flatten_ms,
            min_px: (params.f64("min_px", 0.05)? * 10_000.0).round() as Px,
            max_px: (params.f64("max_px", 0.90)? * 10_000.0).round() as Px,
            maker,
            cooldown_ms: secs(params.f64("cooldown_s", 10.0)?),
            max_entries: params.i64("max_entries", 5)? as u32,
            confirm_ms: secs(params.f64("confirm_s", 0.0)?),
            qty: (params.f64("qty", 1.0)? * 100.0).round() as Qty,
            max_spot_age_ms: params.i64("max_spot_age_ms", 3000)?,
            max_print_age_ms: params.i64("max_print_age_ms", 2500)?,
            exit_slip: (params.f64("exit_slip", 0.05)? * 10_000.0).round() as Px,
            breadth_min: params.i64("breadth_min", 0)?,
            breadth_exit: params.i64("breadth_exit", 0)?,
            leader,
            leader_exit: params.bool("leader_exit", false)?,
            leader_self_breadth: params.i64("leader_self_breadth", 0)?,
            xz_min: (!xz_min.is_nan()).then_some(xz_min),
            xz_exit: (!xz_exit.is_nan()).then_some(xz_exit),
            fresh: common::Freshness::new(params.i64("max_lag_ms", 1500)?),
            exposure: common::Exposure::default(),
            states: HashMap::new(),
            stats: Stats::default(),
        })
    }

    /// The coin's z of price and of average vs its current market's strike, for the window
    /// closing at `close` (None: no market for that window, strike not announced, σ cold,
    /// or the price is stale).
    fn reading(&self, ctx: &Ctx, c: usize, close: i64) -> Option<Reading> {
        let coin = &self.coins[c];
        let (market, cur_close) = coin.cur?;
        if cur_close != close {
            return None;
        }
        let strike = match ctx.meta(market).rule? {
            Rule::AtLeast(k) | Rule::Above(k) => k as f64 / E10_SCALE as f64,
            _ => return None,
        };
        let now = ctx.now_ms();
        if now - coin.last_src > self.max_print_age_ms {
            return None;
        }
        let price = if self.use_spot {
            let quote = ctx.spot(Venue::Coinbase, &coin.spot_symbol)?;
            if quote.px <= 0 || now - quote.exchange_ms > self.max_spot_age_ms {
                return None;
            }
            quote.px as f64 / E10_SCALE as f64
        } else {
            coin.last_px
        };
        let average = match self.avg {
            AvgMode::Window => (coin.win_close == close && coin.win_n > 0).then(|| coin.win_sum / f64::from(coin.win_n))?,
            AvgMode::Trail => (!coin.trail.is_empty()).then(|| coin.trail_sum / coin.trail.len() as f64)?,
        };
        let scale = coin.vol.sigma()? * 60_f64.sqrt();
        if scale <= 0.0 {
            return None;
        }
        Some(Reading { zp: (price - strike) / scale, za: (average - strike) / scale })
    }

    /// Signed for the side: + means "on the side's side of the strike".
    fn signed(reading: Reading, side: usize) -> Reading {
        if side == 0 {
            reading
        } else {
            Reading { zp: -reading.zp, za: -reading.za }
        }
    }

    fn entry_ok_own(&self, r: Reading) -> bool {
        r.zp > self.entry_z && r.za > self.entry_avg_z
    }

    /// Which own condition fails for holding (None: both hold as `exit_rule` requires).
    fn hold_fail_own(&self, r: Reading) -> Option<&'static str> {
        let price_ok = r.zp > self.exit_z;
        let avg_ok = r.za > self.exit_avg_z;
        match self.exit_rule {
            ExitRule::Either => {
                if !price_ok {
                    Some("price")
                } else if !avg_ok {
                    Some("avg")
                } else {
                    None
                }
            }
            ExitRule::Price => (!price_ok).then_some("price"),
            ExitRule::Both => (!price_ok && !avg_ok).then_some("price"),
        }
    }

    /// (breadth, mean signed z of price, leader agrees) over the other coins. For entries a
    /// coin without a reading counts as not agreeing; for holding (`unknown_agrees`) it
    /// counts as agreeing, so missing data never forces an exit.
    fn cross(&self, ctx: &Ctx, c: usize, close: i64, side: usize) -> (i64, Option<f64>, bool) {
        self.cross_with(ctx, c, close, side, false)
    }

    fn cross_with(&self, ctx: &Ctx, c: usize, close: i64, side: usize, unknown_agrees: bool) -> (i64, Option<f64>, bool) {
        let mut breadth = 0;
        let mut zsum = 0.0;
        let mut zn = 0.0;
        let mut leader_ok = true;
        for o in 0..self.coins.len() {
            if o == c {
                continue;
            }
            let reading = self.reading(ctx, o, close).map(|r| Self::signed(r, side));
            let agrees = match reading {
                Some(r) => r.zp > 0.0 && r.za > 0.0,
                None => unknown_agrees,
            };
            if agrees {
                breadth += 1;
            }
            if let Some(r) = reading {
                zsum += r.zp;
                zn += 1.0;
            }
            if self.leader == Some(o) {
                leader_ok = agrees;
            }
        }
        (breadth, (zn > 0.0).then(|| zsum / zn), leader_ok)
    }

    fn uses_cross(&self) -> bool {
        self.breadth_min > 0 || self.breadth_exit > 0 || self.leader.is_some() || self.xz_min.is_some() || self.xz_exit.is_some()
    }

    fn cross_entry_ok(&self, ctx: &Ctx, c: usize, close: i64, side: usize) -> bool {
        if !self.uses_cross() {
            return true;
        }
        let (breadth, xz, leader_ok) = self.cross(ctx, c, close, side);
        let breadth_min = if self.leader == Some(c) { self.breadth_min.max(self.leader_self_breadth) } else { self.breadth_min };
        breadth >= breadth_min && self.xz_min.is_none_or(|min| xz.is_some_and(|z| z >= min)) && (self.leader.is_none() || self.leader == Some(c) || leader_ok)
    }

    fn cross_hold_ok(&self, ctx: &Ctx, c: usize, close: i64, side: usize) -> bool {
        if !(self.breadth_exit > 0 || self.xz_exit.is_some() || self.leader_exit) {
            return true;
        }
        let (breadth, xz, leader_ok) = self.cross_with(ctx, c, close, side, true);
        breadth >= self.breadth_exit && self.xz_exit.is_none_or(|min| xz.is_none_or(|z| z >= min)) && (!self.leader_exit || self.leader.is_none() || self.leader == Some(c) || leader_ok)
    }

    fn place(&mut self, ctx: &mut Ctx, request: OrderRequest) -> OrderId {
        self.exposure.placed();
        ctx.place(request)
    }

    fn evaluate(&mut self, c: usize, ctx: &mut Ctx) {
        if !self.coins[c].traded {
            return;
        }
        let Some((market, close)) = self.coins[c].cur else { return };
        let now = ctx.now_ms();
        let left = close - now;
        if left <= 0 {
            self.coins[c].cur = None;
            return;
        }
        let reading = self.reading(ctx, c, close);
        // Debounce bookkeeping for both sides.
        for side in 0..2 {
            let ok = reading.is_some_and(|r| self.entry_ok_own(Self::signed(r, side)));
            let since = &mut self.coins[c].since[side];
            if ok {
                since.get_or_insert(now);
            } else {
                *since = None;
            }
        }
        let position = ctx.position(market);
        let maker_id = self.states.get(&market).and_then(|state| state.maker);
        let other_open = ctx.open_orders().any(|order| order.req.market == market && Some(order.id) != maker_id);
        if position != 0 {
            if let Some(id) = maker_id {
                if ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                    ctx.cancel(id);
                }
            }
            if other_open {
                return;
            }
            let side = if position > 0 { 0 } else { 1 };
            let reason = if left <= self.flatten_ms {
                Some("flatten")
            } else {
                match reading {
                    // Data unusable: hold until it returns or the flatten time comes.
                    None => None,
                    Some(r) => self.hold_fail_own(Self::signed(r, side)).or_else(|| (!self.cross_hold_ok(ctx, c, close, side)).then_some("cross")),
                }
            };
            let Some(reason) = reason else { return };
            // "Sell as soon as": a lagging book does not delay the exit (its price is limited
            // by `exit_slip`); counted so the share is visible.
            if reason != "flatten" && !self.fresh.fresh(market) {
                self.stats.exits_on_stale_book += 1;
            }
            self.exit_now(market, reason, left, ctx);
            return;
        }
        if other_open {
            return;
        }
        let elapsed = WINDOW_MS - left;
        let window_open = left >= self.last_entry_ms && left > self.flatten_ms && elapsed >= self.min_elapsed_ms;
        // Which side (if any) qualifies for entry now.
        let mut want: Option<usize> = None;
        if window_open {
            if let Some(r) = reading {
                for side in 0..2 {
                    if !self.sides[side] || !self.entry_ok_own(Self::signed(r, side)) {
                        continue;
                    }
                    if self.coins[c].since[side].is_none_or(|since| now - since < self.confirm_ms) {
                        continue;
                    }
                    if !self.cross_entry_ok(ctx, c, close, side) {
                        continue;
                    }
                    want = Some(side);
                    break;
                }
            }
        }
        let state = self.states.entry(market).or_default();
        let allowed = state.entry_fills < self.max_entries && now - state.last_exit_ms >= self.cooldown_ms;
        let fresh = self.fresh.fresh(market);
        let Some(book) = ctx.book(market) else { return };
        // The price to pay for the wanted side, as taker (best opposite) or maker (join).
        let quote = want.and_then(|side| {
            let order_side = if side == 0 { Side::Bid } else { Side::Ask };
            let level = if self.maker { common::best_to_join(book, order_side) } else { common::best_to_take(book, order_side) };
            level.map(|(px, _)| (order_side, px, common::paid(order_side, px)))
        });
        let quote = quote.filter(|(_, px, paid)| (1..10_000).contains(px) && *paid >= self.min_px && *paid <= self.max_px);
        if let Some(id) = maker_id {
            // A resting maker entry: keep it only while the side still qualifies at the
            // same price (re-pegged after the cancel is confirmed).
            let keep = match (quote, ctx.open_order(id)) {
                (Some((order_side, px, _)), Some(order)) => order.req.side == order_side && order.req.px == px,
                _ => false,
            };
            if !keep && ctx.open_order(id).is_some_and(|order| !order.cancel_sent) {
                ctx.cancel(id);
            }
            return;
        }
        let Some((order_side, px, paid)) = quote else { return };
        if !allowed || !fresh {
            return;
        }
        let (tif, post_only, tag) = if self.maker { (Tif::Gtc, true, TAG_MAKE) } else { (Tif::Ioc, false, TAG_TAKE) };
        let id = self.place(ctx, OrderRequest { market, side: order_side, px, qty: self.qty, tif, post_only, expire_ms: None, tag });
        if self.maker {
            self.states.entry(market).or_default().maker = Some(id);
        }
        let ticker = ctx.ticker(market).to_owned();
        ctx.note(|| format!("itm: ENTER {ticker} {order_side:?} px {px} paid {paid} left {left} ms"));
    }

    /// Sells the whole position with an IOC at the resting prices.
    fn exit_now(&mut self, market: MarketId, reason: &'static str, left: i64, ctx: &mut Ctx) {
        let position = ctx.position(market);
        if position == 0 || ctx.open_orders().any(|order| order.req.market == market && order.req.tag == TAG_EXIT) {
            return;
        }
        // The flatten is fully marketable, with or without a visible book (it must not leave
        // anything for the settlement minute); a condition exit accepts at most `exit_slip`
        // below the best price seen.
        let exit = if reason == "flatten" {
            Some(if position > 0 { (Side::Ask, 10) } else { (Side::Bid, 9_990) })
        } else {
            let Some(book) = ctx.book(market) else { return };
            if position > 0 {
                book.best_bid().map(|(px, _)| (Side::Ask, (px - self.exit_slip).max(10)))
            } else {
                book.best_ask().map(|(px, _)| (Side::Bid, (px + self.exit_slip).min(9_990)))
            }
        };
        let Some((order_side, px)) = exit else { return };
        let meta = ctx.meta(market);
        let Some(px) = (if order_side == Side::Ask { common::snap_up(meta, px) } else { common::snap_down(meta, px) }) else { return };
        self.place(ctx, OrderRequest { market, side: order_side, px, qty: position.abs(), tif: Tif::Ioc, post_only: false, expire_ms: None, tag: TAG_EXIT });
        let now = ctx.now_ms();
        let first = self.states.get(&market).is_none_or(|state| state.entry_ms > 0);
        match reason {
            _ if !first => self.stats.exit_retries += 1,
            "flatten" => self.stats.exits_flatten += 1,
            "price" => self.stats.exits_price += 1,
            "avg" => self.stats.exits_avg += 1,
            "cross" => self.stats.exits_cross += 1,
            _ => self.stats.exits_unknown += 1,
        }
        let state = self.states.entry(market).or_default();
        state.last_exit_ms = now;
        if state.entry_ms > 0 {
            self.stats.hold_ms_sum += now - state.entry_ms;
            self.stats.holds += 1;
            state.entry_ms = 0;
        }
        let ticker = ctx.ticker(market).to_owned();
        ctx.note(|| format!("itm: EXIT {ticker} {reason} pos {position} limit {px} left {left} ms"));
    }

    fn on_print(&mut self, c: usize, src_ms: i64, value: f64) {
        let coin = &mut self.coins[c];
        if src_ms <= coin.last_src {
            return;
        }
        coin.last_src = src_ms;
        coin.last_px = value;
        coin.vol.observe(src_ms, value);
        let close = (src_ms.div_euclid(WINDOW_MS) + 1) * WINDOW_MS;
        if coin.win_close != close {
            coin.win_close = close;
            coin.win_sum = 0.0;
            coin.win_n = 0;
        }
        coin.win_sum += value;
        coin.win_n += 1;
        coin.trail.push_back((src_ms, value));
        coin.trail_sum += value;
        while coin.trail.front().is_some_and(|(at, _)| *at <= src_ms - self.avg_ms) {
            let (_, old) = coin.trail.pop_front().unwrap_or_default();
            coin.trail_sum -= old;
        }
    }
}

impl Strategy for Itm {
    fn interest(&self, meta: &MarketMeta) -> bool {
        meta.family == Some(Family::Up15m) && self.by_coin.contains_key(&meta.coin)
    }

    fn on_start(&mut self, ctx: &mut Ctx) {
        self.exposure.on_start(ctx);
    }

    fn on_event(&mut self, event: &Event, ctx: &mut Ctx) {
        match event {
            Event::Book { market, exchange_ms } => {
                let now = ctx.now_ms();
                self.fresh.on_book(*market, *exchange_ms, now);
                let meta = ctx.meta(*market);
                let Some(&c) = self.by_coin.get(&meta.coin) else { return };
                let Some(close) = meta.close_ms else { return };
                if now < close - WINDOW_MS || now >= close {
                    return;
                }
                if self.coins[c].cur.is_none_or(|(m, _)| m != *market) {
                    self.coins[c].cur = Some((*market, close));
                    self.coins[c].since = [None, None];
                }
                self.evaluate(c, ctx);
            }
            Event::Index { index, src_ms, value } => {
                let name = ctx.index_name(*index);
                let Some(&c) = self.by_index.get(name) else { return };
                self.on_print(c, *src_ms, *value as f64 / E10_SCALE as f64);
                if self.uses_cross() {
                    for o in 0..self.coins.len() {
                        self.evaluate(o, ctx);
                    }
                } else {
                    self.evaluate(c, ctx);
                }
            }
            Event::Spot { symbol, .. } if self.use_spot => {
                let name = ctx.symbol_name(*symbol);
                let coin = name.split(['-', '/']).next().unwrap_or("").to_owned();
                if let Some(&c) = self.by_coin.get(&coin) {
                    self.evaluate(c, ctx);
                }
            }
            _ => {}
        }
    }

    fn on_order(&mut self, update: &OrderUpdate, ctx: &mut Ctx) {
        self.exposure.on_order(update, ctx);
        match update {
            OrderUpdate::Fill(fill) if fill.tag == TAG_TAKE || fill.tag == TAG_MAKE => {
                let state = self.states.entry(fill.market).or_default();
                if state.entry_ms == 0 {
                    state.entry_fills += 1;
                    state.entry_ms = ctx.now_ms();
                    // The flatten does not wait for market data: a clock sells at T − flatten_s.
                    if let (Some(close), false) = (ctx.meta(fill.market).close_ms, state.timer_armed) {
                        state.timer_armed = true;
                        ctx.timer_at((close - self.flatten_ms) * 1000, u64::from(fill.market));
                    }
                    if fill.side == Side::Bid {
                        self.stats.entries_yes += 1;
                    } else {
                        self.stats.entries_no += 1;
                    }
                    let left = ctx.meta(fill.market).close_ms.map_or(0, |close| close - fill.exchange_ms);
                    let bucket = match left {
                        600_000.. => 0,
                        300_000..=599_999 => 1,
                        180_000..=299_999 => 2,
                        _ => 3,
                    };
                    self.stats.entry_left_hist[bucket] += 1;
                    let paid = common::paid(fill.side, fill.px);
                    let bucket = match paid {
                        ..=2_999 => 0,
                        3_000..=4_999 => 1,
                        5_000..=6_999 => 2,
                        7_000..=8_499 => 3,
                        _ => 4,
                    };
                    self.stats.entry_paid_hist[bucket] += 1;
                }
                if fill.tag == TAG_MAKE && ctx.open_order(fill.id).is_none() {
                    state.maker = None;
                }
            }
            OrderUpdate::Rejected { id, .. } | OrderUpdate::Cancelled { id, .. } | OrderUpdate::CancelTooLate { id } => {
                for state in self.states.values_mut() {
                    if state.maker == Some(*id) {
                        state.maker = None;
                    }
                }
            }
            _ => {}
        }
    }

    fn on_timer(&mut self, tag: u64, ctx: &mut Ctx) {
        let market = tag as MarketId;
        let Some(close) = ctx.meta(market).close_ms else { return };
        let left = close - ctx.now_ms();
        let position = ctx.position(market);
        if left <= 0 || position == 0 {
            // A later entry arms a new timer.
            if let Some(state) = self.states.get_mut(&market) {
                state.timer_armed = false;
            }
            return;
        }
        if left <= self.flatten_ms {
            self.exit_now(market, "flatten", left, ctx);
        }
        // Retry once a second until flat or closed.
        ctx.timer_at(ctx.now_us() + 1_000_000, tag);
    }

    fn on_settlement(&mut self, settlement: &Settlement, _ctx: &mut Ctx) {
        self.stats.settled_markets += 1;
        if settlement.position != 0 {
            self.stats.settled_with_position += 1;
        }
        self.states.remove(&settlement.market);
    }

    fn summary(&self) -> serde_json::Value {
        let s = &self.stats;
        let mut out = self.exposure.json();
        out["freshness"] = serde_json::json!({
            "stale_book_skips": self.fresh.stale_skips,
            "book_lag_hist_le100_500_1500_5000_30000_more": self.fresh.lag_hist,
            "worst_book_lag_ms": self.fresh.worst_lag_ms,
        });
        out["entries_yes"] = s.entries_yes.into();
        out["entries_no"] = s.entries_no.into();
        out["exits"] = serde_json::json!({"price": s.exits_price, "avg": s.exits_avg, "cross": s.exits_cross, "flatten": s.exits_flatten, "other": s.exits_unknown, "on_stale_book": s.exits_on_stale_book, "retries": s.exit_retries});
        out["mean_hold_s"] = (if s.holds > 0 { s.hold_ms_sum as f64 / s.holds as f64 / 1000.0 } else { 0.0 }).into();
        out["entry_left_hist_ge600_300_180_less"] = serde_json::json!(s.entry_left_hist);
        out["entry_paid_hist_lt30_50_70_85_ge85"] = serde_json::json!(s.entry_paid_hist);
        out["settled_markets"] = s.settled_markets.into();
        out["settled_with_position"] = s.settled_with_position.into();
        out
    }
}
