//! The strategy interface.
//!
//! A strategy is Rust code reacting to events. It only ever sees what would have reached
//! it by then: market data after the feed delay, its own order updates after the response
//! delay; settlement after Kalshi determines it. It acts through `Ctx` — orders, cancels,
//! timers — and those actions reach the exchange after the entry delay. There is no way
//! to read the future: the engine holds the world and the view apart.
//!
//! Parameters come from a TOML table (`params`), so sweeps need no recompilation.
//!
//! This is an API for strategies to come: the bundled ones use only part of it.
#![allow(dead_code)]

use std::collections::HashMap;

use qhsim_core::{
    book::Book,
    market::MarketMeta,
    settle::IndexSeries,
    store::{Life, SpotKind, Venue},
    units::{Px, Qty, E10},
};
use rust_decimal::Decimal;

use super::types::{MarketId, OrderId, OrderRequest, OrderUpdate, Settlement, Us};

/// A market event as the strategy receives it (the view is already updated).
#[derive(Debug, Clone)]
pub enum Event<'a> {
    /// The book of `market` changed (snapshot or delta); read it with `ctx.book(market)`.
    Book { market: MarketId, exchange_ms: i64 },
    /// A public trade. `taker_yes`: the taker bought YES at `px` (YES price).
    Trade { market: MarketId, taker_yes: bool, px: Px, qty: Qty, exchange_ms: i64 },
    /// A CF Benchmarks print of index `index` (read history with `ctx.index(index)`).
    Index { index: u16, src_ms: i64, value: E10 },
    Spot { venue: Venue, symbol: u16, kind: SpotKind, px: E10, bid: E10, ask: E10, qty: i64, exchange_ms: i64 },
    Lifecycle { market: MarketId, what: &'a Life },
    /// The feed was reset: every book is dark until its next snapshot.
    Dark,
}

/// Latest spot quote per (venue, symbol).
#[derive(Debug, Clone, Copy, Default)]
pub struct SpotQuote {
    pub px: E10,
    pub bid: E10,
    pub ask: E10,
    pub exchange_ms: i64,
    pub delivered_us: Us,
}

#[derive(Debug, Clone, Default)]
pub struct ViewBook {
    pub book: Book,
    pub valid: bool,
    pub updated_us: Us,
}

/// Everything the strategy has been told about the market.
#[derive(Default)]
pub struct View {
    pub books: Vec<ViewBook>,
    pub index: Vec<IndexSeries>,
    /// (source ms, value, delivered µs) of the newest print per index.
    pub index_last: Vec<Option<(i64, E10, Us)>>,
    pub spot: HashMap<(Venue, u16), SpotQuote>,
}

impl View {
    pub fn ensure_market(&mut self, market: MarketId) {
        if self.books.len() <= market as usize {
            self.books.resize_with(market as usize + 1, ViewBook::default);
        }
    }

    pub fn ensure_index(&mut self, index: u16) {
        if self.index.len() <= index as usize {
            self.index.resize_with(index as usize + 1, IndexSeries::default);
            self.index_last.resize(index as usize + 1, None);
        }
    }
}

/// An order as the strategy knows it.
#[derive(Debug, Clone)]
pub struct OpenOrder {
    pub id: OrderId,
    pub req: OrderRequest,
    pub filled: Qty,
    /// Set once the exchange's acceptance has been delivered.
    pub accepted: bool,
    pub cancel_sent: bool,
}

/// The account as the strategy knows it (from delivered updates only).
#[derive(Default)]
pub struct AccountView {
    pub cash: Decimal,
    pub positions: HashMap<MarketId, Qty>,
    pub open: HashMap<OrderId, OpenOrder>,
    pub fees: Decimal,
}

/// What a strategy may know about a market: no results, no posted settlement values, and
/// — for the 15-minute families, whose strike is the average of the 60 prints before open,
/// i.e. the very prints that settle the previous window — no strike until Kalshi announces
/// it at open (the engine reveals it when that lifecycle message is delivered). Hourly
/// ladder strikes are part of the listing and stay visible. Provenance goes too: which
/// recorders kept a market (e.g. the strikes the harvest bot chose late in the hour) is
/// knowledge from later in the hour.
pub fn public_meta(meta: &MarketMeta) -> MarketMeta {
    let mut public = meta.clone();
    public.result_yes = None;
    public.expiration_value = None;
    public.sources.clear();
    public.inferred.clear();
    if !matches!(public.family, Some(qhsim_core::market::Family::HourAbove | qhsim_core::market::Family::HourRange)) {
        public.rule = None;
    }
    public
}

/// The run's names: markets, indices, spot symbols, and each market's metadata.
#[derive(Default)]
pub struct Registry {
    pub tickers: Vec<String>,
    /// Full metadata, engine-only (results, strikes before they are announced).
    pub metas: Vec<MarketMeta>,
    /// What strategies see (`public_meta`, strikes revealed as announced).
    pub public: Vec<MarketMeta>,
    by_ticker: HashMap<String, MarketId>,
    pub indices: Vec<String>,
    by_index: HashMap<String, u16>,
    pub symbols: Vec<String>,
    by_symbol: HashMap<String, u16>,
}

impl Registry {
    pub fn market(&mut self, ticker: &str, known: &HashMap<String, MarketMeta>) -> MarketId {
        if let Some(id) = self.by_ticker.get(ticker) {
            return *id;
        }
        let id = self.tickers.len() as MarketId;
        self.tickers.push(ticker.to_owned());
        let meta = known.get(ticker).cloned().unwrap_or_else(|| MarketMeta::new(ticker));
        self.public.push(public_meta(&meta));
        self.metas.push(meta);
        self.by_ticker.insert(ticker.to_owned(), id);
        id
    }

    pub fn index(&mut self, name: &str) -> u16 {
        if let Some(id) = self.by_index.get(name) {
            return *id;
        }
        let id = self.indices.len() as u16;
        self.indices.push(name.to_owned());
        self.by_index.insert(name.to_owned(), id);
        id
    }

    pub fn symbol(&mut self, name: &str) -> u16 {
        if let Some(id) = self.by_symbol.get(name) {
            return *id;
        }
        let id = self.symbols.len() as u16;
        self.symbols.push(name.to_owned());
        self.by_symbol.insert(name.to_owned(), id);
        id
    }

    pub fn market_id(&self, ticker: &str) -> Option<MarketId> {
        self.by_ticker.get(ticker).copied()
    }

    pub fn index_id(&self, name: &str) -> Option<u16> {
        self.by_index.get(name).copied()
    }

    pub fn symbol_id(&self, name: &str) -> Option<u16> {
        self.by_symbol.get(name).copied()
    }
}

#[derive(Debug, Clone)]
pub enum Action {
    Place(OrderId, OrderRequest),
    Cancel(OrderId),
    Timer(Us, u64),
}

/// The strategy's handle on the simulation during a callback.
pub struct Ctx<'a> {
    pub(crate) now_us: Us,
    pub(crate) view: &'a View,
    pub(crate) registry: &'a Registry,
    pub(crate) account: &'a AccountView,
    pub(crate) actions: &'a mut Vec<Action>,
    pub(crate) next_order: &'a mut OrderId,
    pub(crate) trace: &'a mut Vec<String>,
    pub(crate) tracing: bool,
}

impl Ctx<'_> {
    /// The strategy's clock (when this event reached it), Unix µs.
    pub fn now_us(&self) -> Us {
        self.now_us
    }

    pub fn now_ms(&self) -> i64 {
        self.now_us.div_euclid(1000)
    }

    /// The book as delivered so far; `None` while it is dark (no snapshot since a reset).
    pub fn book(&self, market: MarketId) -> Option<&Book> {
        self.view.books.get(market as usize).filter(|view| view.valid).map(|view| &view.book)
    }

    /// The market's public metadata (see `public_meta`: no results; 15-minute strikes only
    /// once announced).
    pub fn meta(&self, market: MarketId) -> &MarketMeta {
        &self.registry.public[market as usize]
    }

    pub fn ticker(&self, market: MarketId) -> &str {
        &self.registry.tickers[market as usize]
    }

    /// Markets the run has seen so far (ids are dense: 0..count).
    pub fn market_count(&self) -> usize {
        self.registry.tickers.len()
    }

    pub fn market_id(&self, ticker: &str) -> Option<MarketId> {
        self.registry.market_id(ticker)
    }

    /// CF prints delivered so far for an index ("BRTI", "ETHUSD_RTI", …).
    pub fn index(&self, name: &str) -> Option<&IndexSeries> {
        self.registry.index_id(name).and_then(|id| self.view.index.get(id as usize))
    }

    /// The newest delivered print of an index: (source ms, value, delivered µs).
    pub fn index_last(&self, name: &str) -> Option<(i64, E10, Us)> {
        self.registry.index_id(name).and_then(|id| self.view.index_last.get(id as usize).copied().flatten())
    }

    pub fn index_name(&self, index: u16) -> &str {
        &self.registry.indices[index as usize]
    }

    pub fn spot(&self, venue: Venue, symbol: &str) -> Option<SpotQuote> {
        self.registry.symbol_id(symbol).and_then(|id| self.view.spot.get(&(venue, id)).copied())
    }

    pub fn symbol_name(&self, symbol: u16) -> &str {
        &self.registry.symbols[symbol as usize]
    }

    /// Net YES contracts (hundredths) held in a market, as known from delivered fills.
    pub fn position(&self, market: MarketId) -> Qty {
        self.account.positions.get(&market).copied().unwrap_or(0)
    }

    pub fn cash(&self) -> Decimal {
        self.account.cash
    }

    pub fn open_orders(&self) -> impl Iterator<Item = &OpenOrder> {
        self.account.open.values()
    }

    pub fn open_order(&self, id: OrderId) -> Option<&OpenOrder> {
        self.account.open.get(&id)
    }

    /// Sends an order (it reaches the exchange after the entry delay). Returns its id.
    pub fn place(&mut self, request: OrderRequest) -> OrderId {
        let id = *self.next_order;
        *self.next_order += 1;
        self.actions.push(Action::Place(id, request));
        id
    }

    pub fn cancel(&mut self, id: OrderId) {
        self.actions.push(Action::Cancel(id));
    }

    /// Calls `on_timer(tag)` at `at_us` (strategy clock).
    pub fn timer_at(&mut self, at_us: Us, tag: u64) {
        self.actions.push(Action::Timer(at_us.max(self.now_us), tag));
    }

    /// A line in the run trace (kept only when tracing is on).
    pub fn note(&mut self, text: impl FnOnce() -> String) {
        if self.tracing {
            let line = format!("{} {}", qhsim_core::time::utc_stamp(self.now_ms()), text());
            self.trace.push(line);
        }
    }
}

/// A trading strategy.
pub trait Strategy {
    /// Which markets this strategy follows (books and trades of others are skipped).
    fn interest(&self, meta: &MarketMeta) -> bool {
        let _ = meta;
        true
    }
    fn on_start(&mut self, ctx: &mut Ctx) {
        let _ = ctx;
    }
    fn on_event(&mut self, event: &Event, ctx: &mut Ctx);
    fn on_order(&mut self, update: &OrderUpdate, ctx: &mut Ctx) {
        let _ = (update, ctx);
    }
    fn on_timer(&mut self, tag: u64, ctx: &mut Ctx) {
        let _ = (tag, ctx);
    }
    fn on_settlement(&mut self, settlement: &Settlement, ctx: &mut Ctx) {
        let _ = (settlement, ctx);
    }
    /// Strategy-specific numbers for the report.
    fn summary(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
}
