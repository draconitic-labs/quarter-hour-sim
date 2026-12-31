//! Run reports: what a strategy did, what it earned, how sure that is, and how much of it
//! rests on assumptions rather than recorded liquidity.

use std::{collections::BTreeMap, path::Path};

use qhsim_core::{
    book::Side,
    time::{utc_date, utc_stamp},
    units::{fmt_px, fmt_qty},
};
use rand::{Rng, SeedableRng};
use rust_decimal::{prelude::ToPrimitive, Decimal};
use serde::Serialize;

use crate::sim::{RunResult, MARKOUTS_US};

/// How much of a result rests on recorded evidence (see README "Fidelity tiers").
pub fn tier(result: &RunResult, trusted_receive: bool) -> (&'static str, String) {
    if let Some(synthetic) = &result.synthetic {
        return ("D", format!("{synthetic}; index paths resampled from recorded returns; markets listed by Kalshi's rules; books generated — tests robustness, not evidence of edge"));
    }
    if result.periods.iter().any(|period| period.dataset == "bf") {
        return ("B", "tape replay (backfill): indicative top of book from one-minute candles, no depth; taker orders refused; resting orders filled only by recorded trades through their price (at-price trades too under the optimistic model)".into());
    }
    if let Some(reactive) = &result.reactive {
        return ("C", format!("{reactive}; recorded CF/spot path; order flow from the fitted model (see calib/generator.md and the generator validation report)"));
    }
    let recorded = result.queue == "risk-averse" && result.latency == "home" && trusted_receive && result.scenario.is_empty();
    if recorded {
        ("A", "replay of recorded liquidity; risk-averse queue; recorded feed arrival and measured order delays".into())
    } else {
        let mut why = Vec::new();
        if result.queue != "risk-averse" {
            why.push(format!("queue model {}", result.queue));
        }
        if result.latency != "home" {
            why.push(format!("latency profile {}", result.latency));
        }
        if !trusted_receive {
            why.push("feed arrival modelled (dataset lacks faithful receive times)".into());
        }
        if !result.scenario.is_empty() {
            why.push(format!("altered conditions: {}", result.scenario));
        }
        ("B", format!("replay of recorded liquidity; assumption doing work: {}", why.join("; ")))
    }
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub tier: String,
    pub tier_reason: String,
    pub pnl: f64,
    pub pnl_interval_90: Option<(f64, f64)>,
    pub days: usize,
    pub fees: f64,
    pub markets_traded: usize,
    pub markets_won: usize,
    pub markets_lost: usize,
    pub fills: usize,
    pub contracts: f64,
    pub maker_contracts: f64,
    pub taker_contracts: f64,
    /// Contract-weighted mean of (mid after − price), in cents, our side's sign:
    /// [1 s, 10 s, 60 s, settlement]; maker and taker separately.
    pub markout_maker_cents: [Option<f64>; 4],
    pub markout_taker_cents: [Option<f64>; 4],
    pub unsettled_cost: f64,
}

fn dec(value: Decimal) -> f64 {
    value.to_f64().unwrap_or(f64::NAN)
}

pub fn summarize(result: &RunResult, trusted_receive: bool, seed: u64) -> Summary {
    let (tier, tier_reason) = tier(result, trusted_receive);
    let pnl: f64 = result.markets.iter().map(|market| dec(market.pnl)).sum();
    // Day-block bootstrap: coins in one quarter-hour move together, so markets are not
    // independent; whole UTC days are resampled.
    let mut by_day: BTreeMap<String, f64> = BTreeMap::new();
    for market in &result.markets {
        let close = market.close_ms.or_else(|| qhsim_core::market::MarketMeta::new(&market.ticker).close_ms).unwrap_or_default();
        *by_day.entry(utc_date(close)).or_default() += dec(market.pnl);
    }
    let days: Vec<f64> = by_day.values().copied().collect();
    let interval = (days.len() >= 3).then(|| {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ 0xB007);
        let mut totals: Vec<f64> = (0..4000).map(|_| (0..days.len()).map(|_| days[rng.gen_range(0..days.len())]).sum()).collect();
        totals.sort_by(|a, b| a.total_cmp(b));
        (totals[(totals.len() as f64 * 0.05) as usize], totals[(totals.len() as f64 * 0.95) as usize])
    });
    let mut markout = [[(0.0_f64, 0.0_f64); 4]; 2];
    let (mut maker, mut taker) = (0.0, 0.0);
    for record in &result.fills {
        let fill = &record.fill;
        let qty = fill.qty as f64 / 100.0;
        let which = usize::from(fill.taker);
        if fill.taker {
            taker += qty;
        } else {
            maker += qty;
        }
        let sign = match fill.side {
            Side::Bid => 1.0,
            Side::Ask => -1.0,
        };
        let px = fill.px as f64;
        for (horizon, mid) in record.mid_after.iter().enumerate() {
            if let Some(mid) = mid {
                markout[which][horizon].0 += sign * (mid - px) / 100.0 * qty;
                markout[which][horizon].1 += qty;
            }
        }
        if let Some(yes) = record.settled_yes {
            let value = if yes { 10_000.0 } else { 0.0 };
            markout[which][3].0 += sign * (value - px) / 100.0 * qty;
            markout[which][3].1 += qty;
        }
    }
    let average = |cell: (f64, f64)| (cell.1 > 0.0).then(|| cell.0 / cell.1);
    Summary {
        tier: tier.into(),
        tier_reason,
        pnl,
        pnl_interval_90: interval,
        days: days.len(),
        fees: dec(result.fees),
        markets_traded: result.markets.len(),
        markets_won: result.markets.iter().filter(|market| market.pnl > Decimal::ZERO).count(),
        markets_lost: result.markets.iter().filter(|market| market.pnl < Decimal::ZERO).count(),
        fills: result.fills.len(),
        contracts: maker + taker,
        maker_contracts: maker,
        taker_contracts: taker,
        markout_maker_cents: markout[0].map(average),
        markout_taker_cents: markout[1].map(average),
        unsettled_cost: dec(result.unsettled_cost),
    }
}

pub fn render(strategy: &str, params: &str, results: &[(RunResult, Summary)]) -> String {
    let mut out = format!("# qhsim run — `{strategy}`\n\n");
    if !params.trim().is_empty() {
        out.push_str(&format!("Parameters:\n\n```toml\n{}\n```\n\n", params.trim()));
    }
    let first = &results[0].0;
    let mut periods: Vec<String> = first.periods.iter().map(|period| format!("{} {} → {}", period.dataset, utc_stamp(period.from_ms), utc_stamp(period.to_ms))).collect();
    if let Some(synthetic) = &first.synthetic {
        periods.push(synthetic.clone());
    }
    out.push_str(&format!("Data: {} ({} store hours, {} records). Latency: {} ({}).", periods.join("; "), first.hours, first.records, first.latency, first.latency_provenance));
    if !first.scenario.is_empty() {
        out.push_str(&format!(" Altered conditions: **{}**.", first.scenario));
    }
    out.push_str("\n\n");
    out.push_str("| queue model | tier | P&L $ | 90% day-bootstrap | days | fees $ | markets won/lost | fills | contracts (maker/taker) | unsettled $ |\n|---|---|---|---|---|---|---|---|---|---|\n");
    for (result, summary) in results {
        let interval = summary.pnl_interval_90.map(|(low, high)| format!("{low:.2} … {high:.2}")).unwrap_or_else(|| "too few days".into());
        out.push_str(&format!(
            "| {} | {} | {:.2} | {} | {} | {:.2} | {}/{} | {} | {:.2} ({:.2}/{:.2}) | {:.2} |\n",
            result.label(), summary.tier, summary.pnl, interval, summary.days, summary.fees, summary.markets_won, summary.markets_lost, summary.fills, summary.contracts, summary.maker_contracts, summary.taker_contracts, summary.unsettled_cost
        ));
    }
    out.push_str("\nTiers: ");
    for (result, summary) in results {
        out.push_str(&format!("{} → **{}** ({}). ", result.label(), summary.tier, summary.tier_reason));
    }
    if results.iter().any(|(result, _)| result.multi_seed) {
        out.push_str("\n\n## Across seeds\n\nReactive and synthetic runs draw their order flow (and every run its delays) from the seed; one seed is one draw. Spread across seeds is part of the result.\n\n| queue model | seeds | P&L $ mean | median | min | max | contracts mean |\n|---|---|---|---|---|---|---|\n");
        let mut queues: Vec<&str> = results.iter().map(|(result, _)| result.queue.as_str()).collect();
        queues.dedup();
        for queue in queues {
            let mut pnl: Vec<f64> = results.iter().filter(|(result, _)| result.queue == queue).map(|(_, summary)| summary.pnl).collect();
            let contracts: f64 = results.iter().filter(|(result, _)| result.queue == queue).map(|(_, summary)| summary.contracts).sum::<f64>() / pnl.len() as f64;
            pnl.sort_by(|a, b| a.total_cmp(b));
            let mean = pnl.iter().sum::<f64>() / pnl.len() as f64;
            let median = if pnl.len() % 2 == 1 { pnl[pnl.len() / 2] } else { (pnl[pnl.len() / 2 - 1] + pnl[pnl.len() / 2]) / 2.0 };
            out.push_str(&format!("| {queue} | {} | {mean:.2} | {median:.2} | {:.2} | {:.2} | {contracts:.2} |\n", pnl.len(), pnl[0], pnl[pnl.len() - 1]));
        }
    }
    out.push_str("\n\n## Price movement after fills (cents per contract, our side's sign; + = moved our way)\n\n| queue model | kind | +1 s | +10 s | +60 s | settlement |\n|---|---|---|---|---|---|\n");
    let cell = |value: Option<f64>| value.map(|v| format!("{v:+.2}")).unwrap_or_else(|| "—".into());
    for (result, summary) in results {
        for (kind, row) in [("maker", summary.markout_maker_cents), ("taker", summary.markout_taker_cents)] {
            out.push_str(&format!("| {} | {kind} | {} | {} | {} | {} |\n", result.label(), cell(row[0]), cell(row[1]), cell(row[2]), cell(row[3])));
        }
    }
    let _ = MARKOUTS_US;
    out.push_str("\n## Evidence behind the fills\n\n| queue model | fills by how | displaced recorded volume | resting orders' share of their level (median; >50%) | orders placed / rejected / cancelled |\n|---|---|---|---|---|\n");
    for (result, _) in results {
        let mut how: Vec<String> = result.exchange.fills_by_how.iter().map(|(how, count)| format!("{how} {count}")).collect();
        how.sort();
        let rejected: u64 = result.orders.rejected.values().sum();
        let cancelled: u64 = result.orders.cancelled.values().sum();
        let mut shares = result.exchange.shares.clone();
        shares.sort_by(|a, b| a.total_cmp(b));
        let median = shares.get(shares.len() / 2).copied().unwrap_or(0.0);
        // A tape's displayed sizes are nominal, so a share of them means nothing.
        let level_share = if result.periods.iter().any(|period| period.dataset == "bf") {
            "n/a (tape: no depth)".to_owned()
        } else {
            format!("{:.1}%; {} of {}", 100.0 * median, result.exchange.majority_of_level, shares.len())
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} / {} / {} |\n",
            result.label(),
            how.join(", "),
            fmt_qty(result.exchange.displaced_volume),
            level_share,
            result.orders.placed,
            rejected,
            cancelled
        ));
    }
    out.push_str("\nDisplaced volume is recorded trading that would have hit contracts this strategy had already taken — replay cannot say where it would have gone. A large share of a level means the strategy's own orders would have changed what others did; both are reasons to prefer reactive-mode runs for that strategy.\n");
    // Largest market results under the first model.
    let mut markets: Vec<_> = first.markets.iter().collect();
    markets.sort_by(|a, b| b.pnl.abs().cmp(&a.pnl.abs()));
    out.push_str(&format!("\n## Largest market results ({})\n\n| market | result | net position | cost $ | fees $ | payout $ | P&L $ |\n|---|---|---|---|---|---|---|\n", first.label()));
    for market in markets.iter().take(25) {
        let result = match market.yes_won {
            Some(true) => "YES",
            Some(false) => "NO",
            None => "unsettled",
        };
        out.push_str(&format!("| {} | {} | {} | {:.4} | {:.4} | {:.2} | {:.4} |\n", market.ticker, result, fmt_qty(market.net_at_settle), dec(market.cash_flow), dec(market.fees), dec(market.payout), dec(market.pnl)));
    }
    if !first.fills.is_empty() {
        out.push_str(&format!("\n## First fills ({})\n\n| exchange time | market | side | price | qty | maker/taker | how |\n|---|---|---|---|---|---|---|\n", first.label()));
        for record in first.fills.iter().take(30) {
            let fill = &record.fill;
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {:?} |\n",
                utc_stamp(fill.exchange_ms),
                record.ticker,
                if fill.side == Side::Bid { "buy YES" } else { "buy NO / sell YES" },
                fmt_px(fill.px),
                fmt_qty(fill.qty),
                if fill.taker { "taker" } else { "maker" },
                fill.how
            ));
        }
    }
    if !first.strategy.is_null() {
        out.push_str(&format!("\n## Strategy's own numbers\n\n```json\n{}\n```\n", serde_json::to_string_pretty(&first.strategy).unwrap_or_default()));
    }
    out
}

/// Writes report.md, summary.json, fills.csv, markets.csv (+ trace.txt) for each model.
pub fn write(dir: &Path, strategy: &str, params: &str, results: &[(RunResult, Summary)]) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("report.md"), render(strategy, params, results))?;
    let summaries: Vec<_> = results.iter().map(|(result, summary)| serde_json::json!({"queue": result.queue, "seed": result.seed, "latency": result.latency, "summary": summary, "orders": result.orders, "exchange": result.exchange, "strategy": result.strategy, "periods": result.periods})).collect();
    std::fs::write(dir.join("summary.json"), serde_json::to_vec_pretty(&summaries)?)?;
    for (result, _) in results {
        let mut fills = String::from("exchange_ms,delivered_us,market,side,px,qty,taker,fee,how,tag,mid_1s,mid_10s,mid_60s,settled_yes\n");
        for record in &result.fills {
            let fill = &record.fill;
            let mid = |value: Option<f64>| value.map(|v| format!("{v}")).unwrap_or_default();
            fills.push_str(&format!(
                "{},{},{},{},{},{},{},{},{:?},{},{},{},{},{}\n",
                fill.exchange_ms,
                record.delivered_us,
                record.ticker,
                if fill.side == Side::Bid { "bid" } else { "ask" },
                fmt_px(fill.px),
                fmt_qty(fill.qty),
                fill.taker,
                fill.fee,
                fill.how,
                fill.tag,
                mid(record.mid_after[0]),
                mid(record.mid_after[1]),
                mid(record.mid_after[2]),
                record.settled_yes.map(|yes| if yes { "1" } else { "0" }).unwrap_or("")
            ));
        }
        std::fs::write(dir.join(format!("fills-{}.csv", result.file_label())), fills)?;
        let mut markets = String::from("market,yes_won,net,cash_flow,fees,payout,pnl,contracts_traded\n");
        for market in &result.markets {
            markets.push_str(&format!("{},{},{},{},{},{},{},{}\n", market.ticker, market.yes_won.map(|yes| yes.to_string()).unwrap_or_default(), fmt_qty(market.net_at_settle), market.cash_flow, market.fees, market.payout, market.pnl, fmt_qty(market.contracts_traded)));
        }
        std::fs::write(dir.join(format!("markets-{}.csv", result.file_label())), markets)?;
        if !result.trace.is_empty() {
            std::fs::write(dir.join(format!("trace-{}.txt", result.file_label())), result.trace.join("\n"))?;
        }
    }
    Ok(())
}
