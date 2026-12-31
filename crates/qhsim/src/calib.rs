//! Calibration from the recordings. Slice 2: latency.
//!
//! - **entry**: the bot's decision note (`mode_l_decision`, local time) → Kalshi's
//!   `created_ts_ms` for that order (exchange acceptance).
//! - **response**: `created_ts_ms` → the first `user_order` frame for it arriving here.
//! - **feed**: a book delta's exchange stamp (`ts_ms`) → its arrival here, summarised as
//!   one median per second (seconds with ≥ 5 deltas) from the faithful datasets. Delays
//!   move together over seconds (both this machine's connections show the same spikes,
//!   2026-10-10 23:00: median ≈ 60 ms, p99 0.8–1.8 s), so the model draws per second.
//!
//! Local and exchange clocks are compared directly; the machine's clock is NTP-synced,
//! and the measured delays are positive and stable (entry 9–15 ms, 2026-10-10).

use std::{collections::HashMap, path::Path};

use qhsim_core::store::{dataset_files, Body, Reader};
use serde_json::Value;

use crate::sim::latency::LatencySamples;

pub fn latency(store: &Path, datasets: &[&str]) -> anyhow::Result<LatencySamples> {
    let mut decisions: HashMap<String, i64> = HashMap::new();
    let mut created: HashMap<String, i64> = HashMap::new();
    let mut first_seen: HashMap<String, i64> = HashMap::new();
    let mut feed_us = Vec::new();
    let mut second: (i64, Vec<i64>) = (i64::MIN, Vec::new());
    for dataset in datasets {
        for path in dataset_files(store, dataset)? {
            let mut reader = Reader::open(&path)?;
            if !reader.header.recv_trusted {
                continue;
            }
            while let Some(rec) = reader.next_rec()? {
                match &rec.body {
                    Body::Delta { .. } => {
                        let at = rec.ex_ms.div_euclid(1000);
                        if at != second.0 {
                            if second.1.len() >= 5 {
                                second.1.sort_unstable();
                                feed_us.push(second.1[second.1.len() / 2] * 1000);
                            }
                            second = (at, Vec::new());
                        }
                        second.1.push(rec.recv_ms - rec.ex_ms);
                    }
                    Body::Note { kind, json } if kind == "mode_l_decision" => {
                        let note: Value = serde_json::from_str(json)?;
                        for id in note["client_ids"].as_array().into_iter().flatten().filter_map(Value::as_str) {
                            decisions.entry(id.to_owned()).or_insert(rec.recv_ms);
                        }
                    }
                    Body::Note { kind, json } if kind == "user_order" => {
                        let frame: Value = serde_json::from_str(json)?;
                        let msg = &frame["msg"];
                        if let (Some(id), Some(at)) = (msg["client_order_id"].as_str(), msg["created_ts_ms"].as_i64()) {
                            created.entry(id.to_owned()).or_insert(at);
                            first_seen.entry(id.to_owned()).or_insert(rec.recv_ms);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut entry_us: Vec<i64> = decisions.iter().filter_map(|(id, decided)| created.get(id).map(|at| (at - decided) * 1000)).filter(|value| *value >= 0).collect();
    let mut response_us: Vec<i64> = created.iter().filter_map(|(id, at)| first_seen.get(id).map(|seen| (seen - at) * 1000)).filter(|value| *value >= 0).collect();
    feed_us.retain(|value| *value >= 0);
    entry_us.sort_unstable();
    response_us.sort_unstable();
    feed_us.sort_unstable();
    let quantiles = |values: &[i64]| -> String {
        if values.is_empty() {
            return "none".into();
        }
        let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize] as f64 / 1000.0;
        format!("n={} p5 {:.1} p50 {:.1} p95 {:.1} ms", values.len(), at(0.05), at(0.5), at(0.95))
    };
    let provenance = format!(
        "measured from {}: entry {}; response {}; feed (per-second medians) {}",
        datasets.join("+"),
        quantiles(&entry_us),
        quantiles(&response_us),
        quantiles(&feed_us)
    );
    Ok(LatencySamples { entry_us, response_us, feed_us, provenance })
}
