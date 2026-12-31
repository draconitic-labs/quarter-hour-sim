# Quarter Hour Sim

A simulator for Kalshi's crypto markets. It replays recorded order books, or generates its own, lets a strategy trade into them with realistic delays, fees and queue position, and reports every fill and where it came from.

It's part of [Quarter Hour](https://flintglade.com/quarter-hour/), a free set of software and recordings for these markets.

It comes with 26 strategies for the 15-minute and hourly markets, 206 parameter files, and the recorder that collects the data.

## Try it

You need a current stable Rust toolchain.

```sh
cargo build --release
./target/release/qhsim run --strategy example --synthetic 24 --coins BTC
```

This works straight away, without data or an account. Synthetic mode makes up a day of Bitcoin prices, lists a market every 15 minutes with Kalshi's target rule, and fills the order books from a model fitted to real ones. The report is written to `~/.local/share/qhsim/runs/`.

## Replay real markets

The [Quarter Hour recordings](https://huggingface.co/datasets/flintglade/quarter-hour-recordings) hold every book change and trade from October 10 to December 31, 2026. A day is 3 to 6 GB.

```sh
pip install huggingface_hub
hf download flintglade/quarter-hour-recordings --repo-type dataset \
  --include "recorder/2026-10-20/*" --local-dir ~/.local/share/qhsim/raw
qhsim store ingest
qhsim run --strategy itm --params params/itm-S1-base.toml --dataset rec --from 2026-10-20T00 --to 2026-10-21T00
```

`QHSIM_STORE` or `--store` puts the data somewhere else.

To record your own, put a read-only Kalshi API key where `config/recorder.toml` says and run `qhsim-recorder run --config config/recorder.toml`. It has no code for placing orders. `packaging/qhsim-recorder.service` keeps it running under systemd.

## Strategies

`qhsim strategies` lists them with one line each. The source is in `crates/qhsim/src/strategies/`, one file each, and starts with what the strategy looks for.

| Names | Idea |
|---|---|
| `itm` | Hold the side the index and its settlement average are both on, and sell when either crosses back |
| `lock`, `carry`, `early` | Buy the likely side late, hold deep in-the-money hourly markets, or quote one side at the open |
| `mm`, `shock`, `flow`, `imbal` | Quote both sides, step in after a sudden move, follow large trades, or lean with the heavier side of the book |
| `spotlead`, `xcoin`, `xfer`, `listing` | Act when Coinbase, Bitcoin, the hourly ladder or the opening target moves before the 15-minute book does |
| `arb`, `curve`, `tails` | Trade prices that disagree across strikes and markets |
| `tsp` | Momentum and reversal in the index |
| `eng1` to `eng10` | Ten ways to detect a turn in the index, from Bayesian change detection to order-pattern statistics |

To write your own, copy `example.rs`, add it to the list in `strategies/mod.rs`, and implement the callbacks for market data, fills and timers. A strategy sees only what would have arrived by that moment, and never a result or settlement value in advance.

## What a run gives you

- Profit and loss, fees and fills, with an interval from resampling whole days when there are at least three
- The price 1, 10 and 60 seconds after every fill
- How each fill happened, how much of the recorded size it used, and how big your order was next to the rest of its level

```sh
qhsim run --strategy mm --synthetic 72 --seeds 5 --vol-mult 2       # wilder prices, five different paths
qhsim run --strategy itm --dataset rec --latency vps                 # a server near the exchange
qhsim run --strategy early --dataset rec --reactive 600              # books that react to your orders
```

## How far to trust it

Settlement values recomputed from the recorded index prices match Kalshi's in every one of 98,372 checks, and books rebuilt from changes match Kalshi's snapshots in 99.98% of 33,790. Fills and queue position are modelled: a recording shows how much was ahead of you, and not whose orders were cancelled. `--queue` runs the cautious, middle and optimistic answers side by side.

## Layout

| Path | What it is |
|---|---|
| `crates/qhsim` | The simulator, strategies, importer and book generator |
| `crates/qhsim-core` | Fixed-point prices, market types and the compact event format |
| `crates/qhsim-recorder` | The live recorder and the history downloader |
| `params/` | Settings for the strategies |

## License

MIT. Quarter Hour Sim isn't affiliated with Kalshi.
