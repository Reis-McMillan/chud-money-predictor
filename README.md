# chud-money-predictor

Event-driven forecasts of the Kalshi BTC 15-minute order book (KXBTC15M), and a replay engine for
resting-order strategies that pull their quotes before the book moves against them.

There are no time bars. Everything is indexed by **touch events**: the states of the book after a
millisecond that changed the best bid or ask, in price or size. A market has about 100,000 of them,
roughly 8 ms apart on average (3 ms at the median).

Pipeline: `download` + `kalshi` (raw data) → `build` (rebuild books, cache touch events) → `extras`
(trade flow, index, Coinbase) → `train` →
`forecast` → `backtest`. For the fill-aware strategy: `label` → `train-fills` → `values` → `backtest --values`.

## Data

| what | from | where it lands |
|---|---|---|
| Kalshi book, Kalshi ticker, BRTI (and Coinbase spot / futures) | archive bucket for old days, chud-money API for recent hours | `data/raw/<table>/date=YYYY-MM-DD/HH.parquet` |
| strikes, results, trades | Kalshi's public REST API | `data/raw/kalshi_markets/`, `data/raw/kalshi_trades/` |

- The backend moves old days to Google Cloud Storage and drops them from QuestDB (`chud-money/src/archive.rs`).
  Both sources have the same schema, and an hour already on disk is never fetched again.
- Trade history comes from Kalshi's REST API; newer backends also record trades live (`trades`, `coinbase-trades`,
  `perp-trades`), which nothing here reads yet. Kalshi's trade time, floored to the millisecond, equals the timestamp of
  the book change it caused, so trades and cancels can be told apart exactly.
- Kalshi's public rate limit allows about four pages of trades a second: 20 to 40 minutes per day of markets.
- Book rows are replayed in the order the recorder received them (`received_at`, then `seq`). A market cut by a
  reconnect, a sequence gap or a recording that stops early is used in clean stretches: each starts at a snapshot,
  runs to the next cut, and counts if it is at least two minutes long. The first stretch keeps the market's ticker,
  later ones are named `TICKER@k`. No model input, label or replayed order crosses a cut: labels stop 25 s before a
  stretch that ends early, and replays stop quoting 10 s plus the holding limit before it.
  `scripts/extend_events.py` appends the stretches to days cached before this existed; rows already cached keep
  their place.

Units throughout: prices in $0.001, sizes in 0.01 contract, time in µs. Both sides are bids: a no bid at
`q` is a yes offer at `1 - q`.

## Auth

The data stream only accepts a five-minute Verys access token exchanged for the API's own
audience, from an identity holding the `chud-money` role. `chudp` is the same public PKCE client
as the SPA, driven headlessly:

```bash
uv run chudp auth login      # email, then the 6-digit code Verys mails you (valid 5 minutes)
uv run chudp auth status     # identity, refresh-token age, and a live token exchange
uv run chudp auth token      # print a token, e.g. for curl -H "Authorization: Bearer $(...)"
uv run chudp auth logout     # revoke our refresh token and delete the session file
```

`login` writes `.auth/session.json` (chmod 600, git-ignored): the rotating refresh token **and** the
60-day Verys browser cookie. **Treat that file as a password.** From then on every request takes a
token from a thread-safe provider that re-exchanges 30 s before expiry and persists each rotated
refresh token atomically. Signing out of the SPA in your browser revokes every refresh token of the
client, ours included; `chudp` then mints a new one from the saved cookie without asking for a code.
Only when the cookie is gone too does it say `run chudp auth login`. A 403 from the API means the
identity lacks the role (an admin adds it with `POST {verys}/roles/chud-money/identities/<email>`).
Run `auth login` separately on each machine rather than copying the file: sessions are independent.

## Setup

```bash
uv sync --extra cuda        # or --extra cpu; builds the Rust extension, so cargo must be on PATH
gcloud auth login           # for the archive; set CHUDP_ARCHIVE_SERVICE_ACCOUNT to impersonate an account
uv run chudp auth login     # for the API
```

## Run

```bash
uv run chudp api info                                   # what the API holds, what is on disk
uv run chudp download                                   # archive, then the API for the rest (--no-api, --no-archive)
uv run chudp kalshi 2026-11-22 2026-12-05               # strikes, results, trades
uv run chudp build 2026-09-23 2026-12-05
uv run chudp extras 2026-09-24 2026-12-05               # needs the trades and the Coinbase tables (download --tables all)
uv run chudp train v2                                   # data/runs/v2/{best.pt,history.json,config.json}
uv run chudp forecast v2 2026-11-22 2026-11-28
uv run chudp backtest 2026-11-22 2026-11-28 --run v2 --threshold 2 --threshold 4

uv run chudp label 2026-11-09 2026-11-28                # hypothetical orders: filled? worth what?
uv run chudp train-fills fills1                         # data/runs/fills1, on top of the `trunk` in its --config
uv run chudp values fills1 2026-11-22 2026-11-28        # about 3.5 GB per day and delay
uv run chudp backtest 2026-11-22 2026-11-28 --values fills1 --horizon 0
```

`build` needs strikes but not trades; `extras`, `label` and `backtest` need both.

## Replay

`rust/` holds the book rebuild and the order simulator ([sim.rs](rust/src/sim.rs)). Rules:

- **Delays.** An event at engine time `t` reaches us at `t + data_delay`; the order or cancel it triggers takes
  effect `order_delay` after that. Inference time belongs in the order delay. A trade that prints before a
  cancel takes effect still fills us. The recorder's own receive times are not used.
- **Queue.** An order joins behind everything at its price, and trades there serve the queue first. The feed
  does not say whether a cancel was ahead of us or behind, so three schemes bracket it: `pessimistic` (always
  behind), `random` (ahead with probability equal to the share of the level ahead of us, seeded) and
  `optimistic` (always ahead). `pro rata` is the mean of `random`.
- **Exits.** A policy may also give each side an exit price, away from the best if it likes. It applies while
  that side would reduce the position, for the size of the position and no more.
- **Orders** are post-only, one per side at the best price, replaced when the best price moves, up to a net
  position limit. Maker fees are zero for this series.
- Our orders do not change the recorded flow, so keep sizes small against the touch (thousands of contracts).

- **Fees.** Maker fees are zero. A forced sale pays 7% × contracts × p(1−p), rounded up to a hundredth of a cent
  per fill, as the exchange charged live.
- **Order cap.** `max_orders` stops entry orders after that many in a market, as the live engine does (200).

`mark10` values fills at the mid ten seconds later, `settle` at the market's result. Intervals resample days.
The summary also gives entry orders a market and per fill, and the share of book states at which an entry was wanted.

## Model

[model.py](src/chud_predictor/model.py): a causal convolution stem over the last 256 touch events (ten levels per
side, time gaps, BRTI against the strike) feeds a diffusion transformer over 32 future steps, four events
apart, so about one second ahead. At every noise level it outputs 20 quantiles (2.5%, 7.5% … 97.5%) of the mid
change per step, trained with the pinball loss. One pass from pure noise is the live forecast; `sample` runs
the reverse process for joint paths. A second head predicts the time to each step.

Beyond the book, `extras` in the training config picks groups of inputs (all by default; none gives the first
model, v1):

| group | per event | global |
|---|---|---|
| `seen` | BRTI by arrival, in place of a fixed 20 ms lag | volatility, a plain fair value against the market |
| `flow` | contracts takers bought and sold since the last event | the same over 5 s and 60 s |
| `spot` | Coinbase BTC-USD against the strike and BRTI, returns over 0.2 to 30 s, size shares at the touch, 1 and 5 bp | 5 and 30 s returns, fair value from spot |
| `perp` | Coinbase futures returns, change of premium to spot, size shares | returns, premium |

Outside data counts only from the moment our recorder received it, against the moment it received the Kalshi
event. Trades go by the exchange's clock, on the assumption that they reach us with the book change they cause.
Futures data starts on 6 November; before that, and in outages, a flag tells the model the inputs are missing.

The horizon comes from the perfect-foresight study: foresight shorter than the data and order delay together
is worth nothing, and its value keeps growing to a second and beyond.

Skill is reported against a conditional table (empirical quantiles given price region, spread and touch
imbalance), which is a much harder baseline than "the mid does not move".

## Fill-aware model

Orders are mostly filled when the price is about to move against them, so a calibrated forecast still
overstates what a fill is worth. [orders.py](src/chud_predictor/orders.py) learns that directly. `label` replays
hypothetical orders (both sides; sent now or already resting at some place in the queue; at the best price or one
to three ticks behind) and records whether each fills and the mid afterwards. A small head on the frozen
forecaster then predicts, per order and for 0.1, 0.3, 1 and 3 seconds, the chance of a fill and the value of one.

**Labels for the measured loop** (`build_day(live=True)`, `data/orders_live`). The live run measured a round trip of
a few milliseconds, so these labels draw it from 1–20 ms instead of 10–110 ms. They also add a mark, `exit5`. The
older last mark, `out5`, sells every fill into the book 5 s later and pays the taker fee: mid-market that is about
−2.5¢ whatever happens, and a model that enters on it almost never trades there. `exit5` is what the strategy does:
once the fill is known, a bid for the same contracts rests at the best price of the other side, behind what is
there, and follows that price up; what it buys closes the position with no fee, and only what is still held at 5 s
is sold into the book. `scripts/retrain_live.py` builds the labels, trains on them and on the older set, and replays
both on the newest days. The `ladder` policy takes `place` (gain needed to send an order, against zero to keep
one), `band` (no entries while the mid is outside it) and `max_orders`.

The `value` policy rests an order only while a fill is worth more than a threshold, at the order's estimated
place in the queue. `--exit` sets how a position is closed: `none` (as any other order), `best` (always
offer at the best price) or `peak` (offer at the price with the highest chance × worth, moved only when
another price is clearly better). What is left at the end is held to settlement.

## Tests

```bash
uv run pytest -q                      # offline: fake API, fake Verys, synthetic market
(cd rust && cargo test --release)
uv run ruff check .
```
