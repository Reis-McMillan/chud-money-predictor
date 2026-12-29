# Event-driven KXBTC15M market making: findings, Dec 17–26 2026

Branch `event-driven`. This is a record of what was tried and what each result showed, in the order it happened.
All money is per 15-minute market (about 96 a day) unless stated. Ranges are 95% intervals from resampling whole
days. Results not marked "test" are on the validation week, which has been used for many choices and so flatters
everything measured on it.

## 0. The short version

- **Best strategy so far:** a transformer order model predicts, for a hypothetical resting bid, its chance of filling
  and what a fill is worth if sold into the book 5 s later after the taker fee ("out5"). It rests a 10-contract bid at
  whichever price, from the best price to 3 ticks behind it, has the highest fill chance × out5. It exits at the price
  with the highest fill chance × 1 s value, and force-sells anything held 5 s.
- **Validation:** about +$0.35–0.55 per market (0.2¢ per contract), depending on seed.
- **Test week (Nov 29–Dec 5, run once, now used up):** **+$0.12 per market (−$0.17 to +$0.48)**. That is about break-even,
  and not a proven edge.
- **What the results agree on:**
  - Fills are adversely selected. "Always quote" loses about $40–78 a market.
  - The usable signal lasts only a few seconds.
  - A 5 s holding limit is best.
  - Better queue modelling changes little.
  - The forecastable part of the price is small (R² ≈ 0.04).
- **Next fair test:** data from Dec 18 onward, untouched by any model choice.

## 1. Setup

### Data
- **Kalshi KXBTC15M book and BRTI**, from the `questdb-offload` bucket (Sep 23–Dec 9) and the backend API since then.
  Of the archived markets, 6,548 are usable. The rebuilt best prices matched Kalshi's ticker on 99.96% of the rows checked.
- **Kalshi trades:**
  - The REST history covers the older days.
  - The live `trade` channel has been recorded since the backend change of Dec 17.
  - The two give the same simulated fills, to within 0.2 points.
- **Coinbase spot and futures books** come from the archive; futures only from Nov 6. Coinbase's own trade flow
  was never archived.

### Splits
| Period | Use |
|---|---|
| Sep 24–Nov 20 (58 days) | train |
| Nov 22–28 | validation: all model and strategy choices |
| Nov 29–Dec 5 | test: used once on Dec 18, spent |
| Dec 6–16 | mostly missing (recorder and offload outage) |
| Dec 18 onward | untouched; the next test once about 2 weeks exist (Coinbase books for it still need downloading) |

### Conventions
- Prices are in $0.001, sizes in 0.01 contract and time in µs.
- Both sides of the book are bids: yes ask = 100¢ − best no bid.
- The tick is 1¢ between 10¢ and 90¢, and 0.1¢ outside that range.
- Maker fee is zero. Taker fee is 7% × contracts × p(1−p), rounded up to the cent, about 1.75¢ at 50¢.
- No quoting in the first 30 s or the last 60 s of a market.

### Simulator (Rust replay engine)
- **Delays:** data delay plus order delay; 30/30 ms is standard, and 10–50 ms was swept.
- **Orders:** post-only, and a new order joins the back of the queue. A book snapshot (reconnect) wipes our orders.
- **Fills:** a trade at our price uses up the queue ahead of us first; a trade through our price fills us.
- **Queue models**, which differ only in who a cancel came from:

  | Model | Assumption |
  |---|---|
  | Optimistic | cancels always come from ahead of us |
  | Pro rata | spread evenly over the level |
  | Random | ahead of us with probability equal to the share ahead |
  | Pessimistic | always from behind us |
  | **Matched** | each level rebuilt order by order: a cancel removes the resting order of exactly its size |

- **Matched queue check:** it reproduces the live-trade study's fill rates. A 10-lot at the best price fills within 1 s / 10 s
  45.7% / 84.3% of the time; the study measured 46.7% / 83.3%.
- **Holding limit and lots:** we track each purchase as a lot. At max hold, the exit order is cancelled and the lot is sold into
  the book, paying the taker fee.

## 2. Baselines (Nov 28, 10-lots)

| Policy | Per market, at settlement |
|---|---|
| Always quote | −$24 to −$36 (pessimistic −$34 to −$36, random −$23 to −$30, optimistic −$7 to −$11) |
| Simple pull rules (book imbalance, BRTI move) | −$7 to −$35 |
| Perfect foresight, 500 ms | +$11 to +$71 depending on the queue model |

- Foresight shorter than the round trip is worth nothing.
- Always quoting loses even with optimistic fills.

## 3. Price forecaster (DiT, 20 quantiles)

- **Inputs and outputs:** it reads 256 touch events and forecasts the mid over the next 128 events, about 0.7 s at the median.
- **Accuracy:** 11.5–11.9% lower error than a lookup-table baseline.
- **Trade flow:** adds almost nothing.
- **Coinbase:** helps slightly on all 7 days: −1.1% error at 4 events and −0.3% at about 1 s.
- **Why a price forecast isn't enough:**
  - Its edge is right on average (+0.42¢ predicted and realised) but wrong at fills: +0.14¢ predicted, −0.26¢ realised.
  - The reason is that a fill is itself bad news. So we model orders directly (§4).
- **Sampled path highs:** these understate big moves. The mid rose by at least a tick 36.5% of the time; sampled paths said 31%
  and the peak of the per-step forecasts 24%. Sampling is also too slow to run on every event.

## 4. Order models

### 4.1 First fill-aware model (`fills1`/`fills2`; random-queue labels, valued at the mid 1 s after a fill)
- **Pilot (3 days of training):** looked promising but overfit after about 500 steps.
- **Full model (12 days, then 58 days with trade flow and Coinbase):** about break-even.
  - The setup picked on the 10 s mark-out made +$0.86 at 10 s but −$0.80 at settlement. It was adversely selected on slower
    moves, so a 10 s check was too short.
  - Profit depended mostly on the queue model: about +$5 a market with optimistic fills, ≤ 0 with pessimistic fills.
- **Where the edge sits:** mostly in orders already in the queue. New orders' values were overestimated.
- **Exits:** some exit helps. The forecast-peak exit beat "best price" by $0.05–0.40, which is within noise.

### 4.2 Value curve to settlement (`curve1`; pessimistic labels)

| Valued at | 1 s | 3 s | 10 s | 30 s | 60 s | settlement |
|---|---|---|---|---|---|---|
| R² | +0.022 | +0.009 | −0.001 | −0.005 | −0.010 | −0.012 |

- Nothing beyond about 3 s is predictable.
- Holding positions to settlement left about 85 contracts per market as an outcome bet, which swamps a 1¢ edge.
- Best setup: +$0.59 (−1.42 to +2.36).

### 4.3 5 s hold + out5 target (the current design)
- **Labels:**
  - 8 hypothetical orders per sampled event (every 5th event, about 90M in all): yes and no; sent now or already resting with
    a random share of the queue ahead; 0–3 ticks behind the best price; a 10–110 ms delay.
  - Pessimistic queue.
  - Fill chance within 0.1, 0.3, 1, 3 and 10 s.
  - Value at the mid 1, 3, 5 and 10 s after the fill, plus out5.
- **Key change:** entering on out5 rather than a mid value. Every setup that entered on the 3 s mid value lost $0.35–2.80,
  because out5 includes the cost of getting out.
- **Architectures** (validation, pessimistic queue, ladder @out5 with the peak exit):

| Encoder | $ per market | ¢ per contract | out5 R² |
|---|---|---|---|
| **Transformer (4.8M)** | **+0.53 (+0.16 to +0.98)** | 0.20 | 0.039 |
| DiT (frozen forecaster) | +0.34 (+0.12 to +0.55) | 0.10 | 0.038 |
| MLP | +0.16 (−0.03 to +0.40) | 0.10 | 0.036 |
| Always quote, 5 s limit | −72 | −0.57 | |

- **Checkpoints:** the models trained from scratch peaked at step 2,000 of 16,000.
- **Capital:** at most about $100 is ever tied up with 10-lots, so profit is limited by the book, not by capital.
  Validation days: +$15, +9, +84, +57, −1, +161 and +29, an average of $51 a day.

### 4.4 Test week (one run, Dec 18)

| | Validation | **Test** |
|---|---|---|
| Per market | +$0.53 (+0.16 to +0.98) | **+$0.11 (−0.19 to +0.45)** pessimistic; +$0.12 (−0.17 to +0.48) matched |
| Per contract | 0.20¢ | 0.03¢ |
| Days positive | 6 of 7 | 3 of 7 (+35, −12, +95, −47, +16, −4, −13 $/day) |

- Most of the drop is selection bias: this setup was the best of about 39 tried on the validation week.
- Always quote: −$67 on test against −$72 on validation, so the simulator behaves the same on both weeks.

### 4.5 Queue model
Rebuilding the queue from the data (matched) moves the chosen strategy by about $0.01. The strategy is selective,
so how cancels are assigned matters little. Matched is slightly *worse* than pessimistic for always quote, because more of
its fills come through and they are mostly bad ones.

### 4.6 Seeds and the 10 s mark (16k-step schedule, validation, matched queue)

| Model | $ per market | ¢ per contract |
|---|---|---|
| Baseline, seed 0 | +0.55 | 0.195 |
| Baseline, seed 1 | +0.34 | 0.196 |
| Without the 10 s mark | +0.36 | 0.185 |
| Without 10 s, out5 weighted ×2 | +0.34 | 0.274 (40% fewer contracts) |

- **Seeds:** a new seed alone moved profit by $0.2. Seed 0 was lucky; about $0.35 is the honest validation figure.
- **The 10 s mark:** unused by the policy and harmless.
- **How to compare from here:** compare setups on averages over seeds.

### 4.7 Holding limit, first pass (2,000-step full cosine, two seeds)

| Out | Seed 0 | Seed 1 | Sale-forecast R² |
|---|---|---|---|
| 1 s | −0.04 | −0.02 | 0.115 |
| 5 s | +0.30 | +0.15 | 0.037 |
| 10 s | +0.08 | +0.13 | 0.019 |

- **1 s:** its high R² only reflects the near-fixed cost of a 1 s round trip, and the forced sale's fee dominates.
- **10 s:** it adds noise.
- **Schedule:** the 2,000-step full schedule did worse than step 2,000 of the 16k schedule, because the learning rate decays too early.

### 4.8 Sweep: model size × holding limit (`scripts/sweep.py`, Dec 25–26)
- **Training:** 3,000 steps on a 16,000-step cosine schedule, keeping the best checkpoint by validation gain.
- **Seeds and queue:** two seeds, matched queue.
- **Policy:** one fixed per out, the best on average across sizes and seeds; at every out that was the ladder counting fills within 1 s.
- **Sizes** are encoder width/layers/heads and head width: S 128/2/4/256 (0.9M), M 256/4/8/384 (4.8M), L 384/6/8/512 (14M),
  XL 512/8/8/768 (31.5M, the batch split in 4).

| Out | S | M | L | XL |
|---|---|---|---|---|
| 2 s | 0.00 | 0.07 (−0.01 / 0.14) | 0.06 (0.02 / 0.10) | 0.04 |
| 3 s | 0.03 | 0.11 (0.07 / 0.16) | 0.10 (0.06 / 0.13) | 0.10 |
| **5 s** | 0.44 (0.52 / 0.37) | 0.37 (0.55 / 0.19) | **0.55 (0.61 / 0.49)** | 0.33 (0.21 / 0.44) |
| 7 s | 0.37 (0.28 / 0.46) | 0.23 (0.27 / 0.19) | 0.43 (0.34 / 0.51) | 0.35 (0.26 / 0.43) |

(Values are $ per market, mean of the two seeds; seed 0 / seed 1 in brackets. The pessimistic queue is within 1–2¢ everywhere.)

- **Holding limit:** 5 s is best and 7 s second. At 2–3 s the forced sale's fee eats the edge.
- **Model size:**
  - L is the most consistent, at 0.26–0.41¢ per contract against M's 0.13–0.18¢, but the gap is within seed noise.
  - L at 5 s was still improving at step 3,000.
  - XL is worse and its seeds swing more, probably because its learning rate is too high.
- **Schedule:** the shorter run on the long schedule recovers the 16k-step model's profit (M seed 0: $0.55).

## 5. Ideas that did not work

| Idea | Result |
|---|---|
| Buy yes and no at 40¢ each, hold to settlement | −3.1 to −3.5¢ per trade over 5,129 markets; fair prices make it zero before the spread |
| Rest buys at 40¢ on both sides, sell at 60¢ | −1.6¢ per market (random), −2.4¢ (pessimistic); wins 64% of the time against the 66.7% needed |
| Add a stop at 10/20/30¢ | −1.36 to −1.98¢ after fees; the stop lowers the win rate needed and achieved alike |
| Quote 1–3 ticks behind the best price, unconditionally | Each fill is worse further back (−0.57¢ at 0 ticks to −0.69¢ at 3, valued at 1 s) |
| Book study (about 31 ideas, by a subagent) | Nothing survived validation. Heavy taker flow +0.32¢ (inconclusive); index momentum, late jumps and favourites failed |
| Pull after trades take part of our level within 5 ms | Fewer contracts at the same ¢ per contract, so lower profit (seed 0: 0.55 → 0.37–0.48) |
| Rest early to hold the front of the queue | Front-of-queue orders fill 93% of the time and are worth −1.45¢ on average. Where the model likes them they're worth +0.06¢, against +1.05¢ for new orders at the back |
| RFQ on single KXBTC15M markets | None exist. About 20% of all RFQs are crypto 15-minute parlays with a BTC leg (median 7 legs, $5). A correlation-mispricing study was proposed and not pursued |

A general lesson from the bracket tests: at fair prices, no choice of exit levels creates an edge. The edge has to come
from when you enter.

## 6. Trade impact (subagent study, Dec 17–21, not checked independently)

Files are in `data/notes/trade_impact/FINDINGS.md`.

- **Trades and book updates:** a trade arrives as a book decrease in the same exchange millisecond, about 5 ms after the exchange time.
- **Impact depends on the taker's size relative to the depth at the best price:**
  - A trade that empties the level (28% of volume) moves the mid +0.58¢ at once, +0.82¢ at 1 s and +0.84¢ at 30 s, permanently.
  - Partial takes move it about 0.
- **Next-1 s prediction:**
  - Book alone: R² 0.024. Book plus trade flow: 0.0246. Book plus Coinbase: 0.026.
  - The forecastable part is about 1.2 × (microprice − mid).
- **Who leads:** Kalshi slightly leads Coinbase, and BRTI lags Kalshi by about 200 ms. Our Coinbase feed is about 96 ms late, too slow to act on.
- **Implication:** our fills that also empty a level lose about 0.8¢. That is several times our edge, and reacting after the trade is usually too late.

## 7. Scaling with order size (validation, matched queue, max position = 10 × size)

| Size | Contracts per market (s0 / s1) | $ per market (s0 / s1) | ¢ per contract (s0 / s1) | Avg. fill (s0) | Sold into the book | $/day (s0) ± daily s.d. |
|---|---|---|---|---|---|---|
| 10 | 281 / 173 | 0.55 / 0.34 | 0.20 / 0.20 | 8.0 | 19% | 52 ± 58 |
| 25 | 683 / 424 | 1.40 / 0.78 | 0.21 / 0.19 | 16.8 | 19% | 133 ± 147 |
| 50 | 1,315 / 827 | 2.76 / 1.33 | 0.21 / 0.16 | 27.5 | 20% | 262 ± 297 |
| 100 | 2,484 / 1,587 | 4.66 / 2.36 | 0.19 / 0.15 | 42.1 | 21% | 442 ± 546 |

- **Profit tracks size up to about 25–50**, then the edge per contract decays, most clearly in seed 1.
  - Large orders mostly fill partially: a 100-lot fills 42 contracts on average.
  - They fill fully only on sweeps that clear the level, which are adverse (§6).
- **Risk scales with size:** the ratio of daily mean to s.d. is flat to slightly falling.
- **Not modelled:** other traders reacting to our size, and the model was trained on 10-lots. Above about 25 contracts treat these as optimistic.
- **Proposed next step:** size-aware labels (10, 25, 50).

### 7.1 Size-aware model and several prices a side (`scripts/sweep_size.py`, Dec 26)

**What changed.** Labels in `data/orders_sz5` give each order its own size (1–500 contracts, log-uniform) and a stack of our own
contracts at better prices. Fills are valued piece by piece, and the sale 5 s later walks down the bids behind the stack
instead of taking the best bid for all of it. The model (L, 3,000 steps of the 16k schedule, seeds 0 and 1, trained Sep 24–Nov 20)
reads size and stack as order features. `write_plans` picks a size for the best price and for 1–3 ticks behind it, and
`rust/src/ladder.rs` replays several orders a side. With one price it reproduces `sim.rs` fill for fill.

**Result** (validation Nov 22–28, 30/30 ms, matched queue, peak exit, max position 10 × cap, mean of two seeds; $ per market):

| Largest order | 10-lot model, one price | Sized model, one price | Sized model, four prices |
|---|---|---|---|
| 10 | 0.55 | 0.40 | 0.77 |
| 25 | 1.28 | 1.00 | 1.67 |
| 50 | 2.33 | 1.75 | 2.69 |
| 100 | 3.92 | 2.64 | 4.20 |
| 250 | 6.97 | 4.54 | 7.35 |
| 500 | 9.73 | 6.61 | 10.90 |

- **Knowing its size did not help.** At one price the sized model is below the 10-lot model at every cap.
- **More prices help most when small.** Four prices against one, same model: +90% at 10, +55% at 100, +65% at 500. Against the
  10-lot model: +40% at 10, under +15% from 50 up. About a third of entry contracts fill behind the best price.
- **The edge per contract falls with size.** 10-lot model: 0.33¢ at 10, 0.27¢ at 100, 0.18¢ at 500. Fifty times the size gives
  about 18 times the profit.
- **None of the large rows is distinguishable from zero.** Per-market 95% intervals for one seed: 10-lot at 10, +0.13 to +1.19;
  at 100, −0.03 to +9.15; sized four prices at 500, −4.7 to +23.7. Per day at 500 × four prices: $1,030 ± $2,920 (s.d., 7 days).
- **At 500 the sized model's settlement profit is mostly luck.** Its 10 s mark profit is $3.0 a market against $10.9 at
  settlement, with about 15 contracts a market still held at the close. The 10-lot model's two measures agree ($8.2 and $9.7).
- **Peak capital** is about the position limit times a dollar: $100 at cap 10, $1,000 at 100, $5,000 at 500.
- **Exit at the best price loses at size**: negative from cap 100 (sized) or 250 (10-lot). The peak exit carries everything.
- The pessimistic queue gives the same picture, a few percent lower.

**Reading.** On this evidence the way to scale is the 10-lot model at 25–100 contracts, perhaps with orders behind the best
price; size-aware training as built here does not add. The rows above 100 are upper bounds twice over: our orders do not
move the recorded flow, and one week cannot separate them from zero.

**A first run of this experiment was discarded**: it trained through Nov 28, which includes the validation week. Its outputs are
in `data/sized/leaked/` and are not used. The script now refuses overlapping ranges.

## 8. Data and infrastructure notes

- **Recorder outage:** the backend recorded almost nothing from 00:01 UTC Dec 6 to 22:48 UTC Dec 16. Offloading had stalled from Dec 2,
  possibly because the disk filled. Worth alerting on disk space and on rows stopping.
- **Backend bug, fixed on branch `feat/trades` and since deployed:** an empty ticker subscription between markets made Kalshi send every market
  on the exchange. This happened on 27 days, with 45M stray rows on Oct 24.
- **Trades recording** (Kalshi `trade` and Coinbase `market_trades`) is live and exact against Kalshi's public records.
  - The first 21–50 s of each market is missed; the REST history has it.
  - Coinbase `market_trades` arrives about 84–105 ms late. The Exchange feed takes about 40 ms; use that for live trading.
- **Latency:** the 30/30 ms delays are assumed; the real round trip has since been measured at a few milliseconds
  (`docs/live-2026-12-29.md`, which lists every assumption here that is now measured). Write-side scripts ran from the Mac because of the Washington IP restriction.
- **Disk:** a run's validation values are about 30 GB and a label set about 38 GB. The sweep deletes values after each backtest.

## 9. Open questions and proposed next steps

1. Confirm L against M at 5 s with 3 more seeds each; train L longer (5–6k steps). Try a lower learning rate for XL.
2. Size-aware labels and training (order size as a model input), then choose the size on a seed average.
3. Retrain on matched-queue labels.
4. Download Coinbase books for Dec 17 onward. Once about 2 weeks exist, test once on Dec 18 onward, ideally with rolling
   train/test across all days rather than a single validation week.
5. Measure real latency and fills with a tiny live trial (needs approval).

## 10. Where things are

- **Code:**
  - `src/chud_predictor/orders.py`: labels, order model and training. Holding limits, model size, schedule length and batch splitting
    are all set in `OrderConfig`.
  - `strategy.py`: policies, including the `pull` option, off by default.
  - `backtest.py`
  - `rust/src/{sim,queue,orders}.rs`: matched and FIFO queues, holding limit and lots.
- **Sweep:** `scripts/sweep.py`. Results are in `data/sweep/results.parquet`; each run's folder in `data/sweep/` has `best.pt`, `history.json` and `val.parquet`.
- **Runs:**
  - `data/runs/q5_transformer`: the chosen model, with `val*.parquet` and `test*.parquet`.
  - `data/runs/q5t_seed1`, `q5t_no10*`, `h_out*`, `curve1`, `fills1`, `fills2`.
- **Label sets:** `data/orders_q5` (out5, the current one), `orders_out{1,2,3,7,10}`, `orders_pess` (curve1) and `orders` (the first model).
- **Notes:** `data/notes/{inefficiencies,trade_impact,fill_model,kalshi_wide}/`.
- **Logs:** `data/*.log`, including `sweep.log`, `horizons.log`, `pull_scale.log`, `chain10.log` and `final_test.log`.
- **Scratch scripts** are in the session scratchpad and may be cleared: `pair.py`, `bracket.py`, `stops.py`, `depth.py`, `capital.py`, `queue_value.py`,
  `horizons.py`, `rfq_btc*.py`, `matched_check.py`, `rest_vs_live.py`, `retest_matched.py` and `pull_scale.py`. Worth copying into `scripts/` if any is needed again.
