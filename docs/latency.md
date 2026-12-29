# Latency from the trading box to Kalshi

**Superseded in part:** `docs/live-2026-12-29.md` has the figures from the first live run (orders reached the
engine in about 0.5 ms, not 3.4) and the delays of BRTI and the Coinbase books.

**Status: preliminary** (28 Dec 2026, about 25 minutes of feed data and 61 live order pairs). The 24-hour
recordings are still running; rerun `python3 latency/analyze.py` for the full numbers.

## Result

The whole loop, from a book change at Kalshi's matching engine to our order at the same engine, takes
**4 ms at the median and 8 ms at worst in 61 tries**. The backtests assume 60 ms (30 in, 30 out).
That leaves roughly 50 ms of the 60 ms target for inference, before any tuning.

| Leg | p50 | p90 | p99 |
|---|---|---|---|
| Book change: engine timestamp to our socket, one connection | 1.0 ms | 1.8 ms | 6.1 ms |
| Same, first copy across four connections | 0.6 ms | 1.1 ms | 2.6 ms |
| Create order: send to engine timestamp | 3.3–3.5 ms | 4.1–4.8 ms | 5.0 ms (max) |
| Create order: send to response | 4.4–4.7 ms | 5.1–5.4 ms | 5.9 ms (max) |
| Cancel: send to engine timestamp | 1.0 ms | 1.3–1.5 ms | 1.7 ms (max) |
| Cancel: send to response | 1.6–1.8 ms | 1.9–2.1 ms | 2.5 ms (max) |
| Full loop: event at engine to our order at engine | 4 ms | 6 ms | 8 ms (max) |

Ranges are HTTP/1.1 to HTTP/2 (30 and 31 pairs). Our own code between receipt and send took 0.05 ms,
signing included (Ed25519, 23 µs).

## Setup

- Box: g4dn.xlarge in us-east-2c, clock on the AWS time service (offset a few µs).
- Kalshi's hosts are AWS load balancers in us-east-2; TCP round trip 0.9–1.2 ms, 0.45 ms to an address in
  our own zone.
- Kalshi's timestamps are whole milliseconds (floored); the analysis subtracts 0.5 ms to centre them. The
  smallest delay seen is about 0, so its clock and ours agree to well under a millisecond.
- Probe: `latency/` (Rust: tokio, reqwest, tokio-tungstenite, rustls). Raw CSVs in `data/latency/`.

## Inbound

- `orderbook_delta` and `trade` carry the engine's `ts_ms` and the gateway's `sending_ts_ms`; `ticker` is
  batched (about 43 ms late) and of no use for timing.
- `external-api-ws.kalshi.com` is closer on the wire (0.3 ms from gateway to us, 0.9 ms at p99) but its
  gateway queues longer in bursts (13 ms at p99, 62 ms at p99.9 inside Kalshi).
- `api.elections.kalshi.com` (CloudFront) is 0.6 ms on the wire but steadier inside (3 ms at p99).
- Taking the first copy across both hosts cuts p99 from 6.1 to 2.6 ms and p99.9 from 25 to 8 ms.
- In the busiest 1% of seconds (over 4,600 book changes a second) one connection still shows 1.1 ms at the
  median and 9 ms at p99.
- The market averaged about 900 book changes a second over this window.

## Outbound

- Orders were post-only bids of 0.5 contract at $0.001, cancelled after 0.5 s; none filled.
- Creates take about 2.5 ms longer than cancels to reach the engine stamp; the cause is not established
  (the balance check on a create is one candidate).
- HTTP/1.1 keep-alive was about 0.3 ms faster than HTTP/2 on creates; with 30 pairs each this is within noise.
- Our own order shows on `user_orders` (host `user-ws.kalshi.com`) about 0.5 ms before the HTTP response,
  and on `orderbook_delta` about 0.4 ms before it.
- A fresh connection costs 8–12 ms for TCP and TLS, so the engine must hold connections open.
- Warm unauthenticated GETs: 1.5 ms on the trading host, 3.5 ms on the read host and on CloudFront.

## What Kalshi's docs say that matters for the engine

- **Hosts.** Writes go to `external-api.kalshi.com`, reads to `external-api-read.kalshi.com`, market data to
  `external-api-ws.kalshi.com`, fills and order updates to `user-ws.kalshi.com`. The trading host stops
  serving GETs on 14 Jan 2027, so the probe's GET warm-up must be replaced by another keep-alive.
- **Orders.** Only the V2 endpoints remain (`/portfolio/events/orders`): `side` is `bid`/`ask`, the price is
  the yes price as a dollar string, the count is a string, and the response carries the engine's `ts_ms`.
- **Shards.** KXBTC15M is on exchange index 2 and needs funds there. Passing `exchange_index` bills one
  shard's write bucket; leaving it out bills every shard.
- **Rate limits.** The account is on the Basic tier: 100 write tokens a second, bucket of 100. A create
  costs 10 and a cancel 2, so 10 creates a second with no burst. Advanced (one API call once an order has
  been placed through the API) gives 300 a second and a three-second bucket.
- **FIX and PrivateLink** need the Premier tier (0.125% of exchange volume), so REST is the order path.
- **Binary feed.** The websocket offers SBE with microsecond engine timestamps (`kalshi.predictions.sbe.v2`).
- **Conflation** is opt-in; the default `orderbook_delta` subscription is one message per change.

## Coinbase

BTC-USD trades, trade time to receipt (25 minutes):

| Feed | p50 | p90 | p99 |
|---|---|---|---|
| Exchange (`ws-feed.exchange.coinbase.com`, `matches`) | 19 ms | 70 ms | 229 ms |
| Advanced Trade (`market_trades`) | 93 ms | 136 ms | 275 ms |

The Exchange feed is 64 ms ahead on the same trade at the median. Both are far slower than the Kalshi
loop, and Kalshi was found to lead Coinbase slightly, so Coinbase stays out of the first engine unless the
model with measured delays needs it.

## Open items

- Full 24-hour distributions by hour, and 140 more order pairs at ten-minute spacing (running).
- Rerun the backtest with measured delays, about 2 ms in and 5 ms out, in place of 30/30. The data is not
  on this box yet.
- Not measured: fills. The orders rested far from the touch, so queue position and fill behaviour are untested.
- The account's API tier (Basic) caps the engine at 10 creates a second.
