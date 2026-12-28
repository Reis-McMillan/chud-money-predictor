"""One synthetic hour in the raw layout: a random book for the market opening at `OPEN`, with the trades
that explain part of its decreases, BRTI, and the market's strike and result."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

OPEN = datetime(2026, 12, 1, 5, 0)
CLOSE = OPEN + timedelta(minutes=15)
TICKER = "KXBTC15M-26DEC010015-15"


def write_hour(raw: Path, seed: int = 0, n: int = 6000, drop: slice | None = None, reconnect_at: int | None = None) -> None:
    rng = np.random.default_rng(seed)
    book = {("yes", p): 50.0 for p in range(40, 50)} | {("no", p): 50.0 for p in range(40, 50)}
    rows, trades, seq = [], [], 1

    def snapshot(ms: int) -> None:
        rows.extend((s, "snapshot", p / 100, q, seq, ms) for (s, p), q in book.items() if q > 0)

    snapshot(5_000)
    for i, ms in enumerate(np.sort(rng.integers(5_100, 899_900, n))):
        if reconnect_at is not None and i == reconnect_at:
            seq = 1
            snapshot(int(ms))
        seq += 1
        side = ("yes", "no")[rng.integers(2)]
        best = max((p for (s, p), q in book.items() if s == side and q > 0), default=45)
        other = max((p for (s, p), q in book.items() if s != side and q > 0), default=45)
        if rng.random() < 0.5:
            p, d = min(best + int(rng.integers(-3, 2)), 99 - other), float(rng.integers(1, 60))
        else:
            p = best
            d = -min(float(rng.integers(1, 60)), book.get((side, p), 0.0))
            if d == 0:
                seq -= 1
                continue
            if rng.random() < 0.5:          # a taker hit it; yes price of the trade from the maker's side
                trades.append((OPEN + timedelta(milliseconds=int(ms), microseconds=int(rng.integers(1000))), 10 * p if side == "yes" else 1000 - 10 * p, int(-d * 100), side == "no"))
        book[(side, p)] = book.get((side, p), 0.0) + d
        rows.append((side, "delta", p / 100, d, seq, int(ms)))
    if drop is not None:
        del rows[drop]
    at = [OPEN + timedelta(milliseconds=r[5]) for r in rows]
    df = pl.DataFrame({"ticker": TICKER, "series_ticker": "KXBTC15M", "side": [r[0] for r in rows], "kind": [r[1] for r in rows], "source": "t", "price": [r[2] for r in rows],
                       "size": [r[3] for r in rows], "seq": [r[4] for r in rows], "received_at": [t + timedelta(milliseconds=10) for t in at], "ts": at})
    _write(_utc(df.sample(fraction=1.0, shuffle=True, seed=1)), raw / "contract_book_live/date=2026-12-01/05.parquet")   # file order must not matter
    k = 4500 + 1500
    ts = [OPEN - timedelta(minutes=5) + timedelta(milliseconds=200 * i) for i in range(k)]
    idx = pl.DataFrame({"index_id": "BRTI", "source": "t", "value": 65_000 + np.cumsum(rng.normal(0, 1, k)), "received_at": ts, "ts": ts})
    _write(_utc(idx.filter(pl.col("ts") >= OPEN)), raw / "index_values_live/date=2026-12-01/05.parquet")
    _write(_utc(idx.filter(pl.col("ts") < OPEN)), raw / "index_values_live/date=2026-12-01/04.parquet")
    _write(pl.DataFrame({"ticker": [TICKER], "open_time": [OPEN], "close_time": [CLOSE], "floor_strike": [65_000.0], "expiration_value": [65_001.0], "result": ["yes"], "volume": [1.0]}),
           raw / "kalshi_markets/date=2026-12-01.parquet")
    _write(pl.DataFrame(trades, schema={"ts": pl.Datetime("us"), "price": pl.Int32, "size": pl.Int64, "taker_yes": pl.Boolean}, orient="row"), raw / f"kalshi_trades/date=2026-12-01/{TICKER}.parquet")


def _utc(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col("received_at", "ts").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))


def _write(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


def write_coinbase(raw: Path, seed: int = 0, outage: tuple[float, float] | None = None) -> None:
    """Spot and futures tickers and books from ten minutes before the open, snapshot in the hour before.
    Nothing arrives between the `outage` seconds (from the open)."""
    rng = np.random.default_rng(seed)
    for k, (tick_table, book_table) in enumerate((("coinbase_ticker_live", "coinbase_book_live"), ("coinbase_perp_ticker_live", "coinbase_perp_book_live"))):
        rows, ticks, mid = [], [], 65_000.0
        for n, ms in enumerate(range(-600_000, 901_000, 50)):
            mid += float(rng.normal(0, 0.5))
            bid = round(mid, 2) + 10 * k
            ts, late = OPEN + timedelta(milliseconds=ms), timedelta(milliseconds=int(rng.integers(15, 120)))
            if outage and outage[0] <= ms / 1000 < outage[1]:
                continue
            # Every message is a small snapshot, so the book never goes stale.
            rows += [(s, "snapshot", bid + d, float(rng.integers(1, 9)), n, ts + late, ts) for s, d in (("bid", 0.0), ("bid", -20.0), ("offer", 0.01), ("offer", 20.0))]
            if n % 4 == 0:
                ticks.append((bid, bid + 0.01, 2.0, 1.0, n, ts + timedelta(milliseconds=11), ts))
        stamp = pl.Datetime("us")
        book = pl.DataFrame(rows, schema={"side": pl.Utf8, "kind": pl.Utf8, "price": pl.Float64, "size": pl.Float64, "sequence_num": pl.Int64, "received_at": stamp, "ts": stamp}, orient="row")
        tick = pl.DataFrame(ticks, schema={"best_bid": pl.Float64, "best_ask": pl.Float64, "best_bid_qty": pl.Float64, "best_ask_qty": pl.Float64, "sequence_num": pl.Int64, "received_at": stamp, "ts": stamp}, orient="row")
        for name, df in ((book_table, book), (tick_table, tick)):
            for hour, keep in ((4, pl.col("received_at") < OPEN), (5, pl.col("received_at") >= OPEN)):
                _write(_utc(df.filter(keep)), raw / f"{name}/date=2026-12-01/{hour:02d}.parquet")
