"""One 15-minute market as integer arrays, straight from the raw archive.

A market lives inside one hour file (it opens on a quarter hour and closes 15 minutes later), so an
hour file yields up to four windows. Rows are put back in the order the recorder saw them
(`received_at`, then `seq`); `ts` is the matching engine's millisecond.

Units: time µs since the epoch, prices $0.001, sizes 0.01 contract. Sides: 0 = yes, 1 = no.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path

import chud_replay
import numpy as np
import polars as pl

from .kalshi import closing_day

log = logging.getLogger(__name__)

WINDOW = timedelta(minutes=15)
US = 1_000_000
EPOCH = datetime(1970, 1, 1)
#: A clean stretch of a cut market is used if it is at least this long.
MIN_STRETCH_S = 120
#: Replays stop quoting this long, plus the holding limit, before a stretch that ends early does.
SIM_TAIL_S = 10


def to_us(t: datetime) -> int:
    return round((t - EPOCH) / timedelta(microseconds=1))


@dataclass
class Window:
    ticker: str
    open_us: int
    close_us: int
    strike: float
    yes_won: bool
    book: dict[str, np.ndarray]        # ts side price size snap seq recv
    trades: dict[str, np.ndarray]      # ts price size taker_yes
    index_ts: np.ndarray
    index: np.ndarray
    index_recv: np.ndarray
    problem: str | None = None         # why this window should not be used, if anything
    #: The recording this window holds runs from `first_us` to `last_us`; `last_us` is the close when it reaches it.
    #: A market cut by a reconnect or a sequence gap gives one window per clean stretch (`ticker` then ends in `@k`).
    first_us: int = 0
    last_us: int = 0
    #: Every trade of the market, also those outside the stretch, for trade-flow features; None when `trades` is all.
    tape: dict[str, np.ndarray] | None = None

    def __post_init__(self) -> None:
        self.first_us = self.first_us or self.open_us
        self.last_us = self.last_us or self.close_us

    def bounds(self, skip_first_s: float, skip_last_s: float, tail_s: float) -> tuple[int, int]:
        """Engine times between which decisions may be made: inside the market's trading time, and for a stretch that
        stops before the close, early enough that the `tail_s` an outcome needs are still recorded."""
        until = self.close_us - round(skip_last_s * US)
        if self.last_us < self.close_us:
            until = min(until, self.last_us - round(tail_s * US))
        return max(self.open_us + round(skip_first_s * US), self.first_us), until

    @property
    def day(self) -> date:
        return (EPOCH + timedelta(microseconds=self.open_us)).date()

    def events(self, depth: int = 10) -> dict[str, np.ndarray]:
        b, t = self.book, self.trades
        e = chud_replay.touch_events(b["ts"], b["side"], b["price"], b["size"], b["snap"], b["seq"], t["ts"], t["size"], t["taker_yes"], depth)
        n = e["ts"].size
        e["level_price"] = e["level_price"].reshape(n, 2, depth)
        e["level_size"] = e["level_size"].reshape(n, 2, depth)
        return e

    def received(self, ts: np.ndarray) -> np.ndarray:
        """When the recorder had all of each event's millisecond. The opening snapshot is stamped by another
        clock, a few ms after the first changes that follow it, so the book's times need not ascend: take the last row stamped no later than the event."""
        ascending = np.minimum.accumulate(self.book["ts"][::-1])[::-1]
        return self.book["recv"][np.searchsorted(ascending, ts, side="right") - 1]

    def simulate(self, quote: np.ndarray, *, data_delay_ms: float, order_delay_ms: float, size: float = 10, max_pos: float = 100,
                 queue: str = "pessimistic", seed: int = 0, skip_first_s: float = 30, skip_last_s: float = 60, exits: np.ndarray | None = None,
                 values: np.ndarray | None = None, grid: np.ndarray | None = None, keep: float = 0.0, place: float = 0.0,
                 max_hold_s: float = 0.0, max_orders: int = 0) -> dict[str, np.ndarray]:
        """`quote` is (n_events, 2) bool: may the yes bid / no bid rest at the best price after this event; or int,
        the price to rest at as for `exits`.
        `exits` is (n_events, 2) int: the price ($0.001, in the side's own terms; -1 best, 0 none) at which that side
        offers to close the whole position, in place of its quote. `queue`: where cancels
        in front of or behind us come from: pessimistic, random (by `seed`), pro rata or optimistic. With `values`,
        (n_events, 2, len(grid) + 1), a quoted side also needs a value of at least `keep` to stay, read at its
        estimated share of the level ahead (`grid`), and `place` to be sent (last column). `max_hold_s` > 0: contracts
        held that long are sold into the book (fills marked `taker`). `max_orders` > 0: no entry order is sent after that many,
        as the live engine stops (`entries` counts them). Sizes in contracts."""
        quote = np.asarray(quote)
        entry = (np.where(quote, -1, 0) if quote.dtype == bool else quote).astype(np.int32)
        leave = np.zeros_like(entry) if exits is None else np.ascontiguousarray(exits, dtype=np.int32)
        b, t = self.book, self.trades
        return chud_replay.simulate(
            b["ts"], b["side"], b["price"], b["size"], b["snap"], b["seq"], t["ts"], t["price"], t["size"], t["taker_yes"],
            entry.reshape(-1), leave.reshape(-1), data_delay=round(data_delay_ms * 1000), order_delay=round(order_delay_ms * 1000),
            order_size=round(size * 100), exit_size=round(max_pos * 100) + round(size * 100), max_pos=round(max_pos * 100), queue=queue, seed=self.open_us + seed,
            start=self.bounds(skip_first_s, skip_last_s, max_hold_s + SIM_TAIL_S)[0], until=self.bounds(skip_first_s, skip_last_s, max_hold_s + SIM_TAIL_S)[1],
            values=None if values is None else np.ascontiguousarray(values, dtype=np.float32).reshape(-1),
            grid=None if grid is None else np.asarray(grid, dtype=np.float32), keep=keep, place=place, max_hold=round(max_hold_s * US), max_orders=max_orders)

    def simulate_ladder(self, sizes: np.ndarray, *, data_delay_ms: float, order_delay_ms: float, max_pos: float = 100, queue: str = "pessimistic", seed: int = 0,
                        skip_first_s: float = 30, skip_last_s: float = 60, exits: np.ndarray | None = None, buckets: tuple[float, ...] = (10,), max_hold_s: float = 0.0,
                        topup: float = 0.25) -> dict[str, np.ndarray]:
        """Several resting orders a side, see `rust/src/ladder.rs`. `sizes` is (n_events, 2, levels) contracts: what each side rests at its
        best price and 1, 2 ... ticks behind it after the event. `exits` is (n_events, 2, len(buckets)) int prices ($0.001, own terms; -1
        best, 0 none): where a side closes a position of about `buckets[b]` contracts. Fills also carry `level` (-1 for exits and
        forced sales) and `order`, the size the order was placed with."""
        sizes = np.asarray(sizes)
        entry = np.ascontiguousarray(np.round(sizes * 100), dtype=np.int32)
        leave = np.zeros((entry.shape[0], 2, len(buckets)), np.int32) if exits is None else np.ascontiguousarray(exits, dtype=np.int32)
        b, t = self.book, self.trades
        return chud_replay.simulate_ladder(
            b["ts"], b["side"], b["price"], b["size"], b["snap"], b["seq"], t["ts"], t["price"], t["size"], t["taker_yes"],
            entry.reshape(-1), leave.reshape(-1), np.round(np.asarray(buckets, dtype=np.float64) * 100).astype(np.int64), levels=entry.shape[2],
            data_delay=round(data_delay_ms * 1000), order_delay=round(order_delay_ms * 1000), exit_size=round(max_pos * 100) * 2, max_pos=round(max_pos * 100),
            queue=queue, seed=self.open_us + seed, start=self.bounds(skip_first_s, skip_last_s, max_hold_s + SIM_TAIL_S)[0],
            until=self.bounds(skip_first_s, skip_last_s, max_hold_s + SIM_TAIL_S)[1], max_hold=round(max_hold_s * US), topup=topup)

    def order_labels(self, event: np.ndarray, side: np.ndarray, share: np.ndarray, delay_us: np.ndarray, horizons_us: np.ndarray, *,
                     size: float | np.ndarray = 10, queue: str = "random", seed: int = 0, price: np.ndarray | None = None,
                     stack: np.ndarray | None = None, marks_us: np.ndarray | None = None, sale_us: int = 0, clip: float = 500.0, exit: bool = False) -> dict[str, np.ndarray]:
        """Outcomes of orders never placed, see `rust/src/orders.rs`. `share` < 0: sent on seeing the event.
        `price`: $0.001 in the side's own terms, the best price if left out. `size`: contracts, one for all or one per order.
        With `marks_us`, every piece of a fill is also valued (`value`, $0.001 per contract, orders by marks + 1): at the mid
        `marks_us` after it and sold into the book `sale_us` after it, behind `stack` contracts of ours; with `exit`, one more
        column: closed by a bid resting at the other side's best price where that fills, the rest sold at `sale_us`."""
        b, t = self.book, self.trades
        sizes = np.round(np.broadcast_to(np.asarray(size, dtype=np.float64), event.shape) * 100).astype(np.int64)
        valued = {} if marks_us is None else {
            "stack": np.round((np.zeros(event.shape) if stack is None else stack) * 100).astype(np.int64), "marks": np.asarray(marks_us, dtype=np.int64),
            "sale": int(sale_us), "close": self.close_us, "yes_won": bool(self.yes_won), "clip": clip, "exit": exit}
        return chud_replay.order_labels(
            b["ts"], b["side"], b["price"], b["size"], b["snap"], b["seq"], t["ts"], t["price"], t["size"], t["taker_yes"],
            event.astype(np.int64), side.astype(np.uint8), (np.zeros_like(event) if price is None else price).astype(np.int32), share.astype(np.float32), delay_us.astype(np.int64), np.asarray(horizons_us, dtype=np.int64),
            order_size=sizes, queue=queue, seed=self.open_us + seed, **valued)


def _us(c: str) -> pl.Expr:
    return pl.col(c).dt.timestamp("us")


def _stretches(g: pl.DataFrame, gaps: np.ndarray) -> list[tuple[int, int]]:
    """Row ranges of `g` (one market, in recorder order) that start at a snapshot and run without a reconnect, a
    sequence that steps back, or a gap in the recorder's numbering."""
    snap, seq, recv = g["snap"].to_numpy(), g["seq"].to_numpy(), g["recv"].to_numpy()
    n = len(snap)
    starts = np.flatnonzero(snap & np.concatenate([[True], ~snap[:-1] | (seq[1:] != seq[:-1])]))
    back = np.flatnonzero(np.diff(seq) < 0) + 1
    out = []
    for k, a in enumerate(starts):
        b = int(starts[k + 1]) if k + 1 < len(starts) else n
        later = back[(back > a) & (back < b)]
        if later.size:
            b = int(later[0])
        lost = gaps[(gaps > recv[a]) & (gaps <= recv[b - 1])]
        if lost.size:
            b = int(np.searchsorted(recv, lost[0], side="left"))
        if b > a:
            out.append((int(a), b))
    return out


def _window(open_us: int, close_us: int, strike: float, yes_won: bool, tape: dict, index: tuple, name: str, rows: pl.DataFrame, problem: str | None,
            first: int = 0, last: int = 0, trades: dict | None = None) -> Window:
    return Window(name, open_us, close_us, strike, yes_won, {c: np.ascontiguousarray(rows[c].to_numpy()) for c in ("ts", "side", "price", "size", "snap", "seq", "recv")},
                  tape if trades is None else trades, *index, problem, first, last, None if trades is None else tape)


def load_hour(raw: Path, hour: datetime, need_trades: bool = True) -> list[Window]:
    """Every market that opens inside the UTC hour, usable or not (see `Window.problem`)."""
    name = f"date={hour:%Y-%m-%d}/{hour:%H}.parquet"
    book_path, index_path = raw / "contract_book_live" / name, raw / "index_values_live" / name
    if not book_path.exists() or not index_path.exists():
        return []
    # A market closing at midnight is filed under the day it opened on, like the rest of its hour.
    markets = pl.concat([pl.read_parquet(p) for d in (hour.date(), hour.date() + timedelta(days=1))
                         if (p := raw / "kalshi_markets" / f"date={d}.parquet").exists()] or [pl.DataFrame(schema={"ticker": pl.Utf8})], how="diagonal")
    if markets.is_empty():
        return []
    info = {r["ticker"]: r for r in markets.iter_rows(named=True)}
    book = (
        pl.read_parquet(book_path, columns=["ticker", "side", "kind", "price", "size", "seq", "received_at", "ts"], hive_partitioning=False)
        .select("ticker", "seq", _us("ts"), _us("received_at").alias("recv"), (pl.col("side") == "no").cast(pl.UInt8).alias("side"), (pl.col("kind") == "snapshot").alias("snap"),
                (pl.col("price") * 1000).round().cast(pl.Int32).alias("price"), (pl.col("size") * 100).round().cast(pl.Int64).alias("size"))
        .sort("recv", "seq", maintain_order=True)
    )
    step = book["seq"].diff()
    # The recorder numbers one subscription's frames 1, 2, 3 …; a new subscription starts again at 1.
    gaps = book["recv"].filter((step > 1) | ((step < 0) & (book["seq"] != 1))).to_numpy()
    # Include the previous hour's tail so features at the hour's start have an index history.
    prev = hour - timedelta(hours=1)
    prev_path = raw / "index_values_live" / f"date={prev:%Y-%m-%d}/{prev:%H}.parquet"
    idx = pl.concat([pl.read_parquet(p, columns=["ts", "received_at", "value"], hive_partitioning=False) for p in (prev_path, index_path) if p.exists()]).sort("ts")
    idx_ts, idx_v, idx_recv = idx.select(_us("ts")).to_series().to_numpy(), idx["value"].to_numpy(), idx.select(_us("received_at")).to_series().to_numpy()

    out = []
    for (ticker,), g in book.group_by("ticker", maintain_order=True):
        m = info.get(ticker)
        if m is None or not hour <= m["open_time"] < hour + timedelta(hours=1):
            continue
        open_us, close_us = to_us(m["open_time"]), to_us(m["close_time"])
        g = g.filter(pl.col("ts") < close_us)
        if g.is_empty():
            continue
        tp = raw / "kalshi_trades" / f"date={closing_day(m['close_time'])}" / f"{ticker}.parquet"
        tr = pl.read_parquet(tp) if tp.exists() else pl.DataFrame(schema={"ts": pl.Datetime("us"), "price": pl.Int32, "size": pl.Int64, "taker_yes": pl.Boolean})
        tape = {"ts": tr.select(_us("ts")).to_series().to_numpy(), **{c: np.ascontiguousarray(tr[c].to_numpy()) for c in ("price", "size", "taker_yes")}}
        lo, hi = np.searchsorted(idx_ts, [open_us - 300 * US, close_us])
        no_trades = None if tp.exists() or not need_trades else "no trades file"

        index = (idx_ts[lo:hi], idx_v[lo:hi], idx_recv[lo:hi])
        window = partial(_window, open_us, close_us, float(m["floor_strike"] or np.nan), m["result"] == "yes", tape, index)
        parts = _stretches(g, gaps)
        ts = g["ts"].to_numpy()
        whole = len(parts) == 1 and parts[0][1] == g.height        # rows before the one snapshot change nothing in a replay
        if whole and ts[0] <= open_us + 90 * US and ts[-1] >= close_us - 30 * US:
            out.append(window(ticker, g, no_trades))               # recorded from open to close in one piece
            continue
        kept = 0
        for k, (a, b) in enumerate(parts):
            first, end = int(ts[a]), int(ts[b - 1])
            if end - first < MIN_STRETCH_S * US:
                continue
            last = close_us if b == g.height and end >= close_us - 30 * US else end
            # Trades outside the stretch are not replayed; the first stretch keeps those from before its snapshot, as a whole market does.
            keep = (tape["ts"] >= (first if a else 0)) & (tape["ts"] < (close_us if last == close_us else end))
            out.append(window(ticker if k == 0 else f"{ticker}@{k}", g[a:b], no_trades, first, last, {c: np.ascontiguousarray(v[keep]) for c, v in tape.items()}))
            kept += 1
        if not kept:
            out.append(window(ticker, g, "no snapshot" if not parts else "no usable stretch"))
    return out


def iter_hours(raw: Path, start: date, end: date) -> Iterator[datetime]:
    """Hours from `start` to `end` inclusive that have a book file."""
    d = datetime(start.year, start.month, start.day)
    while d.date() <= end:
        if (raw / "contract_book_live" / f"date={d:%Y-%m-%d}/{d:%H}.parquet").exists():
            yield d
        d += timedelta(hours=1)
