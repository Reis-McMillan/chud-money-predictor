"""Best quotes and near depth of Coinbase spot and futures and of Binance spot, as the recorder learned of them.

Two feeds tell us the best bid and ask: the ticker, sent with every trade and quick to arrive, and the order
book, batched about every 50 ms and slower. `build_day` replays the book and merges the two in order of
arrival, dropping a message that is older news than one already seen. One row is one message; the result
is cached as `<out>/<name>/date=YYYY-MM-DD/HH.parquet`, filed by arrival.

Binance's ticker carries no exchange time, so its `ts` is its arrival, while its book, in 100 ms batches, has
the exchange's: a book message is then always the older news and only supplies the depth. Its book is stored
within about 0.5% of the mid, which covers both depth bands.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path

import chud_replay
import numpy as np
import polars as pl

HOUR = timedelta(hours=1)
PRODUCTS = {"spot": ("coinbase_ticker_live", "coinbase_book_live"), "perp": ("coinbase_perp_ticker_live", "coinbase_perp_book_live"),
            "binance": ("binance_ticker_live", "binance_book_live")}
DEPTH = ("bid1", "ask1", "bid5", "ask5")          # size within 1 and 5 basis points of the mid


def _path(root: Path, table: str, hour: datetime) -> Path:
    return root / table / f"date={hour:%Y-%m-%d}" / f"{hour:%H}.parquet"


def _us(c: str) -> pl.Expr:
    return pl.col(c).dt.timestamp("us")


def _book(path: Path) -> pl.DataFrame:
    return (
        pl.read_parquet(path, columns=["side", "kind", "price", "size", "sequence_num", "received_at", "ts"], hive_partitioning=False)
        .sort("received_at", "sequence_num", maintain_order=True)
        .select(_us("ts"), _us("received_at").alias("recv"), (pl.col("side") == "offer").alias("ask"), (pl.col("price") * 100).round().cast(pl.Int64).alias("price"), "size",
                (pl.col("kind") == "snapshot").alias("snap"), pl.struct("received_at", "sequence_num").rle_id().cast(pl.Int64).alias("msg"))
    )


def _warm_from(raw: Path, table: str, day: datetime, reach: int = 48) -> datetime | None:
    """The last hour before `day` that holds a snapshot: the book is only known from there on."""
    for k in range(1, reach + 1):
        p = _path(raw, table, day - k * HOUR)
        if p.exists() and pl.scan_parquet(p, hive_partitioning=False).filter(pl.col("kind") == "snapshot").head(1).collect().height:
            return day - k * HOUR
    return None


def build_day(raw: Path, out: Path, name: str, day: date) -> int:
    """Rows written; hours already there are kept, and hours with no data have no file."""
    ticker, table = PRODUCTS[name]
    start = datetime(day.year, day.month, day.day)
    hours = [start + k * HOUR for k in range(24)]
    todo = {h for h in hours if not _path(out, name, h).exists() and (_path(raw, table, h).exists() or _path(raw, ticker, h).exists())}
    if not todo:
        return 0
    book, n = chud_replay.SpotBook(), 0
    h = _warm_from(raw, table, start) or start
    while h <= max(todo):
        parts = []
        if (p := _path(raw, table, h)).exists():
            b = _book(p)
            q = book.feed(*(b[c].to_numpy() for c in ("msg", "ask", "price", "size", "snap")))
            if h in todo:
                d = q["depth"].reshape(-1, 4)
                parts.append(b.select("recv", "ts")[q["row"]].with_columns(
                    pl.Series("bid", q["bid"] / 100), pl.Series("ask", q["ask"] / 100), pl.Series("bid_size", q["bid_size"]), pl.Series("ask_size", q["ask_size"]),
                    *(pl.Series(c, d[:, i]) for i, c in enumerate(DEPTH))))
        if h in todo:
            if (p := _path(raw, ticker, h)).exists():
                parts.append(pl.read_parquet(p, hive_partitioning=False).filter((pl.col("best_bid") > 0) & (pl.col("best_bid") < pl.col("best_ask"))).select(
                    _us("received_at").alias("recv"), _us("ts"), pl.col("best_bid").alias("bid"), pl.col("best_ask").alias("ask"), pl.col("best_bid_qty").alias("bid_size"), pl.col("best_ask_qty").alias("ask_size"),
                    *(pl.lit(None, pl.Float64).alias(c) for c in DEPTH)))
            if parts:
                df = pl.concat(parts).sort("recv", "ts").with_columns(pl.col(*DEPTH).forward_fill()).filter(pl.col("ts") >= pl.col("ts").cum_max())
                path = _path(out, name, h)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                df.write_parquet(tmp)
                os.replace(tmp, path)
                n += df.height
        h += HOUR
    return n


def build(raw: Path, out: Path, start: date, end: date, jobs: int = 8) -> int:
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
        return sum(f.result() for f in [ex.submit(build_day, raw, out, name, d) for d in days for name in PRODUCTS])


@dataclass
class Quotes:
    """One product's messages around an hour, in order of arrival."""

    recv: np.ndarray
    mid: np.ndarray
    touch: np.ndarray          # share of the touch size on the bid, less a half
    near: np.ndarray           # the same for the size within 1 and 5 basis points, (n, 2)

    @classmethod
    def load(cls, root: Path, name: str, hour: datetime) -> Quotes:
        files = [p for h in (hour - HOUR, hour) if (p := _path(root, name, h)).exists()]
        if not files:
            return cls(np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros((0, 2)))
        d = pl.concat([pl.read_parquet(p, hive_partitioning=False) for p in files]).fill_null(0)

        def share(b: str, a: str) -> np.ndarray:
            x, y = d[b].to_numpy(), d[a].to_numpy()
            return np.where(x + y > 0, x / np.maximum(x + y, 1e-12), 0.5) - 0.5

        return cls(d["recv"].to_numpy(), (d["bid"].to_numpy() + d["ask"].to_numpy()) / 2, share("bid_size", "ask_size"), np.stack([share("bid1", "ask1"), share("bid5", "ask5")], 1))

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Index of the last message received by `t`, and how long ago (µs) that was; huge if none."""
        i = np.searchsorted(self.recv, t, side="right") - 1
        age = np.where(i >= 0, t - self.recv[np.maximum(i, 0)], 1 << 60) if self.recv.size else np.full(t.shape, 1 << 60)
        return np.maximum(i, 0), age
