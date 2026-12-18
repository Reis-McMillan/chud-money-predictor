"""Public Kalshi REST data the backend does not store: settled markets (strike, result) and the trade tape.

No key is needed. The public limit is a token bucket reported in `x-ratelimit-*` headers (about four
1000-trade pages a second), so fetching is sequential and paced by those headers. Markets and trades
older than Kalshi's moving cutoff live under `/historical`, newer ones under `/markets`.

Trade `ts` is the matching engine's microsecond time. The book delta a trade causes carries the same
time floored to the millisecond, so the two join exactly (see `windows.py`).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl

log = logging.getLogger(__name__)

BASE = "https://external-api.kalshi.com/trade-api/v2"
SERIES = "KXBTC15M"
PAGE = 1000
TRADE_SCHEMA = {"ts": pl.Datetime("us"), "price": pl.Int32, "size": pl.Int64, "taker_yes": pl.Boolean, "trade_id": pl.Utf8}


class KalshiError(RuntimeError):
    pass


def _fixed(s: str, scale: int) -> int:
    """Decimal string to a scaled integer without going through a float's rounding."""
    return round(float(s) * scale)


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC).replace(tzinfo=None)


class Kalshi:
    def __init__(self, client: httpx.Client | None = None, sleep=time.sleep) -> None:  # noqa: ANN001 - injected for tests
        self._client = client or httpx.Client(base_url=BASE, timeout=30.0)
        self._sleep = sleep
        self._cutoff: datetime | None = None

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        delay = 1.0
        for _ in range(12):
            try:
                r = self._client.get(path, params=params)
            except httpx.TransportError as e:
                log.warning("%s: %s; retrying", path, e)
                self._sleep(delay)
                delay = min(delay * 2, 30.0)
                continue
            if r.status_code == 200:
                h = r.headers
                # Wait for the refill instead of running into a 429.
                if float(h.get("x-ratelimit-remaining", "1e9")) < float(h.get("x-ratelimit-cost", "0")):
                    self._sleep(float(h.get("x-ratelimit-cost", "50")) / 200.0)
                return r.json()
            if r.status_code == 429 or r.status_code >= 500:
                self._sleep(delay if r.status_code >= 500 else 0.5)
                delay = min(delay * 2, 30.0)
                continue
            raise KalshiError(f"GET {path} -> {r.status_code}: {r.text[:200]}")
        raise KalshiError(f"GET {path}: no success after 12 attempts")

    def _pages(self, path: str, params: dict[str, Any], key: str) -> Iterator[list[dict[str, Any]]]:
        cursor = None
        while True:
            d = self._get(path, {**params, "limit": PAGE, **({"cursor": cursor} if cursor else {})})
            rows = d.get(key) or []
            if rows:
                yield rows
            cursor = d.get("cursor")
            if not cursor or not rows:
                return

    def cutoff(self) -> datetime:
        """Markets settled before this are served by the `/historical` routes."""
        if self._cutoff is None:
            self._cutoff = _ts(self._get("/historical/cutoff", {})["trades_created_ts"])
        return self._cutoff

    def markets(self, start: date, end: date) -> list[dict[str, Any]]:
        """Every settled market of the series closing in `(start 00:00, end+1 00:00]` UTC."""
        lo, hi = datetime(start.year, start.month, start.day), datetime(end.year, end.month, end.day) + timedelta(days=1)
        out = []
        if hi > self.cutoff():
            unix = {"min_close_ts": to_unix(max(lo, self.cutoff() - timedelta(days=1))), "max_close_ts": to_unix(hi)}
            for page in self._pages("/markets", {"series_ticker": SERIES, **unix}, "markets"):
                out += page
        if lo < self.cutoff():
            # This route has no time filter; it lists newest first.
            for page in self._pages("/historical/markets", {"series_ticker": SERIES}, "markets"):
                out += page
                if _ts(page[-1]["close_time"]) <= lo:
                    break
        return [m for m in {m["ticker"]: m for m in out}.values() if lo < _ts(m["close_time"]) <= hi and m.get("result") in ("yes", "no")]

    def trades(self, ticker: str, close: datetime) -> pl.DataFrame:
        path = "/historical/trades" if close < self.cutoff() else "/markets/trades"
        rows: list[tuple] = []
        for page in self._pages(path, {"ticker": ticker}, "trades"):
            rows += [(_ts(t["created_time"]), _fixed(t["yes_price_dollars"], 1000), _fixed(t["count_fp"], 100),
                      t["taker_side"] == "yes", t["trade_id"]) for t in page if not t.get("is_block_trade")]
        # The API lists newest first; reversing keeps engine order inside one timestamp.
        return pl.DataFrame(rows[::-1], schema=TRADE_SCHEMA, orient="row").unique("trade_id", keep="first", maintain_order=True).sort("ts", maintain_order=True)


def to_unix(t: datetime) -> int:
    return int(t.replace(tzinfo=UTC).timestamp())


def closing_day(close: datetime) -> date:
    """The day a market is filed under: one closing at 00:00 belongs to the day that just ended."""
    return (close - timedelta(microseconds=1)).date()


def write_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp, compression="zstd", compression_level=3)
    os.replace(tmp, path)


def fetch_markets(api: Kalshi, start: date, end: date, raw: Path) -> int:
    """Strike and result of every settled market, one file per day."""
    rows = [{"ticker": m["ticker"], "open_time": _ts(m["open_time"]), "close_time": _ts(m["close_time"]), "floor_strike": m.get("floor_strike"),
             "expiration_value": float(m["expiration_value"]) if m.get("expiration_value") else None, "result": m["result"],
             "volume": float(m.get("volume_fp") or 0)} for m in api.markets(start, end)]
    if not rows:
        return 0
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col("open_time", "close_time").cast(pl.Datetime("us")), pl.col("floor_strike").cast(pl.Float64)).sort("close_time")
    df = df.with_columns((pl.col("close_time") - pl.duration(microseconds=1)).dt.date().alias("day"))
    for (day,), g in df.group_by("day"):
        write_atomic(g.drop("day"), raw / "kalshi_markets" / f"date={day}.parquet")
    return df.height


def fetch_trades(api: Kalshi, day: date, raw: Path) -> int:
    """The trade tape of one day's markets, resumable per market. Returns the trades newly fetched."""
    path = raw / "kalshi_markets" / f"date={day}.parquet"
    if not path.exists():
        raise KalshiError(f"{day}: fetch the markets first")
    markets, n = pl.read_parquet(path), 0
    for ticker, close in markets.select("ticker", "close_time").iter_rows():
        out = raw / "kalshi_trades" / f"date={day}" / f"{ticker}.parquet"
        if not out.exists():
            df = api.trades(ticker, close)
            write_atomic(df, out)
            n += df.height
    log.info("%s: %d markets, %d new trades", day, markets.height, n)
    return n
