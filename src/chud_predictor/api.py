"""Client for the chud-money HTTP API (`GET /{tag}/data/{alias}`, Server-Sent Events).

The API serves what is still in QuestDB; older days are in the archive bucket (see `download.py`). Both
hold the same columns, and `TableSpec.schema` is the archive's Parquet schema, so an hour fetched here is
interchangeable with an archived one.

The key filter is applied server-side from the market document; `meta.key` is asserted against the spec
so a mis-tagged market can never contaminate a local file. Rows arrive in `rows` events, each a JSON
array of rows in the order of `meta.columns`. Integrity of a fetch is `done.rows == rows parsed`
(`Fetch.ok`); there are no per-hour counts to compare against.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, NoReturn

import httpx
import polars as pl

from .settings import Settings

if TYPE_CHECKING:                       # `auth` pulls in the whole Verys flow; the client only needs the protocol
    from .auth import TokenProvider

log = logging.getLogger(__name__)

#: Server-side caps on concurrent exports (`USER_STREAMS` and `DATA_STREAMS` in chud-money).
USER_STREAMS, DATA_STREAMS = 10, 20
#: 429 backoff, seconds, before ±20 % jitter; the last value repeats.
THROTTLE_BACKOFF = (5.0, 10.0, 20.0, 40.0, 60.0, 60.0)


UTC_US = pl.Datetime("us", "UTC")
_T, _F, _I = pl.Utf8, pl.Float64, pl.Int64


@dataclass(frozen=True)
class TableSpec:
    name: str                        # what the CLI calls it
    table: str                       # QuestDB table, bucket prefix and raw sub-directory
    alias: str                       # URL segment
    key_column: str                  # symbol column the API filters on
    key: str                         # its value, asserted against `meta.key`
    columns: tuple[tuple[str, pl.DataType], ...]

    @property
    def schema(self) -> dict[str, pl.DataType]:
        return dict(self.columns)


_STAMPS = (("received_at", UTC_US), ("ts", UTC_US))
_CONTRACT_BOOK = (("ticker", _T), ("series_ticker", _T), ("side", _T), ("kind", _T), ("source", _T), ("price", _F), ("size", _F), ("seq", _I), *_STAMPS)
_CONTRACT_TICKER = (
    ("ticker", _T), ("series_ticker", _T), ("source", _T), ("floor_strike", _F), ("price", _F), ("yes_bid", _F), ("yes_ask", _F), ("yes_bid_size", _F),
    ("yes_ask_size", _F), ("last_trade_size", _F), ("volume", _F), ("open_interest", _F), ("dollar_volume", _I), ("dollar_open_interest", _I), *_STAMPS)
_CB_BOOK = (("product", _T), ("side", _T), ("kind", _T), ("source", _T), ("price", _F), ("size", _F), ("sequence_num", _I), *_STAMPS)
_CONTRACT_TRADES = (
    ("ticker", _T), ("series_ticker", _T), ("taker_side", _T), ("kind", _T), ("source", _T), ("trade_id", _T), ("price", _F), ("size", _F), ("seq", _I), ("sent_at", UTC_US), *_STAMPS)
_CB_TRADES = (
    ("product", _T), ("maker_side", _T), ("kind", _T), ("source", _T), ("trade_id", _I), ("price", _F), ("size", _F), ("sequence_num", _I), ("sent_at", UTC_US), *_STAMPS)
_CB_TICKER = (("product", _T), ("source", _T), *((c, _F) for c in (
    "price", "best_bid", "best_ask", "best_bid_qty", "best_ask_qty", "volume_24h", "low_24h", "high_24h", "low_52w", "high_52w", "pct_chg_24h")), ("sequence_num", _I), *_STAMPS)
#: Binance's book ticker has no exchange time: `ts` is when the recorder received it.
_BN_TICKER = (("product", _T), ("source", _T), *((c, _F) for c in ("best_bid", "best_ask", "best_bid_qty", "best_ask_qty")), ("update_id", _I), *_STAMPS)

TABLES: dict[str, TableSpec] = {s.name: s for s in (
    TableSpec("brti", "index_values_live", "index-live", "index_id", "BRTI", (("index_id", _T), ("source", _T), ("value", _F), *_STAMPS)),
    TableSpec("ticker", "contract_ticker_live", "ticker", "series_ticker", "KXBTC15M", _CONTRACT_TICKER),
    TableSpec("book", "contract_book_live", "book", "series_ticker", "KXBTC15M", _CONTRACT_BOOK),
    TableSpec("trades", "contract_trades_live", "trades", "series_ticker", "KXBTC15M", _CONTRACT_TRADES),
    TableSpec("coinbase-ticker", "coinbase_ticker_live", "coinbase-ticker", "product", "BTC-USD", _CB_TICKER),
    TableSpec("coinbase-book", "coinbase_book_live", "coinbase-book", "product", "BTC-USD", _CB_BOOK),
    TableSpec("coinbase-trades", "coinbase_trades_live", "coinbase-trades", "product", "BTC-USD", _CB_TRADES),
    TableSpec("perp-ticker", "coinbase_perp_ticker_live", "perp-ticker", "product", "BIP-20DEC30-CDE", _CB_TICKER),
    TableSpec("perp-book", "coinbase_perp_book_live", "perp-book", "product", "BIP-20DEC30-CDE", _CB_BOOK),
    TableSpec("perp-trades", "coinbase_perp_trades_live", "perp-trades", "product", "BIP-20DEC30-CDE", _CB_TRADES),
    # Binance spot, public market data only. The book holds the levels within about 0.5% of the mid.
    TableSpec("binance-ticker", "binance_ticker_live", "binance-ticker", "product", "BTCUSDT", _BN_TICKER),
    TableSpec("binance-book", "binance_book_live", "binance-book", "product", "BTCUSDT", _CB_BOOK),
    TableSpec("binance-trades", "binance_trades_live", "binance-trades", "product", "BTCUSDT", _CB_TRADES),
)}
#: What the Kalshi + BRTI version uses.
DEFAULT_TABLES = ("brti", "ticker", "book")


class ApiError(RuntimeError):
    pass


@dataclass(frozen=True)
class Bounds:
    rows: int
    min_ts: datetime | None
    max_ts: datetime | None


@dataclass(frozen=True)
class TableSummary:
    """One entry of `GET /{tag}` → `questdb.tables`, already key-filtered by the server."""
    table: str
    rows: int
    first_ts: datetime | None
    last_ts: datetime | None


def parse_api_ts(s: str | None) -> datetime | None:
    """RFC3339 (`…Z`, any fractional precision) -> tz-naive UTC datetime."""
    if s is None:
        return None
    t = s.strip()
    if t.endswith(("Z", "z")):
        head, _, frac = t[:-1].partition(".")
        return datetime.fromisoformat(head + (f".{frac[:6]}" if frac else ""))
    dt = datetime.fromisoformat(t)
    return dt if dt.tzinfo is None else dt.astimezone(UTC).replace(tzinfo=None)


def ts_param(t: datetime) -> str:
    """A tz-naive UTC datetime as the `start`/`end` query parameter."""
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


# -- SSE -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SseEvent:
    event: str
    data: str
    id: str | None = None
    retry: int | None = None


def iter_sse(lines: Iterable[str]) -> Iterator[SseEvent]:
    """Parse `resp.iter_lines()` into events: a blank line dispatches, `:` comments (the 15 s
    keep-alives) are ignored, repeated `data:` fields join with `\\n`, a missing `event:` is
    `message`, and a trailing event with no blank line after it is dropped."""
    event: str | None = None
    data: list[str] = []
    ident: str | None = None
    retry: int | None = None
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if event is not None or data:
                yield SseEvent(event or "message", "\n".join(data), ident, retry)
            event, data, ident, retry = None, [], None, None
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
        elif field == "id":
            ident = value
        elif field == "retry":
            retry = int(value) if value.isdigit() else None


# -- one range -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Fetch:
    """Rows of one time range plus the server's own count. `ok` is transport integrity, not a promise
    that QuestDB holds nothing more for that range."""
    df: pl.DataFrame
    reported_rows: int | None
    attempts: int
    note: str | None = None

    @property
    def ok(self) -> bool:
        return self.reported_rows is not None and self.reported_rows == self.df.height


def rows_to_frame(rows: list[list[Any]], columns: list[str], spec: TableSpec) -> pl.DataFrame:
    """JSON rows in `columns` order to the archive's schema, sorted by `ts`."""
    wire = {c: (pl.Utf8 if t == UTC_US else t) for c, t in spec.columns}
    if not rows:
        return pl.DataFrame(schema=spec.schema)
    df = pl.DataFrame(rows, schema=[(c, wire.get(c, pl.Utf8)) for c in columns], orient="row", strict=False)
    stamps = [pl.col(c).str.to_datetime("%Y-%m-%dT%H:%M:%S%.fZ", time_unit="us").dt.replace_time_zone("UTC") for c, t in spec.columns if t == UTC_US]
    return df.with_columns(stamps).select(c for c, _ in spec.columns).sort("ts", maintain_order=True)


class _Throttled(Exception):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class _Rejected(Exception):
    """401/403: the bearer token was refused."""


class _Transient(Exception):
    """5xx or a transport error: worth another attempt."""


def _throttle_delay(n: int, retry_after: float | None) -> float:
    """`n`-th 429 (1-based): `Retry-After` if the API ever sends one, else the fixed ladder, ±20 %."""
    if retry_after is not None:
        return retry_after * random.uniform(1.0, 1.2)
    return THROTTLE_BACKOFF[min(n, len(THROTTLE_BACKOFF)) - 1] * random.uniform(0.8, 1.2)


def _retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("Retry-After")
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None


def _error_body(resp: httpx.Response) -> str:
    """The `{"error": …}` message the API returns for every 4xx/5xx, else raw text."""
    try:
        body = resp.read().decode(errors="replace")
    except Exception:  # noqa: BLE001 - a broken body must not mask the status code
        return ""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body.strip()[:300]
    return str(parsed.get("error", parsed))[:300] if isinstance(parsed, dict) else body.strip()[:300]


class ChudApi:
    """The single data seam: public metadata plus authenticated SSE exports.

    `tokens.token()` is called once per connection open and never cached here, so a token that
    expires mid-backfill is renewed by the provider; a 401/403 invalidates it and retries once.
    """

    def __init__(
        self,
        settings: Settings,
        tokens: TokenProvider,
        client: httpx.Client | None = None,
        retries: int = 3,
        throttle_retries: int = 6,
        sleep=time.sleep,  # noqa: ANN001 - injected for tests
    ):
        self.settings = settings
        self.tokens = tokens
        self.retries = retries
        self.throttle_retries = throttle_retries
        self._sleep = sleep
        self._client = client or httpx.Client(
            base_url=settings.api_base,
            timeout=httpx.Timeout(settings.api_timeout_s, connect=10.0),
        )

    @property
    def tag(self) -> str:
        return self.settings.market_tag

    # -- public metadata ---------------------------------------------------------------

    def health(self) -> str:
        """`GET /healthz` (public): the literal `ok` of a live deployment."""
        return self._get("/healthz").text.strip()

    def market(self) -> dict[str, Any]:
        """`GET /{tag}` (public): market document, feed status and the cached QuestDB summary."""
        return self._get(f"/{self.tag}").json()

    def summaries(self) -> dict[str, TableSummary]:
        """`questdb.tables` keyed by QuestDB table name. The API keys it by role (`live`,
        `contract_book`, …); a list is tolerated in case that shape ever changes."""
        snap = self.market().get("questdb") or {}
        tables = snap.get("tables")
        error = snap.get("error")
        if not tables:
            raise ApiError(
                f"{self.tag}: the API has no QuestDB summary yet"
                + (f" ({error})" if error else "")
                + "; it is refreshed every 60 s after the feed starts, so retry shortly"
            )
        if error:
            log.warning("[%s] the API's QuestDB summary is stale (refreshed_at %s): %s", self.tag, snap.get("refreshed_at"), error)
        entries = tables.values() if isinstance(tables, dict) else tables
        out: dict[str, TableSummary] = {}
        for entry in entries:
            if not entry:
                continue
            out[entry["table"]] = TableSummary(
                table=entry["table"],
                rows=int(entry.get("rows") or 0),
                first_ts=parse_api_ts(entry.get("first_ts")),
                last_ts=parse_api_ts(entry.get("last_ts")),
            )
        return out

    def bounds(self, spec: TableSpec) -> Bounds:
        """Row count and ts range of `spec.table` for this market's key (≤60 s stale)."""
        summary = self.summaries().get(spec.table)
        if summary is None:
            raise ApiError(f"{self.tag}: the API reports no summary for {spec.table}")
        return Bounds(rows=summary.rows, min_ts=summary.first_ts, max_ts=summary.last_ts)

    # -- rows --------------------------------------------------------------------------

    def fetch(self, spec: TableSpec, start: datetime, end: datetime) -> Fetch:
        """All rows with `start <= ts < end` (tz-naive UTC). Retried from scratch, since the export is
        idempotent; keep ranges to an hour or so for the book tables."""
        if start >= end:
            return Fetch(pl.DataFrame(schema=spec.schema), 0, 0, "start >= end: nothing requested")
        path = f"/{self.tag}/data/{spec.alias}"
        params = {"start": ts_param(start), "end": ts_param(end)}
        label = f"{spec.alias} {start:%Y-%m-%d %H:%M}"
        attempts = transient = throttled = 0
        invalidated = False
        while True:
            attempts += 1
            try:
                rows, columns, reported, note = self._stream(path, params, spec)
            except _Throttled as e:
                throttled += 1
                if throttled >= self.throttle_retries:
                    raise ApiError(f"{label}: still throttled after {throttled} attempts ({e}). The API runs at most {USER_STREAMS} exports "
                                   f"per user and {DATA_STREAMS} in total; retry with fewer --jobs.") from e
                log.warning("%s: throttled (%s), attempt %d/%d", label, e, throttled, self.throttle_retries)
                self._sleep(_throttle_delay(throttled, e.retry_after))
                continue
            except _Rejected as e:
                if invalidated:
                    raise ApiError(f"{label}: {e}") from e
                invalidated = True
                log.warning("%s: %s; renewing the token and retrying once", label, e)
                self.tokens.invalidate()
                continue
            except _Transient as e:
                transient += 1
                if transient >= self.retries:
                    raise ApiError(f"{label}: failed after {transient} attempts: {e}") from e
                log.warning("%s: %s, attempt %d/%d", label, e, transient, self.retries)
                self._sleep(2.0 ** (transient - 1))
                continue

            df = rows_to_frame(rows, columns, spec)
            self._check_range(df, spec, start, end)
            got = Fetch(df, reported, attempts, note)
            if got.ok:
                return got
            note = note or f"{df.height} rows parsed, server reported {reported}"
            transient += 1
            if transient >= self.retries:
                log.error("%s: %s after %d attempts", label, note, attempts)
                return Fetch(df, reported, attempts, note)
            log.warning("%s: %s, attempt %d/%d", label, note, transient, self.retries)
            self._sleep(2.0 ** (transient - 1))

    def _stream(self, path: str, params: dict[str, str], spec: TableSpec) -> tuple[list[list[Any]], list[str], int | None, str | None]:
        """One SSE connection: the rows, their column names, `done.rows` (None when the stream ended
        without a terminal `done`) and a note describing why, if it did not."""
        headers = {"Authorization": f"Bearer {self.tokens.token()}", "Accept": "text/event-stream"}
        rows: list[list[Any]] = []
        columns: list[str] = []
        reported: int | None = None
        note: str | None = None
        try:
            with self._client.stream("GET", path, params=params, headers=headers) as resp:
                if resp.status_code != 200:
                    self._raise_status(resp, path)
                for ev in iter_sse(resp.iter_lines()):
                    if ev.event == "rows":
                        rows += json.loads(ev.data)
                    elif ev.event == "meta":
                        meta = json.loads(ev.data)
                        self._check_meta(meta, spec)
                        columns = list(meta["columns"])
                    elif ev.event == "done":
                        reported = int(json.loads(ev.data).get("rows", -1))
                        break
                    elif ev.event == "error":
                        body = json.loads(ev.data)
                        note = f"server failed mid-stream after {body.get('rows')} rows: {body.get('error')}"
                        break
        except httpx.ConnectError as e:
            raise ApiError(f"cannot reach {self.settings.api_base}: {e}") from e
        except httpx.TransportError as e:
            raise _Transient(f"transport error: {e}") from e
        if reported is None and note is None:
            note = "stream ended without a `done` event" if columns else "stream ended without a `meta` event"
        return rows, columns, reported, note

    def _raise_status(self, resp: httpx.Response, path: str) -> NoReturn:
        code, message = resp.status_code, _error_body(resp)
        if code == 429:
            raise _Throttled(message or "too many data streams", _retry_after(resp))
        if code in (401, 403):
            raise _Rejected(f"the API rejected the bearer token ({code}): {message}")
        if code >= 500:
            raise _Transient(f"{code}: {message}")
        raise ApiError(f"GET {path} -> {code}: {message}")

    def _check_meta(self, meta: dict[str, Any], spec: TableSpec) -> None:
        """A mismatch means the URL or the market document points somewhere else: never retry it."""
        got = (meta.get("table"), meta.get("key_column"), meta.get("key"))
        want = (spec.table, spec.key_column, spec.key)
        if got != want:
            raise ApiError(f"{spec.alias}: the API streams {got} but this build expects {want}")
        columns = set(meta.get("columns") or ())
        missing = [c for c, _ in spec.columns if c not in columns]
        if missing:
            raise ApiError(f"{spec.table}: the API no longer exposes {', '.join(missing)} (columns: {sorted(columns)})")

    def _check_range(self, df: pl.DataFrame, spec: TableSpec, start: datetime, end: datetime) -> None:
        if df.is_empty():
            return
        lo, hi = df["ts"].min().replace(tzinfo=None), df["ts"].max().replace(tzinfo=None)
        if lo < start or hi >= end:
            raise ApiError(f"{spec.alias}: got ts {lo} .. {hi} outside the requested [{start}, {end})")

    # -- transport for the public routes -----------------------------------------------

    def _get(self, path: str) -> httpx.Response:
        """Unauthenticated GET with the same 5xx/transport backoff as the stream."""
        delay = 1.0
        for attempt in range(1, self.retries + 1):
            try:
                resp = self._client.get(path)
            except httpx.ConnectError as e:
                raise ApiError(f"cannot reach {self.settings.api_base}: {e}") from e
            except httpx.TransportError as e:
                last: str = f"transport error: {e}"
            else:
                if resp.status_code < 400:
                    return resp
                if resp.status_code < 500:
                    raise ApiError(f"GET {path} -> {resp.status_code}: {_error_body(resp)}")
                last = f"{resp.status_code}: {_error_body(resp)}"
            if attempt == self.retries:
                raise ApiError(f"GET {path} failed after {attempt} attempts: {last}")
            log.warning("GET %s: %s, attempt %d/%d", path, last, attempt, self.retries)
            self._sleep(delay)
            delay *= 2
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ChudApi:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
