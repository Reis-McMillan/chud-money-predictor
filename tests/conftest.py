"""A fake chud-money API speaking the real wire format: `GET /healthz`, `GET /{tag}` and
`GET /{tag}/data/{alias}` as SSE (`meta`, `rows`*, `done` | `error`)."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import polars as pl
import pytest

from chud_predictor.api import TABLES, TableSpec
from chud_predictor.settings import Settings

TS_FMT = "%Y-%m-%dT%H:%M:%S%.6fZ"
BATCH = 250


def index_rows(start: datetime, n: int, step_ms: int = 1000) -> pl.DataFrame:
    """`n` BRTI rows in the archive's schema."""
    ts = [start + timedelta(milliseconds=step_ms * i) for i in range(n)]
    df = pl.DataFrame({"index_id": ["BRTI"] * n, "source": ["fake"] * n, "value": [100_000.0 + i for i in range(n)],
                       "received_at": [t + timedelta(milliseconds=20) for t in ts], "ts": ts})
    return df.with_columns(pl.col("received_at", "ts").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))


class StaticToken:
    """Stand-in for `auth.TokenProvider`."""

    def __init__(self, token: str = "tok-1") -> None:
        self._token = token
        self.calls = self.invalidated = 0

    def token(self) -> str:
        self.calls += 1
        return self._token

    def invalidate(self) -> None:
        self.invalidated += 1
        self._token = f"tok-{self.invalidated + 1}"


class FakeChudApi:
    def __init__(self) -> None:
        self.tag = "btc-15m"
        self.tables: dict[str, pl.DataFrame] = {}
        self.valid_token: str | None = None      # None: any bearer is accepted
        self.fail_next = 0                       # data requests to answer with 500
        self.error_next = 0                      # ... with meta + half the rows + `error`, no `done`
        self.throttle_next = 0                   # ... with 429
        self.overreport = 0                      # rows `done` claims beyond what was sent
        self.tables_null = False                 # `questdb.tables: null`, as before the first refresh
        self.requests: list[tuple[str, dict]] = []
        self.auth_seen: list[str | None] = []
        self.lock = threading.Lock()

    @property
    def data_requests(self) -> list[dict]:
        return [p for path, p in self.requests if "/data/" in path]

    def summary(self, spec: TableSpec) -> dict:
        df = self.tables.get(spec.table)
        if df is None:
            return {"table": spec.table, "rows": 0, "first_ts": None, "last_ts": None}
        return {"table": spec.table, "rows": df.height, "first_ts": fmt(df["ts"].min()), "last_ts": fmt(df["ts"].max())}

    def detail(self) -> dict:
        tables = None if self.tables_null else {s.name: self.summary(s) for s in TABLES.values()}
        return {"market": {"tag": self.tag}, "questdb": {"tables": tables, "refreshed_at": "2026-12-01T00:00:00Z", "error": None}}


def fmt(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def make_handler(db: FakeChudApi):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"        # close-delimited bodies: no Content-Length on the stream

        def log_message(self, *a) -> None:  # noqa: ANN002
            pass

        def _json(self, code: int, body: object) -> None:
            raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            parts = [p for p in url.path.split("/") if p]
            with db.lock:
                db.requests.append((url.path, params))
                db.auth_seen.append(self.headers.get("Authorization"))
            if parts == ["healthz"]:
                return self._json(200, "ok")
            if parts[0] != db.tag:
                return self._json(404, {"error": f"market '{parts[0]}'"})
            if len(parts) == 1:
                return self._json(200, db.detail())
            if self.headers.get("Authorization") not in ([f"Bearer {db.valid_token}"] if db.valid_token else [db.auth_seen[-1]]):
                return self._json(401, {"error": "missing or invalid access token"})
            spec = next((s for s in TABLES.values() if parts[2] in (s.alias, s.table)), None)
            if spec is None:
                return self._json(404, {"error": f"table '{parts[2]}'"})
            with db.lock:
                for attr, code, msg in (("throttle_next", 429, "at most 10 data streams may run at once per user"), ("fail_next", 500, "boom")):
                    if getattr(db, attr) > 0:
                        setattr(db, attr, getattr(db, attr) - 1)
                        return self._json(code, {"error": msg})
                broken = db.error_next > 0
                db.error_next -= broken
            self._stream(spec, params, broken)

        def _stream(self, spec: TableSpec, params: dict[str, str], broken: bool) -> None:
            columns = [c for c, _ in spec.columns]
            df = db.tables.get(spec.table, pl.DataFrame(schema=spec.schema)).sort("ts")
            lo, hi = (datetime.fromisoformat(params[k].replace("Z", "+00:00")) for k in ("start", "end"))
            df = df.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)).with_columns(pl.col("received_at", "ts").dt.strftime(TS_FMT))
            rows = [list(r) for r in df.select(columns).iter_rows()]
            self.send_response(200)
            self.end_headers()
            self._frame("meta", {"table": spec.table, "key_column": spec.key_column, "key": spec.key, "columns": columns})
            cut = len(rows) // 2 if broken else len(rows)
            for i in range(0, cut, BATCH):
                self.wfile.write(b":\n\n")
                self._frame("rows", rows[i: min(i + BATCH, cut)])
            if broken:
                self._frame("error", {"error": "questdb query failed: connection reset", "rows": cut, "resume_from": None})
            else:
                self._frame("done", {"rows": len(rows) + db.overreport})

        def _frame(self, name: str, data: object) -> None:
            self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())

    return Handler


@pytest.fixture
def fake_api():
    db = FakeChudApi()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(db))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    db.port = server.server_address[1]  # type: ignore[attr-defined]
    yield db
    server.shutdown()
    server.server_close()


@pytest.fixture
def tokens() -> StaticToken:
    return StaticToken()


@pytest.fixture
def settings(fake_api, tmp_path: Path) -> Settings:
    return Settings(api_base=f"http://127.0.0.1:{fake_api.port}", market_tag="btc-15m", data_dir=tmp_path / "data")


@pytest.fixture
def api(settings, tokens):
    """`ChudApi` against the fake server, with the retry backoff neutralised."""
    from chud_predictor.api import ChudApi

    with ChudApi(settings, tokens, sleep=lambda _s: None) as client:
        yield client
