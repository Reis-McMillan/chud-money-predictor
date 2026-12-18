from datetime import date, datetime

import httpx
import polars as pl
import pytest

from chud_predictor.kalshi import Kalshi, KalshiError, closing_day, fetch_markets, fetch_trades

CUTOFF = "2026-10-17T00:00:00Z"


def market(close: str, result: str = "yes") -> dict:
    return {"ticker": f"KX-{close}", "open_time": close, "close_time": close, "floor_strike": 65000, "result": result, "volume_fp": "12.00", "expiration_value": "65001.5"}


def trade(i: int, us: int, taker: str = "yes") -> dict:
    return {"created_time": f"2026-12-01T00:10:00.{us:06d}Z", "yes_price_dollars": "0.0330", "count_fp": "2.32", "taker_side": taker, "trade_id": str(i), "is_block_trade": False}


def client(handler) -> Kalshi:  # noqa: ANN001
    return Kalshi(httpx.Client(base_url="https://k", transport=httpx.MockTransport(handler)), sleep=lambda _s: None)


def test_days_own_the_market_closing_at_midnight():
    assert closing_day(datetime(2026, 12, 2)) == date(2026, 12, 1)
    assert closing_day(datetime(2026, 12, 2, 0, 15)) == date(2026, 12, 2)


def test_markets_merge_both_routes_and_skip_unsettled(tmp_path):
    def handler(r: httpx.Request) -> httpx.Response:
        if r.url.path == "/historical/cutoff":
            return httpx.Response(200, json={"trades_created_ts": CUTOFF})
        old = r.url.path == "/historical/markets"
        rows = [market("2026-10-16T12:00:00Z"), market("2026-10-15T12:00:00Z")] if old else [market("2026-10-18T00:00:00Z", "no"), market("2026-10-17T12:00:00Z", "")]
        return httpx.Response(200, json={"markets": rows, "cursor": ""})

    assert fetch_markets(client(handler), date(2026, 10, 16), date(2026, 10, 17), tmp_path) == 2
    files = {p.name: pl.read_parquet(p) for p in (tmp_path / "kalshi_markets").iterdir()}
    assert sorted(files) == ["date=2026-10-16.parquet", "date=2026-10-17.parquet"]
    assert files["date=2026-10-17.parquet"]["result"].to_list() == ["no"]


def test_trades_page_backwards_survive_429_and_resume(tmp_path):
    seen = []

    def handler(r: httpx.Request) -> httpx.Response:
        if r.url.path == "/historical/cutoff":
            return httpx.Response(200, json={"trades_created_ts": CUTOFF})
        seen.append(dict(r.url.params))
        if len(seen) == 1:
            return httpx.Response(429)
        if "cursor" not in r.url.params:
            return httpx.Response(200, json={"trades": [trade(3, 9, "no"), trade(2, 5)], "cursor": "c"})
        return httpx.Response(200, json={"trades": [trade(2, 5), trade(1, 5)], "cursor": ""})

    k = client(handler)
    df = k.trades("KX", datetime(2026, 12, 1, 0, 15))
    assert df["trade_id"].to_list() == ["1", "2", "3"]                 # engine order, duplicates dropped
    assert df["price"][0] == 33 and df["size"][0] == 232 and df["taker_yes"].to_list() == [True, True, False]

    (tmp_path / "kalshi_markets").mkdir()
    pl.DataFrame({"ticker": ["KX"], "close_time": [datetime(2026, 12, 1, 0, 15)]}).write_parquet(tmp_path / "kalshi_markets/date=2026-12-01.parquet")
    assert fetch_trades(k, date(2026, 12, 1), tmp_path) == 3
    n = len(seen)
    assert fetch_trades(k, date(2026, 12, 1), tmp_path) == 0 and len(seen) == n


def test_client_errors_are_not_retried():
    with pytest.raises(KalshiError, match="404"):
        client(lambda r: httpx.Response(404, text="nope")).trades("KX", datetime(2026, 12, 1))
