from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from conftest import index_rows

from chud_predictor.api import TABLES, ApiError, ChudApi, SseEvent, iter_sse, parse_api_ts, rows_to_frame, ts_param
from chud_predictor.settings import Settings

BRTI = TABLES["brti"]
T0 = datetime(2026, 12, 1, 5)
T1 = T0 + timedelta(hours=1)


def test_iter_sse_parses_frames_comments_and_crlf():
    lines = [":", "event: meta", 'data: {"a": 1}', "retry: 10000", "", "event: rows", "data: [[1]]", "id: x", "", "data: one", "data: two", "",
             "event: done", "data: {}"]                      # trailing event, never dispatched
    assert list(iter_sse(f"{line}\r\n" for line in lines)) == [
        SseEvent("meta", '{"a": 1}', None, 10_000), SseEvent("rows", "[[1]]", "x", None), SseEvent("message", "one\ntwo", None, None)]


def test_ts_helpers_round_trip():
    assert ts_param(datetime(2025, 9, 18, 1, 2, 3, 4)) == "2025-09-18T01:02:03.000004Z"
    assert parse_api_ts("2025-09-18T01:02:03.000004Z") == datetime(2025, 9, 18, 1, 2, 3, 4)
    assert parse_api_ts("2026-09-17T02:00:30.123456789Z") == datetime(2026, 9, 17, 2, 0, 30, 123456)
    assert parse_api_ts(None) is None


@pytest.mark.parametrize("spec", TABLES.values(), ids=lambda s: s.name)
def test_rows_to_frame_gives_the_archive_schema(spec):
    stamp = "2026-12-01T05:00:00.250000Z"
    value = {"String": "x", "Float64": 1, "Int64": 7}        # whole doubles arrive as JSON integers
    row = [value.get(str(t), stamp) for c, t in spec.columns]
    nulls = [stamp if c == "ts" else None for c, _ in spec.columns]
    order = [c for c, _ in spec.columns]
    df = rows_to_frame([row[::-1], nulls[::-1]], order[::-1], spec)
    assert df.schema == spec.schema and df.height == 2 and df["ts"][0].replace(tzinfo=None) == datetime(2026, 12, 1, 5, 0, 0, 250_000)
    assert rows_to_frame([], [], spec).schema == spec.schema


def test_public_routes_send_no_token(api, fake_api, tokens):
    assert api.health() == "ok" and api.market()["market"]["tag"] == "btc-15m"
    assert fake_api.auth_seen == [None, None] and tokens.calls == 0


def test_bounds(api, fake_api):
    fake_api.tables[BRTI.table] = index_rows(T0, 600)
    b = api.bounds(BRTI)
    assert (b.rows, b.min_ts, b.max_ts) == (600, T0, T0 + timedelta(seconds=599))
    fake_api.tables_null = True
    with pytest.raises(ApiError, match="60 s"):
        api.bounds(BRTI)


def test_fetch_is_half_open_and_matches_the_source(api, fake_api):
    src = index_rows(T0, 4000)
    fake_api.tables[BRTI.table] = src
    got = api.fetch(BRTI, T0, T1)
    assert got.ok and got.attempts == 1 and got.df.equals(src.head(3600))
    assert fake_api.data_requests == [{"start": ts_param(T0), "end": ts_param(T1)}]
    assert api.fetch(BRTI, T1, T1).ok and len(fake_api.data_requests) == 1      # an empty range asks nothing


def test_retries(api, fake_api):
    fake_api.tables[BRTI.table] = index_rows(T0, 1000)
    fake_api.fail_next = 2
    assert api.fetch(BRTI, T0, T1).attempts == 3
    fake_api.error_next = 1
    assert api.fetch(BRTI, T0, T1).ok
    fake_api.fail_next = 3
    with pytest.raises(ApiError, match="after 3 attempts"):
        api.fetch(BRTI, T0, T1)


def test_an_unverified_transfer_is_not_ok(api, fake_api):
    fake_api.tables[BRTI.table] = index_rows(T0, 1000)
    fake_api.error_next = 99
    got = api.fetch(BRTI, T0, T1)
    assert not got.ok and got.df.height == 500 and "mid-stream" in got.note
    fake_api.error_next, fake_api.overreport = 0, 5
    got = api.fetch(BRTI, T0, T1)
    assert not got.ok and got.reported_rows == 1005


def test_throttling(settings, tokens, fake_api):
    fake_api.tables[BRTI.table] = index_rows(T0, 10)
    fake_api.throttle_next = 3
    slept: list[float] = []
    with ChudApi(settings, tokens, sleep=slept.append) as api:
        assert api.fetch(BRTI, T0, T1).attempts == 4
    assert [s / b for s, b in zip(slept, (5, 10, 20), strict=True)] == pytest.approx([1.0] * 3, abs=0.2)
    fake_api.throttle_next = 99
    with ChudApi(settings, tokens, sleep=lambda _s: None, throttle_retries=2) as api:
        with pytest.raises(ApiError, match="at most 10 exports"):
            api.fetch(BRTI, T0, T1)


def test_rejected_token_is_renewed_once(api, fake_api, tokens):
    fake_api.tables[BRTI.table] = index_rows(T0, 10)
    fake_api.valid_token = "tok-2"
    assert api.fetch(BRTI, T0, T1).attempts == 2 and tokens.invalidated == 1
    fake_api.valid_token = "never"
    with pytest.raises(ApiError, match="401"):
        api.fetch(BRTI, T0, T1)


def test_mismatches_are_fatal_and_not_retried(api, fake_api):
    fake_api.tables[BRTI.table] = index_rows(T0, 10)
    with pytest.raises(ApiError, match="expects"):
        api.fetch(replace(BRTI, key="ETHUSD_RR"), T0, T1)
    with pytest.raises(ApiError, match="no longer exposes price"):
        api.fetch(replace(BRTI, columns=(*BRTI.columns, ("price", BRTI.columns[2][1]))), T0, T1)
    with pytest.raises(ApiError, match="404"):
        api.fetch(replace(BRTI, alias="nope"), T0, T1)
    assert len(fake_api.data_requests) == 3


def test_cannot_reach_the_api(tokens, tmp_path):
    with ChudApi(Settings(api_base="http://127.0.0.1:1", data_dir=tmp_path), tokens, sleep=lambda _s: None) as api:
        with pytest.raises(ApiError, match="cannot reach http://127.0.0.1:1"):
            api.fetch(BRTI, T0, T1)
