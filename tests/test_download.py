from datetime import date, datetime, timedelta

import polars as pl
from conftest import index_rows

from chud_predictor.api import TABLES
from chud_predictor.download import fill_from_api, hour_path, missing_hours, sync_archive

BRTI = TABLES["brti"]
T0 = datetime(2026, 12, 1, 22, 30)


def test_only_complete_hours_without_a_file_are_missing(tmp_path):
    last = T0 + timedelta(hours=4)                          # 02:30 the next day
    hours = missing_hours(tmp_path, BRTI, T0, last)
    assert hours == [datetime(2026, 12, 1, 23), datetime(2026, 12, 2, 0), datetime(2026, 12, 2, 1)]
    assert missing_hours(tmp_path, BRTI, T0, last, start=date(2026, 12, 2)) == hours[1:]
    p = hour_path(tmp_path, BRTI, hours[1])
    assert p.relative_to(tmp_path).as_posix() == "index_values_live/date=2026-12-02/00.parquet"
    p.parent.mkdir(parents=True)
    p.touch()
    assert missing_hours(tmp_path, BRTI, T0, last) == [hours[0], hours[2]]


def test_fill_writes_the_archive_layout_and_is_idempotent(api, fake_api, tmp_path):
    src = index_rows(T0, 4 * 3600)
    fake_api.tables[BRTI.table] = src
    got = fill_from_api(api, tmp_path, BRTI)
    assert got == {"fetched": 3, "empty": 0, "failed": 0, "rows": 3 * 3600}
    files = sorted((tmp_path / BRTI.table).glob("date=*/*.parquet"))
    df = pl.concat([pl.read_parquet(f, hive_partitioning=False) for f in files])
    assert df.equals(src.filter((pl.col("ts") >= df["ts"][0]) & (pl.col("ts") <= df["ts"][-1]))) and df.height % 3600 == 0
    n = len(fake_api.data_requests)
    assert fill_from_api(api, tmp_path, BRTI)["fetched"] == 0 and len(fake_api.data_requests) == n


def test_an_unverified_hour_is_not_written(api, fake_api, tmp_path):
    fake_api.tables[BRTI.table] = index_rows(datetime(2026, 12, 1), 7300)
    fake_api.overreport = 1
    got = fill_from_api(api, tmp_path, BRTI)
    assert got["failed"] == 2 and not list(tmp_path.rglob("*.parquet"))


def test_sync_only_reads_the_bucket(tmp_path):
    calls = []
    sync_archive(tmp_path, [BRTI], "bucket", "sa@x", run=lambda cmd, check: calls.append(cmd))
    (cmd,) = calls
    assert cmd[:5] == ["gcloud", "storage", "rsync", "-r", "gs://bucket/index_values_live"]
    assert cmd[5] == str(tmp_path / "index_values_live") and cmd[6] == "--impersonate-service-account=sa@x"
    assert not any("delete" in c for c in cmd)


def test_a_table_the_backend_lacks_is_skipped(api, fake_api, tmp_path):
    fake_api.tables[BRTI.table] = index_rows(T0, 3600)
    assert fill_from_api(api, tmp_path, TABLES["binance-book"]) == {"fetched": 0, "empty": 0, "failed": 0, "rows": 0}
    assert not fake_api.data_requests
