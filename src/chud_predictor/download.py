"""Raw tables on disk as `data/raw/<table>/date=YYYY-MM-DD/HH.parquet`, the archive's own layout.

Two sources fill it. `sync_archive` mirrors the Google Cloud Storage bucket the backend offloads old
days to (it only ever lists and reads there). `fill_from_api` fetches the hours the archive does not
have yet from the live API. An hour already on disk is never fetched again.
"""

from __future__ import annotations

import logging
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

from .api import ApiError, ChudApi, TableSpec

log = logging.getLogger(__name__)
HOUR = timedelta(hours=1)


def hour_path(raw: Path, spec: TableSpec, hour: datetime) -> Path:
    return raw / spec.table / f"date={hour:%Y-%m-%d}" / f"{hour:%H}.parquet"


def sync_archive(raw: Path, specs: list[TableSpec], bucket: str, service_account: str | None, run=subprocess.run) -> None:  # noqa: ANN001
    """`gcloud storage rsync` from the bucket, without deleting anything on either side."""
    for spec in specs:
        dest = raw / spec.table
        dest.mkdir(parents=True, exist_ok=True)
        cmd = ["gcloud", "storage", "rsync", "-r", f"gs://{bucket}/{spec.table}", str(dest)]
        if service_account:
            cmd.append(f"--impersonate-service-account={service_account}")
        log.info("[%s] syncing from gs://%s", spec.name, bucket)
        run(cmd, check=True)


def missing_hours(raw: Path, spec: TableSpec, first: datetime, last: datetime, start: date | None = None, end: date | None = None) -> list[datetime]:
    """Complete hours inside `[first, last]` with no file. The hour holding `last` is still being
    written, and the one holding `first` may already be partly dropped, so neither counts."""
    h = first.replace(minute=0, second=0, microsecond=0)
    if h < first:
        h += HOUR
    out = []
    while h + HOUR <= last:
        if (start is None or h.date() >= start) and (end is None or h.date() <= end) and not hour_path(raw, spec, h).exists():
            out.append(h)
        h += HOUR
    return out


def fetch_hour(api: ChudApi, spec: TableSpec, hour: datetime, raw: Path) -> int | None:
    """Rows written, or None when the transfer could not be verified (nothing is written then)."""
    got = api.fetch(spec, hour, hour + HOUR)
    if not got.ok:
        log.warning("[%s] %s: not written: %s", spec.name, hour, got.note)
        return None
    if got.df.height:
        path = hour_path(raw, spec, hour)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        got.df.write_parquet(tmp, compression="zstd", compression_level=3)
        os.replace(tmp, path)
    return got.df.height


def fill_from_api(api: ChudApi, raw: Path, spec: TableSpec, start: date | None = None, end: date | None = None, jobs: int = 4) -> dict[str, int]:
    out = {"fetched": 0, "empty": 0, "failed": 0, "rows": 0}
    try:
        b = api.bounds(spec)
    except ApiError as e:                                    # a backend older than the table, or a market without its product
        log.warning("[%s] skipped: %s", spec.name, e)
        return out
    if b.min_ts is None or b.max_ts is None:
        return out
    hours = missing_hours(raw, spec, b.min_ts, b.max_ts, start, end)
    log.info("[%s] %d hours to fetch from the API (it holds %s .. %s)", spec.name, len(hours), b.min_ts, b.max_ts)
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        futures = {pool.submit(fetch_hour, api, spec, h, raw): h for h in hours}
        for f in as_completed(futures):
            try:
                n = f.result()
            except Exception as e:  # noqa: BLE001 - one bad hour must not stop the rest
                log.error("[%s] %s: %s", spec.name, futures[f], e)
                n = None
            out["failed" if n is None else "fetched" if n else "empty"] += 1
            out["rows"] += n or 0
    return out
