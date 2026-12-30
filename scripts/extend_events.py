"""Append the clean stretches of cut markets to the event cache of days already built (`dataset.extend_day`).

    uv run python scripts/extend_events.py 2026-09-24 2026-12-29
"""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta
from multiprocessing import get_context
from pathlib import Path

from chud_predictor.dataset import extend_day

RAW, E = Path("data/raw"), Path("data/events")

if __name__ == "__main__":
    a, b = (date.fromisoformat(x) for x in sys.argv[1:3])
    days = [d for i in range((b - a).days + 1) if (E / f"date={(d := a + timedelta(days=i))}" / "meta.json").exists()]
    total = [0, 0]
    with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as ex:
        for f in as_completed([ex.submit(extend_day, RAW, E, d) for d in days]):
            r = f.result()
            total = [total[0] + r["added"], total[1] + r["events"]]
            if r["added"]:
                print(f"{r['day']}: {r['added']} windows, {r['events']:,} events added", flush=True)
    print(f"FINISHED {total[0]} windows, {total[1]:,} events added over {len(days)} days", flush=True)
