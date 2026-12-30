"""Retrain the order model for the loop measured live, and choose how it trades on the newest days.

Two label sets, both trained as the release was (L transformer, 3,000 steps of a 16k schedule), two seeds each:

- `base`: the released recipe, `data/orders_q5`: 10-110 ms round trip, entry on the sale 5 s after a fill (`out5`).
- `live`: `data/orders_live`: 1-20 ms round trip, and one more mark, `exit5`: the fill leaves through a resting exit
  where that fills and only what is left at 5 s is sold into the book.

Training days are Sep 24 to Dec 5; the days from Dec 17 on are validation, and every choice here is made on them.
Each run's values are written a day at a time, replayed and deleted, so the disk never holds more than a day of them.

    uv run python scripts/retrain_live.py label --last 2026-12-29
    uv run python scripts/retrain_live.py train --last 2026-12-29
    uv run python scripts/retrain_live.py replay --last 2026-12-29
    uv run python scripts/retrain_live.py report
"""
import argparse
import gc
import json
import logging
import shutil
import time
from datetime import date
from pathlib import Path

MARKS_S, HOLD_S = (1, 3, 5, 10), 5
E, RAW, ROOT = Path("data/events"), Path("data/raw"), Path("data/live_retrain")
SETS = {"base": (Path("data/orders_q5"), False), "live": (Path("data/orders_live"), True)}
TRAIN, VAL_FIRST = ("2026-09-24", "2026-12-05"), "2026-12-17"
#: Data and order delay of the replays, ms: as measured, then two slower loops to see what speed is worth.
DELAYS = ((1, 2), (5, 5), (30, 30))
#: Round trip each model is told, by the round trip replayed: one inside the range its labels were drawn from.
TOLD = {"base": {3: 10, 10: 10, 60: 60}, "live": {3: 3, 10: 10, 60: 20}}
CAP = 200          # entry orders a market, the live engine's stop
BANDS = (None, (30, 970), (100, 900))
PLACE = (0.0, 0.5, 2.0)


def policies(kind: str, wide: bool = True, caps: tuple[int, ...] = (CAP,)) -> list:
    """The ladder entering on each sale mark, leaving at the forecast peak of the 1 s mark, under the live order cap:
    over price bands, gains needed to send an order, and for the exit mark a margin on the value. With `wide`, also the
    policy of the findings (no cap, anywhere) and always quoting."""
    from chud_predictor.orders import mark_names
    from chud_predictor.strategy import Policy

    names = mark_names(MARKS_S, HOLD_S, SETS[kind][1])
    out = [Policy("always", marks=names), Policy("ladder", 0, names.index("out5"), fill=2, exit="peak", exit_horizon=0, marks=names)] if wide else []
    for mark, margins in (("out5", (0.0,)), ("exit5", (0.0, 3.0))):
        if mark not in names:
            continue
        for band in BANDS:
            for place in PLACE:
                for t in margins:
                    out += [Policy("ladder", t, names.index(mark), fill=2, exit="peak", exit_horizon=0, marks=names, place=place, band=band, max_orders=c) for c in caps]
    return out


def days(first: str, last: str, labels: Path | None = None) -> list[date]:
    from chud_predictor.train import day_range

    return [d for d in day_range(first, last) if (E / f"date={d}/meta.json").exists() and json.loads((E / f"date={d}/meta.json").read_text())["windows"]
            and (labels is None or (labels / f"date={d}.npz").exists())]


def label(a: argparse.Namespace) -> None:
    from chud_predictor.orders import build_day

    for kind in a.sets:
        folder, live = SETS[kind]
        for d in reversed(days(TRAIN[0], TRAIN[1]) + days(VAL_FIRST, a.last)):
            if not (folder / f"date={d}.npz").exists():
                t = time.time()
                n = build_day(RAW, E, folder, d, jobs=22, marks_s=MARKS_S, hold_s=HOLD_S, live=live)
                print(f"label {kind} {d} {n} markets {time.time() - t:.0f} s", flush=True)


def train(a: argparse.Namespace) -> None:
    import torch

    from chud_predictor.orders import OrderConfig
    from chud_predictor.orders import train as fit

    for seed in a.seeds:
        for kind in a.sets:
            R = ROOT / f"{kind}_s{seed}"  # noqa: N806
            hist = R / "history.json"
            if hist.exists() and json.loads(hist.read_text())[-1]["step"] >= a.steps:
                continue
            folder, live = SETS[kind]
            cfg = OrderConfig(arch="transformer", steps=a.steps, decay_steps=a.decay_steps, eval_every=250, seed=seed, train=TRAIN, val=(VAL_FIRST, a.last),
                              marks_s=MARKS_S, hold_s=HOLD_S, width=384, layers=6, heads=8, head_width=512, accum=2, host=("spot", "perp"), exit=live)
            fit(E, folder, R, cfg)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"trained {R.name}", flush=True)


def replay(a: argparse.Namespace) -> None:
    import polars as pl
    import torch

    from chud_predictor.backtest import Scenario, run
    from chud_predictor.orders import load_orders, write_values
    from chud_predictor.store import Store

    delays = DELAYS if a.all_delays else DELAYS[:1]
    # The largest position is ten orders, as in the findings' size study.
    scenarios = [Scenario(d, o, q, size=n, max_pos=10 * n, max_hold_s=HOLD_S) for d, o in delays for q in a.queues for n in a.sizes]
    for seed in a.seeds:
        for kind in a.sets:
            R = ROOT / f"{kind}_s{seed}"  # noqa: N806
            out = R / a.out
            out.mkdir(parents=True, exist_ok=True)
            pols = [p for p in policies(kind, caps=tuple(a.caps)) if a.only is None or p.label in a.only]
            told = {d + o: TOLD[kind][d + o] for d, o in delays}
            m = load_orders(R / a.weights)
            for d in days(VAL_FIRST, a.last):
                path = out / f"{d}.parquet"
                if path.exists():
                    continue
                t, V = time.time(), R / "values"  # noqa: N806
                shutil.rmtree(V, ignore_errors=True)
                write_values(m, Store(E, [d], extras=m.cfg.extras), V, tuple(sorted(set(told.values()))))
                for rt, as_told in told.items():
                    if rt != as_told:
                        (V / f"{rt:g}").symlink_to(f"{as_told:g}")
                run(RAW, d, d, pols, scenarios, jobs=24, values=V).write_parquet(path)
                shutil.rmtree(V)
                print(f"{R.name} {d} replayed in {time.time() - t:.0f} s", flush=True)
            del m
            gc.collect()
            torch.cuda.empty_cache()
    print("FINISHED", pl.__version__, flush=True)


def report(a: argparse.Namespace) -> None:
    import polars as pl

    from chud_predictor.backtest import summarise

    rows = []
    for R in sorted(ROOT.glob("*_s*")):  # noqa: N806
        files = sorted((R / a.out).glob("*.parquet"))
        if files:
            kind, seed = R.name.rsplit("_s", 1)
            rows.append(summarise(pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")).with_columns(pl.lit(kind).alias("set"), pl.lit(int(seed)).alias("seed")))
    df = pl.concat(rows, how="diagonal_relaxed")
    df.write_parquet(ROOT / f"{a.out}.parquet")
    key = ["set", "queue", "data_ms", "order_ms", "policy"]
    mean = (df.group_by(key).agg(pl.col("settle_usd").mean().alias("usd"), pl.col("settle_usd").min().alias("usd_min"), pl.col("settle_lo").mean().alias("lo"), pl.col("settle_hi").mean().alias("hi"),
                                pl.col("mark10_usd").mean().alias("mark10"), pl.col("settle_c").mean().alias("c_per"), pl.col("contracts").mean(), pl.col("entries").mean(), pl.col("per_fill").mean(),
                                (100 * pl.col("wanted").mean()).alias("wanted_pct"), pl.col("taker").mean(), pl.col("day_usd").mean(), pl.col("day_sd").mean(), pl.col("markets").first(), pl.len().alias("seeds"))
            .sort("queue", "data_ms", "usd", descending=[False, False, True]))
    mean.write_parquet(ROOT / f"{a.out}_mean.parquet")
    with pl.Config(tbl_rows=200, tbl_cols=30, tbl_width_chars=320, float_precision=3, fmt_str_lengths=70):
        print(mean)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["label", "train", "replay", "report"])
    ap.add_argument("--last", default="2026-12-29", help="last validation day")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--decay-steps", type=int, default=16000)
    ap.add_argument("--queues", nargs="+", default=["matched"])
    ap.add_argument("--all-delays", action="store_true", help="replay 5/5 and 30/30 ms as well as 1/2 ms")
    ap.add_argument("--sizes", nargs="+", type=float, default=[10], help="contracts an order")
    ap.add_argument("--caps", nargs="+", type=int, default=[CAP], help="entry orders a market, 0 for no limit")
    ap.add_argument("--only", nargs="+", help="policy labels to replay, all if left out")
    ap.add_argument("--out", default="val", help="folder of a run the replays go to")
    ap.add_argument("--weights", default="best.pt")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    {"label": label, "train": train, "replay": replay, "report": report}[a.step](a)


if __name__ == "__main__":
    main()
