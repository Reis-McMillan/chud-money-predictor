"""Does the edge scale? A sized order model, replayed with larger orders and more prices a side.

Labels orders of 1 to 500 contracts (`orders.build_day(max_size=...)`, pessimistic queue, sold 5 s after each fill
into the bids as they stand), trains the transformer on them with size and stack as order features, writes what it
would rest after every event of the validation week (`orders.write_plans`), and replays that with a cap on a single
order from 10 to 500 contracts, at one price a side and at four. The net position may reach ten times the cap.

`--baseline` replays the model trained on 10-contract orders (`data/sweep/L_out5_s<seed>`) at the same sizes, one
order a side, for comparison: the model that does not know its size. Its values take about 30 GB a seed and are
deleted afterwards. Finished steps are skipped, so the script can be stopped and started again.

    uv run python scripts/sweep_size.py --dry-run
    uv run python scripts/sweep_size.py --seeds 0 1 --baseline
"""
import argparse
import gc
import json
import logging
import shutil
import time
from datetime import date
from pathlib import Path

#: encoder width, layers, heads, head width, and the parts the batch is split into (as scripts/sweep.py).
SIZES = {"S": (128, 2, 4, 256, 1), "M": (256, 4, 8, 384, 1), "L": (384, 6, 8, 512, 2)}
MARKS_S, HOLD_S = (1, 3, 5, 10), 5
#: Training stops a day short of the validation week, as for the models in data/sweep.
TRAIN, VAL = ("2026-09-24", "2026-11-20"), ("2026-11-22", "2026-11-28")
E, RAW, LABELS, ROOT, OLD = Path("data/events"), Path("data/raw"), Path("data/orders_sz5"), Path("data/sized"), Path("data/sweep")
CAPS, LEVELS = (10, 25, 50, 100, 250, 500), (1, 4)
POS = 10                         # net position limit, in orders of the cap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="L", choices=list(SIZES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--decay-steps", type=int, default=16000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--queues", nargs="+", default=["matched", "pessimistic"])
    ap.add_argument("--train", nargs=2, default=TRAIN, metavar=("FIRST", "LAST"))
    ap.add_argument("--val", nargs=2, default=VAL, metavar=("FIRST", "LAST"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--baseline", action="store_true", help="also replay the 10-contract model at every size")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import polars as pl
    import torch

    from chud_predictor.backtest import Scenario, run, summarise
    from chud_predictor.orders import MAX_SIZE, OrderConfig, build_day, load_orders, mark_names, train, write_plans, write_values
    from chud_predictor.store import Store
    from chud_predictor.strategy import Policy
    from chud_predictor.train import day_range

    names = mark_names(MARKS_S, HOLD_S)
    days, vdays = day_range(*a.train), day_range(*a.val)
    if set(days) & set(vdays):
        raise SystemExit("the training days include validation days")
    todo = [d for d in sorted(set(days) | set(vdays)) if not (LABELS / f"date={d}.npz").exists()]
    free = shutil.disk_usage("data").free / 1e9
    print(f"{len(todo)} days to label into {LABELS}; seeds {a.seeds}; model {a.model}; {free:.0f} GB free")
    if a.dry_run:
        return
    for d in reversed(todo):
        t = time.time()
        n = build_day(RAW, E, LABELS, d, jobs=20, marks_s=MARKS_S, hold_s=HOLD_S, max_size=MAX_SIZE)
        print(f"label {d} {n} markets {time.time() - t:.0f} s", flush=True)

    first, last = (date.fromisoformat(x) for x in a.val)
    one = names.index("1s")
    w, n, heads, hw, acc = SIZES[a.model]
    a.root.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        R = a.root / f"{a.model}_s{seed}"  # noqa: N806
        if not (R / "val.parquet").exists():
            cfg = OrderConfig(arch="transformer", steps=a.steps, decay_steps=a.decay_steps, eval_every=a.eval_every, seed=seed, train=tuple(a.train), val=tuple(a.val),
                              marks_s=MARKS_S, hold_s=HOLD_S, width=w, layers=n, heads=heads, head_width=hw, accum=acc, sized=True)
            hist = R / "history.json"
            if not hist.exists() or json.loads(hist.read_text())[-1]["step"] < a.steps:
                train(E, LABELS, R, cfg)
            gc.collect()
            torch.cuda.empty_cache()
            m = load_orders(R / "best.pt")
            for d in vdays:
                print(R.name, d, write_plans(m, Store(E, [d], extras=m.cfg.extras), R / "plans", 60, fill=2, mark=len(names) - 1, exit_mark=one), flush=True)
            del m
            gc.collect()
            torch.cuda.empty_cache()
            pols = [Policy("sized", cap=c, levels=lv, exit=x, max_pos=POS * c, marks=names) for c in CAPS for lv in LEVELS for x in ("peak", "best")]
            run(RAW, first, last, pols, [Scenario(30, 30, q, max_hold_s=HOLD_S) for q in a.queues], jobs=a.jobs, values=R / "plans").write_parquet(R / "val.parquet")
            b = max(json.loads(hist.read_text()), key=lambda r: r["gain"])
            print(R.name, "best step", b["step"], "gain", b["gain"], json.dumps(b["value"][names[-1]]), flush=True)
        B = a.root / f"base_s{seed}.parquet"  # noqa: N806
        if a.baseline and not B.exists() and (OLD / f"L_out5_s{seed}" / "best.pt").exists():
            V = a.root / f"base_s{seed}_values"  # noqa: N806
            m = load_orders(OLD / f"L_out5_s{seed}" / "best.pt")
            for d in vdays:
                print("baseline", seed, d, write_values(m, Store(E, [d], extras=m.cfg.extras), V, (60,)), flush=True)
            del m
            gc.collect()
            torch.cuda.empty_cache()
            pols = [Policy("ladder", 0, len(names) - 1, fill=2, marks=names, **x) for x in ({"exit": "best"}, {"exit": "peak", "exit_horizon": one})]
            run(RAW, first, last, pols, [Scenario(30, 30, q, c, POS * c, max_hold_s=HOLD_S) for q in a.queues for c in CAPS], jobs=a.jobs, values=V).write_parquet(B)
            shutil.rmtree(V)

    rows = []
    for seed in a.seeds:
        for f, model in ((a.root / f"{a.model}_s{seed}" / "val.parquet", "sized"), (a.root / f"base_s{seed}.parquet", "10-lot")):
            if f.exists():
                rows.append(summarise(pl.read_parquet(f)).with_columns(pl.lit(model).alias("model"), pl.lit(seed).alias("seed")))
    if not rows:
        return
    df = pl.concat(rows, how="diagonal_relaxed")
    df.write_parquet(a.root / "results.parquet")
    show = (df.filter(pl.col("queue") == a.queues[0]).group_by("model", "size", "policy", maintain_order=True)
            .agg(pl.col("settle_usd").mean().alias("usd"), pl.col("settle_usd").min().alias("usd_min"), pl.col("settle_c").mean().alias("c_per_contract"),
                 pl.col("contracts").mean(), pl.col("day_usd").mean(), pl.col("day_sd").mean(), pl.col("capital").max(), pl.col("taker").mean(), pl.len().alias("seeds"))
            .sort("model", "size", "policy"))
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, float_precision=3, fmt_str_lengths=60):
        print(show)
    print("FINISHED")


if __name__ == "__main__":
    main()
