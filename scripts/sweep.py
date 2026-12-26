"""Search over the order model's size and holding limit ("out"), at a fixed number of training steps.

Every run trains the transformer for `--steps` steps on the cosine schedule of a `--decay-steps` run (so
training stops part way down it), keeps the checkpoint of best validation gain, writes its validation-week
values, replays them with the run's holding limit, and deletes the values (~30 GB a run). Finished runs are
skipped, so the script can be stopped and started again. Seeds go in the outer loop: after the first pass
every size and out has one result.

    uv run python scripts/sweep.py --dry-run
    uv run python scripts/sweep.py --sizes S M L --outs 2 3 5 7 --seeds 0 1
"""
import argparse
import gc
import json
import logging
import shutil
import time
from datetime import date
from pathlib import Path

#: encoder width, layers, heads, head width, and the parts the 4,096-row batch is split into to fit the GPU.
#: M is the model used so far (4.8M parameters); S 0.9M, L ~13M, XL 31.5M.
SIZES = {"S": (128, 2, 4, 256, 1), "M": (256, 4, 8, 384, 1), "L": (384, 6, 8, 512, 2), "XL": (512, 8, 8, 768, 4)}
#: holding limit in seconds -> mid marks (seconds after the fill) and the label folder. 1, 5 and 10 reuse the
#: labels already built; the others are labelled on first use (~38 GB each).
OUTS = {1: (0.1, 0.25, 0.5, 1), 2: (0.25, 0.5, 1, 2), 3: (0.5, 1, 2, 3), 5: (1, 3, 5, 10), 7: (1, 3, 5, 7), 10: (1, 3, 5, 10)}
FOLDER = {5: "orders_q5"}
TRAIN, VAL = ("2026-09-24", "2026-11-28"), ("2026-11-22", "2026-11-28")
E, RAW, ROOT = Path("data/events"), Path("data/raw"), Path("data/sweep")
LABEL_GB, VALUES_GB = 45, 40     # disk a new label set and one run's values need, with room to spare


def free_gb() -> float:
    return shutil.disk_usage("data").free / 1e9


def labels(h: int) -> Path:
    return Path("data") / FOLDER.get(h, f"orders_out{h}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", default=["S", "M", "L", "XL"], choices=list(SIZES))
    ap.add_argument("--outs", nargs="+", type=int, default=[2, 3, 5, 7], choices=list(OUTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--decay-steps", type=int, default=16000, help="cosine schedule length; equal to --steps for a full decay")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--queues", nargs="+", default=["matched", "pessimistic"])
    ap.add_argument("--dry-run", action="store_true", help="list the runs and the disk they need, and stop")
    a = ap.parse_args()

    runs = [(seed, h, size) for seed in a.seeds for h in a.outs for size in a.sizes]
    new = [h for h in a.outs if not labels(h).exists()]
    need = LABEL_GB * len(new) + VALUES_GB
    print(f"{len(runs)} runs ({len(a.sizes)} sizes x {len(a.outs)} outs x {len(a.seeds)} seeds), {a.steps} steps on a {a.decay_steps}-step schedule")
    print(f"labels to build: {[f'out{h}' for h in new] or 'none'}; disk needed ~{need} GB, free {free_gb():.0f} GB")
    if a.dry_run:
        for r in runs:
            print("  ", name(*r), "done" if (ROOT / name(*r) / "val.parquet").exists() else "")
        return
    if free_gb() < need:
        raise SystemExit(f"not enough disk: need ~{need} GB, {free_gb():.0f} GB free")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import polars as pl
    import torch

    from chud_predictor.backtest import Scenario, run, summarise
    from chud_predictor.orders import OrderConfig, build_day, load_orders, mark_names, train, write_values
    from chud_predictor.store import Store
    from chud_predictor.strategy import Policy
    from chud_predictor.train import day_range

    for h in new:
        for d in reversed(day_range(*TRAIN)):
            t = time.time()
            n = build_day(RAW, E, labels(h), d, jobs=20, marks_s=OUTS[h], hold_s=h)
            print(f"label out{h} {d} {n} markets {time.time() - t:.0f} s", flush=True)

    ROOT.mkdir(parents=True, exist_ok=True)
    for seed, h, size in runs:
        R = ROOT / name(seed, h, size)
        if (R / "val.parquet").exists():
            continue
        names = mark_names(OUTS[h], h)
        w, n, heads, hw, acc = SIZES[size]
        cfg = OrderConfig(arch="transformer", steps=a.steps, decay_steps=a.decay_steps, eval_every=a.eval_every, seed=seed,
                          marks_s=OUTS[h], hold_s=h, width=w, layers=n, heads=heads, head_width=hw, accum=acc)
        hist = R / "history.json"
        if not hist.exists() or json.loads(hist.read_text())[-1]["step"] < a.steps:
            train(E, labels(h), R, cfg)
        gc.collect()
        torch.cuda.empty_cache()
        m = load_orders(R / "best.pt")
        for d in day_range(*VAL):
            print(R.name, d, write_values(m, Store(E, [d], extras=m.cfg.extras), R / "values", (60,)), flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
        run(RAW, date.fromisoformat(VAL[0]), date.fromisoformat(VAL[1]), policies(Policy, names),
            [Scenario(30, 30, q, max_hold_s=h) for q in a.queues], jobs=24, values=R / "values").write_parquet(R / "val.parquet")
        shutil.rmtree(R / "values")
        b = max(json.loads(hist.read_text()), key=lambda r: r["gain"])
        print(R.name, "best step", b["step"], "gain", b["gain"], {k: v["r2"] for k, v in b["value"].items()}, flush=True)

    rows = []
    for seed, h, size in runs:
        R = ROOT / name(seed, h, size)
        if not (R / "val.parquet").exists():
            continue
        b = max(json.loads((R / "history.json").read_text()), key=lambda r: r["gain"])
        params = sum(v.numel() for v in torch.load(R / "best.pt", map_location="cpu", weights_only=True)["model"].values())
        s = summarise(pl.read_parquet(R / "val.parquet"))
        rows.append(s.with_columns(pl.lit(size).alias("size"), pl.lit(h).alias("out"), pl.lit(seed).alias("seed"), pl.lit(params / 1e6).alias("params_m"),
                                   pl.lit(b["step"]).alias("best_step"), pl.lit(b["value"][f"out{h:g}"]["r2"]).alias("r2_out")))
    df = pl.concat(rows, how="diagonal_relaxed")
    df.write_parquet(ROOT / "results.parquet")
    # Per size and out, the best policy by mean $ per market over seeds (matched queue).
    best = (df.filter(pl.col("queue") == "matched").group_by("size", "out", "policy")
            .agg(pl.col("settle_usd").mean().alias("usd"), pl.col("settle_usd").min().alias("usd_min"), pl.col("settle_c").mean().alias("c_per_contract"),
                 pl.col("contracts").mean(), pl.col("params_m").first(), pl.col("best_step").mean(), pl.col("r2_out").mean(), pl.len().alias("seeds"))
            .sort("usd", descending=True).group_by("size", "out", maintain_order=True).first().sort("usd", descending=True))
    with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=250, float_precision=3, fmt_str_lengths=50):
        print(best)
    print("FINISHED")


def name(seed: int, h: int, size: str) -> str:
    return f"{size}_out{h}_s{seed}"


def policies(Policy, names: tuple[str, ...]) -> list:  # noqa: ANN001, N803
    """The ladder at the sale mark, fills within 1 s or 3 s, sold at the forecast peak of the first or the 1 s mark,
    or at the best price; and always quoting, as a floor."""
    last, one = len(names) - 1, names.index("1s")
    P = [Policy("always", marks=names)]
    for fill in (2, 3):
        for x in ({"exit": "best"}, *({"exit": "peak", "exit_horizon": k} for k in sorted({0, one}))):
            P.append(Policy("ladder", 0, last, fill=fill, marks=names, **x))
    return P


if __name__ == "__main__":
    main()
