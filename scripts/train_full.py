"""Train the order model on every day there is, for release rather than research.

The model is the one the findings settled on: the L transformer on 10-contract orders, pessimistic queue, sold 5 s after
a fill (`data/orders_q5`, as `data/sweep/L_out5_*`). Days without labels are labelled first. No day is held out, so
nothing here measures the model: the last day is scored during training only to show that training behaves, the
step count is the one validation chose earlier (best step 2,750–3,000 of a 16k schedule), and the weights kept are
the last step's (`last.pt`), not the "best" by an in-sample score.

    uv run python scripts/train_full.py --first 2026-09-24 --last 2026-12-28
"""
import argparse
import json
import logging
import time
from pathlib import Path

MARKS_S, HOLD_S = (1, 3, 5, 10), 5
E, RAW, LABELS = Path("data/events"), Path("data/raw"), Path("data/orders_q5")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", default="2026-09-24")
    ap.add_argument("--last", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/full/L_out5"))
    ap.add_argument("--label-only", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--decay-steps", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from chud_predictor.orders import OrderConfig, build_day, train
    from chud_predictor.train import day_range

    days = [d for d in day_range(a.first, a.last) if (E / f"date={d}/meta.json").exists() and json.loads((E / f"date={d}/meta.json").read_text())["windows"]]
    for d in reversed(days):
        if not (LABELS / f"date={d}.npz").exists():
            t = time.time()
            n = build_day(RAW, E, LABELS, d, jobs=20, marks_s=MARKS_S, hold_s=HOLD_S)
            print(f"label {d} {n} markets {time.time() - t:.0f} s", flush=True)
    if a.label_only:
        return
    watch = str(days[-1])    # one day only: the cache for all days nearly fills the GPU
    cfg = OrderConfig(arch="transformer", steps=a.steps, decay_steps=a.decay_steps, eval_every=250, seed=a.seed, train=(a.first, a.last), val=(watch, a.last),
                      marks_s=MARKS_S, hold_s=HOLD_S, width=384, layers=6, heads=8, head_width=512, accum=2,
                      host=("spot", "perp"))    # all days do not fit on one 80 GB GPU
    train(E, LABELS, a.out, cfg)
    print("FINISHED")


if __name__ == "__main__":
    main()
