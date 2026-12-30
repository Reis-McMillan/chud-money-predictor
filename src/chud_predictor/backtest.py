"""Run policies over many markets and delays, and summarise them with day-level intervals."""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .dataset import index_features
from .metrics import bootstrap_ratio
from .model import QuantileDiT
from .orders import GRID
from .store import Store, tick
from .strategy import MARKOUTS_S, Policy, exit_prices, plan_exits, plan_sizes, pull, quotes, score
from .windows import iter_hours, load_hour

log = logging.getLogger(__name__)

#: Future steps kept from each forecast, as indices into the model's steps.
HORIZON_STEPS = (3, 7, 15, 31)


@dataclass(frozen=True)
class Scenario:
    data_delay_ms: float
    order_delay_ms: float
    queue: str = "pessimistic"
    size: float = 10
    max_pos: float = 100
    #: contracts held this long are sold at market; 0 for no limit
    max_hold_s: float = 0.0


@torch.no_grad()
def write_forecasts(model: QuantileDiT, store: Store, out: Path, batch: int = 8192) -> int:
    """Expected mid change in $0.001 at `HORIZON_STEPS`, for every event with a full context, one file
    per market. Returns how many markets were written."""
    out.mkdir(parents=True, exist_ok=True)
    net, n = torch.compile(model.forecast, dynamic=False), 0
    for w in store.windows:
        path = out / f"{w['ticker']}.npy"
        if path.exists():
            continue
        first = w["start"] + model.cfg.context - 1
        f = np.full((w["n"], len(HORIZON_STEPS)), np.nan, np.float32)
        if first < w["stop"]:
            i = torch.arange(first, w["stop"], device=store.device)
            parts = []
            for k in i.split(batch):
                pad = torch.cat([k, k[-1:].expand(batch - k.numel())])          # one compiled shape
                with torch.autocast("cuda", torch.bfloat16):
                    q, _ = net(*store.inputs(pad, model.cfg))
                parts.append((q[:, list(HORIZON_STEPS)].mean(-1) * tick(store.mid(pad))[:, None])[: k.numel()])
            f[model.cfg.context - 1:] = torch.cat(parts).cpu().numpy()
        np.save(path, f)
        n += 1
    return n


def left_over(f: dict) -> float:
    """Contracts still held, net, when quoting stops."""
    return abs(float(np.where(f["side"] == 0, f["size"], -f["size"]).sum())) / 100


def _hour(raw: Path, hour: datetime, forecasts: Path | None, values: Path | None, policies: list[Policy], scenarios: list[Scenario]) -> list[dict]:
    rows = []
    for w in load_hour(raw, hour):
        if w.problem:
            rows.append({"ticker": w.ticker, "day": w.day, "problem": w.problem})
            continue
        e = w.events(1)
        fc = None
        if forecasts is not None:
            p = forecasts / f"{w.ticker}.npy"
            if not p.exists():
                rows.append({"ticker": w.ticker, "day": w.day, "problem": "no forecast"})
                continue
            fc = np.load(p)
        ret = index_features(w, e["ts"])[:, 1].astype(np.float64)
        vals: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        plans: dict[float, dict[str, np.ndarray]] = {}
        peaks: dict[tuple, np.ndarray] = {}
        if values is not None:
            for rt in {s.data_delay_ms + s.order_delay_ms for s in scenarios}:
                p = values / f"{rt:g}" / f"{w.ticker}.npz"
                if p.exists():
                    z = np.load(p)
                    if "size" in z:                                                                    # a sized model's plan
                        plans[rt] = {k: z[k] for k in z.files}
                    else:
                        vals[rt] = z["value"].astype(np.float32) * 10, z["fill"].astype(np.float32)       # cents -> $0.001
        for pol, s in ((p, s) for p in policies for s in scenarios):
            if pol.kind == "sized":
                if (rt := s.data_delay_ms + s.order_delay_ms) not in plans:
                    rows.append({"ticker": w.ticker, "day": w.day, "problem": "no plan"})
                    continue
                exits, buckets = plan_exits(pol, e, plans[rt])
                f = w.simulate_ladder(plan_sizes(pol, plans[rt]), exits=exits, buckets=buckets, data_delay_ms=s.data_delay_ms, order_delay_ms=s.order_delay_ms,
                                      max_pos=pol.max_pos or s.max_pos, queue=s.queue, max_hold_s=s.max_hold_s)
                rows.append({"ticker": w.ticker, "day": w.day, "problem": None, "policy": pol.label, "data_ms": s.data_delay_ms, "order_ms": s.order_delay_ms,
                             "queue": s.queue, "hold_s": s.max_hold_s, "size": float(pol.cap), "left": left_over(f), **score(w, e, f)})
                continue
            if pol.kind not in ("value", "ladder"):
                kw, q = {}, quotes(pol, e, fc, ret)
            elif (rt := s.data_delay_ms + s.order_delay_ms) in vals:
                value, p_fill = vals[rt]
                now_v, now_f = value[:, :, len(GRID):, pol.horizon], p_fill[:, :, len(GRID):, pol.fill]     # sent now, 0..3 ticks back
                if pol.kind == "value":
                    v = value[:, :, : len(GRID) + 1, pol.horizon]
                    kw, q = {"values": v, "grid": np.array(GRID), "keep": pol.threshold, "place": pol.threshold + pol.hysteresis}, quotes(pol, e, v)
                else:
                    kw, q = {}, exit_prices(e, now_f, now_v, -pol.threshold, place=pol.place, band=pol.band)
                if pol.exit == "best":
                    kw["exits"] = np.full(q.shape, -1)
                elif pol.exit == "peak":
                    # The same for every policy that leaves the same way, and slow: worked out once a market.
                    xk = (rt, pol.horizon if pol.exit_horizon is None else pol.exit_horizon, pol.fill, pol.eager)
                    if xk not in peaks:
                        peaks[xk] = exit_prices(e, now_f, value[:, :, len(GRID):, xk[1]], pol.eager)
                    kw["exits"] = peaks[xk]
            else:
                rows.append({"ticker": w.ticker, "day": w.day, "problem": "no values"})
                continue
            if pol.pull:
                q = pull(e, w.trades, q, *pol.pull)
            f = w.simulate(q, **kw, data_delay_ms=s.data_delay_ms, order_delay_ms=s.order_delay_ms, size=s.size, max_pos=s.max_pos, queue=s.queue, max_hold_s=s.max_hold_s, max_orders=pol.max_orders)
            rows.append({"ticker": w.ticker, "day": w.day, "problem": None, "policy": pol.label, "data_ms": s.data_delay_ms, "order_ms": s.order_delay_ms,
                         "queue": s.queue, "hold_s": s.max_hold_s, "size": s.size, "left": left_over(f), "events": int(e["ts"].size),
                         "wanted": int((q != 0).any(1).sum()) if pol.kind == "ladder" else int(e["ts"].size), **score(w, e, f)})
    return rows


def run(raw: Path, start: date, end: date, policies: list[Policy], scenarios: list[Scenario], forecasts: Path | None = None, jobs: int = 12, values: Path | None = None) -> pl.DataFrame:
    hours = list(iter_hours(raw, start, end))
    n = len(hours)
    # Not fork: Polars holds locks in threads a forked child would not have.
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
        rows = [r for part in ex.map(_hour, [raw] * n, hours, [forecasts] * n, [values] * n, [policies] * n, [scenarios] * n) for r in part]
    df = pl.DataFrame(rows, infer_schema_length=None)
    bad = df.filter(pl.col("problem").is_not_null())
    if bad.height:
        log.info("markets left out: %s", dict(bad["problem"].value_counts().iter_rows()))
    return df.filter(pl.col("problem").is_null()).drop("problem")


def summarise(df: pl.DataFrame) -> pl.DataFrame:
    """Per policy and scenario: dollars per market with 95% day-block intervals, and cents per contract."""
    key = ["queue", "data_ms", "order_ms", *(c for c in ("hold_s", "size") if c in df.columns), "policy"]
    money = ["settle", *(f"mark{s}" for s in MARKOUTS_S)]
    more = [c for c in ("level0", "level1", "level2", "level3") if c in df.columns]
    seen = [c for c in ("entries", "events", "wanted") if c in df.columns]
    daily = df.group_by(*key, "day").agg(pl.len().alias("markets"), pl.col("contracts", "fills", "orders", "cancels", "left", "taker", "fees", *money, *more, *seen).sum(),
                                         pl.col("capital").max())
    rows = []
    for k, g in daily.group_by(key, maintain_order=True):
        m, c = g["markets"].to_numpy(), g["contracts"].to_numpy()
        row = dict(zip(key, k, strict=True)) | {"days": g.height, "markets": int(m.sum()), "contracts": c.sum() / m.sum(), "orders": g["orders"].sum() / m.sum(), "left": g["left"].sum() / m.sum(),
                                                 "taker": g["taker"].sum() / m.sum(), "fees": g["fees"].sum() / m.sum(),
                                                 # most ever paid for a position, and the spread of a day's profit
                                                 "capital": g["capital"].max(), "day_usd": g["settle"].mean(), "day_sd": g["settle"].std() if g.height > 1 else None}
        row |= {c: (g[c].fill_null(0).sum() / m.sum()) for c in more}
        if seen:
            # Entry orders a market and for each fill, and the share of book states at which an entry was wanted.
            row |= {"entries": g["entries"].sum() / m.sum(), "per_fill": g["entries"].sum() / max(g["fills"].sum(), 1), "wanted": g["wanted"].sum() / max(g["events"].sum(), 1)}
        for col in ("mark10", "settle"):
            v = g[col].to_numpy()
            lo, hi = bootstrap_ratio(v[:, None], m[:, None])
            row |= {f"{col}_usd": v.sum() / m.sum(), f"{col}_lo": float(lo[0]), f"{col}_hi": float(hi[0]), f"{col}_c": 100 * v.sum() / max(c.sum(), 1e-9)}
        rows.append(row)
    return pl.DataFrame(rows).sort(key)
