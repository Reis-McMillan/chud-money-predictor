"""The fill-aware model: what is an order at the best price worth, given its place in the queue?

The forecaster is right on average and wrong when it counts: a fill is itself news about where the price
is going. So this model is trained on orders, not prices. For sampled touch events the replay engine works
out what would have happened to eight orders we never placed, counting only fills after the decision takes
effect: for each side one sent now and one already resting with a random share of its level ahead of it,
both at the best price and one to three ticks behind it.
Fills follow the pessimistic queue: cancels come from behind us, so we move up only as the level trades.
The model predicts the share of the order filled within each of `FILL_MS`, and the value of a fill as a
curve over time: the mid `MARKS_S` seconds after it less the price paid, and last what selling it into the
book `HOLD_S` later would bring after the taker fee, the worst case of a strategy that holds no longer.

Sized labels (`max_size`) add what scaling needs. Every order has a size of its own, up to `MAX_SIZE` contracts, and
may stand behind a `stack` of our own contracts at better prices. A fill that comes in pieces is valued piece by
piece, and the sale walks down the bids, behind the stack, rather than taking the best bid for all of it
(`rust/src/orders.rs`). A sized model reads size and stack as order features, and `write_plans` uses it to pick a
size for the best price and each of the prices behind it, for `Window.simulate_ladder`.
"""

from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model import CausalDown, ModelConfig, QuantileDiT
from .store import Store, tick
from .train import day_range, load
from .windows import US, iter_hours, load_hour

log = logging.getLogger(__name__)

FILL_MS = (100, 300, 1000, 3000, 10_000)
#: Seconds after a fill at which it is marked to the mid.
MARKS_S = (1, 3, 5, 10)
HOLD_S = 5
#: The last mark: sold at the bid `HOLD_S` (plus a 50 ms order delay) after the fill, less the taker fee.
def mark_names(marks_s: tuple[float, ...] = MARKS_S, hold_s: float = HOLD_S, exit: bool = False) -> tuple[str, ...]:
    """Names of the value outputs: the mid marks, then the sale `hold_s` after the fill, then (`exit`) the resting exit
    with the sale for what it leaves."""
    return (*(f"{s:g}s" for s in marks_s), f"out{hold_s:g}", *((f"exit{hold_s:g}",) if exit else ()))


MARKS = mark_names()
OUT_DELAY_US = 50_000
QUEUE = "pessimistic"
SELECT_ON = MARKS[-1]                   # checkpoints are kept by the gain at the last mark, the sale
#: Shares of the level ahead at which forecasts are written; an order sent now is one more column.
GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
DELAY_MS = (10, 110)          # round trip, uniform
#: Labels for the loop as measured live (`docs/live-2026-12-29.md`): a round trip of a few milliseconds, the forced sale
#: landing 5 ms after it is due, and the value of leaving through a resting exit as one more mark.
LIVE_DELAY_MS = (1, 20)
LIVE_OUT_DELAY_US = 5_000
#: A stretch of a cut market is labelled up to this long before it ends: the last fill horizon, then the last mark.
LABEL_TAIL_S = 25
CLIP = 500.0                  # $0.001; larger moves are outages
#: Per sampled event, yes and no of each: sent now, resting; then the same behind the best price.
SIDES = (0, 1) * 4
M = len(SIDES)
OFFSETS = (1, 2, 3)           # ticks behind the best price at which forecasts are written
ORDER_FEATURES = 12
#: Largest order a sized label set holds, in contracts; sizes are drawn log-uniformly from 1.
MAX_SIZE = 500
SIZED_FEATURES = ORDER_FEATURES + 4
#: Sizes `write_plans` chooses among at each price, and the caps on them it writes a plan for.
SIZES = (10, 25, 50, 100, 250, 500)
#: Position sizes for which `write_plans` writes what an exit order is worth.
EXIT_SIZES = (10, 100, 500)
LEVELS = 1 + len(OFFSETS)
SIZE_BUCKETS = ((0, 10), (10, 50), (50, 150), (150, MAX_SIZE))


# -- labels ------------------------------------------------------------------------------------------

def _hour(raw: Path, hour, every: int, marks_s: tuple[float, ...] = MARKS_S, hold_s: float = HOLD_S, max_size: int = 0, live: bool = False) -> dict[str, dict[str, np.ndarray]]:  # noqa: ANN001
    out = {}
    for w in load_hour(raw, hour):
        if w.problem:
            continue
        e = w.events(1)
        rng = np.random.default_rng(w.open_us // US)
        lo, hi = w.bounds(30, 60, LABEL_TAIL_S)
        ok = np.flatnonzero((e["ts"] >= lo) & (e["ts"] < hi))
        if ok.size < every:
            continue
        ok = np.sort(rng.choice(ok, ok.size // every, replace=False))
        n = ok.size
        side = np.tile(np.array(SIDES, np.uint8), (n, 1))
        share = np.where(np.arange(M) % 4 < 2, -1.0, rng.random((n, M)) ** 1.5).astype(np.float32)
        delay = np.repeat(rng.integers(*(x * 1000 for x in (LIVE_DELAY_MS if live else DELAY_MS)), (n, 1)), M, 1)
        offset = np.where(np.arange(M) < 4, 0, rng.integers(1, 1 + max(OFFSETS), (n, M))).astype(np.int8)
        m2 = e["bid"][ok] + e["ask"][ok]
        tk = np.where((m2 < 200) | (m2 > 1800), 1, 10)[:, None]
        best = np.where(side == 0, e["bid"][ok][:, None], 1000 - e["ask"][ok][:, None])
        price = best - offset * tk
        real = price > 0
        args = (np.repeat(ok, M), side.ravel(), share.ravel(), delay.ravel(), np.array(FILL_MS) * 1000)
        if live:
            # Ten contracts, valued in the replay: sold into the bids as they stand, and left through a resting exit.
            r = w.order_labels(*args, price=np.where(real, price, 0).ravel(), queue=QUEUE, size=10, stack=np.zeros(n * M), marks_us=np.round(np.array(marks_s) * US),
                               sale_us=round(hold_s * US) + LIVE_OUT_DELAY_US, clip=CLIP, exit=True)
            out[w.ticker] = {
                "row": ok, "share": share.astype(np.float16), "offset": offset, "delay": delay[:, 0].astype(np.int32), "ok": (r["status"] == 0).reshape(n, M) & real,
                "fill": np.round(r["filled"].reshape(n, M, -1) / 1000 * 255).astype(np.uint8), "mark": r["value"].reshape(n, M, -1).astype(np.float16),
            }
            continue
        if not max_size:
            r = w.order_labels(*args, price=np.where(real, price, 0).ravel(), queue=QUEUE)
            out[w.ticker] = {
                "row": ok, "share": share, "offset": offset, "delay": delay[:, 0].astype(np.int32), "ok": (r["status"] == 0).reshape(n, M) & real,
                "fill": (r["filled"].reshape(n, M, -1) / 1000).astype(np.float32), "mark": marks(w, e, r["first"], side.ravel(), price.ravel(), marks_s, hold_s).reshape(n, M, -1),
            }
            continue
        size = np.exp(rng.uniform(0, np.log(max_size), (n, M))).round()
        # Behind the best price, half the orders stand behind contracts of ours at the better prices.
        stack = np.where((offset == 0) | (rng.random((n, M)) < 0.5), 0.0, np.exp(rng.uniform(0, np.log(len(OFFSETS) * max_size), (n, M))).round())
        r = w.order_labels(*args, price=np.where(real, price, 0).ravel(), queue=QUEUE, size=size.ravel(), stack=stack.ravel(),
                           marks_us=np.round(np.array(marks_s) * US), sale_us=round(hold_s * US) + OUT_DELAY_US, clip=CLIP)
        out[w.ticker] = {
            "row": ok, "share": share, "offset": offset, "delay": delay[:, 0].astype(np.int32), "ok": (r["status"] == 0).reshape(n, M) & real,
            "fill": (r["filled"].reshape(n, M, -1) / (100 * size[..., None])).astype(np.float32), "mark": r["value"].reshape(n, M, -1),
            "size": size.astype(np.int16), "stack": stack.astype(np.int16),
        }
    return out


def marks(w, e: dict[str, np.ndarray], first: np.ndarray, side: np.ndarray, price: np.ndarray,  # noqa: ANN001
          marks_s: tuple[float, ...] = MARKS_S, hold_s: float = HOLD_S) -> np.ndarray:
    """(n, len(marks_s) + 1) value of a fill at engine time `first` ($0.001 per contract, 0 where there is none): the mid
    `marks_s` later less the price, then the bid of our side `hold_s` later less the price and the taker fee.
    After the close the payout stands in for the mid and the bid."""
    mid = (e["bid"] + e["ask"]) / 2
    yes = side == 0
    pay = np.where(yes, 1000.0 * w.yes_won, 1000.0 * (not w.yes_won)) - price
    out = np.zeros((first.size, len(marks_s) + 1), np.float32)
    hit = first >= 0
    f, y, px, py = first[hit], yes[hit], price[hit], pay[hit]
    for k, s in enumerate(marks_s):
        at = f + round(s * US)
        later = mid[np.searchsorted(e["ts"], at, side="right") - 1]
        out[hit, k] = np.where(at >= w.close_us, py, np.clip(np.where(y, later - px, 1000 - px - later), -CLIP, CLIP))
    at = f + round(hold_s * US) + OUT_DELAY_US
    j = np.searchsorted(e["ts"], at, side="right") - 1
    bid = np.where(y, e["bid"][j], 1000 - e["ask"][j]).astype(np.float64)
    fee = 70 * (bid / 1000) * (1 - bid / 1000)
    out[hit, -1] = np.where(at >= w.close_us, py, np.clip(bid - px - fee, -CLIP, CLIP))
    return out


def build_day(raw: Path, events: Path, out: Path, day: date, every: int = 5, jobs: int = 12, marks_s: tuple[float, ...] = MARKS_S, hold_s: float = HOLD_S,
              max_size: int = 0, live: bool = False) -> int:
    """Label one day. `row` counts from the day's first cached event. Returns how many markets have labels.
    `max_size` > 0 writes sized labels: orders of 1 to `max_size` contracts, with `size` and `stack`.
    `live` writes labels for the measured loop (`LIVE_DELAY_MS`), with the exit mark, stored as training reads them."""
    path = out / f"date={day}.npz"
    if path.exists():
        return len(np.load(path)["markets"])
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
        got = {k: v for part in ex.map(partial(_hour, raw, every=every, marks_s=marks_s, hold_s=hold_s, max_size=max_size, live=live), iter_hours(raw, day, day)) for k, v in part.items()}
    meta = json.loads((events / f"date={day}" / "meta.json").read_text())
    at, parts, names = 0, [], []
    for w in meta["windows"]:
        if w["ticker"] in got:
            d = got[w["ticker"]]
            if d["row"].size and d["row"].max() >= w["n"]:
                raise ValueError(f"{w['ticker']}: labels for event {d['row'].max()}, {w['n']} cached; extend or rebuild {day}")
            parts.append({**d, "row": d["row"] + at})
            names.append(w["ticker"])
        at += w["n"]
    if parts:
        out.mkdir(parents=True, exist_ok=True)
        np.savez(path, markets=np.array(names), marks=np.array(mark_names(marks_s, hold_s, live)), **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    return len(parts)


class Orders:
    """Labelled orders over a `Store` of the same days. They stay in main memory; the GPU is full of events."""

    def __init__(self, store: Store, root: Path, days: list[date], context: int, names: tuple[str, ...] = MARKS):
        cols: dict[str, list[Tensor]] = {}
        self.days = []
        starts: dict[str, int] = {}
        for w in store.windows:
            starts.setdefault(w["day"], w["start"])
        for d in days:
            path = root / f"date={d}.npz"
            if not path.exists() or str(d) not in starts:
                continue
            self.days.append(d)
            z = np.load(path)
            got = tuple(z["marks"].tolist()) if "marks" in z else MARKS       # files from before `marks` was saved
            if got != tuple(names):
                raise ValueError(f"{path} has marks {got}, not {tuple(names)}")
            for k in ("row", "share", "offset", "delay", "ok", "fill", "mark", *(k for k in ("size", "stack") if k in z)):
                v = z[k] + starts[str(d)] if k == "row" else z[k]
                # Compact, so months of labels fit next to the events: see `batch` for the way back.
                v = v if v.dtype == np.uint8 else np.round(v * 255).astype(np.uint8) if k == "fill" else v.astype(np.float16) if k in ("share", "mark") else v
                cols.setdefault(k, []).append(torch.from_numpy(v))
        c = {k: torch.cat(v) for k, v in cols.items()}
        first = torch.zeros(store.n, dtype=torch.bool)
        for w in store.windows:
            first[w["start"]: w["start"] + context - 1] = True          # no full context yet
        keep = ~first[c["row"]]
        self.c = {k: v[keep] for k, v in c.items()}
        self.n = int(self.c["row"].numel())
        self.sized = "size" in self.c


# -- model -------------------------------------------------------------------------------------------

def order_features(store: Store, row: Tensor, side: Tensor, share: Tensor, offset: Tensor, delay_ms: Tensor, size: Tensor | None = None, stack: Tensor | None = None) -> Tensor:
    """(B, M, ORDER_FEATURES) for M orders per row; `side`, `share`, `offset` (B, M), `delay_ms` (B,). With `size` and `stack`
    (B, M, contracts), four more (`SIZED_FEATURES`): the size, its share of the level it joins, the order and the stack against
    the three best bids they would be sold into, and the stack."""
    c = store.cols
    bid, ask = c["bid"][row].float(), c["ask"][row].float()
    tk = tick((bid + ask) / 2)
    best = torch.where(side == 0, bid[:, None], 1000 - ask[:, None])
    price = best - offset * tk[:, None]
    lp, ls = store.levels(row)                                                 # (B, 2, depth)
    depth = torch.expm1(ls)                                                    # contracts
    pick = side[..., None].expand(-1, -1, lp.shape[-1])
    mine = depth.gather(1, pick)                                                # our side's levels, (B, M, depth)
    own = (mine * (lp.gather(1, pick) == price[..., None])).sum(-1)            # at our price, 0 if empty
    front, other = depth[:, :, 0].gather(1, side), depth[:, :, 0].gather(1, 1 - side)
    new = (share < 0).float()
    sh = torch.where(share < 0, 1.0, share)
    wide = ((ask - bid) / tk)[:, None].expand_as(sh)
    f = [
        side.float(), new, sh, torch.log1p(sh * own) / 5, torch.log1p(own) / 5, torch.log1p(other) / 5, front / (front + other + 1e-6), offset.float(),
        (delay_ms[:, None] / 100).expand_as(sh), torch.log1p(wide), (tk == 1).float()[:, None].expand_as(sh), price / 1000,
    ]
    if size is not None:
        n, behind = size.float(), torch.zeros_like(sh) if stack is None else stack.float()
        f += [torch.log1p(n) / 5, n / (n + own + 1e-6), (n + behind) / (n + behind + mine[..., :3].sum(-1) + 1e-6), torch.log1p(behind) / 5]
    return torch.stack(f, -1)


class DitEncoder(nn.Module):
    """The forecaster's trunk at pure noise, read out at two context tokens and on average."""

    def __init__(self, trunk: QuantileDiT):
        super().__init__()
        self.trunk, self.dim = trunk, 3 * trunk.cfg.width

    def forward(self, events: Tensor, glob: Tensor) -> Tensor:
        B = events.shape[0]
        h = self.trunk.tokens(events, glob, events.new_zeros(B, self.trunk.cfg.steps), events.new_ones(B))
        return torch.cat([h[:, 0], h[:, 7], h.mean(1)], -1)


class MLPEncoder(nn.Module):
    """The last `last` events and the globals, flattened, through a plain MLP."""

    def __init__(self, cfg: ModelConfig, last: int = 32, width: int = 1024):
        super().__init__()
        self.last, self.dim = last, width
        self.norm = nn.LayerNorm(cfg.channels * last + cfg.globals)
        self.net = nn.Sequential(nn.Linear(cfg.channels * last + cfg.globals, width), nn.SiLU(), nn.LayerNorm(width),
                                 nn.Linear(width, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())

    def forward(self, events: Tensor, glob: Tensor) -> Tensor:
        return self.net(self.norm(torch.cat([events[..., -self.last:].flatten(1), glob], -1)))


class PlainBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x: Tensor) -> Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class TransformerEncoder(nn.Module):
    """A plain transformer: the forecaster's causal convolution stem (8 events a token), one token for the
    globals, pre-norm blocks, read out at the last token, the globals token and on average."""

    def __init__(self, cfg: ModelConfig, width: int = 256, layers: int = 4, heads: int = 8):
        super().__init__()
        d = width
        self.dim = 3 * d
        self.embed = nn.Conv1d(cfg.channels, d // 2, 1)
        self.stem = nn.Sequential(CausalDown(d // 2, d // 2), CausalDown(d // 2, d), CausalDown(d, d))
        self.pos = nn.Parameter(torch.randn(1, cfg.context // 8 + 1, d) * 0.02)
        self.glob = nn.Sequential(nn.Linear(cfg.globals, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(PlainBlock(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, events: Tensor, glob: Tensor) -> Tensor:
        x = torch.cat([self.glob(glob)[:, None], self.stem(self.embed(events)).transpose(1, 2)], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        return torch.cat([x[:, -1], x[:, 0], x.mean(1)], -1)


ARCHS = ("dit", "mlp", "transformer")


def encoder(arch: str, cfg: ModelConfig, trunk: QuantileDiT | None = None, width: int = 256, layers: int = 4, heads: int = 8) -> nn.Module:
    """`width`, `layers` and `heads` size the transformer only."""
    if arch == "dit":
        return DitEncoder(trunk if trunk is not None else QuantileDiT(cfg))
    if arch == "mlp":
        return MLPEncoder(cfg)
    if arch == "transformer":
        return TransformerEncoder(cfg, width, layers, heads)
    raise ValueError(f"unknown architecture {arch!r}, expected one of {ARCHS}")


class OrderModel(nn.Module):
    """An encoder of the book, read once per event, and a small head evaluated per order."""

    def __init__(self, enc: nn.Module, cfg: ModelConfig, width: int = 384, n_marks: int = len(MARKS), n_features: int = ORDER_FEATURES):
        super().__init__()
        self.enc, self.cfg, self.n_marks, self.n_features = enc, cfg, n_marks, n_features
        self.pool = nn.Linear(enc.dim, width)
        self.order = nn.Linear(n_features, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.out = nn.Linear(width, len(FILL_MS) + n_marks)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, events: Tensor, glob: Tensor, orders: Tensor) -> tuple[Tensor, Tensor]:
        """-> logit of the share filled (B, M, len(FILL_MS)) and value of a fill in cents (B, M, len(MARKS))."""
        return self.head(self.encode(events, glob), orders)

    @property
    def sized(self) -> bool:
        return self.n_features == SIZED_FEATURES

    def encode(self, events: Tensor, glob: Tensor) -> Tensor:
        """The book, once per event: (B, 1, width)."""
        return self.pool(self.enc(events, glob))[:, None]

    def head(self, z: Tensor, orders: Tensor) -> tuple[Tensor, Tensor]:
        """`forward` for any number of orders of events already encoded."""
        o = self.order(orders)
        x = self.mlp(z * (1 + o) + o)
        return self.out(x).float().split([len(FILL_MS), self.n_marks], -1)


def loss_fn(logit: Tensor, value: Tensor, fill: Tensor, mark: Tensor, ok: Tensor, scale: Tensor | None = None, weight: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Fill: cross entropy per horizon. Value: squared error per mark in cents, weighted by the share filled by the
    last horizon and divided by `scale`, the spread of each mark, so that settlement does not drown out the rest."""
    w = ok[..., None].float().expand_as(fill)
    f = (F.binary_cross_entropy_with_logits(logit, fill, reduction="none") * w).sum() / w.sum().clamp_min(1)
    wf = (ok.float() * fill[..., -1])[..., None]
    err = (value - mark / 10) ** 2 / (1.0 if scale is None else scale ** 2)
    if weight is None:
        return f, (err * wf).sum() / (wf.sum() * value.shape[-1]).clamp_min(1)
    v = (err * wf * weight).sum() / (wf.sum() * weight.sum()).clamp_min(1)
    return f, v


@dataclass
class OrderConfig:
    #: "dit": the trained forecaster's trunk (`trunk`), frozen unless `lr_trunk`; "mlp", "transformer": new
    #: encoders, trained with the head at `lr_encoder`, on the forecaster's inputs
    arch: str = "dit"
    trunk: str = "data/runs/v2/best.pt"
    train: tuple[str, str] = ("2026-09-24", "2026-11-20")
    val: tuple[str, str] = ("2026-11-22", "2026-11-28")
    steps: int = 8000
    batch: int = 4096
    lr_head: float = 1e-3
    #: 0 freezes the forecaster: with few days, tuning it fits their noise
    lr_trunk: float = 0.0
    lr_encoder: float = 3e-4
    weight_decay: float = 0.02
    ema: float = 0.998
    eval_every: int = 1000
    val_rows: int = 400_000
    seed: int = 0
    #: seconds after a fill at which it is marked to the mid, and the holding limit of the last mark
    marks_s: tuple[float, ...] = MARKS_S
    hold_s: float = HOLD_S
    #: weight of each mark in the value loss, None for all alike; 0 leaves a mark untrained
    mark_weight: tuple[float, ...] | None = None
    #: size of the transformer encoder and of the per-order head
    width: int = 256
    layers: int = 4
    heads: int = 8
    head_width: int = 384
    #: length of the cosine learning-rate schedule, None for `steps`: longer stops training part way down it
    decay_steps: int | None = None
    #: the batch goes through in this many parts, its gradients summed, for models too big for it in one
    accum: int = 1
    #: train on sized labels (`build_day(max_size=...)`): size and stack become order features
    sized: bool = False
    #: store columns kept in main memory instead of on the GPU, when the days no longer fit there
    host: tuple[str, ...] = ()
    #: the labels carry the resting-exit mark (`build_day(live=True)`), which is then the last output and the one
    #: checkpoints are chosen by
    exit: bool = False

    @property
    def names(self) -> tuple[str, ...]:
        return mark_names(tuple(self.marks_s), self.hold_s, self.exit)


def batch(store: Store, o: Orders, k: Tensor, cfg, with_size: bool = False) -> tuple[Tensor, ...]:  # noqa: ANN001
    """Inputs, order features, fill shares, marks and `ok`; with `with_size` also the orders' sizes in contracts."""
    c = {n: v[k].to(store.device) for n, v in o.c.items()}
    row = c["row"]
    side = torch.tensor(SIDES, device=row.device).expand(row.numel(), -1)
    x, g = store.inputs(row, cfg)
    f = order_features(store, row, side, c["share"].float(), c["offset"].float(), c["delay"].float() / 1000, *((c["size"], c["stack"]) if o.sized else ()))
    out = (x, g, f, c["fill"].float() / 255, c["mark"].float(), c["ok"])
    return (*out, c["size"].float() if o.sized else torch.full_like(c["mark"][..., 0], 10.0, dtype=torch.float32)) if with_size else out


@torch.no_grad()
def evaluate(net, store: Store, o: Orders, k: Tensor, cfg, size: int = 8192, names: tuple[str, ...] = MARKS) -> dict:  # noqa: ANN001
    ls, vs, fs, ms, oks, ns = [], [], [], [], [], []
    for part in k.split(size):
        if part.numel() < size:
            break                                                    # one compiled shape
        x, g, f, fill, mark, ok, n = batch(store, o, part, cfg, with_size=True)
        with torch.autocast("cuda", torch.bfloat16):
            a, b = net(x, g, f)
        for lst, t in zip((ls, vs, fs, ms, oks, ns), (a, b, fill, mark, ok, n), strict=True):
            lst.append(t)
    logit, value, fill, mark, ok, n = map(torch.cat, (ls, vs, fs, ms, oks, ns))
    w = ok.float()
    out: dict = {"fill": {}, "value": {}}
    for h, ms_ in enumerate(FILL_MS):
        base = (fill[..., h] * w).sum() / w.sum()
        bce = lambda p, h=h: float((F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), fill[..., h], reduction="none") * w).sum() / w.sum())  # noqa: E731
        out["fill"][f"{ms_}ms"] = {"share": round(float(base), 4), "skill": round(1 - bce(logit[..., h].sigmoid()) / bce(base.expand_as(w)), 4)}
    wf = (w * fill[..., -1]).double()
    for k, name in enumerate(names):
        y, v = mark[..., k].double() / 10, value[..., k].double()
        mean = (y * wf).sum() / wf.sum()
        r2 = 1 - ((y - v) ** 2 * wf).sum() / ((y - mean) ** 2 * wf).sum()
        row = {"mean": round(float(mean), 4), "r2": round(float(r2), 5)}
        # Cents per filled contract: all fills, fills of orders valued above 0; and the share of fills those keep.
        for group, sel in (("new", slice(0, 2)), ("resting", slice(2, 4)), ("behind_new", slice(4, 6)), ("behind_resting", slice(6, 8))):
            kw, kv, ky = wf[:, sel], v[:, sel] > 0, y[:, sel]
            row[group] = [round(float((ky * kw).sum() / kw.sum()), 3), round(float((ky * kw * kv).sum() / (kw * kv).sum().clamp_min(1e-9)), 3), round(float((kw * kv).sum() / kw.sum()), 3)]
        # What the model is for: cents kept per order sent now at any price, counting only orders it values above 0
        # once their chance of a fill within 10 s is counted.
        p = logit[..., -1].sigmoid().double() * v
        sel = [0, 1, 4, 5]
        # Sized: per ten contracts sent, so that the large orders, where the money is, count for their size.
        c = n.double() / 10 if o.sized else torch.ones_like(wf)
        row["gain"] = round(float((c * wf * y * (p > 0))[:, sel].sum() / (c * w)[:, sel].sum()), 5)
        if o.sized:
            # By order size, orders sent now: share filled, cents per filled contract over all and over those valued above 0.
            for lo, hi in SIZE_BUCKETS:
                m = ((n > lo) & (n <= hi))[:, sel]
                bw, by, keep = wf[:, sel] * m, y[:, sel], (p > 0)[:, sel]
                row[f"size<={hi}"] = [round(float(bw.sum() / (w[:, sel] * m).sum().clamp_min(1)), 4), round(float((by * bw).sum() / bw.sum().clamp_min(1e-9)), 3),
                                      round(float((by * bw * keep).sum() / (bw * keep).sum().clamp_min(1e-9)), 3)]
        out["value"][name] = row
    out["gain"] = out["value"][names[-1]]["gain"]          # the sale at the holding limit
    return out


def train(events: Path, orders: Path, out: Path, cfg: OrderConfig) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    days, vdays = ([d for d in day_range(*r) if (orders / f"date={d}.npz").exists()] for r in (cfg.train, cfg.val))
    base_cfg = load(Path(cfg.trunk)).cfg
    torch.manual_seed(cfg.seed)
    model, ema = (OrderModel(encoder(cfg.arch, base_cfg, load(Path(cfg.trunk)) if cfg.arch == "dit" else None, cfg.width, cfg.layers, cfg.heads), base_cfg,
                             width=cfg.head_width, n_marks=len(cfg.names), n_features=SIZED_FEATURES if cfg.sized else ORDER_FEATURES).cuda() for _ in range(2))
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    mc = model.cfg
    st, sv = (Store(events, ds, extras=mc.extras, host=tuple(cfg.host)) for ds in (days, vdays))
    tr, va = Orders(st, orders, days, mc.context, cfg.names), Orders(sv, orders, vdays, mc.context, cfg.names)
    if tr.sized != cfg.sized or va.sized != cfg.sized:
        raise ValueError(f"{orders} holds {'sized' if tr.sized else 'plain'} labels, but the config says sized = {cfg.sized}")
    log.info("train %s rows over %d days, val %s rows over %d days", f"{tr.n:,}", len(tr.days), f"{va.n:,}", len(va.days))
    kv = torch.randperm(va.n)[: cfg.val_rows].sort().values
    # Spread of each mark over filled orders, in cents, so that each counts about equally in the loss.
    k = torch.randperm(tr.n)[:1_000_000]
    y, wf = tr.c["mark"][k].float() / 10, (tr.c["fill"][k][..., -1].float() / 255 * tr.c["ok"][k])[..., None]
    mu = (y * wf).sum((0, 1)) / wf.sum((0, 1))
    scale = (((y - mu) ** 2 * wf).sum((0, 1)) / wf.sum((0, 1))).sqrt().clamp_min(0.1).cuda()
    mw = None if cfg.mark_weight is None else torch.tensor(cfg.mark_weight, dtype=torch.float32).cuda()
    assert mw is None or mw.numel() == len(cfg.names), cfg.mark_weight
    log.info("mark spread (cents): %s", dict(zip(cfg.names, [round(x, 2) for x in scale.tolist()], strict=True)))
    lr_enc = cfg.lr_trunk if cfg.arch == "dit" else cfg.lr_encoder
    model.enc.requires_grad_(lr_enc > 0)
    head = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": head, "lr": cfg.lr_head}, {"params": list(model.enc.parameters()), "lr": lr_enc}], weight_decay=cfg.weight_decay, betas=(0.9, 0.98), fused=True)
    log.info("%s encoder, %.1fM parameters (%.1fM trained)", cfg.arch, sum(p.numel() for p in model.parameters()) / 1e6, sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6)
    base = [g["lr"] for g in opt.param_groups]
    net, enet = torch.compile(model), torch.compile(ema)
    best, hist, run, t0 = -math.inf, [], None, time.time()
    for step in range(1, cfg.steps + 1):
        s = min(step / 300, 0.5 * (1 + math.cos(math.pi * min(step / (cfg.decay_steps or cfg.steps), 1))) + 0.02)
        for g, b in zip(opt.param_groups, base, strict=True):
            g["lr"] = b * s
        opt.zero_grad(set_to_none=True)
        lf = lv = 0.0
        for part in torch.randint(tr.n, (cfg.batch,)).chunk(cfg.accum):
            x, g_, f, fill, mark, ok = batch(st, tr, part, mc)
            with torch.autocast("cuda", torch.bfloat16):
                a, b_ = net(x, g_, f)
            pf, pv = loss_fn(a, b_, fill, mark, ok, scale, mw)
            ((pf + pv) / cfg.accum).backward()
            lf, lv = lf + pf.detach() / cfg.accum, lv + pv.detach() / cfg.accum
        if torch.isfinite(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)):
            opt.step()
        with torch.no_grad():
            d = min(cfg.ema, (step + 1) / (step + 10))
            for a_, c_ in zip(ema.parameters(), model.parameters(), strict=True):
                a_.lerp_(c_, 1 - d)
        cur = torch.stack([lf, lv])
        run = cur if run is None else run.lerp(cur, 0.01)
        if step % 250 == 0:
            log.info("step %d  fill %.4f  value %.4f  %.1f it/s", step, *run.tolist(), step / (time.time() - t0))
        if step % cfg.eval_every == 0 or step == cfg.steps:
            m = evaluate(enet, sv, va, kv, mc, names=cfg.names)
            hist.append({"step": step, **m})
            log.info("val %s", json.dumps(m))
            (out / "history.json").write_text(json.dumps(hist, indent=1))
            ckpt = {"model": ema.state_dict(), "trunk_config": mc.as_dict(), "config": asdict(cfg), "step": step}
            torch.save(ckpt, out / "last.pt")                      # for runs with no held-out days to choose by
            if m["gain"] > best:
                best = m["gain"]
                torch.save(ckpt, out / "best.pt")
    return hist


def load_orders(path: Path, device: str = "cuda") -> OrderModel:
    d = torch.load(path, map_location=device, weights_only=True)
    mc = ModelConfig(**d["trunk_config"])
    c = d["config"]
    m = OrderModel(encoder(c.get("arch", "dit"), mc, None, c.get("width", 256), c.get("layers", 4), c.get("heads", 8)), mc,
                   width=c.get("head_width", 384), n_marks=len(c.get("marks_s", MARKS_S)) + 1 + bool(c.get("exit")),
                   n_features=SIZED_FEATURES if c.get("sized") else ORDER_FEATURES).to(device)
    m.load_state_dict(d["model"])
    return m.eval()


@torch.no_grad()
def write_values(model: OrderModel, store: Store, out: Path, round_trip_ms: tuple[float, ...], size: int = 8192) -> int:
    """Per market and round trip, `<out>/<rt>/<ticker>.npz` with `fill` (events, 2, columns, len(FILL_MS)) and
    `value` (cents, events, 2, columns, model.n_marks); NaN before the first full context. Columns: `GRID` shares at the best
    price, an order sent now at the best price, then one sent now at each of `OFFSETS`."""
    net, n, cols = torch.compile(model), 0, len(GRID) + 1 + len(OFFSETS)
    side = torch.tensor([0] * cols + [1] * cols, device=store.device)
    share = torch.tensor([*GRID, -1.0, *(-1.0 for _ in OFFSETS)] * 2, device=store.device)
    offset = torch.tensor([*(0.0 for _ in GRID), 0.0, *map(float, OFFSETS)] * 2, device=store.device)
    # The trunk does not see the delay, so all round trips go through as extra orders of one event.
    for w in store.windows:
        paths = [out / f"{rt:g}" / f"{w['ticker']}.npz" for rt in round_trip_ms]
        if all(p.exists() for p in paths):
            continue
        first = w["start"] + model.cfg.context - 1
        fill = np.full((len(paths), w["n"], 2, cols, len(FILL_MS)), np.nan, np.float16)
        value = np.full((len(paths), w["n"], 2, cols, model.n_marks), np.nan, np.float16)
        done = model.cfg.context - 1
        for k in torch.arange(first, max(first, w["stop"]), device=store.device).split(size):
            pad = torch.cat([k, k[-1:].expand(size - k.numel())])
            f = torch.cat([order_features(store, pad, side.expand(size, -1), share.expand(size, -1), offset.expand(size, -1), pad.new_full((size,), rt, dtype=torch.float)) for rt in round_trip_ms], 1)
            with torch.autocast("cuda", torch.bfloat16):
                a, b = net(*store.inputs(pad, model.cfg), f)
            for dst, v in ((fill, a.sigmoid()), (value, b)):
                dst[:, done: done + k.numel()] = v[: k.numel()].view(k.numel(), len(paths), 2, cols, -1).transpose(0, 1).half().cpu().numpy()
            done += k.numel()
        for i, p in enumerate(paths):
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p, fill=fill[i], value=value[i])
        n += 1
    return n


@torch.no_grad()
def write_plans(model: OrderModel, store: Store, out: Path, round_trip_ms: float = 60, fill: int = 2, mark: int = -1, exit_mark: int = 0,
                caps: tuple[int, ...] = SIZES, sizes: tuple[int, ...] = SIZES, size: int = 8192) -> int:
    """What a sized model would rest after every event, per market: `<out>/<round trip>/<ticker>.npz`.

    `size` (events, 2, len(caps), LEVELS), contracts: for each cap on a single order, the size to rest at the best price and at
    each of `OFFSETS` behind it, 0 for none. The prices are taken in that order. At each, the size (of `sizes`, up to the cap)
    with the most expected profit is kept if that is positive: the share filled within `FILL_MS[fill]`, times the size, times
    the value at mark `mark`, with what was chosen at the better prices as the order's stack. `gain` is that profit in cents.
    `exit_fill` and `exit_value` (events, 2, len(EXIT_SIZES), LEVELS): chance of a fill and its value in cents at mark
    `exit_mark`, for an order of each of `EXIT_SIZES` sent now at those prices, for `strategy.exit_prices`.
    Events before the first full context have no orders and NaN exits."""
    if not model.sized:
        raise ValueError("plans need a model trained on sized labels")
    dev, n = store.device, 0
    enc, head = torch.compile(model.encode), torch.compile(model.head)
    C, S, E = len(caps), len(sizes), len(EXIT_SIZES)  # noqa: N806
    grid = torch.tensor(sizes, device=dev, dtype=torch.float)
    side = torch.arange(2, device=dev).repeat_interleave(C * S)                                  # (2 C S,)
    cand = grid.repeat(2 * C)
    allowed = (grid[None] <= torch.tensor(caps, device=dev)[:, None]).repeat(2, 1).reshape(2, C, S)
    xside = torch.arange(2, device=dev).repeat_interleave(E * LEVELS)
    xsize = torch.tensor(EXIT_SIZES, device=dev, dtype=torch.float).repeat_interleave(LEVELS).repeat(2)
    xoff = torch.arange(LEVELS, device=dev, dtype=torch.float).repeat(2 * E)
    for w in store.windows:
        path = out / f"{round_trip_ms:g}" / f"{w['ticker']}.npz"
        if path.exists():
            continue
        first, done = w["start"] + model.cfg.context - 1, model.cfg.context - 1
        plan, gain = np.zeros((w["n"], 2, C, LEVELS), np.int16), np.zeros((w["n"], 2, C, LEVELS), np.float16)
        xf, xv = (np.full((w["n"], 2, E, LEVELS), np.nan, np.float16) for _ in range(2))
        for k in torch.arange(first, max(first, w["stop"]), device=dev).split(size):
            pad = torch.cat([k, k[-1:].expand(size - k.numel())])                              # one compiled shape
            B = pad.numel()  # noqa: N806
            delay, new = pad.new_full((B,), round_trip_ms, dtype=torch.float), torch.full((B, 1), -1.0, device=dev)
            bid, ask = store.cols["bid"][pad].float(), store.cols["ask"][pad].float()
            tk = tick((bid + ask) / 2)
            best = torch.stack([bid, 1000 - ask], 1)                                           # (B, 2)
            with torch.autocast("cuda", torch.bfloat16):
                z = enc(*store.inputs(pad, model.cfg))
                stack = torch.zeros(B, 2, C, device=dev)
                for lv in range(LEVELS):
                    f = order_features(store, pad, side.expand(B, -1), new.expand(B, side.numel()), torch.full((B, side.numel()), float(lv), device=dev), delay,
                                       cand.expand(B, -1), stack.repeat_interleave(S, 2).reshape(B, -1))
                    a, b = head(z, f)
                    profit = (a[..., fill].sigmoid() * cand * b[..., mark]).view(B, 2, C, S)
                    real = (best - lv * tk[:, None] > 0)[:, :, None, None]
                    top, at = profit.masked_fill(~(allowed & real), -torch.inf).max(-1)
                    chosen = torch.where(top > 0, grid[at], 0.0)
                    stack = stack + chosen
                    plan[done: done + k.numel(), :, :, lv] = chosen[: k.numel()].cpu().numpy()
                    gain[done: done + k.numel(), :, :, lv] = top.clamp_min(0)[: k.numel()].float().cpu().numpy()
                f = order_features(store, pad, xside.expand(B, -1), new.expand(B, xside.numel()), xoff.expand(B, -1), delay, xsize.expand(B, -1))
                a, b = head(z, f)
            for dst, v in ((xf, a[..., fill].sigmoid()), (xv, b[..., exit_mark])):
                dst[done: done + k.numel()] = v[: k.numel()].view(k.numel(), 2, E, LEVELS).half().cpu().numpy()
            done += k.numel()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, size=plan, gain=gain, exit_fill=xf, exit_value=xv, caps=np.array(caps), exit_sizes=np.array(EXIT_SIZES))
        n += 1
    return n
