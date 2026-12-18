"""Train the forecaster on whole days, select on later days, and score against two baselines.

Baselines, on identical rows: `still` says the mid does not move; `table` is the empirical distribution
of the mid change given price region, spread and touch imbalance, fitted on the training days.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

import torch
from torch import Tensor

from .model import LEVELS, ModelConfig, QuantileDiT, pinball, training_loss
from .store import Store, tick

log = logging.getLogger(__name__)


def day_range(a: str, b: str) -> list[date]:
    lo, hi = date.fromisoformat(a), date.fromisoformat(b)
    return [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]


@dataclass
class TrainConfig:
    train: tuple[str, str] = ("2026-09-24", "2026-11-20")
    val: tuple[str, str] = ("2026-11-22", "2026-11-28")
    steps: int = 30_000
    batch: int = 4096
    lr: float = 4e-4
    warmup: int = 1000
    weight_decay: float = 0.02
    ema: float = 0.999
    eval_every: int = 3000
    val_rows: int = 400_000
    seed: int = 0
    compile: bool = True
    #: inputs beyond the book, see `ModelConfig.extras`
    extras: tuple[str, ...] = ("seen", "flow", "spot", "perp")
    model: dict = field(default_factory=dict)


class Table:
    """Empirical quantiles per cell of (tick region, spread, imbalance decile)."""

    def __init__(self, store: Store, origins: Tensor, cfg: ModelConfig, n: int = 3_000_000):
        i = origins[torch.randint(origins.numel(), (n,), device=origins.device)]
        cell, y = self.cell(store, i), torch.cat([store.targets(k, cfg)[0] for k in i.split(200_000)])
        lv = LEVELS.to(y.device)
        overall = torch.quantile(y[:1_000_000], lv, dim=0).T
        self.q = overall.expand(40, -1, -1).clone()
        for c in range(40):
            m = cell == c
            if int(m.sum()) >= 2000:
                self.q[c] = torch.quantile(y[m][:1_000_000], lv, dim=0).T

    @staticmethod
    def cell(store: Store, i: Tensor) -> Tensor:
        bid, ask = store.cols["bid"][i].float(), store.cols["ask"][i].float()
        tk = tick((bid + ask) / 2)
        sz = torch.expm1(store.cols["touch_size"][i].float())
        imb = sz[:, 0] / (sz.sum(1) + 1e-6)
        return ((tk == 1).long() * 2 + ((ask - bid) / tk > 1.5).long()) * 10 + (imb * 10).long().clamp(0, 9)

    def __call__(self, store: Store, i: Tensor) -> Tensor:
        return self.q[self.cell(store, i)]


@torch.no_grad()
def forecast(model: QuantileDiT, store: Store, i: Tensor, batch: int = 8192) -> tuple[Tensor, Tensor]:
    q, dt = [], []
    for k in i.split(batch):
        with torch.autocast("cuda", torch.bfloat16):
            a, b = model.forecast(*store.inputs(k, model.cfg))
        q.append(a)
        dt.append(b)
    return torch.cat(q), torch.cat(dt)


@torch.no_grad()
def evaluate(model: QuantileDiT, store: Store, i: Tensor, table: Table) -> dict:
    """Pinball per step in ticks, skill against both baselines, and calibration."""
    cfg = model.cfg
    q, dt = forecast(model, store, i)
    y, ms = store.targets(i, cfg)
    tq = table(store, i)
    p, pt, p0 = pinball(q, y).mean(0), pinball(tq, y).mean(0), pinball(torch.zeros_like(q), y).mean(0)
    pick = [0, 1, 3, 7, 15, 31]
    down, up = y < 0, y > 0
    # Chance of a move as the share of quantiles beyond half a half-tick.
    pd, pu = (q < -0.25).float().mean(-1), (q > 0.25).float().mean(-1)
    return {
        "pinball": float(p.mean()), "skill_table": float(1 - (p / pt).mean()), "skill_still": float(1 - (p / p0).mean()),
        "skill_table_by_step": {cfg.stride * (k + 1): round(float(1 - p[k] / pt[k]), 4) for k in pick},
        "cover85": float(((y >= q[..., 1]) & (y <= q[..., -2])).float().mean()),
        "auc_down": {cfg.stride * (k + 1): round(auc(pd[:, k] - pu[:, k], down[:, k]), 4) for k in pick},
        "auc_down_table": {cfg.stride * (k + 1): round(auc(((tq < -0.25).float().mean(-1) - (tq > 0.25).float().mean(-1))[:, k], down[:, k]), 4) for k in pick},
        "rate_down": {cfg.stride * (k + 1): round(float(down[:, k].float().mean()), 4) for k in pick},
        "rate_up": {cfg.stride * (k + 1): round(float(up[:, k].float().mean()), 4) for k in pick},
        "median_ms": {cfg.stride * (k + 1): round(float(ms[:, k].expm1().median()), 1) for k in pick},
        "time_mae": float((dt - ms).abs().mean()),
    }


def auc(score: Tensor, label: Tensor) -> float:
    """Area under the ROC curve with ties given half credit."""
    u, inv, n = torch.unique(score, return_inverse=True, return_counts=True)
    rank = (n.cumsum(0) - (n - 1) / 2)[inv].double()
    pos = label.sum().double()
    neg = label.numel() - pos
    if pos == 0 or neg == 0:
        return math.nan
    return float((rank[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def save(path: Path, model: QuantileDiT, cfg: TrainConfig, extra: dict) -> None:
    torch.save({"model": model.state_dict(), "model_config": model.cfg.as_dict(), "train_config": asdict(cfg), **extra}, path)


def load(path: Path, device: str = "cuda") -> QuantileDiT:
    d = torch.load(path, map_location=device, weights_only=True)
    m = QuantileDiT(ModelConfig(**d["model_config"])).to(device)
    m.load_state_dict(d["model"])
    return m.eval()


def train(events: Path, out: Path, cfg: TrainConfig) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    mc = ModelConfig.with_inputs(tuple(cfg.extras), **cfg.model)
    store, val = (Store(events, day_range(*r), extras=mc.extras) for r in (cfg.train, cfg.val))
    tr, va = store.origins(mc), val.origins(mc)
    va = va[torch.randperm(va.numel(), device=va.device)[: cfg.val_rows]].sort().values
    log.info("train %d markets, %s origins; val %d markets; GPU %.0f GB", len(store.windows), f"{tr.numel():,}", len(val.windows), torch.cuda.memory_allocated() / 1e9)
    table = Table(store, tr, mc)
    probe = store.targets(tr[torch.randint(tr.numel(), (500_000,), device=tr.device)], mc)[0]
    scale = probe.std(0).clamp_min(0.05)
    model = QuantileDiT(mc, scale).cuda()
    log.info("%.1fM parameters; step scale %.2f .. %.2f ticks", sum(p.numel() for p in model.parameters()) / 1e6, scale[0], scale[-1])
    ema = QuantileDiT(mc, scale).cuda().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay}, {"params": rest, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.98), fused=True)
    net = torch.compile(model) if cfg.compile else model
    best, hist, t0, run = math.inf, [], time.time(), None
    for step in range(1, cfg.steps + 1):
        lr = cfg.lr * min(step / cfg.warmup, 0.5 * (1 + math.cos(math.pi * min(step / cfg.steps, 1))) + 0.02)
        for g in opt.param_groups:
            g["lr"] = lr
        i = tr[torch.randint(tr.numel(), (cfg.batch,), device=tr.device)]
        x, g_ = store.inputs(i, mc)
        y, ms = store.targets(i, mc)
        with torch.autocast("cuda", torch.bfloat16):
            loss, parts = training_loss(net, x, g_, y, ms, scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
        with torch.no_grad():
            d = min(cfg.ema, (step + 1) / (step + 10))
            for a, b in zip(ema.parameters(), model.parameters(), strict=True):
                a.lerp_(b, 1 - d)
        cur = torch.stack([parts["pure"], parts["noised"], parts["time"]])
        run = cur if run is None else run.lerp(cur, 0.01)
        if step % 500 == 0:
            log.info("step %d  pure %.4f  noised %.4f  time %.3f  %.1f it/s", step, *run.tolist(), step / (time.time() - t0))
        if step % cfg.eval_every == 0 or step == cfg.steps:
            m = evaluate(ema.eval(), val, va, table)
            hist.append({"step": step, **m})
            log.info("val %s", json.dumps(m))
            (out / "history.json").write_text(json.dumps(hist, indent=1))
            if m["pinball"] < best:
                best = m["pinball"]
                save(out / "best.pt", ema, cfg, {"step": step, "table": table.q.cpu()})
    return hist[-1]


