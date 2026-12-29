"""The event cache on one device, and the model inputs gathered from it."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .dataset import COLUMNS, EXTRAS
from .model import ModelConfig

WINDOW_S = 900
MAX_TICKS = 30.0      # targets are clipped here; moves this large inside a second are outages or settlement


def tick(mid: Tensor) -> Tensor:
    """Tick size in $0.001 at a mid price: 0.1 cent below 10 and above 90 cents, else 1 cent."""
    return torch.where((mid < 100) | (mid > 900), 1.0, 10.0)


EMPTY = 255


def pack(price: Tensor) -> Tensor:
    """Level prices (…, depth) as bytes below the best: exact to 12.7 cents, to a cent beyond, up to $1.40."""
    off = price[..., :1].int() - price.int()
    far = 128 + ((off - 130).float() / 10).round().int().clamp(0, 126)
    return torch.where(price > 0, torch.where(off <= 127, off, far), EMPTY).to(torch.uint8)


def unpack(code: Tensor, best: Tensor) -> Tensor:
    """Prices as floats, 0 where there is no level; `best` (…) is the side's best price."""
    c = code.float()
    return torch.where(code == EMPTY, 0.0, best[..., None].float() - torch.where(c <= 127, c, 130 + 10 * (c - 128)))


def _odds(dist: Tensor, vol: Tensor, left: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
    """A plain fair value: distance to the strike in standard deviations of the time left, and how far its
    probability is from the market's, in log odds."""
    z = dist / (vol * torch.sqrt(left.clamp_min(5)))
    fair = torch.special.ndtr(z).clamp(0.001, 0.999)
    return torch.asinh(z) / 2, (torch.logit(fair) - torch.logit(p)) / 3


class _Host:
    """A column held in main memory that hands out rows on the store's device."""

    def __init__(self, n: int, like: Tensor, device: str):
        self.v, self.device = torch.empty((n, *like.shape[1:]), dtype=like.dtype), device

    def __setitem__(self, k: slice, v: Tensor) -> None:
        self.v[k] = v

    def __getitem__(self, i: Tensor) -> Tensor:
        return self.v[i.cpu()].to(self.device)


class Store:
    """Rows of consecutive markets, with `start`/`stop` row bounds and metadata per market.

    `extras` as in `ModelConfig`. To fit the GPU, level prices are held as bytes and so are the sizes behind
    the best price (within 3%); read both through `levels`."""

    def __init__(self, root: Path, days: list[date], device: str = "cuda", extras: tuple[str, ...] = (), host: tuple[str, ...] = ()):
        """`host` names columns to keep in main memory, for more days than the GPU holds; rows are copied over as read."""
        want = {"flow": ("flow", "flow_long"), "seen": ("index_seen", "vol"), "spot": ("spot", "live", "vol"), "perp": ("perp", "live")}
        more = {c for x in extras for c in want[x]}
        files = [c for c in COLUMNS if not (c == "index" and "seen" in extras)] + [c for c in EXTRAS if c in more]
        metas = [(p, json.loads((p / "meta.json").read_text())) for d in days if (p := root / f"date={d}").joinpath("meta.json").exists()]
        metas = [(p, m) for p, m in metas if m["windows"]]
        # Every column is allocated once at its full size: growing them would need twice the memory.
        self.n = sum(m["events"] for _, m in metas)
        self.cols: dict[str, Tensor] = {}
        self.windows: list[dict] = []
        at = 0

        def put(k: str, v: Tensor) -> None:
            if k not in self.cols:
                self.cols[k] = _Host(self.n, v, device) if k in host else torch.empty((self.n, *v.shape[1:]), dtype=v.dtype, device=device)
            self.cols[k][at: at + v.shape[0]] = v

        for p, meta in metas:
            for k in files:
                v = torch.from_numpy(np.load(p / f"{k}.npy"))
                if v.shape[0] != meta["events"]:
                    raise ValueError(f"{p / k}.npy has {v.shape[0]} rows, not {meta['events']}")
                if k == "level_price":
                    v = pack(v)
                elif k == "level_size":
                    put("touch_size", v[:, :, 0])
                    v = (v.float() * 20).round().clamp(0, 255).to(torch.uint8)
                put(k, v)
            for w in meta["windows"]:
                self.windows.append({**w, "day": meta["day"], "start": at, "stop": at + w["n"]})
                at += w["n"]
        self.device = device

    def origins(self, cfg: ModelConfig, skip_first_s: float = 30, skip_last_s: float = 60) -> Tensor:
        """Rows with a full context and horizon inside their market, within the trading hours."""
        t = self.cols["t"]
        out = []
        for w in self.windows:
            a, b = w["start"] + cfg.context - 1, w["stop"] - cfg.steps * cfg.stride
            if b > a:
                s = t[a:b]
                out.append(a + torch.nonzero((s >= skip_first_s * 1e6) & (s < (WINDOW_S - skip_last_s) * 1e6)).squeeze(1))
        return torch.cat(out)

    def mid(self, i: Tensor) -> Tensor:
        return (self.cols["bid"][i].float() + self.cols["ask"][i].float()) / 2

    def levels(self, j: Tensor) -> tuple[Tensor, Tensor]:
        """Own side's prices ($0.001) and log1p(contracts) of both sides' levels at rows j, (…, 2, depth)."""
        best = torch.stack([self.cols["bid"][j], 1000 - self.cols["ask"][j]], -1)
        size = self.cols["level_size"][j].float() / 20
        size[..., 0] = self.cols["touch_size"][j].float()
        return unpack(self.cols["level_price"][j], best), size

    def targets(self, i: Tensor, cfg: ModelConfig) -> tuple[Tensor, Tensor]:
        """Mid change in ticks and log1p(ms) at each future step."""
        j = i[:, None] + cfg.stride * torch.arange(1, cfg.steps + 1, device=i.device)
        m = self.mid(i)
        y = (self.mid(j) - m[:, None]) / tick(m)[:, None]
        ms = (self.cols["t"][j] - self.cols["t"][i][:, None]).float() / 1000
        return y.clamp(-MAX_TICKS, MAX_TICKS), torch.log1p(ms)

    def inputs(self, i: Tensor, cfg: ModelConfig) -> tuple[Tensor, Tensor]:
        """(B, channels, context) event features and (B, globals), both relative to the origin row."""
        j = i[:, None] + torch.arange(1 - cfg.context, 1, device=i.device)
        mid = self.mid(i)
        tk = tick(mid)
        lp, ls = self.levels(j)                                                # (B, C, 2, depth)
        yes_price = torch.stack([lp[:, :, 0], 1000 - lp[:, :, 1]], 2)          # both sides in yes terms
        rel = torch.where(lp > 0, (yes_price - mid[:, None, None, None]) / tk[:, None, None, None], 0.0)
        t = self.cols["t"][j].float() / 1000
        gap = torch.diff(t, dim=1, prepend=t[:, :1])
        ix = self.cols["index_seen" if "seen" in cfg.extras else "index"][j].float()
        parts = [
            torch.asinh(rel).flatten(2) / 2, ls.flatten(2) / 5,
            torch.log1p(gap.clamp_min(0))[..., None] / 3, torch.log1p((t[:, -1:] - t).clamp_min(0))[..., None] / 5,
            torch.asinh(ix) / 2,
        ]
        left = WINDOW_S - self.cols["t"][i].float() / 1e6
        p = (mid / 1000).clamp(0.001, 0.999)
        ret = ix[:, -1]
        bid, ask = self.cols["bid"][i].float(), self.cols["ask"][i].float()
        glob = [
            torch.logit(p) / 3, left / WINDOW_S, torch.log(left.clamp_min(1)) / 5, torch.log1p((ask - bid) / tk), (tk == 1).float(),
            torch.asinh(ret[:, 0]) / 3, ret[:, 0] / torch.sqrt(left.clamp_min(1)) , ls[:, -1, 0, 0] / 5 - ls[:, -1, 1, 0] / 5,
        ]
        c = self.cols
        if "seen" in cfg.extras:
            vol = c["vol"][i].float().clamp_min(0.02)
            glob += [torch.log(vol[:, 0]), torch.log(vol[:, 1]), *_odds(ret[:, 0], vol[:, 1], left, p)]
        if "flow" in cfg.extras:
            parts.append(c["flow"][j].float() / 5)
            glob += list((c["flow_long"][i].float() / 10).unbind(-1))
        if "spot" in cfg.extras:
            s, live = c["spot"][j].float(), c["live"][j][..., :1].float()
            parts += [torch.asinh(s[..., :6]) / 2, 2 * s[..., 6:], live]
            o, on = s[:, -1], live[:, -1, 0]
            vol = c["vol"][i].float().clamp_min(0.02)[:, 1]
            glob += [on, torch.asinh(o[:, 4]) / 3, torch.asinh(o[:, 5]), *(on * v for v in _odds(o[:, 0], vol, left, p))]
        if "perp" in cfg.extras:
            s, live = c["perp"][j].float(), c["live"][j][..., 1:].float()
            parts += [torch.asinh(s[..., :4]) / 2, 2 * s[..., 4:], live]
            o = s[:, -1]
            glob += [live[:, -1, 0], torch.asinh(o[:, 1]), torch.asinh(o[:, 2]) / 2, torch.asinh(o[:, 3]), 2 * o[:, 5]]
        return torch.cat(parts, -1).transpose(1, 2), torch.stack(glob, -1)
