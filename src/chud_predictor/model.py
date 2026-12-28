"""Quantile diffusion transformer over the next touch events of the Kalshi book.

The forecast is the path of the mid at `steps` future touch events, spaced `stride` events apart, as
changes from the current mid in ticks. A causal convolution stem turns the last `context` events into
tokens; transformer blocks run over those tokens and one token per future step, modulated by the noise
level and a few global features.

The network denoises a noised path. At every noise level it outputs, for each step, 20 quantiles of the
*clean* value given what it sees, trained with the pinball loss. At the highest level the noised path
carries nothing (it is fed as zeros), so a single pass gives the marginal forecast distribution: that is
the live forecast. `sample` runs the reverse process for joint paths.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

N_QUANTILES = 20
LEVELS = (torch.arange(N_QUANTILES, dtype=torch.float32) + 0.5) / N_QUANTILES


#: channels and globals each group of inputs adds; "seen" replaces the older index channels
EXTRA_SIZES = {"seen": (0, 4), "flow": (2, 4), "spot": (10, 5), "perp": (7, 5)}


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 46        # per-event inputs, see `Store.inputs`; `with_inputs` counts them
    globals: int = 8
    context: int = 256
    steps: int = 32
    stride: int = 4
    width: int = 256
    layers: int = 6
    heads: int = 8
    #: Beyond the book: any of "seen" (the index by arrival, and its volatility), "flow" (trades), "spot", "perp".
    #: Without any, the inputs are those of the first model.
    extras: tuple[str, ...] = ()

    @classmethod
    def with_inputs(cls, extras: tuple[str, ...], **kw) -> ModelConfig:  # noqa: ANN003
        if bad := set(extras) - set(EXTRA_SIZES):
            raise ValueError(f"unknown inputs {sorted(bad)}")
        c, g = (sum(EXTRA_SIZES[e][k] for e in extras) for k in (0, 1))
        return cls(channels=46 + c, globals=8 + g, extras=tuple(extras), **kw)

    def as_dict(self) -> dict:
        return asdict(self)


class CausalDown(nn.Module):
    """Halves the sequence without looking ahead: output `i` ends at input `2 i + 1`."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 4):
        super().__init__()
        self.pad = kernel - 2
        self.norm = nn.GroupNorm(1, c_in)
        self.conv = nn.Conv1d(c_in, c_out, kernel, stride=2)
        self.mix = nn.Conv1d(c_out, c_out, 3)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(F.pad(self.norm(x), (self.pad, 0)))
        return x + self.mix(F.pad(F.gelu(x), (2, 0)))


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        s1, b1, g1, s2, b2, g2 = self.ada(c).unsqueeze(1).chunk(6, dim=-1)
        h = self.n1(x) * (1 + s1) + b1
        B, T, D = h.shape
        q, k, v = self.qkv(h).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + g1 * self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)


class QuantileDiT(nn.Module):
    def __init__(self, cfg: ModelConfig, step_scale: Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.embed = nn.Conv1d(cfg.channels, d // 2, 1)
        self.stem = nn.Sequential(CausalDown(d // 2, d // 2), CausalDown(d // 2, d), CausalDown(d, d))
        self.ctx_pos = nn.Parameter(torch.randn(1, cfg.context // 8, d) * 0.02)
        self.step_pos = nn.Parameter(torch.randn(1, cfg.steps, d) * 0.02)
        self.noised = nn.Linear(1, d)
        self.level = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.glob = nn.Sequential(nn.Linear(cfg.globals, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, cfg.heads) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_QUANTILES)
        self.time_head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Typical size of the mid change at each step, so the noise is on the scale of the signal.
        self.register_buffer("step_scale", step_scale if step_scale is not None else torch.ones(cfg.steps))
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(1000), 32)))

    def forward(self, events: Tensor, glob: Tensor, noised: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """events (B, channels, context), glob (B, globals), noised (B, steps) in units of `step_scale`,
        t (B,) in [0, 1] -> quantiles (B, steps, 20) in ticks, log1p(ms) to each step (B, steps)."""
        h = self.tokens(events, glob, noised, t)
        return self.head(h).float() * self.step_scale[:, None], self.time_head(h).squeeze(-1).float()

    def tokens(self, events: Tensor, glob: Tensor, noised: Tensor, t: Tensor) -> Tensor:
        ctx = self.stem(self.embed(events)).transpose(1, 2) + self.ctx_pos
        a = t[:, None] * self.freqs
        c = self.level(torch.cat([a.sin(), a.cos()], -1)) + self.glob(glob)
        x = torch.cat([ctx, self.noised(noised[..., None]) + self.step_pos], 1)
        for b in self.blocks:
            x = b(x, c)
        return self.norm(x[:, -self.cfg.steps:])

    def forecast(self, events: Tensor, glob: Tensor) -> tuple[Tensor, Tensor]:
        """The live forecast: one pass from pure noise, quantiles sorted."""
        B = events.shape[0]
        q, dt = self(events, glob, events.new_zeros(B, self.cfg.steps), events.new_ones(B))
        return q.sort(-1).values, dt

    @torch.no_grad()
    def sample(self, events: Tensor, glob: Tensor, n_steps: int = 16) -> Tensor:
        """One joint path per row, in ticks (DDIM; the clean estimate is the mean of the quantiles)."""
        B = events.shape[0]
        x = torch.randn(B, self.cfg.steps, device=events.device)
        ts = torch.linspace(1, 0, n_steps + 1, device=events.device)
        for i in range(n_steps):
            t, s = ts[i].expand(B), ts[i + 1].expand(B)
            q, _ = self(events, glob, torch.zeros_like(x) if i == 0 else x, t)
            x0 = q.mean(-1) / self.step_scale
            a, b = alpha_sigma(t)
            eps = (x - a[:, None] * x0) / b[:, None]
            a, b = alpha_sigma(s)
            x = a[:, None] * x0 + b[:, None] * eps
        return x * self.step_scale


def alpha_sigma(t: Tensor) -> tuple[Tensor, Tensor]:
    """Cosine schedule, variance preserving: t = 0 is clean, t = 1 pure noise."""
    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)


def pinball(q: Tensor, y: Tensor) -> Tensor:
    """(…, 20) quantiles against (…) values -> (…) mean loss over levels, in the units of y."""
    e = y[..., None] - q
    lv = LEVELS.to(q.device)
    return torch.maximum(lv * e, (lv - 1) * e).mean(-1)


def training_loss(model: nn.Module, events: Tensor, glob: Tensor, y: Tensor, log_ms: Tensor, scale: Tensor, p_pure: float = 0.5) -> tuple[Tensor, dict[str, Tensor]]:
    """Pinball loss at a random noise level. `p_pure` of the batch sits at pure noise, the level the
    live forecast uses. Steps are weighted by 1 / scale so near and far steps count alike."""
    B = y.shape[0]
    t = torch.rand(B, device=y.device)
    pure = torch.rand(B, device=y.device) < p_pure
    t = torch.where(pure, torch.ones_like(t), t)
    a, s = alpha_sigma(t)
    x = a[:, None] * (y / scale) + s[:, None] * torch.randn_like(y)
    x = torch.where(pure[:, None], torch.zeros_like(x), x)
    q, dt = model(events, glob, x, t)
    path = (pinball(q, y) / scale).mean(1)
    time = (dt - log_ms).abs().mean(1)
    loss = path.mean() + 0.05 * time.mean()
    return loss, {"pure": path[pure].mean().detach(), "noised": path[~pure].mean().detach(), "time": time.mean().detach()}
