from datetime import date

import pytest
import torch
from market import write_hour

from chud_predictor.dataset import build_day
from chud_predictor.model import LEVELS, ModelConfig, QuantileDiT, pinball, training_loss
from chud_predictor.store import Store, tick
from chud_predictor.train import Table, auc

CFG = ModelConfig(context=64, steps=8, stride=2, width=32, layers=2, heads=4)
DAY = date(2026, 12, 1)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    p = tmp_path_factory.mktemp("m")
    write_hour(p / "raw")
    build_day(p / "raw", p / "events", DAY)
    return Store(p / "events", [DAY], device="cpu")


def test_origins_fit_inside_the_market(store):
    i = store.origins(CFG)
    (w,) = store.windows
    assert i.min() >= CFG.context - 1 and i.max() + CFG.steps * CFG.stride < w["stop"]
    t = store.cols["t"][i]
    assert t.min() >= 30e6 and t.max() < 840e6


def test_inputs_ignore_everything_after_the_origin(store):
    i = store.origins(CFG)[[100, 900]]
    x, g = store.inputs(i, CFG)
    assert x.shape == (2, CFG.channels, CFG.context) and g.shape == (2, CFG.globals) and torch.isfinite(x).all() and torch.isfinite(g).all()
    saved = {k: v.clone() for k, v in store.cols.items()}
    for v in store.cols.values():
        v[i[0] + 1:] = 7
    x2, g2 = store.inputs(i, CFG)
    store.cols = saved
    assert torch.equal(x[0], x2[0]) and torch.equal(g[0], g2[0]) and not torch.equal(x[1], x2[1])


def test_targets_are_future_mid_changes_in_ticks(store):
    i = store.origins(CFG)[[10]]
    y, ms = store.targets(i, CFG)
    k = int(i) + 3 * CFG.stride
    assert y[0, 2] == pytest.approx(float((store.mid(torch.tensor([k])) - store.mid(i)) / tick(store.mid(i))))
    assert (torch.diff(ms[0]) >= 0).all()
    assert tick(torch.tensor([50.0, 100.0, 500.0, 905.0])).tolist() == [1, 10, 10, 1]


def test_the_stem_is_causal():
    m = QuantileDiT(CFG)
    x = torch.randn(1, CFG.channels, CFG.context)
    # GroupNorm(1) pools over time, which is fine inside the past-only context but hides leaks here.
    for d in m.stem:
        d.norm = torch.nn.Identity()
    a = m.stem(m.embed(x))
    x[:, :, 40:] += 1
    b = m.stem(m.embed(x))
    assert torch.equal(a[..., :5], b[..., :5]) and not torch.equal(a[..., 5:], b[..., 5:])


def test_forecast_and_sample_shapes(store):
    m = QuantileDiT(CFG, torch.full((CFG.steps,), 2.0)).eval()
    torch.nn.init.normal_(m.head.weight, std=0.1)
    x, g = store.inputs(store.origins(CFG)[:5], CFG)
    q, dt = m.forecast(x, g)
    assert q.shape == (5, CFG.steps, 20) and (torch.diff(q, dim=-1) >= 0).all() and dt.shape == (5, CFG.steps)
    assert torch.equal(q, m.forecast(x, g)[0])                         # pure noise is deterministic
    assert m.sample(x, g, 4).shape == (5, CFG.steps) and torch.isfinite(m.sample(x, g, 4)).all()


def test_pinball_is_minimised_by_the_quantiles():
    y = torch.randn(200_000)
    q = torch.quantile(y, LEVELS)
    best = pinball(q.expand(y.numel(), -1), y).mean()
    assert best < pinball((q * 1.2).expand(y.numel(), -1), y).mean() and best < pinball((q + 0.1).expand(y.numel(), -1), y).mean()
    assert pinball(torch.zeros(1, 20), torch.tensor([2.0])).item() == pytest.approx(1.0)


def test_a_few_steps_of_training_reduce_the_loss(store):
    torch.manual_seed(0)
    i = store.origins(CFG)
    y, ms = store.targets(i[:256], CFG)
    x, g = store.inputs(i[:256], CFG)
    scale = y.std(0).clamp_min(0.05)
    m = QuantileDiT(CFG, scale)
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    losses = []
    for _ in range(40):
        loss, _ = training_loss(m, x, g, y, ms, scale)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert sum(losses[-5:]) < 0.8 * sum(losses[:5])


def test_table_and_auc(store):
    i = store.origins(CFG)
    t = Table(store, i, CFG, n=20_000)
    assert t(store, i[:7]).shape == (7, CFG.steps, 20)
    s, lab = torch.tensor([0.1, 0.4, 0.35, 0.8]), torch.tensor([False, False, True, True])
    assert auc(s, lab) == pytest.approx(0.75) and auc(torch.zeros(4), lab) == pytest.approx(0.5)
