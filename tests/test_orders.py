from datetime import date

import numpy as np
import pytest
import torch
from market import OPEN, TICKER, write_hour

from chud_predictor import backtest, orders
from chud_predictor.backtest import Scenario
from chud_predictor.dataset import build_day
from chud_predictor.model import ModelConfig
from chud_predictor.store import Store
from chud_predictor.strategy import Policy, exit_prices, quotes, score
from chud_predictor.windows import load_hour

CFG = ModelConfig(context=64, steps=8, stride=2, width=32, layers=2, heads=4)
DAY = date(2026, 12, 1)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    p = tmp_path_factory.mktemp("o")
    write_hour(p / "raw")
    build_day(p / "raw", p / "events", DAY)
    assert orders.build_day(p / "raw", p / "events", p / "orders", DAY, jobs=1) == 1
    (w,) = load_hour(p / "raw", OPEN)
    store = Store(p / "events", [DAY], device="cpu")
    return p, w, store, orders.Orders(store, p / "orders", [DAY], CFG.context)


def test_a_label_matches_the_simulator(world):
    """An order sent at one event and left alone fills in the simulator as its label says."""
    _, w, _, _ = world
    e = w.events(1)
    n, checked = e["ts"].size, 0
    for i in range(300, 2000, 50):
        lab = w.order_labels(np.array([i]), np.array([0]), np.array([-1.0]), np.array([20_000]), np.array([400_000]), queue="pessimistic")
        q = np.zeros((n, 2), bool)
        stay = (e["ts"] >= e["ts"][i]) & (e["ts"] <= e["ts"][i] + 600_000)
        if (e["bid"][stay] != e["bid"][i]).any():
            continue                                             # the simulator would move the order
        q[stay, 0] = True
        f = w.simulate(q, data_delay_ms=10, order_delay_ms=10, skip_first_s=0)
        mine = (f["event"] == i) & (f["ts"] <= e["ts"][i] + 1000 + 20_000 + 400_000)
        assert lab["filled"][0] == f["size"][mine].sum()
        assert lab["first"][0] == (f["ts"][mine][0] if mine.any() else -1)
        checked += 1
    assert checked >= 5


def test_labels_line_up_with_the_cache(world):
    _, w, store, o = world
    e = w.events(1)
    assert o.n > 100 and o.c["row"].min() >= CFG.context - 1
    assert torch.equal(store.cols["bid"][o.c["row"]].long(), torch.from_numpy(e["bid"])[o.c["row"]].long())
    fill = o.c["fill"].float() / 255
    assert (fill[..., 0] <= fill[..., 2]).all() and fill.min() >= 0 and fill.max() <= 1
    assert (o.c["share"][:, [0, 1, 4, 5]] == -1).all() and (o.c["share"][:, [2, 3, 6, 7]] >= 0).all()
    assert (o.c["offset"][:, :4] == 0).all() and o.c["offset"][:, 4:].min() == 1
    # Further back fills less.
    assert fill[:, 4:6, -1].mean() < fill[:, :2, -1].mean()
    mark = o.c["mark"].float()
    assert mark.shape[-1] == len(orders.MARKS)
    # Unfilled orders are worth nothing; a fill's settlement value is a payout less a price.
    none = (fill[..., -1] == 0) & o.c["ok"]
    assert (mark[none] == 0).all()
    # Selling into the book after the hold costs about half the spread and the fee, against the mid.
    hit = (fill[..., -1] > 0) & o.c["ok"]
    k5 = orders.MARKS.index(f"{orders.HOLD_S}s")
    gap = (mark[..., k5] - mark[..., -1])[hit]
    assert hit.any() and gap.mean() > 2 and gap.median() > 0


def test_the_model_learns_and_writes_values(world, tmp_path):
    p, w, store, o = world
    torch.manual_seed(0)
    m = orders.OrderModel(orders.encoder("dit", CFG), CFG, width=32)
    x, g, f, fill, mark, ok = orders.batch(store, o, torch.arange(256), CFG)
    assert f.shape == (256, 8, orders.ORDER_FEATURES) and torch.isfinite(f).all()
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    seen = []
    for _ in range(40):
        a, b = m(x, g, f)
        lf, lv = orders.loss_fn(a, b, fill, mark, ok)
        opt.zero_grad()
        (lf + 0.1 * lv).backward()
        opt.step()
        seen.append(lf.item())
    assert seen[-1] < 0.9 * seen[0]

    assert orders.write_values(m.eval(), store, tmp_path, (20, 60), size=512) == 1
    v = np.load(tmp_path / "60" / f"{TICKER}.npz")["value"]
    n = w.events(1)["ts"].size
    assert v.shape == (n, 2, len(orders.GRID) + 1 + len(orders.OFFSETS), len(orders.MARKS)) and np.isnan(v[: CFG.context - 1]).all() and np.isfinite(v[CFG.context - 1:]).all()
    f = np.load(tmp_path / "60" / f"{TICKER}.npz")["fill"]
    assert f.shape == (*v.shape[:-1], len(orders.FILL_MS))
    pols = [Policy("value", -1000, 0), Policy("value", 1000, 0), Policy("value", -1000, 0, exit="best"), Policy("value", -1000, 0, exit="peak", eager=1000),
            Policy("ladder", -1000, 4), Policy("ladder", 1000, 4), Policy("ladder", -1000, 4, exit="peak", fill=2)]
    df = backtest.run(p / "raw", DAY, DAY, pols, [Scenario(30, 30)], jobs=1, values=tmp_path)
    assert df.height == len(pols)
    o = dict(zip(df["policy"], df["orders"], strict=True))
    assert o[pols[1].label] == 0 and o[pols[0].label] > 0 and o[pols[5].label] == 0 and o[pols[4].label] > 0


def test_values_decide_by_place_in_the_queue(world):
    _, w, _, _ = world
    e = w.events(1)
    n = e["ts"].size
    always = np.ones((n, 2), bool)
    kw = {"data_delay_ms": 10, "order_delay_ms": 10, "grid": np.array([0.0, 1.0])}
    ref = w.simulate(always, data_delay_ms=10, order_delay_ms=10)
    same = w.simulate(always, **kw, values=np.zeros((n, 2, 3)))
    assert all(np.array_equal(ref[k], same[k]) for k in ("ts", "side", "size", "placed"))
    # Good to send, worthless once there: orders are pulled again and again.
    churn = w.simulate(always, **kw, values=np.tile(np.array([-5.0, -5.0, 5.0]), (n, 2, 1)))
    assert churn["cancels"] > 2 * ref["cancels"]
    # Never good enough to send.
    assert w.simulate(always, **kw, values=np.zeros((n, 2, 3)), place=1.0)["orders"] == 0
    with pytest.raises(ValueError, match="values"):
        w.simulate(always, **kw, values=np.zeros((n, 2, 2)))


def test_value_policy_needs_a_forecast():
    v = np.zeros((3, 2, 4))
    v[0] = np.nan
    assert quotes(Policy("value"), {"ts": np.arange(3)}, v).tolist() == [[False, False], [True, True], [True, True]]


def test_exit_goes_where_it_is_worth_most_and_stays_put():
    n = 5
    e = {"bid": np.full(n, 500), "ask": np.array([510, 510, 520, 510, 510])}
    fill = np.tile(np.array([0.5, 0.2]), (n, 2, 1))
    value = np.zeros((n, 2, 2))
    value[:, 1] = [-1.0, 4.0]                       # selling at the ask loses, one tick up gains
    value[3, 1] = [1.5, 4.0]                        # one tick up is still the better of the two
    value[4, 1] = [-1.0, -1.0]
    p = exit_prices(e, fill, value)
    assert (p[:, 0] == 0).all()
    assert p[:, 1].tolist() == [480, 480, 470, 480, 0]        # offers at 520, 520, 530, 520, then hold
    value[:, 1] = [3.0, 4.0]
    assert exit_prices(e, fill, value)[0, 1] == 490


def test_holding_limit_sells_at_market_and_pays_the_fee(world):
    _, w, _, _ = world
    e = w.events(1)
    always = np.ones((e["ts"].size, 2), bool)
    f = w.simulate(always, data_delay_ms=10, order_delay_ms=10, max_hold_s=5)
    assert f["taker"].any() and not f["taker"].all()
    # Every resting fill's contracts are gone within the limit plus the order delay.
    pos = np.cumsum(np.where(f["side"] == 0, f["size"], -f["size"]))
    assert abs(pos[-1]) <= 1000
    s = score(w, e, f)
    assert s["fees"] > 0 and s["taker"] > 0


@pytest.mark.parametrize("arch", orders.ARCHS)
def test_every_encoder_learns_and_reloads(world, arch, tmp_path):
    _, _, store, o = world
    torch.manual_seed(0)
    m = orders.OrderModel(orders.encoder(arch, CFG), CFG, width=32)
    x, g, f, fill, mark, ok = orders.batch(store, o, torch.arange(256), CFG)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    seen = []
    for _ in range(30):
        a, b = m(x, g, f)
        assert a.shape == (256, 8, len(orders.FILL_MS)) and b.shape == (256, 8, len(orders.MARKS))
        lf, lv = orders.loss_fn(a, b, fill, mark, ok)
        opt.zero_grad()
        (lf + lv).backward()
        opt.step()
        seen.append(lf.item())
    assert seen[-1] < 0.9 * seen[0]
    full = orders.OrderModel(orders.encoder(arch, CFG), CFG).eval()
    torch.save({"model": full.state_dict(), "trunk_config": CFG.as_dict(), "config": {"arch": arch}}, tmp_path / "m.pt")
    back = orders.load_orders(tmp_path / "m.pt", device="cpu")
    with torch.no_grad():
        assert all(torch.equal(u, v) for u, v in zip(full(x[:4], g[:4], f[:4]), back(x[:4], g[:4], f[:4]), strict=True))


def test_other_horizons_label_train_and_reload(world, tmp_path):
    p, _, store, o = world
    marks_s, hold_s = (0.25, 1), 1
    names = orders.mark_names(marks_s, hold_s)
    assert names == ("0.25s", "1s", "out1")
    assert orders.build_day(p / "raw", p / "events", tmp_path / "o1", DAY, jobs=1, marks_s=marks_s, hold_s=hold_s) == 1
    o1 = orders.Orders(store, tmp_path / "o1", [DAY], CFG.context, names)
    assert o1.c["mark"].shape[-1] == 3 and torch.equal(o1.c["fill"], o.c["fill"])     # the same orders, other marks
    # The 1 s mid mark is the same in both label sets.
    assert torch.equal(o1.c["mark"][..., 1], o.c["mark"][..., orders.MARKS.index("1s")])
    with pytest.raises(ValueError, match="marks"):
        orders.Orders(store, tmp_path / "o1", [DAY], CFG.context)
    m = orders.OrderModel(orders.encoder("mlp", CFG), CFG, width=32, n_marks=len(names))
    x, g, f, *_ = orders.batch(store, o1, torch.arange(64), CFG)
    assert m(x, g, f)[1].shape == (64, 8, 3)


def test_transformer_size_is_configurable():
    small, big = (orders.encoder("transformer", CFG, None, w, n, 4) for w, n in ((32, 1), (64, 2)))
    assert (small.dim, len(small.blocks), big.dim, len(big.blocks)) == (96, 1, 192, 2)
    assert sum(p.numel() for p in small.parameters()) < sum(p.numel() for p in big.parameters())
