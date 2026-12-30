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
from chud_predictor.strategy import Policy, exit_prices, plan_sizes, quotes, score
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


# -- sized orders -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sized(world, tmp_path_factory):
    p, w, store, _ = world
    out = tmp_path_factory.mktemp("sized")
    assert orders.build_day(p / "raw", p / "events", out, DAY, jobs=1, max_size=orders.MAX_SIZE) == 1
    return orders.Orders(store, out, [DAY], CFG.context)


def test_a_small_sized_label_is_the_plain_one(world):
    """One piece, sold at a best bid that can take it: the piecewise, book-walking value is the old mark."""
    _, w, _, _ = world
    e = w.events(1)
    ev = np.arange(300, 3000, 7)
    side, share, delay = np.zeros(ev.size, np.uint8), np.full(ev.size, -1.0, np.float32), np.full(ev.size, 20_000)
    kw = {"queue": "pessimistic", "size": 0.01}
    r = w.order_labels(ev, side, share, delay, np.array(orders.FILL_MS) * 1000, **kw, stack=np.zeros(ev.size), marks_us=np.array(orders.MARKS_S) * 1_000_000,
                       sale_us=orders.HOLD_S * 1_000_000 + orders.OUT_DELAY_US, clip=orders.CLIP)
    old = orders.marks(w, e, r["first"], side, e["bid"][ev])
    hit = r["filled"].reshape(ev.size, -1)[:, -1] > 0
    assert hit.sum() > 20 and np.allclose(r["value"].reshape(ev.size, -1)[hit], old[hit], atol=1e-3)
    assert (r["value"].reshape(ev.size, -1)[~hit] == 0).all()
    # A large order fills less of itself and, sold into the same bids, is worth less per contract.
    big = w.order_labels(ev, side, share, delay, np.array(orders.FILL_MS) * 1000, queue="pessimistic", size=400.0, stack=np.zeros(ev.size),
                         marks_us=np.array(orders.MARKS_S) * 1_000_000, sale_us=orders.HOLD_S * 1_000_000 + orders.OUT_DELAY_US, clip=orders.CLIP)
    both = hit & (big["filled"].reshape(ev.size, -1)[:, -1] > 0)
    assert (big["filled"].reshape(ev.size, -1)[:, -1] / 40_000 <= r["filled"].reshape(ev.size, -1)[:, -1] + 1e-9).all()
    assert big["value"].reshape(ev.size, -1)[both, -1].mean() < r["value"].reshape(ev.size, -1)[both, -1].mean()
    behind = w.order_labels(ev, side, share, delay, np.array(orders.FILL_MS) * 1000, queue="pessimistic", size=400.0, stack=np.full(ev.size, 1500.0),
                            marks_us=np.array(orders.MARKS_S) * 1_000_000, sale_us=orders.HOLD_S * 1_000_000 + orders.OUT_DELAY_US, clip=orders.CLIP)
    assert (behind["value"].reshape(ev.size, -1)[both, -1] <= big["value"].reshape(ev.size, -1)[both, -1] + 1e-6).all()
    assert np.array_equal(behind["filled"], big["filled"])


def test_sized_labels_carry_sizes_and_stacks(sized):
    c = sized.c
    assert sized.sized and c["size"].min() >= 1 and c["size"].max() <= orders.MAX_SIZE and c["size"].float().median() < 60
    assert (c["stack"][:, :4] == 0).all() and c["stack"][:, 4:].max() > orders.MAX_SIZE and (c["stack"][:, 4:] == 0).float().mean() > 0.3
    fill = c["fill"].float() / 255
    small, large = c["size"] <= 10, c["size"] >= 200
    assert fill[..., -1][small & c["ok"]].mean() > fill[..., -1][large & c["ok"]].mean()


def test_a_sized_model_plans_and_the_plan_replays(world, sized, tmp_path):
    p, w, store, _ = world
    torch.manual_seed(0)
    m = orders.OrderModel(orders.encoder("mlp", CFG), CFG, width=32, n_features=orders.SIZED_FEATURES)
    x, g, f, fill, mark, ok, n = orders.batch(store, sized, torch.arange(256), CFG, with_size=True)
    assert f.shape == (256, 8, orders.SIZED_FEATURES) and torch.isfinite(f).all() and torch.equal(n, sized.c["size"][:256].float())
    a, b = m(x, g, f)
    assert all(torch.equal(u, v) for u, v in zip((a, b), m.head(m.encode(x, g), f), strict=True))
    ev = orders.evaluate(m, store, sized, torch.arange(512), CFG, size=256)
    assert "size<=10" in ev["value"][orders.MARKS[-1]] and np.isfinite(ev["gain"])
    with pytest.raises(ValueError, match="sized"):
        orders.write_plans(orders.OrderModel(orders.encoder("mlp", CFG), CFG, width=32), store, tmp_path)
    # An untrained head values nothing, so make it like everything: a bias on the value outputs.
    with torch.no_grad():
        m.out.bias[len(orders.FILL_MS):] = 1.0
    assert orders.write_plans(m.eval(), store, tmp_path, 60, size=512) == 1 and orders.write_plans(m, store, tmp_path, 60, size=512) == 0
    z = np.load(tmp_path / "60" / f"{TICKER}.npz")
    nev, caps = w.events(1)["ts"].size, list(orders.SIZES)
    assert z["size"].shape == (nev, 2, len(caps), orders.LEVELS) and z["exit_fill"].shape == (nev, 2, len(orders.EXIT_SIZES), orders.LEVELS)
    live = z["size"][CFG.context - 1:]
    assert (z["size"][: CFG.context - 1] == 0).all() and np.isnan(z["exit_value"][: CFG.context - 1]).all() and np.isfinite(z["exit_value"][CFG.context - 1:]).all()
    # Every value is positive, so every price gets the largest size its cap allows.
    assert all((live[:, :, c] == cap).mean() > 0.95 for c, cap in enumerate(caps))
    assert (z["gain"][CFG.context - 1:] > 0).mean() > 0.95

    plan = {k: z[k] for k in z.files}
    one, four = Policy("sized", cap=10, levels=1, exit="best"), Policy("sized", cap=100, levels=4, exit="peak", max_pos=1000)
    assert plan_sizes(one, plan).shape == (nev, 2, 1) and plan_sizes(four, plan).max() == 100
    assert (plan_sizes(Policy("sized", 1e9, cap=10), plan) == 0).all()
    pols = [one, four, Policy("sized", cap=100, levels=4, exit="best", max_pos=1000), Policy("sized", 1e9, cap=10), Policy("always")]
    df = backtest.run(p / "raw", DAY, DAY, pols, [Scenario(30, 30, max_hold_s=5)], jobs=1, values=tmp_path)
    got = {r["policy"]: r for r in df.to_dicts()}
    assert df.height == len(pols) and got[pols[3].label]["orders"] == 0
    assert got[four.label]["contracts"] > got[one.label]["contracts"] > 0 and got[four.label]["capital"] > got[one.label]["capital"] > 0
    assert got[four.label]["level1"] + got[four.label]["level2"] + got[four.label]["level3"] > 0 and got[one.label]["level1"] == 0
    assert backtest.summarise(df).height == len(pols)


def test_one_level_of_the_ladder_is_the_single_order_replay(world):
    _, w, _, _ = world
    n = w.events(1)["ts"].size
    always = np.ones((n, 2), bool)
    for queue in ("pessimistic", "matched"):
        a = w.simulate(always, data_delay_ms=10, order_delay_ms=10, size=10, max_pos=10_000, queue=queue)
        b = w.simulate_ladder(np.full((n, 2, 1), 10.0), data_delay_ms=10, order_delay_ms=10, max_pos=10_000, queue=queue, topup=2.0)
        assert a["size"].size > 50 and all(np.array_equal(a[k], b[k]) for k in ("ts", "side", "price", "size", "placed"))
        assert (b["level"] == 0).all() and (b["order"] == 1000).all()


def test_live_labels_add_the_resting_exit_and_a_cut_market_is_labelled_per_stretch(world, tmp_path):
    p, w, store, _ = world
    names = orders.mark_names(exit=True)
    assert orders.build_day(p / "raw", p / "events", tmp_path / "live", DAY, jobs=1, live=True) == 1
    o = orders.Orders(store, tmp_path / "live", [DAY], CFG.context, names)
    fill, mark, ok = o.c["fill"].float() / 255, o.c["mark"].float(), o.c["ok"]
    assert mark.shape[-1] == len(names) == len(orders.MARKS) + 1 and (o.c["delay"] < orders.LIVE_DELAY_MS[1] * 1000).all()
    assert (mark[(fill[..., -1] == 0) & ok] == 0).all()
    # Leaving through a resting bid first is worth more on average than selling everything into the book, and never
    # more than the spread it could earn plus the largest move.
    hit = (fill[..., -1] > 0) & ok
    assert mark[..., -1][hit].mean() > mark[..., -2][hit].mean() + 5 and mark[..., -1].abs().max() <= orders.CLIP

    # The same market cut by a reconnect: two stretches, each cached and labelled on its own rows, none too near a cut.
    write_hour(tmp_path / "raw", reconnect_at=3000)
    build_day(tmp_path / "raw", tmp_path / "events", DAY)
    assert orders.build_day(tmp_path / "raw", tmp_path / "events", tmp_path / "cut", DAY, jobs=1, live=True) == 2
    a, b = load_hour(tmp_path / "raw", OPEN)
    z = np.load(tmp_path / "cut" / f"date={DAY}.npz")
    assert z["markets"].tolist() == [TICKER, f"{TICKER}@1"]
    na = a.events(1)["ts"].size
    ts = np.concatenate([a.events(1)["ts"], b.events(1)["ts"]])[z["row"]]
    first = z["row"] < na
    assert first.any() and (~first).any() and ts[first].max() < a.last_us - orders.LABEL_TAIL_S * 1_000_000 and ts[~first].min() >= b.first_us


def test_the_order_cap_stops_entries_but_not_exits(world):
    _, w, _, _ = world
    e = w.events(1)
    always = np.ones((e["ts"].size, 2), bool)
    free, capped = (w.simulate(always, data_delay_ms=1, order_delay_ms=2, max_hold_s=5, max_orders=n) for n in (0, 20))
    assert free["entries"] > 20 and capped["entries"] == 20 and capped["orders"] >= 20
    pos = np.cumsum(np.where(capped["side"] == 0, capped["size"], -capped["size"]))
    assert pos[-1] == 0 and capped["size"].sum() < free["size"].sum()
