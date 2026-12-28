from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
import torch
from market import OPEN, write_coinbase, write_hour

from chud_predictor import coinbase
from chud_predictor.coinbase import Quotes
from chud_predictor.dataset import EXTRAS, add_extras, build_day, extra_columns
from chud_predictor.model import ModelConfig
from chud_predictor.store import Store, pack, unpack
from chud_predictor.windows import US, load_hour

DAY = date(2026, 12, 1)
ALL = ("seen", "flow", "spot", "perp")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    p = tmp_path_factory.mktemp("x")
    write_hour(p / "raw")
    write_coinbase(p / "raw", outage=(300, 400))
    for name in ("spot", "perp"):
        assert coinbase.build_day(p / "raw", p / "coinbase", name, DAY) > 10_000
        assert coinbase.build_day(p / "raw", p / "coinbase", name, DAY) == 0
    build_day(p / "raw", p / "events", DAY)
    add_extras(p / "raw", p / "coinbase", p / "events", DAY)
    return p


def extras(root, w=None, spot=None, perp=None):
    w = w or load_hour(root / "raw", OPEN)[0]
    e = w.events(1)
    q = [x or Quotes.load(root / "coinbase", n, OPEN) for x, n in ((spot, "spot"), (perp, "perp"))]
    return e, extra_columns(w, e["ts"], (e["flow_buy"], e["flow_sell"]), *q)


def test_quotes_are_in_order_and_never_crossed(root):
    q = Quotes.load(root / "coinbase", "spot", OPEN)
    assert (np.diff(q.recv) >= 0).all() and (np.abs(q.touch) <= 0.5).all() and (np.abs(q.near) <= 0.5).all()
    i, age = q.at(np.array([q.recv[0] - 1, q.recv[5], q.recv[-1] + 7]))
    assert age[0] > US * 1e6 and i[2] == q.recv.size - 1 and age[2] == 7
    assert Quotes.load(root / "nothing", "spot", OPEN).at(np.array([5]))[1][0] > US


def test_the_cache_holds_the_same_columns(root):
    e, x = extras(root)
    for k, (dtype, shape) in EXTRAS.items():
        got = np.load(root / "events" / f"date={DAY}" / f"{k}.npy")
        assert got.dtype == dtype and got.shape == (e["ts"].size, *shape) and np.array_equal(got, x[k]) and np.isfinite(got).all()


def test_nothing_that_arrives_later_is_seen(root):
    (w,) = load_hour(root / "raw", OPEN)
    e, a = extras(root, w)
    k = np.searchsorted(e["ts"], w.open_us + 500 * US)
    now = w.received(e["ts"])[k]
    spot, perp = (Quotes.load(root / "coinbase", n, OPEN) for n in ("spot", "perp"))
    for q in (spot, perp):
        late = q.recv > now
        q.mid, q.touch, q.near = q.mid.copy(), q.touch.copy(), q.near.copy()
        q.mid[late] *= 2
        q.touch[late] = q.near[late] = 0.5
    w.index = np.where(w.index_recv > now, 2 * w.index, w.index)
    late = w.trades["ts"] >= e["ts"][k] + 1000
    w.trades["size"] = np.where(late, 5 * w.trades["size"], w.trades["size"])
    _, b = extras(root, w, spot, perp)
    assert a.keys() == b.keys()
    for c in a:
        assert np.array_equal(a[c][: k + 1], b[c][: k + 1]), c
        assert c == "live" or not np.array_equal(a[c][k + 1:], b[c][k + 1:]), c


def test_values_by_hand(root):
    (w,) = load_hour(root / "raw", OPEN)
    e, x = extras(root, w)
    q = Quotes.load(root / "coinbase", "spot", OPEN)
    k = int(np.searchsorted(e["ts"], w.open_us + 600 * US))
    now = w.received(e["ts"])[k]
    mid = q.mid[q.recv <= now][-1]
    assert x["spot"][k, 0] == pytest.approx(1e4 * np.log(mid / w.strike), rel=2e-3)
    assert x["spot"][k, 2] == pytest.approx(1e4 * np.log(mid / q.mid[q.recv <= now - US][-1]), rel=2e-3, abs=1e-4)
    t = w.trades
    recent = (t["ts"] < e["ts"][k] + 1000) & (t["ts"] >= e["ts"][k] + 1000 - 5 * US)
    assert x["flow_long"][k, 0] == pytest.approx(np.log1p(t["size"][recent & t["taker_yes"]].sum() / 100), rel=1e-3)
    assert np.expm1(x["flow"].astype(float)).sum() == pytest.approx((e["flow_buy"].sum() + e["flow_sell"].sum()) / 100, rel=1e-2)
    r = [1e4 * np.log(w.index[w.index_recv <= now - s * US][-1] / w.index[w.index_recv <= now - (s + 1) * US][-1]) for s in range(60)]
    assert x["vol"][k, 0] == pytest.approx(np.sqrt(np.mean(np.square(r))), rel=0.15)


def test_an_outage_switches_coinbase_off(root):
    (w,) = load_hour(root / "raw", OPEN)
    e, x = extras(root, w)
    s = (e["ts"] - w.open_us) / US
    assert x["live"][(s > 60) & (s < 299)].all() and x["live"][s > 465].all()
    off = (s > 304) & (s < 400)
    assert off.any() and not x["live"][off].any() and not x["spot"][off].any() and not x["perp"][off].any()


def test_bytes_hold_level_prices(root):
    price = torch.tensor([[950, 949, 823, 820, 110, 0], [60, 59, 1, 0, 0, 0]], dtype=torch.int16)
    got = unpack(pack(price), price[:, 0])
    assert got[1].tolist() == [60, 59, 1, 0, 0, 0] and got[0, :3].tolist() == [950, 949, 823]
    assert (got[0, 3:] - price[0, 3:]).abs().max() <= 5
    s = Store(root / "events", [DAY], device="cpu")
    lp, ls = s.levels(torch.arange(s.n))
    d = root / "events" / f"date={DAY}"
    assert np.array_equal(lp.numpy(), np.load(d / "level_price.npy"))
    size = np.load(d / "level_size.npy")
    assert np.array_equal(ls[:, :, 0].numpy(), size[:, :, 0]) and np.abs(ls.numpy() - size).max() <= 0.026


@pytest.mark.parametrize("names", [(), ("seen",), ("seen", "flow"), ("spot",), ALL])
def test_the_model_gets_what_it_counts_on(root, names):
    cfg = ModelConfig.with_inputs(names, context=64, steps=8, stride=2)
    s = Store(root / "events", [DAY], device="cpu", extras=cfg.extras)
    i = s.origins(cfg)[[100, 900]]
    x, g = s.inputs(i, cfg)
    assert x.shape == (2, cfg.channels, 64) and g.shape == (2, cfg.globals) and torch.isfinite(x).all() and torch.isfinite(g).all()
    for v in s.cols.values():
        v[i[0] + 1:] = 7
    x2, g2 = s.inputs(i, cfg)
    assert torch.equal(x[0], x2[0]) and torch.equal(g[0], g2[0])
    with pytest.raises(ValueError, match="unknown"):
        ModelConfig.with_inputs(("news",))


def test_receive_times_survive_a_late_stamped_snapshot(root):
    (w,) = load_hour(root / "raw", OPEN)
    w.book["ts"] = w.book["ts"].copy()
    w.book["ts"][w.book["snap"]] = w.book["ts"][30] + 5
    e = w.events(1)
    late = w.received(e["ts"]) - e["ts"]
    assert late.min() >= 0 and late.max() < US / 2


def test_binance_quotes_take_prices_from_the_ticker_and_depth_from_the_band(tmp_path):
    """The ticker's `ts` is its arrival; the book is a band, stored as a snapshot and then updates."""
    stamp, rows, ticks = pl.Datetime("us"), [], []
    at = lambda ms: OPEN + timedelta(milliseconds=ms)  # noqa: E731
    bid = 50_000.0
    for n, ms in enumerate(range(0, 60_000, 100)):
        # Depth events reach us 60 ms after the exchange's time. The first is the band: levels $2 and $100 from the touch.
        levels = [("bid", bid, 2.0), ("bid", bid - 2.0, 3.0), ("bid", bid - 100.0, 9.0), ("offer", bid + 0.01, 1.0), ("offer", bid + 100.0, 9.0)] if n == 0 else [("bid", bid, 2.0 + n % 3)]
        if n == 300:
            levels.append(("bid", bid - 2.0, 0.0))                          # that level goes
        rows += [(s, "snapshot" if n == 0 else "update", p, q, n, at(ms + 60), at(ms)) for s, p, q in levels]
        ticks += [(bid, bid + 0.01, 2.0 + n % 3, 1.0, 10 * n + k, at(ms + 20 * k + 5), at(ms + 20 * k + 5)) for k in range(5)]
    book = pl.DataFrame(rows, schema={"side": pl.Utf8, "kind": pl.Utf8, "price": pl.Float64, "size": pl.Float64, "sequence_num": pl.Int64, "received_at": stamp, "ts": stamp}, orient="row")
    tick = pl.DataFrame(ticks, schema={"best_bid": pl.Float64, "best_ask": pl.Float64, "best_bid_qty": pl.Float64, "best_ask_qty": pl.Float64, "update_id": pl.Int64, "received_at": stamp, "ts": stamp}, orient="row")
    for name, df in (("binance_book_live", book), ("binance_ticker_live", tick)):
        path = tmp_path / "raw" / name / "date=2026-12-01/05.parquet"
        path.parent.mkdir(parents=True)
        df.with_columns(pl.col("received_at", "ts").dt.replace_time_zone("UTC")).write_parquet(path)
    assert coinbase.build_day(tmp_path / "raw", tmp_path / "q", "binance", DAY) >= len(ticks)
    d = pl.read_parquet(tmp_path / "q/binance/date=2026-12-01/05.parquet")
    assert d["recv"].is_sorted()
    first, last = d.row(100, named=True), d.row(-1, named=True)
    assert (last["bid"], last["ask"]) == (50_000.0, 50_000.01)
    # Within 1 bp ($5) of the mid: the best bid and, until it goes, the level $2 below it. The $100 levels are never near.
    assert first["bid1"] - first["bid_size"] in (3.0, 2.0, 4.0, 1.0, 5.0) and first["bid1"] >= 5.0
    assert last["bid1"] <= 4.0 and last["bid5"] == last["bid1"] and last["ask1"] == 1.0
    q = Quotes.load(tmp_path / "q", "binance", OPEN)
    assert q.mid.size == d.height and abs(q.mid[-1] - 50_000.005) < 1e-6
