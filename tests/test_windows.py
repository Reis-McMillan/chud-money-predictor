from datetime import date, timedelta

import numpy as np
import pytest
from market import CLOSE, OPEN, TICKER, write_hour

from chud_predictor import backtest, dataset
from chud_predictor.backtest import Scenario, summarise
from chud_predictor.strategy import Policy, quotes, score
from chud_predictor.windows import load_hour, to_us

DAY = date(2026, 12, 1)


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    p = tmp_path_factory.mktemp("raw")
    write_hour(p)
    return p


@pytest.fixture(scope="module")
def window(raw):
    (w,) = load_hour(raw, OPEN)
    return w


def test_a_clean_window(window):
    assert window.problem is None and window.ticker == TICKER and window.strike == 65_000 and window.yes_won
    assert (window.open_us, window.close_us) == (to_us(OPEN), to_us(CLOSE))
    e = window.events()
    assert e["underflows"] == 0 and (np.diff(e["ts"]) > 0).all()
    assert (e["bid"] < e["ask"]).all() and (e["bid_size"] > 0).all()
    assert np.array_equal(e["level_price"][:, 0, 0], e["bid"]) and np.array_equal(1000 - e["level_price"][:, 1, 0], e["ask"])
    assert e["flow_buy"].sum() + e["flow_sell"].sum() <= window.trades["size"].sum()


def test_events_match_a_plain_python_rebuild(window):
    b, book, want, last = window.book, ({}, {}), [], None
    for i in range(b["ts"].size):
        lv = book[b["side"][i]]
        lv[b["price"][i]] = b["size"][i] if b["snap"][i] else lv.get(b["price"][i], 0) + b["size"][i]
        if i + 1 < b["ts"].size and b["ts"][i + 1] == b["ts"][i]:
            continue
        yes, no = (max((p for p, q in s.items() if q > 0), default=0) for s in book)
        touch = (yes, book[0].get(yes, 0), 1000 - no, book[1].get(no, 0))
        if touch != last:
            want.append((b["ts"][i], *touch))
            last = touch
    e = window.events()
    assert list(zip(*(e[k].tolist() for k in ("ts", "bid", "bid_size", "ask", "ask_size")), strict=True)) == want


def test_a_cut_market_gives_its_clean_stretches(tmp_path):
    """What is recorded cleanly is kept: up to a sequence gap, on both sides of a reconnect, up to where the recording stops."""
    write_hour(tmp_path, drop=slice(2000, 2003))
    (w,) = load_hour(tmp_path, OPEN)
    assert w.problem is None and w.ticker == TICKER and w.first_us <= w.book["ts"][0] and w.last_us == w.book["ts"][-1] < w.close_us
    assert w.trades["ts"].max() < w.last_us < w.tape["ts"].max()
    start, until = w.bounds(30, 60, 25)
    assert until == w.last_us - 25_000_000 and start == w.open_us + 30_000_000

    write_hour(tmp_path, reconnect_at=3000)
    a, b = load_hour(tmp_path, OPEN)
    assert (a.ticker, b.ticker) == (TICKER, f"{TICKER}@1") and a.problem is None and b.problem is None
    assert a.last_us < b.first_us and b.last_us == b.close_us and b.book["snap"][0] and a.book["ts"][-1] < b.book["ts"][0]
    assert b.trades["ts"].min() >= b.first_us > a.trades["ts"].max()
    whole = dict(zip(*(load_hour_clean(tmp_path).events(1)[k].tolist() for k in ("ts", "bid")), strict=True))
    for w in (a, b):
        e = w.events(1)
        # Once the snapshot's book has changed, each stretch replays the book the whole market had.
        assert all(whole.get(t, p) == p for t, p in zip(e["ts"].tolist()[5:], e["bid"].tolist()[5:], strict=True))

    write_hour(tmp_path, drop=slice(4000, None))
    (w,) = load_hour(tmp_path, OPEN)
    assert w.problem is None and w.last_us < w.close_us

    write_hour(tmp_path, drop=slice(300, None))
    (w,) = load_hour(tmp_path, OPEN)
    assert w.problem == "no usable stretch"


def load_hour_clean(tmp_path):
    clean = tmp_path / "clean"
    write_hour(clean)
    (w,) = load_hour(clean, OPEN)
    return w


def test_missing_trades_are_flagged(tmp_path):
    write_hour(tmp_path)
    next(tmp_path.glob("kalshi_trades/*/*")).unlink()
    assert load_hour(tmp_path, OPEN)[0].problem == "no trades file"
    assert load_hour(tmp_path, OPEN, need_trades=False)[0].problem is None


def test_simulated_fills_are_consistent(window):
    e = window.events(1)
    q = quotes(Policy("always"), e)
    f = window.simulate(q, data_delay_ms=10, order_delay_ms=10, max_pos=50)
    assert f["ts"].size > 0 and (f["size"] <= 1000).all()
    assert (f["ts"] >= f["placed"]).all() and (f["placed"] - e["ts"][f["event"]] == 21_000).all()       # 1 ms rounding + both delays
    assert (f["price"] == np.where(f["side"] == 0, e["bid"][f["event"]], 1000 - e["ask"][f["event"]])).all()
    # A fill happens at a trade, at our price or worse for the taker.
    assert np.isin(f["ts"], window.trades["ts"]).all()
    pos = np.cumsum(np.where(f["side"] == 0, f["size"], -f["size"]))
    assert np.abs(pos).max() <= 5000 + 1000
    none = window.simulate(np.zeros_like(q), data_delay_ms=10, order_delay_ms=10)
    assert none["ts"].size == 0 and none["orders"] == 0
    with pytest.raises(ValueError, match="queue"):
        window.simulate(q, data_delay_ms=10, order_delay_ms=10, queue="lucky")
    with pytest.raises(ValueError, match="signals"):
        window.simulate(q[:-1], data_delay_ms=10, order_delay_ms=10)


def test_exits_only_ever_reduce_the_position(window):
    e = window.events(1)
    buy = np.stack([np.ones(e["ts"].size, bool), np.zeros(e["ts"].size, bool)], 1)
    exits = np.stack([np.zeros_like(e["ask"]), 1000 - e["ask"]], 1)
    f = window.simulate(buy, data_delay_ms=10, order_delay_ms=10, max_pos=50, exits=exits)
    sold = f["side"] == 1
    assert sold.any() and (f["price"][sold] == exits[f["event"][sold], 1]).all()
    assert np.cumsum(np.where(sold, -f["size"], f["size"])).min() >= 0


def test_score_by_hand(window):
    e = window.events(1)
    t = int(e["ts"][100])
    fills = {"ts": np.array([t, t]), "side": np.array([0, 1], np.uint8), "price": np.array([400, 550], np.int32), "size": np.array([1000, 500]), "orders": 2, "cancels": 0, "rejects": 0, "resting": (1, 1)}
    s = score(window, e, fills)
    assert s["settle"] == pytest.approx(10 * 0.60 - 5 * 0.55)          # yes won: the yes pays 1, the no pays 0
    j = np.searchsorted(e["ts"], t + 1_000_000, side="right") - 1
    mid = (e["bid"][j] + e["ask"][j]) / 2000
    assert s["mark1"] == pytest.approx(10 * (mid - 0.40) + 5 * (0.45 - mid))


def test_index_features_never_see_the_future(window):
    ts = window.events()["ts"]
    a = dataset.index_features(window, ts)
    cut = ts[500]
    window.index[window.index_ts > cut - dataset.INDEX_LAG_US] += 1000
    b = dataset.index_features(window, ts)
    window.index[window.index_ts > cut - dataset.INDEX_LAG_US] -= 1000
    assert np.array_equal(a[:501], b[:501]) and not np.array_equal(a[600:], b[600:])


def test_backtest_end_to_end(raw):
    df = backtest.run(raw, DAY, DAY, [Policy("always"), Policy("oracle", horizon=500), Policy("imbalance", 0.3), Policy("index", 1.0)], [Scenario(10, 10), Scenario(50, 50, "random")], jobs=1)
    assert df.height == 8 and set(df["policy"]) == {"always", "oracle 500ms", "imbalance 0.3", "index 1"}
    s = summarise(df)
    assert s.height == 8 and (s["markets"] == 1).all()


def test_build_day_caches_every_event(raw, tmp_path, window):
    info = dataset.build_day(raw, tmp_path, DAY)
    assert info["events"] == window.events()["ts"].size and info["windows"][0]["ticker"] == TICKER
    t = np.load(tmp_path / "date=2026-12-01/t.npy")
    assert np.array_equal(t, (window.events()["ts"] - window.open_us).astype(np.int32))
    assert dataset.build_day(tmp_path / "nothing", tmp_path, DAY) == info                              # served from the cache
    assert dataset.build_day(raw, tmp_path, DAY + timedelta(days=1))["events"] == 0

