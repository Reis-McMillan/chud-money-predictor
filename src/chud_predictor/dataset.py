"""Touch events of every usable market, cached as flat arrays per day and held on the GPU for training.

One row is one touch event: the book after a millisecond that changed the best bid or ask. Everything in
a row is known at that event. The extra columns (`EXTRAS`: trade flow, index, Coinbase) use outside data only
once the recorder had it: a value counts if it arrived no later than the event's own messages did. The
older `index` column instead reads BRTI `INDEX_LAG_US` early, which is a little optimistic in the slow tail.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .coinbase import Quotes
from .windows import US, Window, iter_hours, load_hour

log = logging.getLogger(__name__)

DEPTH = 10
INDEX_LAG_US = 20_000
INDEX_LOOKBACK_S = (1, 5, 30)
#: dtype and trailing shape per cached column
COLUMNS: dict[str, tuple[str, tuple[int, ...]]] = {
    "t": ("int32", ()),                         # µs since the market opened
    "bid": ("int16", ()), "ask": ("int16", ()),  # $0.001
    "level_price": ("int16", (2, DEPTH)),       # own side's price, 0 where there is no level
    "level_size": ("float16", (2, DEPTH)),      # log1p(contracts)
    "index": ("float16", (1 + len(INDEX_LOOKBACK_S),)),  # BRTI vs strike and its recent returns, in basis points
}


SPOT_LOOKBACK_US = (200_000, 1 * US, 5 * US, 30 * US)
PERP_LOOKBACK_US = (200_000, 1 * US, 5 * US)
FLOW_WINDOWS_US = (5 * US, 60 * US)
VOL_WINDOWS_S = (60, 300)
STALE_US = 3 * US             # a Coinbase quote older than this is treated as missing
#: Columns computed after the events, by `add_extras`. Returns and distances in basis points.
EXTRAS: dict[str, tuple[str, tuple[int, ...]]] = {
    "flow": ("float16", (2,)),                  # log1p(contracts) takers bought and sold since the previous event
    "flow_long": ("float16", (4,)),             # the same over the last 5 s and 60 s
    "index_seen": ("float16", (1 + len(INDEX_LOOKBACK_S),)),  # as `index`, by arrival
    "vol": ("float16", (2,)),                   # BRTI volatility per root second over the last 60 s and 300 s
    "spot": ("float16", (9,)),                  # mid vs strike; returns; mid vs BRTI; size shares at the touch, 1 and 5 bp
    "perp": ("float16", (6,)),                  # returns; change of its premium to spot over a minute; touch and 5 bp share
    "live": ("uint8", (2,)),                    # are the spot and futures columns filled
}


def _bp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 1e4 * np.log(a / b)


def extra_columns(w: Window, ts: np.ndarray, flow: tuple[np.ndarray, np.ndarray], spot: Quotes, perp: Quotes) -> dict[str, np.ndarray]:
    now = w.received(ts)
    out: dict[str, np.ndarray] = {"flow": np.log1p(np.stack(flow, 1) / 100)}
    # Trades by the exchange's clock, like the book changes they cause: both come over one connection.
    tr = w.tape or w.trades                                       # a stretch of a cut market still knows the trades before it
    tape = np.stack([np.concatenate([[0], np.cumsum(np.where(side, tr["size"], 0))]) for side in (tr["taker_yes"], ~tr["taker_yes"])], 1)
    upto = np.searchsorted(tr["ts"], ts + 1000, side="left")
    out["flow_long"] = np.log1p(np.concatenate([tape[upto] - tape[np.searchsorted(tr["ts"], ts + 1000 - k, side="left")] for k in FLOW_WINDOWS_US], 1) / 100)

    # Newest value first seen, in order of arrival.
    o = np.argsort(w.index_recv, kind="stable")
    o = o[w.index_ts[o] >= np.maximum.accumulate(w.index_ts[o])]
    recv, value = w.index_recv[o], w.index[o]

    def index(t: np.ndarray) -> np.ndarray:
        return value[np.maximum(np.searchsorted(recv, t, side="right") - 1, 0)]

    brti = index(now)
    out["index_seen"] = np.stack([_bp(brti, w.strike), *(_bp(brti, index(now - s * US)) for s in INDEX_LOOKBACK_S)], 1)
    grid = np.arange(recv[0], now[-1] + US, US)                                  # squared one-second returns
    sq = np.concatenate([[0, 0], np.cumsum(_bp(index(grid[1:]), index(grid[:-1])) ** 2)])     # sq[k + 1]: up to grid[k]
    k = np.searchsorted(grid, now, side="right")
    out["vol"] = np.stack([np.sqrt((sq[k] - sq[np.maximum(k - s, 1)]) / np.clip(k - 1, 1, s)) for s in VOL_WINDOWS_S], 1)

    live = []
    i, age = spot.at(now)
    past, pold = spot.at(now - SPOT_LOOKBACK_US[-1])
    ok = (age < STALE_US) & (pold < STALE_US)
    if ok.any():
        m = spot.mid[i]
        cols = [_bp(m, w.strike), *(_bp(m, spot.mid[spot.at(now - s)[0]]) for s in SPOT_LOOKBACK_US), _bp(m, brti), spot.touch[i], spot.near[i, 0], spot.near[i, 1]]
        out["spot"] = np.stack(cols, 1) * ok[:, None]
    else:
        out["spot"] = np.zeros((ts.size, 9))
    live.append(ok)
    i, age = perp.at(now)
    j, old = perp.at(now - 60 * US)
    k_, kold = spot.at(now - 60 * US)
    ok = ok & (age < STALE_US) & (old < STALE_US) & (kold < STALE_US)
    if ok.any():
        m = perp.mid[i]
        premium = _bp(m, spot.mid[spot.at(now)[0]]) - _bp(perp.mid[j], spot.mid[k_])
        cols = [*(_bp(m, perp.mid[perp.at(now - s)[0]]) for s in PERP_LOOKBACK_US), premium, perp.touch[i], perp.near[i, 1]]
        out["perp"] = np.stack(cols, 1) * ok[:, None]
    else:
        out["perp"] = np.zeros((ts.size, 6))
    live.append(ok)
    out["live"] = np.stack(live, 1)
    return {c: np.clip(v, -6e4, 6e4).astype(EXTRAS[c][0]) for c, v in out.items()}


def index_features(w: Window, ts: np.ndarray) -> np.ndarray:
    now = ts - INDEX_LAG_US

    def at(t: np.ndarray) -> np.ndarray:
        return w.index[np.maximum(np.searchsorted(w.index_ts, t, side="right") - 1, 0)]

    v = at(now)
    cols = [np.log(v / w.strike)] + [np.log(v / at(now - s * US)) for s in INDEX_LOOKBACK_S]
    return (np.stack(cols, axis=1) * 1e4).astype(np.float16)


def columns(w: Window, e: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "t": (e["ts"] - w.open_us).astype(np.int32), "bid": e["bid"].astype(np.int16), "ask": e["ask"].astype(np.int16),
        "level_price": e["level_price"].astype(np.int16), "level_size": np.log1p(e["level_size"] / 100).astype(np.float16),
        "index": index_features(w, e["ts"]),
    }


def _hour(raw: Path, hour: datetime) -> tuple[list[tuple[dict, dict[str, np.ndarray]]], dict[str, int]]:
    out, skipped = [], {}
    for w in load_hour(raw, hour, need_trades=False):
        if w.problem is None and (w.index_ts.size == 0 or not np.isfinite(w.strike)):
            w.problem = "no index or strike"
        if w.problem is None and np.diff(w.index_ts).max(initial=0) > 10 * US:
            w.problem = "index outage"
        if w.problem:
            skipped[w.problem] = skipped.get(w.problem, 0) + 1
            continue
        c = columns(w, w.events(DEPTH))
        out.append(({"ticker": w.ticker, "open_us": w.open_us, "n": int(c["t"].size), "strike": w.strike, "yes_won": bool(w.yes_won)}, c))
    return out, skipped


def build_day(raw: Path, out: Path, day: date) -> dict:
    d = out / f"date={day}"
    meta = d / "meta.json"
    if meta.exists():
        return json.loads(meta.read_text())
    d.mkdir(parents=True, exist_ok=True)
    parts, skipped = [], {}
    for h in iter_hours(raw, day, day):
        got, sk = _hour(raw, h)
        parts += got
        for k, v in sk.items():
            skipped[k] = skipped.get(k, 0) + v
    for name, (dtype, shape) in COLUMNS.items():
        arr = np.concatenate([c[name] for _, c in parts]) if parts else np.zeros((0, *shape), dtype)
        np.save(d / f"{name}.npy", arr.astype(dtype))
    info = {"day": str(day), "windows": [m for m, _ in parts], "skipped": skipped, "events": sum(m["n"] for m, _ in parts)}
    tmp = meta.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    os.replace(tmp, meta)
    return info


def extend_day(raw: Path, out: Path, day: date) -> dict:
    """Append to a day already built the windows the loader finds now and the cache lacks: the clean stretches of markets
    cut by a reconnect. Rows already cached keep their place, so labels made against them still fit. The extra columns are
    rebuilt for the whole day, which also checks that every cached market still has the events it had."""
    d = out / f"date={day}"
    meta = json.loads((d / "meta.json").read_text())
    have = {m["ticker"] for m in meta["windows"]}
    parts = [p for h in iter_hours(raw, day, day) for p in _hour(raw, h)[0] if p[0]["ticker"] not in have]
    if not parts:
        return {"day": str(day), "added": 0, "events": 0}
    for name, (dtype, _) in COLUMNS.items():
        tmp = d / f"{name}.tmp.npy"
        np.save(tmp, np.concatenate([np.load(d / f"{name}.npy"), *(c[name].astype(dtype) for _, c in parts)]))
    for name in COLUMNS:
        os.replace(d / f"{name}.tmp.npy", d / f"{name}.npy")
    add = sum(m["n"] for m, _ in parts)
    meta["windows"] += [m for m, _ in parts]
    meta["events"] += add
    tmp = d / "meta.tmp"
    tmp.write_text(json.dumps(meta))
    os.replace(tmp, d / "meta.json")
    (d / "extras.json").unlink(missing_ok=True)
    return {"day": str(day), "added": len(parts), "events": add}


def add_extras(raw: Path, coinbase: Path, out: Path, day: date) -> dict:
    """The `EXTRAS` columns of a day already built, row for row with its events. Needs trades."""
    d = out / f"date={day}"
    path = d / "extras.json"
    if path.exists():
        return json.loads(path.read_text())
    meta = json.loads((d / "meta.json").read_text())
    want = {m["ticker"]: m["n"] for m in meta["windows"]}
    got: dict[str, dict[str, np.ndarray]] = {}
    no_trades = 0
    for h in iter_hours(raw, day, day):
        ws = [w for w in load_hour(raw, h, need_trades=False) if w.ticker in want]
        if not ws:
            continue
        spot, perp = Quotes.load(coinbase, "spot", h), Quotes.load(coinbase, "perp", h)
        for w in ws:
            e = w.events(1)
            if e["ts"].size != want[w.ticker]:
                raise ValueError(f"{w.ticker}: {e['ts'].size} events, {want[w.ticker]} cached; rebuild {day}")
            no_trades += w.trades["ts"].size == 0
            got[w.ticker] = extra_columns(w, e["ts"], (e["flow_buy"], e["flow_sell"]), spot, perp)
    for name, (dtype, shape) in EXTRAS.items():
        np.save(d / f"{name}.npy", np.concatenate([got[t][name] for t in want]) if want else np.zeros((0, *shape), dtype))
    live = np.concatenate([got[t]["live"] for t in want]).mean(0).tolist() if want else [0.0, 0.0]
    info = {"day": str(day), "no_trades": int(no_trades), "spot": live[0], "perp": live[1]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info))
    os.replace(tmp, path)
    return info


def extras(raw: Path, coinbase: Path, out: Path, start: date, end: date, jobs: int = 10) -> list[dict]:
    days = [d for i in range((end - start).days + 1) if (out / f"date={(d := start + timedelta(days=i))}" / "meta.json").exists()]
    infos = []
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
        for f in as_completed([ex.submit(add_extras, raw, coinbase, out, d) for d in days]):
            infos.append(f.result())
            log.info("%(day)s: %(no_trades)d markets without trades, spot live %(spot).3f, futures live %(perp).3f", infos[-1])
    return sorted(infos, key=lambda i: i["day"])


def build(raw: Path, out: Path, start: date, end: date, jobs: int = 12) -> list[dict]:
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    infos = []
    # Not fork: Polars holds locks in threads a forked child would not have.
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
        futures = {ex.submit(build_day, raw, out, d): d for d in days}
        for f in as_completed(futures):
            info = f.result()
            infos.append(info)
            log.info("%s: %d windows, %s events, skipped %s", info["day"], len(info["windows"]), f"{info['events']:,}", info["skipped"] or "none")
    return sorted(infos, key=lambda i: i["day"])
