"""When to rest an order, and what a set of fills was worth.

A policy turns per-event numbers into `quote[(event, side)]`: may the yes bid / the no bid rest at the
best price after this event. The replay (`Window.simulate`) does everything else: prices, queue, delays,
limits. Policies:

- `always`: quote both sides.
- `imbalance`: pull a side when its share of the touch size falls below a threshold.
- `index`: pull a side when BRTI just moved against it.
- `oracle`: pull a side when the touch will move against it within a horizon. Not tradable; a ceiling.
- `model`: pull a side when the forecast leaves too little edge at a horizon.
- `value`: keep, pull or place by the fill-aware model's value of a fill (`orders.py`). The simulator
  compares it, at the order's estimated place in the queue, with `threshold` to keep an order and
  `threshold + hysteresis` to place one; `quotes` only rules out events without a forecast.
- `ladder`: rest at whichever price, from the best to three ticks behind it, has the most chance of a fill
  times its value above `threshold` (`exit_prices`), or nowhere if none is above it.
- `sized`: rest the sizes a sized model planned (`orders.write_plans`) at the best price and up to `levels - 1` prices
  behind it, no order above `cap` contracts, dropping orders whose expected profit is below `threshold` cents. Several
  orders a side, so it runs on `Window.simulate_ladder`.

For `value` and `ladder`, `horizon` indexes `orders.MARKS` (when the fill is valued) and `fill` indexes
`orders.FILL_MS` (how soon a fill must come to count).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .windows import US, Window

MARKOUTS_S = (1, 10, 60)
YES, NO = 0, 1


@dataclass(frozen=True)
class Policy:
    kind: str
    threshold: float = 0.0
    #: `model`: index into `Forecasts.horizons`; `oracle`: milliseconds; `value`, `ladder`: index into `orders.MARKS`
    horizon: int = 0
    #: once pulled, the edge needed to come back exceeds the threshold by this much
    hysteresis: float = 0.0
    #: `value` only, how to close a position: "" as any other order, "best" always offer at the best price,
    #: "peak" offer where the forecast makes it worth most (`exit_prices`)
    exit: str = ""
    #: `peak`: what being rid of a contract is worth by itself, $0.001
    eager: float = 0.0
    #: `ladder` and `peak`: index into `orders.FILL_MS`
    fill: int = -1
    #: `peak`: index into `orders.MARKS` at which an exit fill is valued; None for `horizon`
    exit_horizon: int | None = None
    #: (share, window ms, cooldown ms): pull an entry resting at the best price once trades in the last
    #: `window` ms took at least `share` of that level, and keep off that price for `cooldown` ms (`pull`)
    pull: tuple[float, float, float] | None = None
    #: names of the value outputs, for the label, when the model's horizons are not `orders.MARKS`
    marks: tuple[str, ...] | None = None
    #: `sized`: largest single order in contracts (one of the plan's caps), and how many prices a side may rest at
    cap: int = 10
    levels: int = 1
    #: `sized`: largest net position in contracts, in place of the scenario's
    max_pos: float | None = None
    #: `ladder`: expected gain ($0.001: chance of a fill times its value above `threshold`) needed to send an entry when
    #: none rests; one that rests stays while its gain is above zero. Stops orders that live for milliseconds.
    place: float = 0.0
    #: `ladder`: entries only while the mid is inside these prices ($0.001); None for everywhere
    band: tuple[float, float] | None = None
    #: most entry orders a market, as the live engine's stop; 0 for no limit
    max_orders: int = 0

    @property
    def label(self) -> str:
        from .orders import FILL_MS
        from .orders import MARKS as default

        MARKS = self.marks or default  # noqa: N806
        bits = [self.kind]
        if self.kind == "oracle":
            bits.append(f"{self.horizon}ms")
        elif self.kind == "model":
            bits.append(f"h{self.horizon} >{self.threshold:g}" + (f"+{self.hysteresis:g}" if self.hysteresis else ""))
        elif self.kind in ("value", "ladder"):
            bits.append(f"@{MARKS[self.horizon]} >{self.threshold:g}" + (f"+{self.hysteresis:g}" if self.hysteresis else ""))
            if self.kind == "ladder":
                bits.append(f"fill<{FILL_MS[self.fill] / 1000:g}s")
                if self.place:
                    bits.append(f"place {self.place:g}")
                if self.band:
                    bits.append("in {:g}-{:g}".format(*self.band))
            if self.max_orders:
                bits.append(f"cap {self.max_orders}")
        elif self.kind == "sized":
            bits.append(f"<={self.cap} x{self.levels}" + (f" >{self.threshold:g}c" if self.threshold else ""))
        elif self.kind != "always":
            bits.append(f"{self.threshold:g}")
        if self.exit:
            bits.append(f"exit {self.exit}" + (f"+{self.eager:g}" if self.eager else ""))
            if self.exit == "peak" and self.kind == "sized":
                bits.append("by size")
            if self.exit == "peak" and self.kind in ("value", "ladder"):
                h = self.horizon if self.exit_horizon is None else self.exit_horizon
                bits.append(f"@{MARKS[h]} fill<{FILL_MS[self.fill] / 1000:g}s")
        if self.pull:
            bits.append("pull {:g}/{:g}ms/{:g}ms".format(*self.pull))
        return " ".join(bits)


def hold(edge: np.ndarray, off: float, on: float) -> np.ndarray:
    """Two-threshold switch per column: on at `edge >= on`, off below `off`, otherwise unchanged.
    Starts off; NaN is off."""
    if on <= off:
        return np.nan_to_num(edge, nan=-np.inf) >= off
    e = np.nan_to_num(edge, nan=-np.inf)
    state = np.where(e >= on, 1, np.where(e < off, 0, -1))
    at = np.where(state >= 0, np.arange(len(e))[:, None], 0)
    np.maximum.accumulate(at, axis=0, out=at)
    return np.take_along_axis(state, at, axis=0) == 1


def _future_extreme(x: np.ndarray, stop: np.ndarray, op) -> np.ndarray:  # noqa: ANN001
    """`op` over x[i:stop[i]] for every i, by doubling."""
    n, i = x.size, np.arange(x.size)
    table, k = [x], 1
    while 2 * k <= n:
        a = table[-1]
        b = a.copy()
        b[: n - k] = op(a[: n - k], a[k:])
        table.append(b)
        k *= 2
    t = np.stack(table)
    length = np.maximum(stop - i, 1)
    p = np.floor(np.log2(length)).astype(int)
    return op(t[p, i], t[p, i + length - (1 << p)])


def quotes(policy: Policy, e: dict[str, np.ndarray], forecast: np.ndarray | None = None, index_ret: np.ndarray | None = None) -> np.ndarray:
    """(n_events, 2) bool. `forecast`: expected mid change in $0.001, (n_events, horizons), NaN where
    there is none; for `value`, the values handed to the simulator. `index_ret`: BRTI return over the last second, in basis points."""
    n = e["ts"].size
    if policy.kind == "always":
        return np.ones((n, 2), bool)
    if policy.kind == "imbalance":
        share = e["bid_size"] / np.maximum(e["bid_size"] + e["ask_size"], 1)
        return np.stack([share >= policy.threshold, 1 - share >= policy.threshold], 1)
    if policy.kind == "index":
        assert index_ret is not None
        return np.stack([index_ret > -policy.threshold, index_ret < policy.threshold], 1)
    if policy.kind == "oracle":
        stop = np.searchsorted(e["ts"], e["ts"] + policy.horizon * 1000, side="right")
        return np.stack([_future_extreme(e["bid"], stop, np.minimum) >= e["bid"], _future_extreme(e["ask"], stop, np.maximum) <= e["ask"]], 1)
    if policy.kind == "model":
        assert forecast is not None
        half = (e["ask"] - e["bid"]) / 2
        f = forecast[:, policy.horizon]
        edge = np.stack([half + f, half - f], 1)          # expected mid minus our price, for a yes and a no bid
        return hold(edge, policy.threshold, policy.threshold + policy.hysteresis)
    if policy.kind == "value":
        assert forecast is not None
        return np.isfinite(forecast[:, :, -1])
    if policy.kind == "ladder":
        raise ValueError("ladder prices come from exit_prices")
    if policy.kind == "sized":
        raise ValueError("sized orders come from plan_sizes")
    raise ValueError(policy.kind)


def exit_prices(e: dict[str, np.ndarray], fill: np.ndarray, value: np.ndarray, eager: float = 0.0, margin: float = 0.1, place: float = 0.0,
                band: tuple[float, float] | None = None) -> np.ndarray:
    """(n_events, 2) prices at which each side closes a position; 0 where holding is worth more.

    `fill`, `value` are (n_events, 2, offsets): chance and worth ($0.001) of a fill for an order sent now,
    0, 1, 2 ... ticks behind the best price. Worth is against the mid after the fill, so it already
    charges selling too cheaply into a rise. An order stays where it is until another price beats it by
    `margin` of the gain, since moving gives up its place in the queue. With `place`, an order is first sent only at a
    gain of at least that, and then stays while its gain is above zero. `band`: no order while the mid is outside it."""
    gain = np.nan_to_num(fill * (value + eager), nan=-1.0)
    m2 = e["bid"] + e["ask"]
    if band is not None:
        gain[(m2 < 2 * band[0]) | (m2 > 2 * band[1])] = -1.0
    tick = np.where((m2 < 200) | (m2 > 1800), 1, 10)
    out = np.zeros((len(m2), 2), np.int32)
    ks = gain.shape[-1]
    for s, best in ((YES, e["bid"]), (NO, 1000 - e["ask"])):
        top, at, g, cur = gain[:, s].max(-1).tolist(), gain[:, s].argmax(-1).tolist(), gain[:, s].tolist(), 0
        res = []
        for b, t, k, row, tk in zip(best.tolist(), top, at, g, tick.tolist(), strict=True):
            if t <= 0 or (not cur and t < place):
                cur = 0
            else:
                off, rest = divmod(b - cur, tk)
                if not (cur and rest == 0 and 0 <= off < ks and row[off] >= t * (1 - margin)):
                    cur = max(b - k * tk, 0)
            res.append(cur)
        out[:, s] = res
    return out


def plan_sizes(policy: Policy, plan: dict[str, np.ndarray]) -> np.ndarray:
    """(n_events, 2, policy.levels) contracts to rest at the best price and behind it, from `orders.write_plans`."""
    caps = plan["caps"].tolist()
    if policy.cap not in caps:
        raise ValueError(f"the plan has caps {caps}, not {policy.cap}")
    c = caps.index(policy.cap)
    size = plan["size"][:, :, c, : policy.levels].astype(np.float32)
    return np.where(plan["gain"][:, :, c, : policy.levels].astype(np.float32) >= policy.threshold, size, 0) if policy.threshold else size


def plan_exits(policy: Policy, e: dict[str, np.ndarray], plan: dict[str, np.ndarray]) -> tuple[np.ndarray, tuple[float, ...]]:
    """Exit prices (n_events, 2, buckets) for `Window.simulate_ladder` and the position sizes they are for."""
    n = e["ts"].size
    if policy.exit == "best":
        return np.full((n, 2, 1), -1, np.int32), (float(policy.cap),)
    if policy.exit == "peak":
        sizes = tuple(float(x) for x in plan["exit_sizes"])
        fill, value = plan["exit_fill"].astype(np.float32), plan["exit_value"].astype(np.float32) * 10          # cents -> $0.001
        return np.stack([exit_prices(e, fill[:, :, b], value[:, :, b], policy.eager) for b in range(len(sizes))], 2), sizes
    return np.zeros((n, 2, 1), np.int32), (float(policy.cap),)


def pull(e: dict[str, np.ndarray], trades: dict[str, np.ndarray], quote: np.ndarray, share: float, window_ms: float, cool_ms: float) -> np.ndarray:
    """`quote` with entries at the best price taken away after trades ate `share` of that level.

    At each event, the trades of the last `window_ms` (exchange time, the event's own millisecond included)
    whose maker side and price are those of a side's best bid are summed; if they make up `share` of the
    level as it was (traded plus what is left), the side does not rest at that price for `cool_ms`.
    `quote` is bool (rest at the best price) or int prices as from `exit_prices`."""
    out = quote.copy()
    ts = e["ts"]
    if trades["ts"].size == 0 or ts.size == 0:
        return out
    t0 = int(min(ts.min(), trades["ts"].min())) - 1
    for s, best, size in ((YES, e["bid"], e["bid_size"]), (NO, 1000 - e["ask"], e["ask_size"])):
        m = trades["taker_yes"] == (s == NO)                    # a yes taker eats the no bids
        tp = np.where(s == NO, 1000 - trades["price"][m], trades["price"][m]).astype(np.int64)
        key = tp * 10**13 + (trades["ts"][m] - t0)
        o = np.argsort(key, kind="stable")
        key, cum = key[o], np.concatenate([[0], np.cumsum(trades["size"][m][o])])
        b = best.astype(np.int64)
        hi = np.searchsorted(key, b * 10**13 + (ts - t0) + 1000, side="left")
        lo = np.searchsorted(key, b * 10**13 + (ts - t0) - int(window_ms * 1000) + 1000, side="left")
        vol = cum[hi] - cum[lo]
        hit = (vol > 0) & (vol >= share * (vol + size))
        resting = out[:, s] if out.dtype == bool else out[:, s] == b
        trig = np.flatnonzero(hit & resting)
        if trig.size == 0:
            continue
        # Block the trigger's price until the cooldown ends; a later trigger extends it.
        until = np.full(ts.size, -1, np.int64)
        until[trig] = ts[trig] + int(cool_ms * 1000)
        blocked_price = np.zeros(ts.size, np.int64)
        blocked_price[trig] = b[trig]
        idx = np.maximum.accumulate(np.where(until >= 0, np.arange(ts.size), 0))
        active = (until[idx] >= ts) & (np.arange(ts.size) >= trig[0])
        same = blocked_price[idx] == b if out.dtype == bool else blocked_price[idx] == out[:, s]
        kill = active & same
        out[kill, s] = False if out.dtype == bool else 0
    return out


def score(w: Window, e: dict[str, np.ndarray], fills: dict) -> dict[str, float]:
    """Value of the fills in dollars: marked to the mid some seconds later, and at settlement, after fees.
    Maker fees are zero for this series; fills sold into the book by the holding limit pay the taker fee,
    0.07 * contracts * p * (1 - p) rounded up to a hundredth of a cent per fill, as the exchange charged live."""
    size = fills["size"] / 100
    yes = fills["side"] == YES
    price = np.where(yes, fills["price"], 1000 - fills["price"])      # in yes terms
    sign = np.where(yes, 1, -1) * size / 1000
    mid = (e["bid"] + e["ask"]) / 2
    taker = fills.get("taker", np.zeros(size.size, bool))
    p = fills["price"] / 1000
    fees = float((np.ceil(np.round(700 * size * p * (1 - p), 6)) / 10_000 * taker).sum())
    out = {"contracts": float(size.sum()), "taker": float(size[taker].sum()), "fees": fees, "fills": int(size.size), "orders": int(fills["orders"]), "entries": int(fills.get("entries", 0)), "cancels": int(fills["cancels"]), "rejects": int(fills["rejects"]),
           "rest_s": sum(fills["resting"]) / US, "settle": float((sign * (1000.0 * w.yes_won - price)).sum()) - fees}
    for s in MARKOUTS_S:
        j = np.searchsorted(e["ts"], fills["ts"] + s * US, side="right") - 1
        out[f"mark{s}"] = float((sign * (mid[j] - price)).sum()) - fees
    # Dollars paid for what is held, at its highest: a yes and a no together pay a dollar, so pairs cost nothing.
    o = np.argsort(fills["ts"], kind="stable")
    paid, pairs = np.cumsum((fills["price"] * size / 1000)[o]), np.minimum(np.cumsum((size * yes)[o]), np.cumsum((size * ~yes)[o]))
    out["capital"] = float((paid - pairs).max(initial=0.0))
    if "level" in fills:
        for k in range(4):
            out[f"level{k}"] = float(size[fills["level"] == k].sum())
    return out
