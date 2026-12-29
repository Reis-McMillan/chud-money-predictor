"""Summarise the CSV files written by latency-probe.  python3 analyze.py [dir]

Kalshi stamps `ts_ms` (matching engine) and `sending_ts_ms` (gateway) in whole milliseconds, floored, so a
delay against either reads up to 1 ms too long; 0.5 ms is subtracted to centre it.
"""

from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "../data/latency"
QS = [0.5, 0.9, 0.99, 0.999]


def load(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(f"{D}/{pattern}"))
    return pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True) if files else pd.DataFrame()


def q(x: pd.Series) -> str:
    x = x.dropna()
    if not len(x):
        return "no samples"
    v = np.quantile(x, QS)
    return f"n={len(x):>9,}  min {x.min():7.2f}  p50 {v[0]:7.2f}  p90 {v[1]:7.2f}  p99 {v[2]:7.2f}  p99.9 {v[3]:7.2f}  max {x.max():9.2f}"


def inbound() -> None:
    ws = load("ws-*.csv")
    if ws.empty:
        return
    ws = ws[ws.type.isin(["orderbook_delta", "trade", "ticker"]) & ws.ts_ms.notna()].copy()
    ws["total"] = ws.recv_ns / 1e6 - ws.ts_ms - 0.5          # engine -> our socket
    ws["inside"] = ws.sending_ts_ms - ws.ts_ms               # engine -> Kalshi's gateway queue (whole ms)
    ws["wire"] = ws.recv_ns / 1e6 - ws.sending_ts_ms - 0.5   # gateway queue -> our socket
    hours = (ws.recv_ns.max() - ws.recv_ns.min()) / 3.6e12
    print(f"== inbound, engine timestamp to receipt, ms ({hours:.1f} h)")
    for (host, kind), g in ws.groupby(["host", "type"]):
        print(f"{host:28s} {kind:16s} {q(g.total)}")
    d = ws[ws.type == "orderbook_delta"]
    print("-- orderbook_delta split")
    for host, g in d.groupby("host"):
        print(f"{host:28s} inside Kalshi    {q(g.inside)}")
        print(f"{host:28s} gateway to us    {q(g.wire)}")

    # The first copy of each delta across all connections: what redundant connections buy.
    key = ["ticker", "clock", "ts_ms"]
    d = d.assign(k=d.groupby(key + ["host", "conn"]).cumcount())
    first = d.groupby(key + ["k"]).total.min()
    print(f"{'first of all connections':45s} {q(first)}")
    for host, g in d.groupby("host"):
        print(f"{'first of ' + host:45s} {q(g.groupby(key + ['k']).total.min())}")
    one = d[(d.host == d.host.iloc[0]) & (d.conn == 0)]
    print(f"{'one connection, ' + d.host.iloc[0]:45s} {q(one.total)}")

    # Bursts: the 1 s windows with the most book changes are when the model acts.
    one = one.assign(sec=one.ts_ms // 1000)
    n = one.groupby("sec").ts_ms.transform("size")
    busy = n >= n.quantile(0.99)
    print(f"{f'busiest 1% of seconds (>= {n.quantile(0.99):.0f} deltas/s)':45s} {q(one.total[busy])}")
    print("-- by hour (UTC), one connection, p50 / p99 / p99.9")
    one = one.assign(hour=pd.to_datetime(one.ts_ms, unit="ms").dt.strftime("%m-%d %H"))
    for hour, g in one.groupby("hour"):
        v = np.quantile(g.total, [0.5, 0.99, 0.999])
        print(f"   {hour}  n={len(g):>9,}  {v[0]:6.2f} {v[1]:7.2f} {v[2]:8.2f}")


def outbound() -> None:
    o = load("orders-2*.csv")
    if o.empty:
        return
    o = o[o.status.isin([200, 201])].copy()
    o["rtt"] = (o.resp_ns - o.send_ns) / 1e6                 # send -> response
    o["to_engine"] = o.engine_ts_ms + 0.5 - o.send_ns / 1e6  # send -> engine stamp
    o["back"] = o.resp_ns / 1e6 - o.engine_ts_ms - 0.5       # engine stamp -> response
    o["react"] = (o.send_ns - o.trigger_recv_ns) / 1e6       # our own time from event to send
    o["loop"] = o.engine_ts_ms - o.trigger_ts_ms             # engine time of event -> engine time of our order
    print("\n== outbound, real orders, ms")
    for (kind, ver), g in o.groupby(["kind", "version"]):
        print(f"{kind:7s}{ver:3s} send -> response       {q(g.rtt)}")
        print(f"{kind:7s}{ver:3s} send -> engine stamp   {q(g.to_engine)}")
        print(f"{kind:7s}{ver:3s} engine -> response     {q(g.back)}")
    c = o[o.kind == "create"]
    print(f"{'full loop: event at engine -> our order at engine':50s} {q(c.loop)}")
    print(f"{'  of which our code, receipt -> send':50s} {q(c.react)}")

    # When does our own order show up on each feed?
    w = load("orders-ws-*.csv")
    w = w[w.client_order_id.notna()]
    first = w.groupby(["client_order_id", "type", "ts_ms"]).recv_ns.min().reset_index()
    m = o.merge(first, left_on=["client_order_id", "engine_ts_ms"], right_on=["client_order_id", "ts_ms"])
    m["seen"] = (m.recv_ns - m.send_ns) / 1e6
    m["vs_resp"] = (m.recv_ns - m.resp_ns) / 1e6
    for (kind, typ), g in m.groupby(["kind", "type"]):
        print(f"{kind:7s} send -> seen on {typ:16s} {q(g.seen)}   (minus the response: p50 {g.vs_resp.median():+.2f})")


def others() -> None:
    h = load("http-*.csv")
    if not h.empty:
        print("\n== warm GET round trip, ms")
        for (url, ver, signed), g in h.groupby(["url", "version", "signed"]):
            print(f"{url.split('/')[2]:30s} {url.rsplit('/', 1)[1]:8s} {ver:9s} signed={signed!s:5s} {q(g.total_ms)}")
    r = load("rtt-*.csv")
    if not r.empty:
        print("\n== TCP connect, ms")
        for (host, addr), g in r.groupby(["host", "addr"]):
            print(f"{host:36s} {addr:22s} {q(g.connect_ms)}")
    c = load("coinbase-*.csv")
    if not c.empty:
        c["late"] = (c.recv_ns - c.trade_ns) / 1e6
        print(f"\n== Coinbase BTC-USD trades, trade time to receipt, ms ({(c.recv_ns.max() - c.recv_ns.min()) / 3.6e12:.1f} h)")
        for feed, g in c.groupby("feed"):
            print(f"{feed:10s} {q(g.late)}")
        p = c.pivot_table(index="trade_id", columns="feed", values="recv_ns", aggfunc="min").dropna()
        if len(p):
            print(f"{'advanced behind exchange, same trade':38s} {q((p.advanced - p.exchange) / 1e6)}")


inbound()
outbound()
others()
