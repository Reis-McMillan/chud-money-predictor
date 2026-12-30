//! Python bindings. Every function takes one market's columns as NumPy arrays and releases the GIL.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::book::{self, Rows};
use crate::queue::{CancelModel, Trades};
use crate::{events, ladder, orders, sim, spot};

type In<'py, T> = PyReadonlyArray1<'py, T>;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn cancel_model(queue: &str, seed: u64) -> PyResult<CancelModel> {
    Ok(match queue {
        "pessimistic" => CancelModel::Pessimistic,
        "random" => CancelModel::Random(seed),
        "pro rata" => CancelModel::ProRata,
        "optimistic" => CancelModel::Optimistic,
        "matched" => CancelModel::Matched,
        q => return Err(err(format!("unknown queue model {q:?}"))),
    })
}

/// Touch events of one market. Keys: `ts bid bid_size ask ask_size level_price level_size flow_buy
/// flow_sell` (levels are flat, `n * 2 * depth`) and the count `underflows`.
#[pyfunction]
#[pyo3(signature = (ts, side, price, size, snap, seq, trade_ts, trade_size, taker_yes, depth=10))]
#[allow(clippy::too_many_arguments)]
fn touch_events<'py>(
    py: Python<'py>, ts: In<'py, i64>, side: In<'py, u8>, price: In<'py, i32>, size: In<'py, i64>, snap: In<'py, bool>,
    seq: In<'py, i64>, trade_ts: In<'py, i64>, trade_size: In<'py, i64>, taker_yes: In<'py, bool>, depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = Rows {
        ts: ts.as_slice()?, side: side.as_slice()?, price: price.as_slice()?, size: size.as_slice()?, snap: snap.as_slice()?, seq: seq.as_slice()?,
    };
    rows.check().map_err(err)?;
    let (tt, tq, ty) = (trade_ts.as_slice()?, trade_size.as_slice()?, taker_yes.as_slice()?);
    let e = py.detach(|| events::build(&rows, tt, tq, ty, depth));
    let d = PyDict::new(py);
    let i32s = |f: &dyn Fn(&book::Touch) -> i32| -> Bound<'py, PyArray1<i32>> { e.touch.iter().map(f).collect::<Vec<_>>().into_pyarray(py) };
    let i64s = |f: &dyn Fn(&book::Touch) -> i64| -> Bound<'py, PyArray1<i64>> { e.touch.iter().map(f).collect::<Vec<_>>().into_pyarray(py) };
    d.set_item("bid", i32s(&|t| t.bid))?;
    d.set_item("ask", i32s(&|t| t.ask))?;
    d.set_item("bid_size", i64s(&|t| t.bid_size))?;
    d.set_item("ask_size", i64s(&|t| t.ask_size))?;
    d.set_item("level_price", e.levels.iter().map(|l| l.0).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("level_size", e.levels.iter().map(|l| l.1).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("flow_buy", e.flow.iter().map(|l| l.0).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("flow_sell", e.flow.iter().map(|l| l.1).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("ts", e.ts.into_pyarray(py))?;
    d.set_item("underflows", e.underflows)?;
    Ok(d)
}

/// Replays one market against resting orders; see `sim.rs`. Prices: -1 best, 0 none. Times are µs, sizes 0.01 contract.
/// Keys: `ts side price size event placed taker` per fill, and the counts `orders cancels rejects resting`.
#[pyfunction]
#[pyo3(signature = (ts, side, price, size, snap, seq, trade_ts, trade_price, trade_size, taker_yes, entry, exit, *, data_delay, order_delay, order_size, exit_size, max_pos, queue, seed, start, until, values=None, grid=None, keep=0.0, place=0.0, max_hold=0, max_orders=0))]
#[allow(clippy::too_many_arguments)]
fn simulate<'py>(
    py: Python<'py>, ts: In<'py, i64>, side: In<'py, u8>, price: In<'py, i32>, size: In<'py, i64>, snap: In<'py, bool>,
    seq: In<'py, i64>, trade_ts: In<'py, i64>, trade_price: In<'py, i32>, trade_size: In<'py, i64>, taker_yes: In<'py, bool>,
    entry: In<'py, i32>, exit: In<'py, i32>, data_delay: i64, order_delay: i64, order_size: i64, exit_size: i64, max_pos: i64, queue: &str, seed: u64, start: i64, until: i64,
    values: Option<In<'py, f32>>, grid: Option<In<'py, f32>>, keep: f32, place: f32, max_hold: i64, max_orders: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = Rows {
        ts: ts.as_slice()?, side: side.as_slice()?, price: price.as_slice()?, size: size.as_slice()?, snap: snap.as_slice()?, seq: seq.as_slice()?,
    };
    rows.check().map_err(err)?;
    let trades = Trades { ts: trade_ts.as_slice()?, price: trade_price.as_slice()?, size: trade_size.as_slice()?, taker_yes: taker_yes.as_slice()? };
    let (en, ex) = (entry.as_slice()?, exit.as_slice()?);
    let cancels = cancel_model(queue, seed)?;
    let p = sim::Params { data_delay, order_delay, size: order_size, exit_size, max_pos, cancels, from: start, until, max_hold, max_orders };
    let values = match (&values, &grid) {
        (Some(v), Some(g)) => Some(sim::Values { v: v.as_slice()?, grid: g.as_slice()?, keep, place }),
        (None, None) => None,
        _ => return Err(err("values and grid go together")),
    };
    let o = py.detach(|| sim::run(&rows, &trades, en, ex, values.as_ref(), &p)).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("ts", o.fills.iter().map(|f| f.ts).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("side", o.fills.iter().map(|f| f.side).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("price", o.fills.iter().map(|f| f.price).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("size", o.fills.iter().map(|f| f.size).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("event", o.fills.iter().map(|f| f.event as i64).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("placed", o.fills.iter().map(|f| f.placed).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("taker", o.fills.iter().map(|f| f.taker).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("orders", o.orders)?;
    d.set_item("entries", o.entries)?;
    d.set_item("cancels", o.cancels)?;
    d.set_item("rejects", o.rejects)?;
    d.set_item("resting", (o.resting[0], o.resting[1]))?;
    Ok(d)
}

/// Replays one market against several resting orders a side; see `ladder.rs`. `entry` is flat, (events, 2, levels) sizes;
/// `exit` flat, (events, 2, buckets) prices (-1 best, 0 none). Keys as `simulate`, plus `level` and `order` per fill.
#[pyfunction]
#[pyo3(signature = (ts, side, price, size, snap, seq, trade_ts, trade_price, trade_size, taker_yes, entry, exit, buckets, *, levels, data_delay, order_delay, exit_size, max_pos, queue, seed, start, until, max_hold=0, topup=0.25))]
#[allow(clippy::too_many_arguments)]
fn simulate_ladder<'py>(
    py: Python<'py>, ts: In<'py, i64>, side: In<'py, u8>, price: In<'py, i32>, size: In<'py, i64>, snap: In<'py, bool>,
    seq: In<'py, i64>, trade_ts: In<'py, i64>, trade_price: In<'py, i32>, trade_size: In<'py, i64>, taker_yes: In<'py, bool>,
    entry: In<'py, i32>, exit: In<'py, i32>, buckets: In<'py, i64>, levels: usize, data_delay: i64, order_delay: i64, exit_size: i64, max_pos: i64, queue: &str, seed: u64,
    start: i64, until: i64, max_hold: i64, topup: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = Rows {
        ts: ts.as_slice()?, side: side.as_slice()?, price: price.as_slice()?, size: size.as_slice()?, snap: snap.as_slice()?, seq: seq.as_slice()?,
    };
    rows.check().map_err(err)?;
    let trades = Trades { ts: trade_ts.as_slice()?, price: trade_price.as_slice()?, size: trade_size.as_slice()?, taker_yes: taker_yes.as_slice()? };
    let (en, ex) = (entry.as_slice()?, exit.as_slice()?);
    let p = ladder::Params { data_delay, order_delay, levels, buckets: buckets.as_slice()?, exit_size, max_pos, cancels: cancel_model(queue, seed)?, from: start, until, max_hold, topup };
    let o = py.detach(|| ladder::run(&rows, &trades, en, ex, &p)).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("ts", o.fills.iter().map(|f| f.ts).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("side", o.fills.iter().map(|f| f.side).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("price", o.fills.iter().map(|f| f.price).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("size", o.fills.iter().map(|f| f.size).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("event", o.fills.iter().map(|f| f.event as i64).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("placed", o.fills.iter().map(|f| f.placed).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("taker", o.fills.iter().map(|f| f.taker).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("level", o.fills.iter().map(|f| f.level).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("order", o.fills.iter().map(|f| f.order).collect::<Vec<_>>().into_pyarray(py))?;
    d.set_item("orders", o.orders)?;
    d.set_item("cancels", o.cancels)?;
    d.set_item("rejects", o.rejects)?;
    d.set_item("resting", (o.resting[0], o.resting[1]))?;
    Ok(d)
}

/// Outcomes of orders we did not place; see `orders.rs`. Keys: `status first filled` (`filled` is flat,
/// orders by horizons) and, with `stack` and `marks`, `value` (flat, orders by mid marks + 1, or + 2 with `exit`).
#[pyfunction]
#[pyo3(signature = (ts, side, price, size, snap, seq, trade_ts, trade_price, trade_size, taker_yes, event, order_side, order_price, share, delay, horizons, *, order_size, queue, seed, stack=None, marks=None, sale=0, close=0, yes_won=false, clip=500.0, exit=false))]
#[allow(clippy::too_many_arguments)]
fn order_labels<'py>(
    py: Python<'py>, ts: In<'py, i64>, side: In<'py, u8>, price: In<'py, i32>, size: In<'py, i64>, snap: In<'py, bool>,
    seq: In<'py, i64>, trade_ts: In<'py, i64>, trade_price: In<'py, i32>, trade_size: In<'py, i64>, taker_yes: In<'py, bool>,
    event: In<'py, i64>, order_side: In<'py, u8>, order_price: In<'py, i32>, share: In<'py, f32>, delay: In<'py, i64>, horizons: In<'py, i64>,
    order_size: In<'py, i64>, queue: &str, seed: u64, stack: Option<In<'py, i64>>, marks: Option<In<'py, i64>>, sale: i64, close: i64, yes_won: bool, clip: f64, exit: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = Rows {
        ts: ts.as_slice()?, side: side.as_slice()?, price: price.as_slice()?, size: size.as_slice()?, snap: snap.as_slice()?, seq: seq.as_slice()?,
    };
    rows.check().map_err(err)?;
    let trades = Trades { ts: trade_ts.as_slice()?, price: trade_price.as_slice()?, size: trade_size.as_slice()?, taker_yes: taker_yes.as_slice()? };
    let ask = orders::Ask {
        event: event.as_slice()?, side: order_side.as_slice()?, price: order_price.as_slice()?, share: share.as_slice()?, delay: delay.as_slice()?, horizons: horizons.as_slice()?,
        size: order_size.as_slice()?, cancels: cancel_model(queue, seed)?,
        marks: match (&stack, &marks) {
            (Some(stack), Some(mid)) => Some(orders::Marks { mid: mid.as_slice()?, sale, stack: stack.as_slice()?, close, yes_won, clip, exit }),
            (None, None) => None,
            _ => return Err(err("stack and marks go together")),
        },
    };
    let l = py.detach(|| orders::run(&rows, &trades, &ask)).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("status", l.status.into_pyarray(py))?;
    d.set_item("first", l.first.into_pyarray(py))?;
    d.set_item("filled", l.filled.into_pyarray(py))?;
    d.set_item("value", l.value.into_pyarray(py))?;
    Ok(d)
}

/// A Coinbase book that keeps its state between calls; see `spot.rs`.
#[pyclass]
#[derive(Default)]
struct SpotBook(spot::SpotBook);

#[pymethods]
impl SpotBook {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Feeds rows in arrival order, `msg` numbering the messages. Keys, one entry per message with a usable book
    /// after it: `row` (the message's last row) `bid ask` (cents) `bid_size ask_size`, and `depth`, flat `n * 2 bands * 2 sides`.
    fn feed<'py>(&mut self, py: Python<'py>, msg: In<'py, i64>, ask: In<'py, bool>, price: In<'py, i64>, size: In<'py, f64>, snap: In<'py, bool>) -> PyResult<Bound<'py, PyDict>> {
        let r = spot::Rows { msg: msg.as_slice()?, ask: ask.as_slice()?, price: price.as_slice()?, size: size.as_slice()?, snap: snap.as_slice()? };
        let n = r.msg.len();
        if [r.ask.len(), r.price.len(), r.size.len(), r.snap.len()].iter().any(|&l| l != n) {
            return Err(err("columns differ in length"));
        }
        let mut q = vec![];
        py.detach(|| self.0.feed(&r, &mut q));
        let d = PyDict::new(py);
        d.set_item("row", q.iter().map(|x| x.row as i64).collect::<Vec<_>>().into_pyarray(py))?;
        d.set_item("bid", q.iter().map(|x| x.bid).collect::<Vec<_>>().into_pyarray(py))?;
        d.set_item("ask", q.iter().map(|x| x.ask).collect::<Vec<_>>().into_pyarray(py))?;
        d.set_item("bid_size", q.iter().map(|x| x.bid_size).collect::<Vec<_>>().into_pyarray(py))?;
        d.set_item("ask_size", q.iter().map(|x| x.ask_size).collect::<Vec<_>>().into_pyarray(py))?;
        d.set_item("depth", q.iter().flat_map(|x| x.depth.into_iter().flatten()).collect::<Vec<_>>().into_pyarray(py))?;
        Ok(d)
    }
}

#[pymodule]
fn chud_replay(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SpotBook>()?;
    m.add_function(wrap_pyfunction!(touch_events, m)?)?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_ladder, m)?)?;
    m.add_function(wrap_pyfunction!(order_labels, m)?)?;
    Ok(())
}
