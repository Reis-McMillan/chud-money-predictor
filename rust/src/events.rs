//! Touch events: the states of the book after every millisecond that changed the best bid or ask
//! (price or size), with depth and the trade flow since the previous event.

use crate::book::{Rows, Steps, Touch, NO, YES};

#[derive(Default)]
pub struct Events {
    pub ts: Vec<i64>,
    pub touch: Vec<Touch>,
    /// `n * 2 * depth` (price, size): yes levels then no levels, best first.
    pub levels: Vec<(i32, i64)>,
    /// Contracts bought and sold by takers (yes terms) since the previous event.
    pub flow: Vec<(i64, i64)>,
    pub underflows: u64,
}

/// `trade_ts` (µs) is ascending. A trade belongs to the millisecond it is floored to.
pub fn build(rows: &Rows, trade_ts: &[i64], trade_size: &[i64], taker_yes: &[bool], depth: usize) -> Events {
    let mut out = Events::default();
    let mut steps = Steps::new(rows);
    let mut last = Touch::default();
    let (mut t, mut buy, mut sell) = (0, 0, 0);
    while let Some(step) = steps.peek() {
        steps.apply(&step);
        while t < trade_ts.len() && trade_ts[t] < step.ts + 1000 {
            if taker_yes[t] {
                buy += trade_size[t];
            } else {
                sell += trade_size[t];
            }
            t += 1;
        }
        let touch = steps.book.touch();
        if !steps.book.ready || touch == last {
            continue;
        }
        last = touch;
        out.ts.push(step.ts);
        out.touch.push(touch);
        steps.book.top(YES, depth, &mut out.levels);
        steps.book.top(NO, depth, &mut out.levels);
        out.flow.push((buy, sell));
        (buy, sell) = (0, 0);
    }
    out.underflows = steps.book.underflows;
    out
}
