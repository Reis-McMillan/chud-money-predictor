//! Labels for the fill-aware model: what would have happened to orders we did not place.
//!
//! Each order sits at the best price of its side as of a touch event, or at a price of its own. It either already rests there with
//! a given share of the level ahead of it, or is sent on seeing the event. Either way only what happens
//! after the decision takes effect counts, for the decision cannot change what came before: an order
//! filled earlier is marked [`EARLY`]. The order is then left alone; fills are counted per horizon.

use crate::book::{Rows, Steps, Touch, ONE};
use crate::queue::{self, CancelModel, Fifo, Resting, Trades};

pub const OK: u8 = 0;
pub const EARLY: u8 = 1;
/// Would have crossed on arrival, or there was no such price.
pub const REJECTED: u8 = 2;

pub struct Ask<'a> {
    /// Touch event numbers, ascending.
    pub event: &'a [i64],
    pub side: &'a [u8],
    /// In the side's own terms; 0 for the best price.
    pub price: &'a [i32],
    /// Share of the level ahead; negative for an order sent now.
    pub share: &'a [f32],
    /// From the end of the event's millisecond until the decision takes effect.
    pub delay: &'a [i64],
    /// Ascending, from when the decision takes effect.
    pub horizons: &'a [i64],
    pub size: i64,
    pub cancels: CancelModel,
}

#[derive(Default)]
pub struct Labels {
    pub status: Vec<u8>,
    /// Engine time of the first fill, -1 for none.
    pub first: Vec<i64>,
    /// `n * horizons` contracts filled.
    pub filled: Vec<i64>,
}

struct Live {
    i: usize,
    side: usize,
    at: i64,
    q: Resting,
    joined: bool,
}

pub fn run(rows: &Rows, trades: &Trades, ask: &Ask) -> Result<Labels, String> {
    let (n, h) = (ask.event.len(), ask.horizons.len());
    if ask.side.len() != n || ask.price.len() != n || ask.share.len() != n || ask.delay.len() != n || h == 0 {
        return Err("order columns differ in length".into());
    }
    if ask.event.windows(2).any(|w| w[0] > w[1]) || ask.side.iter().any(|&s| s > 1) || ask.price.iter().any(|p| !(0..ONE).contains(p)) {
        return Err("events must ascend, sides be 0 or 1 and prices below 1000".into());
    }
    let mut out = Labels { status: vec![OK; n], first: vec![-1; n], filled: vec![0; n * h] };
    let mut rng = if let CancelModel::Random(seed) = ask.cancels { seed } else { 0 };
    let mut steps = Steps::new(rows);
    let mut fifo = (ask.cancels == CancelModel::Matched).then(Fifo::new);
    let mut live: Vec<Live> = vec![];
    let (mut credit, mut cancels) = (vec![], vec![]);
    let mut last = Touch::default();
    let (mut t, mut event, mut next) = (0usize, 0i64, 0usize);

    // Orders whose decision takes effect by `now` join the book as it stands.
    let join = |live: &mut Vec<Live>, steps: &Steps, fifo: &Option<Fifo>, now: i64, out: &mut Labels| {
        live.retain_mut(|o| {
            if !o.joined && o.at <= now {
                let other = steps.book.best[1 - o.side];
                if other > 0 && o.q.price >= ONE - other {
                    out.status[o.i] = REJECTED;
                    return false;
                }
                o.q.ahead = steps.book.size[o.side][o.q.price as usize];
                o.q.seq = fifo.as_ref().map_or(0, |f| f.back());
                o.joined = true;
            }
            o.at + ask.horizons[h - 1] >= now
        });
    };

    while let Some(step) = steps.peek() {
        while t < trades.ts.len() && trades.ts[t] < step.ts + 1000 {
            let ts = trades.ts[t];
            join(&mut live, &steps, &fifo, ts, &mut out);
            let (s, price) = trades.maker(t);
            if let Some(f) = fifo.as_mut() {
                f.trade(s, price, trades.size[t]);
            }
            live.retain_mut(|o| {
                if o.side != s || !o.joined {
                    return true;
                }
                let got = o.q.trade(price, trades.size[t]);
                if got > 0 {
                    if ts < o.at {
                        out.status[o.i] = EARLY;
                        return false;
                    }
                    if out.first[o.i] < 0 {
                        out.first[o.i] = ts;
                    }
                    for (k, _) in ask.horizons.iter().enumerate().filter(|(_, &x)| ts <= o.at + x) {
                        out.filled[o.i * h + k] += got;
                    }
                }
                o.q.left > 0
            });
            if ts >= step.ts {
                credit.push((s, price, trades.size[t]));
            }
            t += 1;
        }
        join(&mut live, &steps, &fifo, step.ts, &mut out);
        if step.snapshot {
            if let Some(f) = fifo.as_mut() {
                f.snapshot(rows, &step);
            }
        }
        if steps.book.ready && !step.snapshot {
            queue::cancels(rows, &step, &steps.book, &mut credit, &mut cancels, fifo.as_mut());
            for c in &cancels {
                for o in live.iter_mut().filter(|o| o.joined && o.side == c.side) {
                    o.q.cancel(c, ask.cancels, &mut rng);
                }
            }
            if let Some(f) = fifo.as_mut() {
                f.joins(rows, &step);
            }
        }
        credit.clear();
        steps.apply(&step);
        let touch = steps.book.touch();
        if !steps.book.ready || touch == last {
            continue;
        }
        last = touch;
        while next < n && ask.event[next] == event {
            let side = ask.side[next] as usize;
            let price = if ask.price[next] > 0 { ask.price[next] } else { steps.book.best[side] };
            let level = steps.book.size[side][price as usize];
            if touch.two_sided() {
                let share = ask.share[next];
                let ahead = (share.max(0.0) as f64 * level as f64) as i64;
                let seq = fifo.as_ref().map_or(0, |f| f.at(side, price, ahead));
                let q = Resting { price, left: ask.size, ahead, seq };
                live.push(Live { i: next, side, at: step.ts + 1000 + ask.delay[next], q, joined: share >= 0.0 });
            } else {
                out.status[next] = REJECTED;
            }
            next += 1;
        }
        event += 1;
    }
    if next < n {
        return Err(format!("order {next} is for event {}, but there are {event}", ask.event[next]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Yes bid 100 @ 400, no bid 100 @ 590; a taker sells 60 at 30.5 ms and 60 at 50.5 ms.
    fn labels(share: f32, delay: i64) -> (u8, i64, Vec<i64>) {
        let rows = Rows {
            ts: &[0, 0, 30_000, 50_000, 90_000], side: &[0, 1, 0, 0, 1], price: &[400, 590, 400, 400, 590],
            size: &[100, 100, -60, -40, 5], snap: &[true, true, false, false, false], seq: &[0, 0, 1, 2, 3],
        };
        let trades = Trades { ts: &[30_500, 50_500], price: &[400, 400], size: &[60, 60], taker_yes: &[false, false] };
        let ask = Ask { event: &[0], side: &[0], price: &[0], share: &[share], delay: &[delay], horizons: &[20_000, 100_000], size: 10, cancels: CancelModel::Pessimistic };
        let l = run(&rows, &trades, &ask).unwrap();
        (l.status[0], l.first[0], l.filled)
    }

    #[test]
    fn place_in_the_queue_decides_the_fill() {
        assert_eq!(labels(0.0, 10_000), (OK, 30_500, vec![10, 10]));
        assert_eq!(labels(0.8, 10_000), (OK, 50_500, vec![0, 10]));
        assert_eq!(labels(1.0, 10_000), (OK, 50_500, vec![0, 10]));
    }

    #[test]
    fn fills_before_the_decision_lands_do_not_count() {
        assert_eq!(labels(0.0, 40_000).0, EARLY);
        // Sent now, arrives at 41 ms behind the 40 left; 60 trade at 50.5 ms.
        assert_eq!(labels(-1.0, 40_000), (OK, 50_500, vec![10, 10]));
        // Sent now, arrives at 11 ms behind 100: 120 trade, the last 20 past the queue.
        assert_eq!(labels(-1.0, 10_000), (OK, 50_500, vec![0, 10]));
        assert_eq!(labels(-1.0, 60_000), (OK, -1, vec![0, 0]));
    }
}
