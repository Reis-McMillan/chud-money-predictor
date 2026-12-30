//! Labels for the fill-aware model: what would have happened to orders we did not place.
//!
//! Each order sits at the best price of its side as of a touch event, or at a price of its own. It either already rests there with
//! a given share of the level ahead of it, or is sent on seeing the event. Either way only what happens
//! after the decision takes effect counts, for the decision cannot change what came before: an order
//! filled earlier is marked [`EARLY`]. The order is then left alone; fills are counted per horizon.
//!
//! Orders have sizes of their own, and a large one fills in pieces. With [`Marks`], every piece filled within
//! the last horizon is also valued: at the mid some time after it, and by selling it into the bids of its side
//! as they then stand, level by level, after the taker fee. The sale starts `stack` contracts into the book: the
//! depth our own orders at better prices, filled by the same sweep, would be sold into first. An order's value is
//! the mean over its pieces, weighted by their sizes.
//!
//! With [`Marks::exit`] there is one more value: what the piece brings if we try to leave as a maker first. Once the fill
//! is known (the order's own delay after it) a bid for the same contracts rests at the best price of the other side, behind
//! what is there, and follows that best price up, to the back of each new level. What it buys closes the position for a
//! dollar a pair, with no fee. Whatever is still held at the sale time is sold into the book as above.

use crate::book::{Book, Rows, Steps, Touch, ONE, YES};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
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
    /// Per order.
    pub size: &'a [i64],
    pub cancels: CancelModel,
    pub marks: Option<Marks<'a>>,
}

/// How fills are valued; prices are $0.001 per contract.
pub struct Marks<'a> {
    /// Times after a fill at which it is marked to the mid.
    pub mid: &'a [i64],
    /// Time after a fill at which it is sold into the book.
    pub sale: i64,
    /// Per order: our contracts at better prices, sold ahead of this one.
    pub stack: &'a [i64],
    /// From here on the payout stands in for the mid and for the sale.
    pub close: i64,
    pub yes_won: bool,
    /// Bound on a value before the close; larger moves are outages.
    pub clip: f64,
    /// Also value each piece with a resting exit first; one more column, after the sale.
    pub exit: bool,
}

impl Marks<'_> {
    fn columns(&self) -> usize {
        self.mid.len() + 1 + self.exit as usize
    }

    /// Value of `got` contracts of `side` bought at `price`, as of column `k` and the book at that time.
    #[allow(clippy::too_many_arguments)]
    fn value(&self, book: &Book, due: i64, k: usize, side: usize, price: i32, got: i64, stack: i64) -> f64 {
        if due >= self.close {
            return if (side == YES) == self.yes_won { (ONE - price) as f64 } else { -price as f64 };
        }
        let v = if k < self.mid.len() {
            let mid = (book.best[YES] + ONE - book.best[1 - YES]) as f64 / 2.0;
            if side == YES { mid - price as f64 } else { ONE as f64 - price as f64 - mid }
        } else {
            sale(book, side, got, stack) - price as f64
        };
        v.clamp(-self.clip, self.clip)
    }
}

/// Mean proceeds per contract, after the taker fee of 7% of p(1 - p), of selling `got` into the bids of `side`
/// once `skip` contracts of them are gone. What the book cannot take is worth nothing.
pub fn sale(book: &Book, side: usize, got: i64, skip: i64) -> f64 {
    let (mut skip, mut left, mut p, mut sum) = (skip, got, book.best[side], 0.0);
    while left > 0 && p > 0 {
        let here = book.size[side][p as usize];
        let gone = here.min(skip);
        skip -= gone;
        let sold = (here - gone).min(left);
        if sold > 0 {
            let x = p as f64 / ONE as f64;
            sum += sold as f64 * (p as f64 - 70.0 * x * (1.0 - x));
            left -= sold;
        }
        p -= 1;
    }
    if got > 0 { sum / got as f64 } else { 0.0 }
}

#[derive(Default)]
pub struct Labels {
    pub status: Vec<u8>,
    /// Engine time of the first fill, -1 for none.
    pub first: Vec<i64>,
    /// `n * horizons` contracts filled.
    pub filled: Vec<i64>,
    /// `n * (mid marks + 1)` with [`Marks`]: value per contract filled within the last horizon, 0 if none.
    pub value: Vec<f32>,
}

/// A piece of a fill waiting to be valued: (due, order, column, contracts).
type Piece = Reverse<(i64, usize, usize, i64)>;

/// Values the pieces due before `until` against `book`, adding contracts × value to `sum`.
fn settle(pending: &mut BinaryHeap<Piece>, until: i64, book: &Book, ask: &Ask, paid: &[i32], sum: &mut [f64]) {
    let Some(m) = &ask.marks else { return };
    while pending.peek().is_some_and(|p| p.0 .0 < until) {
        let Reverse((due, i, k, got)) = pending.pop().unwrap();
        sum[i * m.columns() + k] += got as f64 * m.value(book, due, k, ask.side[i] as usize, paid[i], got, m.stack[i]);
    }
}

/// A piece of a fill being closed by a resting bid on the other side.
struct Leaving {
    i: usize,
    /// The side the bid is on: the other side from the order's.
    side: usize,
    q: Resting,
    joined: bool,
    /// When the bid can next join the book.
    at: i64,
    /// When what is left is sold into the book.
    due: i64,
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
    if ask.side.len() != n || ask.price.len() != n || ask.share.len() != n || ask.delay.len() != n || ask.size.len() != n || h == 0
        || ask.marks.as_ref().is_some_and(|m| m.stack.len() != n)
    {
        return Err("order columns differ in length".into());
    }
    if ask.event.windows(2).any(|w| w[0] > w[1]) || ask.side.iter().any(|&s| s > 1) || ask.price.iter().any(|p| !(0..ONE).contains(p)) {
        return Err("events must ascend, sides be 0 or 1 and prices below 1000".into());
    }
    let cols = ask.marks.as_ref().map_or(0, Marks::columns);
    let mut out = Labels { status: vec![OK; n], first: vec![-1; n], filled: vec![0; n * h], value: vec![] };
    let mut sum = vec![0f64; n * cols];
    let mut paid = vec![0i32; n];
    let mut pending: BinaryHeap<Piece> = BinaryHeap::new();
    let mut rng = if let CancelModel::Random(seed) = ask.cancels { seed } else { 0 };
    let mut steps = Steps::new(rows);
    let mut fifo = (ask.cancels == CancelModel::Matched).then(Fifo::new);
    let mut live: Vec<Live> = vec![];
    let mut leaving: Vec<Leaving> = vec![];
    let exit_col = ask.marks.as_ref().filter(|m| m.exit).map(|m| m.mid.len() + 1);
    // Exit bids due to join by `now` go to the back of the other side's best price as it stands.
    let rest = |leaving: &mut Vec<Leaving>, book: &Book, fifo: &Option<Fifo>, now: i64| {
        for x in leaving.iter_mut().filter(|x| !x.joined && x.at <= now) {
            let p = book.best[x.side];
            if p > 0 {
                x.q.price = p;
                x.q.ahead = book.size[x.side][p as usize];
                x.q.seq = fifo.as_ref().map_or(0, |f| f.back());
                x.joined = true;
            }
        }
    };
    // What exit bids still hold at their sale time is sold into the bids of the order's side, as the book was until `until`.
    let sell = |leaving: &mut Vec<Leaving>, book: &Book, until: i64, paid: &[i32], sum: &mut [f64]| {
        let (Some(m), Some(k)) = (&ask.marks, exit_col) else { return };
        leaving.retain(|x| {
            if x.due >= until {
                return true;
            }
            sum[x.i * m.columns() + k] += x.q.left as f64 * m.value(book, x.due, m.mid.len(), 1 - x.side, paid[x.i], x.q.left, m.stack[x.i]);
            false
        });
    };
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
            sell(&mut leaving, &steps.book, ts, &paid, &mut sum);
            rest(&mut leaving, &steps.book, &fifo, ts);
            let (s, price) = trades.maker(t);
            if let Some(f) = fifo.as_mut() {
                f.trade(s, price, trades.size[t]);
            }
            if let (Some(m), Some(k)) = (&ask.marks, exit_col) {
                leaving.retain_mut(|x| {
                    if x.joined && x.side == s {
                        let got = x.q.trade(price, trades.size[t]);
                        // A pair pays a dollar: the profit is what the two sides cost less than that.
                        sum[x.i * m.columns() + k] += got as f64 * (ONE - paid[x.i] - x.q.price) as f64;
                    }
                    x.q.left > 0
                });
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
                    if let Some(m) = ask.marks.as_ref().filter(|_| ts <= o.at + ask.horizons[h - 1]) {
                        for (k, after) in m.mid.iter().chain([&m.sale]).enumerate() {
                            pending.push(Reverse((ts + after, o.i, k, got)));
                        }
                        if m.exit {
                            let q = Resting { price: 0, left: got, ahead: 0, seq: 0 };
                            leaving.push(Leaving { i: o.i, side: 1 - o.side, q, joined: false, at: ts + ask.delay[o.i], due: ts + m.sale });
                        }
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
        sell(&mut leaving, &steps.book, step.ts, &paid, &mut sum);
        rest(&mut leaving, &steps.book, &fifo, step.ts);
        if step.snapshot {
            if let Some(f) = fifo.as_mut() {
                f.snapshot(rows, &step);
            }
            // A reconnect: no resting order survives it.
            for x in leaving.iter_mut().filter(|x| x.joined) {
                (x.joined, x.at) = (false, step.ts + 1000 + ask.delay[x.i]);
            }
        }
        if steps.book.ready && !step.snapshot {
            queue::cancels(rows, &step, &steps.book, &mut credit, &mut cancels, fifo.as_mut());
            for c in &cancels {
                for o in live.iter_mut().filter(|o| o.joined && o.side == c.side) {
                    o.q.cancel(c, ask.cancels, &mut rng);
                }
                for x in leaving.iter_mut().filter(|x| x.joined && x.side == c.side) {
                    x.q.cancel(c, ask.cancels, &mut rng);
                }
            }
            if let Some(f) = fifo.as_mut() {
                f.joins(rows, &step);
            }
        }
        credit.clear();
        // A piece due before this step is valued against the book as it was until now.
        settle(&mut pending, step.ts, &steps.book, ask, &paid, &mut sum);
        steps.apply(&step);
        // An exit bid no longer at the best price of its side moves up to it, once the change is seen and the order lands.
        for x in leaving.iter_mut().filter(|x| x.joined && steps.book.best[x.side] > x.q.price) {
            (x.joined, x.at) = (false, step.ts + 1000 + ask.delay[x.i]);
        }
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
                paid[next] = price;
                let q = Resting { price, left: ask.size[next], ahead, seq };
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
    settle(&mut pending, i64::MAX, &steps.book, ask, &paid, &mut sum);
    sell(&mut leaving, &steps.book, i64::MAX, &paid, &mut sum);
    out.value = (0..n * cols).map(|j| (sum[j] / (out.filled[(j / cols) * h + h - 1].max(1)) as f64) as f32).collect();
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
        let ask = Ask { event: &[0], side: &[0], price: &[0], share: &[share], delay: &[delay], horizons: &[20_000, 100_000], size: &[10], cancels: CancelModel::Pessimistic, marks: None };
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

    /// Yes bids 100 @ 400 and 300 @ 390, no bid 100 @ 590. A taker sells 150 at 30.5 ms (100 of them ahead of us) and
    /// 100 more at 40.5 ms; the bids are then 60 @ 400 (new) and 300 @ 390. Returns filled and (mid mark, sale) per contract.
    fn valued(size: i64, stack: i64, sale_after: i64, close: i64) -> (Vec<i64>, Vec<f32>) {
        let rows = Rows {
            ts: &[0, 0, 0, 30_000, 40_000, 45_000, 200_000], side: &[0, 0, 1, 0, 0, 0, 1], price: &[400, 390, 590, 400, 400, 400, 590],
            size: &[100, 300, 100, -100, -100, 60, 5], snap: &[true, true, true, false, false, false, false], seq: &[0, 0, 0, 1, 2, 3, 4],
        };
        let trades = Trades { ts: &[30_500, 40_500], price: &[400, 400], size: &[150, 100], taker_yes: &[false, false] };
        let marks = Marks { mid: &[20_000], sale: sale_after, stack: &[stack], close, yes_won: true, clip: 500.0, exit: false };
        let ask = Ask { event: &[0], side: &[0], price: &[0], share: &[-1.0], delay: &[10_000], horizons: &[100_000], size: &[size], cancels: CancelModel::Pessimistic, marks: Some(marks) };
        let l = run(&rows, &trades, &ask).unwrap();
        (l.filled, l.value)
    }

    fn fee(p: f64) -> f64 {
        70.0 * p / 1000.0 * (1.0 - p / 1000.0)
    }

    #[test]
    fn a_small_fill_is_sold_at_the_best_bid() {
        // 50 of the 150 reach us at 30.5 ms. The mid 20 ms later is (400 + 410) / 2; the 60 at 400 take the sale.
        let (filled, value) = valued(50, 0, 60_000, i64::MAX);
        assert_eq!(filled, vec![50]);
        assert!((value[0] - 5.0).abs() < 1e-4 && (value[1] as f64 + fee(400.0)).abs() < 1e-4, "{value:?}");
    }

    #[test]
    fn a_large_fill_comes_in_pieces_and_walks_the_book() {
        // 50 at 30.5 ms and 100 at 40.5 ms. Each piece is sold 60 ms after it: the first 50 at 400, the second
        // 60 at 400 and 40 at 390.
        let (filled, value) = valued(150, 0, 60_000, i64::MAX);
        assert_eq!(filled, vec![150]);
        let second = (60.0 * (400.0 - fee(400.0)) + 40.0 * (390.0 - fee(390.0))) / 100.0 - 400.0;
        let want = (50.0 * -fee(400.0) + 100.0 * second) / 150.0;
        assert!((value[1] as f64 - want).abs() < 1e-3, "{value:?} {want}");
        assert!(value[1] < valued(50, 0, 60_000, i64::MAX).1[1]);
    }

    #[test]
    fn our_orders_at_better_prices_are_sold_first() {
        // 60 contracts of depth at 400 go to the stack, so all 50 sell at 390.
        let (_, value) = valued(50, 60, 60_000, i64::MAX);
        assert!((value[1] as f64 - (390.0 - fee(390.0) - 400.0)).abs() < 1e-4, "{value:?}");
        // More than the book holds: what is left is worth nothing, up to the clip.
        assert_eq!(valued(50, 400, 60_000, i64::MAX).1[1], -400.0);
    }

    /// As `valued`, with a no bid of 80 @ 590 and a yes taker buying `bought` at 41 ms, then 30 more at 50 ms once the
    /// no bids moved up to 595. Returns (sale, exit) per contract for a 50-lot filled at 30.5 ms.
    fn left(bought: i64, delay: i64) -> Vec<f32> {
        let rows = Rows {
            ts: &[0, 0, 0, 30_000, 41_000, 42_000, 50_000, 200_000], side: &[0, 0, 1, 0, 1, 1, 1, 1], price: &[400, 390, 590, 400, 590, 595, 595, 590],
            size: &[100, 300, 80, -100, -bought.min(80), 20, -20, 5], snap: &[true, true, true, false, false, false, false, false], seq: &[0, 0, 0, 1, 2, 3, 4, 5],
        };
        let trades = Trades { ts: &[30_500, 41_500, 50_500], price: &[400, 410, 405], size: &[150, bought, 30], taker_yes: &[false, true, true] };
        let marks = Marks { mid: &[20_000], sale: 60_000, stack: &[0], close: i64::MAX, yes_won: true, clip: 500.0, exit: true };
        let ask = Ask { event: &[0], side: &[0], price: &[0], share: &[-1.0], delay: &[delay], horizons: &[100_000], size: &[50], cancels: CancelModel::Pessimistic, marks: Some(marks) };
        run(&rows, &trades, &ask).unwrap().value[1..].to_vec()
    }

    #[test]
    fn a_resting_exit_closes_what_the_other_side_trades_through_to() {
        // Bought 50 yes at 400. The exit bid joins the no side at 590 behind 80 (at 35.5 ms). 100 trade there: 20 reach us
        // and make 1000 - 400 - 590 = 10 each. The bid then follows the best price to 595, behind the 20 there; 30 trade,
        // 10 reach us and make 5 each. The last 20 are sold at 90.5 ms into the yes bid of 390, as the first sale is.
        let v = left(100, 5_000);
        let sale = 390.0 - fee(390.0) - 400.0;
        assert!((v[0] as f64 - sale).abs() < 1e-3, "{v:?}");
        assert!((v[1] as f64 - (20.0 * 10.0 + 10.0 * 5.0 + 20.0 * sale) / 50.0).abs() < 1e-3, "{v:?}");
        // Everything trades: the exit is all maker, and better than any sale.
        assert_eq!(left(130, 5_000)[1], 10.0);
        // Too slow to join before the trades: only the sale is left.
        let slow = left(100, 30_000);
        assert!((slow[1] - slow[0]).abs() < 1e-3, "{slow:?}");
    }

    #[test]
    fn after_the_close_the_payout_stands_in() {
        let (_, value) = valued(50, 0, 60_000, 80_000);
        assert_eq!(value, vec![5.0, 600.0]);
    }
}
