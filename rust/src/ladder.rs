//! Resting-order simulator for one market with several orders a side: [`crate::sim`] for a strategy that picks a size
//! at each of a few prices.
//!
//! For every touch event the caller gives each side a size to rest at the best price and at 1, 2 ... ticks behind
//! it (0 for none), and an exit price per size of position ([`Params::buckets`]). Times, delays, the queue, post-only
//! and the holding limit are those of `sim.rs`. What differs:
//!
//! - **Standing orders.** An order whose price is still wanted stays, with its place in the queue. If less is wanted
//!   there, the newest orders at the price are reduced first. If more is wanted, an order for the difference joins
//!   the back, but only when the difference is at least [`Params::topup`] of what is wanted, so that small changes
//!   of mind do not churn. Orders at prices no longer wanted are cancelled.
//! - **Our orders share the flow.** A trade serves our orders in order of priority (price, then age), and what one
//!   takes is not there for the next. Together they never fill more than the trade.
//! - **Position.** The position the client knows of, plus everything it wants resting on a side, stays within
//!   `max_pos`; sizes are cut from the deepest price first. The side that reduces the position also carries one exit
//!   order for the position, at the exit price of the bucket nearest to it.

use crate::book::{Book, Rows, Steps, Touch, NO, ONE, YES};
use crate::queue::{self, CancelModel, Fifo, Resting, Trades};
use crate::sim::{BEST, NONE};
use std::collections::VecDeque;

pub struct Params<'a> {
    pub data_delay: i64,
    pub order_delay: i64,
    /// Prices a side: the best and `levels - 1` ticks behind it.
    pub levels: usize,
    /// Position sizes the exit prices are given for, ascending.
    pub buckets: &'a [i64],
    /// Largest exit order; an exit is never larger than the position.
    pub exit_size: i64,
    /// Largest absolute net position (yes minus no).
    pub max_pos: i64,
    pub cancels: CancelModel,
    /// Orders are wanted only for events with `from <= ts < until`.
    pub from: i64,
    pub until: i64,
    /// Longest a contract is held before it is sold at market; 0 for no limit.
    pub max_hold: i64,
    /// Add to a standing price only when at least this share of the wanted size is missing.
    pub topup: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fill {
    pub ts: i64,
    pub side: u8,
    /// Price paid for the side bought.
    pub price: i32,
    pub size: i64,
    /// Touch event whose decision placed the order.
    pub event: usize,
    /// Engine time at which the order joined the queue.
    pub placed: i64,
    /// Sold into the book by the holding limit, not a resting order.
    pub taker: bool,
    /// Ticks behind the best price the order was placed at; -1 for an exit or a sale.
    pub level: i8,
    /// Size the order was placed with.
    pub order: i64,
}

#[derive(Default)]
pub struct Outcome {
    pub fills: Vec<Fill>,
    pub orders: u64,
    pub cancels: u64,
    pub rejects: u64,
    /// Order-microseconds spent resting, per side.
    pub resting: [i64; 2],
}

#[derive(Clone, Copy)]
struct Order {
    q: Resting,
    placed: i64,
    event: usize,
    level: i8,
    size: i64,
}

impl Order {
    fn exit(&self) -> bool {
        self.level < 0
    }
}

#[derive(Clone, Copy)]
struct Want {
    price: i32,
    size: i64,
    level: i8,
}

struct Decision {
    at: i64,
    event: usize,
    seen: i64,
    entries: [Vec<Want>; 2],
    exit: [Option<Want>; 2],
    /// `Sim::filled` as the client knew it.
    filled: [i64; 2],
}

struct Sim<'a> {
    p: &'a Params<'a>,
    /// Per side, by priority: best price first, then oldest.
    live: [Vec<Order>; 2],
    /// Per side and price, engine time at which an order there was last completely filled.
    done: [Vec<i64>; 2],
    out: Outcome,
    pos: i64,
    filled: [i64; 2],
    rng: u64,
    /// The position as (engine time bought, size), oldest first.
    lots: VecDeque<(i64, i64)>,
    fifo: Option<Fifo>,
}

impl Sim<'_> {
    fn drop_order(&mut self, s: usize, i: usize, now: i64) {
        let o = self.live[s].remove(i);
        self.out.cancels += 1;
        self.out.resting[s] += now - o.placed;
    }

    fn place(&mut self, s: usize, w: Want, d: &Decision, book: &Book) {
        // Filled after the event being reacted to: the client still thought that order was live.
        if self.done[s][w.price as usize] > d.seen {
            return;
        }
        let other = book.best[1 - s];
        if other > 0 && w.price >= ONE - other {
            self.out.rejects += 1;
            return;
        }
        self.out.orders += 1;
        let seq = self.fifo.as_ref().map_or(0, |f| f.back());
        let q = Resting { price: w.price, left: w.size, ahead: book.size[s][w.price as usize], seq };
        let at = self.live[s].partition_point(|o| o.q.price >= w.price);
        self.live[s].insert(at, Order { q, placed: d.at, event: d.event, level: w.level, size: w.size });
    }

    fn decide(&mut self, d: &Decision, book: &Book) {
        for s in 0..2 {
            // What filled while the decision was in flight counts against an exit, as when an order is amended.
            let exit = d.exit[s].map(|w| Want { size: w.size - (self.filled[s] - d.filled[s]), ..w }).filter(|w| w.size > 0);
            match (self.live[s].iter().position(Order::exit), exit) {
                (Some(i), Some(w)) if self.live[s][i].q.price == w.price => {
                    let o = &mut self.live[s][i];
                    o.q.left = o.q.left.min(w.size); // a decrease keeps its place in the queue
                }
                (Some(i), w) => {
                    self.drop_order(s, i, d.at);
                    if let Some(w) = w {
                        self.place(s, w, d, book);
                    }
                }
                (None, Some(w)) => self.place(s, w, d, book),
                (None, None) => {}
            }
            let wants = &d.entries[s];
            let mut i = 0;
            while i < self.live[s].len() {
                let o = &self.live[s][i];
                if !o.exit() && !wants.iter().any(|w| w.price == o.q.price) {
                    self.drop_order(s, i, d.at);
                } else {
                    i += 1;
                }
            }
            for &w in wants {
                let at = |o: &Order| !o.exit() && o.q.price == w.price;
                let have: i64 = self.live[s].iter().filter(|o| at(o)).map(|o| o.q.left).sum();
                if have > w.size {
                    let mut excess = have - w.size;
                    // Newest first: among equal prices the vector is oldest first.
                    let mut i = self.live[s].len();
                    while excess > 0 && i > 0 {
                        i -= 1;
                        if !at(&self.live[s][i]) {
                            continue;
                        }
                        let cut = self.live[s][i].q.left.min(excess);
                        self.live[s][i].q.left -= cut;
                        excess -= cut;
                        if self.live[s][i].q.left == 0 {
                            self.drop_order(s, i, d.at);
                        }
                    }
                } else if have == 0 || (w.size - have) as f64 >= self.p.topup * w.size as f64 {
                    self.place(s, Want { size: w.size - have, ..w }, d, book);
                }
            }
        }
    }

    /// A trade whose maker side is `s` at maker price `price`: our orders take from it in order of priority.
    fn trade(&mut self, ts: i64, s: usize, price: i32, size: i64) {
        let (mut rest, mut i) = (size, 0);
        while i < self.live[s].len() {
            let o = &mut self.live[s][i];
            let got = o.q.trade(price, rest);
            if got == 0 {
                i += 1;
                continue;
            }
            rest -= got;
            let o = *o;
            self.out.fills.push(Fill { ts, side: s as u8, price: o.q.price, size: got, event: o.event, placed: o.placed, taker: false, level: o.level, order: o.size });
            self.bought(ts, s, got);
            if o.q.left == 0 {
                self.out.resting[s] += ts - o.placed;
                self.done[s][o.q.price as usize] = ts;
                self.live[s].remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Position and lots after buying `size` of side `s` at `ts`.
    fn bought(&mut self, ts: i64, s: usize, size: i64) {
        self.filled[s] += size;
        let signed = if s == YES { size } else { -size };
        let mut left = size;
        if self.pos != 0 && (self.pos > 0) != (signed > 0) {
            while left > 0 {
                let Some(front) = self.lots.front_mut() else { break };
                let take = front.1.min(left);
                front.1 -= take;
                left -= take;
                if front.1 == 0 {
                    self.lots.pop_front();
                }
            }
        }
        if left > 0 {
            self.lots.push_back((ts, left));
        }
        self.pos += signed;
    }

    /// Sells, at market, contracts held `max_hold` by `now`; see `sim.rs`. The exit order is cancelled, the others stay.
    fn flatten(&mut self, now: i64, book: &Book) {
        if self.p.max_hold <= 0 {
            return;
        }
        let wait = self.p.max_hold + self.p.order_delay;
        let Some(&(first, _)) = self.lots.front() else { return };
        if first + wait > now {
            return;
        }
        let due: i64 = self.lots.iter().take_while(|l| l.0 + wait <= now).map(|l| l.1).sum();
        let (take, buy) = if self.pos > 0 { (YES, NO) } else { (NO, YES) };
        if let Some(i) = self.live[buy].iter().position(Order::exit) {
            self.drop_order(buy, i, now);
        }
        let ts = first + wait;
        let (mut left, mut price) = (due, book.best[take]);
        while left > 0 && price > 0 {
            let here = book.size[take][price as usize].min(left);
            if here > 0 {
                self.out.fills.push(Fill { ts, side: buy as u8, price: ONE - price, size: here, event: usize::MAX, placed: ts, taker: true, level: -1, order: due });
                self.bought(ts, buy, here);
                left -= here;
            }
            price -= 1;
        }
    }

    fn cancel(&mut self, c: &queue::Cancel) {
        let (model, rng) = (self.p.cancels, &mut self.rng);
        for o in self.live[c.side].iter_mut() {
            o.q.cancel(c, model, rng);
        }
    }
}

/// The tick at a touch: a tenth of a cent in the outer tenths of the price range, a cent between.
pub fn tick(t: &Touch) -> i32 {
    let m2 = t.bid + t.ask;
    if !(200..=1800).contains(&m2) { 1 } else { 10 }
}

/// `entry[(2 * i + s) * levels + k]`: size for side `s` to rest `k` ticks behind its best price after touch event
/// `i`. `exit[(2 * i + s) * buckets + b]`: price (own terms, [`BEST`] or [`NONE`]) at which side `s` closes a position
/// of about `buckets[b]`. Event numbering is that of [`crate::events::build`] on the same rows.
pub fn run(rows: &Rows, trades: &Trades, entry: &[i32], exit: &[i32], p: &Params) -> Result<Outcome, String> {
    let (nl, nb) = (p.levels, p.buckets.len());
    if nl == 0 || nb == 0 || !entry.len().is_multiple_of(2 * nl) || !exit.len().is_multiple_of(2 * nb) || exit.len() / (2 * nb) != entry.len() / (2 * nl) {
        return Err("entry sizes and exit prices do not match the levels and buckets".into());
    }
    let mut steps = Steps::new(rows);
    let rng = if let CancelModel::Random(seed) = p.cancels { seed } else { 0 };
    let mut sim = Sim {
        p, live: [vec![], vec![]], done: [vec![i64::MIN; ONE as usize + 1], vec![i64::MIN; ONE as usize + 1]], out: Outcome::default(), pos: 0, filled: [0; 2], rng,
        lots: VecDeque::new(), fifo: (p.cancels == CancelModel::Matched).then(Fifo::new),
    };
    let mut queue: VecDeque<Decision> = Default::default();
    let mut last = Touch::default();
    let (mut t, mut event) = (0usize, 0usize);
    let mut credit: Vec<(usize, i32, i64)> = vec![];
    let mut cancels = vec![];

    while let Some(step) = steps.peek() {
        while t < trades.ts.len() && trades.ts[t] < step.ts + 1000 {
            let ts = trades.ts[t];
            sim.flatten(ts, &steps.book);
            while queue.front().is_some_and(|d| d.at <= ts) {
                let d = queue.pop_front().unwrap();
                sim.decide(&d, &steps.book);
            }
            let (s, price) = trades.maker(t);
            sim.trade(ts, s, price, trades.size[t]);
            if let Some(f) = sim.fifo.as_mut() {
                f.trade(s, price, trades.size[t]);
            }
            if ts >= step.ts {
                credit.push((s, price, trades.size[t]));
            }
            t += 1;
        }
        sim.flatten(step.ts, &steps.book);
        while queue.front().is_some_and(|d| d.at <= step.ts) {
            let d = queue.pop_front().unwrap();
            sim.decide(&d, &steps.book);
        }
        if step.snapshot {
            // A reconnect: what happened in between is unknown, so no order survives it.
            for s in 0..2 {
                for o in std::mem::take(&mut sim.live[s]) {
                    sim.out.resting[s] += step.ts - o.placed;
                }
            }
            if let Some(f) = sim.fifo.as_mut() {
                f.snapshot(rows, &step);
            }
        } else if steps.book.ready {
            queue::cancels(rows, &step, &steps.book, &mut credit, &mut cancels, sim.fifo.as_mut());
            cancels.iter().for_each(|c| sim.cancel(c));
            if let Some(f) = sim.fifo.as_mut() {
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
        if (event + 1) * 2 * nl > entry.len() {
            return Err("fewer signals than touch events".into());
        }
        let open = touch.two_sided() && step.ts >= p.from && step.ts < p.until;
        let best = [touch.bid, ONE - touch.ask];
        let tk = tick(&touch);
        let closes = [-sim.pos, sim.pos];
        let mut entries: [Vec<Want>; 2] = [vec![], vec![]];
        let mut leave = [None; 2];
        for s in 0..2 {
            if !open {
                break;
            }
            if closes[s] > 0 {
                let b = (0..nb).min_by_key(|&b| (p.buckets[b] - closes[s]).abs()).unwrap();
                let price = match exit[(2 * event + s) * nb + b] {
                    BEST => best[s],
                    x => x,
                };
                if price != NONE {
                    leave[s] = Some(Want { price, size: closes[s].min(p.exit_size), level: -1 });
                }
            }
            // Room to add on this side, beyond what the exit order will buy.
            let mut room = p.max_pos + closes[s] - leave[s].map_or(0, |w: Want| w.size);
            for k in 0..nl {
                let size = (entry[(2 * event + s) * nl + k] as i64).min(room);
                let price = best[s] - k as i32 * tk;
                if size <= 0 || price <= 0 {
                    continue;
                }
                match leave[s] {
                    // One order does both jobs at a price: the larger of the two.
                    Some(l) if l.price == price => {
                        if size > l.size {
                            leave[s] = None;
                            room += l.size;
                            let size = (entry[(2 * event + s) * nl + k] as i64).min(room);
                            entries[s].push(Want { price, size, level: k as i8 });
                            room -= size;
                        }
                    }
                    _ => {
                        entries[s].push(Want { price, size, level: k as i8 });
                        room -= size;
                    }
                }
            }
        }
        let seen = step.ts + 1000;
        queue.push_back(Decision { at: seen + p.data_delay + p.order_delay, event, seen, entries, exit: leave, filled: sim.filled });
        event += 1;
    }
    if entry.len() != 2 * nl * event {
        return Err(format!("{} signals for {event} touch events", entry.len() / (2 * nl)));
    }
    Ok(sim.out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim;

    const MS: i64 = 1000;

    #[derive(Clone)]
    struct World {
        ts: Vec<i64>,
        side: Vec<u8>,
        price: Vec<i32>,
        size: Vec<i64>,
        snap: Vec<bool>,
        trades: Vec<(i64, i32, i64, bool)>,
    }

    impl World {
        /// Yes bids 100 @ 400 and 100 @ 390, no bid 100 @ 590 (yes ask 410).
        fn new() -> Self {
            World { ts: vec![0, 0, 0], side: vec![0, 0, 1], price: vec![400, 390, 590], size: vec![100, 100, 100], snap: vec![true; 3], trades: vec![] }
        }
        fn delta(mut self, ms: i64, side: u8, price: i32, size: i64) -> Self {
            self.ts.push(ms * MS);
            self.side.push(side);
            self.price.push(price);
            self.size.push(size);
            self.snap.push(false);
            self
        }
        /// A taker selling yes into the yes bid, with the delta it causes.
        fn sell(mut self, ms: i64, price: i32, size: i64) -> Self {
            self.trades.push((ms * MS + 500, price, size, false));
            self.delta(ms, 0, price, -size)
        }
        fn with<T>(&self, f: impl FnOnce(&Rows, &Trades, usize) -> T) -> T {
            let seq: Vec<i64> = (0..self.ts.len() as i64).map(|i| (i - 2).max(0)).collect();
            let rows = Rows { ts: &self.ts, side: &self.side, price: &self.price, size: &self.size, snap: &self.snap, seq: &seq };
            let ts: Vec<i64> = self.trades.iter().map(|t| t.0).collect();
            let size: Vec<i64> = self.trades.iter().map(|t| t.2).collect();
            let price: Vec<i32> = self.trades.iter().map(|t| t.1).collect();
            let taker_yes: Vec<bool> = self.trades.iter().map(|t| t.3).collect();
            let n = crate::events::build(&rows, &ts, &size, &taker_yes, 1).ts.len();
            f(&rows, &Trades { ts: &ts, price: &price, size: &size, taker_yes: &taker_yes }, n)
        }
        /// `entry(event)` gives [yes sizes by level, no sizes by level]; no exits.
        fn run(&self, levels: usize, entry: impl Fn(usize) -> [Vec<i32>; 2], p: Params) -> Outcome {
            self.run_exit(levels, entry, |_| [NONE; 2], p)
        }
        fn run_exit(&self, levels: usize, entry: impl Fn(usize) -> [Vec<i32>; 2], exit: impl Fn(usize) -> [i32; 2], p: Params) -> Outcome {
            self.with(|rows, trades, n| {
                let en: Vec<i32> = (0..n).flat_map(|i| entry(i).into_iter().flatten().collect::<Vec<_>>()).collect();
                let ex: Vec<i32> = (0..n).flat_map(&exit).collect();
                run(rows, trades, &en, &ex, &Params { levels, ..p }).unwrap()
            })
        }
    }

    fn params() -> Params<'static> {
        Params { data_delay: 10 * MS, order_delay: 10 * MS, levels: 1, buckets: &[10], exit_size: 100_000, max_pos: 100_000, cancels: CancelModel::Pessimistic, from: 0, until: i64::MAX, max_hold: 0, topup: 0.25 }
    }

    fn sizes(o: &Outcome) -> Vec<(u8, i32, i64, i8)> {
        o.fills.iter().map(|f| (f.side, f.price, f.size, f.level)).collect()
    }

    #[test]
    fn one_level_without_top_ups_is_the_single_order_simulator() {
        let mut w = World::new().sell(50, 400, 95).delta(60, 0, 400, 50).sell(70, 400, 12).delta(80, 1, 590, 5);
        w = w.delta(110, 0, 400, -43).sell(120, 390, 60).delta(130, 0, 395, 20).sell(140, 395, 25).delta(300, 1, 590, 1);
        w.trades.push((200 * MS + 500, 410, 30, true));
        w = w.delta(200, 1, 590, -30);
        for cancels in [CancelModel::Pessimistic, CancelModel::ProRata, CancelModel::Optimistic, CancelModel::Matched] {
            let got = w.run(1, |_| [vec![10], vec![10]], Params { cancels, topup: 2.0, ..params() });
            let want = w.with(|rows, trades, n| {
                let p = sim::Params { data_delay: 10 * MS, order_delay: 10 * MS, size: 10, exit_size: 100_000, max_pos: 100_000, cancels, from: 0, until: i64::MAX, max_hold: 0, max_orders: 0 };
                sim::run(rows, trades, &vec![BEST; 2 * n], &vec![NONE; 2 * n], None, &p).unwrap()
            });
            let a: Vec<_> = got.fills.iter().map(|f| (f.ts, f.side, f.price, f.size, f.placed)).collect();
            let b: Vec<_> = want.fills.iter().map(|f| (f.ts, f.side, f.price, f.size, f.placed)).collect();
            assert!(!a.is_empty());
            assert_eq!(a, b);
            assert_eq!((got.orders, got.cancels, got.rejects), (want.orders, want.cancels, want.rejects));
        }
    }

    #[test]
    fn levels_rest_together_and_share_a_sweep() {
        // 10 at the best price (400) and 20 a tick behind (390), each behind 100. A taker sells 105 at 400, then 130
        // at 390: 5 reach the first order; of the second print the first order takes its other 5 (the print went
        // through its price), which leaves 125 for the level behind: 100 ahead, 20 for us.
        let w = World::new().sell(50, 400, 100).sell(51, 390, 100).delta(300, 1, 590, 1);
        let mut w2 = w.clone();
        w2.trades[0].2 = 105;
        w2.trades[1].2 = 130;
        let o = w2.run(2, |_| [vec![10, 20], vec![0, 0]], params());
        assert_eq!(sizes(&o), vec![(0, 400, 5, 0), (0, 400, 5, 0), (0, 390, 20, 1)]);
        assert!(o.fills.iter().all(|f| f.placed == 21 * MS));
        // With exactly 125 at 390 the first order's 5 leave 120: 100 ahead and 20 for us; with 124, only 19.
        w2.trades[1].2 = 124;
        let o = w2.run(2, |_| [vec![10, 20], vec![0, 0]], params());
        assert_eq!(sizes(&o)[2], (0, 390, 19, 1));
    }

    #[test]
    fn a_standing_order_keeps_its_place_and_is_reduced_in_place() {
        // Joins at 21 ms behind 100. 40 more join behind us at 30 ms. The size wanted drops to 4 at event 1; the
        // order stays where it is, so the 104 sold at 80 ms fill all 4. A new order would have been behind 140.
        let w = World::new().delta(30, 0, 400, 40).sell(80, 400, 104).delta(300, 1, 590, 1);
        let o = w.run(1, |i| [vec![if i == 0 { 10 } else { 4 }], vec![0]], params());
        assert_eq!(sizes(&o), vec![(0, 400, 4, 0)]);
        assert_eq!((o.fills[0].placed, o.fills[0].order, o.cancels), (21 * MS, 10, 0));
    }

    #[test]
    fn more_is_added_at_the_back_only_when_enough_is_missing() {
        // 10 wanted, then 12 (too little missing), then 30: one more order of 20, behind the 40 that joined at 30 ms.
        let w = World::new().delta(30, 0, 400, 40).delta(100, 1, 590, 1).sell(200, 400, 150).delta(300, 1, 590, 1);
        let o = w.run(1, |i| [vec![[10, 12, 30, 30, 30][i.min(4)]], vec![0]], params());
        // 150 sold: 100 ahead, our 10, then the 40 between; 0 reach the second order (150 - 10 - 140 = 0).
        assert_eq!(sizes(&o), vec![(0, 400, 10, 0)]);
        let w = World::new().delta(30, 0, 400, 40).delta(100, 1, 590, 1).sell(200, 400, 165).delta(300, 1, 590, 1);
        let o = w.run(1, |i| [vec![[10, 12, 30, 30, 30][i.min(4)]], vec![0]], params());
        assert_eq!(sizes(&o), vec![(0, 400, 10, 0), (0, 400, 15, 0)]);
        // The first order from event 0, the second, of 20, from event 2 (seen at 101 ms, effective 20 ms later).
        assert_eq!(o.fills.iter().map(|f| (f.placed, f.order)).collect::<Vec<_>>(), vec![(21 * MS, 10), (121 * MS, 20)]);
    }

    #[test]
    fn an_unwanted_price_is_cancelled() {
        let w = World::new().delta(30, 1, 590, 1).sell(80, 390, 150).delta(300, 1, 590, 1);
        let o = w.run(2, |i| [vec![0, if i == 0 { 10 } else { 0 }], vec![0, 0]], params());
        assert_eq!((o.fills.len(), o.orders, o.cancels), (0, 1, 1));
    }

    #[test]
    fn the_position_limit_cuts_the_deepest_price_first() {
        let mut w = World::new();
        for k in 0..6 {
            w = w.delta(100 * k + 40, 0, 400, 300).delta(100 * k + 41, 0, 390, 300).sell(100 * k + 90, 400, 400).sell(100 * k + 91, 390, 400);
        }
        let o = w.run(2, |_| [vec![10, 20], vec![0, 0]], Params { max_pos: 25, ..params() });
        let bought: i64 = o.fills.iter().map(|f| f.size).sum();
        assert!(bought > 10 && bought <= 25 + 15, "{bought}");
        // The first set of orders is 10 at the best price and only 15 behind it.
        assert!(o.fills.iter().filter(|f| f.level == 1).all(|f| f.order <= 15), "{:?}", o.fills);
    }

    #[test]
    fn the_exit_price_follows_the_size_of_the_position() {
        // Long 10 by 50 ms; the yes ask is 410, a no bid of 590. Positions near 10 exit at 590, near 100 not at all.
        let base = World::new().sell(50, 400, 110).delta(100, 0, 400, 1);
        let mut w = base.clone();
        w.trades.push((200 * MS + 500, 410, 150, true));
        w = w.delta(200, 1, 590, -100).delta(300, 0, 400, 1);
        let entry = |i: usize| [vec![if i == 0 { 10 } else { 0 }], vec![0]];
        let p = |buckets: &'static [i64]| Params { buckets, ..params() };
        let o = w.run_exit(1, entry, |_| [NONE, 590], p(&[10]));
        assert_eq!(sizes(&o), vec![(0, 400, 10, 0), (1, 590, 10, -1)]);
        let exits = |i: usize| if i < 1000 { vec![NONE, NONE, 590, NONE] } else { vec![] };
        let o = w.with(|rows, trades, n| {
            let en: Vec<i32> = (0..n).flat_map(|i| entry(i).into_iter().flatten().collect::<Vec<_>>()).collect();
            let ex: Vec<i32> = (0..n).flat_map(exits).collect();
            run(rows, trades, &en, &ex, &p(&[10, 100])).unwrap()
        });
        assert_eq!(sizes(&o), vec![(0, 400, 10, 0), (1, 590, 10, -1)]);
        let o = w.with(|rows, trades, n| {
            let en: Vec<i32> = (0..n).flat_map(|i| entry(i).into_iter().flatten().collect::<Vec<_>>()).collect();
            let ex: Vec<i32> = (0..n).flat_map(exits).collect();
            run(rows, trades, &en, &ex, &p(&[1, 9])).unwrap()
        });
        // Nearest bucket is 9, whose exit price for the no side is none.
        assert_eq!(sizes(&o), vec![(0, 400, 10, 0)]);
    }

    #[test]
    fn contracts_held_too_long_are_sold_into_the_book() {
        let mut w = World::new().sell(50, 400, 110).delta(51, 0, 400, 50);
        w = w.delta(60, 0, 380, 3).delta(400, 0, 395, 1);
        let o = w.run_exit(1, |i| [vec![if i == 0 { 10 } else { 0 }], vec![0]], |_| [NONE, 550], Params { max_hold: 100 * MS, ..params() });
        let sold: Vec<_> = o.fills.iter().filter(|f| f.taker).collect();
        assert_eq!(sold.iter().map(|f| f.size).sum::<i64>(), 10);
        assert!(sold.iter().all(|f| f.side == 1 && f.price == 600 && f.level == -1));
    }
}
