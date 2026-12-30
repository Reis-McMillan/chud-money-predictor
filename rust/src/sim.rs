//! Resting-order simulator for one market.
//!
//! The strategy is at most two post-only orders, a yes bid and a no bid (a yes offer). For every touch
//! event the caller gives each side an entry price and an exit price (a price, [`BEST`] or [`NONE`]).
//! The exit price applies to the side that reduces the position the client knows of, the entry price
//! otherwise; on the reducing side the exit goes first and the entry is used when there is no exit.
//! Time is the matching engine's:
//!
//! - a touch event at engine time `t` (known only to the millisecond, so taken as its end) is seen at
//!   `t + data_delay`, and the resulting cancel or order takes effect `order_delay` later;
//! - a trade that prints before the cancel takes effect still fills us;
//! - the client knows only fills that happened up to the event it is reacting to.
//!
//! The queue is [`crate::queue`]'s. Our orders do not change the recorded flow.
//!
//! With `max_hold`, no contract is held longer than that: once the oldest contract of the position has
//! been held `max_hold`, the client cancels its closing order and sells what is that old into the book at
//! whatever prices are there, `order_delay` later ([`Fill::taker`]).
//!
//! With [`Values`], an order at the best price is kept, pulled or placed by what a fill is worth given its
//! place in the queue. The client does not see that place; it goes by the pro rata estimate.

use crate::book::{Book, Rows, Steps, Touch, NO, ONE, YES};
use std::collections::VecDeque;
use crate::queue::{self, CancelModel, Fifo, Resting, Trades};

/// Rest at the best price of the side.
pub const BEST: i32 = -1;
/// Rest no order.
pub const NONE: i32 = 0;

pub struct Params {
    pub data_delay: i64,
    pub order_delay: i64,
    pub size: i64,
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
    /// Most entry orders sent in the market, as the live engine's stop; 0 for no limit. Exits are never refused.
    pub max_orders: u64,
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
}

#[derive(Default)]
pub struct Outcome {
    pub fills: Vec<Fill>,
    pub orders: u64,
    /// Of `orders`, those that open or add to a position.
    pub entries: u64,
    pub cancels: u64,
    pub rejects: u64,
    /// Order-microseconds spent resting, per side.
    pub resting: [i64; 2],
}

#[derive(Clone, Copy)]
struct Order {
    q: Resting,
    /// The same order under the pro rata estimate, which is all the client has.
    est: Resting,
    placed: i64,
    event: usize,
}

/// `v[(2 * event + side) * (grid.len() + 1) + k]`: value of a fill for an order at the best price with
/// the share `grid[k]` of the level ahead of it, and last for an order placed now.
pub struct Values<'a> {
    pub v: &'a [f32],
    pub grid: &'a [f32],
    /// Keep an order while its value is at least this.
    pub keep: f32,
    /// Place one when its value is at least this.
    pub place: f32,
}

impl Values<'_> {
    fn row(&self, event: usize, side: usize) -> &[f32] {
        let w = self.grid.len() + 1;
        let at = (2 * event + side) * w;
        &self.v[at..at + w]
    }
    fn fresh(&self, event: usize, side: usize) -> f32 {
        self.row(event, side)[self.grid.len()]
    }
    fn at(&self, event: usize, side: usize, share: f32) -> f32 {
        let (row, g) = (self.row(event, side), self.grid);
        let hi = g.partition_point(|&x| x < share).min(g.len() - 1);
        if hi == 0 {
            return row[0];
        }
        let w = ((share - g[hi - 1]) / (g[hi] - g[hi - 1])).clamp(0.0, 1.0);
        row[hi - 1] * (1.0 - w) + row[hi] * w
    }
}

/// What the client decided for a side at the best price, given `Values`.
#[derive(Clone, Copy)]
struct Judged {
    /// The live order this was about, by the time it was placed.
    order: Option<i64>,
    keep: bool,
    /// For an order that was still on its way.
    keep_new: bool,
    place: bool,
}

const WANTED: Judged = Judged { order: None, keep: true, keep_new: true, place: true };

#[derive(Clone, Copy)]
struct Want {
    price: i32,
    size: i64,
    /// Must not buy more than the position it closes.
    exit: bool,
}

struct Decision {
    at: i64,
    event: usize,
    seen: i64,
    want: [Option<Want>; 2],
    /// `Sim::filled` as the client knew it.
    filled: [i64; 2],
    judged: [Judged; 2],
}

struct Sim<'a> {
    p: &'a Params,
    live: [Option<Order>; 2],
    /// Engine time at which the side's last order was completely filled.
    done: [i64; 2],
    out: Outcome,
    pos: i64,
    /// Total bought per side.
    filled: [i64; 2],
    rng: u64,
    /// The position as (engine time bought, size), oldest first.
    lots: VecDeque<(i64, i64)>,
    /// The levels order by order, for [`CancelModel::Matched`].
    fifo: Option<Fifo>,
}

impl Sim<'_> {
    fn decide(&mut self, d: &Decision, steps: &Steps) {
        for s in 0..2 {
            // What filled while the decision was in flight counts against an exit, as it does when an
            // order is amended: the new total includes the part already filled.
            let want = d.want[s].map(|w| if w.exit { Want { size: w.size - (self.filled[s] - d.filled[s]), ..w } } else { w });
            let want = want.filter(|w| w.size > 0);
            if let Some(o) = self.live[s].as_mut() {
                let j = d.judged[s];
                let keep = if j.order == Some(o.placed) { j.keep } else { j.keep_new };
                if let Some(w) = want.filter(|w| w.price == o.q.price && (w.exit || keep)) {
                    o.q.left = o.q.left.min(w.size); // a decrease keeps its place in the queue
                    o.est.left = o.q.left;
                    continue;
                }
                let o = *o;
                self.out.cancels += 1;
                self.out.resting[s] += d.at - o.placed;
                self.live[s] = None;
            }
            let Some(Want { price, size, exit }) = want else { continue };
            if !(exit || d.judged[s].place) {
                continue;
            }
            // Filled after the event being reacted to: the client still thought the order was live.
            if self.done[s] > d.seen {
                continue;
            }
            let other = steps.book.best[1 - s];
            if other > 0 && price >= ONE - other {
                self.out.rejects += 1;
                continue;
            }
            if !exit {
                if self.p.max_orders > 0 && self.out.entries >= self.p.max_orders {
                    continue;
                }
                self.out.entries += 1;
            }
            self.out.orders += 1;
            let ahead = steps.book.size[s][price as usize];
            let seq = self.fifo.as_ref().map_or(0, |f| f.back());
            let q = Resting { price, left: size, ahead, seq };
            self.live[s] = Some(Order { q, est: q, placed: d.at, event: d.event });
        }
    }

    /// A trade whose maker side is `s` at maker price `price`.
    fn trade(&mut self, ts: i64, s: usize, price: i32, size: i64) {
        let Some(o) = self.live[s].as_mut() else { return };
        let avail = o.q.trade(price, size);
        o.est.trade(price, size);
        if avail == 0 {
            return;
        }
        o.est.left = o.q.left; // fills are reported, and a fill means the front was reached
        if price == o.q.price {
            o.est.ahead = 0;
        }
        let (price, event, placed) = (o.q.price, o.event, o.placed);
        let left = o.q.left;
        self.out.fills.push(Fill { ts, side: s as u8, price, size: avail, event, placed, taker: false });
        self.bought(ts, s, avail);
        if left == 0 {
            self.out.resting[s] += ts - placed;
            self.done[s] = ts;
            self.live[s] = None;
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

    /// Sells, at market, contracts held `max_hold` by `now`: the decision is made `max_hold` after the
    /// purchase and takes effect `order_delay` later, against the book as it then is.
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
        // Long yes: sell into the yes bids, i.e. buy no; short: sell into the no bids.
        let (take, buy) = if self.pos > 0 { (YES, NO) } else { (NO, YES) };
        if let Some(o) = self.live[buy].take() {
            self.out.cancels += 1;
            self.out.resting[buy] += now - o.placed;
        }
        let ts = first + wait;
        let mut left = due;
        let mut price = book.best[take];
        while left > 0 && price > 0 {
            let here = book.size[take][price as usize].min(left);
            if here > 0 {
                self.out.fills.push(Fill { ts, side: buy as u8, price: ONE - price, size: here, event: usize::MAX, placed: ts, taker: true });
                self.bought(ts, buy, here);
                left -= here;
            }
            price -= 1;
        }
    }

    fn cancel(&mut self, c: &queue::Cancel) {
        if let Some(o) = self.live[c.side].as_mut() {
            o.q.cancel(c, self.p.cancels, &mut self.rng);
            o.est.cancel(c, CancelModel::ProRata, &mut 0);
        }
    }
}

/// `entry[2 * i + s]`, `exit[2 * i + s]`: prices for side `s` after touch event `i`, in that side's own
/// terms. Event numbering is that of [`crate::events::build`] on the same rows.
pub fn run(rows: &Rows, trades: &Trades, entry: &[i32], exit: &[i32], values: Option<&Values>, p: &Params) -> Result<Outcome, String> {
    if values.is_some_and(|v| v.v.len() != entry.len() * (v.grid.len() + 1)) {
        return Err("values do not match the signals".into());
    }
    let mut steps = Steps::new(rows);
    let rng = if let CancelModel::Random(seed) = p.cancels { seed } else { 0 };
    let mut sim = Sim { p, live: [None; 2], done: [i64::MIN; 2], out: Outcome::default(), pos: 0, filled: [0; 2], rng, lots: VecDeque::new(),
        fifo: (p.cancels == CancelModel::Matched).then(Fifo::new) };
    let mut queue: std::collections::VecDeque<Decision> = Default::default();
    let mut last = Touch::default();
    let (mut t, mut event) = (0usize, 0usize);
    // Trade volume of the current millisecond not yet matched to a decrease: (side, price, size).
    let mut credit: Vec<(usize, i32, i64)> = vec![];
    let mut cancels = vec![];

    while let Some(step) = steps.peek() {
        while t < trades.ts.len() && trades.ts[t] < step.ts + 1000 {
            let ts = trades.ts[t];
            sim.flatten(ts, &steps.book);
            while queue.front().is_some_and(|d| d.at <= ts) {
                let d = queue.pop_front().unwrap();
                sim.decide(&d, &steps);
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
            sim.decide(&d, &steps);
        }
        if step.snapshot {
            // A reconnect: what happened in between is unknown, so no order survives it.
            for s in 0..2 {
                if let Some(o) = sim.live[s].take() {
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
        let at = 2 * event..2 * event + 2;
        let (Some(en), Some(ex)) = (entry.get(at.clone()), exit.get(at)) else { return Err("fewer signals than touch events".into()) };
        let open = touch.two_sided() && step.ts >= p.from && step.ts < p.until;
        let best = [touch.bid, ONE - touch.ask];
        // Position each side would close, and whether it may still add.
        let closes = [-sim.pos, sim.pos];
        let room = [sim.pos + p.size <= p.max_pos, sim.pos - p.size >= -p.max_pos];
        let want = |s: usize| {
            let price = |x: i32| match x {
                BEST => Some(best[s]),
                NONE => None,
                x => Some(x),
            };
            let enter = price(en[s]).filter(|_| room[s]).map(|price| Want { price, size: p.size, exit: false });
            let leave = price(ex[s]).filter(|_| closes[s] > 0).map(|price| Want { price, size: closes[s].min(p.exit_size), exit: true });
            let want = match (leave, enter) {
                // One order does both jobs.
                (Some(l), Some(e)) if l.price == e.price => Some(Want { size: l.size.max(e.size), ..e }),
                (l, e) => l.or(e),
            };
            want.filter(|_| open)
        };
        let judge = |s: usize| {
            let Some(v) = values else { return WANTED };
            let new = v.fresh(event, s);
            let live = sim.live[s].filter(|o| o.q.price == best[s]);
            let share = |o: &Order| o.est.ahead as f32 / steps.book.size[s][best[s] as usize].max(1) as f32;
            Judged {
                order: live.map(|o| o.placed),
                keep: live.is_some_and(|o| v.at(event, s, share(&o)) >= v.keep),
                keep_new: new >= v.keep,
                place: new >= v.place,
            }
        };
        let seen = step.ts + 1000;
        queue.push_back(Decision { at: seen + p.data_delay + p.order_delay, event, seen, want: [want(YES), want(NO)], filled: sim.filled, judged: [judge(YES), judge(NO)] });
        event += 1;
    }
    if entry.len() != 2 * event || exit.len() != 2 * event {
        return Err(format!("{} signals for {event} touch events", entry.len() / 2));
    }
    Ok(sim.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1000;

    struct World {
        ts: Vec<i64>,
        side: Vec<u8>,
        price: Vec<i32>,
        size: Vec<i64>,
        snap: Vec<bool>,
        trades: Vec<(i64, i32, i64, bool)>,
    }

    impl World {
        /// Yes bid 100 @ 400, no bid 100 @ 590 (yes ask 410).
        fn new() -> Self {
            World {
                ts: vec![0, 0], side: vec![0, 1], price: vec![400, 590], size: vec![100, 100],
                snap: vec![true, true], trades: vec![],
            }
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
        fn run(&self, quote: impl Fn(usize) -> [bool; 2], p: Params) -> Outcome {
            self.run_exit(|i| quote(i).map(|q| if q { BEST } else { NONE }), |_| [NONE; 2], p)
        }
        fn run_exit(&self, entry: impl Fn(usize) -> [i32; 2], exit: impl Fn(usize) -> [i32; 2], p: Params) -> Outcome {
            let seq: Vec<i64> = (0..self.ts.len() as i64).map(|i| (i - 1).max(0)).collect();
            let rows = Rows { ts: &self.ts, side: &self.side, price: &self.price, size: &self.size, snap: &self.snap, seq: &seq };
            let col = |f: fn(&(i64, i32, i64, bool)) -> i64| self.trades.iter().map(f).collect::<Vec<_>>();
            let (ts, size) = (col(|t| t.0), col(|t| t.2));
            let price: Vec<i32> = self.trades.iter().map(|t| t.1).collect();
            let taker_yes: Vec<bool> = self.trades.iter().map(|t| t.3).collect();
            let n = crate::events::build(&rows, &ts, &size, &taker_yes, 1).ts.len();
            let (en, ex): (Vec<i32>, Vec<i32>) = ((0..n).flat_map(entry).collect(), (0..n).flat_map(exit).collect());
            run(&rows, &Trades { ts: &ts, price: &price, size: &size, taker_yes: &taker_yes }, &en, &ex, None, &p).unwrap()
        }
    }

    fn params() -> Params {
        Params { data_delay: 10 * MS, order_delay: 10 * MS, size: 10, exit_size: 1000, max_pos: 1000, cancels: CancelModel::Pessimistic, from: 0, until: i64::MAX, max_hold: 0, max_orders: 0 }
    }

    #[test]
    fn the_queue_ahead_is_served_first() {
        let w = World::new().sell(50, 400, 95).delta(60, 0, 400, 50).sell(70, 400, 12);
        let o = w.run(|_| [true, false], params());
        // 100 ahead on joining at 21 ms; 95 then 12 trade, so 7 reach us.
        assert_eq!(o.fills.len(), 1);
        assert_eq!((o.fills[0].size, o.fills[0].price, o.fills[0].side, o.fills[0].placed), (7, 400, 0, 21 * MS));
    }

    #[test]
    fn cancels_ahead_depend_on_the_model() {
        let w = || World::new().delta(50, 0, 400, 100).delta(60, 0, 400, -100).sell(70, 400, 60);
        assert!(w().run(|_| [true, false], params()).fills.is_empty());
        // Half the level cancelled, so half the queue ahead went: 50 ahead, 10 of 60 reach us.
        let o = w().run(|_| [true, false], Params { cancels: CancelModel::ProRata, ..params() });
        assert_eq!(o.fills[0].size, 10);
        let o = w().run(|_| [true, false], Params { cancels: CancelModel::Optimistic, ..params() });
        assert_eq!(o.fills[0].size, 10);
    }

    #[test]
    fn matched_cancels_know_whether_the_order_was_ahead() {
        // 100 from the snapshot and 40 more at 5 ms are ahead of us (we join at 21 ms); 60 join behind at
        // 50 ms. The 40 cancel at 60 ms: only the order-by-order queue moves us up, then 105 trade.
        let w = World::new().delta(5, 0, 400, 40).delta(50, 0, 400, 60).delta(60, 0, 400, -40).sell(80, 400, 105);
        let got = |cancels| w.run(|_| [true, false], Params { cancels, ..params() }).fills.iter().map(|f| f.size).sum::<i64>();
        assert_eq!(got(CancelModel::Matched), 5);
        assert_eq!(got(CancelModel::Pessimistic), 0);
        // Had the cancel been the order behind us, nothing would change.
        let w = World::new().delta(5, 0, 400, 40).delta(50, 0, 400, 60).delta(60, 0, 400, -60).sell(80, 400, 105);
        assert_eq!(w.run(|_| [true, false], Params { cancels: CancelModel::Matched, ..params() }).fills.len(), 0);
    }

    #[test]
    fn random_cancels_are_seeded_and_average_to_pro_rata() {
        // Joined behind 100, then 100 more behind us; a cancel of 100 is ahead of us half the time.
        let w = World::new().delta(50, 0, 400, 100).delta(60, 0, 400, -100).sell(70, 400, 60);
        let hit = |seed| !w.run(|_| [true, false], Params { cancels: CancelModel::Random(seed), ..params() }).fills.is_empty();
        let n = (0..2000).filter(|&k| hit(k)).count();
        assert!((900..1100).contains(&n), "{n}");
        assert!((0..50).all(|k| hit(k) == hit(k)));
    }

    #[test]
    fn a_trade_that_beats_the_cancel_still_fills() {
        // The event at 100 ms says pull; the cancel lands at 121 ms.
        let base = || World::new().delta(100, 1, 590, 5);
        let pull = |i: usize| [i == 0, false];
        let early = base().sell(120, 400, 100).sell(121, 390, 5);
        assert_eq!(early.run(pull, params()).fills.len(), 0);
        let early = base().delta(110, 0, 400, -50).sell(120, 400, 60);
        assert_eq!(early.run(pull, params()).fills[0].size, 10);
        let late = base().delta(110, 0, 400, -50).sell(121, 400, 60);
        assert_eq!(late.run(pull, params()).fills.len(), 0);
    }

    #[test]
    fn a_trade_through_our_price_fills_us() {
        let w = World::new().delta(50, 0, 400, -100).sell(51, 390, 4);
        let o = w.run(|_| [true, false], params());
        assert_eq!((o.fills[0].price, o.fills[0].size), (400, 4));
    }

    #[test]
    fn post_only_orders_do_not_cross() {
        // By the time the order for a 400 bid arrives, someone offers yes at 400.
        let w = World::new().delta(5, 0, 400, -100).delta(5, 1, 600, 10).delta(90, 1, 600, 1);
        let o = w.run(|i| [i == 0, false], params());
        assert_eq!((o.rejects, o.orders), (1, 0));
    }

    #[test]
    fn position_limit_stops_the_side() {
        let mut w = World::new();
        for k in 0..20 {
            w = w.delta(100 * k + 50, 0, 400, 50).sell(100 * k + 90, 400, 50);
        }
        let o = w.run(|_| [true, false], Params { max_pos: 20, ..params() });
        assert!(o.fills.iter().map(|f| f.size).sum::<i64>() <= 20);
    }

    /// Buys 10 yes at 400 by 50 ms, then the market moves up; a taker lifts offers at 420 at 200 ms.
    fn long_then_up() -> World {
        let mut w = World::new().sell(50, 400, 100).delta(51, 0, 400, 50).sell(52, 400, 20);
        w = w.delta(60, 1, 580, 30).delta(100, 1, 590, -100);
        w.trades.push((200 * MS + 500, 420, 35, true));
        w.delta(200, 1, 580, -30).delta(300, 0, 400, 1)
    }

    #[test]
    fn an_exit_rests_away_from_the_best_price_for_the_position_only() {
        let o = long_then_up().run_exit(|_| [BEST, NONE], |_| [NONE, 580], Params { max_pos: 10, ..params() });
        let got: Vec<_> = o.fills.iter().map(|f| (f.side, f.price, f.size)).collect();
        // 30 were queued at 580 or joined after us; 35 trade there, and no more than the 10 held are sold.
        assert_eq!(got[0], (0, 400, 10));
        assert!(got[1..].iter().all(|f| f.0 == 1 && f.1 == 580));
        assert!(got[1..].iter().map(|f| f.2).sum::<i64>() <= 10 && got.len() > 1);
    }

    #[test]
    fn contracts_held_too_long_are_sold_into_the_book() {
        // Long 10 yes at 400 by 50 ms; nobody lifts the offer. With a 100 ms limit, they are sold into
        // the yes bids 100 + 10 ms after the purchase, at the bid as it then is, and the exit is cancelled.
        let mut w = World::new().sell(50, 400, 100).delta(51, 0, 400, 50).sell(52, 400, 20);
        w = w.delta(60, 0, 390, 3).delta(120, 0, 395, 4).delta(130, 0, 395, 1).delta(400, 0, 395, 1);
        let p = Params { max_pos: 10, max_hold: 100 * MS, ..params() };
        let o = w.run_exit(|_| [BEST, NONE], |_| [NONE, 550], p);
        let bought: Vec<_> = o.fills.iter().filter(|f| !f.taker).collect();
        let sold: Vec<_> = o.fills.iter().filter(|f| f.taker).collect();
        assert_eq!(bought.iter().map(|f| f.size).sum::<i64>(), 10);
        let t0 = bought[0].ts;
        assert!(sold.iter().all(|f| f.side == 1 && f.ts == t0 + 110 * MS));
        assert_eq!(sold.iter().map(|f| f.size).sum::<i64>(), 10);
        // The bids then: 30 left at 400 (100 + 50 - 120 traded), so all 10 go at 400, i.e. no bought at 600.
        assert!(sold.iter().all(|f| f.price == 600), "{sold:?}");
        // Without the limit the position is still held.
        let o = w.run_exit(|_| [BEST, NONE], |_| [NONE, 550], Params { max_pos: 10, ..params() });
        assert!(o.fills.iter().all(|f| !f.taker));
    }

    #[test]
    fn a_flat_client_places_no_exit() {
        let o = long_then_up().run_exit(|_| [NONE; 2], |_| [390, 580], params());
        assert_eq!((o.orders, o.fills.len()), (0, 0));
    }

    #[test]
    fn a_fill_in_flight_shrinks_the_replacement() {
        // Long 10, offering all of it at 590. 7 fill at 115 ms, after the client saw the 100 ms event
        // that moves the exit to 585 and before that takes effect.
        let mut w = World::new().delta(1, 1, 570, 5).sell(50, 400, 110).delta(51, 0, 400, 50).delta(80, 1, 590, 1);
        w = w.delta(100, 0, 400, 1);
        w.trades.push((115 * MS + 500, 410, 107, true));
        w = w.delta(115, 1, 590, -101);
        w.trades.push((150 * MS + 500, 420, 50, true));
        w = w.delta(150, 1, 570, 1);
        let o = w.run_exit(|i| if i == 0 { [BEST, NONE] } else { [NONE; 2] }, |i| if i < 4 { [NONE, 590] } else { [NONE, 585] }, params());
        let sold: i64 = o.fills.iter().filter(|f| f.side == 1).map(|f| f.size).sum();
        let bought: i64 = o.fills.iter().filter(|f| f.side == 0).map(|f| f.size).sum();
        assert_eq!((bought, sold), (10, 10), "{:?}", o.fills);
    }
}
