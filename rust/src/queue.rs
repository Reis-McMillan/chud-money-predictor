//! One order's place in a price level, and which part of a book change was trades and which cancels.
//!
//! An order joins behind everything at its price. Trades there consume the queue first, a trade through
//! the price fills it. The part of a decrease that trades do not explain is cancels, and the feed does
//! not say whose; see [`CancelModel`].

use crate::book::{Book, Rows, Step, NO, ONE, YES};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CancelModel {
    /// Cancels come from behind us for as long as the level size allows.
    Pessimistic,
    /// Each cancel is one order, ahead of us with probability (size ahead) / (level size).
    Random(u64),
    /// The mean of `Random`: cancels are spread evenly over the level.
    ProRata,
    /// Cancels come from ahead of us first.
    Optimistic,
    /// Each level is rebuilt order by order ([`Fifo`]): an increase is one order joining the back, trades
    /// take from the front, and a cancel removes the resting order of exactly its size, so whether it was
    /// ahead of us is read from the data. A cancel that matches no order counts pro rata.
    Matched,
}

pub struct Trades<'a> {
    pub ts: &'a [i64],
    /// Yes price.
    pub price: &'a [i32],
    pub size: &'a [i64],
    pub taker_yes: &'a [bool],
}

impl Trades<'_> {
    /// Side of the maker that trade `i` hit, and the price in that side's terms.
    pub fn maker(&self, i: usize) -> (usize, i32) {
        if self.taker_yes[i] { (NO, ONE - self.price[i]) } else { (YES, self.price[i]) }
    }
}

#[derive(Clone, Copy)]
pub struct Resting {
    pub price: i32,
    pub left: i64,
    pub ahead: i64,
    /// [`Fifo`] numbering: orders numbered below this are ahead of us.
    pub seq: u64,
}

impl Resting {
    /// Contracts filled by a trade of `size` whose maker side is ours, at maker price `price`.
    pub fn trade(&mut self, price: i32, size: i64) -> i64 {
        let reached = match price.cmp(&self.price) {
            std::cmp::Ordering::Greater => 0,
            std::cmp::Ordering::Less => size,
            std::cmp::Ordering::Equal => {
                let past = size - self.ahead;
                self.ahead = (self.ahead - size).max(0);
                past.max(0)
            }
        };
        let filled = reached.min(self.left);
        self.left -= filled;
        filled
    }

    pub fn cancel(&mut self, c: &Cancel, model: CancelModel, rng: &mut u64) {
        if c.price != self.price {
            return;
        }
        let share = if c.before > 0 { self.ahead.min(c.before) as f64 / c.before as f64 } else { 0.0 };
        self.ahead -= match model {
            CancelModel::Matched => match c.order {
                Some(id) if id < self.seq => c.size,
                Some(_) => 0,
                None => (c.size as f64 * share) as i64,
            },
            CancelModel::Pessimistic => 0,
            CancelModel::Random(_) => if uniform(rng) < share { c.size } else { 0 },
            CancelModel::ProRata => (c.size as f64 * share) as i64,
            CancelModel::Optimistic => c.size,
        };
        self.ahead = self.ahead.min((c.before - c.size).max(0)).max(0);
    }
}

pub struct Cancel {
    pub side: usize,
    pub price: i32,
    pub size: i64,
    /// Level size once the trades of the same change are taken out.
    pub before: i64,
    /// The order it removed, by [`Fifo`] numbering, if one matched.
    pub order: Option<u64>,
}

/// Every price level as a queue of (size, number) orders, oldest first. Orders from a snapshot are one
/// block numbered 0, ahead of everything.
#[derive(Default)]
pub struct Fifo {
    q: [std::collections::HashMap<i32, std::collections::VecDeque<(i64, u64)>>; 2],
    next: u64,
    /// Contracts of orders dropped because a larger print showed they were gone already.
    pub stale: i64,
    pub matched: i64,
    pub unmatched: i64,
}

impl Fifo {
    pub fn new() -> Self {
        Fifo { next: 1, ..Default::default() }
    }

    /// Number a new order of ours would get: it is behind everything resting now.
    pub fn back(&self) -> u64 {
        self.next
    }

    /// Number for an order with `ahead` contracts in front of it at the level.
    pub fn at(&self, side: usize, price: i32, ahead: i64) -> u64 {
        let mut seen = 0;
        for &(size, id) in self.q[side].get(&price).into_iter().flatten() {
            if seen >= ahead {
                return id;
            }
            seen += size;
        }
        self.next
    }

    pub fn snapshot(&mut self, rows: &Rows, step: &Step) {
        self.q = Default::default();
        for i in step.from..step.to {
            if rows.size[i] > 0 {
                self.q[rows.side[i] as usize].entry(rows.price[i]).or_default().push_back((rows.size[i], 0));
            }
        }
    }

    /// A print of `size` against makers at `price`: one order, at the front. Orders in front smaller than
    /// the print cannot have been the maker and were gone already.
    pub fn trade(&mut self, side: usize, price: i32, mut size: i64) {
        let Some(q) = self.q[side].get_mut(&price) else { return };
        while let Some(&(s, id)) = q.front() {
            if id != 0 && s < size {
                self.stale += s;
                q.pop_front();
            } else {
                break;
            }
        }
        while size > 0 {
            let Some(f) = q.front_mut() else { break };
            let used = f.0.min(size);
            f.0 -= used;
            size -= used;
            if f.0 == 0 {
                q.pop_front();
            }
        }
    }

    /// Removes the cancelled order: the newest of exactly that size, else from the snapshot block, else
    /// from the back. Returns its number when it matched one order.
    fn cancel(&mut self, side: usize, price: i32, size: i64) -> Option<u64> {
        let q = self.q[side].entry(price).or_default();
        if let Some(k) = q.iter().rposition(|o| o.0 == size && o.1 != 0) {
            let id = q.remove(k).map(|o| o.1);
            self.matched += size;
            return id;
        }
        self.unmatched += size;
        let mut left = size;
        if let Some(f) = q.front_mut().filter(|f| f.1 == 0) {
            let used = f.0.min(left);
            f.0 -= used;
            left -= used;
            if f.0 == 0 {
                q.pop_front();
            }
        }
        while left > 0 {
            let Some(b) = q.back_mut() else { break };
            let used = b.0.min(left);
            b.0 -= used;
            left -= used;
            if b.0 == 0 {
                q.pop_back();
            }
        }
        None
    }

    /// Increases of a step: each one order joining the back.
    pub fn joins(&mut self, rows: &Rows, step: &Step) {
        for i in step.from..step.to {
            if rows.size[i] > 0 {
                self.q[rows.side[i] as usize].entry(rows.price[i]).or_default().push_back((rows.size[i], self.next));
                self.next += 1;
            }
        }
    }
}

/// The cancels in a step not yet applied to `book`. `credit` holds the step's trades as (side, price,
/// size) and is used up.
pub fn cancels(rows: &Rows, step: &Step, book: &Book, credit: &mut Vec<(usize, i32, i64)>, out: &mut Vec<Cancel>, fifo: Option<&mut Fifo>) {
    let mut fifo = fifo;
    out.clear();
    for i in step.from..step.to {
        let (side, price, size) = (rows.side[i] as usize, rows.price[i], rows.size[i]);
        if size >= 0 {
            continue;
        }
        let mut gone = -size;
        for c in credit.iter_mut().filter(|c| c.0 == side && c.1 == price) {
            let used = c.2.min(gone);
            c.2 -= used;
            gone -= used;
        }
        if gone > 0 {
            let order = fifo.as_deref_mut().and_then(|f| f.cancel(side, price, gone));
            out.push(Cancel { side, price, size: gone, before: book.size[side][price as usize] - (-size - gone), order });
        }
    }
    credit.clear();
}

/// SplitMix64, as a number in [0, 1).
pub fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}
