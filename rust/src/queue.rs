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
}

/// The cancels in a step not yet applied to `book`. `credit` holds the step's trades as (side, price,
/// size) and is used up.
pub fn cancels(rows: &Rows, step: &Step, book: &Book, credit: &mut Vec<(usize, i32, i64)>, out: &mut Vec<Cancel>) {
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
            out.push(Cancel { side, price, size: gone, before: book.size[side][price as usize] - (-size - gone) });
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
