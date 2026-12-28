//! One contract's book on a dense price grid, rebuilt from the recorded event log.
//!
//! Units are integers: prices in $0.001 (1..=999), sizes in 0.01 contract. Both sides are *bids*, as
//! Kalshi quotes them: a no bid at `q` is a yes offer at `ONE - q`.

pub const ONE: i32 = 1000;
const N: usize = ONE as usize + 1;

pub const YES: usize = 0;
pub const NO: usize = 1;

/// The raw rows of one market, in the order the recorder saw them.
pub struct Rows<'a> {
    pub ts: &'a [i64],
    pub side: &'a [u8],
    pub price: &'a [i32],
    pub size: &'a [i64],
    pub snap: &'a [bool],
    pub seq: &'a [i64],
}

impl Rows<'_> {
    pub fn check(&self) -> Result<(), String> {
        let n = self.ts.len();
        if [self.side.len(), self.price.len(), self.size.len(), self.snap.len(), self.seq.len()].iter().any(|&l| l != n) {
            return Err("book columns differ in length".into());
        }
        if self.price.iter().any(|&p| !(0..=ONE).contains(&p)) || self.side.iter().any(|&s| s > 1) {
            return Err("price outside 0..=1000 or side outside 0..=1".into());
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct Book {
    pub size: [Box<[i64; N]>; 2],
    /// Best bid per side, 0 if that side is empty.
    pub best: [i32; 2],
    pub ready: bool,
    /// Deltas that took more than the level held: a sign of lost rows.
    pub underflows: u64,
}

impl Default for Book {
    fn default() -> Self {
        Book { size: [Box::new([0; N]), Box::new([0; N])], best: [0, 0], ready: false, underflows: 0 }
    }
}

impl Book {
    pub fn clear(&mut self) {
        for s in 0..2 {
            self.size[s].fill(0);
            self.best[s] = 0;
        }
    }

    pub fn set(&mut self, side: usize, price: i32, size: i64) {
        self.size[side][price as usize] = size.max(0);
        if size > 0 {
            self.best[side] = self.best[side].max(price);
        } else if price == self.best[side] {
            self.rescan(side);
        }
    }

    pub fn add(&mut self, side: usize, price: i32, delta: i64) {
        let new = self.size[side][price as usize] + delta;
        if new < 0 {
            self.underflows += 1;
        }
        self.set(side, price, new);
    }

    fn rescan(&mut self, side: usize) {
        let mut p = self.best[side];
        while p > 0 && self.size[side][p as usize] == 0 {
            p -= 1;
        }
        self.best[side] = p;
    }

    /// Best yes bid and yes ask; the ask is `ONE` when no one offers.
    pub fn touch(&self) -> Touch {
        let (b, n) = (self.best[YES], self.best[NO]);
        Touch { bid: b, bid_size: self.size[YES][b as usize], ask: ONE - n, ask_size: self.size[NO][n as usize] }
    }

    /// Top `k` non-empty levels of `side` as (own price, size), best first, padded with zeros.
    pub fn top(&self, side: usize, k: usize, out: &mut Vec<(i32, i64)>) {
        let (mut p, mut n) = (self.best[side], 0);
        while p > 0 && n < k {
            let s = self.size[side][p as usize];
            if s > 0 {
                out.push((p, s));
                n += 1;
            }
            p -= 1;
        }
        out.extend(std::iter::repeat_n((0, 0), k - n));
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Touch {
    pub bid: i32,
    pub bid_size: i64,
    pub ask: i32,
    pub ask_size: i64,
}

impl Touch {
    pub fn two_sided(&self) -> bool {
        self.bid > 0 && self.ask < ONE && self.bid < self.ask
    }
}

/// Walks the rows one exchange millisecond at a time. Deltas inside one millisecond are one step:
/// nobody could have acted between them.
pub struct Steps<'a> {
    rows: &'a Rows<'a>,
    at: usize,
    last_seq: i64,
    pub book: Book,
}

pub struct Step {
    pub ts: i64,
    pub from: usize,
    pub to: usize,
    pub snapshot: bool,
}

impl<'a> Steps<'a> {
    pub fn new(rows: &'a Rows<'a>) -> Self {
        Steps { rows, at: 0, last_seq: -1, book: Book::default() }
    }

    /// Row range of the next step, without applying it.
    pub fn peek(&self) -> Option<Step> {
        let (r, from) = (self.rows, self.at);
        if from >= r.ts.len() {
            return None;
        }
        let snapshot = r.snap[from];
        let mut to = from + 1;
        while to < r.ts.len() && r.snap[to] == snapshot && if snapshot { r.seq[to] == r.seq[from] } else { r.ts[to] == r.ts[from] } {
            to += 1;
        }
        Some(Step { ts: r.ts[from], from, to, snapshot })
    }

    pub fn apply(&mut self, step: &Step) {
        let r = self.rows;
        if step.snapshot {
            self.book.clear();
            self.book.ready = true;
        }
        for i in step.from..step.to {
            let side = r.side[i] as usize;
            if step.snapshot {
                self.book.set(side, r.price[i], r.size[i]);
            } else if self.book.ready && r.seq[i] > self.last_seq {
                self.book.add(side, r.price[i], r.size[i]);
            }
        }
        if step.snapshot {
            self.last_seq = r.seq[step.from];
        }
        self.at = step.to;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touch_follows_both_sides() {
        let mut b = Book::default();
        b.set(YES, 470, 100);
        b.set(YES, 460, 50);
        b.set(NO, 510, 70);
        assert_eq!(b.touch(), Touch { bid: 470, bid_size: 100, ask: 490, ask_size: 70 });
        b.add(YES, 470, -100);
        assert_eq!(b.touch().bid, 460);
        b.add(NO, 520, 5);
        assert_eq!(b.touch().ask, 480);
        b.add(YES, 460, -60);
        assert_eq!((b.underflows, b.touch().bid), (1, 0));
        let mut v = vec![];
        b.top(NO, 3, &mut v);
        assert_eq!(v, vec![(520, 5), (510, 70), (0, 0)]);
    }

    #[test]
    fn a_millisecond_is_one_step_and_deltas_wait_for_a_snapshot() {
        let rows = Rows {
            ts: &[1, 5, 5, 6, 6, 7],
            side: &[0, 0, 1, 0, 0, 1],
            price: &[300, 400, 500, 400, 410, 500],
            size: &[9, 10, 20, -4, 3, 1],
            snap: &[false, true, true, false, false, false],
            seq: &[1, 2, 2, 3, 4, 5],
        };
        let mut s = Steps::new(&rows);
        let mut got = vec![];
        while let Some(st) = s.peek() {
            s.apply(&st);
            got.push((st.ts, st.to - st.from, s.book.touch()));
        }
        assert_eq!(got.len(), 4);
        assert_eq!(got[0].2, Touch { bid: 0, bid_size: 0, ask: 1000, ask_size: 0 });
        assert_eq!(got[2], (6, 2, Touch { bid: 410, bid_size: 3, ask: 500, ask_size: 20 }));
        assert_eq!(got[3].2.ask_size, 21);
    }
}
