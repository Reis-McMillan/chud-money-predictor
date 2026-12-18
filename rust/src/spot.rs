//! A Coinbase book, rebuilt message by message in the order the recorder received them. Sizes are set,
//! not added; a snapshot replaces the whole book. Prices are integer cents.

use std::collections::BTreeMap;

/// Bid depth and ask depth are summed within these distances of the mid, in basis points.
pub const BANDS_BPS: [f64; 2] = [1.0, 5.0];

#[derive(Default)]
pub struct SpotBook {
    bids: BTreeMap<i64, f64>,
    asks: BTreeMap<i64, f64>,
    ready: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quote {
    /// Index of the message's last row.
    pub row: usize,
    pub bid: i64,
    pub ask: i64,
    pub bid_size: f64,
    pub ask_size: f64,
    /// `[bids, asks]` per band.
    pub depth: [[f64; 2]; 2],
}

pub struct Rows<'a> {
    /// Equal for the rows of one message.
    pub msg: &'a [i64],
    pub ask: &'a [bool],
    pub price: &'a [i64],
    pub size: &'a [f64],
    pub snap: &'a [bool],
}

impl SpotBook {
    /// Applies whole messages and appends the book after each, once a snapshot was seen. A book left crossed
    /// or one-sided yields nothing.
    pub fn feed(&mut self, r: &Rows, out: &mut Vec<Quote>) {
        let n = r.msg.len();
        let mut i = 0;
        while i < n {
            if r.snap[i] {
                self.bids.clear();
                self.asks.clear();
                self.ready = true;
            }
            let from = i;
            while i < n && r.msg[i] == r.msg[from] {
                let side = if r.ask[i] { &mut self.asks } else { &mut self.bids };
                if r.size[i] > 0.0 {
                    side.insert(r.price[i], r.size[i]);
                } else {
                    side.remove(&r.price[i]);
                }
                i += 1;
            }
            if self.ready {
                out.extend(self.quote(i - 1));
            }
        }
    }

    fn quote(&self, row: usize) -> Option<Quote> {
        let (&bid, &bid_size) = self.bids.last_key_value()?;
        let (&ask, &ask_size) = self.asks.first_key_value()?;
        if bid >= ask {
            return None;
        }
        let mid = (bid + ask) as f64 / 2.0;
        let mut depth = [[0.0; 2]; 2];
        for (k, bps) in BANDS_BPS.iter().enumerate() {
            let reach = mid * bps / 1e4;
            depth[k][0] = self.bids.range((mid - reach).ceil() as i64..).map(|(_, s)| s).sum();
            depth[k][1] = self.asks.range(..=(mid + reach).floor() as i64).map(|(_, s)| s).sum();
        }
        Some(Quote { row, bid, ask, bid_size, ask_size, depth })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_apply_whole_and_snapshots_replace() {
        let mut b = SpotBook::default();
        let mut out = vec![];
        // Before any snapshot: nothing. Then a snapshot, a removal of the best bid, and a crossed book.
        b.feed(&Rows { msg: &[1, 2, 2, 2, 2], ask: &[false, false, false, true, true], price: &[5, 1_000_000, 999_950, 1_000_100, 1_000_700], size: &[1.0, 2.0, 3.0, 4.0, 5.0],
                       snap: &[false, true, true, true, true] }, &mut out);
        assert_eq!(out, vec![Quote { row: 4, bid: 1_000_000, ask: 1_000_100, bid_size: 2.0, ask_size: 4.0, depth: [[5.0, 4.0], [5.0, 4.0]] }]);
        out.clear();
        b.feed(&Rows { msg: &[3, 4, 5], ask: &[false, false, false], price: &[1_000_000, 1_000_200, 1_000_200], size: &[0.0, 1.0, 0.0], snap: &[false; 3] }, &mut out);
        assert_eq!(out.iter().map(|q| (q.row, q.bid, q.bid_size)).collect::<Vec<_>>(), vec![(0, 999_950, 3.0), (2, 999_950, 3.0)]);
        out.clear();
        b.feed(&Rows { msg: &[6, 6], ask: &[false, true], price: &[10, 12], size: &[1.0, 1.0], snap: &[true, true] }, &mut out);
        assert_eq!((out[0].bid, out[0].ask), (10, 12));
    }
}
