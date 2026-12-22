//! Ordered public reveals, shared across all betting histories in a small game.
//!
//! A player's own holding and the opponent's holding remove four more cards.
//! A particular legal deal therefore has 45 possible turns and 44 possible
//! rivers, even though the public tree branches up to 49 and 48 ways.
//! Store twice the number of showdown pots won, including one unit per tie.
//! This also gives an exact count for an all-in or a check-down at any depth.

use crate::hunl_eval::Strength;
use crate::tree::{card_string, hole_bits, FlatNode, Hands};

const DEAD: u16 = u16::MAX;

pub struct Board {
    pub key: String,
    pub street: char,
    pub children: Vec<usize>,
    pub live: [Vec<usize>; 2],
    // IP-major, one entry per pair. DEAD covers collisions with the board
    // or with one another. A fixed river uses the wide prefix-sum kernel.
    units: Vec<u16>,
    trials: u16,
}

impl Board {
    /// The probability of a public child *given a particular live private deal*.
    pub fn probability(&self) -> f64 {
        match self.street {
            'f' => 1.0 / 45.0,
            't' => 1.0 / 44.0,
            _ => unreachable!("no more cards to come"),
        }
    }

    pub fn values(&self, node: &FlatNode, p: usize, reach: &[f64], sizes: [usize; 2]) -> Vec<f64> {
        let mut out = vec![0.0; sizes[p]];
        let scale = 1.0 / (2.0 * f64::from(self.trials));
        for &i in &self.live[0] {
            for &j in &self.live[1] {
                let wins = self.units[i * sizes[1] + j];
                if wins == DEAD {
                    continue;
                }
                let v = match node {
                    FlatNode::Fold { payoff, .. } => payoff[p],
                    FlatNode::Showdown { win_payoff, .. } => {
                        // The pot splits on ties, so the half-win average is sufficient.
                        let equity = f64::from(wins) * scale;
                        equity * win_payoff[0][p] + (1.0 - equity) * win_payoff[1][p]
                    }
                    _ => unreachable!("nonterminal node"),
                };
                let pair = [i, j];
                out[pair[p]] += v * reach[pair[1 - p]];
            }
        }
        out
    }
}

pub fn enumerate(root: &[u8], hands: &Hands) -> Vec<Board> {
    let mut boards = Vec::new();
    add(&mut boards, root, root.len(), hands);
    boards
}

fn add(boards: &mut Vec<Board>, cards: &[u8], start: usize, hands: &Hands) -> usize {
    // The Python keys sort the known board plus the first new card. A
    // second reveal must preserve turn/river order, including after checks.
    let head = cards.len().min(start + 1);
    let key = card_string(&cards[..head]) + &card_string(&cards[head..]);
    let (street, trials) = match cards.len() {
        3 => ('f', 45 * 44),
        4 => ('t', 44),
        5 => ('r', 1),
        _ => unreachable!(),
    };
    let index = boards.len();
    boards.push(Board {
        key,
        street,
        trials,
        children: vec![],
        units: vec![],
        live: [0, 1].map(|p| (0..hands[p].len()).collect()),
    });
    if start == 5 {
        return index;
    }

    let n = hands[0].len() * hands[1].len();
    let mut units = vec![DEAD; n];
    if cards.len() == 5 {
        let ranks = [0, 1].map(|p| {
            hands[p]
                .iter()
                .map(|&[a, b]| {
                    if cards.contains(&a) || cards.contains(&b) {
                        return None;
                    }
                    let mut seven = [a, b, 0, 0, 0, 0, 0];
                    seven[2..].copy_from_slice(cards);
                    Some(Strength::evaluate_7(&seven))
                })
                .collect::<Vec<_>>()
        });
        for (i, left) in ranks[0].iter().enumerate() {
            for (j, right) in ranks[1].iter().enumerate() {
                if let (Some(a), Some(b)) = (left, right) {
                    if hole_bits(hands[0][i]) & hole_bits(hands[1][j]) == 0 {
                        units[i * hands[1].len() + j] = u16::from(a >= b) + u16::from(a > b);
                    }
                }
            }
        }
    } else {
        let mut counts = vec![0u16; n];
        let mut next = cards.to_vec();
        for card in 8..60 {
            if cards.contains(&card) {
                continue;
            }
            next.push(card);
            let child = add(boards, &next, start, hands);
            next.pop();
            if boards[child].live[0].is_empty() {
                continue;
            }
            boards[index].children.push(child);
            for (k, &v) in boards[child].units.iter().enumerate() {
                if v != DEAD {
                    if counts[k] == 0 {
                        units[k] = 0;
                    }
                    units[k] += v;
                    counts[k] += boards[child].trials;
                }
            }
        }
        // Every compatible pair must have *all* legal ordered runouts.
        assert!(counts.iter().all(|&n| n == 0 || n == trials));
    }
    let mut live = [0, 1].map(|p| vec![false; hands[p].len()]);
    for (k, &v) in units.iter().enumerate() {
        if v != DEAD {
            live[0][k / hands[1].len()] = true;
            live[1][k % hands[1].len()] = true;
        }
    }
    boards[index].live = live.map(|v| {
        v.into_iter()
            .enumerate()
            .filter_map(|(i, b)| b.then_some(i))
            .collect()
    });
    boards[index].units = units;
    index
}
