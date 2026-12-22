//! Public betting and chance tree. All amounts are integer chips.
//! An action token records the same history as the Python game.

use crate::runout::{self, Board};
use serde::Deserialize;
use std::collections::HashSet;

pub const BB: i32 = 100;
pub type Hand = [u8; 2];
pub type Hands = [Vec<Hand>; 2];
pub type Weights = [Vec<f64>; 2];

#[derive(Deserialize)]
#[serde(untagged)]
enum Range {
    Named(String),
    Hands(Vec<(String, f64)>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    board: String,
    pot_bb: f64,
    stack_bb: f64,
    bets: Vec<f64>,
    raises: Vec<f64>,
    max_raises: u8,
    all_in: bool,
    ip: Range,
    oop: Range,
}

pub struct Game {
    pub board: Vec<u8>,
    pub boards: Vec<Board>,
    pub checkdown_river: bool,
    pub tree: BettingTree,
    pub hands: Hands,
    pub weights: Weights,
    pub pot_bb: f64,
}

fn parse<const N: usize>(s: &str) -> Result<[u8; N], String> {
    if s.len() != N * 2 || !s.is_ascii() {
        return Err(format!("expected {N} cards without spaces, got {s:?}"));
    }
    let mut out = [0; N];
    for (i, pair) in s.as_bytes().chunks_exact(2).enumerate() {
        let rank = b"23456789TJQKA".iter().position(|&v| v == pair[0]);
        let suit = b"shdc".iter().position(|&v| v == pair[1]);
        let (Some(r), Some(t)) = (rank, suit) else {
            return Err(format!(
                "bad card in {s:?}. Use ranks 23456789TJQKA and suits shdc"
            ));
        };
        out[i] = ((r + 2) * 4 + t) as u8;
        if out[..i].contains(&out[i]) {
            return Err(format!("repeated card in {s}"));
        }
    }
    out.sort_unstable();
    Ok(out)
}

#[inline]
fn rank_of(card: u8) -> u8 {
    card >> 2
}

#[inline]
fn suit_of(card: u8) -> u8 {
    card & 3
}
fn card_to_string(card: u8, out: &mut String) {
    const RANKS: &[u8; 13] = b"23456789TJQKA";
    const SUITS: &[u8; 4] = b"shdc";
    let r = rank_of(card);
    let s = suit_of(card);
    debug_assert!((2..=14).contains(&r), "bad rank for card {card}");
    debug_assert!(s < 4, "bad suit for card {card}");
    out.push(RANKS[(r - 2) as usize] as char);
    out.push(SUITS[s as usize] as char);
}
pub fn card_string(cards: &[u8]) -> String {
    let mut sorted: Vec<u8> = cards.to_vec();
    // Python sorts by `(c.rank, c.suit)`. Since `card = rank*4 + suit`, sorting
    // by `card` ascending gives the same order.
    sorted.sort_unstable();
    let mut out = String::with_capacity(sorted.len() * 2);
    for &c in &sorted {
        card_to_string(c, &mut out);
    }
    out
}

#[inline]
pub(crate) fn hole_bits(hole: [u8; 2]) -> u64 {
    (1u64 << hole[0]) | (1u64 << hole[1])
}

impl Range {
    fn expand(&self, board: &[u8]) -> Result<(Vec<Hand>, Vec<f64>), String> {
        let mut hands = Vec::new();
        let mut weights = Vec::new();
        match self {
            Range::Named(name) if name == "uniform" => {
                for a in 8..60 {
                    for b in (a + 1)..60 {
                        if !board.contains(&a) && !board.contains(&b) {
                            hands.push([a, b]);
                            weights.push(1.0);
                        }
                    }
                }
            }
            Range::Named(_) => return Err("use \"uniform\" or [hand, weight] pairs".into()),
            Range::Hands(entries) => {
                let mut seen = HashSet::new();
                for (s, w) in entries {
                    let h = parse::<2>(s)?;
                    if h.iter().any(|x| board.contains(x)) {
                        return Err(format!("{s} overlaps the board"));
                    }
                    if !seen.insert(h) {
                        return Err(format!("duplicate hand {s}"));
                    }
                    if !w.is_finite() || *w <= 0.0 {
                        return Err(format!("expected positive finite weight for {s}"));
                    }
                    hands.push(h);
                    weights.push(*w);
                }
            }
        }
        if hands.is_empty() {
            return Err("empty range".into());
        }
        // Only ratios within a seat matter. Scaling keeps the largest weight at one.
        let largest = weights.iter().copied().fold(0.0, f64::max);
        for w in &mut weights {
            *w /= largest;
            if *w < f64::MIN_POSITIVE {
                return Err("range weights underflow after scaling".into());
            }
        }
        Ok((hands, weights))
    }
}

fn chips(amount: f64) -> Result<i32, String> {
    let raw = amount * f64::from(BB);
    if !(1.0..=1_000_000.0).contains(&raw) || (raw - raw.round()).abs() > 1e-8 {
        return Err(format!(
            "expected 0.01 to 10000 BB in whole chips, got {amount}"
        ));
    }
    Ok(raw.round() as i32)
}

impl Input {
    pub fn game(&self, checkdown_river: bool) -> Result<Game, String> {
        let board = match self.board.len() {
            6 => parse::<3>(&self.board)?.to_vec(),
            8 => parse::<4>(&self.board)?.to_vec(),
            10 if checkdown_river => {
                return Err("--checkdown-river needs a flop or turn root".into())
            }
            10 => parse::<5>(&self.board)?.to_vec(),
            _ => return Err("supply a flop, turn or river board without spaces".into()),
        };
        let pot = chips(self.pot_bb)?;
        let stack = chips(self.stack_bb)?;
        if pot % 2 != 0 {
            return Err("the two players must have contributed equally in whole chips".into());
        }
        if self.bets.is_empty()
            || self.bets.len() > 5
            || self.bets.iter().any(|&x| !(x > 0.0 && x <= 100.0))
        {
            return Err("supply 1 to 5 positive bet fractions of at most 100 pots".into());
        }
        if self.raises.len() > 5
            || self.raises.iter().any(|&x| !(x > 1.0 && x <= 100.0))
            || self.max_raises > 3
            || (self.max_raises == 0) != self.raises.is_empty()
        {
            return Err("supply up to 5 raise multipliers in (1,100] with 1-3 raises, or [] with zero raises".into());
        }
        let (ip, wi) = self.ip.expand(&board)?;
        let (oop, wo) = self.oop.expand(&board)?;
        let hands = [ip, oop];
        for p in 0..2 {
            for &h in &hands[p] {
                if !hands[1 - p]
                    .iter()
                    .any(|&k| hole_bits(h) & hole_bits(k) == 0)
                {
                    return Err(format!(
                        "{} has no compatible opposing hand",
                        card_string(&h)
                    ));
                }
            }
        }
        let counts = [hands[0].len(), hands[1].len()];
        // The small-game path retains explicit per-deal counts on every runout.
        let limit = match board.len() {
            3 => 32,
            4 => 128,
            _ => 1081,
        };
        if counts.iter().any(|&n| n > limit) {
            return Err(format!(
                "this board supports at most {limit} hands per seat"
            ));
        }
        let boards = runout::enumerate(&board, &hands);
        let rules = Rules {
            input: self,
            pot,
            stack,
            boards: &boards,
            counts,
            checkdown_river,
        };
        let mut tree = BettingTree {
            nodes: vec![],
            entries: 0,
        };
        tree.add(&rules, State::start(0, 0, String::new()))?;
        Ok(Game {
            board,
            boards,
            tree,
            hands,
            weights: [wi, wo],
            checkdown_river,
            pot_bb: f64::from(pot) / f64::from(BB),
        })
    }
}

pub enum FlatNode {
    Decision {
        board: usize,
        player: usize,
        actions: Vec<String>,
        children: Vec<usize>,
        key_suffix: String,
        fixed: Option<Vec<f64>>,
        pot_bb: f64,
    },
    Chance {
        probability: f64,
        children: Vec<usize>,
    },
    // Both players' root contributions are sunk. A terminal pays gross pot
    // share less all chips paid since that root, across every street.
    Fold {
        board: usize,
        payoff: [f64; 2],
    },
    Showdown {
        board: usize,
        win_payoff: [[f64; 2]; 2],
        tie_payoff: [f64; 2],
    },
}

pub struct BettingTree {
    pub nodes: Vec<FlatNode>,
    entries: usize,
}

struct Rules<'a> {
    input: &'a Input,
    pot: i32,
    stack: i32,
    boards: &'a [Board],
    counts: [usize; 2],
    checkdown_river: bool,
}

struct State {
    board: usize,
    player: usize,
    // New money since the root and the common level at the street boundary.
    paid: [i32; 2],
    base: i32,
    bets: u8,
    history: String,
}

impl State {
    fn start(board: usize, base: i32, history: String) -> Self {
        Self {
            board,
            player: 1,
            paid: [base, base],
            base,
            bets: 0,
            history,
        }
    }
}

impl BettingTree {
    fn push(&mut self, node: FlatNode) -> Result<usize, String> {
        if self.nodes.len() >= 300_000 {
            return Err("tree exceeds 300,000 nodes. Reduce sizes".into());
        }
        let i = self.nodes.len();
        self.nodes.push(node);
        Ok(i)
    }

    fn finish(
        &mut self,
        rules: &Rules,
        board: usize,
        paid: i32,
        history: String,
    ) -> Result<usize, String> {
        let b = &rules.boards[board];
        // Later cards can be averaged only if no decisions remain.
        if b.street == 'r' || paid == rules.stack || (b.street == 't' && rules.checkdown_river) {
            let win = f64::from(rules.pot + paid) / f64::from(BB);
            let loss = -f64::from(paid) / f64::from(BB);
            return self.push(FlatNode::Showdown {
                board,
                win_payoff: [[win, loss], [loss, win]],
                tie_payoff: [f64::from(rules.pot) / (2.0 * f64::from(BB)); 2],
            });
        }
        let mut children = Vec::with_capacity(b.children.len());
        for &child in &b.children {
            children.push(self.add(rules, State::start(child, paid, format!("{history}/")))?);
        }
        self.push(FlatNode::Chance {
            probability: b.probability(),
            children,
        })
    }

    fn add(&mut self, rules: &Rules, state: State) -> Result<usize, String> {
        let State {
            board,
            player,
            paid,
            base,
            bets,
            history,
        } = state;
        let other = 1 - player;
        let call = paid[other] - paid[player];
        let pot = rules.pot + paid[0] + paid[1];
        let menu = rules.input;
        let b = &rules.boards[board];
        let key_suffix = format!("|{}|{}|{}", b.key, b.street, history);
        let index = self.push(FlatNode::Decision {
            board,
            player,
            actions: vec![],
            fixed: None,
            children: vec![],
            key_suffix,
            pot_bb: f64::from(pot) / f64::from(BB),
        })?;
        let mut actions = Vec::new();
        let mut children = Vec::new();
        if call > 0 {
            let mut payoff = [0.0; 2];
            payoff[player] = -f64::from(paid[player]) / f64::from(BB);
            payoff[other] = f64::from(rules.pot + paid[player]) / f64::from(BB);
            actions.push("f".into());
            children.push(self.push(FlatNode::Fold { board, payoff })?);
            actions.push("c".into());
            children.push(self.finish(rules, board, paid[other], format!("{history}c"))?);
        } else {
            actions.push("x".into());
            children.push(if player == 1 {
                self.add(
                    rules,
                    State {
                        board,
                        player: other,
                        paid,
                        base,
                        bets,
                        history: format!("{history}x"),
                    },
                )?
            } else {
                self.finish(rules, board, base, format!("{history}x"))?
            });
        }
        let mut amounts = Vec::new();
        if call == 0 {
            for &fraction in &menu.bets {
                let bet = ((f64::from(pot) * fraction).round_ties_even() as i32).max(BB);
                let to = base + bet;
                if to < rules.stack - BB && !amounts.contains(&to) {
                    amounts.push(to);
                }
            }
        } else if bets <= menu.max_raises {
            for &size in &menu.raises {
                let raised = (f64::from(paid[other] - base) * size).round_ties_even() as i32;
                let to = (base + raised).max(paid[other] + call.max(BB));
                if to < rules.stack - BB && !amounts.contains(&to) {
                    amounts.push(to);
                }
            }
        }
        if menu.all_in && paid[other] < rules.stack {
            amounts.push(rules.stack);
        }
        for to in amounts {
            let action = if to == rules.stack {
                "A".to_string()
            } else if call == 0 {
                format!("b{}", to - base)
            } else {
                format!("r{}", rules.pot / 2 + to)
            };
            let mut next = paid;
            next[player] = to;
            let child = State {
                board,
                player: other,
                paid: next,
                base,
                bets: bets + 1,
                history: format!("{history}{action}"),
            };
            actions.push(action);
            children.push(self.add(rules, child)?);
        }
        self.entries += rules.counts[player] * actions.len();
        if self.entries > 4_000_000 {
            return Err("tree exceeds 4,000,000 action entries. Reduce ranges or sizes".into());
        }
        if let FlatNode::Decision {
            actions: a,
            children: c,
            ..
        } = &mut self.nodes[index]
        {
            *a = actions;
            *c = children;
        }
        Ok(index)
    }
}
