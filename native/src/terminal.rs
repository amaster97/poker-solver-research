//! For each hero hand, return its payoff summed over compatible opponent reach.
//! See NOTICE.md for the origin of the vector traversal.
//!
//! A single board needs just one sort per seat. Prefix sums locate weaker,
//! tied and stronger hands. Subtract opponents sharing either private card,
//! counting a two-card collision once. Use direct sums when little mass survives.

use crate::dcfr_vector::EvalContext;
use crate::hunl_eval::Strength;
use crate::qre_vector::{direct_mass_slice, QRE_MASS_SWITCH_SHARE};
use crate::tree::{hole_bits, FlatNode, Hand};

struct ShowdownIE {
    sorted_idx: Vec<u32>,
    range_start: Vec<u32>,
    range_end: Vec<u32>,
    blk_less: Vec<Vec<u32>>,
    blk_equal: Vec<Vec<u32>>,
    blk_greater: Vec<Vec<u32>>,
}

pub(crate) struct TerminalCache {
    fold_blockers: [Vec<Vec<u32>>; 2],
    showdowns: Option<[ShowdownIE; 2]>,
}

impl TerminalCache {
    pub(crate) fn new(ctx: &EvalContext, board: &[u8]) -> Self {
        if board.len() < 5 {
            return Self {
                fold_blockers: [vec![], vec![]],
                showdowns: None,
            };
        }
        let strength: [Vec<Strength>; 2] = [0, 1].map(|p| {
            ctx.hole[p]
                .iter()
                .map(|&[a, b]| {
                    let mut cards = [a, b, 0, 0, 0, 0, 0];
                    cards[2..].copy_from_slice(board);
                    Strength::evaluate_7(&cards)
                })
                .collect()
        });
        Self {
            fold_blockers: [0, 1].map(|p| build_fold_blockers(ctx, p)),
            showdowns: Some([0, 1].map(|p| build_showdown_ie(&strength, ctx, p))),
        }
    }

    pub(crate) fn values(
        &self,
        node: &FlatNode,
        ctx: &EvalContext,
        p: usize,
        reach: &[f64],
    ) -> Vec<f64> {
        let Some(showdowns) = &self.showdowns else {
            let board = match node {
                FlatNode::Fold { board, .. } | FlatNode::Showdown { board, .. } => *board,
                _ => unreachable!("nonterminal"),
            };
            return ctx.boards[board].values(node, p, reach, ctx.hand_count);
        };
        let op = 1 - p;
        let mut out = vec![0.0; ctx.hand_count[p]];
        match node {
            FlatNode::Fold { payoff, .. } => {
                let total: f64 = reach.iter().sum();
                for (h, x) in out.iter_mut().enumerate() {
                    let blocked: f64 = self.fold_blockers[p][h]
                        .iter()
                        .map(|&v| reach[v as usize])
                        .sum();
                    let mut mass = total - blocked;
                    if mass < QRE_MASS_SWITCH_SHARE * total {
                        mass = direct_mass_slice(&ctx.hole[op], ctx.hole[p][h], reach);
                    }
                    *x = payoff[p] * mass;
                }
            }
            FlatNode::Showdown {
                win_payoff,
                tie_payoff,
                ..
            } => {
                let ie = &showdowns[p];
                let prefix = Showdown::compensated_prefix(&ie.sorted_idx, reach);
                let eval = Showdown {
                    sorted: &ie.sorted_idx,
                    hero_holes: &ctx.hole[p],
                    opp_holes: &ctx.hole[op],
                    cprefix: &prefix,
                };
                for (h, x) in out.iter_mut().enumerate() {
                    *x = eval.value(
                        h,
                        ie.range_start[h] as usize,
                        ie.range_end[h] as usize,
                        &ie.blk_less[h],
                        &ie.blk_equal[h],
                        &ie.blk_greater[h],
                        reach,
                        win_payoff[p][p],
                        tie_payoff[p],
                        win_payoff[op][p],
                    );
                }
            }
            FlatNode::Decision { .. } | FlatNode::Chance { .. } => {
                unreachable!("decision node passed to terminal evaluation")
            }
        }
        out
    }
}

fn build_fold_blockers(ctx: &EvalContext, up: usize) -> Vec<Vec<u32>> {
    let op = 1 - up;
    let n_op = ctx.hand_count[op];
    let n_up = ctx.hand_count[up];

    let mut card_to_idx: [Vec<u32>; 64] = std::array::from_fn(|_| Vec::new());
    for (idx, hole) in ctx.hole[op].iter().enumerate() {
        card_to_idx[hole[0] as usize].push(idx as u32);
        card_to_idx[hole[1] as usize].push(idx as u32);
    }

    let mut out: Vec<Vec<u32>> = Vec::with_capacity(n_up);
    let mut seen: Vec<u32> = vec![0u32; n_op];
    for (stamp, hole) in (1_u32..).zip(ctx.hole[up].iter()) {
        let mut blocked: Vec<u32> = Vec::new();
        for &card in hole.iter() {
            for &idx in &card_to_idx[card as usize] {
                if seen[idx as usize] != stamp {
                    seen[idx as usize] = stamp;
                    blocked.push(idx);
                }
            }
        }
        out.push(blocked);
    }
    out
}

// Board collisions were rejected when parsing the two ranges.
fn build_showdown_ie(strength_p: &[Vec<Strength>; 2], ctx: &EvalContext, up: usize) -> ShowdownIE {
    let op = 1 - up;
    let n_op = ctx.hand_count[op];
    let n_up = ctx.hand_count[up];
    let s_up = &strength_p[up];
    let s_op = &strength_p[op];
    let mut sorted_idx: Vec<u32> = (0..n_op as u32).collect();
    sorted_idx.sort_unstable_by_key(|&i| s_op[i as usize]);
    let strengths_sorted: Vec<Strength> = sorted_idx.iter().map(|&i| s_op[i as usize]).collect();

    let mut range_start: Vec<u32> = Vec::with_capacity(n_up);
    let mut range_end: Vec<u32> = Vec::with_capacity(n_up);
    for &sp in s_up {
        let start = strengths_sorted.partition_point(|&s| s < sp);
        let end = strengths_sorted.partition_point(|&s| s <= sp);
        range_start.push(start as u32);
        range_end.push(end as u32);
    }
    let mut card_to_idx: [Vec<u32>; 64] = std::array::from_fn(|_| Vec::new());
    for (idx, hole) in ctx.hole[op].iter().enumerate() {
        card_to_idx[hole[0] as usize].push(idx as u32);
        card_to_idx[hole[1] as usize].push(idx as u32);
    }

    let mut blk_less: Vec<Vec<u32>> = Vec::with_capacity(n_up);
    let mut blk_equal: Vec<Vec<u32>> = Vec::with_capacity(n_up);
    let mut blk_greater: Vec<Vec<u32>> = Vec::with_capacity(n_up);
    let mut seen: Vec<u32> = vec![0u32; n_op];
    for (stamp, (hp, hole)) in (1_u32..).zip(ctx.hole[up].iter().enumerate()) {
        let sp = s_up[hp];
        let mut less: Vec<u32> = Vec::new();
        let mut equal: Vec<u32> = Vec::new();
        let mut greater: Vec<u32> = Vec::new();
        for &card in hole.iter() {
            for &idx in &card_to_idx[card as usize] {
                if seen[idx as usize] != stamp {
                    seen[idx as usize] = stamp;
                    let so = s_op[idx as usize];
                    if so < sp {
                        less.push(idx);
                    } else if so > sp {
                        greater.push(idx);
                    } else {
                        equal.push(idx);
                    }
                }
            }
        }
        blk_less.push(less);
        blk_equal.push(equal);
        blk_greater.push(greater);
    }
    ShowdownIE {
        sorted_idx,
        range_start,
        range_end,
        blk_less,
        blk_equal,
        blk_greater,
    }
}

struct Showdown<'a> {
    sorted: &'a [u32],
    hero_holes: &'a [Hand],
    opp_holes: &'a [Hand],
    cprefix: &'a [f64],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Neumaier {
    s: f64,
    c: f64,
}

impl Neumaier {
    #[inline]
    pub(crate) fn add(&mut self, x: f64) {
        let t = self.s + x;
        if self.s.abs() >= x.abs() {
            self.c += (self.s - t) + x;
        } else {
            self.c += (x - t) + self.s;
        }
        self.s = t;
    }
    #[inline]
    pub(crate) fn value(&self) -> f64 {
        self.s + self.c
    }
}
impl Showdown<'_> {
    pub(crate) fn compensated_prefix(sorted: &[u32], reach_opp: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(sorted.len() + 1);
        out.push(0.0);
        let mut acc = Neumaier::default();
        let mut push = |v: usize| {
            acc.add(reach_opp[v]);
            out.push(acc.value());
        };
        sorted.iter().for_each(|&v| push(v as usize));
        out
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn value(
        &self,
        hp: usize,
        start: usize,
        end: usize,
        less: &[u32],
        equal: &[u32],
        greater: &[u32],
        reach_opp: &[f64],
        win_self: f64,
        tie: f64,
        win_opp: f64,
    ) -> f64 {
        let csum = |idx: &[u32]| {
            let mut a = Neumaier::default();
            for &i in idx {
                a.add(reach_opp[i as usize]);
            }
            a.value()
        };
        let p = self.cprefix;
        let total = p[p.len() - 1];
        let win = p[start] - csum(less);
        let tiew = (p[end] - p[start]) - csum(equal);
        let lose = (total - p[end]) - csum(greater);
        let cm = win + tiew + lose;
        if cm.is_nan() || cm < QRE_MASS_SWITCH_SHARE * total {
            let (w, t, l) = self.direct(hp, start, end, reach_opp);
            return w * win_self + t * tie + l * win_opp;
        }
        win * win_self + tiew * tie + lose * win_opp
    }

    pub(crate) fn direct(
        &self,
        hp: usize,
        start: usize,
        end: usize,
        reach_opp: &[f64],
    ) -> (f64, f64, f64) {
        let hb = hole_bits(self.hero_holes[hp]);
        let (mut w, mut t, mut l) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut add = |k: usize, v: usize| {
            if hole_bits(self.opp_holes[v]) & hb != 0 {
                return;
            }
            let r = reach_opp[v];
            if k < start {
                w += r;
            } else if k < end {
                t += r;
            } else {
                l += r;
            }
        };
        self.sorted
            .iter()
            .enumerate()
            .for_each(|(k, &v)| add(k, v as usize));
        (w, t, l)
    }
}
