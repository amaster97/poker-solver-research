//! Alternating vector DCFR on a public postflop tree. See NOTICE.md.
//! Regrets and policies are hand-major. Child payoff vectors are action-major.
//! The two traversals share an arena, with each node restoring its entry mark.

use crate::arena::BumpArena;
use crate::qre_vector::{self, QreVecCtx};
use crate::runout::Board;
use crate::simd;
use crate::terminal::TerminalCache;
use crate::tree::{BettingTree, FlatNode, Game, Hands};

pub(crate) struct EvalContext<'a> {
    pub hole: &'a Hands,
    pub boards: &'a [Board],
    pub hand_count: [usize; 2],
    pub qre: Option<QreVecCtx>,
}

impl<'a> EvalContext<'a> {
    pub fn new(game: &'a Game) -> Self {
        Self {
            hole: &game.hands,
            boards: &game.boards,
            hand_count: [game.hands[0].len(), game.hands[1].len()],
            qre: None,
        }
    }
}

pub struct VectorInfosetData {
    pub action_count: usize,
    pub hand_count: usize,
    pub regret: Vec<f64>,
    pub strategy_sum: Vec<f64>,
    pub last_discount_iter: u32,
}

pub(crate) type Infosets = Vec<Option<VectorInfosetData>>;
pub(crate) type Strategy = Vec<Vec<f64>>;

pub(crate) fn allocate(tree: &BettingTree, ctx: &EvalContext) -> Infosets {
    tree.nodes
        .iter()
        .map(|node| match node {
            FlatNode::Decision {
                player, actions, ..
            } => {
                let action_count = actions.len();
                let hand_count = ctx.hand_count[*player];
                let len = hand_count * action_count;
                Some(VectorInfosetData {
                    action_count,
                    hand_count,
                    regret: vec![0.0; len],
                    strategy_sum: if ctx.qre.is_some() {
                        Vec::new()
                    } else {
                        vec![0.0; len]
                    },
                    last_discount_iter: 0,
                })
            }
            _ => None,
        })
        .collect()
}

fn compute_strategy(info: &VectorInfosetData, out: &mut [f64]) {
    let hand_count = info.hand_count;
    let action_count = info.action_count;
    debug_assert_eq!(out.len(), hand_count * action_count);
    for h in 0..hand_count {
        let offset = h * action_count;
        let regrets_row = &info.regret[offset..offset + action_count];
        let out_row = &mut out[offset..offset + action_count];
        crate::simd::compute_strategy_row(regrets_row, out_row);
    }
}
fn discount(info: &mut VectorInfosetData, t: u32, alpha: f64, beta: f64, gamma: f64) {
    if info.last_discount_iter >= t {
        return;
    }
    for tt in (info.last_discount_iter + 1)..=t {
        let tt_f = tt as f64;
        let strat_scale = (tt_f / (tt_f + 1.0)).powf(gamma);
        let ta = tt_f.powf(alpha);
        let tb = tt_f.powf(beta);
        let pos_scale = ta / (ta + 1.0);
        let neg_scale = tb / (tb + 1.0);
        simd::discount_regrets(&mut info.regret, pos_scale, neg_scale);
        simd::discount_strategy_sum(&mut info.strategy_sum, strat_scale);
    }
    info.last_discount_iter = t;
}
fn avg_strategy_from_sums(
    strategy_sum: &[f64],
    hand_count: usize,
    action_count: usize,
    out: &mut [f64],
) {
    debug_assert_eq!(out.len(), hand_count * action_count);
    for h in 0..hand_count {
        let offset = h * action_count;
        let mut normalizing = 0.0_f64;
        for a in 0..action_count {
            normalizing += strategy_sum[offset + a];
        }
        if normalizing > 0.0 {
            for a in 0..action_count {
                out[offset + a] = strategy_sum[offset + a] / normalizing;
            }
        } else {
            let prob = 1.0 / action_count as f64;
            for a in 0..action_count {
                out[offset + a] = prob;
            }
        }
    }
}

pub(crate) fn solve(
    game: &Game,
    ctx: &EvalContext,
    cache: &TerminalCache,
    iterations: u32,
) -> Strategy {
    let mut arena = BumpArena::new();
    let mut infosets = allocate(&game.tree, ctx);
    for iteration in 1..=iterations {
        for p in 0..2 {
            walk(
                &game.tree,
                ctx,
                cache,
                &mut arena,
                0,
                p,
                iteration,
                &game.weights[p],
                &game.weights[1 - p],
                &mut infosets,
            );
        }
    }
    infosets
        .into_iter()
        .zip(&game.tree.nodes)
        .map(|(row, node)| match (row, node) {
            (
                _,
                FlatNode::Decision {
                    fixed: Some(probs), ..
                },
            ) => probs.clone(),
            (Some(info), _) => {
                let mut avg = vec![0.0; info.strategy_sum.len()];
                avg_strategy_from_sums(
                    &info.strategy_sum,
                    info.hand_count,
                    info.action_count,
                    &mut avg,
                );
                avg
            }
            (None, _) => Vec::new(),
        })
        .collect()
}

// A visit returns one counterfactual payoff per hand of the updating player.
// Opponent actions multiply their reach. Own actions weight the running average
// but must leave the counterfactual action values intact.
#[allow(clippy::too_many_arguments)]
pub(crate) fn walk(
    tree: &BettingTree,
    eval_ctx: &EvalContext,
    terminal_cache: &TerminalCache,
    arena: &mut BumpArena,
    node_idx: usize,
    update_player: usize,
    iteration: u32,
    reach_p: &[f64],
    reach_opp: &[f64],
    infosets: &mut [Option<VectorInfosetData>],
) -> Vec<f64> {
    let node = &tree.nodes[node_idx];
    let update_hands = eval_ctx.hand_count[update_player];

    let entry_mark = arena.mark();
    let result = match node {
        FlatNode::Fold { .. } | FlatNode::Showdown { .. } => {
            terminal_cache.values(node, eval_ctx, update_player, reach_opp)
        }
        // Dead pairs contribute zero at every descendant terminal. The
        // chance factor is constant across live histories at any one
        // information set. Applying it on return leaves regret matching
        // unchanged and averages the children with the correct deal odds.
        FlatNode::Chance {
            probability,
            children,
        } => {
            let mut total = vec![0.0; update_hands];
            for &child in children {
                let v = walk(
                    tree,
                    eval_ctx,
                    terminal_cache,
                    arena,
                    child,
                    update_player,
                    iteration,
                    reach_p,
                    reach_opp,
                    infosets,
                );
                for (sum, x) in total.iter_mut().zip(v) {
                    *sum += probability * x;
                }
            }
            total
        }
        FlatNode::Decision { .. } if eval_ctx.qre.is_some() => qre_vector::decision_arm(
            tree,
            eval_ctx,
            terminal_cache,
            arena,
            node_idx,
            update_player,
            reach_p,
            reach_opp,
            infosets,
        ),
        FlatNode::Decision {
            player,
            actions,
            children,
            fixed,
            ..
        } => {
            let player = *player;
            let action_count = actions.len();
            let player_hands = eval_ctx.hand_count[player];
            let strategy_off = arena.alloc_zeroed(player_hands * action_count);

            {
                let info = infosets[node_idx]
                    .as_ref()
                    .expect("decision node must have an infoset slot");

                let strategy = arena.get_mut(strategy_off, player_hands * action_count);
                if let Some(probs) = fixed {
                    strategy.copy_from_slice(probs);
                } else {
                    compute_strategy(info, strategy);
                }
            }
            if player != update_player {
                let mut values = vec![0.0_f64; update_hands];
                let mut next_reach = vec![0.0_f64; player_hands];
                for (a, child_idx) in children.iter().enumerate() {
                    {
                        let strategy = arena.get(strategy_off, player_hands * action_count);
                        for h in 0..player_hands {
                            next_reach[h] = reach_opp[h] * strategy[h * action_count + a];
                        }
                    }

                    let child_values = walk(
                        tree,
                        eval_ctx,
                        terminal_cache,
                        arena,
                        *child_idx,
                        update_player,
                        iteration,
                        reach_p,
                        &next_reach,
                        infosets,
                    );
                    for h in 0..update_hands {
                        values[h] += child_values[h];
                    }
                }
                arena.reset_to(entry_mark);
                return values;
            }
            // Discount each node once per outer iteration, on its owner’s traversal.
            let needs_strategy_recompute = if fixed.is_some() {
                false
            } else {
                let info = infosets[node_idx]
                    .as_mut()
                    .expect("decision node must have an infoset slot");
                let needs = info.last_discount_iter < iteration;

                discount(info, iteration, 1.5, 0.0, 2.0);

                needs
            };
            if needs_strategy_recompute {
                let info = infosets[node_idx]
                    .as_ref()
                    .expect("decision node must have an infoset slot");

                let strategy = arena.get_mut(strategy_off, player_hands * action_count);
                compute_strategy(info, strategy);
            }
            let action_values_off = arena.alloc_zeroed(action_count * update_hands);
            let mut next_reach = vec![0.0_f64; player_hands];

            for (a, child_idx) in children.iter().enumerate() {
                {
                    let strategy = arena.get(strategy_off, player_hands * action_count);
                    for h in 0..player_hands {
                        next_reach[h] = reach_p[h] * strategy[h * action_count + a];
                    }
                }

                let child_values = walk(
                    tree,
                    eval_ctx,
                    terminal_cache,
                    arena,
                    *child_idx,
                    update_player,
                    iteration,
                    &next_reach,
                    reach_opp,
                    infosets,
                );
                let dst = a * update_hands;
                let action_values = arena.get_mut(action_values_off, action_count * update_hands);
                action_values[dst..dst + update_hands].copy_from_slice(&child_values);
            }

            let mut node_values = vec![0.0_f64; update_hands];
            {
                let strategy = arena.get(strategy_off, player_hands * action_count);
                let action_values = arena.get(action_values_off, action_count * update_hands);
                for h in 0..update_hands {
                    let mut value = 0.0_f64;
                    let s_offset = h * action_count;
                    for a in 0..action_count {
                        value += strategy[s_offset + a] * action_values[a * update_hands + h];
                    }
                    node_values[h] = value;
                }
            }
            // A fixed decision affects reach and downstream incentives while
            // its own mix stays unchanged for both traversals.
            if fixed.is_none() {
                let action_values = arena.get(action_values_off, action_count * update_hands);
                let strategy = arena.get(strategy_off, player_hands * action_count);
                let info = infosets[node_idx]
                    .as_mut()
                    .expect("decision node must have an infoset slot");
                simd::update_regret_sum_vector(
                    &mut info.regret,
                    action_values,
                    &node_values,
                    update_hands,
                    action_count,
                );
                for h in 0..update_hands {
                    let weight = reach_p[h];
                    if weight == 0.0 {
                        continue;
                    }
                    let offset_ha = h * action_count;
                    let row_end = offset_ha + action_count;
                    crate::simd::update_strategy_sum(
                        &mut info.strategy_sum[offset_ha..row_end],
                        &strategy[offset_ha..row_end],
                        weight,
                    );
                }
            }

            node_values
        }
    };

    arena.reset_to(entry_mark);
    result
}
