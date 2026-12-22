//! Evaluate a fixed profile and a best response against each seat.
//!
//! At an opponent node pass action-weighted reach down the tree and sum.
//! At a hero node maximize AFTER summing over hidden hands. Taking a
//! separate best action against each unseen hand leaks information.

use crate::dcfr_vector::{EvalContext, Strategy};
use crate::qre_vector::direct_mass_slice;
use crate::terminal::TerminalCache;
use crate::tree::{card_string, FlatNode, Game};
use serde::Serialize;

#[derive(Serialize)]
pub struct HandValue {
    pub hand: String,
    pub reach_weight: f64,
    pub ev_bb: f64,
    pub best_response_bb: f64,
    pub checkdown_bb: f64,
}

#[derive(Serialize)]
pub struct SeatValue {
    pub ev_bb: f64,
    pub gain_bb: f64,
    pub mean_abs_checkdown_change_bb: f64,
    pub hands: Vec<HandValue>,
}

struct Evaluation<'a> {
    game: &'a Game,
    ctx: &'a EvalContext<'a>,
    cache: &'a TerminalCache,
    strategy: &'a Strategy,
}

struct Payoffs {
    profile: Vec<f64>,
    best: Vec<f64>,
}

impl Evaluation<'_> {
    fn visit(&self, i: usize, hero: usize, reach: &[f64]) -> Payoffs {
        let node = &self.game.tree.nodes[i];
        if let FlatNode::Chance {
            probability,
            children,
        } = node
        {
            // A best response may adapt to a revealed card, but never to a
            // hidden hand. Maximize inside the public child, then average.
            let n = self.ctx.hand_count[hero];
            let mut profile = vec![0.0; n];
            let mut best = vec![0.0; n];
            for &child in children {
                let next = self.visit(child, hero, reach);
                for h in 0..n {
                    profile[h] += probability * next.profile[h];
                    best[h] += probability * next.best[h];
                }
            }
            return Payoffs { profile, best };
        }
        let FlatNode::Decision {
            player,
            children,
            fixed,
            ..
        } = node
        else {
            let value = self.cache.values(node, self.ctx, hero, reach);
            return Payoffs {
                profile: value.clone(),
                best: value,
            };
        };
        let n = self.ctx.hand_count[hero];
        let k = children.len();
        let probs = &self.strategy[i];
        let mut profile = vec![0.0; n];
        let mut best = vec![0.0; n];
        if *player == hero {
            if fixed.is_none() {
                best.fill(f64::NEG_INFINITY);
            }
            for (a, &child) in children.iter().enumerate() {
                let next = self.visit(child, hero, reach);
                for h in 0..n {
                    profile[h] += probs[h * k + a] * next.profile[h];
                    if fixed.is_some() {
                        // A best response within the constrained game can
                        // still change its actions after the river is dealt.
                        best[h] += probs[h * k + a] * next.best[h];
                    } else {
                        best[h] = best[h].max(next.best[h]);
                    }
                }
            }
        } else {
            for (a, &child) in children.iter().enumerate() {
                let next_reach: Vec<f64> = reach
                    .iter()
                    .enumerate()
                    .map(|(h, w)| w * probs[h * k + a])
                    .collect();
                let next = self.visit(child, hero, &next_reach);
                for h in 0..n {
                    profile[h] += next.profile[h];
                    best[h] += next.best[h];
                }
            }
        }
        Payoffs { profile, best }
    }

    fn seat(&self, p: usize) -> Result<SeatValue, String> {
        let game = self.game;
        let reach = &game.weights[1 - p];
        // One direct pass, outside the iterative solver, checks the normalization.
        let mass: Vec<_> = game.hands[p]
            .iter()
            .map(|&h| direct_mass_slice(&game.hands[1 - p], h, reach))
            .collect();
        let total: f64 = game.weights[p].iter().zip(&mass).map(|(w, m)| w * m).sum();
        if !total.is_normal() || total <= 0.0 {
            return Err("invalid mass of legal deals".into());
        }
        let root = self.visit(0, p, reach);
        let pot = game.pot_bb;
        let check = self.cache.values(
            &FlatNode::Showdown {
                board: 0,
                win_payoff: [[pot, 0.0], [0.0, pot]],
                tie_payoff: [pot * 0.5; 2],
            },
            self.ctx,
            p,
            reach,
        );
        let mut seat = SeatValue {
            ev_bb: 0.0,
            gain_bb: 0.0,
            mean_abs_checkdown_change_bb: 0.0,
            hands: Vec::new(),
        };
        for (i, hole) in game.hands[p].iter().enumerate() {
            let m = mass[i];
            let w = game.weights[p][i] * m / total;
            let v = root.profile[i] / m;
            let b = root.best[i] / m;
            let c = check[i] / m;
            if ![w, v, b, c].iter().all(|x| x.is_finite())
                || w <= 0.0
                || b + 1e-8 < v
                || c < -1e-8
                || c > pot + 1e-8
            {
                return Err(format!(
                    "invalid values for seat {p} hand {}",
                    card_string(hole)
                ));
            }
            seat.ev_bb += w * v;
            seat.gain_bb += w * (b - v);
            seat.mean_abs_checkdown_change_bb += w * (v - c).abs();
            seat.hands.push(HandValue {
                hand: card_string(hole),
                reach_weight: w,
                ev_bb: v,
                best_response_bb: b,
                checkdown_bb: c,
            });
        }
        Ok(seat)
    }
}

pub fn evaluate(
    game: &Game,
    ctx: &EvalContext,
    cache: &TerminalCache,
    strategy: &Strategy,
) -> Result<[SeatValue; 2], String> {
    let eval = Evaluation {
        game,
        ctx,
        cache,
        strategy,
    };
    let seats = [eval.seat(0)?, eval.seat(1)?];
    let sum = seats[0].ev_bb + seats[1].ev_bb;
    if !sum.is_finite() || (sum - game.pot_bb).abs() > 1e-8 {
        return Err(format!(
            "expected {} BB, combined value was {sum}",
            game.pot_bb
        ));
    }
    Ok(seats)
}
