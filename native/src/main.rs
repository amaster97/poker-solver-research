//! Standalone heads-up postflop solver. The public API is the command line and JSON output.

mod arena;
mod dcfr_vector;
mod hunl_eval;
mod qre_vector;
mod runout;
mod simd;
mod terminal;
mod tree;
mod value;

#[cfg(test)]
mod tests;

use crate::dcfr_vector::{EvalContext, Strategy};
use crate::qre_vector::{QreVecCertificate, QreVecCtx};
use crate::terminal::TerminalCache;
use crate::tree::{card_string, FlatNode, Game, Input};
use crate::value::{evaluate, SeatValue};
use serde::Serialize;
use std::{env, fs, io};

const EXAMPLE: &str = include_str!("../examples/river.json");
const USAGE: &str =
    "postflop [spot.json] [--tau FRACTION | --dcfr ITERATIONS] [--checkdown-river | --lock-turn ip|oop] [--json]
By default solve the included five-hand game at 1% pot temperature.
--dcfr N solves a flop, turn or river with discounted CFR. Native QRE accepts rivers only.
--checkdown-river keeps turn betting, then deals every river without betting.
--lock-turn ip|oop freezes that seat’s turn policy from a check-down solve,\nthen re-solves with river betting. Use with --dcfr on a turn.\nOne BB is 100 chips.";

#[derive(Clone, Copy)]
enum Method {
    Qre(f64),
    Dcfr(u32),
}

struct Options {
    path: Option<String>,
    method: Method,
    json: bool,
    checkdown_river: bool,
    lock_turn: Option<usize>,
}

fn options(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut path = None;
    let mut method = None;
    let mut json = false;
    let mut checkdown_river = false;
    let mut lock_turn = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--tau" if method.is_none() => {
                let tau = args
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .ok_or("expected a pot fraction")?;
                if !tau.is_finite() || tau <= 0.0 {
                    return Err("tau must be positive and finite".into());
                }
                method = Some(Method::Qre(tau));
            }
            "--dcfr" if method.is_none() => {
                let n = args
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .filter(|&n| n > 0)
                    .ok_or("expected a positive iteration count")?;
                method = Some(Method::Dcfr(n));
            }
            "--json" if !json => json = true,
            "--checkdown-river" if !checkdown_river && lock_turn.is_none() => {
                checkdown_river = true
            }
            "--lock-turn" if lock_turn.is_none() && !checkdown_river => {
                lock_turn = Some(match args.next().as_deref() {
                    Some("ip") => 0,
                    Some("oop") => 1,
                    _ => return Err("--lock-turn requires ip or oop".into()),
                });
            }
            _ if !arg.starts_with('-') && path.is_none() => path = Some(arg),
            _ => return Err(format!("unexpected argument {arg:?}\n{USAGE}")),
        }
    }
    Ok(Options {
        path,
        method: method.unwrap_or(Method::Qre(0.01)),
        json,
        checkdown_river,
        lock_turn,
    })
}

#[derive(Serialize)]
struct Decision<'a> {
    player: usize,
    key_suffix: &'a str,
    actions: &'a [String],
    pot_bb: f64,
    locked: bool,
    hand_indices: &'a [usize],
    strategy: Vec<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    log_strategy: Option<Vec<&'a [f64]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    action_values_bb: Option<Vec<&'a [f64]>>,
}

#[derive(Serialize)]
struct Report<'a> {
    board: String,
    checkdown_river: bool,
    method: &'static str,
    tau: Option<f64>,
    iterations: u32,
    certificate: Option<&'a QreVecCertificate>,
    exploitability_bb: f64,
    seats: [SeatValue; 2],
    decisions: Vec<Decision<'a>>,
}

struct Solution {
    name: &'static str,
    tau: Option<f64>,
    iterations: u32,
    strategy: Strategy,
    logs: Option<Strategy>,
    values: Option<Strategy>,
    certificate: Option<QreVecCertificate>,
}

fn solve(
    game: &Game,
    ctx: &mut EvalContext,
    cache: &TerminalCache,
    method: Method,
) -> Result<Solution, String> {
    match method {
        Method::Qre(tau) => {
            if game.board.len() != 5 {
                return Err(
                    "use --dcfr N on a flop or turn. The native logit solver requires a river"
                        .into(),
                );
            }
            ctx.qre = Some(QreVecCtx::new(game, tau));
            let out = qre_vector::solve(game, ctx, cache)?;
            Ok(Solution {
                name: "agent_logit_qre",
                tau: Some(tau),
                iterations: out.iterations,
                strategy: out.strategy,
                logs: Some(out.log_strategy),
                values: Some(out.action_values),
                certificate: Some(out.certificate),
            })
        }
        Method::Dcfr(n) => {
            ctx.qre = None;
            Ok(Solution {
                name: "dcfr",
                tau: None,
                iterations: n,
                strategy: dcfr_vector::solve(game, ctx, cache, n),
                logs: None,
                values: None,
                certificate: None,
            })
        }
    }
}

fn report<'a>(
    game: &'a Game,
    ctx: &EvalContext,
    cache: &TerminalCache,
    out: &'a Solution,
) -> Result<Report<'a>, String> {
    let mut decisions = Vec::new();
    for (i, node) in game.tree.nodes.iter().enumerate() {
        let FlatNode::Decision {
            board,
            player,
            actions,
            fixed,
            key_suffix,
            pot_bb,
            ..
        } = node
        else {
            continue;
        };
        let k = actions.len();
        let rows: Vec<_> = out.strategy[i].chunks_exact(k).collect();
        if out.strategy[i].len() != k * ctx.hand_count[*player]
            || rows.iter().any(|row| {
                row.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1.0)
                    || (row.iter().sum::<f64>() - 1.0).abs() > 1e-10
            })
        {
            return Err(format!("invalid strategy at {key_suffix}"));
        }
        let hand_indices = &game.boards[*board].live[*player];
        let selected = |data: &'a Strategy| -> Vec<&'a [f64]> {
            hand_indices
                .iter()
                .map(|&h| &data[i][h * k..(h + 1) * k])
                .collect()
        };
        decisions.push(Decision {
            player: *player,
            key_suffix,
            actions,
            pot_bb: *pot_bb,
            locked: fixed.is_some(),
            hand_indices,
            strategy: selected(&out.strategy),
            log_strategy: out.logs.as_ref().map(selected),
            action_values_bb: out.values.as_ref().map(selected),
        });
    }
    let seats = evaluate(game, ctx, cache, &out.strategy)?;
    let exploitability_bb = (seats[0].gain_bb + seats[1].gain_bb) * 0.5;
    Ok(Report {
        board: card_string(&game.board),
        checkdown_river: game.checkdown_river,
        method: out.name,
        tau: out.tau,
        iterations: out.iterations,
        certificate: out.certificate.as_ref(),
        exploitability_bb,
        seats,
        decisions,
    })
}

fn action_label(token: &str, initial_pot: f64) -> String {
    match token {
        "f" => "fold".into(),
        "x" => "check".into(),
        "c" => "call".into(),
        "A" => "all-in".into(),
        _ => {
            let chips = token[1..].parse::<i32>().expect("internal action amount");
            let amount = f64::from(chips) / f64::from(tree::BB);
            if token.starts_with('b') {
                format!("bet {amount} BB")
            } else {
                format!("raise to {} BB", amount - initial_pot / 2.0)
            }
        }
    }
}

impl Report<'_> {
    fn display(&self) {
        let [ip, oop] = &self.seats;
        println!(
            "{}   {} IP × {} OOP hands   {} public decisions",
            self.board,
            ip.hands.len(),
            oop.hands.len(),
            self.decisions.len()
        );
        if self.board.len() < 10 {
            println!(
                "River after a live turn   {}",
                if self.checkdown_river {
                    "forced check-down"
                } else {
                    "betting enabled"
                }
            );
        }
        let method = if self.tau.is_some() {
            "Agent logit QRE"
        } else {
            "Discounted CFR"
        };
        println!(
            "{method}   {} iterations   {} BB pot",
            self.iterations, self.decisions[0].pot_bb
        );
        if let (Some(tau), Some(c)) = (self.tau, self.certificate) {
            println!(
                "Temperature {:.3}% of pot    worst response residual {:.3e}",
                100.0 * tau,
                c.base.worst_residual
            );
        }
        if let Some(d) = self.decisions.iter().find(|d| d.locked) {
            println!(
                "{} fixed to its check-down turn policy. Best replies respect that constraint.",
                if d.player == 0 { "IP" } else { "OOP" }
            );
        }
        println!("Mean unilateral gain   {:.8} BB", self.exploitability_bb);
        // A best reply against IP caps OOP's value. Subtracting it from
        // the pot gives the lower endpoint for IP in this constant-sum game.
        let low = ip.ev_bb - oop.gain_bb;
        let high = ip.ev_bb + ip.gain_bb;
        println!("IP game value bounds   [{low:.8}, {high:.8}] BB");
        println!("                          IP           OOP");
        println!("Value (BB)       {:>11.6}   {:>11.6}", ip.ev_bb, oop.ev_bb);
        println!(
            "|Δ| vs no bets  {:>11.6}   {:>11.6}",
            ip.mean_abs_checkdown_change_bb, oop.mean_abs_checkdown_change_bb
        );
        let root = &self.decisions[0];
        let mixture = |d: &Decision<'_>, i: usize| {
            d.actions
                .iter()
                .zip(d.strategy[i])
                .map(|(a, p)| format!("{} {:.2}%", action_label(a, root.pot_bb), p * 100.0))
                .collect::<Vec<_>>()
                .join("   ")
        };
        if oop.hands.len() <= 12 {
            println!("\nFirst to act (OOP)");
            for (i, h) in oop.hands.iter().enumerate() {
                println!("{}   {}", h.hand, mixture(root, i));
            }
        }
        if ip.hands.len() <= 12 {
            for action in root.actions.iter().filter(|a| a.as_str() != "x") {
                let suffix = format!("{}{}", root.key_suffix, action);
                if let Some(d) = self.decisions.iter().find(|d| d.key_suffix == suffix) {
                    println!("\nFacing {} (IP)", action_label(action, root.pot_bb));
                    for (i, h) in ip.hands.iter().enumerate() {
                        println!("{}   {}", h.hand, mixture(d, i));
                    }
                }
            }
        }
        println!("\nUse --json for all hands, decisions and values.");
    }
}

/// Copy one seat's complete turn policy by public history, including
/// off-path actions. Both games come from the same weighted input.
fn lock_turn(input: &Input, target: &mut Game, seat: usize, n: u32) -> Result<(), String> {
    use std::collections::HashMap;
    if target.board.len() != 4 || target.checkdown_river || seat > 1 {
        return Err("--lock-turn requires a turn game with river betting".into());
    }
    let source = input.game(true)?;
    let ctx = EvalContext::new(&source);
    let cache = TerminalCache::new(&ctx, &source.board);
    let avg = dcfr_vector::solve(&source, &ctx, &cache, n);
    let mut policy = HashMap::new();
    for (node, row) in source.tree.nodes.iter().zip(avg) {
        if let FlatNode::Decision {
            player,
            actions,
            key_suffix,
            ..
        } = node
        {
            if *player == seat && policy.insert(key_suffix, (actions, row)).is_some() {
                return Err("duplicate source decision".into());
            }
        }
    }
    if policy.is_empty() || source.hands != target.hands || source.weights != target.weights {
        return Err("inconsistent source ranges or no turn policy".into());
    }
    for node in &mut target.tree.nodes {
        if let FlatNode::Decision {
            board: 0,
            player,
            actions,
            key_suffix,
            fixed,
            ..
        } = node
        {
            if *player != seat {
                continue;
            }
            let (menu, row) = policy
                .remove(&*key_suffix)
                .ok_or("missing source decision")?;
            if menu.as_slice() != actions.as_slice()
                || row.len() != actions.len() * target.hands[seat].len()
                || row.chunks_exact(actions.len()).any(|r| {
                    r.iter().any(|v| !(0.0..=1.0).contains(v))
                        || (r.iter().sum::<f64>() - 1.0).abs() > 1e-10
                })
            {
                return Err(format!("invalid source policy at {key_suffix}"));
            }
            *fixed = Some(row);
        }
    }
    if !policy.is_empty() {
        return Err("extra source decisions".into());
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|s| s == "--help" || s == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let opts = options(args.into_iter())?;
    let raw = match opts.path {
        Some(path) => fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?,
        None => EXAMPLE.to_owned(),
    };
    let input = serde_json::from_str::<Input>(&raw).map_err(|e| e.to_string())?;
    let mut game = input.game(opts.checkdown_river)?;
    if let Some(p) = opts.lock_turn {
        let Method::Dcfr(n) = opts.method else {
            return Err("--lock-turn requires --dcfr N".into());
        };
        lock_turn(&input, &mut game, p, n)?;
    }
    let mut ctx = EvalContext::new(&game);
    let cache = TerminalCache::new(&ctx, &game.board);
    let out = solve(&game, &mut ctx, &cache, opts.method)?;
    let result = report(&game, &ctx, &cache, &out)?;
    if opts.json {
        serde_json::to_writer(io::stdout().lock(), &result).map_err(|e| e.to_string())?;
        println!();
    } else {
        result.display();
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("postflop: {error}");
        std::process::exit(1);
    }
}
