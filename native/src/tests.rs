//! Small games with closed-form answers plus agreement with scalar kernels.

use super::*;
use serde_json::{json, Value};

fn example() -> Value {
    serde_json::from_str(EXAMPLE).unwrap()
}

fn parse(input: Value) -> Result<Game, String> {
    serde_json::from_value::<Input>(input)
        .map_err(|e| e.to_string())?
        .game(false)
}

fn run_spot(input: Value, method: Method) -> Value {
    let game = parse(input).unwrap();
    let mut ctx = EvalContext::new(&game);
    let cache = TerminalCache::new(&ctx, &game.board);
    let solution = solve(&game, &mut ctx, &cache, method).unwrap();
    serde_json::to_value(report(&game, &ctx, &cache, &solution).unwrap()).unwrap()
}

fn close(got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol,
        "{got} vs {want}, tolerance {tol}"
    );
}

#[test]
fn reader_rejects_invalid_deals_and_flags() {
    for (key, value) in [
        ("board", json!("TdTd4s2cJh")),
        ("ip", json!([["AsTd", 1]])),
        ("ip", json!([["AsKs", 1], ["KsAs", 0.2]])),
        ("oop", json!([["AsKs", 0]])),
        ("bets", json!([0.0])),
        ("pot_bb", json!(10.001)),
        ("stack_bb", json!(-1)),
        ("max_raises", json!(1)),
        ("raisess", json!([])),
    ] {
        let mut input = example();
        input[key] = value;
        assert!(parse(input).is_err(), "{key}");
    }
    let mut blocked = example();
    blocked["ip"] = json!([["AsKs", 1]]);
    blocked["oop"] = json!([["AsAd", 1]]);
    assert!(parse(blocked).is_err());
    for args in [
        vec!["--tau", "0"],
        vec!["--tau", "NaN"],
        vec!["--dcfr", "0"],
        vec!["--dcfr", "2", "--tau", "0.01"],
    ] {
        assert!(options(args.into_iter().map(String::from)).is_err());
    }
}

#[test]
fn full_river_range_and_raise_tokens() {
    let g = serde_json::from_str::<Input>(include_str!("../examples/wide.json"))
        .unwrap()
        .game(false)
        .unwrap();
    assert_eq!(g.hands[0].len(), 1081);
    assert_eq!(g.hands[1], g.hands[0]);
    let actions = |history: &str| {
        g.tree
            .nodes
            .iter()
            .find_map(|n| match n {
                FlatNode::Decision {
                    key_suffix,
                    actions,
                    ..
                } if key_suffix == &format!("|2c4s9dTdJh|r|{history}") => Some(actions.clone()),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(actions(""), ["x", "b500", "b1000", "A"]);
    assert_eq!(actions("b1000"), ["f", "c", "r3500", "A"]);
    assert_eq!(actions("b1000r3500"), ["f", "c", "A"]);
    assert_eq!(actions("A"), ["f", "c"]);
}

#[test]
fn same_bluff_catchers_same_posterior() {
    let result = run_spot(example(), Method::Qre(0.01));
    let d = result["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["key_suffix"] == "|2c4s9dTdJh|r|b1000")
        .unwrap();
    assert_eq!(d["actions"], json!(["f", "c"]));
    for i in [1usize, 3, 4] {
        close(d["strategy"][i][1].as_f64().unwrap(), 0.5724883753, 1e-7);
        close(
            d["action_values_bb"][i][1].as_f64().unwrap(),
            0.05840219,
            1e-7,
        );
    }
    assert!(
        result["certificate"]["base"]["worst_residual"]
            .as_f64()
            .unwrap()
            <= 1e-10
    );
}

#[test]
fn polarized_pot_bet_has_known_nash_value() {
    let mut input = example();
    input["ip"] = json!([["Ts9s", 1]]);
    input["oop"] = json!([["QcKh", 1], ["Ad6d", 1]]);
    // OOP is equally likely to have the nuts or air. Betting all the nuts
    // and half the air makes IP indifferent. IP wins the check-through
    // quarter of deals and breaks even against the pot bet.
    let out = run_spot(input, Method::Dcfr(3000));
    close(out["seats"][0]["ev_bb"].as_f64().unwrap(), 2.5, 0.01);
    close(
        out["seats"][0]["hands"][0]["checkdown_bb"]
            .as_f64()
            .unwrap(),
        5.0,
        1e-10,
    );
    assert!(out["exploitability_bb"].as_f64().unwrap() < 0.01);
}

#[test]
fn blockers_and_ties_are_conditioned_on_the_held_hand() {
    // An unmatched weight of 10^12 exercises the direct-sum fallback.
    let mut input = example();
    input["ip"] = json!([["Ts9s", 1], ["QdKd", 1]]);
    input["oop"] = json!([["Ts9s", 1e12], ["Ad6d", 3], ["QcKh", 1]]);
    let out = run_spot(input, Method::Dcfr(2));
    let ip = &out["seats"][0]["hands"];
    close(ip[0]["checkdown_bb"].as_f64().unwrap(), 7.5, 1e-9);
    close(
        ip[1]["checkdown_bb"].as_f64().unwrap(),
        10.0 * (1e12 + 3.5) / (1e12 + 4.0),
        1e-9,
    );
    close(
        ip[0]["reach_weight"].as_f64().unwrap(),
        4.0 / (1e12 + 8.0),
        1e-20,
    );
}

#[test]
fn every_native_row_width_matches_scalar_including_tail_lanes() {
    for k in 1..=8 {
        let h = 7;
        let mut r: Vec<f64> = (0..k * h).map(|i| (i % 7) as f64 - 3.0).collect();
        let mut expected = r.clone();
        simd::discount_regrets(&mut r, 0.75, 0.5);
        simd::discount_regrets_scalar(&mut expected, 0.75, 0.5);
        assert_eq!(r, expected);
        let values: Vec<_> = (0..k * h).map(|i| 0.25 * i as f64).collect();
        let base = vec![0.75; h];
        simd::update_regret_sum_vector(&mut r, &values, &base, h, k);
        simd::update_regret_sum_vector_scalar(&mut expected, &values, &base, h, k);
        assert_eq!(r, expected);
        let mut s = vec![0.0; k];
        let mut t = s.clone();
        for row in r.chunks_exact(k) {
            simd::compute_strategy_row(row, &mut s);
            simd::compute_strategy_row_scalar(row, &mut t);
            for (a, b) in s.iter().zip(&t) {
                close(*a, *b, 1e-14);
            }
            simd::update_strategy_sum(&mut s, row, 0.25);
            simd::update_strategy_sum_scalar(&mut t, row, 0.25);
            simd::discount_strategy_sum(&mut s, 0.75);
            simd::discount_strategy_sum_scalar(&mut t, 0.75);
            for (a, b) in s.iter().zip(&t) {
                close(*a, *b, 1e-14);
            }
        }
    }
}

// OOP checks and folds to any bet. IP checks and calls any bet. IP holds
// TcTd. OOP holds QhJh with weight 1 and QsJs with weight 4. The flush
// wins all 44 rivers. The weaker hand wins exactly eight of them.
#[test]
fn a_hidden_deal_with_a_known_value_of_waiting() {
    let input: Input = serde_json::from_str(include_str!("../examples/weighted.json")).unwrap();
    for cut in [false, true] {
        let game = input.game(cut).unwrap();
        let mut ctx = EvalContext::new(&game);
        let cache = TerminalCache::new(&ctx, &game.board);
        assert!(solve(&game, &mut ctx, &cache, Method::Qre(0.01)).is_err());
        let planted: Strategy = game
            .tree
            .nodes
            .iter()
            .map(|node| match node {
                FlatNode::Decision {
                    player, actions, ..
                } => {
                    let target = if actions[0] == "x" {
                        "x"
                    } else if *player == 1 {
                        "f"
                    } else {
                        "c"
                    };
                    let row = actions
                        .iter()
                        .map(|a| if a == target { 1.0 } else { 0.0 })
                        .collect::<Vec<_>>();
                    assert_eq!(row.iter().sum::<f64>(), 1.0);
                    row.repeat(ctx.hand_count[*player])
                }
                _ => vec![],
            })
            .collect();
        let [ip, oop] = evaluate(&game, &ctx, &cache, &planted).unwrap();
        close(oop.hands[0].checkdown_bb, 2.0, 1e-12);
        close(oop.hands[1].checkdown_bb, 4.0 / 11.0, 1e-12);
        close(oop.ev_bb, 38.0 / 55.0, 1e-12);
        close(ip.ev_bb + ip.gain_bb, 2.0, 1e-12);
        // With betting OOP waits, shoving only winning rivers against IP's
        // check/call. Without it, only the flush wants to shove the turn.
        close(
            oop.ev_bb + oop.gain_bb,
            if cut { 49.0 / 55.0 } else { 57.0 / 55.0 },
            1e-12,
        );
    }
}

#[test]
fn ordered_reveals_and_later_street_bet_accounting() {
    let input: Input = serde_json::from_str(include_str!("../examples/flop.json")).unwrap();
    let game = input.game(false).unwrap();
    let mut seen = std::collections::HashSet::new();
    for node in &game.tree.nodes {
        if let FlatNode::Decision {
            board,
            key_suffix,
            actions,
            pot_bb,
            ..
        } = node
        {
            assert!(seen.insert(key_suffix.as_str()), "duplicate {key_suffix}");
            if key_suffix == "|5s6s7sAs2h|r|b100c/xx/" {
                assert_eq!(*pot_bb, 4.0);
                assert_eq!(actions, &["x", "b200"]);
            }
            if key_suffix == "|5s6s7sAh|t|xx/" {
                assert_eq!(game.boards[*board].live, [vec![1], vec![0]]);
            }
        }
    }
    assert!(seen.contains("|5s6s7sAs2h|r|b100c/xx/"));
    assert!(seen.contains("|2h5s6s7sAs|r|b100c/xx/"));
    assert!(seen.contains("|5s6s7sAh|t|xx/"));
    let cut = input.game(true).unwrap();
    assert!(cut.tree.nodes.iter().all(
        |node| !matches!(node, FlatNode::Decision {board,..} if cut.boards[*board].street == 'r')
    ));
}

#[test]
fn bounded_games_reject_unsupported_combinations() {
    let mut input = example();
    assert!(serde_json::from_value::<Input>(input.clone())
        .unwrap()
        .game(true)
        .is_err());
    input["board"] = json!("Td9d4s");
    input["ip"] = json!("uniform");
    assert!(parse(input).err().unwrap().contains("32 hands"));
}

#[test]
fn turn_locks_preserve_the_source_rows_and_leave_rivers_free() {
    let input: Input = serde_json::from_str(include_str!("../examples/weighted.json")).unwrap();
    let mut game = input.game(false).unwrap();
    lock_turn(&input, &mut game, 0, 3).unwrap();
    let mut ctx = EvalContext::new(&game);
    let cache = TerminalCache::new(&ctx, &game.board);
    let out = solve(&game, &mut ctx, &cache, Method::Dcfr(4)).unwrap();
    let mut constrained = 0;
    for (i, node) in game.tree.nodes.iter().enumerate() {
        if let FlatNode::Decision {
            board,
            player,
            fixed,
            ..
        } = node
        {
            assert_eq!(fixed.is_some(), *board == 0 && *player == 0);
            if let Some(row) = fixed {
                constrained += 1;
                assert_eq!(*row, out.strategy[i]);
            }
        }
    }
    assert_eq!(constrained, 2);
    let mut cut = input.game(true).unwrap();
    assert!(lock_turn(&input, &mut cut, 0, 2).is_err());
    for flags in [
        vec!["--checkdown-river", "--lock-turn", "ip"],
        vec!["--lock-turn", "oop", "--checkdown-river"],
        vec!["--lock-turn", "both"],
    ] {
        assert!(options(flags.into_iter().map(String::from)).is_err());
    }
}
