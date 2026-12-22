"""Cross-check vector and enumerated traversals on shared games."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from poker_solver.ranges import (
    HoldemSpot,
    ZeroSumHoldemGame,
    hole_root_state,
    pot_bb,
    solve_on_game,
)
from poker_solver.vector import VectorQreSolver, solve

from poker_solver.card import Card, parse_board
from poker_solver.hunl import HUNLConfig, HUNLPoker, Street
from poker_solver.qre import LogitAqreSolver, QreParams
from tests import thresholds as gates


def _river_config(board: str, fractions=(0.5,), raise_cap=1) -> HUNLConfig:
    return HUNLConfig(
        starting_stack=5000,
        small_blind=50,
        big_blind=100,
        ante=0,
        starting_street=Street.RIVER,
        initial_board=tuple(parse_board(board)),
        initial_pot=1000,
        initial_contributions=(500, 500),
        initial_hole_cards=(),
        postflop_raise_cap=raise_cap,
        bet_size_fractions=fractions,
        include_all_in=False,
    )


def _hand(s: str) -> tuple[Card, Card]:
    a, b = parse_board(s)
    return (a, b)


#: A tiny river: 4 hands a side, one sharing a card across the sides (so a
#: pair is incompatible), one 0.5-pot bet, one raise.
TINY_BOARD = "As 7c 2d Kh 5s"
TINY_HANDS = (
    ("Ah Qd", "Kd Qc", "7d 7h", "9c 8c"),
    ("Ad Jc", "Kc Jd", "Qh Qs", "9c 6h"),
)


def _tiny_spot(weights=None, raise_cap=1) -> HoldemSpot:
    return HoldemSpot(
        _river_config(TINY_BOARD, raise_cap=raise_cap),
        (
            tuple(_hand(h) for h in TINY_HANDS[0]),
            tuple(_hand(h) for h in TINY_HANDS[1]),
        ),
        weights,
    )


# --- V9 -------------------------------------------------------------------------
def test_v9_pot_convention_hand_computed() -> None:
    cfg = _river_config(TINY_BOARD)
    root = hole_root_state(_tiny_spot())
    # (1) pot 10 BB, villain bets 5: hero's pot 15 BB; at tau 1%, T = 0.15 BB.
    faced = replace(root, contributions=(1000, 500))  # one side bet 5 BB into 10
    desc, pot1, tau1, t1 = gates.V9_POT_EXAMPLES[0]
    assert pot_bb(faced) == pot1 == 15.0
    assert (
        tau1 is not None and t1 is not None and abs(pot_bb(faced) * tau1 - t1) < 1e-15
    )
    # (2) hero raises to 15 BB; villain to act (its 10 to call excluded): 30 BB.
    raised = replace(root, contributions=(1000, 2000))
    assert pot_bb(raised) == gates.V9_POT_EXAMPLES[1][1] == 30.0
    # (3) flop: 6 BB from the blinds' calls + 1 BB dead ante: 7 BB.
    flop_cfg = replace(
        cfg,
        starting_street=Street.FLOP,
        initial_board=tuple(parse_board("Kd 9h 2s")),
        initial_pot=700,
        initial_contributions=(300, 300),
        dead_ante=100,  # the 1 BB ante: dead money, posted by nobody
    )
    flop_root = HUNLPoker(flop_cfg).initial_state()
    assert pot_bb(flop_root) == gates.V9_POT_EXAMPLES[2][1] == 7.0


def test_v9_vector_reference_pot_table_on_a_real_bet() -> None:
    """The 1c tree's per-node pot: after a 0.5-pot bet into 10 BB, 15 BB."""
    s = VectorQreSolver(_tiny_spot(), QreParams(tau=0.01))
    t = s.tree
    root = t.nodes[t.root]
    assert root.pot_bb == 10.0
    after_bet = [
        t.nodes[c]
        for c in root.children
        if t.nodes[c].kind == 2 and t.nodes[c].pot_bb != 10.0
    ]
    assert after_bet and all(nd.pot_bb == 15.0 for nd in after_bet)


# --- V2 -------------------------------------------------------------------------
def _game_solver(
    spot: HoldemSpot, params: QreParams, locks=None
) -> tuple[LogitAqreSolver, float]:
    game = ZeroSumHoldemGame(spot)
    return LogitAqreSolver(
        game, params, node_scale=pot_bb, locked_strategies=locks
    ), game.offset


def _max_gap(a: dict, b: dict, keys, shift: float = 0.0) -> float:
    worst = 0.0
    for k in keys:
        x = np.asarray(a[k], dtype=float)
        y = np.asarray(b[k], dtype=float) + shift
        both = np.isfinite(x) & np.isfinite(y)
        assert np.array_equal(np.isfinite(x), np.isfinite(y)), k
        if both.any():
            worst = max(worst, float(np.max(np.abs(x[both] - y[both]))))
    return worst


@pytest.mark.parametrize("tau", [0.05, 0.01])
@pytest.mark.parametrize("sweeps", gates.V1_SWEEPS)
def test_v2_fixed_sweeps_vector_vs_game_adaptor(tau: float, sweeps: int) -> None:
    spot = _tiny_spot(
        weights=((1.0, 0.5, 2.0, 1.0), (1.0, 1.0, 0.25, 3.0)), raise_cap=2
    )
    params = QreParams(tau=tau)
    g, offset = _game_solver(spot, params)
    g.set_tau(params.tau, beta=params.step)
    for _ in range(sweeps):
        g.iterate()
    v = solve(spot, params, sweeps=sweeps)
    live = v.live_rows
    assert live and live <= set(
        g.strategy()
    )  # every live vector row exists on the Game tree
    assert _max_gap(v.log_strategy, g.log_strategy(), live) <= gates.V2_TOL
    assert (
        _max_gap(v.action_values or {}, g.action_values(), live, offset) <= gates.V2_TOL
    )
    assert abs(v.game_value - (g.game_value() + offset)) <= gates.V2_TOL
    assert len(v.in_walk_residuals) == sweeps
    np.testing.assert_allclose(
        v.in_walk_residuals, g.in_walk_residuals, atol=gates.V2_TOL, rtol=0
    )
    np.testing.assert_allclose(
        v.in_walk_log_residuals, g.in_walk_log_residuals, atol=gates.V2_TOL, rtol=0
    )


@pytest.mark.parametrize("tau", [0.05, 0.01])
def test_v2_full_solve_with_drift_matches(tau: float) -> None:
    spot = _tiny_spot()
    params = QreParams(tau=tau)
    v = solve(spot, params, drift=True)
    g = solve_on_game(spot, params, drift=True)
    assert v.converged and g.converged and v.iterations == g.iterations
    live = v.live_rows
    assert _max_gap(v.strategy, g.strategy, live) <= gates.V2_TOL
    assert _max_gap(v.action_values or {}, g.action_values or {}, live) <= gates.V2_TOL
    assert (
        abs(v.certificate.worst_residual - g.certificate.worst_residual) <= gates.V2_TOL
    )
    assert (
        abs(v.certificate.worst_log_residual - g.certificate.worst_log_residual)
        <= gates.V2_TOL
    )
    for res in (v, g):
        assert res.solution_concept["meets_validated_stop"] is False
        assert (
            res.solution_concept["validated_stop_reason"] == "settings_outside_surveyed"
        )
    assert v.drift is not None and g.drift is not None
    assert v.drift["iterations"] == g.drift["iterations"]
    assert abs(v.drift["max_row_move"] - g.drift["max_row_move"]) <= gates.V2_TOL


def test_rows_without_a_compatible_opponent_are_excluded_not_missing() -> None:
    """A hand whose every opponent hand shares a card is a row (excluded) in
    vector form, and has no row on the Game tree."""
    hands = (
        (_hand("Ah Qd"), _hand("Kd Qc")),
        (_hand("Ah Jd"), _hand("Qd Jc")),  # both share a card with "Ah Qd"
    )
    spot = HoldemSpot(_river_config(TINY_BOARD), hands)
    v = solve(spot, QreParams(tau=0.05), sweeps=3)
    ex_keys = {k for k in v.strategy if k.startswith("AhQd") or k.startswith("QdAh")}
    assert ex_keys and not (ex_keys & v.live_rows)
    assert v.certificate.rows_excluded >= len(ex_keys)
    g, _ = _game_solver(spot, QreParams(tau=0.05))
    assert not (ex_keys & set(g.strategy()))


def test_locks_pass_through_and_refusals() -> None:
    spot = _tiny_spot()
    base = solve(spot, QreParams(tau=0.05), sweeps=1)
    key = sorted(base.strategy)[0]
    vec = [1.0] + [0.0] * (len(base.strategy[key]) - 1)
    v = solve(spot, QreParams(tau=0.05), locks={key: vec}, sweeps=5)
    assert v.strategy[key] == vec and key not in v.live_rows
    assert v.certificate.rows_locked == 1
    with pytest.raises(ValueError, match="silently ignored"):
        solve(spot, QreParams(tau=0.05), locks={"nope": [1.0]}, sweeps=1)
    with pytest.raises(ValueError, match="non-finite"):
        solve(
            spot, QreParams(tau=0.05), locks={key: [float("nan")] * len(vec)}, sweeps=1
        )
    with pytest.raises(ValueError, match="no drift"):
        solve(spot, QreParams(tau=0.05), sweeps=2, drift=True)
    with pytest.raises(ValueError, match="anneal"):
        solve(spot, QreParams(tau=0.0025, algorithm="auto"), sweeps=2)
    fixed = solve(spot, QreParams(tau=0.05), sweeps=4)
    assert (
        fixed.solution_concept == {}
        and fixed.converged is False
        and fixed.iterations == 4
    )
    assert fixed.rows_underflow == 0


def test_locked_rows_match_the_game_adaptor() -> None:
    spot = _tiny_spot()
    key = sorted(solve(spot, QreParams(tau=0.05), sweeps=1).strategy)[1]
    n = len(solve(spot, QreParams(tau=0.05), sweeps=1).strategy[key])
    locks = {key: [0.0] * (n - 1) + [1.0]}
    params = QreParams(tau=0.05)
    g, offset = _game_solver(spot, params, locks=locks)
    g.set_tau(params.tau, beta=params.step)
    for _ in range(10):
        g.iterate()
    v = solve(spot, params, locks=locks, sweeps=10)
    live = v.live_rows
    assert _max_gap(v.log_strategy, g.log_strategy(), live) <= gates.V2_TOL
    assert (
        _max_gap(v.action_values or {}, g.action_values(), live, offset) <= gates.V2_TOL
    )


def _postflop_config(
    board: str, street: Street, fractions=(0.5,), raise_cap=1
) -> HUNLConfig:
    return replace(
        _river_config("As 7c 2d Kh 5s", fractions=fractions, raise_cap=raise_cap),
        starting_street=street,
        initial_board=tuple(parse_board(board)),
    )


TURN_BOARD = "As 7c 2d Kh"
TURN_HANDS = (("Ah Qd", "7d 7h", "9c 8c"), ("Ad Jc", "Qh Qs", "6d 4d"))
FLOP_BOARD = "As 7c 2d"
FLOP_HANDS = (("Ah Qd", "7d 7h"), ("Kc Jc", "6d 4d"))


def _turn_spot(depth_limit: bool = False) -> HoldemSpot:
    return HoldemSpot(
        _postflop_config(TURN_BOARD, Street.TURN),
        (
            tuple(_hand(h) for h in TURN_HANDS[0]),
            tuple(_hand(h) for h in TURN_HANDS[1]),
        ),
        depth_limit=depth_limit,
    )


def _flop_spot() -> HoldemSpot:
    return HoldemSpot(
        _postflop_config(FLOP_BOARD, Street.FLOP),
        (
            tuple(_hand(h) for h in FLOP_HANDS[0]),
            tuple(_hand(h) for h in FLOP_HANDS[1]),
        ),
        depth_limit=True,
    )


@pytest.mark.parametrize("sweeps", (1, 2, 10))
def test_v2_tiny_turn_exact_river_betting(sweeps: int) -> None:
    """V2 on a turn with exact river betting (board deals + card removal)."""
    spot = _turn_spot()
    params = QreParams(tau=0.05)
    g, offset = _game_solver(spot, params)
    g.set_tau(params.tau, beta=params.step)
    for _ in range(sweeps):
        g.iterate()
    v = solve(spot, params, sweeps=sweeps)
    live = v.live_rows
    assert live and live <= set(g.strategy())
    assert _max_gap(v.log_strategy, g.log_strategy(), live) <= gates.V2_TOL
    assert (
        _max_gap(v.action_values or {}, g.action_values(), live, offset) <= gates.V2_TOL
    )
    assert abs(v.game_value - (g.game_value() + offset)) <= gates.V2_TOL
    np.testing.assert_allclose(
        v.in_walk_residuals, g.in_walk_residuals, atol=gates.V2_TOL, rtol=0
    )
    c_v, c_g = v.certificate, g.certificate()
    assert abs(c_v.mean_residual - c_g.mean_residual) <= gates.V2_TOL


def test_turn_rows_for_hands_killed_by_the_river_are_absent() -> None:
    v = solve(_turn_spot(), QreParams(tau=0.05), sweeps=1)
    # "Qh Qs" is p1's; a river Qh kills it: no river row of it under board ...Qh.
    for key in v.strategy:
        hole, board = key.split("|")[0], key.split("|")[1]
        cards = {hole[0:2], hole[2:4]}
        assert not any(board[i : i + 2] in cards for i in range(0, len(board), 2)), key


def test_checkdown_leaf_payoff_equals_a_brute_force_over_rivers() -> None:
    """The DepthLimit::Turn leaf: per pair, the mean HUNLPoker.utility over the
    rivers on neither the board nor either hand (44), at the leaf's chips."""
    spot = _turn_spot(depth_limit=True)
    s = VectorQreSolver(spot, QreParams(tau=0.05))
    t = s.tree
    leaves = [n for n, nd in enumerate(t.nodes) if nd.kind == 3]
    assert leaves and not any(nd.kind == 1 for nd in t.nodes)  # no river deal remains
    game = HUNLPoker(spot.config)
    deck = [Card(r, x) for r in range(2, 15) for x in range(4)]
    for n in leaves[:3]:
        state = t.nodes[n].state
        u0, u1 = t.payoff(n)
        for i, h0 in enumerate(spot.hands[0]):
            for j, h1 in enumerate(spot.hands[1]):
                if set(h0) & set(h1):
                    continue
                used = set(state.board) | set(h0) | set(h1)
                rivers = [c for c in deck if c not in used]
                assert len(rivers) == 44
                acc0 = acc1 = 0.0
                for c in rivers:
                    sd = replace(
                        state,
                        hole_cards=(h0, h1),
                        board=state.board + (c,),
                        street=Street.SHOWDOWN,
                        cur_player=-1,
                    )
                    x0, x1 = game.utility(sd)
                    acc0 += x0
                    acc1 += x1
                assert abs(u0[i, j] - acc0 / 44) <= 1e-12
                assert abs(u1[i, j] - acc1 / 44) <= 1e-12


def test_depth_limited_turn_and_flop_solve_and_certify() -> None:
    for spot in (_turn_spot(depth_limit=True), _flop_spot()):
        r = solve(spot, QreParams(tau=0.05), drift=True)
        assert r.converged and r.certificate.worst_residual <= 0.005
        assert r.rows_underflow == 0 and r.live_rows
        assert all(np.isfinite(x) for v in r.strategy.values() for x in v)
        assert (
            r.solution_concept["validated_stop_reason"] == "settings_outside_surveyed"
        )
        assert r.drift is not None and r.drift["status"] == "ran"
