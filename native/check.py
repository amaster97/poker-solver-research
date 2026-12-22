"""Replay every Rust decision on independently enumerated Python deals.

Build the release binary first, then run `python -m native.check` in the checkout.
You can supply a different binary with --binary.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from poker_solver.best_response import best_response, expected_value
from poker_solver.oracle import AqreEvaluator, solve_aqre
from poker_solver.ranges import HoldemSpot, ZeroSumHoldemGame, hole_root_state, pot_bb
from poker_solver.spots import ORACLE_TAUS, TINY_RIVERS, data_name

from poker_solver.card import card_to_int, parse_board

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "tests" / "data" / "river"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(got, expected, what, atol=1e-8):
    np.testing.assert_allclose(
        got, expected, atol=atol, rtol=0, equal_nan=False, err_msg=what
    )


def encode(spot: HoldemSpot):
    cfg = spot.config
    bb = cfg.big_blind
    root = hole_root_state(spot)
    require(root.stacks[0] == root.stacks[1] and root.to_call == 0, "unequal stacks")
    payload = {
        "board": "".join(map(str, cfg.initial_board)),
        "pot_bb": pot_bb(root),
        # At a postflop root both stacks already exclude the starting pot.
        "stack_bb": root.stacks[0] / bb,
        "bets": list(cfg.bet_size_fractions),
        "raises": list(cfg.raise_size_xs) if cfg.postflop_raise_cap > 1 else [],
        "max_raises": cfg.postflop_raise_cap - 1,
        "all_in": cfg.include_all_in,
    }
    for p, key in enumerate(("ip", "oop")):
        payload[key] = [
            ["".join(map(str, h)), spot.weight(p, i)]
            for i, h in enumerate(spot.hands[p])
        ]
    return payload


def policy(result, field):
    out = {}
    for node in result["decisions"]:
        hands = result["seats"][node["player"]]["hands"]
        for hand, row in zip(hands, node[field], strict=True):
            key = hand["hand"] + node["key_suffix"]
            require(key not in out, f"duplicate {key}")
            require(len(node["actions"]) == len(row), f"bad width {key}")
            out[key] = row
    return out


def replay(game: ZeroSumHoldemGame, result, ev: AqreEvaluator):
    """Independently price each private hand under the profile and two deviations."""
    profile = policy(result, "strategy")
    require(set(profile) == {r.key for r in ev.rows}, "different information sets")
    decisions = {d["key_suffix"]: d for d in result["decisions"]}
    for row in ev.rows:
        close(decisions[row.key[4:]]["pot_bb"], row.scale, f"pot at {row.key}")
    probs = ev.to_flat(profile)
    require(np.isfinite(probs).all() and np.min(probs) >= 0.0, "bad probabilities")
    br = [best_response(game, profile, p) for p in (0, 1)]
    policies = [profile, profile | br[0][1], profile | br[1][1]]

    def visit(state):
        if game.is_terminal(state):
            u = game.utility(state)
            return np.array([u[0], u[0], u[1]]) + game.offset
        p = game.current_player(state)
        key = game.infoset_key(state, p)
        children = [game.apply(state, a) for a in game.legal_actions(state)]
        tokens = [
            (x.current_street_tokens or x.betting_tokens[-1])[-1] for x in children
        ]
        require(tokens == decisions[key[4:]]["actions"], f"action order at {key}")
        close(sum(profile[key]), 1.0, key, 1e-11)
        outcomes = np.stack([visit(x) for x in children])
        return np.sum(outcomes * np.array([s[key] for s in policies]).T, axis=0)

    total = [{}, {}]
    root = game.initial_state()
    for deal, probability in game.chance_outcomes(root):
        state = game.apply(root, deal)
        value, br0, br1 = visit(state)
        end = state
        for _ in range(2):
            end = game.apply(end, game.legal_actions(end)[0])
        check = game.utility(end)[0] + game.offset
        pot = 2 * game.offset
        for p, values in enumerate(
            ((value, br0, check), (pot - value, br1, pot - check))
        ):
            key = "".join(map(str, sorted(state.hole_cards[p], key=card_to_int)))
            total[p].setdefault(key, np.zeros(4))
            total[p][key] += probability * np.array([1, *values])

    for p, seat in enumerate(result["seats"]):
        require(len(seat["hands"]) == len(total[p]), "missing hands")
        for hand in seat["hands"]:
            mass, *values = total[p][hand["hand"]]
            close(hand["reach_weight"], mass, "hand weight")
            close(
                [hand["ev_bb"], hand["best_response_bb"], hand["checkdown_bb"]],
                np.array(values) / mass,
                hand["hand"],
            )
        close(
            seat["mean_abs_checkdown_change_bb"],
            sum(abs(v[1] - v[3]) for v in total[p].values()),
            "distance to checkdown",
        )
        close(seat["gain_bb"], br[p][0] + game.offset - seat["ev_bb"], "gain")
    close(
        result["seats"][0]["ev_bb"],
        expected_value(game, profile) + game.offset,
        "root value",
    )
    close(result["exploitability_bb"], 0.5 * (br[0][0] + br[1][0]), "exploitability")


def check_qre(ev, result, name, tau):
    logs = ev.to_flat(policy(result, "log_strategy"))
    actual = ev.to_flat(policy(result, "strategy"))
    close(np.exp(logs), actual, "logged profile", 1e-12)
    q, _, _ = ev.evaluate(logs)
    close(
        ev.to_flat(policy(result, "action_values_bb")),
        q + ev.game.offset,
        "conditional action values",
    )
    residual = ev.residual(logs, tau)
    require(residual <= 1.1e-10, f"independent residual {residual}")
    cert = result["certificate"]["base"]
    close(cert["worst_residual"], residual, "worst residual", 1e-11)
    close(cert["mean_residual"], ev.mean_residual(logs, tau), "mean residual", 1e-11)
    if name == "B*":
        # Fresh independent solve for the one-card perturbation.
        reference = solve_aqre(ev, tau)
        require(
            reference.residual <= 1e-10 and not reference.det_sign_changes,
            "dense continuation",
        )
        target = reference.log_sigma
    else:
        reference = json.loads((DATA / data_name(name, tau)).read_text())
        target = ev.to_flat(reference["log_strategy"])
    gap = np.max(np.abs(actual - np.exp(target)))
    # A at 0.25% has a poorly conditioned response map. Apply the same
    # explicit row-distance limit as the direct test in tests/test_rivers.py.
    limit = 0.005 if (name, tau) == ("A", 0.0025) else 1e-7
    require(gap <= limit, f"gap {gap} > {limit}")
    print(f"{name}  {tau:7.4f}  {residual:14.3e}  {gap:16.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    binary = "postflop.exe" if os.name == "nt" else "postflop"
    parser.add_argument(
        "--binary", type=Path, default=HERE / "target" / "release" / binary
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "spot.json"

        def run(flag, param):
            out = subprocess.run(
                [str(args.binary.resolve()), str(path), flag, str(param), "--json"],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
                timeout=120,
            )
            return json.loads(out.stdout)

        print("         tau        residual    max |Δ policy|")
        for name, spot in TINY_RIVERS.items():
            payload = encode(spot)
            if name == "B":
                require(
                    payload == json.loads((HERE / "examples/river.json").read_text()),
                    "example drift",
                )
            path.write_text(json.dumps(payload))
            game = ZeroSumHoldemGame(spot)
            ev = AqreEvaluator(game, pot_bb)
            for tau in ORACLE_TAUS:
                out = run("--tau", tau)
                replay(game, out, ev)
                check_qre(ev, out, name, tau)
            replay(game, run("--dcfr", 500), ev)

        # Change only 7s to 8s. Recompute both players' strategies.
        base = TINY_RIVERS["B"]
        changed = replace(
            base,
            hands=(base.hands[0], base.hands[1][:-1] + (tuple(parse_board("8s6s")),)),
        )
        payload = encode(changed)
        require(
            payload == json.loads((HERE / "examples/blocker.json").read_text()),
            "blocker example drift",
        )
        path.write_text(json.dumps(payload))
        game = ZeroSumHoldemGame(changed)
        ev = AqreEvaluator(game, pot_bb)
        out = run("--tau", 0.01)
        replay(game, out, ev)
        check_qre(ev, out, "B*", 0.01)
        changed_profile = policy(out, "strategy")
        for hole in ("9sTs", "8s8c", "3d3c"):
            key = f"{hole}|2c4s9dTdJh|r|b1000"
            print(
                f"{hole} facing the bet after 7s → 8s     {changed_profile[key][1]:.9%}"
            )

        # Different range widths and a card collision. Allow raises and shoves.
        base = TINY_RIVERS["A"]
        deeper = replace(
            base,
            hands=(base.hands[0][:-1], base.hands[1]),
            config=replace(
                base.config,
                bet_size_fractions=(0.5, 1.0),
                postflop_raise_cap=2,
                raise_size_xs=(3.0,),
                include_all_in=True,
                cap_allows_all_in=True,
            ),
        )
        path.write_text(json.dumps(encode(deeper)))
        game = ZeroSumHoldemGame(deeper)
        replay(game, run("--dcfr", 500), AqreEvaluator(game, pot_bb))
        print("Replayed all hands and best responses for 10 QRE and 4 DCFR profiles.")


if __name__ == "__main__":
    main()
