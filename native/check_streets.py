"""Price Rust profiles from private deals in the separate Python hold'em game.

Each recursive call conditions on one hero hand and a public history. It keeps
the hidden opponent hands together until after comparing actions. At a chance
node the Python game draws from the deck *of each deal*, in contrast to
Rust's public tree with card-removal masks at the leaves.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from poker_solver.action_abstraction import ACTION_CHECK
from poker_solver.card import full_deck, parse_board
from poker_solver.evaluator import evaluate
from poker_solver.hunl import HUNLConfig, Street
from poker_solver.ranges import HoldemSpot, ZeroSumHoldemGame, pot_bb

from .compare import BINARY, HERE, TURN, compare, interval, lock_costs, solve
from .turn_proof import verify


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def game_for(data: dict) -> ZeroSumHoldemGame:
    board = tuple(parse_board(data["board"]))
    pot = round(data["pot_bb"] * 100)
    cfg = HUNLConfig(
        starting_stack=round(data["stack_bb"] * 100),
        starting_street={3: Street.FLOP, 4: Street.TURN}[len(board)],
        initial_board=board,
        initial_pot=pot,
        initial_contributions=(pot // 2, pot // 2),
        bet_size_fractions=tuple(data["bets"]),
        raise_size_xs=tuple(data["raises"]) or (3.0,),
        postflop_raise_cap=data["max_raises"] + 1,
        include_all_in=data["all_in"],
        cap_allows_all_in=True,
        flop_allow_donk=True,
    )
    ranges = [data[name] for name in ("ip", "oop")]
    return ZeroSumHoldemGame(
        HoldemSpot(
            cfg,
            tuple(tuple(tuple(parse_board(h)) for h, _ in side) for side in ranges),
            tuple(tuple(w for _, w in side) for side in ranges),
        )
    )


def hand_name(hand) -> str:
    return "".join(map(str, sorted(hand)))


def check_value(state, hero, pot):
    """Checking every street needs only unordered runouts, even on the flop."""
    hero_hand, villain = state.hole_cards[hero], state.hole_cards[1 - hero]
    unseen = set(full_deck()) - set(hero_hand + villain + state.board)
    scores = []
    for cards in combinations(unseen, 5 - len(state.board)):
        board = state.board + cards
        x, y = evaluate(hero_hand + board), evaluate(villain + board)
        scores.append((x > y) + 0.5 * (x == y))
    require(len(scores) == {3: 990, 4: 44}[len(state.board)], "runout count")
    return pot * math.fsum(scores) / len(scores)


def profiles(data, result):
    """Demand exact coverage. A missing or impossible row must not default to uniform."""
    hands = []
    for side, seat in zip(("ip", "oop"), result["seats"], strict=True):
        names = [hand_name(parse_board(h)) for h, _ in data[side]]
        require(names == [h["hand"] for h in seat["hands"]], "hand order")
        hands.append(names)
    rows = {}
    nodes = {}
    for node in result["decisions"]:
        suffix = node["key_suffix"]
        require(suffix not in nodes, "duplicate public history")
        nodes[suffix] = node
        for i, row in zip(node["hand_indices"], node["strategy"], strict=True):
            require(0 <= i < len(hands[node["player"]]), "hand index")
            key = hands[node["player"]][i] + suffix
            require(key not in rows and len(row) == len(node["actions"]), key)
            require(all(0 <= p <= 1 for p in row) and abs(sum(row) - 1) <= 1e-11, key)
            rows[key] = row
    return rows, nodes


def replay(data, result, cut, lock=None, source=None):
    game = game_for(data)
    rows, nodes = profiles(data, result)
    original = profiles(data, source)[0] if lock is not None else {}
    for suffix, node in nodes.items():
        expected = node["player"] == lock and "|t|" in suffix
        require(node["locked"] == expected, "wrong fixed decision")
    if lock is not None:
        keys = {key for key in original if nodes[key[4:]]["player"] == lock}
        require(
            keys and all(rows[k] == original[k] for k in keys),
            "changed turn probabilities",
        )
    seen = set()
    max_error = 0.0

    def equal(x, y, description):
        nonlocal max_error
        require(abs(x - y) <= 1e-9, f"{description} differs by {x - y}")
        max_error = max(max_error, abs(x - y))

    def value(deals, hero):
        # Weights include the joint deal prior, chance and opponent reach.
        first = deals[0][0]
        if game.is_terminal(first):
            v = math.fsum(w * (game.utility(s)[hero] + game.offset) for s, w in deals)
            return v, v
        actor = game.current_player(first)
        if actor == -1:
            grouped = defaultdict(list)
            for s, w in deals:
                outcomes = game.chance_outcomes(s)
                require(len(outcomes) == 48 - len(s.board), "incomplete legal deck")
                for card, p in outcomes:
                    grouped[card].append((game.apply(s, card), w * p))
            children = [value(group, hero) for group in grouped.values()]
            return tuple(map(math.fsum, zip(*children, strict=True)))
        if cut and first.street == Street.RIVER:
            return value([(game.apply(s, ACTION_CHECK), w) for s, w in deals], hero)
        actions = game.legal_actions(first)
        keys = [game.infoset_key(s, actor) for s, _ in deals]
        seen.update(keys)
        suffix = keys[0][4:]
        node = nodes[suffix]
        require(node["player"] == actor, "wrong seat")
        equal(pot_bb(first), node["pot_bb"], suffix)
        moves = []
        for a in actions:
            child = game.apply(first, a)
            moves.append((child.current_street_tokens or child.betting_tokens[-1])[-1])
        require(moves == node["actions"], "action order at " + suffix)
        if actor == hero:
            require(len(set(keys)) == 1, "opponent holding leaked into hero's key")
            branch = [
                value([(game.apply(s, a), w) for s, w in deals], hero) for a in actions
            ]
            fixed = math.fsum(
                p * v[0] for p, v in zip(rows[keys[0]], branch, strict=True)
            )
            if hero == lock and first.street == Street.TURN:
                best = math.fsum(
                    p * v[1] for p, v in zip(original[keys[0]], branch, strict=True)
                )
            else:
                best = max(v[1] for v in branch)
            return fixed, best
        branch = []
        for i, a in enumerate(actions):
            following = [
                (game.apply(s, a), w * rows[key][i])
                for (s, w), key in zip(deals, keys, strict=True)
            ]
            branch.append(value(following, hero))
        return tuple(map(math.fsum, zip(*branch, strict=True)))

    root = game.initial_state()
    prior = [(game.apply(root, a), p) for a, p in game.chance_outcomes(root)]
    pot = data["pot_bb"]
    gains = []
    for hero, seat in enumerate(result["seats"]):
        v_total = gain = change = 0.0
        for h in seat["hands"]:
            deals = [
                (s, w) for s, w in prior if hand_name(s.hole_cards[hero]) == h["hand"]
            ]
            mass = math.fsum(w for _, w in deals)
            v, b = value(deals, hero)
            check = math.fsum(w * check_value(s, hero, pot) for s, w in deals)
            for key, target in (
                ("reach_weight", mass),
                ("ev_bb", v / mass),
                ("best_response_bb", b / mass),
                ("checkdown_bb", check / mass),
            ):
                equal(h[key], target, h["hand"] + " " + key)
            v_total += v
            gain += b - v
            change += abs(v - check)
        equal(seat["ev_bb"], v_total, "seat value")
        equal(seat["gain_bb"], gain, "seat gain")
        equal(seat["mean_abs_checkdown_change_bb"], change, "check-down distance")
        gains.append(gain)
    equal(result["exploitability_bb"], sum(gains) / 2, "mean gain")
    require(seen == set(rows), "extra policy rows")
    require({key[4:] for key in seen} == set(nodes), "extra public histories")
    interval(result)
    return len(prior), len(seen), max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BINARY)
    args = parser.parse_args()

    def check(path, n, cut, lock=None, source=None):
        data = json.loads(path.read_text())
        result = solve(args.binary, path, n, cut, lock)
        count, infosets, err = replay(data, result, cut, lock, source)
        rule = (
            ("fix-IP", "fix-OOP")[lock]
            if lock is not None
            else ("cut" if cut else "bet")
        )
        print(
            f"{path.stem:<11} {rule}   {count} deals   {infosets:>6} rows   largest discrepancy {err:.2e}"
        )
        return result

    full = check(TURN, 1000, False)
    cut = check(TURN, 1000, True)
    exact_full, exact_cut, _ = verify()
    for result, target in ((full, exact_full), (cut, exact_cut)):
        lo, hi = interval(result)
        require(lo <= target <= hi, f"interval excludes exact value {target}")
    print(f"Both intervals contain the exact values {exact_full} and {exact_cut}.")
    locked = [check(TURN, 1000, False, p, cut) for p in (0, 1)]
    for label, bounds in zip(
        ("IP", "OOP", "mean"), lock_costs(full, *locked), strict=True
    ):
        print(f"{label} turn policy cost {bounds} BB")
    low, high = compare(full, cut)
    print(f"IP game value difference lies in [{low:.8f}, {high:.8f}] BB")
    weighted = HERE / "examples/weighted.json"
    check(weighted, 200, False)
    check(weighted, 200, True)
    flop = HERE / "examples/flop.json"
    check(flop, 2, True)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "all_in.json"
        data = json.loads(flop.read_text())
        # Keep both future betting rounds, three legal private deals and a
        # turn/river reveal order. A called shove instead runs out the board.
        path.write_text(json.dumps(dict(data, stack_bb=1, all_in=True)))
        check(path, 2, False)
        # This extra holding shares a card with one of OOP's hands. After
        # a turn bet and call the river raises start at a new chip level.
        data = json.loads(weighted.read_text())
        data["ip"].append(["QhTh", 0.4])
        path = Path(d) / "raises.json"
        path.write_text(
            json.dumps(dict(data, stack_bb=18, bets=[0.5], raises=[3.0], max_raises=1))
        )
        check(path, 3, False)


if __name__ == "__main__":
    main()
