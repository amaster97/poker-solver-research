"""A neural input collision, using three archived solver fixtures. No ML dependencies.

The board and the two ranges below are in the archived suit convention.
Each output slot is a hand value in pot units. Only positive-range targets
from the original fixture are included in scale.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import tempfile
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOARD = ("2s", "5h", "8d", "9c", "Kd")
DECK = tuple(r + s for r in "23456789TJQKA" for s in "shdc")
HANDS = tuple(a + b for a, b in combinations(DECK, 2))
BETS = [0.15, 0.33, 0.75, 1.50]


def read(file):
    with (HERE / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def example(pot, stack, rows):
    data = dict(
        board="".join(BOARD),
        pot_bb=pot,
        stack_bb=stack,
        bets=BETS,
        raises=[3.0],
        max_raises=1,
        all_in=True,
    )
    for p, key in enumerate(("ip", "oop")):
        data[key] = [
            [r["hand"], float(r["weight"])] for r in rows if r["seat"] == str(p)
        ]
    return data


def features(game):
    """Two normalized ranges, public cards and three scalar features."""
    x = []
    for side in ("ip", "oop"):
        reach = dict(game[side])
        if len(reach) != 30 or len(game[side]) != 30:
            raise ValueError("expected 30 distinct hands per seat")
        for hand, w in reach.items():
            if (
                hand not in HANDS
                or hand[:2] in BOARD
                or hand[2:] in BOARD
                or not 0 < w < math.inf
            ):
                raise ValueError("invalid hand or weight")
        mass = math.fsum(reach.values())
        x.extend(reach.get(hand, 0) / mass for hand in HANDS)
    x.extend(float(card in BOARD) for card in DECK)
    pot, stack = game["pot_bb"], game["stack_bb"]
    x.extend([stack / (pot + stack), 1.0, 1.0 / pot])  # OOP is seat 1 in this fixture.
    return x


def check_deals(game, values):
    """Range weights must account for the other player's blocked cards."""
    mass = total = count = 0
    for (a, wa), (b, wb) in product(game["ip"], game["oop"]):
        if len({a[:2], a[2:], b[:2], b[2:]}) != 4:
            continue
        count += 1
        mass += wa * wb
        total += wa * wb * (values[0, a] + values[1, b])
    if count != 825 or not abs(total / mass - 1) < 1e-7:
        raise ValueError("pot shares or card removal disagree with the fixture")


def regenerate(binary, game):
    """Fresh small-game replay. Order and floating-point paths can differ by build."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "scale.json"
        path.write_text(json.dumps(game))
        out = json.loads(
            subprocess.check_output(
                [str(binary.resolve()), str(path), "--dcfr", "1000", "--json"],
                text=True,
            )
        )
    pot = game["pot_bb"]
    if (
        out["iterations"] != 1000
        or out["method"] != "dcfr"
        or out["board"] != game["board"]
    ):
        raise ValueError("unexpected native solve")
    tokens = out["decisions"][0]["actions"]
    if tokens[1] != f"b{round(100 * max(1, BETS[0] * pot))}":
        raise ValueError("wrong minimum bet")
    return {
        (p, h["hand"]): h["ev_bb"] / pot
        for p, s in enumerate(out["seats"])
        for h in s["hands"]
    }


def gap(a, b):
    if (
        a.keys() != b.keys()
        or len(a) != 60
        or not all(math.isfinite(x) for x in (*a.values(), *b.values()))
    ):
        raise ValueError("incomplete hand values")
    return max((abs(a[k] - b[k]), k) for k in a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path, help="optionally solve the three games again"
    )
    args = parser.parse_args()
    rows = read("scale.csv")
    geometry = read("scale_games.csv")
    if len(rows) != 60 or [int(g["pot_bb"]) for g in geometry] != [4, 8, 16]:
        raise ValueError("unexpected examples")
    xs, labels, fresh = [], [], []
    print("Archived fixtures. Values and bounds are fractions of the pot.")
    for game in geometry:
        pot, stack = int(game["pot_bb"]), int(game["stack_bb"])
        data = example(pot, stack, rows)
        xs.append(features(data))
        values = {
            (int(r["seat"]), r["hand"]): float(r[f"ev_{pot}bb"]) / pot for r in rows
        }
        check_deals(data, values)
        labels.append(values)
        lo, hi = 1 - float(game["br_oop_bb"]) / pot, float(game["br_ip_bb"]) / pot
        print(
            f"Pot {pot:>2} BB  behind {stack:>3} BB  smallest bet {max(1 / pot, BETS[0]):.0%}  IP interval [{lo:.6f}, {hi:.6f}]"
        )
        if args.binary:
            solved = regenerate(args.binary, data)
            check_deals(data, solved)
            fresh.append(solved)
            print(f"  max |fresh minus archived| {gap(solved, values)[0]:.8g}")
    if (
        any(len(x) != 2707 or x[:-1] != xs[0][:-1] for x in xs)
        or len({x[-1] for x in xs}) != 3
    ):
        raise ValueError("expected a collision until the final feature")
    delta, key = gap(labels[0], labels[1])
    control, _ = gap(labels[1], labels[2])
    if delta <= 0.001 or control != 0:
        raise ValueError("archived scale comparison changed")
    print(
        f"Same first 2,706 inputs. Largest 4/8 shift {delta:.8f} for seat {key[0]}, {key[1]}."
    )
    print(f"One prediction must miss at least one of these labels by {delta / 2:.8f}.")
    print(f"Largest 8/16 shift {control:.8f}. Feature 2,707 is BB / pot.")
    if fresh:
        print(
            f"Fresh 4/8 maximum {gap(fresh[0], fresh[1])[0]:.8f}, 8/16 maximum {gap(fresh[1], fresh[2])[0]:.8f}"
        )


if __name__ == "__main__":
    main()
