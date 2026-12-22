"""Bound the effect of a river cut on game value and on each turn policy.

Only the Python standard library and the compiled Rust binary are required.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BINARY = (
    HERE / "target" / "release" / ("postflop.exe" if os.name == "nt" else "postflop")
)
TURN = HERE / "examples" / "turn.json"


def solve(binary: Path, spot: Path, n: int, cut: bool, lock: int | None = None) -> dict:
    cmd = [str(binary.resolve()), str(spot), "--dcfr", str(n), "--json"]
    if cut:
        cmd.append("--checkdown-river")
    if lock is not None:
        cmd.extend(["--lock-turn", ("ip", "oop")[lock]])
    result = json.loads(subprocess.check_output(cmd, text=True))
    fixed = {d["player"] for d in result["decisions"] if d["locked"]}
    if fixed != (set() if lock is None else {lock}):
        raise ValueError("Wrong seat constraint")
    if (
        result["method"] != "dcfr"
        or result["iterations"] != n
        or result["checkdown_river"] != cut
    ):
        raise ValueError("Wrong method, iteration count or river rule")
    return result


def interval(result: dict) -> tuple[float, float]:
    """Against a fixed OOP policy IP can get at most BR_IP, and conversely."""
    ip, oop = result["seats"]
    pot = result["decisions"][0]["pot_bb"]
    if not math.isclose(ip["ev_bb"] + oop["ev_bb"], pot, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Root values do not sum to the pot")
    if any(s["gain_bb"] < -1e-10 for s in (ip, oop)):
        raise ValueError("A best response lost value")
    lo = pot - (oop["ev_bb"] + oop["gain_bb"])
    hi = ip["ev_bb"] + ip["gain_bb"]
    if not math.isclose(
        hi - lo, 2 * result["exploitability_bb"], rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("Best-response interval has the wrong width")
    return lo, hi


def compare(full: dict, cut: dict) -> tuple[float, float]:
    a, b = interval(full), interval(cut)
    return a[0] - b[1], a[1] - b[0]


def lock_costs(full: dict, ip_fixed: dict, oop_fixed: dict):
    """IP loses V - V_IPfixed. OOP loses V_OOPfixed - V. V cancels in the sum."""

    def loss(x, y, scale=1.0):
        a, b = compare(x, y)
        if b < -1e-9:
            raise ValueError("Fixing a seat cannot improve its minimax value")
        return max(0.0, a) * scale, max(0.0, b) * scale

    return (loss(full, ip_fixed), loss(oop_fixed, full), loss(oop_fixed, ip_fixed, 0.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spot", type=Path, nargs="?", default=TURN)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    if len(json.loads(args.spot.read_text())["board"]) != 8:
        parser.error("this comparison takes a turn board")
    full, cut = (
        solve(args.binary, args.spot, args.iterations, rule) for rule in (False, True)
    )
    ip, oop = (
        solve(args.binary, args.spot, args.iterations, False, seat) for seat in (0, 1)
    )
    print(
        f"{full['board']}    {args.iterations:,} iterations per game    all values in BB"
    )
    print("Interval endpoints below are rounded to six decimal places.")
    print(
        f"{'River':<15} {'IP value':>10} {'Mean BR gain':>14}   IP equilibrium value interval"
    )
    for name, result in (
        ("Betting", full),
        ("Check-down", cut),
        ("IP fixed", ip),
        ("OOP fixed", oop),
    ):
        lo, hi = interval(result)
        print(
            f"{name:<15} {result['seats'][0]['ev_bb']:>10.6f} {result['exploitability_bb']:>14.6f}   [{lo:.6f}, {hi:.6f}]"
        )
    lo, hi = compare(full, cut)
    print(f"IP difference, betting minus check-down   [{lo:.6f}, {hi:.6f}] BB")
    print("Cost of using the check-down turn policy when river betting is restored")
    for name, (lo, hi) in zip(
        ("IP", "OOP", "Seat mean"), lock_costs(full, ip, oop), strict=True
    ):
        print(f"    {name:<12}  [{lo:.6f}, {hi:.6f}] BB")
    print(
        "Each fixed game constrains one seat on the turn only. Both river strategies are free."
    )


if __name__ == "__main__":
    main()
