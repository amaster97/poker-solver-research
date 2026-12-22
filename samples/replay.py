"""Audit the released numbers with the Python standard library."""

from __future__ import annotations

import csv
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RANKS = "AKQJT98765432"


def read_rows(filename: str) -> list[dict[str, str]]:
    with (HERE / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def policies(filename: str) -> dict[str, dict[str, float]]:
    """Check each strategy and reconstruct its EV from the action values."""
    out = {}
    for row in read_rows(filename):
        hand = row["hand"]
        probs = {k[2:]: float(p) for k, p in row.items() if k.startswith("p_")}
        value = math.fsum(p * float(row[f"ev_{a}_bb"]) for a, p in probs.items())
        if hand in out or not all(0 <= p <= 1 for p in probs.values()):
            raise ValueError(f"Invalid strategy for {hand}")
        if abs(math.fsum(probs.values()) - 1) > 1e-12:
            raise ValueError(f"Unnormalized strategy for {hand}")
        if not abs(value - float(row["ev_bb"])) <= 1e-12:
            raise ValueError(f"EV mismatch for {hand}")
        out[hand] = probs
    if len(out) != 169:
        raise ValueError(f"Expected all 169 hand classes in {filename}")
    return out


def hand_class(a: int, b: int) -> str:
    """Increasing card indices run from the aces to the deuces."""
    high, low = RANKS[a // 4], RANKS[b // 4]
    suffix = "" if high == low else "s" if a % 4 == b % 4 else "o"
    return high + low + suffix


def limp_check() -> float:
    """Chance of the SB limping and the BB checking, over all legal deals."""
    sb, bb = policies("sb_open.csv"), policies("bb_vs_limp.csv")
    hands = [(a, b, hand_class(a, b)) for a, b in combinations(range(52), 2)]
    # A card in the small blind's hand excludes every opposing pair holding it.
    # Subtract both card totals, then add back the pair subtracted twice.
    checks = {hand: bb[hand]["check"] for _, _, hand in hands}
    blocked = [0.0] * 52
    for a, b, hand in hands:
        blocked[a] += checks[hand]
        blocked[b] += checks[hand]
    total = math.fsum(checks[h] for _, _, h in hands)
    mass = math.fsum(
        sb[h]["limp"] * (total - blocked[a] - blocked[b] + checks[h])
        for a, b, h in hands
    )
    return mass / (math.comb(52, 2) * math.comb(50, 2))


def river_summary() -> tuple[int, dict[str, float]]:
    """Give each board and seat equal weight after averaging over its deals."""
    rows = read_rows("river_values.csv")
    counts = Counter((r["board"], r["seat"]) for r in rows)
    turns = Counter(r["board"][:8] for r in rows)
    if len(turns) != 7 or set(turns.values()) != {10} or len(counts) != 70:
        raise ValueError("Expected five rivers per turn with two distinct seats")
    for row in rows:
        if any(counts[row["board"], seat] != 1 for seat in ("SB", "BB")):
            raise ValueError("Each river must include both seats exactly once")
    values = {
        arm: [float(r[f"{arm}_mae_bb"]) for r in rows]
        for arm in ("checkdown", "qre", "early_stop")
    }
    if not all(
        math.isfinite(v) and v >= 0 for column in values.values() for v in column
    ):
        raise ValueError("Invalid mean absolute change")
    larger = sum(a > b for a, b in zip(values["checkdown"], values["qre"], strict=True))
    return larger, {arm: median(v) for arm, v in values.items()}


def missed_limits() -> dict[str, int]:
    """Count misses using the original hand-level coverage tests on each seat."""
    counts = dict.fromkeys(("checkdown", "qre", "early_stop"), 0)
    for row in read_rows("river_values.csv"):
        for arm in counts:
            near = float(row[f"{arm}_within_075"])
            far = float(row[f"{arm}_within_300"])
            if not 0 <= near <= far <= 1 + 1e-12:
                raise ValueError("Invalid hand mass within a threshold")
            counts[arm] += int(near < 0.90 or far < 0.99)
    return counts


def main() -> None:
    print(f"Limp then check across legal deals     {limp_check():.6%}")
    larger, medians = river_summary()
    print(f"Check-down moved values more than QRE  {larger}/70 board-seat pairs")
    missed = missed_limits()
    for arm, value in medians.items():
        print(f"{arm:<12}  median {value:.6f} BB    outside limits {missed[arm]}/70")


if __name__ == "__main__":
    main()
