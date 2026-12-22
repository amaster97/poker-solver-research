"""Recalculate summaries from archived results. Standard library only."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def reference_widths() -> dict[int, list[float]]:
    """2E in BB is the width of the interval between the two best replies."""
    rows = read("reference.csv")
    require(
        len(rows) == 40 and {int(r["case"]) for r in rows} == set(range(1, 41)),
        "missing turn",
    )
    require(len({r["flop_group"] for r in rows}) == 6, "unexpected flop groups")
    widths = {1000: [], 2000: [], 16000: []}
    for row in rows:
        pot = float(row["turn_pot_bb"])
        require(0 < pot < math.inf, "invalid pot")
        for n, output in widths.items():
            pct = row[f"exploitability_pct_{n}"]
            if n == 16000:
                require(bool(pct) == (pot > 41.67), "wrong deep subset")
                if not pct:
                    continue
            width = 2 * pot * float(pct) / 100
            require(0 <= width < math.inf, "invalid exploitability")
            output.append(width)
    require(len(widths[16000]) == 7, "missing follow-up")
    require(
        len({r["flop_group"] for r in rows if r["exploitability_pct_16000"]}) == 1,
        "deep cases cover exactly one flop",
    )
    return widths


def classify(distance_bb: float, width_bb: float, threshold_bb: float) -> str:
    """One value threshold only. The historical rule defers equality at the margin."""
    if not all(0 <= v < math.inf for v in (distance_bb, width_bb, threshold_bb)):
        raise ValueError("Use nonnegative finite amounts in BB")
    if distance_bb + width_bb < threshold_bb:
        return "within"
    if distance_bb - width_bb > threshold_bb:
        return "outside"
    return "undecided"


def timing():
    """Three rotated rounds on each board. Accuracy was assessed once per policy."""
    rows = read("qre_times.csv")
    expected = {(b, i) for b in ("6d4h3sKc2h", "Kd9h2s5c8d") for i in (1, 2, 3)}
    require(
        len(rows) == 6 and {(r["board"], int(r["round"])) for r in rows} == expected,
        "missing paired timing",
    )
    savings, ratios, gaps = [], [], {}
    orders = ["classic-old-short", "old-short-classic", "short-classic-old"]
    for r in rows:
        require(r["order"] == orders[int(r["round"]) - 1], "timing order changed")
        dcfr, old, new = [
            float(r[k]) for k in ("dcfr_s", "baseline_qre_s", "candidate_qre_s")
        ]
        require(all(0 < v < math.inf for v in (dcfr, old, new)), "invalid time")
        savings.append(1 - new / old)
        ratios.append(new / dcfr)
        # The two game-frame values sum to the initial 4 BB.
        gap_pct = (
            100 * (float(r["seat0_br_bb"]) + float(r["seat1_br_bb"]) - 4) / (2 * 4)
        )
        require(0 <= gap_pct < math.inf, "invalid best replies")
        require(
            gaps.setdefault(r["board"], gap_pct) == gap_pct, "inconsistent best replies"
        )
    return median(savings), ratios, gaps


def sampling():
    """Compare archived rates. Rebuilding them from private charts is a separate step."""
    rows = read("sampling.csv")
    groups = {}
    for r in rows:
        game, n = r["game"], int(r["flop_classes"])
        require(int(r["heldout_draws"]) == {"Dealer": 274, "SB-IP": 275}[game], "draws")
        values = tuple(float(r[k]) for k in ("costly_share", "own_only_share"))
        require(
            all(0 <= x <= 1 for x in values)
            and 0 < float(r["weight"]) < math.inf
            and int(r["hand_decisions"]) > 0,
            "invalid chart summary",
        )
        groups.setdefault(game, {})[n] = values
    require(
        len(rows) == 4
        and set(groups) == {"Dealer", "SB-IP"}
        and all(set(g) == {12, 24} for g in groups.values()),
        "missing chart summary",
    )
    return {
        game: tuple(100 * (b - a) for a, b in zip(g[12], g[24], strict=True))
        for game, g in groups.items()
    }


def main():
    print("Reference game value interval widths in BB")
    widths = reference_widths()
    for n, w in widths.items():
        print(
            f"{n:>6} iterations   n={len(w):>2}   median {median(w):.6f}   max {max(w):.6f}"
        )
    print("Hypothetical 0.070 BB difference at the widest 2,000-step reference")
    print(classify(0.070, max(widths[2000]), 0.075))
    print("\nQRE optimization on two rivers")
    saving, ratios, gaps = timing()
    print(
        f"Median time saved {saving:.2%}, worst ratio {max(ratios):.3f}x, over 2x {sum(r > 2 for r in ratios)}/6"
    )
    for b, gap in gaps.items():
        print(f"{b}   exploitability {gap:.6f}% of pot")
    print("\nChange in share of costly play, 24 minus 12 flops (percentage points)")
    for game, (joint, own) in sampling().items():
        print(f"{game:<8} joint {joint:+.3f}   own only {own:+.3f}")


if __name__ == "__main__":
    main()
