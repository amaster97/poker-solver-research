"""Solve a river three ways and ask the same full-tree evaluator to score each answer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from poker_solver.action_abstraction import ACTION_CALL, ACTION_CHECK, ACTION_FOLD
from poker_solver.best_response import exploitability
from poker_solver.card import cards_str
from poker_solver.dcfr import DCFRSolver
from poker_solver.newton import VectorSystem, trace
from poker_solver.oracle import AqreEvaluator, solve_aqre
from poker_solver.qre import QreParams
from poker_solver.ranges import (
    HoldemSpot,
    ZeroSumHoldemGame,
    hole_root_state,
    pot_bb,
    with_hole,
)
from poker_solver.spots import ORACLE_TAUS, TINY_RIVERS
from poker_solver.vector import solve


@dataclass(frozen=True)
class Comparison:
    evaluator: AqreEvaluator
    dense: np.ndarray
    krylov: np.ndarray
    mirror: np.ndarray

    def rows(self):
        """Re-evaluate all three policies on the enumerated tree."""
        for method, log_policy in (
            ("Dense Newton", self.dense),
            ("Newton-Krylov", self.krylov),
            ("Mirror descent", self.mirror),
        ):
            gap = np.max(np.abs(np.exp(log_policy) - np.exp(self.dense)))
            yield method, log_policy, float(gap)


def compare(spot: HoldemSpot, tau: float) -> Comparison:
    """Run independent numerical methods on the same finite game and temperature."""
    ev = AqreEvaluator(ZeroSumHoldemGame(spot), pot_bb)
    dense = solve_aqre(ev, tau)
    if dense.det_sign_changes:
        raise RuntimeError("Dense continuation crossed a possible fold")

    system = VectorSystem(spot)
    path = trace(system, 1.0 / tau)
    if not path.reached:
        raise RuntimeError(f"Newton-Krylov stopped early ({path.reason})")
    system.load(path.z)
    krylov = ev.to_flat(system.solver.log_strategy())

    mirror = solve(spot, QreParams(tau=tau, tol=1e-10, algorithm="auto"))
    if not mirror.converged:
        raise RuntimeError(f"Mirror descent stopped after {mirror.iterations} sweeps")
    return Comparison(ev, dense.log_sigma, krylov, ev.to_flat(mirror.log_strategy))


def report(name: str, tau: float, control: bool = False, dcfr: int = 0) -> str:
    spot = TINY_RIVERS[name]
    comp = compare(spot, tau)
    ev = comp.evaluator
    game = ev.game
    root = hole_root_state(spot)
    check, bet = game.legal_actions(root)
    facing = game.apply(root, bet)
    if check != ACTION_CHECK or game.legal_actions(facing) != [
        ACTION_FOLD,
        ACTION_CALL,
    ]:
        raise ValueError("This display expects a single bet size and no raises")

    lines = [
        f"River {name}    {cards_str(root.board)}    {pot_bb(root):g} BB pot    "
        f"{pot_bb(facing) - pot_bb(root):g} BB bet    tau = {tau:g}",
        "",
        "In position      Weight    Call EV - fold EV      Call",
    ]
    q = ev.to_dict(ev.evaluate(comp.dense)[0])
    p = ev.to_dict(np.exp(comp.dense))
    for index, hand in enumerate(spot.hands[0]):
        key = game.infoset_key(with_hole(facing, 0, hand), 0)
        diff = q[key][1] - q[key][0]
        lines.append(
            f"{cards_str(hand):<15}  {spot.weight(0, index):>6g}        "
            f"{diff:>+9.5f} BB    {p[key][1]:>7.2%}"
        )

    lines.extend(["", "Method             Max residual      Max gap vs dense"])
    for method, ls, gap in comp.rows():
        residual = ev.residual(ls, tau)
        lines.append(f"{method:<18}   {residual:>10.2e}   {gap:>19.2e}")
        if not (residual <= 1e-9 and gap <= 1e-7):
            raise RuntimeError(f"{method} disagrees at tau={tau:g}")

    if control:
        # Changing the map deliberately. Keep the correct equilibrium above separate.
        wrong = solve_aqre(ev, tau, value_map=ev.counterfactual_values)
        lines.extend(
            [
                "",
                "Control using unnormalized values",
                f"  Residual under its own map    {wrong.residual:.3e}",
                f"  Residual under agent QRE      {ev.residual(wrong.log_sigma, tau):.3e}",
                f"  Max action probability gap    {np.max(np.abs(np.exp(wrong.log_sigma) - np.exp(comp.dense))):.3e}",
            ]
        )

    if dcfr:
        average = DCFRSolver(game).solve(dcfr)
        lines.extend(
            [
                "",
                "Mean unilateral gain against each profile (BB)",
                f"  DCFR average ({dcfr:,} iterations)   {exploitability(game, average):.6f}",
                f"  Agent QRE at tau = {tau:g}          {exploitability(game, p):.6f}",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spot", choices=sorted(TINY_RIVERS), default="B")
    parser.add_argument("--tau", type=float, choices=ORACLE_TAUS, default=0.01)
    parser.add_argument(
        "--control",
        action="store_true",
        help="solve again without normalizing the beliefs",
    )
    parser.add_argument(
        "--dcfr",
        type=int,
        default=0,
        metavar="N",
        help="add a DCFR baseline after N iterations",
    )
    args = parser.parse_args()
    if args.dcfr < 0:
        parser.error("--dcfr must be nonnegative")
    print(report(args.spot, args.tau, args.control, args.dcfr))


if __name__ == "__main__":
    main()
