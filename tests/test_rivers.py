"""Compare probability residuals and actual distances to stored solutions.

A local conditioning estimate can be vacuous. The ill-conditioned case
gets a direct check at tighter tolerance. A negative control drops the
conditioning denominator and must diverge from the reference.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from poker_solver.oracle import AqreEvaluator, solve_aqre
from poker_solver.ranges import ZeroSumHoldemGame, pot_bb
from poker_solver.spots import ORACLE_TAUS, TINY_RIVERS, data_name
from poker_solver.vector import VectorQreSolver, solve

from poker_solver.qre import QreParams
from tests import thresholds as gates

DATA = Path(__file__).parent / "data" / "river"

#: sha256 of the stored answers (filled from the builder's log; a mismatch
#: means the file changed and must be re-derived, never edited).
ORACLE_SHA256: dict[str, str] = {
    "tiny_river_A_pot_tau0.0025.json": "185c8f863aed98e76d8d2c27998665d7ecfb939f92de698ec1e3421ab35c3f15",
    "tiny_river_A_pot_tau0.01.json": "cf0c23f68d9426d255810c71337a1853b91d72c2a2608bb857c28931ed6f8c4e",
    "tiny_river_A_pot_tau0.05.json": "2fcbcd51efa8bb0d214c8e7d3f1d26c86721467714b582b9735fc0cf8edbb8cc",
    "tiny_river_B_pot_tau0.0025.json": "2f7175522b52f1cb14604679293827e6de1bb993a0499b36b3a8ca35e6713e80",
    "tiny_river_B_pot_tau0.01.json": "e0f07fa7e3d14c56a78605688180d9ac62540bb778c6da07493e5da2cf09e738",
    "tiny_river_B_pot_tau0.05.json": "602b27133449e7d916e6deacd73b491829b0398da6890e1547dd65e97c3a1794",
    "tiny_river_C_pot_tau0.0025.json": "d1daffd8a7f62dd3c4758bc8906f94d6701c69d6d8f2c73b1fa8fc99d7c6c700",
    "tiny_river_C_pot_tau0.01.json": "1ccc2607919a0949a9138489295319c7652cb62be1e3242a17157f39c88a7d9f",
    "tiny_river_C_pot_tau0.05.json": "bdd2e8cc1ad6b5e22ce70d51bfc0c8fe0f7e5e41d09e526d2c52fcab75122b3d",
}

CASES = [(name, tau) for name in sorted(TINY_RIVERS) for tau in ORACLE_TAUS]


def _stored(name: str, tau: float) -> tuple[AqreEvaluator, dict, np.ndarray]:
    path = DATA / data_name(name, tau)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ORACLE_SHA256[path.name], path.name
    payload = json.loads(raw)
    ev = AqreEvaluator(ZeroSumHoldemGame(TINY_RIVERS[name]), pot_bb)
    return ev, payload, ev.to_flat(payload["log_strategy"])


def test_every_stored_answer_is_pinned() -> None:
    assert sorted(ORACLE_SHA256) == sorted(data_name(n, t) for n, t in CASES)


@pytest.mark.parametrize(("name", "tau"), CASES)
def test_v3_stored_answer_self_certifies(name: str, tau: float) -> None:
    ev, payload, ls = _stored(name, tau)
    assert payload["det_sign_changes"] == 0
    assert ev.residual(ls, tau) <= gates.V3_ORACLE_SELF_CERT_TOL


@pytest.mark.parametrize(
    ("name", "tau"), [case for case in CASES if case != ("A", 0.0025)]
)
def test_v3_vector_reference_within_o1_of_the_oracle(name: str, tau: float) -> None:
    ev, payload, ls_star = _stored(name, tau)
    res = solve(
        TINY_RIVERS[name], QreParams(tau=tau, tol=gates.V3_ENGINE_TOL, algorithm="auto")
    )
    assert res.converged
    ls = ev.to_flat(res.log_strategy)
    r = ev.residual(ls, tau)
    assert r <= gates.V3_ENGINE_TOL
    dist = float(np.max(np.abs(np.exp(ls) - np.exp(ls_star))))
    kappa = payload["kappa_prob_inf"]
    assert kappa is not None and _o1_informative(kappa)
    assert dist <= gates.o1_bound(kappa, r), f"O1: {dist:.3e} > 2*{kappa:.3g}*{r:.3e}"


#: An O1 bound at or above this cannot fail (probabilities differ by <= 1).
O1_NON_INFORMATIVE_BOUND = 1.0
#: The reference tol of the direct check, where O1 is non-informative.
DIRECT_CHECK_TOL = 1e-10
# Max absolute change in action frequency for the direct comparison.
WRONG_ROW_DISTANCE = 0.005


def _o1_informative(kappa: float) -> bool:
    return gates.o1_bound(kappa, gates.V3_ENGINE_TOL) < O1_NON_INFORMATIVE_BOUND


def _non_informative_cases() -> list[tuple[str, float]]:
    out = []
    for name, tau in CASES:
        kappa = _stored(name, tau)[1]["kappa_prob_inf"]
        if kappa is not None and not _o1_informative(kappa):
            out.append((name, tau))
    return out


def test_v3_non_informative_set_is_exactly_spot_a_at_quarter_percent() -> None:
    """A rebuilt oracle cannot silently move cases out of the evidence."""
    assert _non_informative_cases() == [("A", 0.0025)]


@pytest.mark.parametrize(("name", "tau"), [("A", 0.0025)])
def test_v3_direct_check_where_o1_is_non_informative(
    name: str, tau: float, record_property: Callable[[str, object], None]
) -> None:
    """Compare action frequencies directly where the linear estimate is vacuous."""
    ev, payload, ls_star = _stored(name, tau)
    assert (name, tau) in _non_informative_cases()
    res = solve(
        TINY_RIVERS[name],
        QreParams(
            tau=tau, tol=DIRECT_CHECK_TOL, algorithm="auto", max_iterations=200_000
        ),
    )
    assert res.converged
    ls = ev.to_flat(res.log_strategy)
    assert ev.residual(ls, tau) <= DIRECT_CHECK_TOL
    gap = float(np.max(np.abs(np.exp(ls) - np.exp(ls_star))))
    record_property("direct_gap", gap)
    print(f"direct check {name} tau={tau}: sweeps {res.iterations}, gap {gap:.3e}")
    assert gap <= WRONG_ROW_DISTANCE, gap


class _CounterfactualVectorSolver(VectorQreSolver):
    """The vector reference with its conditioning step removed: the value of a
    row is the absolute weight sum (prior / Z x chance x opponent reach), the
    evaluator's ``counterfactual_values`` map."""

    def _row_value(self, n, w, u, safe, shift):  # type: ignore[no-untyped-def]
        t = self.tree
        z_total = float(np.sum(t.prior))
        scale = np.exp(shift + t.nodes[n].log_chance) / z_total
        return np.sum(w * u, axis=1) * scale


def test_o3_unnormalised_values_miss_the_oracle() -> None:
    name, tau = "A", 0.05
    spot = TINY_RIVERS[name]
    game = ZeroSumHoldemGame(spot)
    ev = AqreEvaluator(game, pot_bb)
    star = solve_aqre(ev, tau)
    cf = solve_aqre(ev, tau, value_map=ev.counterfactual_values)
    p_star, p_cf = np.exp(star.log_sigma), np.exp(cf.log_sigma)
    slot = int(np.argmax(np.abs(p_cf - p_star)))
    predicted = float(abs(p_cf[slot] - p_star[slot]))
    assert predicted > 1e-3, f"O3 cannot resolve: predicted miss {predicted:.2e}"
    s = _CounterfactualVectorSolver(spot, QreParams(tau=tau, tol=gates.V3_ENGINE_TOL))
    res = s.solve()
    assert res.converged  # converged under its own (wrong) map
    # The vector tier's q is in the game frame; centring does not move sigma.
    ls = ev.to_flat(res.log_strategy)
    miss = float(abs(np.exp(ls)[slot] - p_star[slot]))
    assert miss >= gates.O3_MISS_FRACTION * predicted, (miss, predicted)
