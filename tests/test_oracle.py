"""Check the evaluator on matrix games, Kuhn and Leduc."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from poker_solver.oracle import (
    AqreEvaluator,
    _jacobian_sign,
    default_pot_fn,
    solve_aqre,
)

from poker_solver.games import KuhnPoker, LeducPoker
from tests import thresholds as gates

DATA = Path(__file__).parent / "data" / "leduc"

# SHA-256 of the stored Leduc answers.
STORED_SHA256 = {
    0.05: "715e9c01aa4d23c7c03b0758217117ddd36c71c5f251d612a44ab38ee5ec093e",
    0.01: "79696e6f165796ff94b4a6481504cbd92a21fdbcdda401f3da2fe71d809cee9e",
    0.0025: "bc47aa13b57d2dcf346bc44510d8116129c701200f3d11a4d5b8d55bc5d577fc",
    0.001: "df884bff448366a0bf2109b8ff5bd8194386ae487835194bcf4731e36a97605c",
}


def _unit(_state: object) -> float:
    return 1.0


def test_continuation_requires_a_valid_determinant() -> None:
    assert _jacobian_sign(np.eye(2)) == 1
    assert _jacobian_sign(np.eye(2)[::-1]) == -1
    with pytest.raises(np.linalg.LinAlgError, match="determinant"):
        _jacobian_sign(np.ones((2, 2)))
    with pytest.raises(np.linalg.LinAlgError, match="nonfinite"):
        _jacobian_sign(np.diag([1.0, np.nan]))


def _p(ev: AqreEvaluator, log_sigma: np.ndarray, key: str, action: int) -> float:
    return float(np.exp(log_sigma[ev.rows[ev.row_index[key]].offset + action]))


# --- a 2x2 zero-sum matrix game through the Game protocol --------------------
@dataclass(frozen=True)
class _MatrixState:
    history: tuple[int, ...]


class MatrixGame:
    """Player 0 picks a row, player 1 a column without seeing it."""

    num_players = 2

    def __init__(self, a: list[list[float]]) -> None:
        self.a = a

    def initial_state(self) -> _MatrixState:
        return _MatrixState(())

    def is_terminal(self, s: _MatrixState) -> bool:
        return len(s.history) == 2

    def utility(self, s: _MatrixState) -> tuple[float, float]:
        u = float(self.a[s.history[0]][s.history[1]])
        return (u, -u)

    def current_player(self, s: _MatrixState) -> int:
        return len(s.history)

    def chance_outcomes(self, s: _MatrixState) -> list[tuple[int, float]]:
        return []

    def legal_actions(self, s: _MatrixState) -> list[int]:
        return [0, 1]

    def apply(self, s: _MatrixState, a: int) -> _MatrixState:
        return _MatrixState(s.history + (a,))

    def infoset_key(self, s: _MatrixState, player: int) -> str:
        return "row" if player == 0 else "col"


def _sig(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def test_matrix_game_matches_bisection() -> None:
    a = [[2.0, -1.0], [-1.0, 1.0]]
    t = 0.3
    ev = AqreEvaluator(MatrixGame(a), _unit)
    sol = solve_aqre(ev, t)

    def q_of(p: float) -> float:  # player 1's logit response to row-1 prob p
        d1 = -((1 - p) * a[0][1] + p * a[1][1]) + ((1 - p) * a[0][0] + p * a[1][0])
        return _sig(d1 / t)

    def h(p: float) -> float:
        q = q_of(p)
        d0 = ((1 - q) * a[1][0] + q * a[1][1]) - ((1 - q) * a[0][0] + q * a[0][1])
        return p - _sig(d0 / t)

    lo, hi = 0.0, 1.0
    assert h(lo) < 0 < h(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if h(mid) < 0 else (lo, mid)
    p_star = 0.5 * (lo + hi)
    assert abs(_p(ev, sol.log_sigma, "row", 1) - p_star) <= 1e-12
    assert abs(_p(ev, sol.log_sigma, "col", 1) - q_of(p_star)) <= 1e-12
    assert sol.residual <= gates.SELF_CERT_TOL


def test_infinite_noise_is_uniform() -> None:
    g = KuhnPoker()
    ev = AqreEvaluator(g, default_pot_fn(g))
    sol = solve_aqre(ev, 1e6)
    assert float(np.max(np.abs(np.exp(sol.log_sigma) - 0.5))) <= 1e-6


@pytest.mark.parametrize("tau", [0.05, 0.01])
def test_kuhn_closed_form_rows_and_self_certificate(tau: float) -> None:
    """Jack facing a bet: call - fold = -1 always; King: +3. Pot there = 3."""
    g = KuhnPoker()
    ev = AqreEvaluator(g, default_pot_fn(g))
    sol = solve_aqre(ev, tau)
    t = tau * 3.0
    assert sol.det_sign_changes == 0
    assert sol.residual <= gates.SELF_CERT_TOL
    for key, gap in (("11|pb", -1.0), ("11|b", -1.0), ("13|pb", 3.0), ("13|b", 3.0)):
        assert _p(ev, sol.log_sigma, key, 1) == pytest.approx(
            _sig(gap / t), rel=1e-9, abs=1e-15
        )


def _perturbation_ratio(
    ev: AqreEvaluator, ls_star: np.ndarray, tau: float, seed: int
) -> float:
    """|e| / (kappa * r(sigma* + e)) for a random on-simplex perturbation of size ~1e-7."""
    rng = np.random.default_rng(seed)
    kappa = ev.kappa(ls_star, tau)
    d = rng.standard_normal(ev.n_params)
    probe = np.exp(ev.log_softmax(ls_star + 1e-3 * d)) - np.exp(ls_star)
    scale = gates.O1_INSTRUMENT_PERTURBATION / float(np.max(np.abs(probe))) * 1e-3
    ls = ev.log_softmax(ls_star + scale * d)
    e = float(np.max(np.abs(np.exp(ls) - np.exp(ls_star))))
    assert 1e-8 < e < 1e-6
    return e / (kappa * ev.residual(ls, tau))


def test_o1_bound_form_on_kuhn_perturbations() -> None:
    g = KuhnPoker()
    ev = AqreEvaluator(g, default_pot_fn(g))
    sol = solve_aqre(ev, 0.01)
    for seed in range(5):
        assert (
            _perturbation_ratio(ev, sol.log_sigma, 0.01, seed)
            <= gates.O1_INSTRUMENT_SLACK
        )


def test_o3_predicted_miss_is_resolvable() -> None:
    """The un-normalised map's answer must sit far from the AQRE at the O3 row."""
    g = KuhnPoker()
    ev = AqreEvaluator(g, _unit)
    t = gates.O3_TEMPERATURE
    good = solve_aqre(ev, t)
    cf = solve_aqre(ev, t, value_map=ev.counterfactual_values)
    assert cf.residual <= gates.SELF_CERT_TOL  # residual against its own map
    miss = abs(
        _p(ev, cf.log_sigma, gates.O3_ROW, gates.O3_ACTION)
        - _p(ev, good.log_sigma, gates.O3_ROW, gates.O3_ACTION)
    )
    kappa = ev.kappa(good.log_sigma, t)
    # Resolvable: half the miss is far above the solver's O1 error at tol 1e-6.
    assert gates.O3_MISS_FRACTION * miss > 100 * gates.o1_bound(
        kappa, gates.O2_TEST_TOL
    )


# --- stored Leduc answers -----------------------------------------------------
def _load(tau: float) -> tuple[AqreEvaluator, np.ndarray, dict]:
    path = DATA / f"leduc_aqre_pot_tau{tau:g}.json"
    raw = path.read_bytes()  # missing file = hard failure, never a skip
    assert hashlib.sha256(raw).hexdigest() == STORED_SHA256[tau], path.name
    payload = json.loads(raw)
    g = LeducPoker()
    ev = AqreEvaluator(g, default_pot_fn(g))
    assert set(payload["log_strategy"]) == {r.key for r in ev.rows}
    return ev, ev.to_flat(payload["log_strategy"]), payload


@pytest.mark.parametrize("tau", [0.05, 0.01, 0.0025, 0.001])
def test_stored_leduc_answer_self_certifies(tau: float) -> None:
    ev, ls, payload = _load(tau)
    assert payload["tau"] == tau and payload["form"] == "pot"
    assert payload["det_sign_changes"] == 0
    assert ev.residual(ls, tau) <= gates.SELF_CERT_TOL


@pytest.mark.parametrize("tau", [0.05, 0.01, 0.0025, 0.001])
def test_stored_leduc_nut_rows_closed_form(tau: float) -> None:
    """Paired with the board, facing the round-2 cap: call - fold = pot, so
    P(fold) = 1 / (1 + e^(1/tau)) in pot form, whatever the history."""
    ev, ls, _ = _load(tau)
    hits = 0
    for r in ev.rows:
        parts = r.key.split("|")
        if len(parts) == 4 and parts[0] == parts[2] and parts[3].count("r") == 2:
            assert r.n_actions == 2
            # log P(fold) = -1/tau - log1p(e^(-1/tau)); compared in log space
            # so the check holds where P(fold) underflows (tau = 0.1%).
            want = -1.0 / tau - np.log1p(np.exp(-1.0 / tau))
            assert float(ls[r.offset]) == pytest.approx(want, rel=1e-8)
            hits += 1
    assert hits > 0


def test_o1_bound_form_on_leduc_perturbations() -> None:
    ev, ls, _ = _load(0.05)
    for seed in range(3):
        assert _perturbation_ratio(ev, ls, 0.05, seed) <= gates.O1_INSTRUMENT_SLACK
