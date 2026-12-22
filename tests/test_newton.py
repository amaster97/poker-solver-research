"""Check Jacobian-vector products, linear solves and continuation.

Compare public-tree values against an explicit game walk, the complex
step against a dense Jacobian, and paths against stored solutions.
Analytic fold examples exercise the continuation safeguards.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from poker_solver.newton import (
    BudgetExceeded,
    NewtonSettings,
    ScalarSystem,
    TraceSettings,
    VectorSystem,
    gmres,
    newton,
    predict,
    tangent,
    trace,
)
from poker_solver.oracle import AqreEvaluator, default_pot_fn
from poker_solver.ranges import ZeroSumHoldemGame, pot_bb
from poker_solver.spots import TINY_RIVERS, data_name
from poker_solver.vector import VectorQreSolver

from poker_solver.games import KuhnPoker, LeducPoker
from poker_solver.qre import LogitAqreSolver, QreParams
from tests import thresholds as gates
from tests.continuation_cases import (
    FOLD_LAM,
    FOLD_TARGET_LAM,
    NEAR_MISS_C,
    TINY_TURN,
    FoldSystem,
    near_miss_answer,
)

RIVER_DATA = Path(__file__).parent / "data" / "river"
LEDUC_DATA = Path(__file__).parent / "data" / "leduc"

#: Independent-walk identity bar (two codes, same formulas, same order).
WALK_TOL = 1e-12
#: Product vs the oracle's dense Jacobian: both are complex-step derivatives
#: (exact to f64 rounding) of two independent walks; relative to max |J v|.
JVP_REL_TOL = 1e-9
#: GMRES at rtol 1e-13 vs a dense LU solve of the same system, relative.
STEP_REL_TOL = 1e-8


# ---- helpers ---------------------------------------------------------------------------
def _vector_perm(system: VectorSystem, ev: AqreEvaluator) -> np.ndarray:
    """perm[j] = the oracle slot of the system's slot j (rows matched by key)."""
    perm = np.full(system.n, -1)
    t = system.tree
    for n, off, (_h, a) in system.layout:
        for i, key in enumerate(t.keys[n]):
            if key is None or system.hold[off + i * a]:
                continue
            r = ev.rows[ev.row_index[key]]
            assert r.n_actions == a
            perm[off + i * a : off + (i + 1) * a] = r.offset + np.arange(a)
    return perm


def _scalar_perm(system: ScalarSystem, ev: AqreEvaluator) -> np.ndarray:
    t = system.tree
    perm = np.full(system.n, -1)
    for key, r in t.row_of.items():
        row = ev.rows[ev.row_index[key]]
        off, na = int(t.row_offset[r]), int(t.row_nact[r])
        assert row.n_actions == na
        perm[off : off + na] = row.offset + np.arange(na)
    return perm


def _kuhn() -> tuple[ScalarSystem, AqreEvaluator]:
    g = KuhnPoker()
    return ScalarSystem(g), AqreEvaluator(g, default_pot_fn(g))


def _leduc() -> tuple[ScalarSystem, AqreEvaluator]:
    g = LeducPoker()
    return ScalarSystem(g), AqreEvaluator(g, default_pot_fn(g))


def _river(name: str) -> tuple[VectorSystem, AqreEvaluator]:
    spot = TINY_RIVERS[name]
    return VectorSystem(spot), AqreEvaluator(ZeroSumHoldemGame(spot), pot_bb)


def _systems() -> list[tuple[str, object, AqreEvaluator, np.ndarray]]:
    out = []
    for name, (sys_, ev) in (("kuhn", _kuhn()), ("leduc", _leduc())):
        out.append((name, sys_, ev, _scalar_perm(sys_, ev)))
    for name in sorted(TINY_RIVERS):
        sys_, ev = _river(name)
        out.append((f"river_{name}", sys_, ev, _vector_perm(sys_, ev)))
    return out


SYSTEMS = _systems()
SYSTEM_IDS = [s[0] for s in SYSTEMS]


def _random_z(n: int, seed: int, scale: float = 2.0) -> np.ndarray:
    return np.random.default_rng(seed).normal(scale=scale, size=n)


#: Sweep-equivalent caps of the trace-based tests: about 4x each case's
#: unmutated count (printed by the tests; measured 2026-11-28). They are
#: runtime guards that turn a slowed-down mutation into an ASSERTION failure
#: instead of a pytest timeout, not correctness bars.
TRACE_CAPS = {
    ("river", "A", 0.05): 400,
    ("river", "A", 0.01): 500,
    ("river", "A", 0.0025): 650,
    ("river", "B", 0.05): 550,
    ("river", "B", 0.01): 750,
    ("river", "B", 0.0025): 1100,
    ("river", "C", 0.05): 450,
    ("river", "C", 0.01): 700,
    ("river", "C", 0.0025): 950,
    ("leduc", 0.05): 1300,
    ("leduc", 0.01): 5200,
    ("leduc", 0.0025): 15000,
}


def _capped_trace(system, lam: float, cap: int, **kw):  # type: ignore[no-untyped-def]
    """``trace`` under a counted cap; exceeding it is an assertion failure."""
    system.budget = system.real_walks + system.complex_walks + cap
    try:
        res = trace(system, lam, **kw)
    except BudgetExceeded as e:
        raise AssertionError(f"sweep cap {cap} exceeded: {e}") from None
    finally:
        system.budget = None
    print(
        f"trace to lam={lam:g}: sweep-eq {system.real_walks + system.complex_walks} (cap {cap})"
    )
    return res


# ---- GMRES ------------------------------------------------------------------------------
@pytest.mark.parametrize("restart", [200, 7])
def test_gmres_solves_a_nonsymmetric_system(restart: int) -> None:
    rng = np.random.default_rng(0)
    n = 60
    a = np.eye(n) + 0.5 * rng.normal(size=(n, n)) / np.sqrt(n)
    b = rng.normal(size=n)
    x, info = gmres(lambda v: a @ v, b, rtol=1e-13, max_products=2000, restart=restart)
    assert info.converged
    ref = np.linalg.solve(a, b)
    assert np.max(np.abs(x - ref)) <= 1e-10 * np.max(np.abs(ref))


# ---- walks against the references they copy ----------------------------------------
@pytest.mark.parametrize("name", sorted(TINY_RIVERS))
def test_vector_walk_equals_the_reference_walk(name: str) -> None:
    system, _ = _river(name)
    z = _random_z(system.n, 1)
    solver = VectorQreSolver(TINY_RIVERS[name], QreParams(tau=0.01))
    for n, arr in system.unflatten(z).items():
        solver.z[n] = arr.copy()
    ls = solver.log_sigma()
    ref = {}
    for p in (0, 1):
        ref.update(solver._player_q(p, ls)[0])
    gap = np.max(np.abs(system.q(z) - np.where(system.hold, 0.0, system.flatten(ref))))
    assert gap <= WALK_TOL


@pytest.mark.parametrize("game", ["kuhn", "leduc"])
def test_scalar_walk_equals_qre_py(game: str) -> None:
    system = _kuhn()[0] if game == "kuhn" else _leduc()[0]
    z = _random_z(system.n, 2)
    solver = LogitAqreSolver(system.game, QreParams(tau=0.01))
    solver.z = z.copy()
    ls = solver.log_sigma()
    ref = np.zeros(system.n)
    for p in (0, 1):
        slots, _, q, _ = solver._player_values(p, ls)
        ref[slots] = q
    assert np.max(np.abs(system.q(z) - ref)) <= WALK_TOL


# ---- products against the dense oracle ------------------------------------------------
@pytest.mark.parametrize(("name", "system", "ev", "perm"), SYSTEMS, ids=SYSTEM_IDS)
def test_product_matches_the_oracle_jacobian(name, system, ev, perm) -> None:  # type: ignore[no-untyped-def]
    lam = 1.0 / 0.01
    z = _random_z(system.n, 3)
    live = perm >= 0
    assert np.allclose(system.s[live], ev.slot_scale[perm[live]])
    z_or = np.zeros(ev.n_params)
    z_or[perm[live]] = z[live]
    dq = ev.jacobian_values(z_or, lambda x: ev.evaluate(x)[0])
    jac = np.eye(ev.n_params) - lam * dq / ev.slot_scale[:, None]
    for seed in (4, 5):
        v = _random_z(system.n, seed, 1.0)
        v[~live] = 0.0
        mine = system.jvp(z, v, lam)
        v_or = np.zeros(ev.n_params)
        v_or[perm[live]] = v[live]
        ref = (jac @ v_or)[perm[live]]
        rel = np.max(np.abs(mine[live] - ref)) / np.max(np.abs(ref))
        assert rel <= JVP_REL_TOL, (name, rel)


@pytest.mark.parametrize(("name", "system", "ev", "perm"), SYSTEMS, ids=SYSTEM_IDS)
def test_newton_step_matches_the_dense_solve(name, system, ev, perm) -> None:  # type: ignore[no-untyped-def]
    """One GMRES-Newton step (rtol 1e-13) = J_oracle^-1 (-F) by dense LU."""
    lam = 1.0 / 0.05
    z = _random_z(system.n, 6, 0.5)
    live = perm >= 0
    f = system.residual(z, lam)
    d, info = gmres(lambda v: system.jvp(z, v, lam), -f, rtol=1e-13, max_products=5000)
    assert info.converged
    z_or = np.zeros(ev.n_params)
    z_or[perm[live]] = z[live]
    dq = ev.jacobian_values(z_or, lambda x: ev.evaluate(x)[0])
    jac = np.eye(ev.n_params) - lam * dq / ev.slot_scale[:, None]
    f_or = np.zeros(ev.n_params)
    f_or[perm[live]] = f[live]
    ref = np.linalg.solve(jac, -f_or)[perm[live]]
    rel = np.max(np.abs(d[live] - ref)) / np.max(np.abs(ref))
    assert rel <= STEP_REL_TOL, (name, rel)
    # Held slots: F = z there, J = I, so the step is exactly -z.
    assert np.max(np.abs(d[~live] + z[~live]), initial=0.0) <= 1e-12


def test_newton_converges_quadratically_at_fixed_noise() -> None:
    system, _ = _river("B")
    res = newton(system, np.zeros(system.n), 1.0 / 0.05, NewtonSettings(ftol=1e-12))
    assert res.converged
    assert res.iterations <= 12


# ---- path following against stored oracle answers -------------------------------------
def _grade(
    ev: AqreEvaluator,
    ls_mine: np.ndarray,
    ls_star: np.ndarray,
    tau: float,
    kappa: float | None,
) -> tuple[float, float]:
    """(raw probability gap, V3 bar) for one answer; V3's O1 form, or the
    wrong-row distance where O1 is non-informative / kappa is absent."""
    r = ev.residual(ls_mine, tau)
    gap = float(np.max(np.abs(np.exp(ls_mine) - np.exp(ls_star))))
    if kappa is None or gates.o1_bound(kappa, gates.V3_ENGINE_TOL) >= 1.0:
        return gap, 0.005
    return gap, gates.o1_bound(kappa, max(r, 1e-16))


RIVER_CASES = [(n, t) for n in sorted(TINY_RIVERS) for t in gates.V3_TAUS]


@pytest.mark.parametrize(("name", "tau"), RIVER_CASES)
def test_trace_reproduces_the_stored_tiny_river_answer(name: str, tau: float) -> None:
    system, ev = _river(name)
    perm = _vector_perm(system, ev)
    live = perm >= 0
    payload = json.loads((RIVER_DATA / data_name(name, tau)).read_text())
    res = _capped_trace(system, 1.0 / tau, TRACE_CAPS[("river", name, tau)])
    assert res.reached, res.reason
    cert = system.certificate(res.z, tau)  # the reference's own certificate
    assert cert.worst_residual <= gates.V3_ORACLE_SELF_CERT_TOL
    ls_star = ev.to_flat(payload["log_strategy"])
    z_or = np.zeros(ev.n_params)
    z_or[perm[live]] = res.z[live]
    gap, bar = _grade(ev, ev.log_softmax(z_or), ls_star, tau, payload["kappa_prob_inf"])
    print(
        f"river {name} tau={tau}: points {len(res.points)}, sweep-eq "
        f"{system.sweep_equivalents}, gap {gap:.2e} (bar {bar:.2e})"
    )
    assert gap <= bar


LEDUC_TAUS = (0.05, 0.01, 0.0025)


@pytest.mark.parametrize("tau", LEDUC_TAUS)
def test_trace_reproduces_the_stored_leduc_answer(tau: float) -> None:
    system, ev = _leduc()
    perm = _scalar_perm(system, ev)
    payload = json.loads((LEDUC_DATA / f"leduc_aqre_pot_tau{tau:g}.json").read_text())
    res = _capped_trace(system, 1.0 / tau, TRACE_CAPS[("leduc", tau)])
    assert res.reached, res.reason
    cert = system.certificate(res.z, tau)  # qre.py's own certificate
    assert cert.worst_residual <= gates.V3_ORACLE_SELF_CERT_TOL
    z_or = np.zeros(ev.n_params)
    z_or[perm] = res.z
    gap, bar = _grade(
        ev,
        ev.log_softmax(z_or),
        ev.to_flat(payload["log_strategy"]),
        tau,
        payload["kappa_prob_inf"],
    )
    print(
        f"leduc tau={tau}: points {len(res.points)}, sweep-eq {system.sweep_equivalents}, "
        f"gap {gap:.2e} (bar {bar:.2e})"
    )
    assert gap <= bar


def test_secant_predictor_reaches_the_same_answer() -> None:
    system, ev = _river("C")
    a = _capped_trace(system, 100.0, 1200)
    b = _capped_trace(system, 100.0, 1200, st=TraceSettings(predictor="secant"))
    assert a.reached and b.reached
    gap = max(
        float(
            np.max(
                np.abs(
                    np.exp(x - np.log(np.sum(np.exp(x), axis=1, keepdims=True)))
                    - np.exp(y - np.log(np.sum(np.exp(y), axis=1, keepdims=True)))
                )
            )
        )
        for x, y in zip(system.unflatten(a.z).values(), system.unflatten(b.z).values())
    )
    assert gap <= 1e-9


def test_newton_answer_is_a_rest_point_of_plain_mmd() -> None:
    """Same fixed point: one plain sweep from the Newton answer moves no probability."""
    spot = TINY_RIVERS["A"]
    system = VectorSystem(spot)
    res = _capped_trace(system, 100.0, 500)
    assert res.reached
    solver = VectorQreSolver(spot, QreParams(tau=0.01))
    for n, arr in system.unflatten(res.z).items():
        solver.z[n] = arr.copy()
    before = solver.strategy()
    solver.set_tau(0.01)
    solver.iterate()
    after = solver.strategy()
    move = max(max(abs(x - y) for x, y in zip(before[k], after[k])) for k in before)
    assert move <= 1e-9


# ---- CHECK r1 S1: tests of the STEP, the PREDICTOR and the HELD rows -----------------
# Thresholds (derived): a Newton step whose direction has relative error eps
# contracts ||F|| by about eps; an exact step from a perturbation of size d
# contracts it by O(d). From d = 1e-5 the bar 1e-3 therefore passes an exact
# step with a curvature constant up to ~100 and fails any step that is wrong
# by more than ~0.1% (a 10% wrong Jacobian, a step scaled 0.8 / 1.3 / 0.5).
# The predictor bar is 1.0 = the error of "no predictor" (z itself); a
# reversed tangent errs by about 2 over a small step.
#: Caps for ``_answer`` (about 4x the unmutated counts; same role as TRACE_CAPS):
#: lam 20 = river B and turn at 5%, lam 100 = Leduc at 1%.
ANSWER_CAPS = {20.0: 800, 100.0: 5200}
QUADRATIC_PERTURBATION = 1e-5
QUADRATIC_RATIO_BAR = 1e-3
PREDICTOR_RATIO_BAR = 1.0


def _turn() -> VectorSystem:
    return VectorSystem(TINY_TURN)


def _answer(system, lam: float) -> np.ndarray:  # type: ignore[no-untyped-def]
    """A tight answer at lam, traced from uniform play (Leduc at 1% needs the path)."""
    st = TraceSettings(final=NewtonSettings(ftol=1e-12, max_newton=40))
    res = _capped_trace(system, lam, ANSWER_CAPS[round(lam, 6)], st=st)
    assert res.reached, res.reason
    return res.z


def _step_cases() -> list[tuple[str, object, float]]:
    return [
        ("river_B", _river("B")[0], 0.05),
        ("leduc", _leduc()[0], 0.01),
        ("turn", _turn(), 0.05),
    ]


@pytest.mark.parametrize("case", range(3), ids=["river_B", "leduc", "turn"])
def test_one_newton_step_contracts_quadratically(case: int) -> None:
    name, system, tau = _step_cases()[case]
    lam = 1.0 / tau
    z_star = _answer(system, lam)
    u = _random_z(system.n, 11, 1.0)
    u[system.hold] = 0.0
    u /= np.max(np.abs(u))
    z0 = z_star + QUADRATIC_PERTURBATION * u
    f0 = float(np.linalg.norm(system.residual(z0, lam)))
    one = newton(
        system,
        z0,
        lam,
        NewtonSettings(
            ftol=0.0, max_newton=1, eta0=1e-12, eta_max=1e-12, gmres_max_products=5000
        ),
    )
    ratio = one.f_norm / f0
    print(f"{name}: one-step contraction {ratio:.2e}")
    assert ratio <= QUADRATIC_RATIO_BAR, (name, ratio)


@pytest.mark.parametrize("case", range(3), ids=["river_B", "leduc", "turn"])
def test_tangent_predictor_beats_no_predictor(case: int) -> None:
    name, system, tau = _step_cases()[case]
    lam = 1.0 / tau
    lam2 = lam * 1.01
    tight = NewtonSettings(ftol=1e-12, max_newton=40)
    a = newton(system, _answer(system, lam), lam, tight)
    b = newton(system, a.z, lam2, tight)
    assert a.converged and b.converged
    zdot, _ = tangent(system, a.z, lam, a.f, TraceSettings())
    z_pred = predict(a.z, zdot, lam, lam2)
    err_pred = float(np.max(np.abs(z_pred - b.z)))
    err_none = float(np.max(np.abs(a.z - b.z)))
    print(f"{name}: predictor error / no-predictor error = {err_pred / err_none:.3f}")
    assert err_pred <= PREDICTOR_RATIO_BAR * err_none, (name, err_pred, err_none)


def test_turn_fixture_has_held_rows_and_chance_nodes() -> None:
    system = _turn()
    t = system.tree
    assert sum(1 for nd in t.nodes if nd.kind == 1) >= 1  # chance
    dead = zero = 0
    _, zm = system._walk(np.zeros(system.n))
    for n, _o, _shape in system.layout:
        alive = t.nodes[n].alive[t.nodes[n].player]
        dead += int(np.sum(~alive))
        zero += int(np.sum(alive & zm[n]))
    assert dead > 0 and zero > 0, (dead, zero)


def test_turn_walk_equals_the_reference_walk() -> None:
    system = _turn()
    z = _random_z(system.n, 12)
    solver = VectorQreSolver(TINY_TURN, QreParams(tau=0.01))
    for n, arr in system.unflatten(z).items():
        solver.z[n] = arr.copy()
    ls = solver.log_sigma()
    ref = {}
    for p in (0, 1):
        ref.update(solver._player_q(p, ls)[0])
    gap = np.max(np.abs(system.q(z) - np.where(system.hold, 0.0, system.flatten(ref))))
    assert gap <= WALK_TOL


def _turn_oracle() -> tuple[VectorSystem, AqreEvaluator, np.ndarray, float]:
    system = _turn()
    game = ZeroSumHoldemGame(TINY_TURN)
    ev = AqreEvaluator(game, pot_bb)
    return system, ev, _vector_perm(system, ev), game.offset


def test_turn_q_matches_the_oracle_evaluator() -> None:
    """Independent tree and walk (the oracle shares nothing with the module)."""
    system, ev, perm, offset = _turn_oracle()
    live = perm >= 0
    assert int(live.sum()) == ev.n_params
    z = _random_z(system.n, 13)
    z_or = np.zeros(ev.n_params)
    z_or[perm[live]] = z[live]
    q_or, _, _ = ev.evaluate(ev.log_softmax(z_or))
    gap = np.max(np.abs(system.q(z)[live] - (q_or[perm[live]] + offset)))
    assert gap <= WALK_TOL * 100, gap  # sums over 44 rivers: 1e-10 (two codes)


def test_turn_product_matches_the_oracle_directional_derivative() -> None:
    system, ev, perm, _ = _turn_oracle()
    live = perm >= 0
    lam = 1.0 / 0.01
    z = _random_z(system.n, 14)
    v = _random_z(system.n, 15, 1.0)
    v[~live] = 0.0
    z_or = np.zeros(ev.n_params)
    z_or[perm[live]] = z[live]
    v_or = np.zeros(ev.n_params)
    v_or[perm[live]] = v[live]
    h = 1e-30
    dq = ev.evaluate(ev.log_softmax(z_or + 1j * h * v_or))[0].imag / h
    ref = (v_or - lam * dq / ev.slot_scale)[perm[live]]
    mine = system.jvp(z, v, lam)[live]
    rel = np.max(np.abs(mine - ref)) / np.max(np.abs(ref))
    assert rel <= JVP_REL_TOL, rel


def test_held_slots_get_exactly_zero_from_the_unmasked_walk() -> None:
    """The hold mask in ``VectorSystem.q`` is redundant by construction: the
    walk itself returns q = 0 exactly on dead hands (beliefs -inf through the
    alive mask) and zero-mass rows (w = 0, safe total 1), for real AND complex
    z, with arbitrary logits on the held slots."""
    system = _turn()
    assert system.hold.any()
    z = _random_z(system.n, 16, 5.0)
    for zz in (z, z + 1j * 1e-30 * _random_z(system.n, 17, 1.0)):
        raw = system.flatten(system._walk(zz)[0])
        assert np.all(raw[system.hold] == 0.0)


def test_turn_trace_certifies_and_rests_under_plain_mmd() -> None:
    system = _turn()
    res = _capped_trace(system, 100.0, 800)
    assert res.reached
    cert = system.certificate(res.z, 0.01)
    assert cert.worst_residual <= gates.V3_ORACLE_SELF_CERT_TOL
    assert cert.rows_excluded > 0
    solver = VectorQreSolver(TINY_TURN, QreParams(tau=0.01))
    for n, arr in system.unflatten(res.z).items():
        solver.z[n] = arr.copy()
    before = solver.strategy()
    solver.set_tau(0.01)
    solver.iterate()
    after = solver.strategy()
    move = max(max(abs(x - y) for x, y in zip(before[k], after[k])) for k in before)
    assert move <= 1e-9


# ---- CHECK r1 B1: the fold monitor ---------------------------------------------------
def _dense_min_real_part(system, z: np.ndarray, lam: float) -> float:  # type: ignore[no-untyped-def]
    """Smallest real part over the eigenvalues of dF/dz (live slots) by n products:
    the quantity the monitor reads (truth for small systems)."""
    n = system.n
    jac = np.empty((n, n))
    e = np.zeros(n)
    for j in range(n):
        e[j] = 1.0
        jac[:, j] = system.jvp(z, e, lam)
        e[j] = 0.0
    live = ~system.hold
    return float(np.linalg.eigvals(jac[np.ix_(live, live)]).real.min())


#: Monitored points allowed in the dense-truth tests (unmutated: 11 on Leduc,
#: 9 on river B); a slowed mutation fails on this assertion, not a timeout.
MAX_DENSE_POINTS = 25


def test_fold_control_uncapped_trace_jumps_the_fold() -> None:
    system = FoldSystem()
    res = _capped_trace(system, FOLD_TARGET_LAM, 2000)
    assert res.reached
    assert res.z[0] > 3.0  # ended on the far branch
    big = [
        p
        for p in res.points
        if p["accepted"] and p["jump"] > 0.05 and p["lam"] > FOLD_LAM
    ]
    assert big, "the uncapped trace was expected to jump the fold"


def test_fold_control_monitor_alarms_before_the_fold_and_the_recap_stalls() -> None:
    system = FoldSystem()
    res = _capped_trace(system, FOLD_TARGET_LAM, 4000, st=TraceSettings(monitor="act"))
    assert res.alarms, "no alarm"
    assert res.alarms[0]["lam"] < FOLD_LAM, res.alarms[0]
    assert not res.reached and res.reason.startswith("stalled")
    # Intermediate points are solved to ||F||inf <= 1e-2, which admits pseudo-points
    # a little past the fold (about ftol / q0 ~ 0.04 in lam): the bar is 2% past it.
    assert 0.9 * FOLD_LAM <= res.lam <= 1.02 * FOLD_LAM, res.lam
    assert res.z[0] < 2.0  # still on the near branch


def test_fold_control_monitor_tracks_the_known_eigenvalue() -> None:
    """60 unknowns, so the monitor's Krylov space (k3 <= 30) is smaller than n."""
    system = FoldSystem(60)
    seen: list[tuple[float, float]] = []

    def on_mon(mon, z):  # type: ignore[no-untyped-def]
        assert mon["k3"] < system.n
        seen.append((mon["mu3"], min(FoldSystem.j00(float(z[0]), mon["lam"]), 1.0)))

    _capped_trace(
        system,
        FOLD_TARGET_LAM,
        4000,
        st=TraceSettings(monitor="record"),
        on_monitor=on_mon,
    )
    assert len(seen) >= 5
    assert min(t for _, t in seen) < 0.1  # the trace passes close to the fold
    for est, true in seen:
        # an eigenvalue separated below the unit cluster is captured to rounding;
        # the cluster at 1 itself (59-fold) only to the agreement tolerance
        bar = 1e-6 if true <= 0.5 else TraceSettings().monitor_agree_tol
        assert abs(est - true) <= bar, (est, true)


@pytest.mark.parametrize("which", ["river_B", "leduc"])
def test_monitor_record_mode_leaves_the_path_unchanged(which: str) -> None:
    def make():  # type: ignore[no-untyped-def]
        return _river("B")[0] if which == "river_B" else _leduc()[0]

    lam = 100.0
    a = _capped_trace(make(), lam, 6000)
    b = _capped_trace(make(), lam, 9000, st=TraceSettings(monitor="record"))
    assert b.monitor and not b.alarms
    keys = [k for k in a.points[0] if k not in ("sweep_eq", "sweep_eq_total", "wall_s")]
    assert len(a.points) == len(b.points)
    for p, q in zip(a.points, b.points):
        assert all(p[k] == q[k] for k in keys), (p, q)
    assert np.array_equal(a.z, b.z)


@pytest.mark.parametrize("which", ["river_B", "leduc"])
def test_monitor_never_reads_far_below_the_dense_truth(which: str) -> None:
    """No false alarm from a spurious low reading: estimate >= truth - agree_tol.

    NOTE (measured 2026-11-28): the converse does NOT hold far from a fold. On
    Leduc at tau 6.9% both readings (k2 = 38, k3 = 57) say ~1.02 while the
    truth is 0.80: an eigenvalue inside the cluster near 1 needs ~160 Krylov
    vectors of 672. The monitor is validated for SMALL eigenvalues on the real
    tree against dense truth, not by this test."""
    system = _river("B")[0] if which == "river_B" else _leduc()[0]
    truth = _river("B")[0] if which == "river_B" else _leduc()[0]
    rows: list[tuple[float, float]] = []

    def on_mon(mon, z):  # type: ignore[no-untyped-def]
        assert len(rows) < MAX_DENSE_POINTS, "too many monitored points"
        rows.append((mon["mu3"], _dense_min_real_part(truth, z, mon["lam"])))

    _capped_trace(
        system, 100.0, 9000, st=TraceSettings(monitor="record"), on_monitor=on_mon
    )
    assert rows
    for est, true in rows:
        assert est >= true - TraceSettings().monitor_agree_tol, (est, true)


# ---- rank 1 safeguard: prediction-relative acceptance ----
RANK1 = TraceSettings(acceptance="prediction")


def test_rank1_v0a_stalls_at_the_fold_and_never_reaches_the_far_branch() -> None:
    system = FoldSystem()
    res = _capped_trace(system, FOLD_TARGET_LAM, 4000, st=RANK1)
    assert not res.reached
    assert res.reason.startswith("no step passes near tau"), res.reason
    assert 0.9 * FOLD_LAM <= res.lam <= 1.02 * FOLD_LAM, res.lam
    assert res.z[0] < 2.0  # near branch
    assert "stall_label" in res.stamp


def test_rank1_v0b_near_miss_reaches_the_analytic_answer() -> None:
    system = FoldSystem(c=NEAR_MISS_C)
    res = _capped_trace(system, FOLD_TARGET_LAM, 4000, st=RANK1)
    assert res.reached, res.reason
    want = near_miss_answer(FOLD_TARGET_LAM, system.n)
    gap = FoldSystem.sigma_jump(res.z, want)
    assert gap <= 1e-8, gap


def test_rank1_reproduces_the_stored_tiny_river_answer() -> None:
    name, tau = "B", 0.01
    system, ev = _river(name)
    perm = _vector_perm(system, ev)
    live = perm >= 0
    payload = json.loads((RIVER_DATA / data_name(name, tau)).read_text())
    res = _capped_trace(system, 1.0 / tau, 3000, st=RANK1)
    assert res.reached, res.reason
    assert (
        system.certificate(res.z, tau).worst_residual <= gates.V3_ORACLE_SELF_CERT_TOL
    )
    z_or = np.zeros(ev.n_params)
    z_or[perm[live]] = res.z[live]
    gap, bar = _grade(
        ev,
        ev.log_softmax(z_or),
        ev.to_flat(payload["log_strategy"]),
        tau,
        payload["kappa_prob_inf"],
    )
    assert gap <= bar, (gap, bar)
    s = res.stamp
    assert (
        s["acceptance"] == "prediction"
        and s["max"]["C"] <= 0.05
        and s["max"]["D"] <= 0.05
    )
