"""Matrix-free Newton–Krylov continuation for agent logit QRE.

The equation
------------
Per row r (one hand at one decision node), with logits z_r and
sigma_r = softmax(z_r), the agent logit QRE is z_r = q_r(sigma) / T_r, with
T_r = tau x s_r (s_r = the pot in BB at the node, or 1).
With lam = 1 / tau the system is

    F(z, lam) = z - lam * q(z) / s = 0,

which is the frozen certificate's own equation and plain MMD's rest point
(z <- (1 - beta) z + beta q / T rests exactly at z = q / T). So every answer
here is graded by the UNCHANGED certificate of the reference
(``VectorQreSolver.certificate`` / ``LogitAqreSolver.certificate``). Rows
with no opponent mass in the true game, and dead hands, hold z = 0 (F = z),
as the reference does. Locks are not supported here.

Pieces
------
* ``VectorSystem``: the hold'em spot of ``vector`` (river, turn,
  depth-limited flop), on that module's tree and payoffs. Its walk is a
  dtype-generic copy of ``VectorQreSolver._player_q`` (max shifts on real
  parts) that returns both players' q in ONE walk; the tests pin it to the
  reference to 1e-12.
* ``ScalarSystem``: any ``Game`` (Kuhn, Leduc) on ``qre._CompiledTree``, the
  same way.
* Jacobian-vector products by the COMPLEX STEP (exact to f64 rounding, no
  finite-difference step to tune): J v = Im F(z + i h v) / h, h = 1e-30.
  See Knoll & Keyes (2004), section 2.3. Tests compare these products
  with the dense Jacobian from a different tree traversal.
* ``gmres``: restarted GMRES, modified Gram-Schmidt + Givens rotations.
* ``newton``: inexact Newton with the Eisenstat-Walker forcing term (choice 2,
  safeguarded) and backtracking on ||F||_2 (Knoll & Keyes §2.3.2, §2.4).
* ``trace``: natural-parameter continuation in log(lam) from near-uniform
  play with a
  tangent or secant predictor, Newton corrector, step adapted to the
  corrector's iteration count; a final tight solve at the target.

Each residual evaluation or Jacobian-vector product counts as one
sweep equivalent for budgeting. A plain sweep walks the tree twice.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from poker_solver.games import Game
from poker_solver.qre import (
    LogitAqreSolver,
    QreCertificate,
    QreParams,
    _CompiledTree,
    pot_scale,
)
from poker_solver.ranges import HoldemSpot
from poker_solver.vector import (
    _CHANCE,
    _DECISION,
    _LEAF,
    _TERMINAL,
    VectorQreSolver,
)

COMPLEX_STEP = 1e-30


# ---- systems -------------------------------------------------------------------------
class BudgetExceeded(RuntimeError):
    """A system's counted sweep-equivalent budget (``_SystemBase.budget``) was reached."""


class _SystemBase:
    """Counters shared by the systems."""

    n: int

    #: Optional hard cap on counted sweep-equivalents (residuals + products):
    #: the next walk past it raises ``BudgetExceeded``. None = no cap.
    budget: int | None = None

    def __init__(self) -> None:
        self.real_walks = 0
        self.complex_walks = 0
        self.certificates = 0
        self.wall_real = 0.0
        self.wall_complex = 0.0

    @property
    def sweep_equivalents(self) -> int:
        return self.real_walks + self.complex_walks + self.certificates

    def _q_over_s(self, z: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def _check_budget(self) -> None:
        if (
            self.budget is not None
            and self.real_walks + self.complex_walks >= self.budget
        ):
            raise BudgetExceeded(f"{self.budget} counted sweep-equivalents reached")

    def residual(self, z: np.ndarray, lam: float) -> np.ndarray:
        self._check_budget()
        t0 = time.perf_counter()
        out = z - lam * self._q_over_s(z)
        self.real_walks += 1
        self.wall_real += time.perf_counter() - t0
        return out

    def jvp(self, z: np.ndarray, v: np.ndarray, lam: float) -> np.ndarray:
        self._check_budget()
        t0 = time.perf_counter()
        zc = z + 1j * COMPLEX_STEP * v
        out = v - lam * self._q_over_s(zc).imag / COMPLEX_STEP
        self.complex_walks += 1
        self.wall_complex += time.perf_counter() - t0
        return out

    def counters(self) -> dict[str, Any]:
        return {
            "real_walks": self.real_walks,
            "complex_walks": self.complex_walks,
            "certificates": self.certificates,
            "sweep_equivalents": self.sweep_equivalents,
            "wall_real_s": self.wall_real,
            "wall_complex_s": self.wall_complex,
        }


def _lse_rows(x: np.ndarray) -> np.ndarray:
    m = np.max(x.real, axis=1, keepdims=True)
    return m + np.log(np.sum(np.exp(x - m), axis=1, keepdims=True))


def _belief_logw(
    solver: VectorQreSolver, n: int, p: int, l0: Any, l1: Any
) -> np.ndarray:
    """The reference's belief weights (log), one module-level call site (mutation tests)."""
    return solver._belief_logw(n, p, l0, l1)


class VectorSystem(_SystemBase):
    """F(z, lam) on a hold'em spot, over the reference's rows (all hands of each node).

    The flat vector stacks ``VectorQreSolver.z[n]`` (hands x actions, row-major)
    over ``tree.decisions``. Dead hands and zero-mass rows are held at 0.
    """

    def __init__(self, spot: HoldemSpot, scale: str = "pot") -> None:
        super().__init__()
        self.solver = VectorQreSolver(spot, QreParams(tau=1.0, scale=scale))
        t = self.tree = self.solver.tree
        self.layout: list[tuple[int, int, tuple[int, int]]] = []
        off = 0
        s_parts = []
        for n in t.decisions:
            shape = self.solver.z[n].shape
            self.layout.append((n, off, shape))
            size = shape[0] * shape[1]
            pot = t.nodes[n].pot_bb if scale == "pot" else 1.0
            s_parts.append(np.full(size, pot))
            off += size
        self.n = off
        self.s = np.concatenate(s_parts)
        # Held rows: dead hands at the node, and zero-mass rows (structural; found once).
        self.hold = np.zeros(self.n, dtype=bool)
        _, zm = self._walk(np.zeros(self.n))
        for n, o, (h, a) in self.layout:
            alive = t.nodes[n].alive[t.nodes[n].player]
            held = ~alive | zm[n]
            self.hold[o : o + h * a] = np.repeat(held, a)
        self.n_live_rows = int(
            sum(
                int(np.sum(t.nodes[n].alive[t.nodes[n].player] & ~zm[n]))
                for n, _, _ in self.layout
            )
        )

    def unflatten(self, z: np.ndarray) -> dict[int, np.ndarray]:
        return {n: z[o : o + h * a].reshape(h, a) for n, o, (h, a) in self.layout}

    def flatten(self, per_node: dict[int, np.ndarray]) -> np.ndarray:
        return np.concatenate(
            [np.asarray(per_node[n]).reshape(-1) for n, _, _ in self.layout]
        )

    def _walk(
        self, z: np.ndarray
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Both players' conditional q at every node, one walk (dtype-generic).

        A copy of ``VectorQreSolver._player_q`` (same formulas, same order)
        with the max shifts taken on real parts, so a complex input gives the
        complex-step derivative.
        """
        t = self.tree
        zn = self.unflatten(z)
        ls = {n: zn[n] - _lse_rows(zn[n]) for n in t.decisions}
        sig = {n: np.exp(v) for n, v in ls.items()}
        dt = z.dtype
        l0: list[Any] = [None] * len(t.nodes)
        l1: list[Any] = [None] * len(t.nodes)
        l0[t.root] = np.zeros(len(t.hands[0]), dtype=dt)
        l1[t.root] = np.zeros(len(t.hands[1]), dtype=dt)
        for n, nd in enumerate(t.nodes):
            for a, c in enumerate(nd.children):
                if nd.kind == _DECISION and nd.player == 0:
                    l0[c], l1[c] = l0[n] + ls[n][:, a], l1[n]
                elif nd.kind == _DECISION:
                    l0[c], l1[c] = l0[n], l1[n] + ls[n][:, a]
                else:
                    l0[c], l1[c] = l0[n], l1[n]
        q: dict[int, np.ndarray] = {}
        zm: dict[int, np.ndarray] = {}

        def rec(n: int) -> tuple[np.ndarray, np.ndarray]:
            nd = t.nodes[n]
            if nd.kind in (_TERMINAL, _LEAF):
                return t.payoff(n)
            if nd.kind == _CHANCE:
                acc0 = np.zeros(t.prior.shape, dtype=dt)
                acc1 = np.zeros(t.prior.shape, dtype=dt)
                for c in nd.children:
                    v0c, v1c = rec(c)
                    a0, a1 = t.nodes[c].alive  # type: ignore[misc]
                    m = (a0[:, None] & a1[None, :]) * nd.prob
                    acc0 = acc0 + m * v0c
                    acc1 = acc1 + m * v1c
                return acc0, acc1
            vals = [rec(c) for c in nd.children]
            p = nd.player
            logw = _belief_logw(self.solver, n, p, l0, l1)
            mx = np.max(logw.real, axis=1)
            zero = ~np.isfinite(mx)
            shift = np.where(zero, 0.0, mx)
            w = np.where(zero[:, None], 0.0, np.exp(logw - shift[:, None]))
            tot = np.sum(w, axis=1)
            safe = np.where(zero, 1.0, tot)
            qa = np.empty((w.shape[0], len(nd.children)), dtype=np.result_type(w, dt))
            for a, (v0c, v1c) in enumerate(vals):
                u = v0c if p == 0 else v1c.T
                qa[:, a] = np.sum(w * u, axis=1) / safe
            qa[zero] = 0.0
            q[n], zm[n] = qa, zero
            s = sig[n]
            acc0 = np.zeros(t.prior.shape, dtype=np.result_type(s, dt))
            acc1 = np.zeros(t.prior.shape, dtype=np.result_type(s, dt))
            for a, (v0c, v1c) in enumerate(vals):
                wa = s[:, a][:, None] if p == 0 else s[:, a][None, :]
                acc0 = acc0 + wa * v0c
                acc1 = acc1 + wa * v1c
            return acc0, acc1

        rec(t.root)
        return q, zm

    def q(self, z: np.ndarray) -> np.ndarray:
        """Flat conditional q (game frame), zero on held slots."""
        q, _ = self._walk(z)
        out = self.flatten(q)
        return np.where(self.hold, 0.0, out)

    def _q_over_s(self, z: np.ndarray) -> np.ndarray:
        return self.q(z) / self.s

    def load(self, z: np.ndarray) -> None:
        for n, arr in self.unflatten(np.asarray(z, dtype=np.float64)).items():
            self.solver.z[n] = arr.copy()

    def certificate(self, z: np.ndarray, tau: float) -> QreCertificate:
        self.load(z)
        self.solver.set_tau(tau)
        self.certificates += 1
        return self.solver.certificate()


class ScalarSystem(_SystemBase):
    """F(z, lam) on any 2-player zero-sum ``Game`` (Kuhn, Leduc), qre.py's slot layout."""

    def __init__(
        self,
        game: Game,
        scale: str = "pot",
        node_scale: Callable[[Any], float] | None = None,
    ) -> None:
        super().__init__()
        if node_scale is None:
            node_scale = pot_scale(game) if scale == "pot" else (lambda _s: 1.0)
        self.game = game
        self.scale = scale
        self._node_scale = node_scale
        self.tree = t = _CompiledTree(game, node_scale)
        self.n = t.n_slots
        self.s = t.slot_scale.copy()
        q0, zm = self._walk(np.zeros(self.n))
        self.hold = zm[t.slot_row]

    def _log_softmax(self, x: np.ndarray) -> np.ndarray:
        t = self.tree
        m = np.maximum.reduceat(x.real, t.row_offset)
        lse = m + np.log(np.add.reduceat(np.exp(x - m[t.slot_row]), t.row_offset))
        return x - lse[t.slot_row]

    @staticmethod
    def _bincount(idx: np.ndarray, w: np.ndarray, size: int) -> np.ndarray:
        if np.iscomplexobj(w):
            return np.bincount(idx, weights=w.real, minlength=size) + 1j * np.bincount(
                idx, weights=w.imag, minlength=size
            )
        return np.bincount(idx, weights=w, minlength=size)

    def _walk(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(q per slot, zero-mass flag per row): ``LogitAqreSolver._player_values``
        for both players (same formulas), dtype-generic."""
        t = self.tree
        ls = self._log_softmax(z)
        sigma = np.exp(ls)
        dt = z.dtype
        v = np.where(t.kind == 0, t.u0, 0.0).astype(dt)
        w = np.where(t.edge_slot >= 0, sigma[np.maximum(t.edge_slot, 0)], t.edge_prob)
        for nodes in reversed(t.levels[1:]):
            v = v + self._bincount(t.parent[nodes], w[nodes] * v[nodes], t.n_nodes)
        q = np.zeros(t.n_slots, dtype=np.result_type(dt, np.float64))
        zero_rows = np.zeros(t.n_rows, dtype=bool)
        for player in (0, 1):
            pr = t.pairs[player]
            inc = t.edge_logp.astype(dt)
            on = t.action_edge_of((1 - player,))
            inc[on] = inc[on] + ls[t.edge_slot[on]]
            lw_nodes = np.zeros(t.n_nodes, dtype=dt)
            for nodes in t.levels[1:]:
                lw_nodes[nodes] = lw_nodes[t.parent[nodes]] + inc[nodes]
            lw = lw_nodes[pr["nodes"]]
            log_max = np.maximum.reduceat(lw.real, pr["hist_starts"])
            zero_mass = ~np.isfinite(log_max)
            row_pos = np.repeat(
                np.arange(len(pr["rows"])),
                np.diff(np.append(pr["hist_starts"], len(lw))),
            )
            shift = np.where(zero_mass, 0.0, log_max)[row_pos]
            w_hist = np.where(zero_mass[row_pos], 0.0, np.exp(lw - shift))
            sign = 1.0 if player == 0 else -1.0
            pair_w = w_hist[pr["pair_hist"]]
            numer = np.add.reduceat(
                pair_w * (sign * v[pr["pair_child"]]), pr["slot_starts"]
            )
            total = np.add.reduceat(pair_w, pr["slot_starts"])
            slot_rowpos = np.searchsorted(pr["rows"], t.slot_row[pr["slots"]])
            safe = np.where(zero_mass[slot_rowpos], 1.0, total)
            qp = np.where(zero_mass[slot_rowpos], 0.0, numer / safe)
            q[pr["slots"]] = qp
            zero_rows[pr["rows"]] = zero_mass
        return q, zero_rows

    def q(self, z: np.ndarray) -> np.ndarray:
        q, _ = self._walk(z)
        return np.where(self.hold, 0.0, q)

    def _q_over_s(self, z: np.ndarray) -> np.ndarray:
        return self.q(z) / self.s

    def certificate(self, z: np.ndarray, tau: float) -> QreCertificate:
        node_scale = None if self.scale != "pot" else self._node_scale
        solver = LogitAqreSolver(
            self.game, QreParams(tau=tau, scale=self.scale), node_scale=node_scale
        )
        solver.z = np.asarray(z, dtype=np.float64).copy()
        self.certificates += 1
        return solver.certificate()

    def to_dict(self, z: np.ndarray) -> dict[str, list[float]]:
        t = self.tree
        ls = self._log_softmax(np.asarray(z, dtype=np.float64))
        return {
            k: [float(x) for x in ls[t.row_offset[r] : t.row_offset[r] + t.row_nact[r]]]
            for k, r in t.row_of.items()
        }


# ---- GMRES ------------------------------------------------------------------------------
@dataclass
class GmresInfo:
    products: int
    rel_residual: float
    converged: bool
    history: list[float] = field(default_factory=list)
    #: (V, unrotated Hessenberg, k) of the first cycle, when asked for and no
    #: restart happened: the Arnoldi relation J V_k = V_{k+1} Hbar_k (monitor).
    arnoldi: tuple[np.ndarray, np.ndarray, int] | None = None


def gmres(
    matvec: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    *,
    rtol: float,
    max_products: int,
    restart: int = 200,
    keep_arnoldi: bool = False,
) -> tuple[np.ndarray, GmresInfo]:
    """Restarted GMRES(restart) from x0 = 0; MGS with one re-orthogonalisation pass.

    Stops when the Arnoldi residual estimate is <= rtol * ||b|| or after
    ``max_products`` products. ``history`` = the estimate / ||b|| per product.
    """
    n = b.size
    bnorm = float(np.linalg.norm(b))
    x = np.zeros(n)
    if bnorm == 0.0:
        return x, GmresInfo(0, 0.0, True)
    products = 0
    history: list[float] = []
    r = b.copy()
    cycle = 0
    while True:
        beta = float(np.linalg.norm(r))
        if beta <= rtol * bnorm or products >= max_products:
            return x, GmresInfo(
                products, beta / bnorm, bool(beta <= rtol * bnorm), history
            )
        m = min(restart, max_products - products)
        v = np.zeros((m + 1, n))
        h = np.zeros((m + 1, m))
        hraw = np.zeros((m + 1, m)) if keep_arnoldi and cycle == 0 else None
        cs = np.zeros(m)
        sn = np.zeros(m)
        g = np.zeros(m + 1)
        g[0] = beta
        v[0] = r / beta
        k = 0
        done = False
        for j in range(m):
            w = matvec(v[j])
            products += 1
            for _ in range(2):  # MGS, twice
                for i in range(j + 1):
                    c = float(np.dot(w, v[i]))
                    h[i, j] += c
                    w = w - c * v[i]
            h[j + 1, j] = float(np.linalg.norm(w))
            breakdown = h[j + 1, j] <= 1e-14 * max(
                1.0, float(np.max(np.abs(h[: j + 1, j])))
            )
            if not breakdown:
                v[j + 1] = w / h[j + 1, j]
            if hraw is not None:
                hraw[: j + 2, j] = h[: j + 2, j]
            for i in range(j):
                a, bb = h[i, j], h[i + 1, j]
                h[i, j] = cs[i] * a + sn[i] * bb
                h[i + 1, j] = -sn[i] * a + cs[i] * bb
            a, bb = h[j, j], h[j + 1, j]
            rho = math.hypot(a, bb)
            cs[j], sn[j] = (1.0, 0.0) if rho == 0.0 else (a / rho, bb / rho)
            h[j, j] = rho
            h[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            k = j + 1
            est = abs(g[j + 1])
            history.append(est / bnorm)
            if est <= rtol * bnorm or breakdown:
                done = True
                break
        y = np.linalg.solve(np.triu(h[:k, :k]), g[:k]) if k else np.zeros(0)
        x = x + v[:k].T @ y
        if done or products >= max_products:
            # One true residual is not computed (it would cost a product); the
            # estimate is reported.
            est = history[-1] if history else beta / bnorm
            arn = (
                (v[: k + 1].copy(), hraw[: k + 1, :k].copy(), k)
                if hraw is not None
                else None
            )
            return x, GmresInfo(products, float(est), bool(est <= rtol), history, arn)
        r = b - matvec(x)
        products += 1
        cycle += 1


# ---- Newton -----------------------------------------------------------------------------
@dataclass
class NewtonSettings:
    ftol: float = 1e-10  # ||F||_inf stop (logit units)
    max_newton: int = 30
    eta0: float = 0.1
    eta_max: float = 0.9
    ew_gamma: float = 0.9
    ew_alpha: float = 2.0
    armijo: float = 1e-4
    max_halvings: int = 12
    gmres_max_products: int = 1000
    gmres_restart: int = 200
    early_warning_products: int = 500


@dataclass
class NewtonResult:
    z: np.ndarray
    converged: bool
    reason: str
    iterations: int
    f_inf: float
    f_norm: float
    linear_solves: list[dict[str, Any]]
    warnings: list[str]
    f: np.ndarray | None = None  # the residual at z (saves a walk for the tangent)


def newton(
    system: _SystemBase, z: np.ndarray, lam: float, st: NewtonSettings
) -> NewtonResult:
    """Inexact Newton-Krylov at fixed lam, from z."""
    z = np.asarray(z, dtype=np.float64).copy()
    f = system.residual(z, lam)
    fn = float(np.linalg.norm(f))
    fi = float(np.max(np.abs(f)))
    eta = st.eta0
    fn_prev = None
    solves: list[dict[str, Any]] = []
    warnings: list[str] = []
    for k in range(st.max_newton + 1):
        if fi <= st.ftol:
            return NewtonResult(z, True, "ftol", k, fi, fn, solves, warnings, f)
        if k == st.max_newton:
            break
        if fn_prev is not None:  # Eisenstat-Walker choice 2, safeguarded
            e_new = st.ew_gamma * (fn / fn_prev) ** st.ew_alpha
            floor = st.ew_gamma * eta**st.ew_alpha
            if floor > 0.1:
                e_new = max(e_new, floor)
            eta = min(st.eta_max, e_new)
        eta = max(eta, 0.5 * st.ftol / max(fn, 1e-300))
        eta = min(eta, st.eta_max)
        d, info = gmres(
            lambda v, z=z: system.jvp(z, v, lam),
            -f,
            rtol=eta,
            max_products=st.gmres_max_products,
            restart=st.gmres_restart,
        )
        hist = info.history
        if (
            len(hist) >= st.early_warning_products
            and hist[st.early_warning_products - 1] > 0.1
        ):
            warnings.append(
                f"linear solve at lam={lam:g}, Newton {k}: residual not cut tenfold after "
                f"{st.early_warning_products} products ({hist[st.early_warning_products - 1]:.3g})"
            )
        solves.append(
            {
                "eta": eta,
                "products": info.products,
                "rel_residual": info.rel_residual,
                "converged": info.converged,
            }
        )
        t = 1.0
        accepted = False
        for _ in range(st.max_halvings + 1):
            z_try = z + t * d
            f_try = system.residual(z_try, lam)
            fn_try = float(np.linalg.norm(f_try))
            if (
                np.isfinite(fn_try)
                and fn_try <= (1.0 - st.armijo * t * (1.0 - eta)) * fn
            ):
                accepted = True
                break
            t *= 0.5
        solves[-1]["step"] = t if accepted else 0.0
        if not accepted:
            return NewtonResult(
                z, False, "line search failed", k, fi, fn, solves, warnings, f
            )
        fn_prev = fn
        z, f, fn = z_try, f_try, fn_try
        fi = float(np.max(np.abs(f)))
    return NewtonResult(
        z, False, "max_newton", st.max_newton, fi, fn, solves, warnings, f
    )


# ---- path following in lam = 1/tau -----------------------------------------------------
@dataclass
class TraceSettings:
    lam_start: float = 1e-2
    log_step0: float = math.log(2.0)
    log_step_max: float = math.log(4.0)
    log_step_min: float = 1e-4
    predictor: str = "tangent"  # or "secant"
    tangent_rtol: float = 1e-2
    inter: NewtonSettings = field(
        default_factory=lambda: NewtonSettings(ftol=1e-2, max_newton=8)
    )
    final: NewtonSettings = field(
        default_factory=lambda: NewtonSettings(ftol=1e-10, max_newton=30)
    )
    grow_if_at_most: int = 2
    shrink_if_at_least: int = 5
    grow: float = 1.5
    shrink: float = 0.6
    jump_limit: float = 1.0  # off by default
    max_sweep_equivalents: int | None = None
    #: Fold monitor: "off"; "record" (compute and log, never act);
    #: "act" (an alarm switches the rest of the path to jump_limit = recap_jump).
    monitor: str = "off"
    monitor_k_min: int = 20
    monitor_factor: float = 2.0  # k2 = max(k_min, factor x the tangent's dimension)
    monitor_check_factor: float = 1.5  # k3 = ceil(1.5 x k2): the agreement check
    monitor_agree_tol: float = 0.05  # |mu(k2) - mu(k3)| above this = unresolved
    #: alarm if mu(k3) <= monitor_theta + monitor_rate * log(lam_try / lam): the
    #: estimator's over-read of a small eigenvalue plus the fastest fall of the
    #: true value per unit log(lam), both measured against dense truth on the
    #: validation fixtures (frozen separately, before any graded run)
    monitor_theta: float = 0.0
    monitor_rate: float = 0.0
    monitor_fold_fraction: float = 0.5  # alarm if the step covers this share of the
    #: predicted distance to a fold (mu^2 extrapolated linearly in lam)
    recap_jump: float = 0.05
    #: Step acceptance. "jump" (default): the original tracer, unchanged (the
    #: probability-jump limit above). "prediction": the rank 1 safeguard
    #:: tests A-D against the tangent's forecast,
    #: delta below, a failed step halved and retried, a stall is a STOP.
    acceptance: str = "jump"
    delta: float = 0.05  # inherited from the dense oracle (poker_solver/oracle.py)
    stall_label_k_min: int = 100
    stall_label_fold_level: float = 0.1


@dataclass
class TraceResult:
    z: np.ndarray
    lam: float
    reached: bool
    reason: str
    points: list[dict[str, Any]]
    final: NewtonResult | None
    warnings: list[str]
    wall_s: float
    monitor: list[dict[str, Any]] = field(default_factory=list)
    alarms: list[dict[str, Any]] = field(default_factory=list)
    stamp: dict[str, Any] = field(default_factory=dict)


def _sigma_jump(system: _SystemBase, z_a: np.ndarray, z_b: np.ndarray) -> float:
    """Largest probability change between two flat logit vectors (rows of the system)."""
    hook = getattr(system, "sigma_jump", None)
    if hook is not None:
        return float(hook(z_a, z_b))
    if isinstance(system, VectorSystem):
        da, db = system.unflatten(z_a), system.unflatten(z_b)
        out = 0.0
        for n, _, _ in system.layout:
            pa = np.exp(da[n] - _lse_rows(da[n]))
            pb = np.exp(db[n] - _lse_rows(db[n]))
            out = max(out, float(np.max(np.abs(pa - pb))))
        return out
    assert isinstance(system, ScalarSystem)
    return float(
        np.max(
            np.abs(np.exp(system._log_softmax(z_a)) - np.exp(system._log_softmax(z_b)))
        )
    )


def arnoldi_extend(
    matvec: Callable[[np.ndarray], np.ndarray],
    v: np.ndarray,
    hbar: np.ndarray,
    k_have: int,
    k_want: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Continue the Arnoldi relation J V_k = V_{k+1} Hbar_k (MGS twice, as ``gmres``).

    ``v`` holds at least k_have + 1 orthonormal rows, ``hbar`` the unrotated
    (k_have + 1) x k_have Hessenberg block. Returns (V, Hbar, k), k <= k_want
    (smaller after a breakdown: an invariant subspace was found).
    """
    n = v.shape[1]
    vv = np.zeros((k_want + 1, n))
    hh = np.zeros((k_want + 1, k_want))
    vv[: k_have + 1] = v[: k_have + 1]
    hh[: k_have + 1, :k_have] = hbar[: k_have + 1, :k_have]
    k = k_have
    for j in range(k_have, k_want):
        w = matvec(vv[j])
        for _ in range(2):
            for i in range(j + 1):
                c = float(np.dot(w, vv[i]))
                hh[i, j] += c
                w = w - c * vv[i]
        hh[j + 1, j] = float(np.linalg.norm(w))
        k = j + 1
        if hh[j + 1, j] <= 1e-14 * max(1.0, float(np.max(np.abs(hh[: j + 1, j])))):
            break
        vv[j + 1] = w / hh[j + 1, j]
    return vv[: k + 1], hh[: k + 1, :k], k


def harmonic_ritz_min_real(hbar: np.ndarray, k: int) -> tuple[float, float]:
    """(smallest REAL harmonic Ritz value, smallest real part of any) of the
    k-dimensional Arnoldi relation, harmonic with respect to 0 (they approximate
    the eigenvalues of J nearest 0). +inf if none is real."""
    hk = hbar[:k, :k]
    h = hbar[k, k - 1] if hbar.shape[0] > k else 0.0
    ek = np.zeros(k)
    ek[-1] = 1.0
    try:
        g = hk + h * h * np.outer(np.linalg.solve(hk.T, ek), ek)
    except np.linalg.LinAlgError:
        return 0.0, 0.0  # H_k singular: J has a (near-)zero eigenvalue
    th = np.linalg.eigvals(g)
    real = th[np.abs(th.imag) <= 1e-8 * np.maximum(1.0, np.abs(th))].real
    return (float(real.min()) if real.size else math.inf), float(th.real.min())


def fold_monitor(
    system: _SystemBase,
    z: np.ndarray,
    lam: float,
    rhs: np.ndarray,
    arnoldi: tuple[np.ndarray, np.ndarray, int] | None,
    k_tangent: int,
    st: TraceSettings,
) -> dict[str, Any]:
    """Smallest real eigenvalue of dF/dz at (z, lam), matrix-free.

    Harmonic Ritz values from an Arnoldi relation started at ``rhs`` (the
    tangent's own Krylov space, extended), read at k2 = max(k_min, 2 k_t) and
    at k3 = ceil(1.5 k2); they must agree within ``monitor_agree_tol`` to count
    as resolved. The extension's products are counted like any product.
    """
    k2 = max(st.monitor_k_min, math.ceil(st.monitor_factor * max(k_tangent, 1)))
    k3 = math.ceil(st.monitor_check_factor * k2)
    k3 = min(k3, system.n)
    k2 = min(k2, k3)
    before = system.complex_walks
    if arnoldi is None:
        b = rhs / float(np.linalg.norm(rhs))
        v0, h0, kh = b[None, :], np.zeros((1, 0)), 0
    else:
        v0, h0, kh = arnoldi
        kh = min(kh, k3)
    vv, hh, k = arnoldi_extend(lambda u: system.jvp(z, u, lam), v0, h0, kh, k3)
    k2e = min(k2, k)
    real2, mu2 = harmonic_ritz_min_real(hh[: k2e + 1, :k2e], k2e)
    real3, mu3 = harmonic_ritz_min_real(hh, k)
    # The reading is the smallest REAL PART over all harmonic Ritz values: never
    # above the smallest real one, and defined when none is real (Leduc, early
    # points). A fold needs a real eigenvalue at 0; a complex pair can only
    # make the reading more cautious.
    resolved = (k < k2) or (abs(mu2 - mu3) <= st.monitor_agree_tol)
    return {
        "lam": lam,
        "tau": 1.0 / lam,
        "k_tangent": k_tangent,
        "k2": k2e,
        "k3": k,
        "mu2": mu2,
        "mu3": mu3,
        "min_real_ritz_k2": real2,
        "min_real_ritz_k3": real3,
        "resolved": bool(resolved),
        "products": system.complex_walks - before,
    }


def _monitor_alarm(
    mon: dict[str, Any], prev: dict[str, Any] | None, lam_try: float, st: TraceSettings
) -> list[str]:
    """Check for a possible fold before taking a continuation step."""
    why = []
    if not mon["resolved"]:
        why.append("unresolved")
    mu = mon["mu3"]
    if mu <= 0.0:
        why.append("sign")
    elif mu <= st.monitor_theta + st.monitor_rate * math.log(
        max(lam_try, mon["lam"]) / mon["lam"]
    ):
        why.append("small")
    if (
        prev is not None
        and prev["resolved"]
        and math.isfinite(mu)
        and math.isfinite(prev["mu3"])
    ):
        s_i, s_p = mu * mu, prev["mu3"] * prev["mu3"]
        dl = mon["lam"] - prev["lam"]
        if dl > 0 and s_i < s_p and mu > 0.0:
            dist = s_i / (
                (s_p - s_i) / dl
            )  # predicted lam to a fold (mu^2 linear in lam)
            if lam_try - mon["lam"] >= st.monitor_fold_fraction * dist:
                why.append("fold ahead")
    return why


def tangent(
    system: _SystemBase, z: np.ndarray, lam: float, f: np.ndarray, st: TraceSettings
) -> tuple[np.ndarray, GmresInfo]:
    """dz/dlam at a corrected point: J zdot = -dF/dlam = q/s = (z - F)/lam."""
    rhs = (z - f) / lam
    return gmres(
        lambda v, z=z, lam=lam: system.jvp(z, v, lam),
        rhs,
        rtol=st.tangent_rtol,
        max_products=st.inter.gmres_max_products,
        restart=st.inter.gmres_restart,
        keep_arnoldi=st.monitor != "off",
    )


def predict(z: np.ndarray, zdot: np.ndarray, lam: float, lam_try: float) -> np.ndarray:
    """First-order (tangent) predictor along the path."""
    return z + (lam_try - lam) * zdot


def trace(
    system: _SystemBase,
    lam_target: float,
    *,
    z0: np.ndarray | None = None,
    lam0: float | None = None,
    st: TraceSettings | None = None,
    on_point: Callable[[dict[str, Any]], None] | None = None,
    on_monitor: Callable[[dict[str, Any], np.ndarray], None] | None = None,
) -> TraceResult:
    """Follow the solution of F(z, lam) = 0 from (z0, lam0) up to lam_target.

    Default start: z0 = 0 (uniform play) at lam0 = ``st.lam_start``, corrected
    there first. With z0 given (e.g. a plain-certified answer at a higher
    tau), it is corrected at lam0 before the first step.

    Fold monitor (``st.monitor``): at every accepted point the smallest real
    eigenvalue of dF/dz is estimated from the tangent solve's own Krylov space
    (extended; the tangent itself is unchanged, so with the monitor silent the
    path is the monitor-off path), and once more at the target. In "act" mode
    the first alarm (``_monitor_alarm``) switches the rest of the path to
    ``recap_jump``; an alarm for a sign change first steps back to the previous
    accepted point.
    """
    st = st or TraceSettings()
    if st.acceptance == "prediction":
        return _trace_predictive(system, lam_target, z0, lam0, st, on_point)
    if st.acceptance != "jump":
        raise ValueError(f"unknown acceptance {st.acceptance!r}")
    t_start = time.perf_counter()
    lam = float(lam0 if lam0 is not None else st.lam_start)
    z = np.zeros(system.n) if z0 is None else np.asarray(z0, dtype=np.float64).copy()
    warnings: list[str] = []
    points: list[dict[str, Any]] = []
    monitor: list[dict[str, Any]] = []
    alarms: list[dict[str, Any]] = []
    jump_limit = st.jump_limit
    recapped = False
    monitored_lam: float | None = None
    prev_mon: dict[str, Any] | None = None
    last_k_tangent = 1

    def done(zz, ll, reached, reason, final=None):  # type: ignore[no-untyped-def]
        return TraceResult(
            zz,
            ll,
            reached,
            reason,
            points,
            final,
            warnings,
            time.perf_counter() - t_start,
            monitor,
            alarms,
        )

    def budget_left() -> bool:
        return (
            st.max_sweep_equivalents is None
            or system.sweep_equivalents < st.max_sweep_equivalents
        )

    def act(mon: dict[str, Any], lam_try: float) -> list[str]:
        nonlocal recapped, jump_limit
        if st.monitor != "act" or recapped:
            return []
        why = _monitor_alarm(mon, prev_mon, lam_try, st)
        if why:
            recapped = True
            jump_limit = st.recap_jump
            alarms.append(
                {
                    "lam": mon["lam"],
                    "tau": mon["tau"],
                    "why": why,
                    "mu3": mon["mu3"],
                    "sweep_eq_total": system.sweep_equivalents,
                }
            )
        return why

    nr = newton(system, z, lam, st.inter)
    warnings += nr.warnings
    if not nr.converged:
        return done(z, lam, False, f"start correction failed: {nr.reason}")
    z = nr.z
    f_at_z = nr.f
    z_prev: np.ndarray | None = None
    f_prev: np.ndarray | None = None
    lam_prev = 0.0
    h = st.log_step0
    while True:
        if lam >= lam_target:
            if st.monitor == "off" or monitored_lam == lam:
                break
            f = f_at_z if f_at_z is not None else system.residual(z, lam)
            mon = fold_monitor(system, z, lam, (z - f) / lam, None, last_k_tangent, st)
            mon["at"] = "target"
            monitor.append(mon)
            if on_monitor is not None:
                on_monitor(mon, z)
            monitored_lam = lam
            why = act(mon, lam)
            prev_mon = mon
            if "sign" in why and z_prev is not None:
                z, lam, f_at_z = z_prev, lam_prev, f_prev
                h *= 0.5
                continue
            break
        if not budget_left():
            return done(z, lam, False, "sweep-equivalent budget reached")
        lam_try = min(lam_target, lam * math.exp(h))
        se0 = system.sweep_equivalents
        tangent_products = 0
        if st.predictor == "tangent":
            f = f_at_z if f_at_z is not None else system.residual(z, lam)
            zdot, info = tangent(system, z, lam, f, st)
            tangent_products = info.products
            last_k_tangent = max(1, info.products)
            if st.monitor != "off" and monitored_lam != lam:
                mon = fold_monitor(
                    system, z, lam, (z - f) / lam, info.arnoldi, info.products, st
                )
                mon["at"] = "point"
                monitor.append(mon)
                if on_monitor is not None:
                    on_monitor(mon, z)
                monitored_lam = lam
                why = act(mon, lam_try)
                prev_mon = mon
                if "sign" in why and z_prev is not None:
                    z, lam, f_at_z = z_prev, lam_prev, f_prev
                    h *= 0.5
                    continue
            z_pred = predict(z, zdot, lam, lam_try)
        elif z_prev is not None and lam > lam_prev:
            z_pred = z + (z - z_prev) * ((lam_try - lam) / (lam - lam_prev))
        else:
            z_pred = z.copy()
        nr = newton(system, z_pred, lam_try, st.inter)
        warnings += nr.warnings
        jump = _sigma_jump(system, z, nr.z) if nr.converged else math.inf
        ok = nr.converged and jump <= jump_limit
        rec = {
            "lam": lam_try,
            "tau": 1.0 / lam_try,
            "accepted": ok,
            "newton": nr.iterations,
            "reason": nr.reason,
            "jump": jump,
            "log_step": h,
            "tangent_products": tangent_products,
            "products": [s["products"] for s in nr.linear_solves],
            "sweep_eq": system.sweep_equivalents - se0,
            "sweep_eq_total": system.sweep_equivalents,
            "wall_s": time.perf_counter() - t_start,
        }
        if st.monitor != "off":
            rec["jump_limit"] = jump_limit
        points.append(rec)
        if on_point is not None:
            on_point(rec)
        if ok:
            z_prev, lam_prev, f_prev = z, lam, f_at_z
            z, lam, f_at_z = nr.z, lam_try, nr.f
            if nr.iterations <= st.grow_if_at_most:
                h = min(st.log_step_max, h * st.grow)
            elif nr.iterations >= st.shrink_if_at_least:
                h *= st.shrink
        else:
            h *= 0.5
            if h < st.log_step_min:
                return done(
                    z, lam, False, f"stalled at lam={lam:g} (step below minimum)"
                )
    nr = newton(system, z, lam_target, st.final)
    warnings += nr.warnings
    return done(
        nr.z,
        lam_target,
        nr.converged,
        "reached target" if nr.converged else f"final solve failed: {nr.reason}",
        nr,
    )


# ---- rank 1 safeguard: prediction-relative acceptance -------
def _logodds_gap(system: _SystemBase, z_a: np.ndarray, z_b: np.ndarray) -> float:
    """Largest change of a row-centred logit (log-odds) between two profiles."""
    hook = getattr(system, "logodds_gap", None)
    if hook is not None:
        return float(hook(z_a, z_b))
    if isinstance(system, VectorSystem):
        da, db = system.unflatten(z_a), system.unflatten(z_b)
        out = 0.0
        for n, _, _ in system.layout:
            ca = da[n] - da[n].mean(axis=1, keepdims=True)
            cb = db[n] - db[n].mean(axis=1, keepdims=True)
            out = max(out, float(np.max(np.abs(ca - cb))))
        return out
    if isinstance(system, ScalarSystem):
        t = system.tree
        d = z_a - z_b
        mean = np.add.reduceat(d, t.row_offset) / t.row_nact
        return float(np.max(np.abs(d - mean[t.slot_row])))
    return float(np.max(np.abs(z_a - z_b)))


@dataclass
class GuardedNewton:
    z: np.ndarray
    f: np.ndarray
    converged: bool
    fail: str | None  # None, "A", "B_damped", "B_not_shrinking", "max_newton"
    iterations: int
    test_a: float
    products: list[int]


def guarded_newton(
    system: _SystemBase,
    z_pred: np.ndarray,
    lam: float,
    st: NewtonSettings,
    delta: float,
) -> GuardedNewton:
    """``newton`` from the prediction, with tests A and B (rank 1): stop at the
    first failure. Same forcing, GMRES and Armijo test as ``newton``."""
    z = np.asarray(z_pred, dtype=np.float64).copy()
    f = system.residual(z, lam)
    fn = float(np.linalg.norm(f))
    fi = float(np.max(np.abs(f)))
    eta = st.eta0
    fn_prev = None
    prev_dn = math.inf
    test_a = 0.0
    prods: list[int] = []
    for k in range(st.max_newton + 1):
        if fi <= st.ftol:
            return GuardedNewton(z, f, True, None, k, test_a, prods)
        if k == st.max_newton:
            return GuardedNewton(z, f, False, "max_newton", k, test_a, prods)
        if fn_prev is not None:
            e_new = st.ew_gamma * (fn / fn_prev) ** st.ew_alpha
            floor = st.ew_gamma * eta**st.ew_alpha
            if floor > 0.1:
                e_new = max(e_new, floor)
            eta = min(st.eta_max, e_new)
        eta = max(eta, 0.5 * st.ftol / max(fn, 1e-300))
        eta = min(eta, st.eta_max)
        d, info = gmres(
            lambda v, z=z: system.jvp(z, v, lam),
            -f,
            rtol=eta,
            max_products=st.gmres_max_products,
            restart=st.gmres_restart,
        )
        prods.append(info.products)
        if k == 0:
            test_a = _sigma_jump(system, z, z + d)
            if test_a > delta:
                return GuardedNewton(z, f, False, "A", k, test_a, prods)
        dn = float(np.linalg.norm(d))
        if dn >= prev_dn:
            return GuardedNewton(z, f, False, "B_not_shrinking", k, test_a, prods)
        z_try = z + d
        f_try = system.residual(z_try, lam)
        fn_try = float(np.linalg.norm(f_try))
        if not (np.isfinite(fn_try) and fn_try <= (1.0 - st.armijo * (1.0 - eta)) * fn):
            return GuardedNewton(z, f, False, "B_damped", k, test_a, prods)
        prev_dn = dn
        fn_prev = fn
        z, f, fn = z_try, f_try, fn_try
        fi = float(np.max(np.abs(f)))
    return GuardedNewton(z, f, False, "max_newton", st.max_newton, test_a, prods)


def _stall_label(
    system: _SystemBase,
    z: np.ndarray,
    lam: float,
    f: np.ndarray,
    k_tangent: int,
    st: TraceSettings,
) -> dict[str, Any]:
    """One monitor reading at a stall point (rank 1's label; it decides nothing)."""
    from dataclasses import replace

    sl = replace(st, monitor_k_min=st.stall_label_k_min)
    mon = fold_monitor(system, z, lam, (z - f) / lam, None, k_tangent, sl)
    if not mon["resolved"]:
        label = "unlabelled (reading unresolved)"
    elif mon["mu3"] <= st.stall_label_fold_level:
        label = "fold-like"
    else:
        label = "not explained"
    mon["label"] = label
    return mon


def _trace_predictive(
    system: _SystemBase,
    lam_target: float,
    z0: np.ndarray | None,
    lam0: float | None,
    st: TraceSettings,
    on_point: Callable[[dict[str, Any]], None] | None,
) -> TraceResult:
    """Rank 1: accept a step only if tests A-D pass (see ``TraceSettings.acceptance``)."""
    t_start = time.perf_counter()
    delta = st.delta
    lam = float(lam0 if lam0 is not None else st.lam_start)
    z = np.zeros(system.n) if z0 is None else np.asarray(z0, dtype=np.float64).copy()
    warnings: list[str] = []
    points: list[dict[str, Any]] = []
    retries = {
        "A": 0,
        "B_damped": 0,
        "B_not_shrinking": 0,
        "max_newton": 0,
        "C": 0,
        "D": 0,
    }
    maxima = {"A": 0.0, "C": 0.0, "D": 0.0, "C_logodds": 0.0, "D_logodds": 0.0}

    def stamp() -> dict[str, Any]:
        return {
            "acceptance": "prediction",
            "delta": delta,
            "retries": dict(retries),
            "retries_total": sum(retries.values()),
            "max": dict(maxima),
            "accepted_points": sum(p["accepted"] for p in points),
        }

    def done(zz, ll, reached, reason, final=None, extra=None):  # type: ignore[no-untyped-def]
        res = TraceResult(
            zz,
            ll,
            reached,
            reason,
            points,
            final,
            warnings,
            time.perf_counter() - t_start,
        )
        res.stamp = stamp()
        if extra:
            res.stamp.update(extra)
        return res

    nr = newton(system, z, lam, st.inter)
    warnings += nr.warnings
    if not nr.converged:
        return done(z, lam, False, f"start correction failed: {nr.reason}")
    z, f = nr.z, nr.f
    zdot, tinfo = tangent(system, z, lam, f, st)
    h = st.log_step0
    while lam < lam_target:
        if (
            st.max_sweep_equivalents is not None
            and system.sweep_equivalents >= st.max_sweep_equivalents
        ):
            return done(z, lam, False, "sweep-equivalent budget reached")
        lam_try = min(lam_target, lam * math.exp(h))
        se0 = system.sweep_equivalents
        z_pred = predict(z, zdot, lam, lam_try)
        g = guarded_newton(system, z_pred, lam_try, st.inter, delta)
        rec: dict[str, Any] = {
            "lam": lam_try,
            "tau": 1.0 / lam_try,
            "log_step": h,
            "newton": g.iterations,
            "products": g.products,
            "test_a": g.test_a,
            "fail": g.fail,
            "accepted": False,
        }
        if g.fail is None:
            test_c = _sigma_jump(system, z_pred, g.z)
            rec["test_c"] = test_c
            rec["test_c_logodds"] = _logodds_gap(system, z_pred, g.z)
            if test_c > delta:
                rec["fail"] = "C"
            else:
                zdot_new, tinfo_new = tangent(system, g.z, lam_try, g.f, st)
                rec["tangent_products"] = tinfo_new.products
                z_back = predict(g.z, zdot_new, lam_try, lam)
                test_d = _sigma_jump(system, z_back, z)
                rec["test_d"] = test_d
                rec["test_d_logodds"] = _logodds_gap(system, z_back, z)
                if test_d > delta:
                    rec["fail"] = "D"
                else:
                    rec["accepted"] = True
                    rec["jump"] = _sigma_jump(system, z, g.z)
        rec["sweep_eq"] = system.sweep_equivalents - se0
        rec["sweep_eq_total"] = system.sweep_equivalents
        rec["wall_s"] = time.perf_counter() - t_start
        points.append(rec)
        if on_point is not None:
            on_point(rec)
        if rec["accepted"]:
            maxima["A"] = max(maxima["A"], rec["test_a"])
            maxima["C"] = max(maxima["C"], rec["test_c"])
            maxima["D"] = max(maxima["D"], rec["test_d"])
            maxima["C_logodds"] = max(maxima["C_logodds"], rec["test_c_logodds"])
            maxima["D_logodds"] = max(maxima["D_logodds"], rec["test_d_logodds"])
            z, lam, f, zdot, tinfo = g.z, lam_try, g.f, zdot_new, tinfo_new
            if g.iterations <= st.grow_if_at_most:
                h = min(st.log_step_max, h * st.grow)
            elif g.iterations >= st.shrink_if_at_least:
                h *= st.shrink
        else:
            retries[rec["fail"]] += 1
            h *= 0.5
            if h < st.log_step_min:
                label = _stall_label(system, z, lam, f, max(1, tinfo.products), st)
                return done(
                    z,
                    lam,
                    False,
                    f"no step passes near tau = {1.0 / lam:.6g}",
                    extra={"stall_label": label},
                )
    nr = newton(system, z, lam_target, st.final)
    warnings += nr.warnings
    return done(
        nr.z,
        lam_target,
        nr.converged,
        "reached target" if nr.converged else f"final solve failed: {nr.reason}",
        nr,
    )
