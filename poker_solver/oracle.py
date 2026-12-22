"""Dense Newton continuation for small games.

This traversal only uses the Game protocol. It constructs a separate
tree and computes its own beliefs and conditional action values. Each
decision uses the other information sets' current policies.

For row r of player i,

    q(r, a) = sum_{h in r} w_h u_i(h.a) / sum_{h in r} w_h,
    w_h     = pi_chance(h) * pi_{-i}(h),

with u_i(h.a) the expected payoff of continuing from h.a under the profile.
Rows are a fixed point when sigma(r) = softmax(q(r)/T_r).

Log domain throughout: the walk carries log reach; a row's weights are
exp(log w_h - max_h log w_h). So a row reached only through actions whose
probability underflows to 0.0 in f64 still has well-defined beliefs (the
relative weights).

Profiles are passed as flat LOG-probability vectors (``log_sigma``) over the
row-major action slots; every array may carry trailing batch axes, which the
Jacobians use for complex-step differentiation (exact to f64 precision; the
real-part max shifts are constants the results are invariant to).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from poker_solver.games import BET, Game, KuhnPoker, KuhnState, LeducPoker, LeducState

# Expanded-tree node encodings (nested tuples; no state objects kept).
_TERMINAL = 0
_CHANCE = 1
_DECISION = 2


def kuhn_pot(state: KuhnState) -> float:
    """Chips in the middle at a Kuhn decision: 2 antes plus 1 per bet made."""
    return 2.0 + float(sum(1 for a in state.history if a == BET))


def leduc_pot(state: LeducState) -> float:
    """Chips in the middle at a Leduc decision (antes + all bets made so far)."""
    return float(state.ante[0] + state.ante[1])


def default_pot_fn(game: Game) -> Callable[[Any], float]:
    if isinstance(game, KuhnPoker):
        return kuhn_pot
    if isinstance(game, LeducPoker):
        return leduc_pot
    raise TypeError(f"no pot convention for {type(game).__name__}; pass scale_fn")


@dataclass(frozen=True)
class Row:
    key: str
    player: int
    offset: int
    n_actions: int
    scale: float


class AqreEvaluator:
    """Conditional action values of a full profile, for any 2-player zero-sum game.

    ``scale_fn(state)`` gives s_r at the row's histories (asserted equal across
    a row). Use ``scale_fn=lambda s: 1.0`` for the unit form.
    """

    def __init__(self, game: Game, scale_fn: Callable[[Any], float]) -> None:
        if game.num_players != 2:
            raise ValueError("AqreEvaluator supports 2-player games only")
        self.game = game
        self._scale_fn = scale_fn
        self._rows: dict[str, Row] = {}
        self._order: list[str] = []
        self._pending: dict[str, tuple[int, int, float]] = {}
        self._root = self._expand(game.initial_state())
        offset = 0
        rows: list[Row] = []
        for key in self._order:
            player, n, scale = self._pending[key]
            rows.append(Row(key, player, offset, n, scale))
            offset += n
        self.rows = rows
        self.row_index = {r.key: i for i, r in enumerate(rows)}
        self.n_params = offset
        self._root = self._bind(self._root)
        self.slot_row = np.repeat(np.arange(len(rows)), [r.n_actions for r in rows])
        self.slot_scale = np.repeat(
            [r.scale for r in rows], [r.n_actions for r in rows]
        )
        self.slot_player = np.repeat(
            [r.player for r in rows], [r.n_actions for r in rows]
        )

    # ---- tree expansion ---------------------------------------------------
    def _expand(self, state: Any) -> tuple:
        g = self.game
        if g.is_terminal(state):
            u = g.utility(state)
            if abs(u[0] + u[1]) > 1e-12:
                raise ValueError(f"not zero-sum at a terminal: {u}")
            return (_TERMINAL, float(u[0]))
        p = g.current_player(state)
        if p == -1:
            kids = []
            for action, prob in g.chance_outcomes(state):
                if prob <= 0.0:
                    raise ValueError("zero-probability chance outcome")
                kids.append((float(prob), self._expand(g.apply(state, action))))
            return (_CHANCE, tuple(kids))
        key = g.infoset_key(state, p)
        actions = g.legal_actions(state)
        scale = float(self._scale_fn(state))
        if not (scale > 0.0 and np.isfinite(scale)):
            raise ValueError(f"bad scale {scale} at {key}")
        if key in self._pending:
            if self._pending[key] != (p, len(actions), scale):
                raise ValueError(f"row {key} inconsistent across histories")
        else:
            self._pending[key] = (p, len(actions), scale)
            self._order.append(key)
        kids = tuple(self._expand(g.apply(state, a)) for a in actions)
        return (_DECISION, p, key, kids)

    def _bind(self, node: tuple) -> tuple:
        if node[0] == _TERMINAL:
            return node
        if node[0] == _CHANCE:
            return (_CHANCE, tuple((p, self._bind(c)) for p, c in node[1]))
        _, p, key, kids = node
        row = self.rows[self.row_index[key]]
        return (
            _DECISION,
            p,
            row.offset,
            row.n_actions,
            self.row_index[key],
            tuple(self._bind(c) for c in kids),
        )

    # ---- profile helpers --------------------------------------------------
    def log_softmax(self, z: np.ndarray) -> np.ndarray:
        """Row-wise z - logsumexp(z); the max shift uses real parts only."""
        out = np.empty_like(z)
        for r in self.rows:
            seg = z[r.offset : r.offset + r.n_actions]
            m = np.max(seg.real, axis=0)
            out[r.offset : r.offset + r.n_actions] = seg - (
                m + np.log(np.sum(np.exp(seg - m), axis=0))
            )
        return out

    def softmax(self, z: np.ndarray) -> np.ndarray:
        return np.exp(self.log_softmax(z))

    def uniform_log(self) -> np.ndarray:
        return self.log_softmax(np.zeros(self.n_params))

    def to_flat(self, strategy: dict[str, Any]) -> np.ndarray:
        out = np.empty(self.n_params)
        for r in self.rows:
            vec = np.asarray(strategy[r.key], dtype=np.float64)
            if vec.shape != (r.n_actions,):
                raise ValueError(f"row {r.key}: expected {r.n_actions} entries")
            out[r.offset : r.offset + r.n_actions] = vec
        return out

    def to_dict(self, flat: np.ndarray) -> dict[str, list[float]]:
        return {
            r.key: [float(x) for x in flat[r.offset : r.offset + r.n_actions]]
            for r in self.rows
        }

    # ---- the walk ---------------------------------------------------------
    def evaluate(
        self, log_sigma: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_cond, log_mass, log_reach) for the profile.

        q_cond[slot]: conditional value of the slot's action for the acting
        player. log_mass[row]: log sum_h pi_chance * pi_opp (absolute).
        log_reach[row]: log sum_h pi_chance * pi_0 * pi_1 (probability of
        reaching the row). Rows the walk never reaches cannot exist (rows are
        created by the walk), so no row is empty.
        """
        batch = log_sigma.shape[1:]
        records: list[list[tuple[Any, Any, list[Any]]]] = [[] for _ in self.rows]
        sigma = np.exp(log_sigma)
        zero = np.zeros(batch)

        def walk(node: tuple, l0: Any, l1: Any, lc: Any) -> Any:
            kind = node[0]
            if kind == _TERMINAL:
                return node[1]
            if kind == _CHANCE:
                v = 0.0
                for prob, child in node[1]:
                    v = v + prob * walk(child, l0, l1, lc + np.log(prob))
                return v
            _, p, off, n, ri, kids = node
            vals = []
            v = 0.0
            for a in range(n):
                ls = log_sigma[off + a]
                if p == 0:
                    va = walk(kids[a], l0 + ls, l1, lc)
                else:
                    va = walk(kids[a], l0, l1 + ls, lc)
                vals.append(va)
                v = v + sigma[off + a] * va
            sign = 1.0 if p == 0 else -1.0
            opp = l1 if p == 0 else l0
            records[ri].append((opp + lc, l0 + l1 + lc, [sign * va for va in vals]))
            return v

        walk(self._root, zero, zero, zero)

        dtype = np.result_type(log_sigma.dtype, np.float64)
        q = np.zeros((self.n_params, *batch), dtype=dtype)
        log_mass = np.zeros((len(self.rows), *batch), dtype=dtype)
        log_reach = np.zeros((len(self.rows), *batch), dtype=dtype)
        for ri, r in enumerate(self.rows):
            recs = records[ri]
            lw = np.stack(
                [np.broadcast_to(np.asarray(x[0], dtype=dtype), batch) for x in recs]
            )
            lr = np.stack(
                [np.broadcast_to(np.asarray(x[1], dtype=dtype), batch) for x in recs]
            )
            m = np.max(lw.real, axis=0)
            w = np.exp(lw - m)
            tot = np.sum(w, axis=0)
            log_mass[ri] = m + np.log(tot)
            mr = np.max(lr.real, axis=0)
            with np.errstate(invalid="ignore"):
                log_reach[ri] = mr + np.log(np.sum(np.exp(lr - mr), axis=0))
            for a in range(r.n_actions):
                qa = np.stack(
                    [
                        np.broadcast_to(np.asarray(x[2][a], dtype=dtype), batch)
                        for x in recs
                    ]
                )
                q[r.offset + a] = np.sum(w * qa, axis=0) / tot
        return q, log_mass, log_reach

    def logit_response(self, q: np.ndarray, tau: float) -> np.ndarray:
        """Row-wise softmax(q / T_r) as LOG probabilities."""
        t = (tau * self.slot_scale).reshape((-1,) + (1,) * (q.ndim - 1))
        return self.log_softmax(q / t)

    def residual_rows(self, log_sigma: np.ndarray, tau: float) -> np.ndarray:
        """Per-row max_a |sigma - softmax(q/T)|, probability space."""
        q, _, _ = self.evaluate(log_sigma)
        diff = np.abs(np.exp(log_sigma) - np.exp(self.logit_response(q, tau)))
        out = np.zeros(len(self.rows))
        for i, r in enumerate(self.rows):
            out[i] = float(np.max(diff[r.offset : r.offset + r.n_actions]))
        return out

    def residual(self, log_sigma: np.ndarray, tau: float) -> float:
        return float(np.max(self.residual_rows(log_sigma, tau)))

    def mean_residual(self, log_sigma: np.ndarray, tau: float) -> float:
        """Reach-weighted mean residual (weights: probability of reaching the row)."""
        res = self.residual_rows(log_sigma, tau)
        _, _, log_reach = self.evaluate(log_sigma)
        m = float(np.max(log_reach))
        w = np.exp(log_reach - m)
        return float(np.sum(w * res) / np.sum(w))

    def counterfactual_values(self, log_sigma: np.ndarray) -> np.ndarray:
        """The unnormalized map gives q_cond times the row's absolute mass."""
        q, log_mass, _ = self.evaluate(log_sigma)
        return q * np.exp(log_mass[self.slot_row])

    # ---- Jacobians (complex step) -----------------------------------------
    def jacobian_values(
        self, z: np.ndarray, value_map: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """Dense d/dz of value_map(log_softmax(z)), via complex step."""
        n = self.n_params
        h = 1e-30
        zc = z[:, None] + 1j * h * np.eye(n)
        return value_map(self.log_softmax(zc)).imag / h

    def kappa(self, log_sigma_star: np.ndarray, tau: float) -> float:
        """||(I - D Phi(sigma*))^{-1} P||_inf in probability coordinates.

        Phi(sigma) = row softmax(q(sigma)/T); sigma is perturbed off the simplex
        through log(sigma + i h e_j).
        """
        n = self.n_params
        h = 1e-30
        sig = np.exp(log_sigma_star.real)
        if not np.all(np.isfinite(sig) & (sig > 0.0)):
            raise ValueError(
                "kappa needs sigma* > 0 in f64 (it perturbs log(sigma + ih)); "
                "an underflowed probability would give a silent wrong answer"
            )
        sc = sig[:, None] + 1j * h * np.eye(n)
        q, _, _ = self.evaluate(np.log(sc))
        dphi = np.exp(self.logit_response(q, tau)).imag / h
        jac = np.eye(n) - dphi
        proj = np.eye(n)
        for r in self.rows:
            sl = slice(r.offset, r.offset + r.n_actions)
            proj[sl, sl] -= 1.0 / r.n_actions
        m = np.linalg.solve(jac, proj)
        return float(np.max(np.sum(np.abs(m), axis=1)))


@dataclass
class OracleSolution:
    log_sigma: np.ndarray
    z: np.ndarray
    residual: float
    newton_residual: float
    continuation_points: int
    max_sigma_jump: float
    det_sign_changes: int


def _jacobian_sign(jac: np.ndarray) -> float:
    """A singular or nonfinite Jacobian cannot certify a continuation step."""
    if not np.isfinite(jac).all():
        raise np.linalg.LinAlgError("nonfinite continuation Jacobian")
    # macOS Accelerate can set floating-point flags even on well-conditioned
    # matrices. Scope the workaround to this call and check both outputs.
    if sys.platform == "darwin":
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sign, logabs = np.linalg.slogdet(jac)
    else:
        sign, logabs = np.linalg.slogdet(jac)
    if sign not in (-1.0, 1.0) or not np.isfinite(logabs):
        raise np.linalg.LinAlgError("invalid continuation determinant")
    return float(sign)


def solve_aqre(
    ev: AqreEvaluator,
    tau: float,
    *,
    lam_start: float = 1e-3,
    value_map: Callable[[np.ndarray], np.ndarray] | None = None,
    jump_limit: float = 0.05,
    newton_tol: float = 1e-12,
    max_newton: int = 12,
) -> OracleSolution:
    """Newton on F(z) = z - lam * Q(softmax z) / s, traced from uniform play.

    Natural-parameter continuation in lam = 1/tau from ``lam_start`` (nearly
    uniform) to 1/tau. Each point is corrected by dense Newton from the
    previous point (never from solver output). A point is accepted only if
    Newton converges and no probability moved more than ``jump_limit`` since
    the last point; otherwise the lam step is shrunk. A change of sign of
    det(dF/dz) along the trace would mean a fold was stepped over (the branch
    from uniform bends back), so it is counted and the caller must reject the
    answer if it is nonzero. ``value_map`` replaces the conditional values
    (the negative control uses the counterfactual map).
    """
    vmap = value_map or (lambda ls: ev.evaluate(ls)[0])
    n = ev.n_params
    s = ev.slot_scale
    lam_target = 1.0 / tau
    z = np.zeros(n)
    lam = 0.0
    ratio = 1.5
    points = 0
    max_jump = 0.0
    sign_prev: float | None = None
    sign_changes = 0
    step_lam = lam_start
    fres = 0.0
    z_prev: np.ndarray | None = None
    lam_prev = 0.0
    while lam < lam_target:
        lam_try = min(lam_target, max(step_lam, lam * ratio) if lam > 0 else step_lam)
        # Secant predictor along the trace (corrector below is plain Newton).
        if z_prev is not None and lam > lam_prev:
            zt = z + (z - z_prev) * ((lam_try - lam) / (lam - lam_prev))
        else:
            zt = z.copy()
        ok = False
        jac = None
        for _ in range(max_newton):
            ls = ev.log_softmax(zt)
            fvec = zt - lam_try * vmap(ls) / s
            fres = float(np.max(np.abs(fvec)))
            if fres <= newton_tol * max(1.0, float(np.max(np.abs(zt)))):
                ok = True
                break
            jac = np.eye(n) - lam_try * ev.jacobian_values(zt, vmap) / s[:, None]
            zt = zt - np.linalg.solve(jac, fvec)
            if not np.all(np.isfinite(zt)):
                break
        jump = (
            float(
                np.max(np.abs(np.exp(ev.log_softmax(zt)) - np.exp(ev.log_softmax(z))))
            )
            if ok
            else np.inf
        )
        if ok and jump <= jump_limit:
            if jac is None:
                jac = np.eye(n) - lam_try * ev.jacobian_values(zt, vmap) / s[:, None]
            # Sign at the last Newton iterate (inside the converged basin).
            sign = _jacobian_sign(jac)
            if sign_prev is not None and sign != sign_prev:
                sign_changes += 1
            sign_prev = sign
            z_prev, lam_prev = z, lam
            z, lam = zt, lam_try
            points += 1
            max_jump = max(max_jump, jump)
            ratio = min(2.0, ratio * 1.3)
        else:
            if lam == 0.0:
                step_lam *= 0.5
            ratio = 1.0 + (ratio - 1.0) * 0.5
            if ratio - 1.0 < 1e-9 or step_lam < 1e-12:
                raise RuntimeError(
                    f"continuation stalled at lam={lam} (fold or failure)"
                )
    for _ in range(4):  # polish at the target: Newton while |F| still falls
        fvec = z - lam_target * vmap(ev.log_softmax(z)) / s
        jac = np.eye(n) - lam_target * ev.jacobian_values(z, vmap) / s[:, None]
        z_new = z - np.linalg.solve(jac, fvec)
        f_new = float(
            np.max(np.abs(z_new - lam_target * vmap(ev.log_softmax(z_new)) / s))
        )
        if not f_new < float(np.max(np.abs(fvec))):
            break
        z, fres = z_new, f_new
    ls = ev.log_softmax(z)
    if value_map is None:
        res = ev.residual(ls, tau)
    else:
        resp = ev.logit_response(value_map(ls), tau)
        res = float(np.max(np.abs(np.exp(ls) - np.exp(resp))))
    return OracleSolution(ls, z, res, fres, points, max_jump, sign_changes)
