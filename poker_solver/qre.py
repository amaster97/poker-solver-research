"""Agent logit quantal response equilibrium (QRE) — Python reference tier.

Agent logit QRE follows McKelvey & Palfrey (1998). For the behavioral
update see Sokota et al. (ICLR 2023), section 2.1 and appendix E.
At each information set r the acting player mixes

    sigma(r, a) = softmax_a( q(r, a) / T_r ),     T_r = tau * s_r,

where q(r, a) is that player's expected payoff after a, CONDITIONAL on being at
r: the histories in r are weighted by chance x opponent reach and the weights
are normalised to sum to 1 ("per-hand values normalised by compatible opponent
mass"). Everyone plays sigma afterwards, the acting player's own later noise
included. Noise is a share of the pot (``scale="pot"``: s_r = chips in the
middle when the player acts, including the bet faced, excluding the call not
yet made) or a fixed payoff unit (``scale="bb"``: s_r = 1).

Algorithm (``ALGORITHM_ID = "mmd_alt_v1"``): magnetic mirror descent in
behavioural form with a uniform magnet (Sokota et al. eq. 12,
pi' ∝ [pi rho^{alpha eta} e^{eta q}]^{1/(1+alpha eta)}), rewritten per row in
logits with beta = alpha eta / (1 + alpha eta):

    z <- (1 - beta) * z + beta * q / T_r,        sigma = softmax(z).

Its fixed point is z = q/T, the agent QRE. One iteration = player 0's rows
updated from a walk under the current profile, then player 1's rows from a
walk under the updated player-0 rows (alternating, the vector engine's order).
The output is the LAST iterate: there is no strategy average and none of
DCFR's discounting. Default step (pot form): beta = min(0.5, 3 * tau).

At low noise, plain iterations from uniform can stall. The annealed
variant runs through five temperatures, halving from 16x the target.
"auto" switches below AUTO_ANNEAL_BELOW_TAU.

Numerics: reach is carried in the log domain. A row's history weights are
exp(log w_h - max_h log w_h), so a line whose probability underflows to 0.0 in
f64 still has exact relative beliefs (the hands for which reaching it was least
costly). Rows with no opponent mass at all are set uniform and excluded from
the stop metric (counted in the certificate).

Stop: the worst row residual max_a |sigma - softmax(q/T)| seen in the walks
(each player's rows measured in its own walk, before its update) is <= ``tol``
on ``consecutive`` iterations in a row; then a certificate pass (no update,
both players under the same final profile) must also be <= ``tol``, otherwise
iteration continues. A result with ``converged=False`` is a diagnostic, not a
QRE.

A locked row plays its lock vector (log sigma = ln p; a locked 0 is -inf, so the
rows behind it can lose all opponent mass), is never updated, and is outside
every residual, certificate and drift number, the way the epsilon floor never
floors a locked row. Locked rows are returned bit-identically.

With drift=True, a fresh solve at tol / 10 measures the movement of
the final profile. A residual alone gives no strategy distance bound.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from poker_solver.games import BET, Game, KuhnPoker, LeducPoker

ALGORITHM_ID = "mmd_alt_v1"
ANNEAL_ALGORITHM_ID = "mmd_alt_anneal16_v2"
SOLUTION_CONCEPT_TYPE = "logit_aqre"
_SCALES = ("pot", "bb")
_ALGORITHMS = ("plain", "anneal", "auto")
ANNEAL_START_FACTOR = 16
ANNEAL_STAGES = 5
AUTO_ANNEAL_BELOW_TAU = 0.005

# Empirical small-game diagnostics. A probability residual can hide
# large log errors on rare actions, so the optional drift report also
# checks log probabilities and row movement under a tighter solve.
VALIDATED_STOP_TOL = 0.005
VALIDATED_LOG_RESIDUAL_POT = 0.18
VALIDATED_DRIFT_MOVE = 0.004
TAU_FLOOR = 1e-3
TAU_CEIL = 1.0


def _within(x: float, bar: float) -> bool:
    """``0 <= x <= bar``; False for NaN, negative and -inf (fail closed)."""
    return 0.0 <= x <= bar


def validated_stop(
    tol: float,
    tau: float,
    scale: str,
    surveyed: bool,
    converged: bool,
    cert: QreCertificate,
    drift: Mapping[str, Any] | None,
) -> tuple[bool, str | None]:
    """``(meets_validated_stop, reason)`` of a served QRE solve.

    VALIDATED only if ALL hold:
    ``tol <= VALIDATED_STOP_TOL``; the pot form (``scale == "pot"``: the log
    bar is measured for it only; the bb form is not exactly convertible, as
    T = tau at every row there, so a row's pot share is residual * tau /
    pot_row, the certificate keeps only the worst row, and a bb game need not
    have a pot); the SURVEYED settings (``surveyed``, see
    ``settings_surveyed``); the served solve converged; at least one row is
    inside the certificate; certified worst residual <= ``VALIDATED_STOP_TOL``;
    certified worst LOG residual times ``tau``
    <= ``VALIDATED_LOG_RESIDUAL_POT``; the drift re-solve at tol/10 RAN and
    converged; ITS certified worst log residual times ``tau`` <=
    ``VALIDATED_LOG_RESIDUAL_POT`` too; its max row move <=
    ``VALIDATED_DRIFT_MOVE``. Every bar is
    tested with ``_within`` (``0 <= x <= bar``), so NaN, a negative and -inf
    all fail closed. Otherwise the first
    failing reason: ``tol_above_validated``, ``log_bar_unmeasured_scale``,
    ``settings_outside_surveyed``, ``not_converged``,
    ``no_live_rows``, ``residual_above_validated_tol``,
    ``log_residual_exceeds``, ``drift_not_run``,
    ``drift_not_converged``, ``drift_log_residual_exceeds``, ``drift_exceeds``.
    Found cases: Leduc both player-0 roots locked (log, then drift); Leduc
    "12|"=[1,0] (log_residual_exceeds); Leduc "11|r"=[0,1,0] at 0.5%, tol 2e-5
    (drift_log_residual_exceeds: a dip of the served log residual); Leduc
    "11|cr"=[0,0,1] at 1% (drift_exceeds: the marginal-miss class); Leduc
    "11|r"=[0,1,0] at 0.5%, consecutive 15 (passes every numeric check;
    settings_outside_surveyed). Still not a bound on frequency error.
    """
    if not _within(tol, VALIDATED_STOP_TOL):
        return False, "tol_above_validated"
    if scale != "pot":
        return False, "log_bar_unmeasured_scale"
    if not surveyed:
        return False, "settings_outside_surveyed"
    if not converged:
        return False, "not_converged"
    if not (cert.rows - cert.rows_excluded - cert.rows_locked > 0):
        return False, "no_live_rows"
    if not _within(cert.worst_residual, VALIDATED_STOP_TOL):
        return False, "residual_above_validated_tol"
    if not _within(cert.worst_log_residual * tau, VALIDATED_LOG_RESIDUAL_POT):
        return False, "log_residual_exceeds"
    if drift is None or drift.get("status") != "ran":
        return False, "drift_not_run"
    if not drift["converged"]:
        return False, "drift_not_converged"
    drift_log = float(drift.get("worst_log_residual", math.inf))  # absent: fail closed
    if not _within(drift_log * tau, VALIDATED_LOG_RESIDUAL_POT):
        return False, "drift_log_residual_exceeds"
    if not _within(float(drift["max_row_move"]), VALIDATED_DRIFT_MOVE):
        return False, "drift_exceeds"
    return True, None


def default_beta(tau: float) -> float:
    """The plan's fixed step rule for the pot form: beta = min(0.5, 3 * tau)."""
    return min(0.5, 3.0 * tau)


@dataclass(frozen=True)
class QreParams:
    """Parameters of one agent-QRE solve.

    ``tau`` is the noise: a share of the pot (pot form) or a temperature in
    payoff units (``"bb"`` form). The ``"bb"`` form has no derived step rule,
    so it requires an explicit ``beta``.
    """

    tau: float
    scale: str = "pot"
    tol: float = 0.005
    max_iterations: int = 20_000
    beta: float | None = None
    consecutive: int = 2
    algorithm: str = "plain"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tau) and self.tau > 0.0):
            raise ValueError(f"tau must be finite and > 0; got {self.tau!r}")
        if not (self.tau >= TAU_FLOOR):
            raise ValueError(
                f"tau={self.tau!r} is below the QRE floor {TAU_FLOOR} (no validated "
                "convergence record below it); use the Nash solve"
            )
        if not (self.tau <= TAU_CEIL):
            raise ValueError(
                f"tau={self.tau!r} is above the QRE ceiling {TAU_CEIL} (noise equal "
                "to the whole pot / one payoff unit)"
            )
        if self.scale not in _SCALES:
            raise ValueError(f"scale must be one of {_SCALES}; got {self.scale!r}")
        if not (math.isfinite(self.tol) and self.tol > 0.0):
            raise ValueError(f"tol must be finite and > 0; got {self.tol!r}")
        if self.max_iterations < 1 or self.consecutive < 1:
            raise ValueError("max_iterations and consecutive must be >= 1")
        if self.beta is None and self.scale != "pot":
            raise ValueError("scale='bb' has no default step; pass beta explicitly")
        if self.beta is not None and not (0.0 < self.beta <= 1.0):
            raise ValueError(f"beta must be in (0, 1]; got {self.beta!r}")
        if self.algorithm not in _ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {_ALGORITHMS}; got {self.algorithm!r}"
            )
        if self.algorithm != "plain" and (self.scale != "pot" or self.beta is not None):
            raise ValueError(
                f"algorithm={self.algorithm!r} is validated for the pot form with "
                "its frozen step rule only (scale='pot', beta=None)"
            )

    @property
    def resolved_algorithm(self) -> str:
        """``"plain"`` or ``"anneal"``; ``"auto"`` resolves by ``AUTO_ANNEAL_BELOW_TAU``."""
        if self.algorithm == "auto":
            return "anneal" if self.tau < AUTO_ANNEAL_BELOW_TAU else "plain"
        return self.algorithm

    @property
    def step(self) -> float:
        return default_beta(self.tau) if self.beta is None else float(self.beta)


SURVEYED_CONSECUTIVE = 2
SURVEYED_MAX_ITERATIONS = 20_000
SURVEYED_TAUS = (0.05, 0.02, 0.01, 0.005, 0.0025, 0.001)


def settings_surveyed(
    params: QreParams,
    *,
    custom_start: bool = False,
    custom_scale: bool = False,
    game_surveyed: bool = True,
) -> bool:
    """True iff ``params`` (+ start / scale / game) are the surveyed inputs."""
    auto = "anneal" if params.tau < AUTO_ANNEAL_BELOW_TAU else "plain"
    return (
        params.tol == VALIDATED_STOP_TOL
        and params.consecutive == SURVEYED_CONSECUTIVE
        and params.beta is None
        and params.resolved_algorithm == auto
        and params.max_iterations <= SURVEYED_MAX_ITERATIONS
        and params.tau in SURVEYED_TAUS
        and not custom_start
        and not custom_scale
        and game_surveyed
    )


@dataclass(frozen=True)
class QreCertificate:
    """No-update evaluation of one profile, both players under it.

    ``mean_residual`` weights each row by the probability that play reaches
    it (chance x both players' reach, summed over the row's histories).
    Locked rows (``rows_locked``) are outside every number; ``rows_excluded``
    counts the unlocked rows with no opponent mass. ``worst_log_residual`` is
    the same worst-row residual in log space (nats; see
    ``VALIDATED_LOG_RESIDUAL_POT``).
    """

    worst_residual: float
    mean_residual: float
    rows_excluded: int
    rows: int
    rows_locked: int = 0
    #: Fails closed: a certificate built without it is never validated.
    worst_log_residual: float = math.inf


@dataclass(frozen=True)
class QreResult:
    strategy: dict[str, list[float]]
    log_strategy: dict[str, list[float]]
    iterations: int
    converged: bool
    certificate: QreCertificate
    solution_concept: dict[str, Any]
    #: Conditional action values of every row under the returned profile.
    action_values: dict[str, list[float]] | None = None
    #: Player 0's expected payoff under the returned profile.
    game_value: float | None = None
    #: The drift report (see ``drift_report``); ``None`` when not requested.
    drift: dict[str, Any] | None = None


def pot_scale(game: Game) -> Callable[[Any], float]:
    """The pot-form scale s_r for the built-in toy games.

    Kuhn: 2 antes plus 1 per bet made. Leduc: both players' contributions.
    Both include a bet being faced and exclude a call not yet made.
    """
    if isinstance(game, KuhnPoker):
        return lambda state: 2.0 + float(sum(1 for a in state.history if a == BET))
    if isinstance(game, LeducPoker):
        return lambda state: float(state.pot)
    raise TypeError(
        f"no pot convention for {type(game).__name__}; pass node_scale explicitly"
    )


class _CompiledTree:
    """Breadth-first flat arrays of a 2-player zero-sum game tree.

    Children of a node are contiguous (``first_child``). Per node: the edge
    from its parent is either a chance edge (``edge_logp``, ``edge_prob``) or
    an action edge (``edge_slot`` into the flat action-slot vector,
    ``edge_player``). Action slots of a row are contiguous.
    """

    def __init__(self, game: Game, node_scale: Callable[[Any], float]) -> None:
        if game.num_players != 2:
            raise ValueError("agent QRE reference supports 2-player games only")
        parent: list[int] = [-1]
        depth: list[int] = [0]
        kind: list[int] = []
        u0: list[float] = []
        node_row: list[int] = []
        first_child: list[int] = []
        edge_logp: list[float] = [0.0]
        edge_prob: list[float] = [1.0]
        edge_slot: list[int] = [-1]
        edge_player: list[int] = [-1]
        self.row_keys: list[str] = []
        row_player: list[int] = []
        row_nact: list[int] = []
        row_scale: list[float] = []
        row_of: dict[str, int] = {}
        states = [game.initial_state()]
        i = 0
        while i < len(states):
            s = states[i]
            first_child.append(len(states))
            if game.is_terminal(s):
                u = game.utility(s)
                if abs(float(u[0]) + float(u[1])) > 1e-12:
                    raise ValueError(f"game is not zero-sum at a terminal: {u}")
                kind.append(0)
                u0.append(float(u[0]))
                node_row.append(-1)
            elif game.current_player(s) == -1:
                kind.append(1)
                u0.append(0.0)
                node_row.append(-1)
                for action, prob in game.chance_outcomes(s):
                    if not prob > 0.0:
                        raise ValueError("zero-probability chance outcome")
                    states.append(game.apply(s, action))
                    parent.append(i)
                    depth.append(depth[i] + 1)
                    edge_logp.append(math.log(prob))
                    edge_prob.append(float(prob))
                    edge_slot.append(-1)
                    edge_player.append(-1)
            else:
                p = game.current_player(s)
                key = game.infoset_key(s, p)
                actions = game.legal_actions(s)
                scale = float(node_scale(s))
                if not (math.isfinite(scale) and scale > 0.0):
                    raise ValueError(f"node scale must be finite and > 0 at {key}")
                r = row_of.get(key)
                if r is None:
                    r = len(self.row_keys)
                    row_of[key] = r
                    self.row_keys.append(key)
                    row_player.append(p)
                    row_nact.append(len(actions))
                    row_scale.append(scale)
                elif (row_player[r], row_nact[r], row_scale[r]) != (
                    p,
                    len(actions),
                    scale,
                ):
                    raise ValueError(f"row {key} differs across its histories")
                kind.append(2)
                u0.append(0.0)
                node_row.append(r)
                for a_idx, action in enumerate(actions):
                    states.append(game.apply(s, action))
                    parent.append(i)
                    depth.append(depth[i] + 1)
                    edge_logp.append(0.0)
                    edge_prob.append(1.0)
                    edge_slot.append(-(a_idx + 2))  # resolved to a slot below
                    edge_player.append(p)
            i += 1

        self.row_of = row_of
        self.row_player = np.asarray(row_player, dtype=np.int64)
        self.row_nact = np.asarray(row_nact, dtype=np.int64)
        self.row_offset = np.concatenate([[0], np.cumsum(self.row_nact)[:-1]]).astype(
            np.int64
        )
        self.n_rows = len(self.row_keys)
        self.n_slots = int(self.row_nact.sum())
        self.slot_row = np.repeat(np.arange(self.n_rows), self.row_nact)
        self.slot_scale = np.repeat(np.asarray(row_scale), self.row_nact)
        self.slot_player = self.row_player[self.slot_row]

        self.parent = np.asarray(parent, dtype=np.int64)
        self.kind = np.asarray(kind, dtype=np.int64)
        self.u0 = np.asarray(u0)
        self.node_row = np.asarray(node_row, dtype=np.int64)
        self.first_child = np.asarray(first_child, dtype=np.int64)
        self.edge_logp = np.asarray(edge_logp)
        self.edge_prob = np.asarray(edge_prob)
        self.edge_player = np.asarray(edge_player, dtype=np.int64)
        slot = np.asarray(edge_slot, dtype=np.int64)
        act = slot <= -2
        slot[act] = self.row_offset[self.node_row[self.parent[act]]] + (-slot[act] - 2)
        self.edge_slot = slot
        depth_arr = np.asarray(depth, dtype=np.int64)
        self.levels = [
            np.flatnonzero(depth_arr == d) for d in range(int(depth_arr.max()) + 1)
        ]

        # Per player: (history, action) pairs grouped by slot, for reduceat.
        self.pairs: list[dict[str, np.ndarray]] = []
        for p in (0, 1):
            nodes = np.flatnonzero(
                (self.kind == 2) & (self.row_player[np.maximum(self.node_row, 0)] == p)
            )
            nodes = nodes[np.argsort(self.node_row[nodes], kind="stable")]
            rows = self.node_row[nodes]
            p_rows = np.unique(rows)
            hist_starts = np.searchsorted(rows, p_rows)
            pair_hist: list[np.ndarray] = []
            pair_child: list[np.ndarray] = []
            slot_starts: list[int] = []
            count = 0
            for k, r in enumerate(p_rows):
                lo = hist_starts[k]
                hi = hist_starts[k + 1] if k + 1 < len(p_rows) else len(nodes)
                hist_idx = np.arange(lo, hi)
                for a in range(int(self.row_nact[r])):
                    slot_starts.append(count)
                    pair_hist.append(hist_idx)
                    pair_child.append(self.first_child[nodes[lo:hi]] + a)
                    count += hi - lo
            p_slots = np.concatenate(
                [self.row_offset[r] + np.arange(self.row_nact[r]) for r in p_rows]
            )
            self.pairs.append(
                {
                    "nodes": nodes,
                    "rows": p_rows,
                    "hist_starts": hist_starts,
                    "pair_hist": np.concatenate(pair_hist),
                    "pair_child": np.concatenate(pair_child),
                    "slot_starts": np.asarray(slot_starts, dtype=np.int64),
                    "slots": p_slots,
                }
            )
        self.n_nodes = len(kind)
        self._action_edges: dict[tuple[int, ...], np.ndarray] = {}

    def action_edge_of(self, players: tuple[int, ...]) -> np.ndarray:
        """Mask of nodes whose parent edge is an action of one of ``players``."""
        mask = self._action_edges.get(players)
        if mask is None:
            mask = np.isin(self.edge_player, players) & (self.edge_slot >= 0)
            self._action_edges[players] = mask
        return mask


class LogitAqreSolver:
    """Alternating behavioural MMD to an agent logit QRE (see module docstring).

    ``node_scale(state)`` overrides the per-row scale s_r (required for games
    without a built-in pot convention when ``scale="pot"``).
    ``initial_logits`` maps infoset keys to starting logits (default 0 =
    uniform play, which defines the branch the solver is meant to follow).
    ``locked_strategies`` maps infoset keys to fixed probability vectors
    (node locks; see the module docstring). Entries are validated like the
    DCFR path's, and a key matching no row is refused.
    """

    def __init__(
        self,
        game: Game,
        params: QreParams,
        *,
        node_scale: Callable[[Any], float] | None = None,
        initial_logits: Mapping[str, Sequence[float]] | None = None,
        locked_strategies: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        self.game = game
        self.params = params
        #: A custom start or node scale is outside the surveyed settings.
        self._surveyed = settings_surveyed(
            params,
            custom_start=initial_logits is not None,
            custom_scale=node_scale is not None,
            game_surveyed=type(game) in (KuhnPoker, LeducPoker),
        )
        if node_scale is None:
            node_scale = pot_scale(game) if params.scale == "pot" else (lambda _s: 1.0)
        self.tree = _CompiledTree(game, node_scale)
        self.tau = params.tau
        self.temperature = params.tau * self.tree.slot_scale
        self.beta = params.step
        self.z = np.zeros(self.tree.n_slots)
        if initial_logits is not None:
            for key, vec in initial_logits.items():
                r = self.tree.row_of[key]
                arr = np.asarray(vec, dtype=np.float64)
                if arr.shape != (int(self.tree.row_nact[r]),) or not np.all(
                    np.isfinite(arr)
                ):
                    raise ValueError(
                        f"initial_logits[{key!r}] has the wrong shape or is not finite"
                    )
                off = int(self.tree.row_offset[r])
                self.z[off : off + arr.size] = arr
        self.iterations = 0
        self.in_walk_residuals: list[float] = []
        #: Per sweep in-walk worst LOG residual (nats; instrumentation only).
        self.in_walk_log_residuals: list[float] = []
        self._walk_log_res = 0.0
        self._zero_mass_rows = np.zeros(self.tree.n_rows, dtype=bool)
        self._row_locked = np.zeros(self.tree.n_rows, dtype=bool)
        self._locked_p = np.zeros(self.tree.n_slots)
        if locked_strategies:
            from poker_solver.dcfr import DCFRSolver

            dead = sorted(k for k in locked_strategies if k not in self.tree.row_of)
            if dead:
                raise ValueError(
                    f"locked_strategies contains {len(dead)} key(s) that no infoset "
                    f"of this game ever matched, so the lock(s) would be silently "
                    f"ignored: {dead!r}"
                )
            for key, vec in locked_strategies.items():
                r = self.tree.row_of[key]
                arr = np.asarray(vec, dtype=np.float64)
                DCFRSolver._validate_locked_entry(key, arr, int(self.tree.row_nact[r]))
                off = int(self.tree.row_offset[r])
                self._locked_p[off : off + arr.size] = arr
                self._row_locked[r] = True
        self._locked_slot = self._row_locked[self.tree.slot_row]
        with np.errstate(divide="ignore"):
            self._locked_log = np.log(self._locked_p)

    # ---- row-wise softmax over the flat slot vector ------------------------
    def _log_softmax(self, x: np.ndarray) -> np.ndarray:
        t = self.tree
        m = np.maximum.reduceat(x, t.row_offset)
        lse = m + np.log(np.add.reduceat(np.exp(x - m[t.slot_row]), t.row_offset))
        return x - lse[t.slot_row]

    def log_sigma(self) -> np.ndarray:
        ls = self._log_softmax(self.z)
        if self._row_locked.any():
            ls[self._locked_slot] = self._locked_log[self._locked_slot]
        return ls

    def _sigma(self, log_sigma: np.ndarray) -> np.ndarray:
        """``exp(log_sigma)``, except that locked rows carry ``p`` exactly."""
        sigma = np.exp(log_sigma)
        if self._row_locked.any():
            sigma[self._locked_slot] = self._locked_p[self._locked_slot]
        return sigma

    # ---- one walk -----------------------------------------------------------
    def _values(self, sigma: np.ndarray) -> np.ndarray:
        """Player-0 expected payoff at every node under the profile (bottom-up)."""
        t = self.tree
        v = np.where(t.kind == 0, t.u0, 0.0)
        w = np.where(t.edge_slot >= 0, sigma[np.maximum(t.edge_slot, 0)], t.edge_prob)
        for nodes in reversed(t.levels[1:]):
            contrib = np.bincount(
                t.parent[nodes], weights=w[nodes] * v[nodes], minlength=t.n_nodes
            )
            v = v + contrib
        return v

    def _log_weights(
        self, log_sigma: np.ndarray, players: tuple[int, ...]
    ) -> np.ndarray:
        """log(chance reach x reach of ``players``) at every node (top-down)."""
        t = self.tree
        inc = t.edge_logp.copy()
        on = t.action_edge_of(players)
        inc[on] += log_sigma[t.edge_slot[on]]
        lw = np.zeros(t.n_nodes)
        for nodes in t.levels[1:]:
            lw[nodes] = lw[t.parent[nodes]] + inc[nodes]
        return lw

    def _row_action_values(
        self, numer: np.ndarray, total: np.ndarray, log_max: np.ndarray
    ) -> np.ndarray:
        """Conditional action values from the per-slot weighted sums.

        ``numer`` = sum_h exp(log w_h - log_max) * u(h.a), ``total`` = the same
        without u, both per slot. The conditional value is their ratio; the
        shift ``log_max`` cancels. (Overridden only by the negative control.)
        """
        return numer / total

    def _player_values(
        self, player: int, log_sigma: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (slots, rows, q per slot, zero-mass flag per row) for ``player``."""
        t = self.tree
        pr = t.pairs[player]
        v0 = self._values(self._sigma(log_sigma))
        lw_nodes = self._log_weights(log_sigma, (1 - player,))
        lw = lw_nodes[pr["nodes"]]
        log_max = np.maximum.reduceat(lw, pr["hist_starts"])
        zero_mass = ~np.isfinite(log_max)
        row_pos = np.repeat(
            np.arange(len(pr["rows"])), np.diff(np.append(pr["hist_starts"], len(lw)))
        )
        shift = np.where(zero_mass, 0.0, log_max)[row_pos]
        w_hist = np.where(zero_mass[row_pos], 0.0, np.exp(lw - shift))
        sign = 1.0 if player == 0 else -1.0
        pair_w = w_hist[pr["pair_hist"]]
        numer = np.add.reduceat(
            pair_w * (sign * v0[pr["pair_child"]]), pr["slot_starts"]
        )
        total = np.add.reduceat(pair_w, pr["slot_starts"])
        slot_rowpos = np.searchsorted(pr["rows"], t.slot_row[pr["slots"]])
        safe_total = np.where(zero_mass[slot_rowpos], 1.0, total)
        q = self._row_action_values(
            numer, safe_total, np.where(zero_mass, 0.0, log_max)[slot_rowpos]
        )
        q = np.where(zero_mass[slot_rowpos], 0.0, q)
        return pr["slots"], pr["rows"], q, zero_mass

    def _row_residuals(
        self, slots: np.ndarray, rows: np.ndarray, q: np.ndarray, log_sigma: np.ndarray
    ) -> np.ndarray:
        """Per-row max_a |sigma - softmax(q/T)| for one player's rows."""
        t = self.tree
        resp = np.zeros(t.n_slots)  # other player's rows: unread placeholders
        resp[slots] = q / self.temperature[slots]
        diff = np.abs(np.exp(log_sigma) - np.exp(self._log_softmax(resp)))
        per_row = np.maximum.reduceat(diff, t.row_offset)
        return per_row[rows]

    def _row_log_residuals(
        self, slots: np.ndarray, rows: np.ndarray, q: np.ndarray, log_sigma: np.ndarray
    ) -> np.ndarray:
        """Per-row max_a |log sigma - log softmax(q/T)| (nats) for one player."""
        t = self.tree
        resp = np.zeros(t.n_slots)
        resp[slots] = q / self.temperature[slots]
        with np.errstate(invalid="ignore"):
            diff = np.abs(log_sigma - self._log_softmax(resp))
        per_row = np.maximum.reduceat(diff, t.row_offset)
        return per_row[rows]

    def _update_player(self, player: int) -> float:
        log_sigma = self.log_sigma()
        slots, rows, q, zero_mass = self._player_values(player, log_sigma)
        res = self._row_residuals(slots, rows, q, log_sigma)
        beta = self.beta
        target = self._update_target(player, q)
        new = (1.0 - beta) * self.z[slots] + beta * target / self.temperature[slots]
        zm_slots = zero_mass[np.searchsorted(rows, self.tree.slot_row[slots])]
        upd = ~self._locked_slot[slots]
        self.z[slots[upd]] = np.where(zm_slots, 0.0, new)[upd]
        self._zero_mass_rows[rows] = zero_mass
        keep = ~zero_mass & ~self._row_locked[rows]
        live = res[keep]
        live_log = self._row_log_residuals(slots, rows, q, log_sigma)[keep]
        self._walk_log_res = float(np.max(live_log)) if live_log.size else 0.0
        return float(np.max(live)) if live.size else 0.0

    def _update_target(self, player: int, q: np.ndarray) -> np.ndarray:
        """Values the step moves toward; plain MMD uses this walk's ``q``.

        Alternative update rules override this. The
        fixed point is unchanged whenever the target equals ``q`` at rest.
        """
        return q

    def set_tau(self, tau: float, beta: float | None = None) -> None:
        """Change the noise level in place (annealing). Keeps the iterate."""
        if not (math.isfinite(tau) and tau > 0.0):
            raise ValueError(f"tau must be finite and > 0; got {tau!r}")
        self.tau = float(tau)
        self.temperature = self.tau * self.tree.slot_scale
        self.beta = default_beta(self.tau) if beta is None else float(beta)

    def iterate(self) -> float:
        """One iteration (player 0, then player 1); returns the in-walk worst residual."""
        r0 = self._update_player(0)
        l0 = self._walk_log_res
        r1 = self._update_player(1)
        l1 = self._walk_log_res
        self.iterations += 1
        r = float(np.maximum(r0, r1))  # NaN-propagating, as the Rust tier
        self.in_walk_residuals.append(r)
        self.in_walk_log_residuals.append(float(np.maximum(l0, l1)))
        return r

    # ---- certificate and outputs ---------------------------------------------
    def certificate(self) -> QreCertificate:
        """No-update evaluation of the current profile for both players."""
        return self._certificate_detail()[0]

    def _certificate_detail(self) -> tuple[QreCertificate, np.ndarray, np.ndarray]:
        """(certificate, live-row mask, log reach per row) of the current profile."""
        t = self.tree
        log_sigma = self.log_sigma()
        res_all = np.zeros(t.n_rows)
        log_res_all = np.zeros(t.n_rows)
        excluded = np.zeros(t.n_rows, dtype=bool)
        for player in (0, 1):
            slots, rows, q, zero_mass = self._player_values(player, log_sigma)
            res_all[rows] = self._row_residuals(slots, rows, q, log_sigma)
            log_res_all[rows] = self._row_log_residuals(slots, rows, q, log_sigma)
            excluded[rows] = zero_mass
        log_reach = self._row_log_reach(log_sigma)
        live = ~excluded & ~self._row_locked
        worst = float(np.max(res_all[live])) if live.any() else 0.0
        worst_log = float(np.max(log_res_all[live])) if live.any() else 0.0
        lr_live = log_reach[live]
        if lr_live.size and np.isfinite(np.max(lr_live)):
            wts = np.exp(lr_live - np.max(lr_live))
            mean = float(np.sum(wts * res_all[live]) / np.sum(wts))
        else:
            mean = 0.0
        cert = QreCertificate(
            worst,
            mean,
            int((excluded & ~self._row_locked).sum()),
            t.n_rows,
            int(self._row_locked.sum()),
            worst_log,
        )
        return cert, live, log_reach

    def _row_log_reach(self, log_sigma: np.ndarray) -> np.ndarray:
        """log P(play reaches the row) per row (both players and chance)."""
        t = self.tree
        lw_full = self._log_weights(log_sigma, (0, 1))
        dec = np.flatnonzero(t.kind == 2)
        order = dec[np.argsort(t.node_row[dec], kind="stable")]
        rows_sorted = t.node_row[order]
        starts = np.searchsorted(rows_sorted, np.arange(t.n_rows))
        lr = lw_full[order]
        m = np.maximum.reduceat(lr, starts)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_reach = m + np.log(
                np.add.reduceat(
                    np.exp(lr - np.where(np.isfinite(m), m, 0.0)[rows_sorted]), starts
                )
            )
        return np.asarray(log_reach)

    def action_values(self) -> dict[str, list[float]]:
        """Conditional action values of every row under the current profile."""
        t = self.tree
        log_sigma = self.log_sigma()
        q_all = np.zeros(t.n_slots)
        for player in (0, 1):
            slots, _, q, _ = self._player_values(player, log_sigma)
            q_all[slots] = q
        return self._as_dict(q_all)

    def beliefs(self, key: str) -> np.ndarray:
        """Normalised opponent x chance weights over the histories of row ``key``."""
        t = self.tree
        r = t.row_of[key]
        player = int(t.row_player[r])
        lw = self._log_weights(self.log_sigma(), (1 - player,))
        nodes = np.flatnonzero((t.kind == 2) & (t.node_row == r))
        x = lw[nodes]
        w = np.exp(x - np.max(x))
        return w / np.sum(w)

    def _as_dict(self, flat: np.ndarray) -> dict[str, list[float]]:
        t = self.tree
        return {
            key: [
                float(x)
                for x in flat[t.row_offset[r] : t.row_offset[r] + t.row_nact[r]]
            ]
            for r, key in enumerate(t.row_keys)
        }

    def strategy(self) -> dict[str, list[float]]:
        return self._as_dict(self._sigma(self.log_sigma()))

    def game_value(self) -> float:
        """Player 0's expected payoff under the current profile."""
        return float(self._values(self._sigma(self.log_sigma()))[0])

    def log_strategy(self) -> dict[str, list[float]]:
        return self._as_dict(self.log_sigma())

    def solve(self) -> QreResult:
        """Solve with the requested algorithm; the stamp names the one that ran.

        Always solves and certifies at ``params.tau`` with ``params.step``: a
        ``set_tau`` call made before ``solve()`` is overridden, never stamped.
        """
        p = self.params
        if p.resolved_algorithm == "anneal":
            return self._solve_anneal()
        self.set_tau(p.tau, beta=p.step)
        streak = 0
        converged = False
        while self.iterations < p.max_iterations:
            r = self.iterate()
            streak = streak + 1 if r <= p.tol else 0
            if streak >= p.consecutive:
                cert = self.certificate()
                if cert.worst_residual <= p.tol:
                    converged = True
                    break
                streak = 0
        if not converged:
            cert = self.certificate()
        concept = self._stamp(ALGORITHM_ID, cert, converged, p.step)
        return QreResult(
            strategy=self.strategy(),
            log_strategy=self.log_strategy(),
            iterations=self.iterations,
            converged=converged,
            certificate=cert,
            solution_concept=concept,
            action_values=self.action_values(),
            game_value=self.game_value(),
        )

    def _stamp(
        self, algorithm: str, cert: QreCertificate, converged: bool, beta: float
    ) -> dict[str, Any]:
        """The ``solution_concept`` record; ``tau`` is the noise certified.

        ``meets_validated_stop`` / ``validated_stop_reason``: see
        :func:`validated_stop`; without a drift report it is always False
        (``solve_logit_aqre(drift=True)`` / ``solve_qre`` re-stamp it).
        """
        p = self.params
        if self.tau != p.tau:
            raise RuntimeError(
                f"certificate taken at tau={self.tau}, not the target {p.tau}"
            )
        stamp: dict[str, Any] = {
            "type": SOLUTION_CONCEPT_TYPE,
            "tau": self.tau,
            "scale": p.scale,
            "algorithm": algorithm,
            "algorithm_requested": p.algorithm,
            "beta": beta,
            "tol": p.tol,
            "worst_residual": cert.worst_residual,
            "mean_residual": cert.mean_residual,
            "iterations": self.iterations,
            "converged": converged,
            "consecutive": p.consecutive,
            "worst_log_residual": cert.worst_log_residual,
        }
        stamp["worst_log_residual_pot"] = cert.worst_log_residual * self.tau
        ok, why = validated_stop(
            p.tol, self.tau, p.scale, self._surveyed, converged, cert, None
        )
        stamp["meets_validated_stop"] = ok
        stamp["validated_stop_reason"] = why
        if cert.rows_locked:
            stamp["locked_rows"] = cert.rows_locked
        return stamp

    def _solve_anneal(self) -> QreResult:
        """Start at 16 times the target tau and halve it at each stage.

        Carry the logits from each stage into the next. All stages use
        beta = min(0.5, 3 * tau_k) and the same residual tolerance.
        Intermediate stages require one successful certificate. At the
        target, require ``params.consecutive`` successes in succession.
        The iteration cap covers all stages combined.
        """
        p = self.params
        taus = [p.tau * ANNEAL_START_FACTOR / 2**k for k in range(ANNEAL_STAGES)]
        stages: list[dict[str, float]] = []
        converged = False
        for k, tau_k in enumerate(taus):
            self.set_tau(tau_k)
            start = self.iterations
            need = p.consecutive if k == len(taus) - 1 else 1
            streak = 0
            reached = False
            while self.iterations < p.max_iterations:
                self.iterate()
                if self.certificate().worst_residual <= p.tol:
                    streak += 1
                    if streak >= need:
                        reached = True
                        break
                else:
                    streak = 0
            stages.append({"tau": tau_k, "sweeps": self.iterations - start})
            if not reached:
                break
            converged = k == len(taus) - 1
        self.set_tau(p.tau)  # the certificate is always at the TARGET noise
        cert = self.certificate()
        converged = converged and cert.worst_residual <= p.tol
        concept = self._stamp(ANNEAL_ALGORITHM_ID, cert, converged, self.beta)
        concept["anneal_stages"] = stages
        return QreResult(
            strategy=self.strategy(),
            log_strategy=self.log_strategy(),
            iterations=self.iterations,
            converged=bool(concept["converged"]),
            certificate=cert,
            solution_concept=concept,
            action_values=self.action_values(),
            game_value=self.game_value(),
        )


def solve_logit_aqre(
    game: Game,
    params: QreParams,
    *,
    node_scale: Callable[[Any], float] | None = None,
    initial_logits: Mapping[str, Sequence[float]] | None = None,
    locked_strategies: Mapping[str, Sequence[float]] | None = None,
    drift: bool = False,
) -> QreResult:
    """Solve ``game`` for its agent logit QRE (see module docstring).

    ``drift=True`` attaches :func:`drift_report`: a second solve from scratch
    at ``tol / 10`` (same start, locks and algorithm; for ``anneal`` every
    stage is tightened, not only the last), run only when the ``tol`` solve
    converged. The returned strategy is always the ``tol`` answer.
    """

    def make(p: QreParams) -> LogitAqreSolver:
        return LogitAqreSolver(
            game,
            p,
            node_scale=node_scale,
            initial_logits=initial_logits,
            locked_strategies=locked_strategies,
        )

    solver = make(params)
    result = solver.solve()
    if not drift:
        return result
    if not result.converged:
        report: dict[str, Any] = {
            "status": "not_run",
            "reason": "the tol solve did not converge",
        }
    else:
        fine_tol = params.tol / 10.0
        if not (fine_tol > 0.0):
            report = {
                "status": "not_run",
                "reason": "the tol/10 drift tolerance underflows to 0",
            }
        else:
            fine = make(replace(params, tol=fine_tol))
            report = drift_report(solver, fine, fine.solve())
    ok, why = validated_stop(
        params.tol,
        params.tau,
        params.scale,
        solver._surveyed,
        result.converged,
        result.certificate,
        report,
    )
    stamp = {
        **result.solution_concept,
        "meets_validated_stop": ok,
        "validated_stop_reason": why,
    }
    return replace(result, drift=report, solution_concept=stamp)


def drift_report(
    served: LogitAqreSolver, fine: LogitAqreSolver, fine_result: QreResult
) -> dict[str, Any]:
    """Compare the returned profile with a ``tol / 10`` re-solve.

    Row move = max over actions of |sigma_served - sigma_fine|. ``max_row_move``
    is the largest; ``mean_row_move`` weights rows by the probability of
    reaching them under the SERVED profile. Rows outside the served
    certificate (locked, no opponent mass) are outside both numbers. This is
    the accuracy statement on trees without an oracle; the certificate is not.
    """
    _, live, log_reach = served._certificate_detail()
    t = served.tree
    diff = np.abs(served._sigma(served.log_sigma()) - fine._sigma(fine.log_sigma()))
    moves = np.maximum.reduceat(diff, t.row_offset)[live]
    lr = log_reach[live]
    if lr.size and np.isfinite(np.max(lr)):
        wts = np.exp(lr - np.max(lr))
        mean = float(np.sum(wts * moves) / np.sum(wts))
    else:
        mean = 0.0
    return {
        "status": "ran",
        "tol": fine.params.tol,
        "converged": fine_result.converged,
        "iterations": fine_result.iterations,
        "worst_residual": fine_result.certificate.worst_residual,
        "worst_log_residual": fine_result.certificate.worst_log_residual,
        "max_row_move": float(np.max(moves)) if moves.size else 0.0,
        "mean_row_move": mean,
        "rows": int(moves.size),
    }
