"""Range-vectorized logit QRE on the public betting tree.

The solver stores one row per live private hand at each public decision.
Compare it to ranges.solve_on_game, which expands every compatible deal.
Both share the game rules, solver parameters and certificate format.

``solve(spot, params, locks=None, sweeps=None, drift=False) -> QreVectorResult``

Pass a HoldemSpot with explicit ranges and optional weights. For a
fixed number of plain sweeps use sweeps=N. For a tighter repeat solve
use drift=True. Locked rows retain the supplied action probabilities.

Rows and keys. A row is (decision node, hand of the acting player). Its key
is ``HUNLPoker.infoset_key`` of that state with that hand: the lossless
``<hole>|<board>|<street>|<history>`` format. Legal actions appear in
the order returned by HUNLPoker.legal_actions.

Action values are conditional expected payoffs in BB. Weight each
compatible opponent hand by its prior times reach, then normalize.
The pot includes the bet faced and excludes a pending call.

On the turn the tree can enumerate river betting or use an explicit
check-down leaf. The latter averages the 44 legal rivers for each deal.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from poker_solver.card import Card, card_to_int
from poker_solver.evaluator import evaluate
from poker_solver.hunl import HUNLPoker, HUNLState
from poker_solver.qre import (
    ALGORITHM_ID,
    ANNEAL_ALGORITHM_ID,
    ANNEAL_STAGES,
    ANNEAL_START_FACTOR,
    SOLUTION_CONCEPT_TYPE,
    VALIDATED_DRIFT_MOVE,
    QreCertificate,
    QreParams,
    QreResult,
    _within,
    default_beta,
    validated_stop,
)
from poker_solver.ranges import HoldemSpot, hole_root_state, with_hole

_TERMINAL = 0
_CHANCE = 1
_DECISION = 2
_LEAF = 3  # depth-limited check-down leaf (DepthLimit::Turn)
NEG_INF = -math.inf
_DECK = tuple(Card(r, s) for r in range(2, 15) for s in range(4))


@dataclass(frozen=True)
class QreVectorResult(QreResult):
    """``qre.QreResult`` plus the vector tier's row bookkeeping."""

    rows_underflow: int = 0
    live_rows: frozenset[str] = field(default_factory=frozenset)
    in_walk_residuals: tuple[float, ...] = ()
    in_walk_log_residuals: tuple[float, ...] = ()
    #: Opt-in flow with ``promote``: the record that triggered the promotion.
    drift_before_promotion: dict[str, Any] | None = None


@dataclass
class _Node:
    kind: int
    state: HUNLState
    player: int = -1
    children: list[int] = field(default_factory=list)
    pot_bb: float = 0.0
    #: log of the chance probability along the path (per pair; the same for
    #: every card-disjoint pair alive at the node).
    log_chance: float = 0.0
    #: chance node: the per-pair probability of each child, 1/(52-|board|-4).
    prob: float = 0.0
    #: per player: which hands are alive (hold no board card) at this node.
    alive: tuple[np.ndarray, np.ndarray] | None = None
    #: terminal / leaf payoff: (kind, constants, board key); see _payoff.
    pay: tuple[Any, ...] | None = None


class _Tree:
    """The public tree of a spot (betting, board deals, check-down leaves).

    Per-pair payoffs are NOT stored per terminal (a turn spot has thousands of
    terminals): fold terminals are two constants; showdowns and check-down
    leaves keep the per-pair outcome matrices once per board, and the chip
    constants per terminal.
    """

    def __init__(self, spot: HoldemSpot) -> None:
        self.spot = spot
        cfg = spot.config
        self.game = HUNLPoker(cfg)
        self.hands = (list(spot.hands[0]), list(spot.hands[1]))
        self.hand_cards = (
            [frozenset(h) for h in self.hands[0]],
            [frozenset(h) for h in self.hands[1]],
        )
        n0, n1 = len(self.hands[0]), len(self.hands[1])
        w0 = np.array([spot.weight(0, i) for i in range(n0)], dtype=np.float64)
        w1 = np.array([spot.weight(1, j) for j in range(n1)], dtype=np.float64)
        compat = np.array(
            [[not (a & b) for b in self.hand_cards[1]] for a in self.hand_cards[0]],
            dtype=bool,
        )
        prior = np.where(compat, w0[:, None] * w1[None, :], 0.0)
        with np.errstate(divide="ignore"):
            self.log_prior = np.log(prior)  # (n0, n1); -inf off-support
        self.prior = prior
        self.nodes: list[_Node] = []
        self._showdown: dict[tuple[Card, ...], tuple[np.ndarray, np.ndarray]] = {}
        self._checkdown: dict[
            tuple[Card, ...], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        root = hole_root_state(spot)
        self.root = self._build(root, 0.0)
        self.keys: dict[int, list[str | None]] = {}
        for n, node in enumerate(self.nodes):
            if node.kind == _DECISION:
                p = node.player
                assert node.alive is not None
                self.keys[n] = [
                    self.game.infoset_key(with_hole(node.state, p, h), p)
                    if node.alive[p][i]
                    else None
                    for i, h in enumerate(self.hands[p])
                ]
        self.decisions = [n for n, nd in enumerate(self.nodes) if nd.kind == _DECISION]

    def _alive(self, board: tuple[Card, ...]) -> tuple[np.ndarray, np.ndarray]:
        b = set(board)
        return (
            np.array([not (c & b) for c in self.hand_cards[0]], dtype=bool),
            np.array([not (c & b) for c in self.hand_cards[1]], dtype=bool),
        )

    def _build(self, state: HUNLState, log_chance: float) -> int:
        n = len(self.nodes)
        game = self.game
        node = _Node(
            _TERMINAL, state, log_chance=log_chance, alive=self._alive(state.board)
        )
        self.nodes.append(node)
        if game.is_terminal(state):
            node.pay = self._terminal_pay(state)
            return n
        p = game.current_player(state)
        if p == -1:
            if (
                self.spot.depth_limit
                and len(state.board) == 4
                and not any(state.all_in)
            ):
                node.kind = _LEAF
                node.pay = self._leaf_pay(state)
                return n
            node.kind = _CHANCE
            on_board = set(state.board)
            dealable = [c for c in _DECK if c not in on_board]
            node.prob = 1.0 / (len(dealable) - 4)
            lc = log_chance + math.log(node.prob)
            for c in dealable:
                node.children.append(self._build(game.apply(state, card_to_int(c)), lc))
            return n
        node.kind = _DECISION
        node.player = p
        node.pot_bb = self._pot_bb(state)
        for a in game.legal_actions(state):
            node.children.append(self._build(game.apply(state, a), log_chance))
        return n

    @staticmethod
    def _pot_bb(state: HUNLState) -> float:
        cfg = state.config
        cs = (state.contributions[0] - cfg.initial_contributions[0]) + (
            state.contributions[1] - cfg.initial_contributions[1]
        )
        return (cfg.initial_pot + cs) / cfg.big_blind

    @staticmethod
    def _chips(state: HUNLState) -> tuple[float, float, float, float]:
        cfg = state.config
        cs0 = state.contributions[0] - cfg.initial_contributions[0]
        cs1 = state.contributions[1] - cfg.initial_contributions[1]
        return (
            float(cs0),
            float(cs1),
            float(cfg.initial_pot + cs0 + cs1),
            float(cfg.big_blind),
        )

    def _terminal_pay(self, state: HUNLState) -> tuple[Any, ...]:
        cs0, cs1, pot, bb = self._chips(state)
        if state.folded[0]:
            return ("const", -cs0 / bb, (pot - cs1) / bb)
        if state.folded[1]:
            return ("const", (pot - cs0) / bb, -cs1 / bb)
        board = tuple(state.board)
        if board not in self._showdown:
            self._showdown[board] = self._outcomes(board)
        return ("showdown", board, cs0, cs1, pot, bb)

    def _outcomes(self, board: tuple[Card, ...]) -> tuple[np.ndarray, np.ndarray]:
        """(p0 wins, tie) indicator matrices on a full board (alive pairs only).

        Hand strengths (``evaluate`` tuples, compared lexicographically) are
        mapped to their rank among the distinct values, so the comparison is
        exact and vectorised.
        """
        b = list(board)
        a0, a1 = self._alive(board)
        r0 = [
            evaluate(list(h) + b) if a0[i] else None
            for i, h in enumerate(self.hands[0])
        ]
        r1 = [
            evaluate(list(h) + b) if a1[j] else None
            for j, h in enumerate(self.hands[1])
        ]
        order = {
            v: k for k, v in enumerate(sorted({x for x in r0 + r1 if x is not None}))
        }
        i0 = np.array([order[x] if x is not None else -1 for x in r0])
        i1 = np.array([order[y] if y is not None else -1 for y in r1])
        alive = a0[:, None] & a1[None, :]
        win = np.where(alive & (i0[:, None] > i1[None, :]), 1.0, 0.0)
        tie = np.where(alive & (i0[:, None] == i1[None, :]), 1.0, 0.0)
        return win, tie

    def _leaf_pay(self, state: HUNLState) -> tuple[Any, ...]:
        """Check-down leaf: per pair, the fractions of the legal rivers (not on
        the 4-card board, in neither hand) won by p0, tied, lost."""
        cs0, cs1, pot, bb = self._chips(state)
        board = tuple(state.board)
        if board not in self._checkdown:
            on_board = set(board)
            win = np.zeros(self.prior.shape)
            tie = np.zeros(self.prior.shape)
            cnt = np.zeros(self.prior.shape)
            for c in _DECK:
                if c in on_board:
                    continue
                w, t = self._outcomes(board + (c,))
                a0, a1 = self._alive(board + (c,))
                m = a0[:, None] & a1[None, :]
                win += w
                tie += t
                cnt += m
            with np.errstate(invalid="ignore", divide="ignore"):
                fw = np.where(cnt > 0, win / cnt, 0.0)
                ft = np.where(cnt > 0, tie / cnt, 0.0)
            self._checkdown[board] = (fw, ft, cnt)
        return ("leaf", board, cs0, cs1, pot, bb)

    def payoff(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Pairwise payoffs in big blinds at a terminal or check-down leaf."""
        pay = self.nodes[n].pay
        assert pay is not None
        shape = self.prior.shape
        if pay[0] == "const":
            return np.full(shape, pay[1]), np.full(shape, pay[2])
        _, board, cs0, cs1, pot, bb = pay
        if pay[0] == "showdown":
            win, tie = self._showdown[board]
        else:
            win, tie, _ = self._checkdown[board]
        lose = 1.0 - win - tie
        u0 = (
            win * ((pot - cs0) / bb) + lose * (-cs0 / bb) + tie * ((pot / 2 - cs0) / bb)
        )
        u1 = (
            win * (-cs1 / bb) + lose * ((pot - cs1) / bb) + tie * ((pot / 2 - cs1) / bb)
        )
        return u0, u1


def _log_softmax_rows(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    return x - (m + np.log(np.sum(np.exp(x - m), axis=1, keepdims=True)))


class VectorQreSolver:
    """Alternating MMD to the agent logit QRE in hand-vector form (see module docstring)."""

    def __init__(
        self,
        spot: HoldemSpot,
        params: QreParams,
        *,
        locks: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        self.tree = t = _Tree(spot)
        self.params = params
        self.tau = params.tau
        self.beta = params.step
        n_h = (len(t.hands[0]), len(t.hands[1]))
        self.z: dict[int, np.ndarray] = {
            n: np.zeros((n_h[t.nodes[n].player], len(t.nodes[n].children)))
            for n in t.decisions
        }
        self.lock_mask: dict[int, np.ndarray] = {
            n: np.zeros(n_h[t.nodes[n].player], dtype=bool) for n in t.decisions
        }
        self.lock_p: dict[int, np.ndarray] = {
            n: np.zeros_like(self.z[n]) for n in t.decisions
        }
        if locks:
            from poker_solver.dcfr import DCFRSolver

            where = {
                k: (n, i)
                for n in t.decisions
                for i, k in enumerate(t.keys[n])
                if k is not None
            }
            dead = sorted(k for k in locks if k not in where)
            if dead:
                raise ValueError(
                    f"locked_strategies contains {len(dead)} key(s) that no row of this "
                    f"spot matched, so the lock(s) would be silently ignored: {dead!r}"
                )
            for k, vec in locks.items():
                n, i = where[k]
                arr = np.asarray(vec, dtype=np.float64)
                DCFRSolver._validate_locked_entry(k, arr, self.z[n].shape[1])
                self.lock_mask[n][i] = True
                self.lock_p[n][i] = arr
        self.iterations = 0
        self.in_walk_residuals: list[float] = []
        self.in_walk_log_residuals: list[float] = []

    # ---- profile -------------------------------------------------------------
    def set_tau(self, tau: float, beta: float | None = None) -> None:
        if not (math.isfinite(tau) and tau > 0.0):
            raise ValueError(f"tau must be finite and > 0; got {tau!r}")
        self.tau = float(tau)
        self.beta = default_beta(self.tau) if beta is None else float(beta)

    def _temperature(self, n: int) -> float:
        node = self.tree.nodes[n]
        return self.tau * (node.pot_bb if self.params.scale == "pot" else 1.0)

    def log_sigma(self) -> dict[int, np.ndarray]:
        out = {}
        for n in self.tree.decisions:
            ls = _log_softmax_rows(self.z[n])
            m = self.lock_mask[n]
            if m.any():
                with np.errstate(divide="ignore"):
                    ls[m] = np.log(self.lock_p[n][m])
            out[n] = ls
        return out

    def _sigma(self, ls: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        out = {}
        for n, v in ls.items():
            s = np.exp(v)
            m = self.lock_mask[n]
            if m.any():
                s[m] = self.lock_p[n][m]
            out[n] = s
        return out

    # ---- one walk ------------------------------------------------------------
    def _log_reach(self, ls: dict[int, np.ndarray]) -> tuple[list[Any], list[Any]]:
        """Per-node own log reach of each player's hands (top-down; chance passes)."""
        t = self.tree
        l0: list[Any] = [None] * len(t.nodes)
        l1: list[Any] = [None] * len(t.nodes)
        l0[t.root] = np.zeros(len(t.hands[0]))
        l1[t.root] = np.zeros(len(t.hands[1]))
        for n, nd in enumerate(t.nodes):  # pre-order: parents first
            for a, c in enumerate(nd.children):
                if nd.kind == _DECISION and nd.player == 0:
                    l0[c], l1[c] = l0[n] + ls[n][:, a], l1[n]
                elif nd.kind == _DECISION:
                    l0[c], l1[c] = l0[n], l1[n] + ls[n][:, a]
                else:
                    l0[c], l1[c] = l0[n], l1[n]
        return l0, l1

    def _belief_logw(
        self, n: int, player: int, l0: list[Any], l1: list[Any]
    ) -> np.ndarray:
        """Log weights over opponent hands for each of ``player``'s hands at node n."""
        t = self.tree
        a0, a1 = t.nodes[n].alive  # type: ignore[misc]
        with np.errstate(divide="ignore"):
            alive_pair = np.log((a0[:, None] & a1[None, :]).astype(np.float64))
        if player == 0:
            return t.log_prior + alive_pair + l1[n][None, :]
        return (t.log_prior + alive_pair).T + l0[n][None, :]

    def _player_q(
        self, player: int, ls: dict[int, np.ndarray]
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Conditional action values and zero-mass flags of ``player``'s rows.

        One depth-first walk: per-pair values are computed bottom-up and freed
        as soon as the parent has used them.
        """
        t = self.tree
        sig = self._sigma(ls)
        l0, l1 = self._log_reach(ls)
        q: dict[int, np.ndarray] = {}
        zm: dict[int, np.ndarray] = {}

        def rec(n: int) -> tuple[np.ndarray, np.ndarray]:
            nd = t.nodes[n]
            if nd.kind in (_TERMINAL, _LEAF):
                return t.payoff(n)
            if nd.kind == _CHANCE:
                acc0 = np.zeros_like(t.prior)
                acc1 = np.zeros_like(t.prior)
                for c in nd.children:
                    v0c, v1c = rec(c)
                    a0, a1 = t.nodes[c].alive  # type: ignore[misc]
                    m = (a0[:, None] & a1[None, :]) * nd.prob
                    acc0 = acc0 + m * v0c
                    acc1 = acc1 + m * v1c
                return acc0, acc1
            vals = [rec(c) for c in nd.children]
            if nd.player == player:
                logw = self._belief_logw(n, player, l0, l1)
                mx = np.max(logw, axis=1)
                zero = ~np.isfinite(mx)
                shift = np.where(zero, 0.0, mx)
                w = np.where(zero[:, None], 0.0, np.exp(logw - shift[:, None]))
                tot = np.sum(w, axis=1)
                safe = np.where(zero, 1.0, tot)
                qa = np.empty((w.shape[0], len(nd.children)))
                for a, (v0c, v1c) in enumerate(vals):
                    u = v0c if player == 0 else v1c.T
                    qa[:, a] = self._row_value(n, w, u, safe, shift)
                qa[zero] = 0.0
                q[n], zm[n] = qa, zero
            s = sig[n]
            acc0 = np.zeros_like(t.prior)
            acc1 = np.zeros_like(t.prior)
            for a, (v0c, v1c) in enumerate(vals):
                wa = s[:, a][:, None] if nd.player == 0 else s[:, a][None, :]
                acc0 = acc0 + wa * v0c
                acc1 = acc1 + wa * v1c
            return acc0, acc1

        self._root_values = rec(t.root)
        return q, zm

    def _row_value(
        self, n: int, w: np.ndarray, u: np.ndarray, safe: np.ndarray, shift: np.ndarray
    ) -> np.ndarray:
        """Conditional value per row: ``sum_v w u / sum_v w``.

        ``w = exp(log weight - shift)`` per row. Overridden by the
        negative control (the un-normalised, counterfactual value).
        """
        return np.sum(w * u, axis=1) / safe

    def _residuals(
        self, n: int, q: np.ndarray, ls_n: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        resp = _log_softmax_rows(q / self._temperature(n))
        with np.errstate(invalid="ignore"):
            pr = np.max(np.abs(np.exp(ls_n) - np.exp(resp)), axis=1)
            lr = np.max(np.abs(ls_n - resp), axis=1)
        return pr, lr

    def _alive_rows(self, n: int) -> np.ndarray:
        nd = self.tree.nodes[n]
        return nd.alive[nd.player]  # type: ignore[index]

    def _update_player(self, player: int) -> tuple[float, float]:
        ls = self.log_sigma()
        q, zm = self._player_q(player, ls)
        worst: list[float] = []
        worst_log: list[float] = []
        for n, qa in q.items():
            pr, lr = self._residuals(n, qa, ls[n])
            new = (1.0 - self.beta) * self.z[n] + self.beta * qa / self._temperature(n)
            new[zm[n]] = 0.0
            upd = self._alive_rows(n) & ~self.lock_mask[n]
            self.z[n][upd] = new[upd]
            live = upd & ~zm[n]
            if live.any():
                worst.append(float(np.max(pr[live])))
                worst_log.append(float(np.max(lr[live])))
        if any(math.isnan(x) for x in worst + worst_log):  # NaN fails closed
            return math.nan, math.nan
        return (max(worst) if worst else 0.0), (max(worst_log) if worst_log else 0.0)

    def iterate(self) -> float:
        r0, l0 = self._update_player(0)
        r1, l1 = self._update_player(1)
        self.iterations += 1
        r = float(np.maximum(r0, r1))
        self.in_walk_residuals.append(r)
        self.in_walk_log_residuals.append(float(np.maximum(l0, l1)))
        return r

    # ---- certificate -----------------------------------------------------------
    def _certificate_detail(
        self,
    ) -> tuple[QreCertificate, dict[str, bool], dict[str, float]]:
        """(certificate, live flag per key, log reach per key) of the current profile."""
        t = self.tree
        ls = self.log_sigma()
        l0, l1 = self._log_reach(ls)
        live: dict[str, bool] = {}
        log_reach: dict[str, float] = {}
        res_live: list[float] = []
        log_res_live: list[float] = []
        lr_live: list[float] = []
        rows = excluded = locked = 0
        for player in (0, 1):
            q, zm = self._player_q(player, ls)
            for n, qa in q.items():
                pr, lres = self._residuals(n, qa, ls[n])
                own = l0[n] if player == 0 else l1[n]
                hist = (
                    self._belief_logw(n, player, l0, l1)
                    + own[:, None]
                    + t.nodes[n].log_chance
                )
                m = np.max(hist, axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rr = m + np.log(
                        np.sum(
                            np.exp(hist - np.where(np.isfinite(m), m, 0.0)[:, None]),
                            axis=1,
                        )
                    )
                for i, key in enumerate(t.keys[n]):
                    if key is None:  # dead hand: not a row
                        continue
                    rows += 1
                    lk = bool(self.lock_mask[n][i])
                    ex = bool(zm[n][i])
                    locked += lk
                    excluded += ex and not lk
                    is_live = not lk and not ex
                    live[key] = is_live
                    log_reach[key] = float(rr[i])
                    if is_live:
                        res_live.append(float(pr[i]))
                        log_res_live.append(float(lres[i]))
                        lr_live.append(float(rr[i]))
        worst = float(np.max(res_live)) if res_live else 0.0
        worst_log = float(np.max(log_res_live)) if log_res_live else 0.0
        lrl = np.asarray(lr_live)
        if lrl.size and np.isfinite(np.max(lrl)):
            wts = np.exp(lrl - np.max(lrl))
            mean = float(np.sum(wts * np.asarray(res_live)) / np.sum(wts))
        else:
            mean = 0.0
        return (
            QreCertificate(worst, mean, excluded, rows, locked, worst_log),
            live,
            log_reach,
        )

    def certificate(self) -> QreCertificate:
        return self._certificate_detail()[0]

    # ---- outputs -----------------------------------------------------------------
    def _rows(self, per_node: dict[int, np.ndarray]) -> dict[str, list[float]]:
        out = {}
        for n in self.tree.decisions:
            for i, key in enumerate(self.tree.keys[n]):
                if key is not None:
                    out[key] = [float(x) for x in per_node[n][i]]
        return out

    def action_values(self) -> dict[str, list[float]]:
        ls = self.log_sigma()
        q: dict[int, np.ndarray] = {}
        for player in (0, 1):
            q.update(self._player_q(player, ls)[0])
        return self._rows(q)

    def game_value(self) -> float:
        t = self.tree
        self._player_q(0, self.log_sigma())
        v0 = self._root_values[0]
        return float(np.sum(t.prior * v0) / np.sum(t.prior))

    def strategy(self) -> dict[str, list[float]]:
        return self._rows(self._sigma(self.log_sigma()))

    def log_strategy(self) -> dict[str, list[float]]:
        return self._rows(self.log_sigma())

    def _stamp(
        self, algorithm: str, cert: QreCertificate, converged: bool, beta: float
    ) -> dict[str, Any]:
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
            "worst_log_residual_pot": cert.worst_log_residual * self.tau,
        }
        ok, why = validated_stop(p.tol, self.tau, p.scale, False, converged, cert, None)
        stamp["meets_validated_stop"] = ok
        stamp["validated_stop_reason"] = why
        if cert.rows_locked:
            stamp["locked_rows"] = cert.rows_locked
        return stamp

    def _result(
        self, converged: bool, cert: QreCertificate, stamp: dict[str, Any]
    ) -> QreVectorResult:
        _, live, _ = self._certificate_detail()
        return QreVectorResult(
            strategy=self.strategy(),
            log_strategy=self.log_strategy(),
            iterations=self.iterations,
            converged=converged,
            certificate=cert,
            solution_concept=stamp,
            action_values=self.action_values(),
            game_value=self.game_value(),
            rows_underflow=0,
            live_rows=frozenset(k for k, v in live.items() if v),
            in_walk_residuals=tuple(self.in_walk_residuals),
            in_walk_log_residuals=tuple(self.in_walk_log_residuals),
        )

    # ---- solves --------------------------------------------------------------------
    def solve(self) -> QreVectorResult:
        """Plain or annealed updates with the same stop rule as the scalar solver (``qre.LogitAqreSolver.solve``)."""
        p = self.params
        if p.resolved_algorithm == "anneal":
            return self._solve_anneal()
        self.set_tau(p.tau, beta=p.step)
        streak = 0
        converged = False
        cert = None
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
        assert cert is not None
        return self._result(
            converged, cert, self._stamp(ALGORITHM_ID, cert, converged, p.step)
        )

    def _solve_anneal(self) -> QreVectorResult:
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
        self.set_tau(p.tau)
        cert = self.certificate()
        converged = converged and cert.worst_residual <= p.tol
        stamp = self._stamp(ANNEAL_ALGORITHM_ID, cert, converged, self.beta)
        stamp["anneal_stages"] = stages
        return self._result(converged, cert, stamp)

    def run_fixed_sweeps(self, sweeps: int) -> QreVectorResult:
        """Exactly ``sweeps`` plain sweeps; no stop rule, no stamp."""
        p = self.params
        self.set_tau(p.tau, beta=p.step)
        for _ in range(sweeps):
            self.iterate()
        return self._result(False, self.certificate(), {})

    # Optional temperature ladder and continuation checks.
    def ladder_step(self, tau_k: float) -> float:
        p = self.params
        assert p.beta is not None, "ladder needs beta"
        return p.beta / p.tau * tau_k

    def run_ladder_fixed_sweeps(
        self, rungs: Sequence[float], sweeps: int
    ) -> QreVectorResult:
        """Exactly ``sweeps`` sweeps per rung at that rung's step."""
        p = self.params
        for tk in rungs:
            self.set_tau(tk, beta=self.ladder_step(tk))
            for _ in range(sweeps):
                self.iterate()
        self.set_tau(p.tau, beta=p.step)
        return self._result(False, self.certificate(), {})

    def _plain_rung(self, tol: float) -> tuple[bool, QreCertificate]:
        """Apply the ordinary stopping criterion at this temperature."""
        p = self.params
        streak = 0
        while self.iterations < p.max_iterations:
            r = self.iterate()
            streak = streak + 1 if r <= tol else 0
            if streak >= p.consecutive:
                c = self.certificate()
                if c.worst_residual <= tol:
                    return True, c
                streak = 0
        return False, self.certificate()

    def _snapshot(self) -> dict[int, np.ndarray]:
        return {n: v.copy() for n, v in self.z.items()}

    def _compare(
        self, a: tuple, b: tuple, tol: float, converged: bool
    ) -> dict[str, Any]:
        """Drift record of stop ``b`` against the served stop ``a`` (rows live at ``a``)."""
        _, (_, live, log_reach), za = a
        it_b, (cert_b, _, _), zb = b
        t = self.tree
        moves: list[float] = []
        lrs: list[float] = []
        for n in t.decisions:
            sa = np.exp(_log_softmax_rows(za[n]))
            sb = np.exp(_log_softmax_rows(zb[n]))
            for i, key in enumerate(t.keys[n]):
                if key is not None and live.get(key):
                    moves.append(float(np.max(np.abs(sa[i] - sb[i]))))
                    lrs.append(log_reach[key])
        mv = np.asarray(moves)
        lr = np.asarray(lrs)
        if lr.size and np.isfinite(np.max(lr)):
            wts = np.exp(lr - np.max(lr))
            mean = float(np.sum(wts * mv) / np.sum(wts))
        else:
            mean = 0.0
        return {
            "status": "ran",
            "tol": tol,
            "converged": converged,
            "iterations": it_b,
            "worst_residual": cert_b.worst_residual,
            "worst_log_residual": cert_b.worst_log_residual,
            "max_row_move": float(np.max(mv)) if mv.size else 0.0,
            "mean_row_move": mean,
            "rows": int(mv.size),
        }

    def _plain_continued(self, promote: bool) -> dict[str, Any]:
        """One loop, one streak per threshold (tol, tol/10, tol/100 with ``promote``).

        Leaves the served point's z (and the iteration count and in-walk lists
        cut at the served sweep) on the solver.
        """
        p = self.params
        thr = (p.tol, p.tol / 10.0, p.tol / 100.0)
        n_thr = 3 if promote else 2
        streak = [0, 0, 0]
        done = [False, False, False]
        pts: list[tuple | None] = [None, None, None]
        s_idx, c_idx = 0, 1
        tol_stop = None
        drift_before = drift = None
        finished = False
        while not finished and self.iterations < p.max_iterations:
            r = self.iterate()
            here = None
            stopped = [False, False, False]
            for k in range(n_thr):
                if done[k]:
                    continue
                streak[k] = streak[k] + 1 if r <= thr[k] else 0
                if streak[k] >= p.consecutive:
                    if here is None:
                        here = self._certificate_detail()
                    if here[0].worst_residual <= thr[k]:
                        stopped[k] = done[k] = True
                    else:
                        streak[k] = 0
            if not any(stopped):
                continue
            z = self._snapshot()
            for k in range(n_thr):
                if stopped[k]:
                    pts[k] = (self.iterations, here, z)
            if stopped[0]:
                tol_stop = (self.iterations, here[0])
            while not finished:
                if pts[s_idx] is None or pts[c_idx] is None:
                    break
                rec = self._compare(pts[s_idx], pts[c_idx], thr[c_idx], True)
                if promote and drift_before is None and _drift_moved(rec):
                    drift_before = rec
                    pts[s_idx] = None
                    s_idx, c_idx = 1, 2
                else:
                    drift = rec
                    finished = True
        if not finished:
            if pts[s_idx] is None:
                return {
                    "converged": False,
                    "cert": self.certificate(),
                    "tol_stop": tol_stop,
                    "drift": {
                        "status": "not_run",
                        "reason": "the tol solve did not converge",
                    },
                    "drift_before": None,
                }
            b = (self.iterations, self._certificate_detail(), self._snapshot())
            drift = self._compare(pts[s_idx], b, thr[c_idx], False)
        it, (cert, _, _), z = pts[s_idx]
        self.z = z
        self.iterations = it
        del self.in_walk_residuals[it:]
        del self.in_walk_log_residuals[it:]
        return {
            "converged": True,
            "cert": cert,
            "tol_stop": tol_stop,
            "drift": drift,
            "drift_before": drift_before,
        }

    def solve_flow(
        self, ladder: Sequence[float] | None, cont: bool, promote: bool
    ) -> tuple[QreVectorResult, dict[str, Any] | None, dict[str, Any] | None]:
        """Ladder and/or continuation drift: (result, drift record or None, pre-promotion record)."""
        p = self.params
        stages: list[dict[str, Any]] | None = None
        co = None
        if ladder is None:
            self.set_tau(p.tau, beta=p.step)
            co = self._plain_continued(promote)
            converged, cert = co["converged"], co["cert"]
            algorithm = ALGORITHM_ID
        else:
            stages = []
            all_conv = True
            last = None
            for i, tk in enumerate(ladder):
                start = self.iterations
                self.set_tau(tk, beta=self.ladder_step(tk))
                if cont and i == len(ladder) - 1:
                    co = self._plain_continued(promote)
                    c, cert_k = co["converged"], co["cert"]
                    stop_it = self.iterations  # the served point
                else:
                    c, cert_k = self._plain_rung(p.tol)
                    stop_it = self.iterations
                stages.append({"tau": tk, "sweeps": stop_it - start})
                all_conv = all_conv and c
                last = cert_k
                if not c:
                    break
            self.set_tau(p.tau, beta=p.step)
            cert = last if (all_conv and last is not None) else self.certificate()
            converged = (
                all_conv and len(stages) == len(ladder) and cert.worst_residual <= p.tol
            )
            algorithm = LADDER_ALGORITHM_ID
        self.set_tau(p.tau, beta=p.step)
        stamp = self._stamp(algorithm, cert, converged, p.step)
        if stages is not None:
            stamp["ladder_stages"] = stages
        self.tol_stop_iterations = (
            co["tol_stop"][0] if (co and co["tol_stop"]) else None
        )
        res = self._result(converged, cert, stamp)
        if not cont:
            return res, None, None
        if co is None:  # a rung before the last did not converge
            return (
                res,
                {"status": "not_run", "reason": "the tol solve did not converge"},
                None,
            )
        return res, co["drift"], co["drift_before"]


def solve(
    spot: HoldemSpot,
    params: QreParams,
    locks: Mapping[str, Sequence[float]] | None = None,
    sweeps: int | None = None,
    drift: bool = False,
    *,
    drift_form: str = "scratch",
    ladder: Sequence[float] | None = None,
    promote: bool = False,
    ladder_surveyed: bool = False,
) -> QreVectorResult:
    """Solve with an optional temperature ladder and a drift check.
    A ladder needs params.beta. Promotion needs drift_form="continue".
    """
    if drift_form != "scratch" or ladder is not None or promote:
        return _solve_flow(
            spot,
            params,
            locks,
            sweeps,
            drift,
            drift_form,
            ladder,
            promote,
            ladder_surveyed,
        )
    if sweeps is not None:
        if drift:
            raise ValueError(
                "sweeps= is a fixed-sweep diagnostic: it runs no drift check"
            )
        if params.resolved_algorithm != "plain":
            raise ValueError(
                "sweeps= runs plain MMD only; the algorithm resolves to anneal"
            )
        if not (isinstance(sweeps, int) and sweeps >= 0):
            raise ValueError(f"sweeps must be an int >= 0; got {sweeps!r}")
        return VectorQreSolver(spot, params, locks=locks).run_fixed_sweeps(sweeps)
    solver = VectorQreSolver(spot, params, locks=locks)
    res = solver.solve()
    if not drift:
        return res
    from dataclasses import replace

    if not res.converged:
        report: dict[str, Any] = {
            "status": "not_run",
            "reason": "the tol solve did not converge",
        }
    elif not (params.tol / 10.0 > 0.0):
        report = {
            "status": "not_run",
            "reason": "the tol/10 drift tolerance underflows to 0",
        }
    else:
        fine = VectorQreSolver(
            spot, replace(params, tol=params.tol / 10.0), locks=locks
        )
        fine_res = fine.solve()
        _, live, log_reach = solver._certificate_detail()
        keys = [k for k, v in live.items() if v]
        moves = np.array(
            [
                max(abs(a - b) for a, b in zip(res.strategy[k], fine_res.strategy[k]))
                for k in keys
            ]
        )
        lr = np.array([log_reach[k] for k in keys])
        if lr.size and np.isfinite(np.max(lr)):
            wts = np.exp(lr - np.max(lr))
            mean = float(np.sum(wts * moves) / np.sum(wts))
        else:
            mean = 0.0
        report = {
            "status": "ran",
            "tol": params.tol / 10.0,
            "converged": fine_res.converged,
            "iterations": fine_res.iterations,
            "worst_residual": fine_res.certificate.worst_residual,
            "worst_log_residual": fine_res.certificate.worst_log_residual,
            "max_row_move": float(np.max(moves)) if moves.size else 0.0,
            "mean_row_move": mean,
            "rows": int(moves.size),
        }
    ok, why = validated_stop(
        params.tol,
        params.tau,
        params.scale,
        False,
        res.converged,
        res.certificate,
        report,
    )
    stamp = {
        **res.solution_concept,
        "meets_validated_stop": ok,
        "validated_stop_reason": why,
    }
    return replace(res, drift=report, solution_concept=stamp)


LADDER_ALGORITHM_ID = "mmd_ladder_v1"


def _drift_moved(rec: dict[str, Any]) -> bool:
    """``drift_moved``: the compared leg converged and its move fails the drift bar."""
    return bool(
        rec.get("status") == "ran"
        and rec["converged"]
        and not _within(rec["max_row_move"], VALIDATED_DRIFT_MOVE)
    )


def _solve_flow(
    spot: HoldemSpot,
    params: QreParams,
    locks: Mapping[str, Sequence[float]] | None,
    sweeps: int | None,
    drift: bool,
    drift_form: str,
    ladder: Sequence[float] | None,
    promote: bool,
    ladder_surveyed: bool = False,
) -> QreVectorResult:
    from dataclasses import replace

    if drift_form not in ("scratch", "continue"):
        raise ValueError(
            f"drift_form must be one of ('scratch', 'continue'); got {drift_form!r}"
        )
    if params.resolved_algorithm != "plain":
        raise ValueError(
            "ladder=, drift_form='continue' and promote run plain MMD only"
        )
    if promote and drift_form != "continue":
        raise ValueError("promote needs drift_form='continue'")
    if promote and not (params.tol / 100.0 > 0.0):
        raise ValueError("promote needs tol/100 > 0 (it underflows to 0 here)")
    if drift_form == "continue" and not drift:
        raise ValueError("drift_form='continue' is a drift form; pass drift=True")
    if ladder is not None:
        if params.beta is None:
            raise ValueError("ladder= needs beta")
        if not ladder or ladder[-1] != params.tau:
            raise ValueError("the ladder's last noise level must equal tau")
    if sweeps is not None:
        if drift or ladder is None:
            raise ValueError("sweeps= with the flow: ladder= and drift=False only")
        return VectorQreSolver(spot, params, locks=locks).run_ladder_fixed_sweeps(
            ladder, sweeps
        )
    # A tighter tolerance must remain positive in floating-point arithmetic.
    cont = drift_form == "continue" and params.tol / 10.0 > 0.0
    solver = VectorQreSolver(spot, params, locks=locks)
    res, report, before = solver.solve_flow(ladder, cont, promote)
    if drift and not cont and not (params.tol / 10.0 > 0.0):
        report = (
            {"status": "not_run", "reason": "the tol solve did not converge"}
            if not res.converged
            else {
                "status": "not_run",
                "reason": "the tol/10 drift tolerance underflows to 0",
            }
        )
    elif drift and not cont:
        # Option D: the whole ladder from uniform at tol/10.
        if not res.converged:
            report = {"status": "not_run", "reason": "the tol solve did not converge"}
        else:
            fine_solver = VectorQreSolver(
                spot, replace(params, tol=params.tol / 10.0), locks=locks
            )
            fine_res, _, _ = fine_solver.solve_flow(ladder, False, False)
            served = (res.iterations, solver._certificate_detail(), solver._snapshot())
            fine = (
                fine_res.iterations,
                (fine_res.certificate, {}, {}),
                fine_solver._snapshot(),
            )
            report = solver._compare(
                served, fine, params.tol / 10.0, fine_res.converged
            )
    promoted = before is not None
    stamp = dict(res.solution_concept)
    # Check the full set of settings before applying the empirical thresholds.
    surveyed = bool(
        ladder_surveyed
        and frozen_ladder_settings(params, ladder, drift, drift_form, promote)
    )
    ok, why = validated_stop(
        params.tol,
        params.tau,
        params.scale,
        surveyed,
        res.converged,
        res.certificate,
        report,
    )
    stamp["meets_validated_stop"] = ok
    stamp["validated_stop_reason"] = why
    stamp["drift_form"] = drift_form
    stamp["promote"] = promote
    stamp["promoted"] = promoted
    stamp["served_tol"] = params.tol / 10.0 if promoted else params.tol
    stamp["branch"] = "not_independently_confirmed"
    if ladder is not None:
        stamp["ladder"] = [{"tau": t, "step": solver.ladder_step(t)} for t in ladder]
    stamp["flow_id"] = flow_id(
        params, ladder, drift, drift_form, promote, stamp["algorithm"]
    )
    stamp["frozen_rule_settings"] = frozen_ladder_settings(
        params, ladder, drift, drift_form, promote
    )
    stamp["tol_stop_iterations"] = solver.tol_stop_iterations if cont else None
    return replace(
        res, drift=report, solution_concept=stamp, drift_before_promotion=before
    )


FROZEN_LADDER_RUNG_FACTORS = (5.0, 2.0, 1.0)


def frozen_ladder_settings(
    params: QreParams,
    ladder: Sequence[float] | None,
    drift: bool,
    drift_form: str,
    promote: bool,
) -> bool:
    """Recognize the reference ladder and its drift settings."""
    if ladder is None or len(ladder) != len(FROZEN_LADDER_RUNG_FACTORS):
        return False
    return bool(
        all(t == k * params.tau for t, k in zip(ladder, FROZEN_LADDER_RUNG_FACTORS))
        and params.beta == params.tau
        and params.algorithm == "plain"
        and params.scale == "pot"
        and params.tol == 0.005
        and params.consecutive == 2
        and params.max_iterations == 20_000
        and drift
        and drift_form == "continue"
        and promote
    )


def flow_id(
    params: QreParams,
    ladder: Sequence[float] | None,
    drift: bool,
    drift_form: str,
    promote: bool,
    algorithm: str,
) -> str:
    """Record each step using round-trip float representations."""
    out = f"{algorithm}|tau={params.tau!r}"
    if ladder is not None:
        steps = [params.beta / params.tau * t for t in ladder]
        out += "|rungs=" + ",".join(repr(float(t)) for t in ladder)
        out += "|steps=" + ",".join(repr(float(x)) for x in steps)
    else:
        out += f"|steps={float(params.step)!r}"
    out += (
        f"|drift={drift_form if drift else 'off'}|promote={int(promote)}|tol={float(params.tol)!r}"
        f"|consecutive={params.consecutive}|cap={params.max_iterations}"
    )
    return out
