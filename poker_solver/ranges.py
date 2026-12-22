"""Full history enumeration for small postflop range games.

Each compatible deal has probability proportional to w0(h0) * w1(h1).
The centered game subtracts half the initial pot from each player's
payoff so the sum is zero. This constant shift preserves action gaps.
solve_on_game restores values to the original frame in big blinds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from poker_solver.card import Card
from poker_solver.hunl import (
    HUNLConfig,
    HUNLPoker,
    HUNLState,
    Street,
    _pack_hole_outcome,
)
from poker_solver.qre import QreParams, QreResult, solve_logit_aqre

Hand = tuple[Card, Card]


@dataclass(frozen=True)
class HoldemSpot:
    """A range game shared by the enumerated and vector traversals.

    ``config``: a postflop ``HUNLConfig`` with ``initial_hole_cards == ()``
    (the betting tree, menus, pot, stacks). ``hands[p]``: player p's hand list
    (each hand two distinct cards, none on the board, no duplicates).
    ``weights[p]``: per-hand range weights (finite, >= 0); ``None`` = all 1.
    The joint prior over a pair is ``w0(h0) * w1(h1)`` when the two hands share
    no card, else 0, normalised. This mirrors the vector binding's
    ``p0_holes / p1_holes / p0_weights / p1_weights``.
    """

    config: HUNLConfig
    hands: tuple[tuple[Hand, ...], tuple[Hand, ...]]
    weights: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    #: The engine's ``DepthLimit::Turn`` (explicit, never read from the
    #: environment): the turn->river deal on a 4-card board with nobody
    #: all-in is a CHECK-DOWN leaf (mean showdown utility over the 44 rivers
    #: not on the board and in neither hand), not a chance node. Only the
    #: vector reference implements it; ``ZeroSumHoldemGame`` refuses it.
    depth_limit: bool = False

    def __post_init__(self) -> None:
        cfg = self.config
        if cfg.initial_hole_cards:
            raise ValueError(
                "HoldemSpot needs a range spot: config.initial_hole_cards == ()"
            )
        if cfg.starting_street not in (Street.FLOP, Street.TURN, Street.RIVER):
            raise ValueError(f"postflop spots only; got {cfg.starting_street!r}")
        board = set(cfg.initial_board)
        for p in (0, 1):
            seen: set[frozenset[Card]] = set()
            for h in self.hands[p]:
                if len(h) != 2 or h[0] == h[1]:
                    raise ValueError(f"player {p}: bad hand {h!r}")
                if board & set(h):
                    raise ValueError(
                        f"player {p}: hand {h!r} holds a board card (dead)"
                    )
                key = frozenset(h)
                if key in seen:
                    raise ValueError(f"player {p}: duplicate hand {h!r}")
                seen.add(key)
        if self.weights is not None:
            for p in (0, 1):
                w = self.weights[p]
                if len(w) != len(self.hands[p]):
                    raise ValueError(
                        f"player {p}: {len(w)} weights for {len(self.hands[p])} hands"
                    )
                if not all(math.isfinite(x) and x >= 0.0 for x in w):
                    raise ValueError(f"player {p}: weights must be finite and >= 0")

    def weight(self, p: int, i: int) -> float:
        return 1.0 if self.weights is None else float(self.weights[p][i])

    @property
    def big_blind(self) -> float:
        return float(self.config.big_blind)

    @property
    def offset(self) -> float:
        """Centring offset: game-frame utility = centred utility + offset (BB)."""
        return self.config.initial_pot / (2.0 * self.config.big_blind)


def pot_bb(state: HUNLState) -> float:
    """Pot at a decision in BB.

    Includes the bet faced and the dead money; excludes the call not yet
    made: ``(initial_pot + sum(contributions - initial_contributions)) / BB``.
    """
    cfg = state.config
    added = (state.contributions[0] - cfg.initial_contributions[0]) + (
        state.contributions[1] - cfg.initial_contributions[1]
    )
    return (cfg.initial_pot + added) / cfg.big_blind


class ZeroSumHoldemGame:
    """``HUNLPoker`` restricted to a spot's ranges, with centred (zero-sum) payoffs.

    See the module docstring. ``offset`` = initial_pot / (2 * BB).
    """

    num_players = 2

    def __init__(self, spot: HoldemSpot) -> None:
        if spot.depth_limit:
            raise NotImplementedError(
                "ZeroSumHoldemGame has no check-down leaf (HUNLPoker has no depth "
                "limit); use vector for depth-limited spots"
            )
        self.spot = spot
        self._game = HUNLPoker(spot.config)
        self.offset = spot.offset
        outcomes: list[tuple[int, float]] = []
        total = 0.0
        for i, h0 in enumerate(spot.hands[0]):
            for j, h1 in enumerate(spot.hands[1]):
                if set(h0) & set(h1):
                    continue
                w = spot.weight(0, i) * spot.weight(1, j)
                if w > 0.0:
                    outcomes.append((_pack_hole_outcome(h0[0], h0[1], h1[0], h1[1]), w))
                    total += w
        if not outcomes:
            raise ValueError("no compatible hand pair with positive weight")
        self._deal = [(a, w / total) for a, w in outcomes]

    def initial_state(self) -> HUNLState:
        return self._game.initial_state()

    def is_terminal(self, state: HUNLState) -> bool:
        return self._game.is_terminal(state)

    def utility(self, state: HUNLState) -> tuple[float, float]:
        u0, u1 = self._game.utility(state)
        if abs((u0 + u1) - 2.0 * self.offset) > 1e-9:
            raise ValueError(f"constant-sum premise broken at a terminal: {u0} + {u1}")
        c = (u0 - u1) / 2.0
        return (c, -c)

    def current_player(self, state: HUNLState) -> int:
        return self._game.current_player(state)

    def chance_outcomes(self, state: HUNLState) -> list[tuple[Any, float]]:
        if state.cur_player != -1 or self.is_terminal(state):
            return []
        if not state.hole_cards:
            return list(self._deal)
        return self._game.chance_outcomes(state)

    def legal_actions(self, state: HUNLState) -> list[Any]:
        return self._game.legal_actions(state)

    def apply(self, state: HUNLState, action: Any) -> HUNLState:
        return self._game.apply(state, action)

    def infoset_key(self, state: HUNLState, player: int) -> str:
        return self._game.infoset_key(state, player)


def solve_on_game(
    spot: HoldemSpot,
    params: QreParams,
    *,
    locked_strategies: Mapping[str, Sequence[float]] | None = None,
    drift: bool = False,
) -> QreResult:
    """``qre.solve_logit_aqre`` on the spot, q and game value in the GAME frame.

    Strategies, certificate and stamp are exactly qre.py's; ``action_values``
    and ``game_value`` get ``offset`` added (both players' payoffs moved by the
    same constant, so nothing else changes).
    """
    game = ZeroSumHoldemGame(spot)
    res = solve_logit_aqre(
        game,
        params,
        node_scale=pot_bb,
        locked_strategies=locked_strategies,
        drift=drift,
    )
    return to_game_frame(res, game.offset)


def to_game_frame(res: QreResult, offset: float) -> QreResult:
    """Shift a centred-frame result's q and game value by ``offset`` (BB)."""
    q = None
    if res.action_values is not None:
        q = {k: [x + offset for x in v] for k, v in res.action_values.items()}
    gv = None if res.game_value is None else res.game_value + offset
    return replace(res, action_values=q, game_value=gv)


def hole_root_state(spot: HoldemSpot) -> HUNLState:
    """The first decision state of the spot, with a compatible pair dealt.

    Public betting does not depend on hole cards, so this is the root of the
    public tree that ``vector`` walks; its hole cards are placeholders.
    """
    game = HUNLPoker(spot.config)
    pair = next(
        (
            (h0, h1)
            for h0 in spot.hands[0]
            for h1 in spot.hands[1]
            if not (set(h0) & set(h1))
        ),
        None,
    )
    if pair is None:
        raise ValueError("no compatible hand pair")
    (a, b), (c, d) = pair
    state = game.apply(game.initial_state(), _pack_hole_outcome(a, b, c, d))
    if game.current_player(state) == -1:
        raise NotImplementedError(
            "spot root is not a decision (all-in roots unsupported)"
        )
    return state


def with_hole(state: HUNLState, player: int, hand: Hand) -> HUNLState:
    """``state`` with ``player``'s hole cards set to ``hand`` (for its key)."""
    holes = list(state.hole_cards)
    holes[player] = hand
    return replace(state, hole_cards=(holes[0], holes[1]))
