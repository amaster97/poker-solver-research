"""Heads-Up No-Limit Hold'em (HUNL) game tree (Python reference tier).

All chip values in `HUNLState` and `HUNLConfig` are **integer cents** scaled
from big blinds (1 BB = 100 cents). Floating-point chip arithmetic is
forbidden throughout this module; utilities only convert to BB-floats at
terminal states for compatibility with the `Game` protocol.

P0 = small blind and P1 = big blind. Preflop order is fixed: P0 acts first
and P1 acts last. Postflop order is configured by
``HUNLConfig.postflop_oop_player``; the legacy/default game keeps P1 OOP.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntEnum

from poker_solver.action_abstraction import (
    ACTION_ALL_IN,
    ACTION_BET_33,
    ACTION_BET_75,
    ACTION_BET_100,
    ACTION_BET_150,
    ACTION_BET_200,
    ACTION_CALL,
    ACTION_CHECK,
    ACTION_FOLD,
    ACTION_RAISE_33,
    ACTION_RAISE_75,
    ACTION_RAISE_100,
    ACTION_RAISE_150,
    ACTION_RAISE_200,
    ActionAbstractionConfig,
    ActionContext,
    compute_bet_amount,
    compute_raise_to,
    enumerate_legal_actions,
)
from poker_solver.card import Card, card_to_int, int_to_card
from poker_solver.evaluator import evaluate
from poker_solver.preflop_menu import (
    DEFAULT_CAP_ALLOWS_ALL_IN,
    DEFAULT_DEEP_MULTIPLIERS_FROM_LEVEL,
    DEFAULT_PREFLOP_DEEP_RERAISE_MULTIPLIERS,
    DEFAULT_PREFLOP_OPEN_SIZES_BB,
    DEFAULT_PREFLOP_RAISE_CAP,
    DEFAULT_PREFLOP_RERAISE_MULTIPLIERS,
    DEFAULT_PREFLOP_RERAISE_RULE,
    check_preflop_reraise_rule,
)

Action = int

_OPENING_BETS: frozenset[int] = frozenset(
    {ACTION_BET_33, ACTION_BET_75, ACTION_BET_100, ACTION_BET_150, ACTION_BET_200}
)
_RAISES: frozenset[int] = frozenset(
    {
        ACTION_RAISE_33,
        ACTION_RAISE_75,
        ACTION_RAISE_100,
        ACTION_RAISE_150,
        ACTION_RAISE_200,
    }
)


class Street(IntEnum):
    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3
    SHOWDOWN = 4


_STREET_TOKENS: dict[Street, str] = {
    Street.PREFLOP: "p",
    Street.FLOP: "f",
    Street.TURN: "t",
    Street.RIVER: "r",
    Street.SHOWDOWN: "s",
}

_CARDS_TO_DEAL: dict[Street, int] = {
    Street.FLOP: 3,
    Street.TURN: 1,
    Street.RIVER: 1,
}


@dataclass(frozen=True, eq=True)
class HUNLConfig:
    """Immutable configuration for a HUNL tree.

    Defaults: 100 BB symmetric stacks, no ante, no rake, preflop start.
    """

    starting_stack: int = 10_000
    small_blind: int = 50
    big_blind: int = 100
    # Only dead antes are supported.
    ante: int = 0
    # Total dead money outside player commitments.
    dead_ante: int = 0
    starting_street: Street = Street.PREFLOP
    initial_board: tuple[Card, ...] = ()
    initial_pot: int = 0
    initial_contributions: tuple[int, int] = (0, 0)
    initial_hole_cards: tuple[tuple[Card, Card], tuple[Card, Card]] | tuple[()] = ()
    # The opening postflop bet counts toward the raise cap.
    preflop_raise_cap: int = DEFAULT_PREFLOP_RAISE_CAP
    postflop_raise_cap: int = 2
    # Legacy flat opening-bet menu (back-compat). Applied to every street whose
    # per-street menu below is None. Also the only menu used preflop.
    bet_size_fractions: tuple[float, ...] = (0.33, 0.75, 1.00, 1.50, 2.00)
    # Per-street opening-bet menus. None => fall back to bet_size_fractions.
    flop_bet_fractions: tuple[float, ...] | None = None
    turn_bet_fractions: tuple[float, ...] | None = None
    river_bet_fractions: tuple[float, ...] | None = None
    # Raise to this multiple of the current street wager.
    raise_size_xs: tuple[float, ...] = (3.0,)
    include_all_in: bool = True
    flop_allow_donk: bool = False
    flop_donk_sizes: tuple[float, ...] = (0.33,)
    cap_allows_all_in: bool = DEFAULT_CAP_ALLOWS_ALL_IN
    allow_first_in_limp: bool = True
    preflop_deep_reraise_multipliers: tuple[float, ...] | None = (
        DEFAULT_PREFLOP_DEEP_RERAISE_MULTIPLIERS
    )
    deep_multipliers_from_level: int = DEFAULT_DEEP_MULTIPLIERS_FROM_LEVEL
    rake_rate: float = 0.0
    rake_cap: int = 0
    force_allin_threshold: int = 1
    min_bet_bb: int = 1
    # The big blind acts first postflop by default.
    postflop_oop_player: int = 1
    preflop_open_sizes_bb: tuple[float, ...] = DEFAULT_PREFLOP_OPEN_SIZES_BB
    preflop_reraise_multipliers: tuple[float, ...] = DEFAULT_PREFLOP_RERAISE_MULTIPLIERS
    preflop_reraise_rule: str = DEFAULT_PREFLOP_RERAISE_RULE

    def __post_init__(self) -> None:
        self._validate_scalar_fields()
        self._validate_initial_board()
        self._validate_initial_hole_cards()
        self._validate_bet_size_fractions()
        self._validate_per_street_and_raise_menus()

        if self.rake_rate != 0.0:
            raise ValueError("rake_rate must be 0.0 for these games")
        if self.rake_cap != 0:
            raise ValueError("rake_cap must be 0 for these games")
        if self.starting_street == Street.PREFLOP:
            # The dead ante sits in ``initial_pot`` from the root (nobody's
            # commitment), so the preflop pot must be exactly ``dead_ante``.
            if self.initial_pot != self.dead_ante:
                raise ValueError(
                    f"initial_pot must equal dead_ante ({self.dead_ante}) when "
                    f"starting at preflop; got {self.initial_pot}"
                )
            if self.initial_contributions != (0, 0):
                raise ValueError(
                    "initial_contributions must be (0, 0) when starting at preflop"
                )
        else:
            if not self.initial_board:
                raise ValueError(
                    "initial_board must be non-empty when starting_street > PREFLOP"
                )
            c0, c1 = self.initial_contributions
            if c0 < 0 or c1 < 0:
                raise ValueError(
                    f"initial_contributions must be non-negative; got ({c0}, {c1})"
                )
            pending_bet = abs(c0 - c1)
            if pending_bet > self.starting_stack:
                raise ValueError(
                    f"initial_contributions ({c0}, {c1}): the pending bet "
                    f"{pending_bet} exceeds starting_stack ({self.starting_stack}),"
                    " the facing player's chips behind; the bettor cannot have"
                    " bet more than his stack"
                )
            # When initial_contributions != (0, 0) they plus the dead ante must
            # sum to initial_pot; (0, 0) is accepted as a "dead money" pot whose
            # chips don't count toward either player's fold-loss accounting
            # (subgame analysis) — the dead ante is part of that dead money.
            contrib_sum = c0 + c1
            if contrib_sum == 0:
                if self.dead_ante > self.initial_pot:
                    raise ValueError(
                        f"dead_ante ({self.dead_ante}) exceeds initial_pot "
                        f"({self.initial_pot}) of a dead-money subgame"
                    )
            elif contrib_sum + self.dead_ante != self.initial_pot:
                raise ValueError(
                    f"initial_contributions ({c0}+{c1}) + dead_ante "
                    f"({self.dead_ante}) must equal initial_pot "
                    f"({self.initial_pot}) (or contributions (0,0) for "
                    "dead-money subgames)"
                )

    def _validate_scalar_fields(self) -> None:
        """starting_stack / big_blind / small_blind / ante / initial_pot are
        non-negative ints. starting_stack and big_blind must be strictly
        positive (a 0-stack or 0-BB game is degenerate)."""
        for name, val, must_be_positive in (
            ("starting_stack", self.starting_stack, True),
            ("big_blind", self.big_blind, True),
            ("small_blind", self.small_blind, False),
            ("ante", self.ante, False),
            ("dead_ante", self.dead_ante, False),
            ("initial_pot", self.initial_pot, False),
        ):
            # `bool` is a subclass of `int` — explicitly reject to catch
            # accidental True/False passthrough.
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(
                    f"HUNLConfig.{name}: expected int, got {type(val).__name__}"
                )
            if val < 0:
                raise ValueError(f"HUNLConfig.{name} must be non-negative; got {val}")
            if must_be_positive and val == 0:
                raise ValueError(f"HUNLConfig.{name} must be positive; got {val}")
        if self.ante != 0:
            raise ValueError(
                f"HUNLConfig.ante={self.ante} is the RETIRED per-player ante (each "
                "player posted it inside their commitment); this game has a "
                "DEAD ante — set dead_ante (table total in chips, posted by nobody) "
                "and ante=0"
            )
        oop = self.postflop_oop_player
        if isinstance(oop, bool) or not isinstance(oop, int):
            raise TypeError(
                "HUNLConfig.postflop_oop_player: expected int, "
                f"got {type(oop).__name__}"
            )
        if oop not in (0, 1):
            raise ValueError(
                f"HUNLConfig.postflop_oop_player must be 0 or 1; got {oop}"
            )

    def _validate_initial_board(self) -> None:
        """`initial_board` must be tuple/list of Card. Coerce list -> tuple."""
        board = self.initial_board
        if not isinstance(board, (tuple, list)):
            raise TypeError(
                f"HUNLConfig.initial_board: expected tuple of Card, got "
                f"{type(board).__name__}. Use parse_board(...) or "
                f"Card.from_str(...) to construct cards."
            )
        for i, c in enumerate(board):
            if not isinstance(c, Card):
                raise TypeError(
                    f"HUNLConfig.initial_board: expected tuple of Card, got "
                    f"element [{i}] of type {type(c).__name__} "
                    f"(value={c!r}). Use parse_board(...) or "
                    f"Card.from_str(...) to construct cards."
                )
        if isinstance(board, list):
            object.__setattr__(self, "initial_board", tuple(board))

    def _validate_initial_hole_cards(self) -> None:
        """`initial_hole_cards` must be either:
          - empty `()` for the chance-enum-at-root case, OR
          - a tuple of 2 tuples of 2 Cards each (hero pair + villain pair).
        We coerce inner lists -> tuples but require the right shape + Card
        element types. Caught loudly here so the solver doesn't crash on
        `hole_cards[player][0].rank` deep in `infoset_key`."""
        hole = self.initial_hole_cards
        if not isinstance(hole, (tuple, list)):
            raise TypeError(
                f"HUNLConfig.initial_hole_cards: expected tuple of 2 pairs "
                f"of Card (or empty tuple), got {type(hole).__name__}"
            )
        if len(hole) == 0:
            return
        if len(hole) != 2:
            raise ValueError(
                f"HUNLConfig.initial_hole_cards: expected exactly 2 pairs "
                f"(hero + villain) or empty, got {len(hole)} entries"
            )
        normalized: list[tuple[Card, Card]] = []
        for player_idx, pair in enumerate(hole):
            if not isinstance(pair, (tuple, list)):
                raise TypeError(
                    f"HUNLConfig.initial_hole_cards[{player_idx}]: expected "
                    f"pair of Card, got {type(pair).__name__}"
                )
            if len(pair) != 2:
                raise ValueError(
                    f"HUNLConfig.initial_hole_cards[{player_idx}]: expected "
                    f"2 cards, got {len(pair)}"
                )
            for card_idx, c in enumerate(pair):
                if not isinstance(c, Card):
                    raise TypeError(
                        f"HUNLConfig.initial_hole_cards[{player_idx}]"
                        f"[{card_idx}]: expected Card, got "
                        f"{type(c).__name__} (value={c!r}). Use "
                        f"Card.from_str(...) to construct cards."
                    )
            normalized.append((pair[0], pair[1]))
        # Coerce to canonical nested-tuple form if any inner list was passed.
        if any(isinstance(p, list) for p in hole) or isinstance(hole, list):
            object.__setattr__(
                self, "initial_hole_cards", (normalized[0], normalized[1])
            )

    def _validate_bet_size_fractions(self) -> None:
        """`bet_size_fractions` must be a tuple/list of positive floats,
        at most 5 entries (the flat action enum has 5 bet slots)."""
        fracs = self.bet_size_fractions
        if not isinstance(fracs, (tuple, list)):
            raise TypeError(
                f"HUNLConfig.bet_size_fractions: expected tuple of float, "
                f"got {type(fracs).__name__}"
            )
        # The 14-action enum exposes 5 bet slots; `_bet_menu` would SILENTLY
        # truncate a 6th+ size out of the solved tree. Fail LOUDLY instead

        # and raise-menu caps in `_validate_per_street_and_raise_menus`.
        if len(fracs) > 5:
            raise ValueError(
                f"at most 5 bet/raise sizes per street (action-id space); "
                f"got {len(fracs)} in HUNLConfig.bet_size_fractions"
            )
        for i, x in enumerate(fracs):
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise TypeError(
                    f"HUNLConfig.bet_size_fractions[{i}]: expected float, "
                    f"got {type(x).__name__} (value={x!r})"
                )
            if x <= 0:
                raise ValueError(
                    f"HUNLConfig.bet_size_fractions[{i}] must be positive; got {x}"
                )
        if isinstance(fracs, list):
            object.__setattr__(
                self, "bet_size_fractions", tuple(float(x) for x in fracs)
            )

    def _validate_per_street_and_raise_menus(self) -> None:
        """Validate the per-street bet menus and the raise menu.

        Each per-street menu is either None (fall back to ``bet_size_fractions``)
        or a tuple/list of positive floats with at most 5 entries (the number of
        bet slots in the flat action enum). The raise menu is a non-empty
        tuple/list of positive multipliers with at most 5 entries (raise slots).
        List inputs are coerced to float tuples to match the frozen-dataclass
        contract, mirroring ``_validate_bet_size_fractions``."""
        for name in (
            "flop_bet_fractions",
            "turn_bet_fractions",
            "river_bet_fractions",
            "flop_donk_sizes",
        ):
            menu = getattr(self, name)
            if menu is None:
                continue
            if not isinstance(menu, (tuple, list)):
                raise TypeError(
                    f"HUNLConfig.{name}: expected tuple of float or None, "
                    f"got {type(menu).__name__}"
                )
            if len(menu) > 5:
                raise ValueError(
                    f"HUNLConfig.{name}: at most 5 bet sizes are supported "
                    f"(flat action enum has 5 bet slots); got {len(menu)}"
                )
            for i, x in enumerate(menu):
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise TypeError(
                        f"HUNLConfig.{name}[{i}]: expected float, "
                        f"got {type(x).__name__} (value={x!r})"
                    )
                if x <= 0:
                    raise ValueError(
                        f"HUNLConfig.{name}[{i}] must be positive; got {x}"
                    )
            object.__setattr__(self, name, tuple(float(x) for x in menu))

        xs = self.raise_size_xs
        if not isinstance(xs, (tuple, list)):
            raise TypeError(
                f"HUNLConfig.raise_size_xs: expected tuple of float, "
                f"got {type(xs).__name__}"
            )
        if not xs:
            raise ValueError("HUNLConfig.raise_size_xs must be non-empty")
        if len(xs) > 5:
            raise ValueError(
                f"HUNLConfig.raise_size_xs: at most 5 raise sizes are supported "
                f"(flat action enum has 5 raise slots); got {len(xs)}"
            )
        for i, x in enumerate(xs):
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                raise TypeError(
                    f"HUNLConfig.raise_size_xs[{i}]: expected float, "
                    f"got {type(x).__name__} (value={x!r})"
                )
            if x <= 0:
                raise ValueError(
                    f"HUNLConfig.raise_size_xs[{i}] must be positive; got {x}"
                )
        object.__setattr__(self, "raise_size_xs", tuple(float(x) for x in xs))

        # Deep-menu trim: None (no trim) or a non-empty tuple of positive floats.
        deep = self.preflop_deep_reraise_multipliers
        if deep is not None:
            if not isinstance(deep, (tuple, list)):
                raise TypeError(
                    "HUNLConfig.preflop_deep_reraise_multipliers: expected None "
                    f"or a tuple of float, got {type(deep).__name__}"
                )
            if not deep:
                raise ValueError(
                    "HUNLConfig.preflop_deep_reraise_multipliers must be non-empty "
                    "when set (use None to disable the trim)"
                )
            for i, x in enumerate(deep):
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise TypeError(
                        f"HUNLConfig.preflop_deep_reraise_multipliers[{i}]: "
                        f"expected float, got {type(x).__name__} (value={x!r})"
                    )
                if x <= 0:
                    raise ValueError(
                        f"HUNLConfig.preflop_deep_reraise_multipliers[{i}] must be "
                        f"positive; got {x}"
                    )
            object.__setattr__(
                self,
                "preflop_deep_reraise_multipliers",
                tuple(float(x) for x in deep),
            )
        if int(self.deep_multipliers_from_level) < 1:
            raise ValueError(
                "HUNLConfig.deep_multipliers_from_level must be >= 1; "
                f"got {self.deep_multipliers_from_level}"
            )

        # Preflop menus (kernel + HUNLPoker preflop street): non-empty tuples
        # of positive floats, at most 5 entries (the HUNL bet / raise slot
        # count — the kernel itself has no slot limit, but the two trees must
        # be able to carry the same menu).
        for name in ("preflop_open_sizes_bb", "preflop_reraise_multipliers"):
            menu = getattr(self, name)
            if not isinstance(menu, (tuple, list)):
                raise TypeError(
                    f"HUNLConfig.{name}: expected tuple of float, "
                    f"got {type(menu).__name__}"
                )
            if not menu:
                raise ValueError(f"HUNLConfig.{name} must be non-empty")
            if len(menu) > 5:
                raise ValueError(
                    f"HUNLConfig.{name}: at most 5 sizes are supported "
                    f"(got {len(menu)})"
                )
            for i, x in enumerate(menu):
                if isinstance(x, bool) or not isinstance(x, (int, float)):
                    raise TypeError(
                        f"HUNLConfig.{name}[{i}]: expected float, "
                        f"got {type(x).__name__} (value={x!r})"
                    )
                if not (x > 0):  # also rejects NaN
                    raise ValueError(
                        f"HUNLConfig.{name}[{i}] must be positive; got {x}"
                    )
            object.__setattr__(self, name, tuple(float(x) for x in menu))
        check_preflop_reraise_rule(
            self.preflop_reraise_rule, where="HUNLConfig.preflop_reraise_rule"
        )

    def to_action_config(self) -> ActionAbstractionConfig:
        return ActionAbstractionConfig(
            bet_size_fractions=self.bet_size_fractions,
            flop_bet_fractions=self.flop_bet_fractions,
            turn_bet_fractions=self.turn_bet_fractions,
            river_bet_fractions=self.river_bet_fractions,
            raise_size_xs=self.raise_size_xs,
            preflop_raise_cap=self.preflop_raise_cap,
            postflop_raise_cap=self.postflop_raise_cap,
            include_all_in=self.include_all_in,
            min_bet_bb=self.min_bet_bb,
            force_allin_threshold_bb=self.force_allin_threshold,
            flop_allow_donk=self.flop_allow_donk,
            flop_donk_sizes=self.flop_donk_sizes,
            cap_allows_all_in=self.cap_allows_all_in,
            postflop_oop_player=self.postflop_oop_player,
            preflop_open_sizes_bb=self.preflop_open_sizes_bb,
            preflop_reraise_multipliers=self.preflop_reraise_multipliers,
            preflop_deep_reraise_multipliers=self.preflop_deep_reraise_multipliers,
            deep_multipliers_from_level=self.deep_multipliers_from_level,
            preflop_reraise_rule=self.preflop_reraise_rule,
            dead_ante=self.dead_ante,
            allow_first_in_limp=self.allow_first_in_limp,
        )


@dataclass(frozen=True)
class HUNLState:
    """Immutable HUNL game state."""

    hole_cards: tuple[tuple[Card, Card], tuple[Card, Card]] | tuple[()]
    board: tuple[Card, ...]
    street: Street
    contributions: tuple[int, int]
    stacks: tuple[int, int]
    street_history: tuple[Action, ...]
    street_aggressor: int
    street_num_raises: int
    to_call: int
    cur_player: int
    folded: tuple[bool, bool]
    all_in: tuple[bool, bool]
    config: HUNLConfig
    street_start_contrib: int
    betting_tokens: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    current_street_tokens: tuple[str, ...] = field(default_factory=tuple)
    pending_board_deals: int = 0


def default_tiny_subgame() -> HUNLConfig:
    """River-only AhKc vs QdQh subgame on As7c2dKh5s, pot 1000, stacks 1000.

    A deterministic single-street fixture used by the CLI tiny-subgame mode
    and by tests as a small but non-trivial solving target.
    """
    board = (
        Card.from_str("As"),
        Card.from_str("7c"),
        Card.from_str("2d"),
        Card.from_str("Kh"),
        Card.from_str("5s"),
    )
    hole = (
        (Card.from_str("Ah"), Card.from_str("Kc")),
        (Card.from_str("Qd"), Card.from_str("Qh")),
    )
    return HUNLConfig(
        starting_stack=1000,
        starting_street=Street.RIVER,
        initial_board=board,
        initial_pot=1000,
        initial_contributions=(500, 500),
        initial_hole_cards=hole,
    )


def _sorted_card_string(cards: tuple[Card, ...]) -> str:
    sorted_cards = sorted(cards, key=lambda c: (c.rank, c.suit))
    return "".join(str(c) for c in sorted_cards)


def _board_key_string(board: tuple[Card, ...], root_len: int) -> str:
    """Sort simultaneous cards, keeping the order of later public reveals.

    The first board deal is sorted with the known board. After the next
    action a player can distinguish turn Kc then river 4s from the reverse.
    Those two histories must stay in different information sets.
    """
    head_end = 3 if root_len < 3 else root_len + 1
    return _sorted_card_string(board[:head_end]) + "".join(
        str(c) for c in board[head_end:]
    )


def _postflop_actor_for_root(config: HUNLConfig, contributions: tuple[int, int]) -> int:
    """Resolve the first actor without conflating seat and position.

    Equal contributions mean no outstanding wager, so the configured OOP
    seat acts first. Unequal contributions describe an in-progress betting
    round; the lower-contribution seat faces the wager and must act regardless
    of the configured position axis.
    """
    c0, c1 = contributions
    if c0 == c1:
        return config.postflop_oop_player
    return 0 if c0 < c1 else 1


class HUNLPoker:
    """Heads-Up No-Limit Hold'em.

    P0 is the small blind and acts first preflop; P1 is the big blind and
    acts last preflop. ``config.postflop_oop_player`` chooses which seat acts
    first postflop (legacy/default P1).

    All chip values are integer cents; 1 BB = 100 cents. Utilities are
    returned as floats in big-blind units to match the `Game` protocol
    shared with Kuhn and Leduc.
    """

    num_players: int = 2

    def __init__(self, config: HUNLConfig | None = None) -> None:
        self.config: HUNLConfig = config if config is not None else HUNLConfig()

    def initial_state(self) -> HUNLState:
        cfg = self.config
        if cfg.starting_street == Street.PREFLOP:
            sb_contrib = cfg.small_blind
            bb_contrib = cfg.big_blind
            contributions = (sb_contrib, bb_contrib)
            stacks = (
                cfg.starting_stack - sb_contrib,
                cfg.starting_stack - bb_contrib,
            )
            to_call = bb_contrib - sb_contrib
            hole = cfg.initial_hole_cards
            cur_player = -1 if not hole else 0
            return HUNLState(
                hole_cards=hole,
                board=(),
                street=Street.PREFLOP,
                contributions=contributions,
                stacks=stacks,
                street_history=(),
                street_aggressor=1,
                street_num_raises=1,
                to_call=to_call,
                cur_player=cur_player,
                folded=(False, False),
                all_in=(stacks[0] == 0, stacks[1] == 0),
                config=cfg,
                # The blinds ARE the preflop street's money: nothing was
                # committed before this street.
                street_start_contrib=0,
            )
        contributions = cfg.initial_contributions
        c_low = min(contributions)
        stacks = (
            cfg.starting_stack - (contributions[0] - c_low),
            cfg.starting_stack - (contributions[1] - c_low),
        )
        all_in_flags = (stacks[0] == 0, stacks[1] == 0)
        hole = cfg.initial_hole_cards
        c0, c1 = contributions
        if c0 == c1:
            to_call = 0
            street_aggressor = -1
        elif c0 < c1:
            # P0 has less in; P0 faces the bet, P1 is the aggressor.
            to_call = c1 - c0
            street_aggressor = 1
        else:
            # P1 has less in; P1 faces the bet, P0 is the aggressor.
            to_call = c0 - c1
            street_aggressor = 0
        postflop_first_actor = _postflop_actor_for_root(cfg, contributions)
        # street_num_raises = 1 when there is a pending bet (the aggressor's
        # bet counts as one raise for raise-cap accounting), 0 otherwise.
        street_num_raises = 1 if to_call > 0 else 0
        # The first actor decides unless HE is all-in (a bettor who shoved
        # is all-in while the facer still chooses fold / call). With matched
        # contributions both flags are equal, so this is the old rule.
        cur_player = (
            -1
            if all_in_flags[postflop_first_actor] or not hole
            else postflop_first_actor
        )
        return HUNLState(
            hole_cards=hole,
            board=tuple(cfg.initial_board),
            street=cfg.starting_street,
            contributions=contributions,
            stacks=stacks,
            street_history=(),
            street_aggressor=street_aggressor,
            street_num_raises=street_num_raises,
            to_call=to_call,
            cur_player=cur_player,
            folded=(False, False),
            all_in=all_in_flags,
            config=cfg,
            street_start_contrib=min(c0, c1),
        )

    def is_terminal(self, state: HUNLState) -> bool:
        if any(state.folded):
            return True
        return state.street == Street.SHOWDOWN

    def utility(self, state: HUNLState) -> tuple[float, float]:
        """Per-player utility in big-blind units at a terminal state.

        The winner takes the pot, including carried money, less new
        contributions. The loser pays only their new contributions. The
        sum is initial_pot / big_blind at every terminal.
        """
        cfg = state.config
        bb = cfg.big_blind
        init_c0, init_c1 = cfg.initial_contributions
        cs0 = state.contributions[0] - init_c0
        cs1 = state.contributions[1] - init_c1
        base_pot = cfg.initial_pot
        pot_total = base_pot + cs0 + cs1
        if state.folded[0]:
            # P1 wins.
            return (-cs0 / bb, (pot_total - cs1) / bb)
        if state.folded[1]:
            # P0 wins.
            return ((pot_total - cs0) / bb, -cs1 / bb)
        # Showdown requires hole cards. ``hole_cards`` is typed as the union
        # ``tuple[tuple[Card, Card], tuple[Card, Card]] | tuple[()]`` so mypy
        # can't index into it without narrowing; the runtime invariant is
        # that a non-folded showdown always has the populated variant
        # (chance nodes deal hole cards before the first player decision).
        hole = state.hole_cards
        assert len(hole) == 2, "showdown reached with no hole cards dealt"
        rank0 = evaluate(list(hole[0]) + list(state.board))
        rank1 = evaluate(list(hole[1]) + list(state.board))
        if rank0 > rank1:
            # P0 wins.
            return ((pot_total - cs0) / bb, -cs1 / bb)
        if rank1 > rank0:
            # P1 wins.
            return (-cs0 / bb, (pot_total - cs1) / bb)
        # Tie — split the pot.
        return (
            (pot_total / 2 - cs0) / bb,
            (pot_total / 2 - cs1) / bb,
        )

    def current_player(self, state: HUNLState) -> int:
        if self.is_terminal(state):
            return -1
        return state.cur_player

    def chance_outcomes(self, state: HUNLState) -> list[tuple[Action, float]]:
        if state.cur_player != -1 or self.is_terminal(state):
            return []
        if not state.hole_cards:
            return _enumerate_preflop_hole_outcomes()
        return self._board_card_outcomes(state)

    def legal_actions(self, state: HUNLState) -> list[Action]:
        if self.is_terminal(state) or state.cur_player == -1:
            return []
        ctx = self._action_context(state)
        return enumerate_legal_actions(ctx)

    def apply(self, state: HUNLState, action: Action) -> HUNLState:
        if state.cur_player == -1:
            return self._apply_chance(state, action)
        return self._apply_player(state, action)

    def infoset_key(self, state: HUNLState, player: int) -> str:
        cfg = state.config
        if state.hole_cards:
            player_hole = _sorted_card_string(state.hole_cards[player])
        else:
            player_hole = ""
        board = _board_key_string(state.board, len(cfg.initial_board))
        street_token = _STREET_TOKENS.get(state.street, "s")
        all_streets = list(state.betting_tokens) + [state.current_street_tokens]
        history = "/".join("".join(tokens) for tokens in all_streets)
        return f"{player_hole}|{board}|{street_token}|{history}"

    def _action_context(self, state: HUNLState) -> ActionContext:
        cfg = state.config
        pot = (
            sum(state.contributions) + cfg.initial_pot - sum(cfg.initial_contributions)
        )
        return ActionContext(
            pot=pot,
            to_call=state.to_call,
            stacks=state.stacks,
            contributions=state.contributions,
            cur_player=state.cur_player,
            street=int(state.street),
            street_num_raises=state.street_num_raises,
            street_aggressor=state.street_aggressor,
            big_blind=cfg.big_blind,
            street_start_contrib=state.street_start_contrib,
            bet_size_fractions=cfg.bet_size_fractions,
            flop_bet_fractions=cfg.flop_bet_fractions,
            turn_bet_fractions=cfg.turn_bet_fractions,
            river_bet_fractions=cfg.river_bet_fractions,
            raise_size_xs=cfg.raise_size_xs,
            preflop_raise_cap=cfg.preflop_raise_cap,
            postflop_raise_cap=cfg.postflop_raise_cap,
            force_allin_threshold_bb=cfg.force_allin_threshold,
            min_bet_bb=cfg.min_bet_bb,
            include_all_in=cfg.include_all_in,
            street_action_count=len(state.current_street_tokens),
            flop_allow_donk=cfg.flop_allow_donk,
            flop_donk_sizes=cfg.flop_donk_sizes,
            cap_allows_all_in=cfg.cap_allows_all_in,
            postflop_oop_player=cfg.postflop_oop_player,
            preflop_open_sizes_bb=cfg.preflop_open_sizes_bb,
            preflop_reraise_multipliers=cfg.preflop_reraise_multipliers,
            preflop_deep_reraise_multipliers=cfg.preflop_deep_reraise_multipliers,
            deep_multipliers_from_level=cfg.deep_multipliers_from_level,
            preflop_reraise_rule=cfg.preflop_reraise_rule,
            dead_ante=cfg.dead_ante,
            allow_first_in_limp=cfg.allow_first_in_limp,
        )

    def _apply_player(self, state: HUNLState, action: Action) -> HUNLState:
        ctx = self._action_context(state)
        player = state.cur_player
        contributions = list(state.contributions)
        stacks = list(state.stacks)
        folded = list(state.folded)
        all_in = list(state.all_in)
        street_aggressor = state.street_aggressor
        street_num_raises = state.street_num_raises
        to_call = state.to_call
        token = ""

        if action == ACTION_FOLD:
            folded[player] = True
            token = "f"
        elif action == ACTION_CHECK:
            token = "x"
        elif action == ACTION_CALL:
            pay = min(state.to_call, stacks[player])
            contributions[player] += pay
            stacks[player] -= pay
            if stacks[player] == 0:
                all_in[player] = True
            to_call = 0
            token = "c"
        elif action == ACTION_ALL_IN:
            pay = stacks[player]
            contributions[player] += pay
            stacks[player] = 0
            all_in[player] = True
            opp = 1 - player
            to_call = max(0, contributions[player] - contributions[opp])
            street_aggressor = player
            street_num_raises += 1
            token = "A"
        elif action in _OPENING_BETS:
            amount = compute_bet_amount(action, ctx)
            contributions[player] += amount
            stacks[player] -= amount
            if stacks[player] == 0:
                all_in[player] = True
            opp = 1 - player
            to_call = contributions[player] - contributions[opp]
            street_aggressor = player
            street_num_raises += 1
            token = f"b{amount}"
        elif action in _RAISES:
            new_contrib = compute_raise_to(action, ctx)
            pay = new_contrib - contributions[player]
            contributions[player] = new_contrib
            stacks[player] -= pay
            if stacks[player] == 0:
                all_in[player] = True
            opp = 1 - player
            to_call = contributions[player] - contributions[opp]
            street_aggressor = player
            street_num_raises += 1
            token = f"r{new_contrib}"
        else:
            raise ValueError(f"Unknown HUNL action: {action}")

        new_history = state.street_history + (action,)
        new_tokens = state.current_street_tokens + (token,)
        new_folded = (folded[0], folded[1])
        new_all_in = (all_in[0], all_in[1])

        new_state = replace(
            state,
            contributions=(contributions[0], contributions[1]),
            stacks=(stacks[0], stacks[1]),
            street_history=new_history,
            current_street_tokens=new_tokens,
            street_aggressor=street_aggressor,
            street_num_raises=street_num_raises,
            to_call=to_call,
            folded=new_folded,
            all_in=new_all_in,
        )

        if any(new_folded):
            return replace(new_state, cur_player=-1)
        if self._street_complete(state, action, new_state):
            return self._begin_street_transition(new_state)
        if new_all_in[1 - player]:
            opp = 1 - player
            refund = max(0, contributions[player] - contributions[opp])
            if refund > 0:
                contributions[player] -= refund
                stacks[player] += refund
                # Player came off the all-in (received refund of uncalled chips).
                all_in[player] = stacks[player] == 0
            new_state_to_runout = replace(
                new_state,
                contributions=(contributions[0], contributions[1]),
                stacks=(stacks[0], stacks[1]),
                all_in=(all_in[0], all_in[1]),
                to_call=0,
            )
            return self._begin_street_transition(new_state_to_runout)
        return replace(new_state, cur_player=1 - player)

    def _apply_chance(self, state: HUNLState, action: Action) -> HUNLState:
        if not state.hole_cards:
            new_hole = _normalize_hole_action(action)
            if state.street == Street.PREFLOP:
                next_cur = 0
            else:
                next_cur = _postflop_actor_for_root(state.config, state.contributions)
            return replace(state, hole_cards=new_hole, cur_player=next_cur)
        card = int_to_card(action)
        new_board = state.board + (card,)
        pending = state.pending_board_deals - 1
        if pending > 0:
            return replace(state, board=new_board, pending_board_deals=pending)
        return self._after_board_dealt(
            replace(state, board=new_board, pending_board_deals=0)
        )

    def _street_complete(
        self,
        old_state: HUNLState,
        action: Action,
        new_state: HUNLState,
    ) -> bool:
        """Detect end of betting for the current street.

        Round closes when contributions are matched AND each player has
        had a chance to respond to the latest aggression. We track that
        implicitly: if the action that just happened was a call closing
        an opponent's bet/raise, AND both players have acted, the street
        ends. Otherwise, the round continues (e.g. preflop limp does not
        close because the BB still has option after a SB call).
        """
        if action == ACTION_FOLD:
            return False
        if new_state.to_call > 0:
            return False
        # ALL-IN that matches (or under-shoves) an existing aggression closes
        # the street — same semantics as CALL. The new_state.to_call > 0 guard
        # above already handled the over-shove-as-raise case (opponent still
        # has option). An opening ALL-IN (old to_call == 0) does NOT close;
        # opponent still has option to fold/call.
        if action == ACTION_ALL_IN and old_state.to_call > 0:
            return True
        player = old_state.cur_player
        opponent = 1 - player
        # Postflop check-through: both players check with no aggression.
        if (
            action == ACTION_CHECK
            and old_state.street_aggressor == -1
            and len(new_state.street_history) >= 2
        ):
            return True
        # Preflop BB option: after SB limp, BB checking through ends.
        if (
            old_state.street == Street.PREFLOP
            and action == ACTION_CHECK
            and player == 1
            and old_state.street_aggressor == 1
            and old_state.street_num_raises == 1
        ):
            return True
        # A call closes the street unless it was a preflop SB limp (which
        # gives BB an option to act). Preflop SB CALL on the initial BB-as-
        # aggressor leaves BB to act; postflop a call always closes.
        if action == ACTION_CALL:
            # SB calling the BB's preflop blind leaves BB with option; postflop
            # a call always closes the street.
            return not (
                old_state.street == Street.PREFLOP
                and old_state.street_aggressor == opponent
                and old_state.street_num_raises == 1
                and player == 0
            )
        return False

    def _begin_street_transition(self, state: HUNLState) -> HUNLState:
        """Move past the just-completed street: transition to next street or showdown."""
        new_tokens = state.betting_tokens + (state.current_street_tokens,)
        flushed = replace(state, betting_tokens=new_tokens, current_street_tokens=())
        next_street_start = min(flushed.contributions)
        if flushed.street == Street.RIVER:
            return replace(
                flushed,
                street=Street.SHOWDOWN,
                cur_player=-1,
                street_start_contrib=next_street_start,
            )
        if any(flushed.all_in):
            # All-in run-out: emit one card at a time via sequential chance
            # nodes, regardless of street, until the board has 5 cards.
            return replace(
                flushed,
                cur_player=-1,
                pending_board_deals=1,
                street_history=(),
                street_aggressor=-1,
                street_num_raises=0,
                to_call=0,
                street_start_contrib=next_street_start,
            )
        next_street = Street(int(flushed.street) + 1)
        deals = _CARDS_TO_DEAL[next_street]
        return replace(
            flushed,
            street=next_street,
            cur_player=-1,
            pending_board_deals=deals,
            street_history=(),
            street_aggressor=-1,
            street_num_raises=0,
            to_call=0,
            street_start_contrib=next_street_start,
        )

    def _after_board_dealt(self, state: HUNLState) -> HUNLState:
        """Called after all pending board cards for the street have been dealt."""
        if any(state.all_in):
            # Run-out: keep dealing one card at a time until the board has
            # 5 cards, then go to showdown.
            if len(state.board) >= 5:
                return replace(state, street=Street.SHOWDOWN, cur_player=-1)
            return replace(state, cur_player=-1, pending_board_deals=1)
        return replace(state, cur_player=state.config.postflop_oop_player)

    def _board_card_outcomes(self, state: HUNLState) -> list[tuple[Action, float]]:
        held: set[Card] = set()
        if state.hole_cards:
            held.update(state.hole_cards[0])
            held.update(state.hole_cards[1])
        held.update(state.board)
        remaining = [
            Card(r, s) for r in range(2, 15) for s in range(4) if Card(r, s) not in held
        ]
        if not remaining:
            return []
        p = 1.0 / len(remaining)
        return [(card_to_int(c), p) for c in remaining]


def _enumerate_preflop_hole_outcomes() -> list[tuple[Action, float]]:
    cards = [Card(r, s) for r in range(2, 15) for s in range(4)]
    outcomes: list[Action] = []
    n = len(cards)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(n):
                if k in (i, j):
                    continue
                for m in range(k + 1, n):
                    if m in (i, j):
                        continue
                    outcomes.append(
                        _pack_hole_outcome(cards[i], cards[j], cards[k], cards[m])
                    )
    total = len(outcomes)
    p = 1.0 / total if total else 0.0
    return [(a, p) for a in outcomes]


def _normalize_hole_action(
    action: object,
) -> tuple[tuple[Card, Card], tuple[Card, Card]]:
    """Accept either a packed-int hole outcome or a nested tuple of Cards."""
    if isinstance(action, tuple):
        return action  # type: ignore[return-value]
    if not isinstance(action, (int, str)):
        raise TypeError(
            f"_normalize_hole_action: expected packed-int Action or nested "
            f"tuple of Cards, got {type(action).__name__}"
        )
    cards = _unpack_hole_outcome(int(action))
    return ((cards[0], cards[1]), (cards[2], cards[3]))


def _pack_hole_outcome(c0: Card, c1: Card, c2: Card, c3: Card) -> int:
    return (
        (card_to_int(c0) << 24)
        | (card_to_int(c1) << 16)
        | (card_to_int(c2) << 8)
        | card_to_int(c3)
    )


def _unpack_hole_outcome(action: Action) -> tuple[Card, Card, Card, Card]:
    c0 = int_to_card((action >> 24) & 0xFF)
    c1 = int_to_card((action >> 16) & 0xFF)
    c2 = int_to_card((action >> 8) & 0xFF)
    c3 = int_to_card(action & 0xFF)
    return (c0, c1, c2, c3)
