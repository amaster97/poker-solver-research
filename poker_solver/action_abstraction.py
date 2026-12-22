"""Legal actions and integer-chip bet sizes for heads-up hold'em.

Postflop raises are multiples of this street's wager. Preflop raises
follow the rule in preflop_menu. An all-in may merge with a nearby size.
"""

from __future__ import annotations

from dataclasses import dataclass

from poker_solver.preflop_menu import (
    DEFAULT_DEEP_MULTIPLIERS_FROM_LEVEL,
    DEFAULT_PREFLOP_DEEP_RERAISE_MULTIPLIERS,
    DEFAULT_PREFLOP_OPEN_SIZES_BB,
    DEFAULT_PREFLOP_RERAISE_MULTIPLIERS,
    DEFAULT_PREFLOP_RERAISE_RULE,
    _round_half_up,
    preflop_min_reraise_to,
    preflop_reraise_to,
)

ACTION_FOLD: int = 0
ACTION_CHECK: int = 1
ACTION_CALL: int = 2
ACTION_BET_33: int = 3
ACTION_BET_75: int = 4
ACTION_BET_100: int = 5
ACTION_BET_150: int = 6
ACTION_BET_200: int = 7
ACTION_RAISE_33: int = 8
ACTION_RAISE_75: int = 9
ACTION_RAISE_100: int = 10
ACTION_RAISE_150: int = 11
ACTION_RAISE_200: int = 12
ACTION_ALL_IN: int = 13

_BET_ACTION_IDS: tuple[int, ...] = (
    ACTION_BET_33,
    ACTION_BET_75,
    ACTION_BET_100,
    ACTION_BET_150,
    ACTION_BET_200,
)

_RAISE_ACTION_IDS: tuple[int, ...] = (
    ACTION_RAISE_33,
    ACTION_RAISE_75,
    ACTION_RAISE_100,
    ACTION_RAISE_150,
    ACTION_RAISE_200,
)

_PREFLOP_INT: int = 0
_FLOP_INT: int = 1
_TURN_INT: int = 2
_RIVER_INT: int = 3

# Legacy flat default (back-compat): a single menu applied to every street.
_DEFAULT_BET_FRACTIONS: tuple[float, ...] = (0.33, 0.75, 1.00, 1.50, 2.00)

DEFAULT_FLOP_BET_FRACTIONS: tuple[float, ...] = (0.33, 0.75, 1.25)
DEFAULT_TURN_BET_FRACTIONS: tuple[float, ...] = (0.33, 0.75, 1.50)
DEFAULT_RIVER_BET_FRACTIONS: tuple[float, ...] = (0.15, 0.33, 0.75, 1.50)

# The default raise is three times the bet faced. All-in is a separate action.
_DEFAULT_RAISE_SIZE_XS: tuple[float, ...] = (3.0,)


@dataclass(frozen=True)
class ActionAbstractionConfig:
    """Game-wide abstraction parameters. Kept as a sibling helper for callers
    that prefer a single config object; not embedded in :class:`ActionContext`
    so the latter can carry only the per-decision fields the abstraction
    actually reads.

    ``bet_size_fractions`` is the legacy flat menu (back-compat): when the
    per-street menus are ``None`` it applies to every street. ``raise_size_xs``
    are multipliers of the bet faced."""

    bet_size_fractions: tuple[float, ...] = _DEFAULT_BET_FRACTIONS
    flop_bet_fractions: tuple[float, ...] | None = None
    turn_bet_fractions: tuple[float, ...] | None = None
    river_bet_fractions: tuple[float, ...] | None = None
    raise_size_xs: tuple[float, ...] = _DEFAULT_RAISE_SIZE_XS
    preflop_raise_cap: int = 4
    postflop_raise_cap: int = 2
    force_allin_threshold_bb: int = 1
    min_bet_bb: int = 1
    include_all_in: bool = True
    # Allow the out-of-position player to lead using the full flop menu.
    flop_allow_donk: bool = False
    flop_donk_sizes: tuple[float, ...] = (0.33,)
    cap_allows_all_in: bool = True
    # Seat that is OOP / first-to-act at symmetric postflop nodes. Default P1
    # preserves the legacy BB-OOP tree; preflop order is unaffected.
    postflop_oop_player: int = 1
    preflop_open_sizes_bb: tuple[float, ...] = DEFAULT_PREFLOP_OPEN_SIZES_BB
    preflop_reraise_multipliers: tuple[float, ...] = DEFAULT_PREFLOP_RERAISE_MULTIPLIERS
    preflop_deep_reraise_multipliers: tuple[float, ...] | None = (
        DEFAULT_PREFLOP_DEEP_RERAISE_MULTIPLIERS
    )
    deep_multipliers_from_level: int = DEFAULT_DEEP_MULTIPLIERS_FROM_LEVEL
    preflop_reraise_rule: str = DEFAULT_PREFLOP_RERAISE_RULE
    dead_ante: int = 0
    allow_first_in_limp: bool = True


@dataclass(frozen=True)
class ActionContext:
    pot: int
    to_call: int
    stacks: tuple[int, int]
    contributions: tuple[int, int]
    cur_player: int
    street: int  # Street IntEnum value (0=PREFLOP, 1=FLOP, 2=TURN, 3=RIVER)
    street_num_raises: int
    street_aggressor: int
    big_blind: int
    street_start_contrib: int
    # Legacy flat menu (back-compat). Used for any street whose per-street menu
    # below is None, and for preflop (which has no per-street menu).
    bet_size_fractions: tuple[float, ...] = _DEFAULT_BET_FRACTIONS
    # Per-street opening-bet menus. None => fall back to bet_size_fractions.
    flop_bet_fractions: tuple[float, ...] | None = None
    turn_bet_fractions: tuple[float, ...] | None = None
    river_bet_fractions: tuple[float, ...] | None = None
    # Raise menu of multipliers of the bet faced ON THIS STREET
    # (PrevBetRelative, street money only). Defaults to a single 3.0x size +
    # all-in (offered separately).
    raise_size_xs: tuple[float, ...] = _DEFAULT_RAISE_SIZE_XS
    preflop_raise_cap: int = 4
    postflop_raise_cap: int = 2  # bet + one sized raise per street; jam stays legal at the cap via cap_allows_all_in (postflop raise lines — #54)
    force_allin_threshold_bb: int = 1
    min_bet_bb: int = 1
    include_all_in: bool = True
    # Number of player actions already taken on the current street. Used by the
    # flop opening rule to detect OOP's first-to-act flop decision.
    street_action_count: int = 0
    flop_allow_donk: bool = False
    flop_donk_sizes: tuple[float, ...] = (0.33,)
    cap_allows_all_in: bool = True
    # Seat that is OOP postflop. Carried per decision so donk gating follows
    # the configured position axis instead of assuming P1.
    postflop_oop_player: int = 1
    preflop_open_sizes_bb: tuple[float, ...] = DEFAULT_PREFLOP_OPEN_SIZES_BB
    preflop_reraise_multipliers: tuple[float, ...] = DEFAULT_PREFLOP_RERAISE_MULTIPLIERS
    preflop_deep_reraise_multipliers: tuple[float, ...] | None = (
        DEFAULT_PREFLOP_DEEP_RERAISE_MULTIPLIERS
    )
    deep_multipliers_from_level: int = DEFAULT_DEEP_MULTIPLIERS_FROM_LEVEL
    preflop_reraise_rule: str = DEFAULT_PREFLOP_RERAISE_RULE
    dead_ante: int = 0
    # No-limp toggle: when False the SB's first-in CALL (open-limp) is removed
    # at the preflop root only (mirror of the kernel).
    allow_first_in_limp: bool = True


class BetSizing:
    """Action-id constants grouped for callers that prefer attribute access."""

    FOLD: int = ACTION_FOLD
    CHECK: int = ACTION_CHECK
    CALL: int = ACTION_CALL
    BET_33: int = ACTION_BET_33
    BET_75: int = ACTION_BET_75
    BET_100: int = ACTION_BET_100
    BET_150: int = ACTION_BET_150
    BET_200: int = ACTION_BET_200
    RAISE_33: int = ACTION_RAISE_33
    RAISE_75: int = ACTION_RAISE_75
    RAISE_100: int = ACTION_RAISE_100
    RAISE_150: int = ACTION_RAISE_150
    RAISE_200: int = ACTION_RAISE_200
    ALL_IN: int = ACTION_ALL_IN


def _is_preflop(ctx: ActionContext) -> bool:
    return int(ctx.street) == _PREFLOP_INT


def _bet_menu(ctx: ActionContext) -> tuple[float, ...]:
    """Return the opening-bet pot-fraction menu for ``ctx.street``.

    Selects the per-street menu (flop/turn/river) when present; otherwise
    falls back to the flat ``bet_size_fractions`` (back-compat, and the only
    menu used preflop). The menu length must not exceed the number of bet
    slots (``_BET_ACTION_IDS``); excess entries are silently truncated so a
    misconfigured long menu degrades gracefully rather than indexing past the
    enum."""
    street = int(ctx.street)
    menu: tuple[float, ...] | None
    if street == _FLOP_INT:
        menu = ctx.flop_bet_fractions
    elif street == _TURN_INT:
        menu = ctx.turn_bet_fractions
    elif street == _RIVER_INT:
        menu = ctx.river_bet_fractions
    else:
        menu = None
    if menu is None:
        menu = ctx.bet_size_fractions
    if (
        ctx.flop_donk_sizes
        and not ctx.flop_allow_donk
        and _is_oop_flop_first_action(ctx)
    ):
        return tuple(ctx.flop_donk_sizes[: len(_BET_ACTION_IDS)])
    return tuple(menu[: len(_BET_ACTION_IDS)])


def _raise_menu(ctx: ActionContext) -> tuple[float, ...]:
    """Return the raise multiplier menu (multiples of the bet faced).

    Truncated to the number of raise slots (``_RAISE_ACTION_IDS``) for the
    same graceful-degradation reason as :func:`_bet_menu`."""
    return tuple(ctx.raise_size_xs[: len(_RAISE_ACTION_IDS)])


def _is_oop_flop_first_action(ctx: ActionContext) -> bool:
    """Identify the first flop decision for the player out of position.

    This is the point where the game may restrict leads to a smaller menu.
    The rule follows the idea of a separate donk branch in postflop-solver.
    """
    return (
        int(ctx.street) == _FLOP_INT
        and ctx.cur_player == ctx.postflop_oop_player
        and ctx.street_action_count == 0
        and ctx.to_call == 0
        and ctx.street_aggressor < 0
    )


def _raise_cap(ctx: ActionContext) -> int:
    return ctx.preflop_raise_cap if _is_preflop(ctx) else ctx.postflop_raise_cap


def _min_bet(ctx: ActionContext) -> int:
    return ctx.min_bet_bb * ctx.big_blind


def _force_allin_chip_threshold(ctx: ActionContext) -> int:
    return ctx.force_allin_threshold_bb * ctx.big_blind


def _stack_remaining(ctx: ActionContext) -> int:
    return ctx.stacks[ctx.cur_player]


def _min_raise_increment(ctx: ActionContext) -> int:
    return max(ctx.to_call, ctx.big_blind)


def _bet_amount_for_fraction(ctx: ActionContext, fraction: float) -> int:
    raw = int(round(ctx.pot * fraction))
    return max(raw, _min_bet(ctx))


def _raise_to_for_multiplier(ctx: ActionContext, multiplier: float) -> int:
    """Raise-to total (whole-hand contribution) for a "multiple of the bet
    faced" raise.

    For a 3x raise, multiply the current street wager by three. The bet
    street is what the aggressor has put in SINCE the street began
    (``contributions[aggressor] - street_start_contrib``): for a raise over a
    bet that is the bet; for a re-raise it is the previous raise-to on this
    street. The raise-to on the street is ``round(bet_faced_on_street x
    multiplier)``; the raiser's new whole-hand contribution adds back the
    street-start level. Clamped up to the min-raise floor
    (``aggressor_contrib + max(to_call, big_blind)``, whole-hand) so a small
    multiplier can never produce an illegal under-raise. The all-in / skip
    rules live in the callers and are unchanged.

    Example (river after check-check, 350 each from preflop, bet 231): the
    street bet is 231, so 3x = raise to 693 on the street = 1043 whole-hand.
    Ties in postflop rounding go to the even integer."""
    aggressor_contrib = ctx.contributions[ctx.street_aggressor]
    bet_faced_on_street = aggressor_contrib - ctx.street_start_contrib
    raise_to = ctx.street_start_contrib + int(round(bet_faced_on_street * multiplier))
    min_raise_to = aggressor_contrib + _min_raise_increment(ctx)
    return max(raise_to, min_raise_to)


def _is_preflop_root_open_node(ctx: ActionContext) -> bool:
    """The SB facing the BB blind: no voluntary raise yet (the BB blind counts
    as raise 1). The kernel's absolute-open branch; also the only node where
    the no-limp toggle acts (the SB's first-in CALL is the open-limp)."""
    return (
        _is_preflop(ctx)
        and ctx.to_call > 0
        and ctx.cur_player == 0
        and ctx.street_aggressor == 1
        and ctx.street_num_raises <= 1
    )


def _preflop_collapsed(
    raise_to: int, *, max_to: int, stack: int, dead_ante: int, seen: list[int]
) -> bool:
    """The kernel's drop test for one sized preflop wager: all-in covers it
    (``raise_to >= max_to``), Rule A (<= 10% of the all-in chips behind),
    Rule B (post-call SPR below 0.5, dead ante in the resulting pot), or a
    duplicate amount (first size wins)."""
    remaining_after = max_to - raise_to
    resulting_pot = 2 * raise_to + dead_ante
    return (
        raise_to >= max_to
        or float(remaining_after) <= (1.0 - _ALLIN_MERGE_FRAC) * float(stack)
        or float(remaining_after) < _RAISE_COLLAPSE_SPR * float(resulting_pot)
        or raise_to in seen
    )


def _preflop_active_reraise_multipliers(ctx: ActionContext) -> tuple[float, ...]:
    """The ladder at this re-raise node: the deep (trimmed) menu at raise
    levels >= ``deep_multipliers_from_level`` (level = ``street_num_raises +
    1``; BB blind = 1, open = 2, 3-bet = 3, 4-bet = 4), else the base menu."""
    level = ctx.street_num_raises + 1
    deep = ctx.preflop_deep_reraise_multipliers
    if deep is not None and level >= ctx.deep_multipliers_from_level:
        return tuple(deep[: len(_RAISE_ACTION_IDS)])
    return tuple(ctx.preflop_reraise_multipliers[: len(_RAISE_ACTION_IDS)])


def _preflop_raise_slots(ctx: ActionContext) -> list[int | None]:
    """Per RAISE slot (facing a bet preflop): the raise-to TOTAL the kernel
    assigns, or ``None`` for a slot the kernel drops (collapsed / duplicate).

    At the SB root the slots are the absolute opens (``open_to_N``: slot i =
    ``preflop_open_sizes_bb[i]`` x BB, floored at the kernel's
    ``cur_contrib + max(to_call, big_blind)``). At every later facing-bet
    node they are the re-raise ladder applied by ``preflop_reraise_rule``
    (:func:`preflop_menu.preflop_reraise_to`), floored at the opponent's total
    + their last increment (:func:`preflop_menu.preflop_min_reraise_to`; the
    opponent's last increment is exactly ``to_call`` at a heads-up preflop
    re-raise node, which is what the kernel's ``last_bet_size`` holds there).
    """
    cur_contrib = ctx.contributions[ctx.cur_player]
    stack = _stack_remaining(ctx)
    max_to = cur_contrib + stack
    bb = ctx.big_blind
    if _is_preflop_root_open_node(ctx):
        floor = cur_contrib + max(ctx.to_call, bb)
        candidates = [
            min(max(_round_half_up(float(size_bb) * bb), floor), max_to)
            for size_bb in ctx.preflop_open_sizes_bb[: len(_RAISE_ACTION_IDS)]
        ]
    else:
        opp_contrib = ctx.contributions[1 - ctx.cur_player]
        last_increment = ctx.to_call
        floor = preflop_min_reraise_to(opp_contrib, last_increment, bb)
        min_raise_to = cur_contrib + max(ctx.to_call, bb)
        candidates = [
            min(
                max(
                    preflop_reraise_to(
                        ctx.preflop_reraise_rule,
                        mult,
                        opp_contrib=opp_contrib,
                        last_bet_size=last_increment,
                        big_blind=bb,
                    ),
                    floor,
                    min_raise_to,
                ),
                max_to,
            )
            for mult in _preflop_active_reraise_multipliers(ctx)
        ]
    slots: list[int | None] = []
    seen: list[int] = []
    for raise_to in candidates:
        if _preflop_collapsed(
            raise_to, max_to=max_to, stack=stack, dead_ante=ctx.dead_ante, seen=seen
        ):
            slots.append(None)
            continue
        seen.append(raise_to)
        slots.append(raise_to)
    return slots


def _preflop_bet_slots(ctx: ActionContext) -> list[int | None]:
    """Per BET slot (the BB's option after an SB limp, ``to_call == 0``
    preflop): the chip DELTA of the kernel's absolute open ``open_to_N``
    (floor ``cur_contrib + big_blind``), or ``None`` for a dropped slot."""
    cur_contrib = ctx.contributions[ctx.cur_player]
    stack = _stack_remaining(ctx)
    max_to = cur_contrib + stack
    bb = ctx.big_blind
    floor = cur_contrib + bb
    slots: list[int | None] = []
    seen: list[int] = []
    for size_bb in ctx.preflop_open_sizes_bb[: len(_BET_ACTION_IDS)]:
        raise_to = min(max(_round_half_up(float(size_bb) * bb), floor), max_to)
        if _preflop_collapsed(
            raise_to, max_to=max_to, stack=stack, dead_ante=ctx.dead_ante, seen=seen
        ):
            slots.append(None)
            continue
        seen.append(raise_to)
        slots.append(raise_to - cur_contrib)
    return slots


def compute_bet_amount(action_id: int, ctx: ActionContext) -> int:
    """Return the chip delta added by an opening bet or an opening all-in."""

    stack = _stack_remaining(ctx)
    if action_id == ACTION_ALL_IN:
        return stack
    if action_id not in _BET_ACTION_IDS:
        raise ValueError(f"compute_bet_amount: action_id {action_id} is not a bet")
    idx = _BET_ACTION_IDS.index(action_id)
    if _is_preflop(ctx):
        slots = _preflop_bet_slots(ctx)
        amount = slots[idx] if idx < len(slots) else None
        if amount is None:
            raise ValueError(
                f"compute_bet_amount: preflop open slot {idx} is not legal here"
            )
        return amount
    fraction = _bet_menu(ctx)[idx]
    amount = _bet_amount_for_fraction(ctx, fraction)
    return min(amount, stack)


def compute_raise_to(action_id: int, ctx: ActionContext) -> int:
    """Return the new ``contributions[cur_player]`` total after a raise/all-in."""

    cur_contrib = ctx.contributions[ctx.cur_player]
    stack = _stack_remaining(ctx)
    max_raise_to = cur_contrib + stack
    if action_id == ACTION_ALL_IN:
        return max_raise_to
    if action_id not in _RAISE_ACTION_IDS:
        raise ValueError(f"compute_raise_to: action_id {action_id} is not a raise")
    idx = _RAISE_ACTION_IDS.index(action_id)
    if _is_preflop(ctx):
        slots = _preflop_raise_slots(ctx)
        raise_to = slots[idx] if idx < len(slots) else None
        if raise_to is None:
            raise ValueError(
                f"compute_raise_to: preflop raise slot {idx} is not legal here"
            )
        return raise_to
    multiplier = _raise_menu(ctx)[idx]
    raise_to = _raise_to_for_multiplier(ctx, multiplier)
    return min(raise_to, max_raise_to)


def _enumerate_bets(ctx: ActionContext) -> list[int]:
    if _is_preflop(ctx):
        # Kernel mirror (BB option after a limp): absolute opens, Rule A/B
        # collapse with the dead ante, no 1-BB force threshold.
        return [
            action_id
            for action_id, delta in zip(_BET_ACTION_IDS, _preflop_bet_slots(ctx))
            if delta is not None
        ]
    stack = _stack_remaining(ctx)
    cur_contrib = ctx.contributions[ctx.cur_player]
    preflop = _is_preflop(ctx)
    seen_amounts: set[int] = set()
    actions: list[int] = []
    force_threshold = _force_allin_chip_threshold(ctx)
    for action_id, fraction in zip(_BET_ACTION_IDS, _bet_menu(ctx)):
        raw_amount = _bet_amount_for_fraction(ctx, fraction)
        remaining_after = stack - raw_amount
        # Same geometric all-in collapse as ``_enumerate_raises``, uniform for
        # bets: the wager's new total commitment is ``cur_contrib + raw_amount``,
        # so the resulting pot if villain calls = 2*(cur_contrib + raw_amount).
        # Postflop is byte-identical (``preflop`` gates both new rules off).
        wager_to = cur_contrib + raw_amount
        resulting_pot = 2 * wager_to
        rule_a = preflop and float(remaining_after) <= (
            1.0 - _ALLIN_MERGE_FRAC
        ) * float(stack)
        rule_b = preflop and float(remaining_after) < _RAISE_COLLAPSE_SPR * float(
            resulting_pot
        )
        if (
            raw_amount >= stack
            or remaining_after <= force_threshold
            or rule_a
            or rule_b
        ):
            continue
        if raw_amount in seen_amounts:
            continue
        seen_amounts.add(raw_amount)
        actions.append(action_id)
    return actions


_ALLIN_MERGE_FRAC = 0.90

_RAISE_COLLAPSE_SPR = 0.5


def _enumerate_raises(ctx: ActionContext) -> list[int]:
    if _is_preflop(ctx):
        # Kernel mirror: absolute opens at the SB root, the configured
        # re-raise rule elsewhere, Rule A/B collapse with the dead ante, no
        # 1-BB force threshold (the kernel has none).
        return [
            action_id
            for action_id, raise_to in zip(_RAISE_ACTION_IDS, _preflop_raise_slots(ctx))
            if raise_to is not None
        ]
    cur_contrib = ctx.contributions[ctx.cur_player]
    stack = _stack_remaining(ctx)
    max_raise_to = cur_contrib + stack
    seen_raise_tos: set[int] = set()
    actions: list[int] = []
    force_threshold = _force_allin_chip_threshold(ctx)
    preflop = False  # the preflop street returned above; rules A/B stay postflop-inert
    for action_id, multiplier in zip(_RAISE_ACTION_IDS, _raise_menu(ctx)):
        raise_to = _raise_to_for_multiplier(ctx, multiplier)
        chips_added = raise_to - cur_contrib
        remaining_after = stack - chips_added  # == max_raise_to - raise_to
        resulting_pot = 2 * raise_to
        rule_a = preflop and float(remaining_after) <= (
            1.0 - _ALLIN_MERGE_FRAC
        ) * float(stack)
        rule_b = preflop and float(remaining_after) < _RAISE_COLLAPSE_SPR * float(
            resulting_pot
        )
        if (
            raise_to >= max_raise_to
            or remaining_after <= force_threshold
            or rule_a
            or rule_b
        ):
            continue
        if raise_to in seen_raise_tos:
            continue
        seen_raise_tos.add(raise_to)
        actions.append(action_id)
    return actions


def enumerate_legal_actions(ctx: ActionContext) -> list[int]:
    """Return the sorted list of legal action IDs for ``ctx``."""

    actions: list[int] = []
    stack = _stack_remaining(ctx)

    if stack <= 0:
        raise AssertionError("unreachable; stack<=0 implies all_in[p]==True")

    facing_bet = ctx.to_call > 0

    if facing_bet:
        actions.append(ACTION_FOLD)
        # No-limp gate (kernel mirror): the SB's first-in CALL at the preflop
        # root is the open-limp and is the ONE action removed when
        # ``allow_first_in_limp`` is False; every other call stays.
        if ctx.allow_first_in_limp or not _is_preflop_root_open_node(ctx):
            actions.append(ACTION_CALL)
    else:
        actions.append(ACTION_CHECK)

    cap = _raise_cap(ctx)
    cap_reached = ctx.street_num_raises >= cap

    flop_no_donk = (
        (not facing_bet)
        and (not ctx.flop_allow_donk)
        and (not ctx.flop_donk_sizes)
        and _is_oop_flop_first_action(ctx)
    )

    if not cap_reached and not flop_no_donk:
        if facing_bet:
            actions.extend(_enumerate_raises(ctx))
        else:
            actions.extend(_enumerate_bets(ctx))

    stack = _stack_remaining(ctx)
    can_actually_raise = stack > ctx.to_call
    all_in_at_cap = ctx.cap_allows_all_in and facing_bet
    if (
        ctx.include_all_in
        and (not cap_reached or all_in_at_cap)
        and not flop_no_donk
        and can_actually_raise
    ):
        actions.append(ACTION_ALL_IN)

    return sorted(actions)
