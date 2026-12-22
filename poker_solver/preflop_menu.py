"""Preflop bet sizes, raise rules and integer-chip rounding."""

from __future__ import annotations

import math

DEFAULT_PREFLOP_OPEN_SIZES_BB: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0)

DEFAULT_PREFLOP_RERAISE_MULTIPLIERS: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0)

PREFLOP_RERAISE_RULE_RAISE_TO_MULTIPLE: str = "raise_to_multiple_v2"
PREFLOP_RERAISE_RULE_INCREMENT_MULTIPLE: str = "increment_multiple_v1"
PREFLOP_RERAISE_RULES: frozenset[str] = frozenset(
    {PREFLOP_RERAISE_RULE_RAISE_TO_MULTIPLE, PREFLOP_RERAISE_RULE_INCREMENT_MULTIPLE}
)
DEFAULT_PREFLOP_RERAISE_RULE: str = PREFLOP_RERAISE_RULE_RAISE_TO_MULTIPLE
DEFAULT_PREFLOP_DEEP_RERAISE_MULTIPLIERS: tuple[float, ...] = (2.0, 4.0)
DEFAULT_DEEP_MULTIPLIERS_FROM_LEVEL: int = 4
DEFAULT_PREFLOP_RAISE_CAP: int = 6
DEFAULT_CAP_ALLOWS_ALL_IN: bool = True


def check_preflop_reraise_rule(
    rule: object, *, where: str = "preflop_reraise_rule"
) -> str:
    """Return ``rule`` as a validated str; raise ``ValueError`` on anything else.

    Loud by design: a tree built under an unknown rule would be a tree nobody
    can reproduce, so a typo / foreign tag is refused, never defaulted.
    """
    if isinstance(rule, bool) or not isinstance(rule, str):
        raise TypeError(f"{where}: expected str, got {type(rule).__name__}")
    if rule not in PREFLOP_RERAISE_RULES:
        raise ValueError(
            f"{where}: unknown preflop re-raise rule {rule!r}; "
            f"expected one of {sorted(PREFLOP_RERAISE_RULES)}"
        )
    return rule


def preflop_min_reraise_to(opp_contrib: int, last_bet_size: int, big_blind: int) -> int:
    """Add at least the last raise increment or one big blind."""
    return int(opp_contrib) + max(int(last_bet_size), int(big_blind))


def preflop_reraise_to(
    rule: str,
    multiplier: float,
    *,
    opp_contrib: int,
    last_bet_size: int,
    big_blind: int,
) -> int:
    """Raw (pre-floor, pre-cap) raise-to TOTAL for one re-raise multiplier.

    ``opp_contrib`` is the opponent's current total (their raise-to; the dead
    ante is never part of it), ``last_bet_size`` their last raise increment.

    * ``raise_to_multiple_v2`` (default) uses ``round(mult x opp_contrib)``.
    * ``increment_multiple_v1`` (legacy): ``opp_contrib + round(mult x
      max(last_bet_size, big_blind))``.

    Rounding is half away from zero. Callers
    clamp the result up to :func:`preflop_min_reraise_to`, cap it at the
    all-in total and apply the collapse rules — identically for both rules.
    """
    rule = check_preflop_reraise_rule(rule)
    if rule == PREFLOP_RERAISE_RULE_RAISE_TO_MULTIPLE:
        return _round_half_up(float(multiplier) * float(opp_contrib))
    prev_bet = max(int(last_bet_size), int(big_blind))
    return int(opp_contrib) + _round_half_up(float(multiplier) * float(prev_bet))


def _round_half_up(x: float) -> int:
    """Round a nonnegative chip amount to the nearest integer, ties up."""
    return math.floor(x + 0.5)
