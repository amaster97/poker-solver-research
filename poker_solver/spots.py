"""Small river games with explicit ranges and an enumerated reference answer.

Player 0 is in position. Player 1 acts first. All three games start with
a 10 BB pot, allow one bet size and end after a fold, call or two checks.
"""

from __future__ import annotations

from poker_solver.card import Card, parse_board
from poker_solver.hunl import HUNLConfig, Street
from poker_solver.ranges import HoldemSpot


def _hand(s: str) -> tuple[Card, Card]:
    a, b = parse_board(s)
    return (a, b)


def _config(board: str, fractions: tuple[float, ...], raise_cap: int = 1) -> HUNLConfig:
    return HUNLConfig(
        starting_stack=5000,
        small_blind=50,
        big_blind=100,
        ante=0,
        starting_street=Street.RIVER,
        initial_board=tuple(parse_board(board)),
        initial_pot=1000,
        initial_contributions=(500, 500),
        initial_hole_cards=(),
        postflop_raise_cap=raise_cap,
        bet_size_fractions=fractions,
        include_all_in=False,
    )


def _spot(board, fractions, h0, h1, weights=None) -> HoldemSpot:
    return HoldemSpot(
        _config(board, fractions),
        (tuple(_hand(h) for h in h0), tuple(_hand(h) for h in h1)),
        weights,
    )


#: name -> spot. A: dry board, one card-sharing pair across the sides (an
#: incompatible pair), half-pot bet. B: wet board, non-uniform range weights,
#: pot-size bet. C: paired board, three-quarter-pot bet, 4 hands a side.
TINY_RIVERS: dict[str, HoldemSpot] = {
    "A": _spot(
        "As 7c 2d Kh 5s",
        (0.5,),
        ("Ah Qd", "Kd Qc", "7d 7h", "9c 8c", "4h 3h"),
        ("Ad Jc", "Kc Jd", "Qh Qs", "9c 6h", "6d 4d"),
    ),
    "B": _spot(
        "Td 9d 4s 2c Jh",
        (1.0,),
        ("Qd Kd", "Ts 9s", "Ah 5h", "8c 8s", "3d 3c"),
        ("Qc Kh", "Jc Th", "Ad 6d", "4c 4h", "7s 6s"),
        ((1.0, 0.5, 2.0, 1.0, 0.25), (1.5, 1.0, 1.0, 0.5, 2.0)),
    ),
    "C": _spot(
        "8s 8h 3c Qd 6s",
        (0.75,),
        ("8d 7d", "Qs Jh", "Ac 3d", "9h 9c"),
        ("Qh Th", "As Ks", "6c 6h", "Kd Jd"),
    ),
}

#: tau levels with stored answers.
ORACLE_TAUS = (0.05, 0.01, 0.0025)


def data_name(name: str, tau: float) -> str:
    return f"tiny_river_{name}_pot_tau{tau:g}.json"
