"""A small turn game and two controlled continuation problems."""

from __future__ import annotations

from poker_solver.ranges import HoldemSpot

from poker_solver.card import Card, parse_board
from poker_solver.hunl import HUNLConfig, Street


def _hand(s: str) -> tuple[Card, Card]:
    a, b = parse_board(s)
    return (a, b)


TURN_CONFIG = HUNLConfig(
    starting_stack=5000,
    small_blind=50,
    big_blind=100,
    ante=0,
    starting_street=Street.TURN,
    initial_board=tuple(parse_board("As 7c 2d Kh")),
    initial_pot=1000,
    initial_contributions=(500, 500),
    initial_hole_cards=(),
    postflop_raise_cap=1,
    bet_size_fractions=(0.5,),
    include_all_in=False,
)

#: p0's "Jc Td" is incompatible with every p1 hand (zero mass).
TINY_TURN = HoldemSpot(
    TURN_CONFIG,
    (
        tuple(_hand(h) for h in ("Ah Qd", "7d 7h", "Jc Td")),
        tuple(_hand(h) for h in ("Jc 9c", "Qh Td", "Jc 6d")),
    ),
)


# ---- a synthetic system with a KNOWN fold (CHECK r1 B1, positive control) ------------
import math  # noqa: E402

import numpy as np  # noqa: E402
from poker_solver.newton import _SystemBase  # noqa: E402

#: Component 0 solves z0 = lam * q0(z0) with q0 = 1 / ((z0 - 3)^2 + 1), i.e.
#: lam = z0^3 - 6 z0^2 + 10 z0 along the solution set: increasing from (0, 0),
#: a local maximum (a FOLD) at z0 = 2 - sqrt(2/3), then a local minimum, then
#: increasing again. The branch from uniform play (z = 0 at small lam) ends at
#: the fold; past it the only solution near lam is on the far branch.
FOLD_Z = 2.0 - math.sqrt(2.0 / 3.0)
FOLD_LAM = FOLD_Z**3 - 6.0 * FOLD_Z**2 + 10.0 * FOLD_Z
FOLD_TARGET_LAM = 8.0  # its solution is z0 = 4 (far branch)


class FoldSystem(_SystemBase):
    """F(z, lam) = z - lam q(z) (s = 1), with the fold of component 0 above and
    n - 1 weakly coupled components (q_k = 0.002 tanh z_{k-1}; the Jacobian is
    lower triangular with unit diagonal there). On the branch dF0/dz0 =
    1 + 2 z0 (z0 - 3) / ((z0 - 3)^2 + 1): 1 at z0 = 0, 0 at the fold."""

    def __init__(self, n: int = 12, c: float = 1.0) -> None:
        super().__init__()
        self.n = n
        self.c = c  # 1.0: the fold control; 3.3: the near-miss variant (no fold)
        self.s = np.ones(n)
        self.hold = np.zeros(n, dtype=bool)

    def _q_over_s(self, z: np.ndarray) -> np.ndarray:
        q = np.empty_like(z)
        q[0] = 1.0 / ((z[0] - 3.0) ** 2 + self.c)
        q[1:] = 0.002 * np.tanh(z[:-1])
        return q

    @staticmethod
    def sigma_jump(z_a: np.ndarray, z_b: np.ndarray) -> float:
        return float(
            np.max(np.abs(1.0 / (1.0 + np.exp(-z_a)) - 1.0 / (1.0 + np.exp(-z_b))))
        )

    @staticmethod
    def j00(z0: float, lam: float) -> float:
        """dF0/dz0 at (z0, lam); the other eigenvalues of dF/dz are exactly 1."""
        return 1.0 + 2.0 * lam * (z0 - 3.0) / ((z0 - 3.0) ** 2 + 1.0) ** 2


#: The near-miss variant (rank 1 pre-registration, V0b): q0 = 1 / ((z0 - 3)^2 + 3.3),
#: so lam = z0^3 - 6 z0^2 + 12.3 z0 rises everywhere (slope >= 0.3): no fold,
#: but the eigenvalue dips to about 0.07 near z0 = 2.
NEAR_MISS_C = 3.3


def near_miss_answer(lam: float, n: int = 12) -> np.ndarray:
    """The analytic answer of FoldSystem(n, NEAR_MISS_C) at lam (the unique branch)."""
    roots = np.roots([1.0, -6.0, 9.0 + NEAR_MISS_C, -lam])
    real = roots[np.abs(roots.imag) < 1e-9].real
    assert real.size == 1, roots
    z = np.empty(n)
    z[0] = real[0]
    for k in range(1, n):
        z[k] = lam * 0.002 * np.tanh(z[k - 1])
    return z
