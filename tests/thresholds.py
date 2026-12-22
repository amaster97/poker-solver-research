"""Small-game numerical thresholds and hand-computed checks.

The condition-number estimate is local to a fixed point. It serves as
a diagnostic, never as a global convergence guarantee.
"""

O1_FACTOR = 2.0
O1_INSTRUMENT_PERTURBATION = 1e-7
O1_INSTRUMENT_SLACK = 1.01


def o1_bound(kappa: float, residual: float) -> float:
    return O1_FACTOR * kappa * residual


SELF_CERT_TOL = 1e-10
O2_TEST_TOL = 1e-6
O3_TEMPERATURE = 0.1
O3_ROW = "11|pb"
O3_ACTION = 1  # call facing a bet in Kuhn
O3_MISS_FRACTION = 0.5

V1_SWEEPS = (1, 2, 10, 100)
V2_TOL = 1e-10
V3_ORACLE_SELF_CERT_TOL = 1e-10
V3_ENGINE_TOL = 1e-6
V3_TAUS = (0.05, 0.01, 0.0025)
# (description, pot at the decision in BB, tau, T in BB or None)
V9_POT_EXAMPLES: tuple[tuple[str, float, float | None, float | None], ...] = (
    ("river, pot 10, villain bets 5; hero to act", 15.0, 0.01, 0.15),
    (
        "same river, hero raises to 15; villain to act (10 to call excluded)",
        30.0,
        None,
        None,
    ),
    (
        "flop, 6 from the blinds' calls + 1 dead ante (posted by nobody); first to act",
        7.0,
        None,
        None,
    ),
)
