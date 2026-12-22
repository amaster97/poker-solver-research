"""The README example, including a direct check that uses no solver traversal."""

import json
from math import exp
from pathlib import Path

import pytest
from poker_solver.__main__ import report
from poker_solver.spots import data_name
from samples.replay import limp_check, river_summary


@pytest.mark.parametrize("tau", [0.05, 0.01, 0.0025])
def test_bluff_catchers_by_hand(tau):
    """Independently reconstruct the bet posterior and payoff from the saved profile."""
    path = Path(__file__).parent / "data" / "river" / data_name("B", tau)
    strategy = json.loads(path.read_text())["log_strategy"]

    def bet(hand):
        return exp(strategy[f"{hand}|2c4s9dTdJh|r|"][1])

    # On Td 9d 4s 2c Jh the value hands are a straight, top two and a set.
    value = 1.5 * bet("QcKh") + bet("ThJc") + 0.5 * bet("4h4c")
    bluff = bet("6dAd") + 2 * bet("6s7s")
    win = bluff / (bluff + value)
    gap = 20 * win - 10 * (1 - win)
    call = 1 / (1 + exp(-gap / (20 * tau)))
    for hand in ("9sTs", "8s8c", "3d3c"):
        stored = exp(strategy[f"{hand}|2c4s9dTdJh|r|b1000"][1])
        assert stored == pytest.approx(call, abs=1e-11)
    if tau == 0.01:
        assert f"{call:.2%}" == "57.25%"
        assert f"{win:.3%}" == "33.528%"


def test_three_methods_and_misspecified_control():
    table = report("B", 0.01, control=True)
    assert table.count("57.25%") == 3
    for method in ("Dense Newton", "Newton-Krylov", "Mirror descent"):
        assert method in table
    metrics = [
        float(line.split()[-1])
        for line in table.splitlines()
        if "Residual under" in line
    ]
    own_residual, qre_residual = metrics
    assert own_residual < 1e-10
    assert qre_residual > 1e-3


def test_archived_numbers():
    # An independent enumeration of 1,624,350 ordered, disjoint private deals.
    assert limp_check() == pytest.approx(0.35855994326, abs=1e-10)
    count, medians = river_summary()
    assert count == 70
    assert medians == pytest.approx(
        {
            "checkdown": 0.480762958631488,
            "qre": 0.025222705361761327,
            "early_stop": 0.005435320130421944,
        },
        abs=1e-12,
    )
