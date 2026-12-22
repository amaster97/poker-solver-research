"""Two exactly priced Kuhn policies and a DCFR convergence check."""

import pytest
from poker_solver.best_response import best_response, expected_value, exploitability

from poker_solver.dcfr import DCFRSolver
from poker_solver.games import KuhnPoker


def test_kuhn_equilibrium():
    # One equilibrium from the family, with the first player bluffing J at 1/3.
    # Rows list bet (or call) probabilities in J, Q, K order.
    aggressive = {
        "": (1 / 3, 0, 1),
        "pb": (0, 2 / 3, 1),
        "p": (1 / 3, 0, 1),
        "b": (0, 1 / 3, 1),
    }
    policy = {
        f"{card}|{history}": [1 - p, p]
        for history, row in aggressive.items()
        for card, p in enumerate(row, start=11)
    }
    game = KuhnPoker()
    assert expected_value(game, policy) == pytest.approx(-1 / 18)
    assert exploitability(game, policy) == pytest.approx(0, abs=1e-14)


def test_uniform_opponent_does_not_reveal_hidden_cards():
    game = KuhnPoker()
    # Against uniform play the first player's three best payoffs are
    # -1/2, 1/2, 3/2. The second player's are -3/4, 1/4, 7/4.
    assert best_response(game, {}, 0)[0] == pytest.approx(1 / 2)
    assert best_response(game, {}, 1)[0] == pytest.approx(5 / 12)
    assert exploitability(game, {}) == pytest.approx(11 / 24)


def test_dcfr_average_on_kuhn():
    game = KuhnPoker()
    policy = DCFRSolver(game).solve(1_000)
    assert len(policy) == 12
    assert expected_value(game, policy) == pytest.approx(-1 / 18, abs=0.005)
    assert 0 <= exploitability(game, policy) < 0.02
