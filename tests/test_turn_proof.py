"""Exact turn values and archived labels are separate kinds of evidence."""

from fractions import Fraction

import pytest

from native.turn_proof import verify
from studies.scale import check_deals, example, features, gap, read


def test_exact_turn_values():
    full, cut, entry = verify()
    assert full == 10 and cut == Fraction(28885, 3267)
    assert entry == {
        "AdJc": Fraction(-65, 99),
        "QhQs": Fraction(-155, 99),
        "6d4d": Fraction(-145, 33),
    }


def test_identical_old_features_cannot_fit_both_archived_targets():
    rows = read("scale.csv")
    inputs, targets = [], []
    for row in read("scale_games.csv"):
        pot = int(row["pot_bb"])
        game = example(pot, int(row["stack_bb"]), rows)
        inputs.append(features(game))
        values = {
            (int(r["seat"]), r["hand"]): float(r[f"ev_{pot}bb"]) / pot for r in rows
        }
        check_deals(game, values)
        targets.append(values)
    assert len(inputs[0]) == 2707
    assert inputs[0][:-1] == inputs[1][:-1] == inputs[2][:-1]
    assert [x[-1] for x in inputs] == [0.25, 0.125, 0.0625]
    delta, key = gap(targets[0], targets[1])
    assert key == (0, "4sKs")
    assert delta / 2 == pytest.approx(0.013150215148925781, abs=1e-12)
    assert targets[1] == targets[2]
