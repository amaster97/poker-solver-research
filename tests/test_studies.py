"""Freeze the reported summaries and the distinction between three error measures."""

from statistics import median

import pytest

from samples.replay import missed_limits
from studies.replay import classify, reference_widths, sampling, timing


def test_reference_precision_is_not_a_network_score():
    widths = reference_widths()
    assert median(widths[2000]) == pytest.approx(0.003551562988, abs=1e-12)
    assert max(widths[2000]) == pytest.approx(0.010344739614, abs=1e-12)
    assert max(widths[16000]) == pytest.approx(0.000237440588, abs=1e-12)
    width = max(widths[2000])
    assert classify(0.060, width, 0.075) == "within"
    assert classify(0.070, width, 0.075) == "undecided"
    assert classify(0.090, width, 0.075) == "outside"
    assert classify(0.0625, 0.0625, 0.125) == "undecided"
    with pytest.raises(ValueError):
        classify(float("nan"), width, 0.075)


def test_paired_timing_and_coverage_failures():
    saved, ratios, gaps = timing()
    assert f"{saved:.2%}" == "4.94%"
    assert f"{max(ratios):.3f}" == "5.282"
    assert min(ratios) > 2
    assert max(gaps.values()) < 0.10
    assert missed_limits() == {"checkdown": 70, "qre": 17, "early_stop": 1}


def test_sampling_changes_direction_with_game_and_weighting():
    changes = sampling()
    assert changes["Dealer"][0] == pytest.approx(-1.317673929, abs=1e-8)
    assert changes["SB-IP"][0] == pytest.approx(0.513465882, abs=1e-8)
    assert changes["SB-IP"][1] < 0
