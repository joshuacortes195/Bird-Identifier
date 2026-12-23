"""The math behind the INT8 against full precision check."""

from __future__ import annotations

import numpy as np
import pytest

from wildlife.eval.compare import accuracy_report, paired_difference, wilson_interval


def test_wilson_matches_a_known_value():
    # textbook case, 50 out of 100
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)


def test_wilson_stays_inside_zero_and_one():
    assert wilson_interval(10, 10)[1] <= 1.0 + 1e-12
    assert wilson_interval(0, 10)[0] >= -1e-12
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_accuracy_and_difference_on_a_tiny_case():
    # full model gets all 4, small one misses the last
    targets = np.array([0, 1, 2, 3])
    full = np.eye(6)[targets]
    small = np.eye(6)[[0, 1, 2, 5]]
    assert accuracy_report(full, targets)["top1"]["accuracy"] == 1.0
    assert accuracy_report(small, targets)["top1"]["accuracy"] == 0.75
    d = paired_difference(small, full, targets)
    assert d["difference"] == pytest.approx(-0.25)
    assert d["margin95"] == pytest.approx(1.96 * 0.5 / 2)
