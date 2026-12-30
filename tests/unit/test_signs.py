"""Tests of the sign of B(x) - I_{0}(x): the exact margins and the decades."""

from __future__ import annotations

import math

import mpmath
import pytest

from sums_of_two_squares_numerics.integrals import HALF, integral_b, nodes
from sums_of_two_squares_numerics.reference import count_b
from sums_of_two_squares_numerics.signs import KAPPA, decades, exact_margins


def test_the_exact_margins_against_a_direct_computation() -> None:
    """The least of B(m) - I_{0}(m + 1) on [2, 9] and [10, 99], from count_b and mpmath."""
    margins = exact_margins(100)
    assert [(m.low, m.high) for m in margins] == [(2, 9), (10, 99)]
    grid = nodes(32, endpoint=HALF)
    with mpmath.workdps(20):
        for margin in margins:
            gaps = {
                m: count_b(m) - float(integral_b(m + 1, grid))
                for m in range(margin.low, margin.high + 1)
            }
            at = min(gaps, key=lambda m: gaps[m])
            assert margin.at == at
            assert margin.least == pytest.approx(gaps[at], abs=1e-9)
            assert margin.negatives == sum(g < 0 for g in gaps.values())
    with pytest.raises(ValueError, match="at least 3"):
        exact_margins(2)


def test_decades_group_the_checkpoints_and_put_the_last_power_below() -> None:
    """10^12-style last point joins the decade below; R and D follow their formulas."""
    xs = [100, 500, 1000, 5000, 10000]
    counts = [43, 177, 330, 1500, 2749]
    groups = decades(xs, counts)
    assert [(d.low, d.points) for d in groups] == [(100, 2), (1000, 3)]
    r = groups[1].r_values[0]
    excess = 330 - float(integral_b(1000, nodes(32, endpoint=HALF)))
    assert r == pytest.approx(excess * math.log(1000) ** 0.75 / math.sqrt(1000), abs=1e-9)
    assert groups[1].deviations[0] == pytest.approx((r - KAPPA) * math.log(1000) ** 0.75)
    assert groups[0].negatives == 0
    low = decades([100, 1000], [1, 330])
    assert (low[0].negatives, low[0].last_negative) == (1, 100)


def test_the_left_cut_by_gauss_against_tanh_sinh() -> None:
    """J by the split Gauss rule against mpmath's tanh-sinh at 10^6, to 1e-13."""
    from sums_of_two_squares_numerics.signs import left_cut, left_cut_tanh_sinh

    with mpmath.workdps(20):
        exact = float(left_cut_tanh_sinh(1e6))
    assert left_cut([1e6])[0] == pytest.approx(exact, rel=1e-13)


def test_the_left_cut_density_refuses_s_off_the_cut() -> None:
    """The integrand lives on 1/4 < s < 1/2 only."""
    from sums_of_two_squares_numerics.signs import left_cut_density

    for s in (0.25, 0.5, 0.6):
        with pytest.raises(ValueError, match="left cut"):
            left_cut_density(mpmath.mpf(s))


def test_z_vanishes_for_counts_equal_to_the_model_with_the_cut() -> None:
    """Counts set to I_{0} + M(2) + J, unrounded: Z and its scaled form are 0."""
    import numpy as np

    from sums_of_two_squares_numerics.signs import (
        _integral_at,
        left_cut,
        model_count_at_two,
        zero_decades,
    )

    xs = [100, 1000, 5000, 10000]
    points = np.array(xs, dtype=np.float64)
    model = _integral_at(points) + model_count_at_two() + left_cut(list(points))
    groups = zero_decades(xs, list(model))
    assert [(d.low, len(d.z_values)) for d in groups] == [(100, 1), (1000, 3)]
    assert all(abs(z) < 1e-9 for d in groups for z in d.z_values)
    assert model_count_at_two() == pytest.approx(1.53794335128, abs=1e-10)
