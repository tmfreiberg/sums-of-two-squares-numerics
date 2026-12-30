"""Tests for classes: the valuation-class predictions.

The reference values are the paper repo's notes on valuation-class
predictions (sections 3 and 4), computed there by a separate script with
uncapped classes cut at a fixed depth and S(H; u) from its own grid.
"""

from __future__ import annotations

import numpy as np
import pytest

from sums_of_two_squares_numerics.classes import ClassPrediction, class_factors, class_predictions
from sums_of_two_squares_numerics.integrals import integral_h, nodes, predicted_ratio
from sums_of_two_squares_numerics.tilted import _exceptional_factor

U = np.array([0.0, 0.05, 0.2, 1 / 3])
CAPS = {2: 10, 3: 6, 5: 6}


@pytest.mark.parametrize("hs", [(0,), (0, 1), (0, 3), (0, 9), (0, 1, 2)])
@pytest.mark.parametrize("p", [2, 3, 5, 7])
@pytest.mark.parametrize("cap", [1, 2, 6])
def test_the_classes_add_up_to_the_local_factor(hs: tuple[int, ...], p: int, cap: int) -> None:
    """The sum over V of S_p(H; u; V) is S_p(H; u) from the ball recursion, to 10^-14."""
    total = sum(class_factors(hs, p, cap, U).values())
    assert np.max(np.abs(total / _exceptional_factor(hs, p, U) - 1)) < 1e-14


def test_k_one_shares_are_the_haar_measures() -> None:
    """For H = {0} at 3, cap 4: classes 0, 2 and 4-or-more, with shares 8/9, 8/81 and 1/81.

    lambda_3(v) = (2/3) 3^(-v) at even v, over delta_3 = 3/4; the weight's
    c_3(0) = 4/3 is exactly 1/delta_3, so the factors at u = 0 are the shares.
    """
    shares = {v: float(a[0]) for v, a in class_factors([0], 3, 4, np.zeros(1)).items()}
    assert sorted(shares) == [(0,), (2,), (4,)]
    assert shares[(0,)] == pytest.approx(8 / 9, rel=1e-14)
    assert shares[(2,)] == pytest.approx(8 / 81, rel=1e-14)
    assert shares[(4,)] == pytest.approx(1 / 81, rel=1e-13)


def test_a_set_with_one_class_at_three() -> None:
    """{0,3} at 3 has the single class (0,0): if 3 | n, one of n, n + 3 has nu_3 = 1."""
    assert list(class_factors([0, 3], 3, 6, U)) == [(0, 0)]


SECTION_3 = {
    ((0,), 2): {
        (0,): ("0.98170", "0.98658"),
        (4,): ("1.05673", "1.04129"),
        (8,): ("1.15155", "1.10623"),
    },
    ((0, 1), 2): {
        (0, 1): ("0.98080", "0.98610"),
        (2, 0): ("0.99887", "0.99940"),
        (4, 0): ("1.03816", "1.02771"),
        (6, 0): ("1.08236", "1.05857"),
        (8, 0): ("1.13254", "1.09237"),
    },
    ((0, 1), 3): {
        (0, 0): ("0.97717", "0.98347"),
        (0, 2): ("1.03516", "1.02606"),
        (2, 0): ("1.03778", "1.02742"),
        (0, 4): ("1.10460", "1.07470"),
    },
    ((0, 1), 5): {
        (0, 0): ("0.97796", "0.98399"),
        (0, 2): ("1.06679", "1.04846"),
        (2, 0): ("1.07099", "1.05059"),
    },
    ((0, 9), 3): {
        (0, 0): ("0.98822", "0.99160"),
        (2, 2): ("1.11180", "1.08079"),
        (2, 4): ("1.18639", "1.13202"),
    },
}


@pytest.mark.parametrize(("key", "rows"), list(SECTION_3.items()))
def test_the_tilts_of_the_notes_section_3(
    key: tuple[tuple[int, ...], int], rows: dict[tuple[int, ...], tuple[str, str]]
) -> None:
    """Predicted share over frozen share at 10^9 and 10^12, to the five digits printed."""
    hs, p = key
    got = {r.vector: r for r in class_predictions(hs, p, CAPS[p], [1e9, 1e12])}
    for vector, (at_1e9, at_1e12) in rows.items():
        t9, t12 = got[vector].tilts()
        assert (f"{t9:.5f}", f"{t12:.5f}") == (at_1e9, at_1e12)


def test_the_predicted_column_of_the_notes_section_4() -> None:
    """At N = 5 * 10^7: {0} at 2 and {0,1} at 3, the predicted tilts as printed."""
    zero = {r.vector: r.tilts()[0] for r in class_predictions([0], 2, 10, [5e7])}
    assert [f"{zero[(v,)]:.5f}" for v in (0, 3, 6, 8)] == [
        "0.97837",
        "1.04295",
        "1.12160",
        "1.18438",
    ]
    pair = {r.vector: r.tilts()[0] for r in class_predictions([0, 1], 3, 6, [5e7])}
    assert [f"{pair[v]:.5f}" for v in ((0, 0), (0, 2), (2, 0), (4, 0))] == [
        "0.97280",
        "1.04127",
        "1.04493",
        "1.13485",
    ]


def test_the_class_counts_add_up_to_i_h() -> None:
    """The I_H(x; C) add up to I_H(x), and that is integrals.integral_h."""
    rows = class_predictions([0, 2], 2, 10, [1e9])
    assert sum(r.counts[0] for r in rows) == pytest.approx(rows[0].totals[0], rel=1e-13)
    assert rows[0].totals[0] == pytest.approx(integral_h((0, 2), [1e9])[0], rel=1e-13)
    assert sum(r.frozen for r in rows) == pytest.approx(1, rel=1e-14)


def test_tilts_divide_by_the_frozen_share() -> None:
    """A row's tilt is its count over the total over its frozen share."""
    row = ClassPrediction(vector=(1,), frozen=0.25, counts=(30.0,), totals=(100.0,))
    assert row.tilts() == (1.2,)


@pytest.mark.parametrize(("p", "cap"), [(4, 6), (2, 0)])
def test_classes_refuse_a_composite_or_a_cap_below_one(p: int, cap: int) -> None:
    """A composite p and a cap below 1 are refused."""
    with pytest.raises(ValueError, match=r"prime|cap"):
        class_factors([0, 1], p, cap, U)


def test_the_ratio_with_counts_uses_b_of_x() -> None:
    """Given B(x) = I_{0}(x), the second version is the first; one count per x is required."""
    from sums_of_two_squares_numerics.integrals import integral_b

    nodes()
    xs = [1e9, 1e12]
    fake = [round(float(integral_b(x))) for x in xs]
    first = predicted_ratio((0, 1), xs)
    second = predicted_ratio((0, 1), xs, counts=fake)
    assert second == pytest.approx(first, rel=1e-8)
    with pytest.raises(ValueError, match="one count per x"):
        predicted_ratio((0, 1), xs, counts=fake[:1])
