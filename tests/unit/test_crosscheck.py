"""Unit tests of the second method: the numpy sieve, its tallies, and the comparison."""

from __future__ import annotations

import numpy as np
import pytest

from sums_of_two_squares_numerics.arith import valuation
from sums_of_two_squares_numerics.counter import CountSpec, Tally, run
from sums_of_two_squares_numerics.crosscheck import (
    MAX_N,
    capped_valuations,
    compare,
    differences,
    indicator,
    tallies,
)
from sums_of_two_squares_numerics.reference import is_in_b

SPEC = CountSpec(
    x_max=30000,
    sets=((0,), (0, 1), (0, 2), (0, 5), (0, 9), (0, 1, 2), (0, 2, 6, 8)),
    histogram_sets=((0,), (0, 1), (0, 9), (0, 1, 2)),
    class_sets=((0,), (0, 1), (0, 2), (0, 5)),
    segment=4093,
)


def test_the_sieve_matches_the_factorization() -> None:
    """indicator(n) decides B as is_in_b does, for 0 <= n <= 100000."""
    flags = indicator(100000)
    assert [bool(f) for f in flags] == [is_in_b(n) for n in range(100001)]


def test_capped_valuations_match_the_reference() -> None:
    """min(nu_p(v), cap) for v up to 5000, at p = 2, 3, 5 and caps 10, 6, 1."""
    values = np.arange(1, 5001, dtype=np.int64)
    for p, cap in ((2, 10), (3, 6), (5, 1)):
        expected = [min(valuation(p, int(v)), cap) for v in values]
        assert capped_valuations(values, p, cap).tolist() == expected


def test_the_two_methods_agree_on_every_tally() -> None:
    """Counts, classes and histograms agree at every checkpoint to 30000."""
    assert tallies(SPEC) == run(SPEC)
    assert compare(SPEC) == []


def test_differences_name_the_checkpoint_set_and_field() -> None:
    """A changed count, class row or histogram, or other checkpoints, are each reported."""
    spec = CountSpec(x_max=10, sets=((0,), (0, 1)), histogram_sets=((0,),), class_sets=((0,),))
    good = run(spec)[-1]
    bad = Tally(
        x=good.x,
        counts=(good.counts[0] + 1, good.counts[1]),
        classes=((9, 9, 9, 9, 9),),
        histograms=((good.histograms[0][0], (0,) * 7, good.histograms[0][2]),),
    )
    assert differences(spec, [good], [bad]) == [
        f"x = 10, H = (0,): count {good.counts[0]} against {good.counts[0] + 1}",
        f"x = 10, H = (0,): classes {good.classes[0]} against (9, 9, 9, 9, 9)",
        "x = 10, H = (0,): histogram at 3 differs",
    ]
    assert differences(spec, [good], []) == ["the two methods reached different checkpoints"]


def test_ranges_out_of_bounds_are_refused() -> None:
    """n_max below 1, and x_max above MAX_N, raise ValueError."""
    with pytest.raises(ValueError, match="at least 1"):
        indicator(0)
    with pytest.raises(ValueError, match="in memory"):
        tallies(CountSpec(x_max=MAX_N + 1, sets=((0,),)))
