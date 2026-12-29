"""Unit tests of normal forms, equivalence classes and the enumeration of admissible sets."""

from __future__ import annotations

from itertools import combinations

import pytest

from sums_of_two_squares_numerics.arith import primes_up_to
from sums_of_two_squares_numerics.local import is_admissible, local_factor
from sums_of_two_squares_numerics.tuples import (
    admissible_sets,
    canonical,
    equivalence_classes,
    normalize,
    reflect,
    split_one_mod_four,
)


def test_normalize_and_reflect_give_sets_starting_at_zero() -> None:
    """Translates start at 0; -H of {0,1,4} is {0,3,4}, and reflecting twice returns."""
    assert normalize([-3, 2]) == (0, 5)
    assert reflect([0, 1, 4]) == (0, 3, 4)
    assert reflect(reflect([2, 9, 4])) == normalize([2, 9, 4])


def test_the_canonical_form_ignores_translation_and_dilation_by_primes_one_mod_four() -> None:
    """H, H + 7, 5H, 13H and 65H share a canonical form; 3H does not."""
    h_set = (0, 2, 6)
    forms = {canonical([q * h + 7 for h in h_set]) for q in (1, 5, 13, 65)}
    assert forms == {(0, 2, 6)}
    assert canonical([3 * h for h in h_set]) == (0, 6, 18)
    assert canonical([4]) == (0,)


def test_reflection_joins_classes_only_when_asked() -> None:
    """{0,1,4} and {0,3,4} are one class with reflection, two without."""
    assert canonical([0, 3, 4]) != canonical([0, 1, 4])
    assert canonical([0, 3, 4], reflection=True) == canonical([0, 1, 4], reflection=True)


def test_sets_in_one_class_have_the_same_local_factors() -> None:
    """Every class of admissible triples in [0, 12] has one factor at each prime up to 40."""
    classes = equivalence_classes(admissible_sets(3, 12))
    assert any(len(members) > 1 for members in classes.values())
    for members in classes.values():
        for p in primes_up_to(40):
            assert len({local_factor(h_set, p) for h_set in members}) == 1


def test_the_enumeration_is_every_admissible_set_in_the_window() -> None:
    """admissible_sets(k, 10) is the admissible subsets of [0, 10] holding 0, in order."""
    for k in range(1, 5):
        expected = [
            (0, *rest) for rest in combinations(range(1, 11), k - 1) if is_admissible((0, *rest))
        ]
        assert admissible_sets(k, 10) == expected


def test_split_one_mod_four_keeps_only_primes_one_mod_four() -> None:
    """The part of 2^3 3 5^2 13 17 made of primes 1 mod 4 is 5^2 13 17."""
    assert split_one_mod_four(8 * 3 * 25 * 13 * 17) == 25 * 13 * 17
    assert split_one_mod_four(1) == 1


def test_bad_arguments_are_refused() -> None:
    """A set of no elements and a gcd of 0 raise ValueError."""
    with pytest.raises(ValueError, match="at least one"):
        admissible_sets(0, 5)
    with pytest.raises(ValueError, match="n >= 1"):
        split_one_mod_four(0)
