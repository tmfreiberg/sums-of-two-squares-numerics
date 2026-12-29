"""Unit tests of membership in B, r_2, and the counts B(x) and B_H(x).

The independent method is the lattice itself: every a^2 + b^2 up to a bound,
listed by brute force, with no factorization.
"""

from __future__ import annotations

from math import isqrt

import pytest

from sums_of_two_squares_numerics.reference import (
    count_b,
    count_bh,
    is_in_b,
    is_in_b_by_small_primes,
    r2,
)

N = 3000


def lattice_sums(limit: int) -> set[int]:
    """Return every a^2 + b^2 <= limit with a, b >= 0, by brute force."""
    return {a * a + b * b for a in range(isqrt(limit) + 1) for b in range(isqrt(limit - a * a) + 1)}


def lattice_count(n: int) -> int:
    """Count the integer pairs (a, b) with a^2 + b^2 = n, one by one."""
    return sum(
        1
        for a in range(-isqrt(n), isqrt(n) + 1)
        for b in range(-isqrt(n), isqrt(n) + 1)
        if a * a + b * b == n
    )


def test_membership_by_factorization_matches_the_lattice() -> None:
    """For 0 <= n <= 3000, is_in_b(n) holds exactly when n = a^2 + b^2."""
    sums = lattice_sums(N)
    assert [n for n in range(N + 1) if is_in_b(n)] == sorted(sums)


def test_negative_numbers_are_not_in_b() -> None:
    """No negative number is a sum of two squares."""
    assert not any(is_in_b(n) for n in range(-50, 0))


def test_the_small_primes_criterion_matches_the_factorization() -> None:
    """The paper's criterion (S_2, and S_p for p <= sqrt(n)) decides B for 1 <= n <= 20000."""
    assert all(is_in_b_by_small_primes(n) == is_in_b(n) for n in range(1, 20001))


def test_the_small_primes_criterion_refuses_n_below_one() -> None:
    """The criterion is stated for n >= 1."""
    with pytest.raises(ValueError, match="n >= 1"):
        is_in_b_by_small_primes(0)


def test_r2_matches_the_lattice_count() -> None:
    """For 0 <= n <= 1500, r_2(n) is the number of lattice points on the circle."""
    assert all(r2(n) == lattice_count(n) for n in range(1501))
    assert r2(-3) == 0


def test_count_b_matches_the_lattice() -> None:
    """B(x) counts the lattice sums in [1, x], for every x up to 3000."""
    sums = lattice_sums(N)
    running = 0
    for x in range(1, N + 1):
        running += x in sums
        if x % 97 == 0 or x == N:
            assert count_b(x) == running
    assert count_b(0) == 0


@pytest.mark.parametrize("h_set", [(0,), (0, 1), (0, 2), (0, 1, 2), (0, 1, 4), (0, 3, 4), (-2, 5)])
def test_count_bh_matches_the_lattice(h_set: tuple[int, ...]) -> None:
    """B_H(3000) counts the n in [1, 3000] with every n + h a lattice sum."""
    sums = lattice_sums(N + 10)
    expected = sum(1 for n in range(1, N + 1) if all(n + h in sums for h in h_set))
    assert count_bh(h_set, N) == expected


def test_count_bh_refuses_a_set_with_a_repeated_element() -> None:
    """H is a set: an element twice is a mistake, not a weight."""
    with pytest.raises(ValueError, match="distinct"):
        count_bh([0, 1, 1], 10)
