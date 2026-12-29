"""Unit tests of the local sets, the local densities and admissibility.

The independent method is the definition: count the residues a mod p^alpha
with every a + h a sum of two squares mod p^alpha, the squares listed by
brute force. It overcounts only where some a + h has valuation at least
alpha - 1, so it lies between delta_H(p) and delta_H(p) + k p^(1 - alpha).
Closed forms from the brief (S({0,1}) = 1/(2K^2), S({0,1,2}) = A/(4K^2), the
reflection pair's 3/2) are checked factor by factor.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from functools import cache
from itertools import combinations

import pytest

from sums_of_two_squares_numerics.arith import primes_up_to
from sums_of_two_squares_numerics.local import (
    as_tuple,
    delta,
    in_local_set,
    is_admissible,
    local_density,
    local_factor,
    obstruction_primes,
)
from sums_of_two_squares_numerics.reference import is_in_b

SETS = [(0,), (0, 1), (0, 2), (0, 9), (0, 1, 2), (0, 1, 4), (0, 3, 4), (0, 2, 6), (0, 4, 8, 12)]
ODD_INERT = [p for p in primes_up_to(60) if p % 4 == 3]


@cache
def sums_mod(modulus: int) -> frozenset[int]:
    """Return the residues mod the modulus that are a^2 + b^2, by brute force."""
    squares = {a * a % modulus for a in range(modulus)}
    return frozenset((s + t) % modulus for s in squares for t in squares)


def residue_density(h_set: tuple[int, ...], p: int, alpha: int) -> Fraction:
    """Return the share of a mod p^alpha with every a + h a sum of two squares mod p^alpha."""
    modulus = p**alpha
    sums = sums_mod(modulus)
    good = sum(1 for a in range(modulus) if all((a + h) % modulus in sums for h in h_set))
    return Fraction(good, modulus)


@pytest.mark.parametrize(("p", "alpha"), [(2, 12), (3, 7), (7, 4), (11, 3), (5, 3)])
@pytest.mark.parametrize("h_set", SETS)
def test_the_density_matches_the_definition_by_residues(
    h_set: tuple[int, ...], p: int, alpha: int
) -> None:
    """0 <= (residue share mod p^alpha) - delta_H(p) <= k p^(1 - alpha)."""
    gap = residue_density(h_set, p, alpha) - local_density(h_set, p)
    assert 0 <= gap <= Fraction(len(h_set), p ** (alpha - 1))


def test_the_local_sets_together_decide_b() -> None:
    """For 1 <= n <= 3000, n is in B exactly when it is in S_p for every p dividing 2n."""
    for n in range(1, 3001):
        primes = [p for p in primes_up_to(2 * n) if (2 * n) % p == 0]
        assert all(in_local_set(p, n) for p in primes) == is_in_b(n)


def test_delta_is_the_density_of_the_one_element_set() -> None:
    """delta_p is delta_{0}(p): the two are computed separately."""
    for p in primes_up_to(40):
        assert local_density([0], p) == delta(p)
        assert local_factor([7], p) == 1


@pytest.mark.parametrize("h_set", SETS)
def test_at_a_prime_three_mod_four_dividing_no_difference_the_density_is_one_minus_k_over_p_plus_1(
    h_set: tuple[int, ...],
) -> None:
    """Only one x + h can be divisible by p, and it fails with chance 1/(p+1)."""
    diffs = [b - a for a, b in combinations(h_set, 2)]
    for p in ODD_INERT:
        if all(d % p for d in diffs):
            assert local_density(h_set, p) == 1 - Fraction(len(h_set), p + 1)


def test_primes_one_mod_four_give_factor_one() -> None:
    """S_p is all of Z_p for p = 1 mod 4."""
    assert all(local_factor((0, 5, 25), p) == 1 for p in primes_up_to(60) if p % 4 == 1)


def test_the_factors_of_0_1_are_those_of_one_over_2_k_squared() -> None:
    """S({0,1}) = 1/(2K^2) = prod_{p = 3 mod 4} (1 - p^-2): factor 1 at 2, 1 - p^-2 at p."""
    assert local_factor((0, 1), 2) == 1
    assert all(local_factor((0, 1), p) == 1 - Fraction(1, p * p) for p in ODD_INERT)


def test_the_factors_of_0_1_2_are_those_of_a_over_4_k_squared() -> None:
    """S({0,1,2}) = A/(4K^2): 1/2 at 2, (1 - 2/(p(p-1)))(1 - p^-2) at p = 3 mod 4."""
    assert local_factor((0, 1, 2), 2) == Fraction(1, 2)
    for p in ODD_INERT:
        expected = (1 - Fraction(2, p * (p - 1))) * (1 - Fraction(1, p * p))
        assert local_factor((0, 1, 2), p) == expected


def test_the_reflection_pair_differs_by_three_halves_at_two_only() -> None:
    """{0,1,4} and {0,3,4}: factors at 2 in ratio 3/2 (the brief), equal at odd primes."""
    a, b = local_factor((0, 1, 4), 2), local_factor((0, 3, 4), 2)
    assert max(a, b) / min(a, b) == Fraction(3, 2)
    assert all(local_factor((0, 1, 4), p) == local_factor((0, 3, 4), p) for p in ODD_INERT)


@pytest.mark.parametrize("h_set", SETS)
def test_translation_and_dilation_by_primes_one_mod_four_keep_every_factor(
    h_set: tuple[int, ...],
) -> None:
    """The factors of H, H + 11, 5H and 13H agree at every prime up to 60."""
    for p in primes_up_to(60):
        f = local_factor(h_set, p)
        assert local_factor([h + 11 for h in h_set], p) == f
        assert local_factor([5 * h for h in h_set], p) == f
        assert local_factor([13 * h for h in h_set], p) == f


def test_admissibility_matches_whether_any_n_occurs() -> None:
    """For every H in [0, 8] with 0 and k <= 4: admissible iff some n <= 3000 has n + H in B.

    One direction is a theorem (an obstruction leaves no n >= 1); the other
    is a fact about these small sets, checked here.
    """
    in_b = [is_in_b(n) for n in range(3010)]
    for k in range(1, 5):
        for rest in combinations(range(1, 9), k - 1):
            h_set = (0, *rest)
            occurs = any(all(in_b[n + h] for h in h_set) for n in range(1, 3001))
            assert is_admissible(h_set) == occurs, h_set


def test_odd_primes_above_half_of_k_never_obstruct() -> None:
    """The paper's narrowing: delta_H(p) > 0 at p = 3 mod 4 with k/2 < p <= k (k <= 8)."""
    for k in range(3, 9):
        for rest in combinations(range(1, 12), k - 1):
            h_set = (0, *rest)
            for p in obstruction_primes(k)[1:]:
                if 2 * p > k:
                    assert local_density(h_set, p) > 0, (h_set, p)


def test_three_can_obstruct_a_set_of_six_admissible_at_two() -> None:
    """The narrowing is not empty: some H of 6 elements in [0, 11] passes at 2 and fails at 3."""
    found = [
        (0, *rest)
        for rest in combinations(range(1, 12), 5)
        if local_density((0, *rest), 2) > 0 and local_density((0, *rest), 3) == 0
    ]
    assert found


def test_obstruction_primes_are_two_and_the_primes_three_mod_four_up_to_k() -> None:
    """For k = 1 only 2; for k = 12, 2, 3, 7, 11."""
    assert obstruction_primes(1) == [2]
    assert obstruction_primes(12) == [2, 3, 7, 11]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: as_tuple([]), "at least one"),
        (lambda: as_tuple([1, 1]), "distinct"),
        (lambda: delta(9), "prime"),
        (lambda: in_local_set(1, 3), "prime"),
        (lambda: local_density([0, 1], 4), "prime"),
        (lambda: obstruction_primes(0), "at least one"),
    ],
)
def test_bad_arguments_are_refused(call: Callable[[], object], message: str) -> None:
    """Empty or repeated sets, non-primes and k = 0 raise ValueError."""
    with pytest.raises(ValueError, match=message):
        call()
