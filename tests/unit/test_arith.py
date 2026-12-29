"""Unit tests of the exact arithmetic: primes, factorization, valuations, chi_4."""

from __future__ import annotations

from math import prod

import pytest

from sums_of_two_squares_numerics.arith import chi4, factorize, is_prime, primes_up_to, valuation


def test_the_sieve_lists_exactly_the_numbers_trial_division_calls_prime() -> None:
    """primes_up_to(n) and is_prime agree for every n up to 2000."""
    assert primes_up_to(2000) == [n for n in range(2001) if is_prime(n)]
    assert primes_up_to(1) == []


def test_a_factorization_multiplies_back_to_its_number_and_uses_only_primes() -> None:
    """For 1 <= n <= 3000 the factors are prime, increasing, and their product is n."""
    for n in range(1, 3001):
        factors = factorize(n)
        assert prod(p**e for p, e in factors.items()) == n
        assert all(is_prime(p) and e >= 1 for p, e in factors.items())
        assert list(factors) == sorted(factors)


def test_factorize_refuses_numbers_below_one() -> None:
    """0 and negative numbers have no factorization here."""
    with pytest.raises(ValueError, match="n >= 1"):
        factorize(0)


def test_the_valuation_is_the_largest_power_that_divides() -> None:
    """p^v divides n and p^(v+1) does not, for n of either sign."""
    for p in (2, 3, 5, 7):
        for n in [*range(-300, 0), *range(1, 300)]:
            v = valuation(p, n)
            assert n % p**v == 0
            assert n % p ** (v + 1) != 0


@pytest.mark.parametrize(("p", "n"), [(1, 5), (0, 5), (3, 0)])
def test_valuation_refuses_a_base_below_two_or_zero(p: int, n: int) -> None:
    """A base below 2 never ends, and nu_p(0) is infinite."""
    with pytest.raises(ValueError, match="valuation"):
        valuation(p, n)


def test_chi4_is_completely_multiplicative_and_periodic() -> None:
    """chi_4(mn) = chi_4(m) chi_4(n), chi_4(n + 4) = chi_4(n), chi_4(-1) = -1."""
    for m in range(-20, 21):
        assert chi4(m + 4) == chi4(m)
        for n in range(-20, 21):
            assert chi4(m * n) == chi4(m) * chi4(n)
    assert chi4(-1) == -1
