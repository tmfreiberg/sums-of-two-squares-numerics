"""Local conditions: the sets S_p, the densities delta_p and delta_H(p), admissibility.

S_p is the set of x with x = a^2 + b^2 mod p^alpha for every alpha: for
p = 1 mod 4 every integer; for p = 3 mod 4, 0 and the x with nu_p(x) even;
for p = 2, 0 and the x whose 2-free part is 1 mod 4. An integer is a sum of
two squares if and only if it lies in every S_p.

delta_p is the measure of S_p in Z_p, and delta_H(p) the measure of the x in
Z_p with x + h in S_p for every h in H: the density of the n with n + H in
S_p. Both are exact rationals here, computed by splitting Z_p into p-adic
balls until each ball decides every h (``local_density``); nothing is cut off
or rounded. The singular series S(H) is the product over p of
``local_factor``; the product itself, and the tilted series S(H; u), are
backlog item 6, in high precision. This module does no infinite products.

Sets H are tuples of distinct integers (``as_tuple``); ``tuples`` builds on
this module for enumeration and equivalence, ``reference`` for membership.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction

from sums_of_two_squares_numerics.arith import is_prime, primes_up_to, valuation


def as_tuple(h_set: Iterable[int]) -> tuple[int, ...]:
    """Check a set H of integers and return it sorted.

    Args:
        h_set: The elements h_1, ..., h_k.

    Returns:
        The elements, increasing.

    Raises:
        ValueError: If H is empty or has an element twice.

    Example:
        >>> as_tuple([4, 0, 1])
        (0, 1, 4)
    """
    elements = sorted(h_set)
    if not elements:
        raise ValueError("a set H needs at least one element")
    if len(set(elements)) != len(elements):
        raise ValueError(f"the elements of H must be distinct, got {elements}")
    return tuple(elements)


def _check_prime(p: int) -> None:
    """Refuse a p that is not prime.

    Args:
        p: The number to check.

    Raises:
        ValueError: If p is not prime.
    """
    if not is_prime(p):
        raise ValueError(f"p must be prime, got {p}")


def in_local_set(p: int, x: int) -> bool:
    """Say whether x lies in S_p.

    Raises ValueError, from ``_check_prime``, if p is not prime.

    Args:
        p: A prime.
        x: Any integer, negative ones included (S_p is a subset of Z_p).

    Returns:
        True if x is in S_p.

    Example:
        >>> [x for x in range(-4, 13) if in_local_set(2, x)]
        [-3, 0, 1, 2, 4, 5, 8, 9, 10]
    """
    _check_prime(p)
    if x == 0 or p % 4 == 1:
        return True
    v = valuation(p, x)
    if p == 2:
        # x is exactly divisible by 2^v, so the shift is the exact 2-free part.
        return (x >> v) % 4 == 1
    return v % 2 == 0


def delta(p: int) -> Fraction:
    """Return delta_p, the measure of S_p in Z_p.

    Raises ValueError, from ``_check_prime``, if p is not prime.

    Args:
        p: A prime.

    Returns:
        1 for p = 1 mod 4, p/(p+1) for p = 3 mod 4, 1/2 for p = 2.

    Example:
        >>> delta(2), delta(3), delta(5)
        (Fraction(1, 2), Fraction(3, 4), Fraction(1, 1))
    """
    _check_prime(p)
    if p == 2:
        return Fraction(1, 2)
    if p % 4 == 1:
        return Fraction(1)
    return Fraction(p, p + 1)


def _tail(p: int, m: int) -> Fraction:
    """Return the measure of S_p intersected with p^m Z_p.

    For p = 2 the y with nu_2(y) = v and 2-free part 1 mod 4 have measure
    2^(-v-2); for p = 3 mod 4 those with nu_p(y) = v even have measure
    p^(-v) (1 - 1/p). Summing over v >= m gives the closed forms below.

    Args:
        p: 2 or a prime 3 mod 4 (at p = 1 mod 4, S_p is everything and
            ``local_density`` never asks).
        m: The depth of the ball, at least 0.

    Returns:
        The exact measure.
    """
    if p == 2:
        return Fraction(1, 2 ** (m + 1))
    even = m + m % 2
    return Fraction(p, (p + 1) * p**even)


def local_density(h_set: Iterable[int], p: int) -> Fraction:
    """Return delta_H(p), the measure of the x in Z_p with x + H inside S_p.

    Raises ValueError if p is not prime, or if H is empty or repeats an element.

    Z_p is split into balls a + p^m Z_p. A ball is final when at most one h
    has a + h = 0 mod p^m, and every other h has its valuation v below m (for
    p = 2, v + 2 <= m, so that its 2-free part mod 4 is known too). The
    other h then pass or fail the whole ball, and the one h left, if any,
    meets S_p on a known fraction of it. Since the h are distinct, the
    splitting stops once p^m exceeds every difference, times 4 at p = 2.

    Args:
        h_set: The set H, distinct integers.
        p: A prime.

    Returns:
        The exact density.

    Example:
        >>> local_density([0, 1], 2), local_density([0, 1], 3)
        (Fraction(1, 4), Fraction(1, 2))
    """
    hs = as_tuple(h_set)
    _check_prime(p)
    if p % 4 == 1:
        return Fraction(1)
    total = Fraction(0)
    balls = [(0, 0)]
    while balls:
        a, m = balls.pop()
        modulus = p**m
        zero = [h for h in hs if (a + h) % modulus == 0]
        known = {h: valuation(p, a + h) for h in hs if (a + h) % modulus != 0}
        undecided = p == 2 and any(v + 2 > m for v in known.values())
        if len(zero) >= 2 or undecided:
            balls.extend((a + r * modulus, m + 1) for r in range(p))
            continue
        if all(in_local_set(p, a + h) for h in known):
            total += _tail(p, m) if zero else Fraction(1, modulus)
    return total


def local_factor(h_set: Iterable[int], p: int) -> Fraction:
    """Return the factor delta_H(p) / delta_p^k of the singular series S(H) at p.

    Raises ValueError if p is not prime, or if H is empty or repeats an element.

    Args:
        h_set: The set H, k distinct integers.
        p: A prime.

    Returns:
        The exact factor; 1 at every p = 1 mod 4.

    Example:
        >>> local_factor([0, 1], 3), local_factor([0, 1, 2], 2)
        (Fraction(8, 9), Fraction(1, 2))
    """
    hs = as_tuple(h_set)
    return local_density(hs, p) / delta(p) ** len(hs)


def obstruction_primes(k: int) -> list[int]:
    """List the primes at which a set of k integers can fail to be admissible.

    A prime p = 1 mod 4 never obstructs (S_p is everything). A prime p = 3
    mod 4 with p > k has a residue class mod p that no -h falls in, so the x
    in it make every x + h a unit, a ball of positive measure. What is left
    is 2 and the primes 3 mod 4 up to k. (The paper's
    thm-admissibility-test narrows these to p <= k/2; the tests check that
    narrowing, this function does not assume it.)

    Args:
        k: The size of the set, at least 1.

    Returns:
        2, then the primes p = 3 mod 4 with p <= k, increasing.

    Raises:
        ValueError: If k is less than 1.

    Example:
        >>> obstruction_primes(8)
        [2, 3, 7]
    """
    if k < 1:
        raise ValueError(f"a set has at least one element, got k = {k}")
    return [2] + [p for p in primes_up_to(k) if p % 4 == 3]


def is_admissible(h_set: Iterable[int]) -> bool:
    """Say whether S(H) > 0, from the exact local densities.

    Raises ValueError, from ``as_tuple``, if H is empty or repeats an element.

    S(H) is positive exactly when every local factor is: the factors at
    primes that divide no difference are 1 - O(k^2/p^2), so the product
    converges to a positive number once none is zero. Only the primes of
    ``obstruction_primes`` can give a zero.

    Args:
        h_set: The set H, distinct integers.

    Returns:
        True if H is admissible.

    Example:
        >>> is_admissible([0, 1, 2]), is_admissible([0, 1, 2, 3])
        (True, False)
    """
    hs = as_tuple(h_set)
    return all(local_density(hs, p) > 0 for p in obstruction_primes(len(hs)))
