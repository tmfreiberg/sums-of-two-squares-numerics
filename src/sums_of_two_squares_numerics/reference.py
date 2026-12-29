"""Reference membership and counts for B, the set of sums of two squares.

B holds 0 and every n >= 1 whose primes 3 mod 4 all have even exponent.
Two ways to decide membership live here: from the factorization
(``is_in_b``), and by the paper's sieve criterion, the local sets at 2 and at
the primes up to sqrt(n) only (``is_in_b_by_small_primes``), which is what
the compiled counter (backlog item 4) will sieve with. ``r2`` counts the
representations. The counts B(x) and B_H(x) here are direct loops, for
small x: they are what the counter is tested against.

Slow by design, and exact. A third, independent check, the lattice points
a^2 + b^2 = n counted one by one, lives in the tests, so that no code here
checks itself.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import isqrt, prod

from sums_of_two_squares_numerics.arith import factorize, primes_up_to
from sums_of_two_squares_numerics.local import as_tuple, in_local_set


def is_in_b(n: int) -> bool:
    """Say whether n is a sum of two squares, from its factorization.

    Args:
        n: Any integer.

    Returns:
        True for 0 and for n >= 1 whose primes 3 mod 4 have even
        exponents; False for negative n.

    Example:
        >>> [n for n in range(-1, 21) if is_in_b(n)]
        [0, 1, 2, 4, 5, 8, 9, 10, 13, 16, 17, 18, 20]
    """
    if n < 0:
        return False
    if n == 0:
        return True
    return all(e % 2 == 0 for p, e in factorize(n).items() if p % 4 == 3)


def is_in_b_by_small_primes(n: int) -> bool:
    """Say whether n is in B by the paper's criterion: S_2 and S_p for p <= sqrt(n).

    The paper's prop-tests-up-to-the-square-root, for n >= 4: n is in B if
    and only if it lies in S_2 and in S_p for every prime p <= sqrt(n). No
    factorization is needed, only valuations at small primes, which is why a
    sieve can use it. The tests compare it with ``is_in_b`` for every
    n >= 1 in a range (n = 1, 2, 3 are decided by S_2 alone, and correctly).

    Args:
        n: An integer, at least 1.

    Returns:
        True if n passes the criterion.

    Raises:
        ValueError: If n is less than 1.

    Example:
        >>> [n for n in range(1, 22) if is_in_b_by_small_primes(n)]
        [1, 2, 4, 5, 8, 9, 10, 13, 16, 17, 18, 20]
    """
    if n < 1:
        raise ValueError(f"the criterion is for n >= 1, got {n}")
    return in_local_set(2, n) and all(
        in_local_set(p, n) for p in primes_up_to(isqrt(n)) if p % 4 == 3
    )


def r2(n: int) -> int:
    """Count the pairs (a, b) of integers with a^2 + b^2 = n.

    From the factorization: r_2(n) = 4 sum_{d | n} chi_4(d), and the sum is
    multiplicative: 1 at 2, e + 1 at p^e with p = 1 mod 4, and 1 or 0 at
    p^e with p = 3 mod 4 as e is even or odd.

    Args:
        n: Any integer.

    Returns:
        r_2(n): 1 for n = 0, 0 for negative n.

    Example:
        >>> [r2(n) for n in range(11)]
        [1, 4, 4, 0, 4, 8, 0, 0, 4, 4, 8]
    """
    if n < 0:
        return 0
    if n == 0:
        return 1

    def divisor_sum(p: int, e: int) -> int:
        if p == 2:
            return 1
        if p % 4 == 1:
            return e + 1
        return 1 - e % 2

    return 4 * prod(divisor_sum(p, e) for p, e in factorize(n).items())


def count_b(x: int) -> int:
    """Count B(x), the n with 1 <= n <= x in B.

    Args:
        x: The bound; B(x) = 0 for x < 1.

    Returns:
        The count, exact.

    Example:
        >>> count_b(20)
        12
    """
    return sum(1 for n in range(1, x + 1) if is_in_b(n))


def count_bh(h_set: Iterable[int], x: int) -> int:
    """Count B_H(x), the n with 1 <= n <= x and n + h in B for every h in H.

    Raises ValueError, from ``as_tuple``, if H is empty or repeats an element.

    Args:
        h_set: The set H, distinct integers.
        x: The bound; B_H(x) = 0 for x < 1.

    Returns:
        The count, exact.

    Example:
        >>> count_bh([0, 1], 20)
        6
    """
    hs = as_tuple(h_set)
    return sum(1 for n in range(1, x + 1) if all(is_in_b(n + h) for h in hs))
