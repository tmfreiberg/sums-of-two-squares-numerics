"""Small exact arithmetic: primes, factorization, valuations, the character mod 4.

The ground floor of the reference implementations. Everything is pure
Python, exact and slow by design: it is what faster code is checked
against, never the other way round. Nothing here uses floating point, and
nothing here knows about sums of two squares; ``reference`` and ``local``
build on it.
"""

from __future__ import annotations

from math import isqrt


def primes_up_to(n: int) -> list[int]:
    """List the primes up to n, by the sieve of Eratosthenes.

    Args:
        n: The bound, included.

    Returns:
        The primes p <= n, increasing; empty if n < 2.

    Example:
        >>> primes_up_to(20)
        [2, 3, 5, 7, 11, 13, 17, 19]
    """
    if n < 2:
        return []
    sieve = bytearray([1]) * (n + 1)
    sieve[0] = sieve[1] = 0
    for p in range(2, isqrt(n) + 1):
        if sieve[p]:
            sieve[p * p :: p] = bytes(len(range(p * p, n + 1, p)))
    return [i for i, flag in enumerate(sieve) if flag]


def is_prime(n: int) -> bool:
    """Say whether n is prime, by trial division.

    Args:
        n: Any integer; those below 2 are not prime.

    Returns:
        True if n is prime.

    Example:
        >>> [n for n in range(-2, 12) if is_prime(n)]
        [2, 3, 5, 7, 11]
    """
    if n < 2:
        return False
    return all(n % d for d in range(2, isqrt(n) + 1))


def factorize(n: int) -> dict[int, int]:
    """Factor a positive integer by trial division.

    Args:
        n: The integer, at least 1.

    Returns:
        Each prime factor mapped to its exponent, primes increasing; empty
        for 1.

    Raises:
        ValueError: If n is less than 1.

    Example:
        >>> factorize(360)
        {2: 3, 3: 2, 5: 1}
    """
    if n < 1:
        raise ValueError(f"factorize needs n >= 1, got {n}")
    factors: dict[int, int] = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors[n] = factors.get(n, 0) + 1
    return factors


def valuation(p: int, n: int) -> int:
    """Return the exponent of p in n, the p-adic valuation nu_p(n).

    Args:
        p: The base, at least 2 (a prime, where it matters).
        n: A non-zero integer; its sign is ignored.

    Returns:
        The largest v with p^v dividing n.

    Raises:
        ValueError: If p is less than 2 or n is 0 (nu_p(0) is infinite).

    Example:
        >>> valuation(2, -48), valuation(3, 10)
        (4, 0)
    """
    if p < 2:
        raise ValueError(f"valuation needs p >= 2, got {p}")
    if n == 0:
        raise ValueError("valuation of 0 is infinite")
    n = abs(n)
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def chi4(n: int) -> int:
    """Return the non-principal character mod 4 at n.

    Args:
        n: Any integer.

    Returns:
        0 if n is even, 1 if n = 1 mod 4, -1 if n = 3 mod 4.

    Example:
        >>> [chi4(n) for n in range(-1, 6)]
        [-1, 0, 1, 0, -1, 0, 1]
    """
    return (0, 1, 0, -1)[n % 4]


def squarefree_part(n: int) -> int:
    """Return the squarefree c with n = c m^2: the product of the primes to an odd power in n.

    Args:
        n: A positive integer.

    Returns:
        c.

    Raises:
        ValueError: If n is below 1.

    Example:
        >>> [squarefree_part(n) for n in (1, 2, 8, 12, 50, 72, 90)]
        [1, 2, 2, 3, 2, 2, 10]
    """
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    c = 1
    for p, e in factorize(n).items():
        if e % 2:
            c *= p
    return c
