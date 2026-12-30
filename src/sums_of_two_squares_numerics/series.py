"""The singular series S(H) and the tilted series S(H; u), in high precision.

The weight of m at a prime p is w_p(m; u) = c_p(u) p^(u nu_p(m)) when m is
in S_p and m != 0, and 0 otherwise, with c_p(u) = (1 - r_p(u)) / (1 - 1/p),
r_p(u) = p^(u-1) for p = 1 mod 4 and p^(2u-2) for p = 3 mod 4, and c_2(u) =
4 (1 - 2^(u-1)). Each weight integrates to 1 over Z_p. S_p(H; u) is the
integral over x in Z_p of the product over j of w_p(x + h_j; u_j), and
S(H; u) is the product over p of S_p(H; u); at u = 0 it is S(H), the factor
at p being delta_H(p) / delta_p^k.

Three kinds of prime, three methods:

- 2, and the primes dividing some difference h_i - h_j (the exceptional
  primes): ``local_tilted_factor``, the p-adic balls of
  ``local.local_density`` with the weights in place of 0 and 1. The one h
  a ball never decides has its weight integrated over the ball in closed
  form (a geometric series in p^(u-1)), so nothing is cut off.
- The other primes up to a cut-off P: ``generic_factor``, the closed form
      c_p(u_1) ... c_p(u_k) (1 - k/p + (1 - 1/p) sum_j r_j / (1 - r_j)),
  r_j = r_p(u_j).
- The primes above P: the logarithm of that closed form, a power series in
  y = 1/p and X_j = r_p(u_j) with rational coefficients (``log_expansion``),
  has no linear term; each monomial y^a X^b is p^(-s), and its sum over
  p > P in a class mod 4 is ``prime_sum_tail``, exact from log zeta(s) and
  log L(s, chi_-4) with their Euler factors up to P removed. The series is
  cut at a weight W: with |u_j| <= 1/3, every monomial left out has s > W,
  so together they change log S(H; u) by about P^(1-W) times a modest
  coefficient. ``singular_series`` takes P and W, and the tests check that
  two choices agree to the 12 digits reported.

Also the Landau--Ramanujan constant K and Shanks's beta, by the same prime
sums. Numbers are mpmath mpf at the precision ``dps`` the public functions
take; nothing here is a float.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from functools import cache
from typing import Any

import mpmath
from mpmath import mp, mpf

from sums_of_two_squares_numerics.arith import is_prime, primes_up_to, valuation
from sums_of_two_squares_numerics.local import as_tuple, in_local_set

DEFAULT_CUTOFF = 1000
DEFAULT_WEIGHT = 6
DEFAULT_DPS = 20
U_BOUND = Fraction(1, 3)

# The character chi_-4, as mpmath.dirichlet takes it: chi(n) for n mod 4.
CHI_MINUS_4 = (0, 1, 0, -1)

type Real = Any  # an mpmath mpf; mpmath has no type information
type Monomial = tuple[int, ...]  # (a, b_1, ..., b_k): y^a X_1^b_1 ... X_k^b_k
type Series = dict[Monomial, Fraction]


def c_factor(p: int, u: Real) -> Real:
    """Return c_p(u), which makes the weight w_p(.; u) integrate to 1 over Z_p.

    Args:
        p: A prime.
        u: The tilt.

    Returns:
        4 (1 - 2^(u-1)) at 2; (1 - r_p(u)) / (1 - 1/p) at odd p.

    Example:
        >>> [str(c_factor(p, 0)) for p in (2, 3, 5)]
        ['2.0', '1.33333333333333', '1.0']
    """
    u = mpf(u)  # a float tilt would make u - 1 a float
    if p == 2:
        return 4 * (1 - mpf(2) ** (u - 1))
    return (1 - r_value(p, u)) / (1 - mpf(1) / p)


def r_value(p: int, u: Real) -> Real:
    """Return r_p(u): p^(u-1) for p = 1 mod 4, p^(2u-2) for p = 3 mod 4.

    Args:
        p: An odd prime.
        u: The tilt.

    Returns:
        The ratio of the geometric series of the weights at p.

    Example:
        >>> str(r_value(5, 0)), str(r_value(3, 0))
        ('0.2', '0.111111111111111')
    """
    u = mpf(u)
    if p % 4 == 1:
        return mpf(p) ** (u - 1)
    return mpf(p) ** (2 * u - 2)


def _ball_weight(p: int, m: int, u: Real) -> Real:
    """Return the integral of w_p(y; u) over the ball p^m Z_p.

    The y with nu_p(y) = v and in S_p have measure p^(-v) (1 - 1/p) for odd p
    (only even v when p = 3 mod 4) and 2^(-v-2) at 2, each weighing c_p(u)
    p^(u v); the sum over v >= m is geometric.

    Args:
        p: A prime.
        m: The depth of the ball, at least 0.
        u: The tilt, |u| < 1.

    Returns:
        The integral; 1 at m = 0.
    """
    q = mpf(p) ** (u - 1)
    c = c_factor(p, u)
    if p == 2:
        return c / 4 * q**m / (1 - q)
    if p % 4 == 1:
        return c * (1 - mpf(1) / p) * q**m / (1 - q)
    even = m + m % 2
    return c * (1 - mpf(1) / p) * q**even / (1 - q * q)


def _pairs(
    h_set: Iterable[int], u: Sequence[Real] | None
) -> tuple[tuple[int, ...], tuple[Real, ...]]:
    """Check H and its tilts, and return both sorted by h.

    Args:
        h_set: The set H, distinct integers, in the order of ``u``.
        u: One tilt per element of H, each at most 1/3 in size; zeros if
            None.

    Returns:
        H increasing, and the tilts in the same order, as mpf.

    Raises:
        ValueError: If H is empty or repeats an element, if u has the wrong
            length, or if a tilt exceeds 1/3 in size.
    """
    given = list(h_set)
    as_tuple(given)
    tilts = [mpf(0)] * len(given) if u is None else [mpf(x) for x in u]
    if len(tilts) != len(given):
        raise ValueError(f"u needs one tilt per element of H: {len(given)}, got {len(tilts)}")
    if any(abs(t) > mpf(U_BOUND.numerator) / U_BOUND.denominator for t in tilts):
        raise ValueError(f"each tilt must be at most 1/3 in size, got {[str(t) for t in tilts]}")
    order = sorted(range(len(given)), key=lambda j: given[j])
    return tuple(given[j] for j in order), tuple(tilts[j] for j in order)


def local_tilted_factor(h_set: Iterable[int], p: int, u: Sequence[Real] | None = None) -> Real:
    """Return S_p(H; u) exactly, by splitting Z_p into p-adic balls.

    Raises ValueError, from ``_pairs``, if H or u is not valid.

    The balls are those of ``local.local_density``: a ball a + p^m Z_p is
    final when at most one h has a + h = 0 mod p^m and every other h has
    its valuation v, and its membership of S_p, decided (at p = 2, v + 2 <=
    m). The decided h weigh c_p(u_j) p^(u_j v) or 0 on the whole ball; the
    one left, if any, has its weight integrated over the ball in closed
    form. Works at the current mpmath precision.

    Args:
        h_set: The set H, distinct integers, in the order of ``u``.
        p: A prime.
        u: One tilt per element of H, at most 1/3 in size; zeros if None.

    Returns:
        S_p(H; u); at u = 0, delta_H(p) / delta_p^k.

    Raises:
        ValueError: If p is not prime.

    Example:
        >>> str(local_tilted_factor([0, 1], 3))
        '0.888888888888889'
    """
    hs, tilts = _pairs(h_set, u)
    if not is_prime(p):
        raise ValueError(f"p must be prime, got {p}")
    total = mpf(0)
    balls = [(0, 0)]
    while balls:
        a, m = balls.pop()
        modulus = p**m
        zero = [j for j, h in enumerate(hs) if (a + h) % modulus == 0]
        known = {j: valuation(p, a + hs[j]) for j in range(len(hs)) if j not in zero}
        undecided = p == 2 and any(v + 2 > m for v in known.values())
        if len(zero) >= 2 or undecided:
            balls.extend((a + r * modulus, m + 1) for r in range(p))
            continue
        if not all(in_local_set(p, a + hs[j]) for j in known):
            continue
        value = mpf(1)
        for j, v in known.items():
            value *= c_factor(p, tilts[j]) * mpf(p) ** (tilts[j] * v)
        value *= _ball_weight(p, m, tilts[zero[0]]) if zero else mpf(1) / modulus
        total += value
    return total


def generic_factor(p: int, u: Sequence[Real]) -> Real:
    """Return S_p(H; u) at an odd prime p dividing no difference of H.

    Then at most one x + h_j is divisible by p, so
    S_p = prod_j c_p(u_j) (1 - k/p + (1 - 1/p) sum_j r_j / (1 - r_j)).
    Works at the current mpmath precision.

    Args:
        p: An odd prime.
        u: The tilts, one per element of H (only their number and values
            matter).

    Returns:
        The factor; 1 at u = 0 when p = 1 mod 4.

    Example:
        >>> str(generic_factor(3, [0, 0]))
        '0.888888888888889'
    """
    k = len(u)
    product = mpf(1)
    total = mpf(0)
    for t in u:
        r = r_value(p, t)
        product *= c_factor(p, t)
        total += r / (1 - r)
    return product * (1 - mpf(k) / p + (1 - mpf(1) / p) * total)


def _weight3(m: Monomial) -> int:
    """Return three times the least s of a monomial, over |u| <= 1/3.

    y = 1/p has s = 1; X_j has s = 1 - u_j >= 2/3 (p = 1 mod 4) or
    2 - 2 u_j >= 4/3 (p = 3 mod 4).

    Args:
        m: The exponents (a, b_1, ..., b_k).

    Returns:
        3 a + 2 (b_1 + ... + b_k).
    """
    return 3 * m[0] + 2 * sum(m[1:])


def _multiply(left: Series, right: Series, limit: int) -> Series:
    """Multiply two series, keeping the monomials of weight at most limit.

    Args:
        left: A series.
        right: A series.
        limit: Three times the weight W kept.

    Returns:
        The truncated product.
    """
    out: Series = {}
    for m1, c1 in left.items():
        for m2, c2 in right.items():
            m = tuple(x + y for x, y in zip(m1, m2, strict=True))
            if _weight3(m) <= limit:
                out[m] = out.get(m, Fraction(0)) + c1 * c2
    return {m: c for m, c in out.items() if c}


def _add(target: Series, other: Series, scale: Fraction) -> None:
    """Add scale times other to target, in place.

    Args:
        target: The series added to.
        other: The series added.
        scale: Its multiplier.
    """
    for m, c in other.items():
        target[m] = target.get(m, Fraction(0)) + scale * c


@cache
def log_expansion(k: int, weight: int) -> Series:
    """Expand the log of the generic factor in y = 1/p and X_j = r_p(u_j).

    The generic factor is prod_j (1 - X_j) / (1 - y) times 1 + Z, with
    Z = -k y + (1 - y) sum_j X_j / (1 - X_j). Its log, sum_j log(1 - X_j)
    - k log(1 - y) + log(1 + Z), is expanded and cut at weight W (see
    ``_weight3``); the linear terms cancel.

    Args:
        k: The number of elements of H, at least 1.
        weight: W, at least 2.

    Returns:
        The nonzero coefficients, by monomial (a, b_1, ..., b_k).

    Raises:
        ValueError: If k or W is too small.

    Example:
        >>> len(log_expansion(1, 6))  # for k = 1 the factor is exactly 1
        0
        >>> for monomial, c in sorted(log_expansion(2, 2).items()):
        ...     print(monomial, c)
        (0, 1, 1) -1
        (1, 0, 1) 1
        (1, 1, 0) 1
        (2, 0, 0) -1
    """
    if k < 1 or weight < 2:
        raise ValueError(f"need k >= 1 and W >= 2, got k = {k}, W = {weight}")
    limit = 3 * weight
    size = k + 1

    def power(index: int, n: int) -> Monomial:
        return tuple(n if i == index else 0 for i in range(size))

    def powers(index: int) -> list[int]:
        unit = _weight3(power(index, 1))
        return list(range(1, limit // unit + 1))

    result: Series = {}
    # sum_j log(1 - X_j) - k log(1 - y)
    for j in range(1, size):
        for n in powers(j):
            _add(result, {power(j, n): Fraction(-1, n)}, Fraction(1))
    for n in powers(0):
        _add(result, {power(0, n): Fraction(k, n)}, Fraction(1))
    # Z = -k y + (1 - y) sum_j sum_n X_j^n
    geometric: Series = {}
    for j in range(1, size):
        for n in powers(j):
            geometric[power(j, n)] = Fraction(1)
    z = _multiply({power(0, 0): Fraction(1), power(0, 1): Fraction(-1)}, geometric, limit)
    _add(z, {power(0, 1): Fraction(-k)}, Fraction(1))
    z = {m: c for m, c in z.items() if c}
    # log(1 + Z) = sum_n (-1)^(n+1) Z^n / n
    term = dict(z)
    n = 1
    while term:
        _add(result, term, Fraction((-1) ** (n + 1), n))
        term = _multiply(term, z, limit)
        n += 1
    return {m: c for m, c in result.items() if c}


@cache
def _primes(cutoff: int) -> tuple[int, ...]:
    """Return the primes up to the cut-off.

    Args:
        cutoff: P.

    Returns:
        The primes up to P, increasing.
    """
    return tuple(primes_up_to(cutoff))


def _log_l_beyond(s: Real, cutoff: int, twisted: bool) -> Real:
    """Return log L(s), Euler factors at p <= P removed, for zeta or chi_-4.

    Args:
        s: Real, above 1.
        cutoff: P, at least 2.
        twisted: True for L(s, chi_-4), False for zeta(s).

    Returns:
        log of the product over p > P of (1 - chi(p) p^(-s))^(-1).
    """
    value = mpmath.log(mpmath.dirichlet(s, CHI_MINUS_4) if twisted else mpmath.zeta(s))
    for p, log_p in _logs(cutoff, mp.prec):
        sign = 1 if not twisted else (0 if p == 2 else (1 if p % 4 == 1 else -1))
        if sign:
            value += mpmath.log(1 - sign * mpmath.exp(-s * log_p))
    return value


@cache
def _logs(cutoff: int, prec: int) -> tuple[tuple[int, Real], ...]:
    """Return each prime up to the cut-off with its log, at a precision.

    Args:
        cutoff: P.
        prec: The mpmath precision in bits, part of the cache's key.

    Returns:
        (p, log p) for the primes up to P.
    """
    with mp.workprec(prec):
        return tuple((p, mpmath.log(p)) for p in _primes(cutoff))


def _mobius(m: int) -> int:
    """Return the Moebius function of m.

    Args:
        m: A positive integer.

    Returns:
        mu(m): 0, 1 or -1.
    """
    result = 1
    n = m
    d = 2
    while d * d <= n:
        if n % d == 0:
            n //= d
            if n % d == 0:
                return 0
            result = -result
        d += 1
    return -result if n > 1 else result


def prime_sum_tail(s: Real, residue: int, cutoff: int) -> Real:
    """Return the sum over primes p > P with p = residue mod 4 of p^(-s).

    By Moebius inversion of log L = sum_p sum_n chi(p)^n p^(-ns) / n over
    p > P: the sum of chi(p) p^(-s) is sum_m mu(m)/m log L_P(ms, chi^m),
    where chi^m is chi_-4 for odd m and, beyond P >= 2, 1 for even m. Terms
    are added while P^(1 - ms) is above the working precision. Works at the
    current mpmath precision.

    Args:
        s: Real, above 1.
        residue: 1 or 3.
        cutoff: P, at least 2.

    Returns:
        The tail sum.

    Raises:
        ValueError: If the residue is not 1 or 3, s is at most 1, or P < 2.

    Example:
        >>> from mpmath import mp
        >>> with mp.workdps(30):
        ...     print(mpmath.nstr(prime_sum_tail(3, 3, 10), 12))
        0.00105506763439
    """
    if residue not in (1, 3):
        raise ValueError(f"the residue must be 1 or 3, got {residue}")
    if s <= 1 or cutoff < 2:
        raise ValueError(f"need s > 1 and P >= 2, got s = {s}, P = {cutoff}")
    return _prime_sum_tail(mpf(s), residue, cutoff, mp.prec)


@cache
def _prime_sum_tail(s: Real, residue: int, cutoff: int, prec: int) -> Real:
    """Compute ``prime_sum_tail``, remembered by s, residue, P and precision.

    Settings that share a cut-off share most of their sums: a larger weight W
    only adds monomials.

    Args:
        s: Real, above 1.
        residue: 1 or 3.
        cutoff: P, at least 2.
        prec: The current mpmath precision in bits, part of the key.

    Returns:
        The tail sum.
    """
    eps = mpf(2) ** (-mp.prec - 10)
    plain = mpf(0)
    twisted = mpf(0)
    m = 1
    while mpf(cutoff) ** (1 - m * s) > eps:
        mu = _mobius(m)
        if mu:
            plain += mpf(mu) / m * _log_l_beyond(m * s, cutoff, twisted=False)
            twisted += mpf(mu) / m * _log_l_beyond(m * s, cutoff, twisted=m % 2 == 1)
        m += 1
    sign = 1 if residue == 1 else -1
    return (plain + sign * twisted) / 2


def _exceptional(hs: Sequence[int]) -> set[int]:
    """Return 2 and the primes dividing some difference of H.

    Args:
        hs: The set H.

    Returns:
        The exceptional primes.
    """
    primes = {2}
    for i, a in enumerate(hs):
        for b in hs[i + 1 :]:
            n = abs(b - a)
            d = 2
            while d * d <= n:
                while n % d == 0:
                    primes.add(d)
                    n //= d
                d += 1
            if n > 1:
                primes.add(n)
    return primes


def singular_series(
    h_set: Iterable[int],
    u: Sequence[Real] | None = None,
    *,
    cutoff: int = DEFAULT_CUTOFF,
    weight: int = DEFAULT_WEIGHT,
    dps: int = DEFAULT_DPS,
) -> Real:
    """Return S(H; u), or S(H) when u is None.

    Raises ValueError, from ``_pairs``, if H or u is not valid.

    Args:
        h_set: The set H, distinct integers, in the order of ``u``.
        u: One tilt per element of H, each at most 1/3 in size.
        cutoff: P: the primes up to P are multiplied in one by one, those
            above go in by ``prime_sum_tail``. At least the largest
            difference of H.
        weight: W, where the expansion of the log is cut (see the module's
            notes).
        dps: The decimal digits mpmath works with.

    Returns:
        The series, an mpf carrying dps + 10 digits whatever the caller's
        precision (print it with mpmath.nstr).

    Raises:
        ValueError: If P is below the largest difference of H, or below 2.

    Example:
        >>> print(mpmath.nstr(singular_series([0, 1]), 15))
        0.856108981721893
    """
    hs, tilts = _pairs(h_set, u)
    if cutoff < max(2, hs[-1] - hs[0]):
        raise ValueError(f"P must be at least 2 and the largest difference of H, got {cutoff}")
    with mp.workdps(dps + 10):
        exceptional = _exceptional(hs)
        flat = all(t == 0 for t in tilts)
        value = mpf(1)
        for p in _primes(cutoff):
            if p in exceptional:
                value *= local_tilted_factor(hs, p, tilts)
            elif not (flat and p % 4 == 1):
                value *= generic_factor(p, tilts)
        log_tail = mpf(0)
        memo: dict[tuple[int, Real], Real] = {}
        # At u = 0 the factors at p = 1 mod 4 are 1: their tail is 0.
        classes = ((3, 2),) if flat else ((1, 1), (3, 2))
        for residue, scale in classes:
            exponents = [scale * (1 - t) for t in tilts]
            for mono, coefficient in log_expansion(len(hs), weight).items():
                s = mono[0] + sum(b * e for b, e in zip(mono[1:], exponents, strict=True))
                key = (residue, s)
                if key not in memo:
                    memo[key] = prime_sum_tail(s, residue, cutoff)
                log_tail += mpf(coefficient.numerator) / coefficient.denominator * memo[key]
        # Returned at the working precision: rounding it with the caller's
        # (15 digits unless set) would throw the extra digits away.
        return value * mpmath.exp(log_tail)


def landau_ramanujan(*, cutoff: int = DEFAULT_CUTOFF, dps: int = DEFAULT_DPS) -> Real:
    """Return K = 2^(-1/2) prod_{p = 3 mod 4} (1 - p^-2)^(-1/2).

    log of the product over p > P is sum_n Pi_3(2n) / n, Pi_3 the tail sum
    of ``prime_sum_tail``.

    Args:
        cutoff: P, at least 2.
        dps: The decimal digits mpmath works with.

    Returns:
        K = 0.7642236535...

    Example:
        >>> print(mpmath.nstr(landau_ramanujan(), 15))
        0.764223653589221
    """
    with mp.workdps(dps + 10):
        log_product = mpf(0)
        for p in _primes(cutoff):
            if p % 4 == 3:
                log_product -= mpmath.log(1 - mpf(p) ** -2)
        eps = mpf(2) ** (-mp.prec - 10)
        n = 1
        while mpf(cutoff) ** (1 - 2 * n) > eps:
            log_product += prime_sum_tail(2 * n, 3, cutoff) / n
            n += 1
        return mpmath.exp(log_product / 2) / mpmath.sqrt(2)


def shanks_beta(*, cutoff: int = DEFAULT_CUTOFF, dps: int = DEFAULT_DPS) -> Real:
    """Return beta = (log 2 - gamma - L'/L(1, chi_-4) + 2 sum_{p = 3 mod 4} log p / (p^2 - 1)) / 2.

    The prime sum is sum_n of the sums of log p p^(-2n) over p = 3 mod 4;
    beyond P each is minus the derivative of ``prime_sum_tail`` at 2n,
    taken by mpmath. L'/L(1, chi_-4) is ``log_derivative_l1``: mpmath's
    numerical derivative of L(s, chi_-4) at s = 1 is wrong in the tenth
    digit, so it is not used.

    Args:
        cutoff: P, at least 2.
        dps: The decimal digits mpmath works with.

    Returns:
        beta = 0.16389731863...

    Example:
        >>> print(mpmath.nstr(shanks_beta(), 10))
        0.1638973186
    """
    with mp.workdps(dps + 10):
        prime_sum = mpf(0)
        for p in _primes(cutoff):
            if p % 4 == 3:
                prime_sum += mpmath.log(p) / (mpf(p) ** 2 - 1)
        eps = mpf(2) ** (-mp.prec - 10)
        n = 1
        while mpf(cutoff) ** (1 - 2 * n) > eps:
            prime_sum -= mpmath.diff(lambda s: prime_sum_tail(s, 3, cutoff), 2 * n)
            n += 1
        return (mpmath.log(2) - mpmath.euler - log_derivative_l1() + 2 * prime_sum) / 2


def log_derivative_l1() -> Real:
    """Return L'/L(1, chi_-4) = gamma + 2 log 2 + 3 log pi - 4 log Gamma(1/4).

    The closed form follows from L(s, chi_-4) = 4^(-s) (zeta(s, 1/4) -
    zeta(s, 3/4)) and the Hurwitz values at s = 1; the tests check it
    against the alternating series -(4/pi) sum_n (-1)^n log(2n+1)/(2n+1).
    Works at the current mpmath precision.

    Returns:
        0.2456095847...

    Example:
        >>> print(mpmath.nstr(log_derivative_l1(), 12))
        0.245609584777
    """
    quarter = mpf(1) / 4
    return (
        mpmath.euler
        + 2 * mpmath.log(2)
        + 3 * mpmath.log(mpmath.pi)
        - 4 * mpmath.log(mpmath.gamma(quarter))
    )
