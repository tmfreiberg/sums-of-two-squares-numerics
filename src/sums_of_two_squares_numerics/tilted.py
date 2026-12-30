"""S(H; u) in double precision on a tensor grid of u, for the integrals.

``series.singular_series`` takes 0.2 to 4 seconds a point; an integral
over [0, 1/3]^3 on 48 nodes a side needs 110592 points. Here the same
three parts are evaluated on the whole grid at once with numpy:

- At the exceptional primes, S_p(H; u) is a sum over the balls of
  ``series.final_balls`` of products of one-variable factors, so on the
  grid a sum of outer products.
- At the other primes up to P, the closed form, vectorised.
- Beyond P, each monomial of ``series.log_expansion`` is a prime sum
  Pi_c(s) at s = a + e sum_j b_j (1 - u_j). Pi_c(s) P^(s-1) is smooth in s;
  it is interpolated once per class and cut-off by Chebyshev polynomials
  through exact values from ``series.prime_sum_tail``
  (``PrimeSumInterpolant``). Monomials with s above S_TOP add less than
  P^(1 - S_TOP) and are left out.

With u up to 1/3, s >= 4/3. With u up to (not at) 1/2, for the endpoint
1/2, the class 1 mod 4 needs s down to 1, where Pi_1(s) = -(1/2) log(s-1)
+ an analytic function; ``NearOneInterpolant`` interpolates that
function on [1, 4/3]. The class 3 mod 4 enters at s = 2 a + 2 sum b (1 -
u), never below 2.

The tests check the grid against ``series.singular_series`` point by point
to 10^-12 relative: double precision suffices for the 8 digits the
integrals report.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import mpmath
import numpy as np
import numpy.typing as npt
from mpmath import mp, mpf

from sums_of_two_squares_numerics.arith import primes_up_to
from sums_of_two_squares_numerics.series import (
    DEFAULT_CUTOFF,
    DEFAULT_WEIGHT,
    _exceptional,
    final_balls,
    log_expansion,
    prime_sum_tail,
)

S_BOTTOM = 4 / 3
S_TOP = 8.0
CHEBYSHEV_DEGREE = 60
NEAR_DEGREE = 30
U_MAX = 1 / 2

type Floats = npt.NDArray[np.float64]


@dataclass(frozen=True)
class PrimeSumInterpolant:
    """Pi_c(s), the sum of p^-s over p > P in a class mod 4, for s in [4/3, S_TOP].

    Attributes:
        residue: 1 or 3.
        cutoff: P.
        coefficients: Chebyshev coefficients of Pi_c(s) P^(s-1) in the
            variable mapped from [S_BOTTOM, S_TOP] to [-1, 1].
    """

    residue: int
    cutoff: int
    coefficients: tuple[float, ...]

    def __call__(self, s: Floats) -> Floats:
        """Evaluate Pi_c at each s; 0 above S_TOP.

        Args:
            s: Values of s, each at least S_BOTTOM.

        Returns:
            Pi_c(s).

        Raises:
            ValueError: If an s is below S_BOTTOM, where this fit does not
                hold.
        """
        if np.any(s < S_BOTTOM - 1e-12):
            raise ValueError(f"s below {S_BOTTOM}: use NearOneInterpolant there")
        z = (2 * np.minimum(s, S_TOP) - (S_BOTTOM + S_TOP)) / (S_TOP - S_BOTTOM)
        smooth = np.polynomial.chebyshev.chebval(z, self.coefficients)
        values = smooth * np.power(float(self.cutoff), 1 - s)
        return np.where(s > S_TOP, 0.0, values)


@cache
def interpolant(residue: int, cutoff: int) -> PrimeSumInterpolant:
    """Build the interpolant of Pi_c for one class and cut-off, from exact values.

    Args:
        residue: 1 or 3.
        cutoff: P.

    Returns:
        The interpolant; it takes CHEBYSHEV_DEGREE + 1 exact prime sums
        (a few seconds), so it is kept.
    """
    n = CHEBYSHEV_DEGREE + 1
    # Pi_c(s) is about P^(1-s), and prime_sum_tail gets it as log zeta minus
    # a finite product that cancels all but that much: work with enough
    # digits beyond P^(S_TOP - 1) that 15 survive.
    digits = 20 + int((S_TOP - 1) * mpmath.log10(cutoff)) + 1
    with mp.workdps(digits):
        zs = [mpmath.cos(mpmath.pi * (j + mpf(1) / 2) / n) for j in range(n)]
        values = []
        for z in zs:
            s = (z * (S_TOP - S_BOTTOM) + S_BOTTOM + S_TOP) / 2
            values.append(float(prime_sum_tail(s, residue, cutoff) * mpf(cutoff) ** (s - 1)))
    coefficients = np.polynomial.chebyshev.chebfit([float(z) for z in zs], values, CHEBYSHEV_DEGREE)
    return PrimeSumInterpolant(residue, cutoff, tuple(float(c) for c in coefficients))


@dataclass(frozen=True)
class NearOneInterpolant:
    """Pi_1(s), the sum of p^-s over p > P, p = 1 mod 4, for 1 < s <= 4/3.

    Pi_1(s) + (1/2) log(s - 1) is analytic near s = 1 (the pole of zeta,
    shared half by each class), so it is fitted by Chebyshev polynomials
    on [1, S_BOTTOM] and the logarithm added back.

    Attributes:
        cutoff: P.
        coefficients: Chebyshev coefficients of Pi_1(s) + (1/2) log(s-1)
            in the variable mapped from [1, S_BOTTOM] to [-1, 1].
    """

    cutoff: int
    coefficients: tuple[float, ...]

    def __call__(self, s: Floats) -> Floats:
        """Evaluate Pi_1 at each s.

        Args:
            s: Values of s, each in (1, S_BOTTOM].

        Returns:
            Pi_1(s).

        Raises:
            ValueError: If an s is outside (1, S_BOTTOM].
        """
        if np.any(s <= 1) or np.any(s > S_BOTTOM + 1e-12):
            raise ValueError(f"s must lie in (1, {S_BOTTOM}]")
        z = (2 * s - (1 + S_BOTTOM)) / (S_BOTTOM - 1)
        result: Floats = np.polynomial.chebyshev.chebval(z, self.coefficients) - np.log(s - 1) / 2
        return result


@cache
def near_one(cutoff: int) -> NearOneInterpolant:
    """Build the interpolant of Pi_1 on (1, 4/3] for one cut-off, from exact values.

    Args:
        cutoff: P.

    Returns:
        The interpolant; NEAR_DEGREE + 1 exact prime sums, kept.
    """
    n = NEAR_DEGREE + 1
    with mp.workdps(30):
        zs = [mpmath.cos(mpmath.pi * (j + mpf(1) / 2) / n) for j in range(n)]
        values = []
        for z in zs:
            s = (z * (S_BOTTOM - 1) + 1 + S_BOTTOM) / 2
            values.append(float(prime_sum_tail(s, 1, cutoff) + mpmath.log(s - 1) / 2))
    coefficients = np.polynomial.chebyshev.chebfit([float(z) for z in zs], values, NEAR_DEGREE)
    return NearOneInterpolant(cutoff, tuple(float(c) for c in coefficients))


def prime_sum_grid(residue: int, cutoff: int, s: Floats) -> Floats:
    """Return Pi_c(s) at each s > 1, from whichever interpolant covers it.

    Args:
        residue: 1 or 3.
        cutoff: P.
        s: Values of s, each above 1 (at least S_BOTTOM for residue 3).

    Returns:
        Pi_c(s); 0 above S_TOP.

    Raises:
        ValueError: If residue 3 is asked for below S_BOTTOM; the
            interpolants raise it too for an s out of their range.
    """
    low = s < S_BOTTOM
    if not np.any(low):
        return interpolant(residue, cutoff)(s)
    if residue != 1:
        raise ValueError(f"Pi_3 is not interpolated below {S_BOTTOM}")
    result = np.empty_like(s)
    result[low] = near_one(cutoff)(s[low])
    result[~low] = interpolant(residue, cutoff)(s[~low])
    return result


def _along(values: Floats, axis: int, k: int) -> Floats:
    """Shape a one-dimensional array to lie along one axis of a k-dimensional grid.

    Args:
        values: One value per node.
        axis: The axis it varies along.
        k: The number of axes.

    Returns:
        A view broadcasting against the grid.
    """
    shape = [1] * k
    shape[axis] = values.size
    return values.reshape(shape)


def _c(p: int, u: Floats) -> Floats:
    """Return c_p(u) at each u.

    Args:
        p: A prime.
        u: The tilts.

    Returns:
        4 (1 - 2^(u-1)) at 2; (1 - r_p(u)) / (1 - 1/p) at odd p.
    """
    result: Floats = 4 * (1 - np.power(2.0, u - 1)) if p == 2 else (1 - _r(p, u)) / (1 - 1 / p)
    return result


def _r(p: int, u: Floats) -> Floats:
    """Return r_p(u) at each u, for odd p.

    Args:
        p: An odd prime.
        u: The tilts.

    Returns:
        p^(u-1) for p = 1 mod 4, p^(2u-2) for p = 3 mod 4.
    """
    e = 1 if p % 4 == 1 else 2
    return np.power(float(p), e * (u - 1))


def _ball_weight(p: int, m: int, u: Floats, cap: int | None = None) -> Floats:
    """Return the integral of w_p(y; u) over p^m Z_p at each u.

    Args:
        p: A prime.
        m: The depth, at least 0.
        u: The tilts.
        cap: At p = 2 only: keep the y with valuation at most cap, so the
            geometric sum over v >= m stops at cap; None for all of them.

    Returns:
        The same closed forms as ``series._ball_weight``.
    """
    q = np.power(float(p), u - 1)
    result: Floats
    if p == 2 and cap is not None:
        result = _c(p, u) / 4 * (q**m - q ** max(m, cap + 1)) / (1 - q)
    elif p == 2:
        result = _c(p, u) / 4 * q**m / (1 - q)
    elif p % 4 == 1:
        result = _c(p, u) * (1 - 1 / p) * q**m / (1 - q)
    else:
        even = m + m % 2
        result = _c(p, u) * (1 - 1 / p) * q**even / (1 - q * q)
    return np.asarray(result, dtype=np.float64)


def _exceptional_factor(hs: tuple[int, ...], p: int, u: Floats, cap: int | None = None) -> Floats:
    """Return S_p(H; u) on the tensor grid u^k, from the final balls.

    Args:
        hs: The set H, increasing.
        p: A prime.
        u: The nodes along each axis.
        cap: At p = 2: leave out every y with nu_2(y + h) above cap for
            some h; None (the default, and exact) for none left out.

    Returns:
        An array with one axis per element of H.
    """
    k = len(hs)
    total = np.zeros((u.size,) * k)
    for m, parts in final_balls(hs, p):
        if p == 2 and cap is not None and any(v > cap for _, v in parts):
            continue
        term: Floats | float = 1.0 if any(undecided for undecided, _ in parts) else float(p) ** -m
        for j, (undecided, v) in enumerate(parts):
            factor = (
                _ball_weight(p, m, u, cap if p == 2 else None)
                if undecided
                else _c(p, u) * np.power(float(p), u * v)
            )
            term = term * _along(factor, j, k)
        total = total + term
    return total


def series_grid(
    h_set: tuple[int, ...],
    u: Floats,
    *,
    cutoff: int = DEFAULT_CUTOFF,
    weight: int = DEFAULT_WEIGHT,
    tail: bool = True,
    two_adic_cap: int | None = None,
) -> Floats:
    """Return S(H; u) at every point of the tensor grid u^k.

    Args:
        h_set: The set H, distinct integers, increasing.
        u: The nodes along each axis, each in [0, 1/2): 1/2 itself is a
            singularity of S(H; u).
        cutoff: P, at least the largest difference of H.
        weight: W, where the log expansion is cut.
        tail: False to leave out the primes above P altogether, as the
            paper repo's old script did (with P = 10^5); only for
            measuring what that cost.
        two_adic_cap: None (exact: every 2-adic valuation, the geometric
            tail summed in closed form) or a cap above which valuations
            at 2 are left out; only for measuring what a cap would cost.

    Returns:
        An array with one axis per element of H, in the order of H.

    Raises:
        ValueError: If H is not increasing, a node is outside [0, 1/2), or
            P is below the largest difference.
    """
    hs = tuple(h_set)
    if list(hs) != sorted(set(hs)):
        raise ValueError(f"H must be distinct and increasing, got {hs}")
    if u.min() < 0 or u.max() >= U_MAX:
        raise ValueError("the nodes must lie in [0, 1/2)")
    if cutoff < max(2, hs[-1] - hs[0]):
        raise ValueError(f"P must be at least 2 and the largest difference of H, got {cutoff}")
    k = len(hs)
    exceptional = _exceptional(hs)
    log_value = np.zeros((u.size,) * k)
    for p in primes_up_to(cutoff):
        if p in exceptional:
            log_value = log_value + np.log(_exceptional_factor(hs, p, u, two_adic_cap))
            continue
        r = _r(p, u)
        log_c = np.log(_c(p, u))
        inner: Floats | float = 1 - k / p
        for j in range(k):
            log_value = log_value + _along(log_c, j, k)
            inner = inner + (1 - 1 / p) * _along(r / (1 - r), j, k)
        log_value = log_value + np.log(inner)
    for residue, scale in ((1, 1.0), (3, 2.0)) if tail else ():
        exponents = [scale * (1 - u)] * k
        for mono, coefficient in log_expansion(k, weight).items():
            s: Floats | float = float(mono[0])
            for j in range(k):
                if mono[j + 1]:
                    s = s + mono[j + 1] * _along(exponents[j], j, k)
            log_value = log_value + float(coefficient) * prime_sum_grid(
                residue, cutoff, np.array(np.broadcast_to(s, log_value.shape))
            )
    return np.exp(log_value)
