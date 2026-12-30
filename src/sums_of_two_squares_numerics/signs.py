"""The sign of B(x) - I_{0}(x), I_{0} the integral of rho_{1/2}, exactly and on a grid.

Exactly: B(x) - I_{0}(x) is least on [m, m + 1) just before x reaches
m + 1, so B(m) - I_{0}(m + 1) for every integer m decides the sign at
every real x. B comes from ``crosscheck.indicator``, the numpy sieve
that is the counter's second method; ``exact_margins`` runs the test
decade by decade.

On a grid: a run's checkpoints, R(x) = (B(x) - I_{0}(x)) (log x)^(3/4) /
sqrt(x), against the constant KAPPA given by the paper repo (not computed
here), and (R - KAPPA) (log x)^(3/4).

The left cut (the paper repo's formula, computed here independently):
J(x) = (1/(pi sqrt 2)) int_{1/4}^{1/2} x^s |F(s)| / s ds, with |F(s)|^2 =
|zeta(s)| L(s, chi_-4) |E(s)| / (1 - 2^-s) and |E(s)|^2 = (1 - 2^-2s)
|zeta(2s)| A(4s) / L(2s, chi_-4), A = integrals.inert_product (no prime
sum). Then Z(x) = B(x) - I_{0}(x) - M(2) - J(x), M(2) =
integrals.model_count(2): the count less every term but the zeros'.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import mpmath
import numpy as np
import numpy.typing as npt
from mpmath import mp, mpf

from sums_of_two_squares_numerics.crosscheck import indicator
from sums_of_two_squares_numerics.integrals import (
    HALF,
    _weight_and_sigma,
    inert_product,
    model_count,
    nodes,
)
from sums_of_two_squares_numerics.series import CHI_MINUS_4

KAPPA = 0.785944
SIGN_NODES = 32
CHUNK = 10**6

type Bools = npt.NDArray[np.bool_]
type Floats = npt.NDArray[np.float64]


def _integral_at(xs: Floats) -> Floats:
    """Return I_{0}(x) with rho_{1/2} at each x (at least 2), on SIGN_NODES nodes a piece.

    Args:
        xs: The x.

    Returns:
        I_{0}(x).
    """
    weight, sigma = _weight_and_sigma(1.0, 1, SIGN_NODES, HALF)
    w, s = weight.ravel(), sigma.ravel()
    start = float(np.sum(w * np.power(2.0, 1 - s) / (1 - s)))
    values = np.exp(np.outer(np.log(xs), 1 - s)) @ (w / (1 - s)) - start
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class Margin:
    """The least of B(m) - I_{0}(m + 1) over the integers m in one range.

    Attributes:
        low: The first m.
        high: The last m.
        least: The least value; below 0 means B < I_{0} just before m + 1.
        at: An m where it is least.
        negatives: How many m have it below 0.
        last_negative: The last such m, or None.
    """

    low: int
    high: int
    least: float
    at: int
    negatives: int
    last_negative: int | None


def exact_margins(n: int, member: Bools | None = None) -> list[Margin]:
    """Return the margins on [2, 9], [10, 99], [100, 999], ... up to m = n - 1.

    Args:
        n: The x up to which every real x is decided, at least 3.
        member: ``crosscheck.indicator(n)``, if already computed.

    Returns:
        One Margin per decade of m (the first from m = 2).

    Raises:
        ValueError: If n is below 3.
    """
    if n < 3:
        raise ValueError(f"n must be at least 3, got {n}")
    inb = indicator(n) if member is None else member
    counts = np.cumsum(inb[1:], dtype=np.int64)  # counts[m - 1] = B(m), n from 1
    out = []
    low = 2
    while low <= n - 1:
        high = min(9 if low == 2 else 10 * low - 1, n - 1)
        least, at, negatives, last = math.inf, low, 0, None
        for start in range(low, high + 1, CHUNK):
            ms = np.arange(start, min(start + CHUNK, high + 1), dtype=np.int64)
            gap = counts[ms - 1] - _integral_at((ms + 1).astype(np.float64))
            k = int(np.argmin(gap))
            if gap[k] < least:
                least, at = float(gap[k]), int(ms[k])
            below = np.nonzero(gap < 0)[0]
            negatives += int(below.size)
            if below.size:
                last = int(ms[below[-1]])
        out.append(Margin(low, high, least, at, negatives, last))
        low = high + 1
    return out


@dataclass(frozen=True)
class Decade:
    """R(x) on a run's checkpoints in one decade [10^d, 10^(d+1)).

    Attributes:
        low: 10^d.
        points: How many checkpoints.
        negatives: How many have B < I_{0}.
        last_negative: The last such x, or None.
        r_values: R at each checkpoint.
        deviations: (R - KAPPA) (log x)^(3/4) at each.
    """

    low: int
    points: int
    negatives: int
    last_negative: int | None
    r_values: tuple[float, ...]
    deviations: tuple[float, ...]


def _group(xs: Sequence[int]) -> dict[int, list[int]]:
    """Return the indices of xs by decade d, [10^d, 10^(d+1)); a last x = 10^D joins d = D - 1.

    Args:
        xs: The checkpoints, increasing.

    Returns:
        The indices for each d, in order.
    """
    top = math.floor(math.log10(xs[-1]))
    groups: dict[int, list[int]] = {}
    for i, x in enumerate(xs):
        d = min(len(str(x)) - 1, top - 1 if x == 10**top else top)
        groups.setdefault(d, []).append(i)
    return groups


def decades(xs: Sequence[int], counts: Sequence[int]) -> list[Decade]:
    """Return R(x) and the signs of B - I_{0} decade by decade (10^12 joins the last).

    Args:
        xs: The checkpoints, increasing, each at least 10.
        counts: B(x) at each.

    Returns:
        One Decade per decade that has a checkpoint.
    """
    values = _integral_at(np.array(xs, dtype=np.float64))
    groups = _group(xs)
    out = []
    for d in sorted(groups):
        r_values, deviations, negative = [], [], []
        for i in groups[d]:
            x, excess = xs[i], counts[i] - float(values[i])
            scale = math.log(x) ** 0.75
            r = excess * scale / math.sqrt(x)
            r_values.append(r)
            deviations.append((r - KAPPA) * scale)
            if excess < 0:
                negative.append(x)
        out.append(
            Decade(
                10**d,
                len(groups[d]),
                len(negative),
                negative[-1] if negative else None,
                tuple(r_values),
                tuple(deviations),
            )
        )
    return out


LEFT_NODES = 32
LEFT_DPS = 25


def left_cut_density(s: mpmath.mpf) -> mpmath.mpf:
    """Return |F(s)| / (s pi sqrt 2), the integrand of J, for 1/4 < s < 1/2.

    Works at the current mpmath precision.

    Args:
        s: Real, 1/4 < s < 1/2.

    Returns:
        The integrand without x^s.

    Raises:
        ValueError: If s is outside (1/4, 1/2).
    """
    s = mpf(s)
    if not mpf(1) / 4 < s < mpf(1) / 2:
        raise ValueError(f"the left cut is 1/4 < s < 1/2, got {s}")
    two = mpf(2)
    e_squared = (1 - two ** (-2 * s)) * abs(mpmath.zeta(2 * s)) * inert_product(4 * s)
    e_abs = mpmath.sqrt(e_squared / mpmath.dirichlet(2 * s, CHI_MINUS_4))
    f_squared = abs(mpmath.zeta(s)) * mpmath.dirichlet(s, CHI_MINUS_4) * e_abs / (1 - two ** (-s))
    return mpmath.sqrt(f_squared) / (s * mpmath.pi * mpmath.sqrt(2))


@dataclass(frozen=True)
class LeftNodes:
    """Points s and weights with J(x) = sum of weights * x^s.

    [1/4, 3/8] is taken in w = (s - 1/4)^(1/8) and [3/8, 1/2] in w = (1/2 -
    s)^(1/4): |F| grows like (s - 1/4)^(-1/8) and (1/2 - s)^(-1/4) at the
    ends, and both substitutions make the integrand smooth.

    Attributes:
        s: The points.
        weights: The weights, the density folded in.
    """

    s: tuple[float, ...]
    weights: tuple[float, ...]


def left_nodes(n: int = LEFT_NODES) -> LeftNodes:
    """Return n Gauss--Legendre nodes a piece for J, computed at LEFT_DPS digits.

    Args:
        n: Nodes per piece, at least 1.

    Returns:
        The nodes, 2n in all.
    """
    with mp.workdps(LEFT_DPS):
        xs, ws = mpmath.gauss_quadrature(n, "legendre")
        points, weights = [], []
        top = (mpf(1) / 8) ** (mpf(1) / 8)
        for x, w in zip(xs, ws, strict=True):
            z = (x + 1) * top / 2
            s = mpf(1) / 4 + z**8
            points.append(float(s))
            weights.append(float(w * top / 2 * 8 * z**7 * left_cut_density(s)))
        top = (mpf(1) / 8) ** (mpf(1) / 4)
        for x, w in zip(xs, ws, strict=True):
            z = (x + 1) * top / 2
            s = mpf(1) / 2 - z**4
            points.append(float(s))
            weights.append(float(w * top / 2 * 4 * z**3 * left_cut_density(s)))
    return LeftNodes(tuple(points), tuple(weights))


def left_cut(xs: Sequence[float], grid: LeftNodes | None = None) -> Floats:
    """Return J(x) at each x.

    Args:
        xs: The x, each at least 1.
        grid: ``left_nodes()`` if None.

    Returns:
        J(x).
    """
    rule = grid or left_nodes()
    s = np.array(rule.s)
    w = np.array(rule.weights)
    return np.asarray(np.exp(np.outer(np.log(np.asarray(xs, dtype=np.float64)), s)) @ w)


def left_cut_tanh_sinh(x: float) -> mpmath.mpf:
    """Return J(x) by mpmath's tanh-sinh quadrature in s, the second method.

    Args:
        x: At least 1.

    Returns:
        J(x), at the current precision.
    """
    x = mpf(x)
    return mpmath.quad(lambda s: x**s * left_cut_density(s), [mpf(1) / 4, mpf(3) / 8, mpf(1) / 2])


def model_count_at_two() -> float:
    """Return M(2) = int_0^{1/2} 2^(1-t) g(t) dt, so that I_{0}(x) = M(x) - M(2).

    Returns:
        M(2), on the rho_{1/2} nodes.
    """
    with mp.workdps(30):
        return float(model_count(2, nodes(SIGN_NODES, endpoint=HALF)))


@dataclass(frozen=True)
class ZeroDecade:
    """Z(x) = B(x) - I_{0}(x) - M(2) - J(x) on a run's checkpoints in one decade.

    Attributes:
        low: 10^d.
        z_values: Z at each checkpoint.
        scaled: Z (log x)^(3/2) / sqrt(x) at each.
    """

    low: int
    z_values: tuple[float, ...]
    scaled: tuple[float, ...]


def zero_decades(xs: Sequence[int], counts: Sequence[int]) -> list[ZeroDecade]:
    """Return Z and Z (log x)^(3/2)/sqrt(x) decade by decade (10^12 joins the last).

    Args:
        xs: The checkpoints, increasing, each at least 10.
        counts: B(x) at each.

    Returns:
        One ZeroDecade per decade that has a checkpoint.
    """
    points = np.array(xs, dtype=np.float64)
    rest = np.asarray(counts, dtype=np.float64) - _integral_at(points)
    rest = rest - model_count_at_two() - left_cut(list(points))
    out = []
    for d, index in sorted(_group(xs).items()):
        z = [float(rest[i]) for i in index]
        scaled = [
            v * math.log(xs[i]) ** 1.5 / math.sqrt(xs[i]) for v, i in zip(z, index, strict=True)
        ]
        out.append(ZeroDecade(10**d, tuple(z), tuple(scaled)))
    return out
