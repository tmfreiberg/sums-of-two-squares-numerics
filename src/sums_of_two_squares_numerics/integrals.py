"""The density g, the integral I_{0}(x) of the model of B(x), and their quadrature.

For 0 < t <= 1/3,

    g(t) = sqrt(-t zeta(1-t) L(1-t, chi_-4)) / (pi (1-t) sqrt(t (1 - 2^(t-1))))
           * A(2 - 2t)^(1/2),

where A(s) is the product over p = 3 mod 4 of (1 - p^-s)^-1, and B(x) is
the integral over t in [0, 1/3] of x^(1-t) g(t), up to a smaller error.
The density of B near t is rho(t), the integral over u of (1-u) g(u)
t^(-u); its integral from 2 to x is

    I_{0}(x) = integral over u in [0, 1/3] of g(u) (x^(1-u) - 2^(1-u)) du,

since the integral of (1-u) t^(-u) from 2 to x is x^(1-u) - 2^(1-u).

g(u) behaves like (K / sqrt(pi)) u^(-1/2) at 0, so every integral over u
is taken in v = sqrt(u): the weight G(v) = 2 v g(v^2) is smooth (its
square root of t cancels by hand), and the integrals over v in [0,
3^(-1/2)] are Gauss--Legendre sums (``Nodes``). The second quadrature
for the tests is mpmath's tanh-sinh in u itself, which copes with the
endpoint singularity.

A(s) comes from A(s)^2 = zeta(s) (1 - 2^-s) A(2s) / L(s, chi_-4) iterated
(``inert_product``): no prime is summed. -t zeta(1-t) is evaluated with
extra bits as t -> 0, where forming 1 - t would otherwise cost the digits
of t and the pole of zeta would magnify the loss.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Any

import mpmath
import numpy as np
import numpy.typing as npt
from mpmath import mp, mpf

from sums_of_two_squares_numerics.series import CHI_MINUS_4, singular_series
from sums_of_two_squares_numerics.tilted import series_grid

DEFAULT_NODES = 48
DEFAULT_DPS = 30
THIRD = Fraction(1, 3)
HALF = Fraction(1, 2)
ENDPOINTS = (THIRD, HALF)

type Real = Any  # an mpmath mpf; mpmath has no type information


def inert_product(s: Real) -> Real:
    """Return A(s), the product over p = 3 mod 4 of (1 - p^-s)^-1, for s > 1.

    From A(s)^2 = zeta(s) (1 - 2^-s) A(2s) / L(s, chi_-4), so log A(s) is
    the sum over n >= 0 of 2^-(n+1) log of zeta (1 - 2^-t) / L at t = 2^n
    s; the terms fall like 2^(-n) 3^(-2^n s). Works at the current mpmath
    precision.

    Args:
        s: Real, above 1.

    Returns:
        A(s); A(2) = 2 K^2.

    Raises:
        ValueError: If s is at most 1.

    Example:
        >>> print(mpmath.nstr(inert_product(2), 12))
        1.16807558541
    """
    s = mpf(s)
    if s <= 1:
        raise ValueError(f"A(s) converges for s > 1 only, got {s}")
    eps = mpf(2) ** (-mp.prec - 10)
    total = mpf(0)
    weight = mpf(1) / 2
    t = s
    while True:
        term = mpmath.log(mpmath.zeta(t) * (1 - mpf(2) ** (-t)) / mpmath.dirichlet(t, CHI_MINUS_4))
        total += weight * term
        if abs(term) < eps:
            return mpmath.exp(total)
        t, weight = 2 * t, weight / 2


def _minus_t_zeta(t: Real) -> Real:
    """Return -t zeta(1 - t), with enough bits that 1 - t keeps the digits of t.

    Args:
        t: Real, 0 < t < 1.

    Returns:
        -t zeta(1 - t), which tends to 1 as t -> 0.
    """
    extra = max(0, -int(mpmath.mag(t))) + 10
    with mp.workprec(mp.prec + extra):
        return -t * mpmath.zeta(1 - t)


def g_weight(v: Real) -> Real:
    """Return G(v) = 2 v g(v^2), the density g in the variable v = sqrt(u).

    With t = v^2, G(v) = 2 sqrt(-t zeta(1-t) L(1-t, chi_-4) A(2-2t)) /
    (pi (1-t) sqrt(1 - 2^(t-1))): the factor sqrt(t) of g's denominator
    is cancelled by 2v. Works at the current mpmath precision.

    Args:
        v: Real, 0 < v <= 3^(-1/2).

    Returns:
        G(v); it tends to 2K / sqrt(pi) as v -> 0.

    Example:
        >>> print(mpmath.nstr(g_weight(mpf("0.5")), 12))
        1.26393941159
    """
    t = mpf(v) ** 2
    top = _minus_t_zeta(t) * mpmath.dirichlet(1 - t, CHI_MINUS_4) * inert_product(2 - 2 * t)
    return 2 * mpmath.sqrt(top) / (mpmath.pi * (1 - t) * mpmath.sqrt(1 - mpf(2) ** (t - 1)))


def g_density(t: Real) -> Real:
    """Return g(t), for 0 < t < 1/2 (it grows like (1/2 - t)^(-1/4) there).

    Args:
        t: Real, 0 < t < 1/2.

    Returns:
        g(t) = G(sqrt t) / (2 sqrt t).

    Example:
        >>> print(mpmath.nstr(g_density(mpf("0.25")), 12))  # G(1/2) / 1
        1.26393941159
    """
    v = mpmath.sqrt(mpf(t))
    return g_weight(v) / (2 * v)


@dataclass(frozen=True)
class Nodes:
    """Gauss--Legendre nodes for the integrals over u in [0, 1/3], taken in v = sqrt(u).

    Attributes:
        u: The points u_i = v_i^2.
        weights: w_i G(v_i): the Gauss--Legendre weight on [0, 3^(-1/2)]
            times the density, so that the integral of g(u) f(u) du is
            the sum of weights[i] f(u[i]).
        dps: The decimal digits they were computed with.
    """

    u: tuple[Real, ...]
    weights: tuple[Real, ...]
    dps: int


@cache
def nodes(n: int = DEFAULT_NODES, dps: int = DEFAULT_DPS, endpoint: Fraction = THIRD) -> Nodes:
    """Return Gauss--Legendre nodes on [0, endpoint] with the density folded into their weights.

    For the endpoint 1/3 (rho = rho_{1/3}, the paper's): n nodes in v =
    sqrt(u). For 1/2 (rho_{1/2}, the paper's remark on the endpoint): g
    grows like (1/2 - u)^(-1/4) at 1/2, where A(2 - 2u) diverges, so [0,
    1/2] is split at 1/4: n nodes in v = sqrt(u) on [0, 1/4], n in w = (1/2
    - u)^(1/4) on [1/4, 1/2], where g(u) 4 w^3 is smooth. 2n in all.

    Args:
        n: The number of nodes (per piece), at least 1.
        dps: The decimal digits to compute them with.
        endpoint: 1/3 or 1/2.

    Returns:
        The nodes; computing them evaluates G n times (about a second for
        48 at 30 digits), so they are kept.

    Raises:
        ValueError: If n is less than 1 or the endpoint is neither.
    """
    if n < 1:
        raise ValueError(f"need at least one node, got {n}")
    if endpoint not in ENDPOINTS:
        raise ValueError(f"the endpoint is 1/3 or 1/2, got {endpoint}")
    if endpoint == HALF:
        return _half_nodes(n, dps)
    with mp.workdps(dps):
        top = 1 / mpmath.sqrt(3)
        xs, ws = mpmath.gauss_quadrature(n, "legendre")
        vs = [(x + 1) * top / 2 for x in xs]
        return Nodes(
            u=tuple(v * v for v in vs),
            weights=tuple(w * top / 2 * g_weight(v) for v, w in zip(vs, ws, strict=True)),
            dps=dps,
        )


def _half_nodes(n: int, dps: int) -> Nodes:
    """Return the 2n nodes on [0, 1/2], as ``nodes`` describes.

    Args:
        n: Nodes per piece.
        dps: The decimal digits.

    Returns:
        The nodes, u increasing.
    """
    with mp.workdps(dps):
        xs, ws = mpmath.gauss_quadrature(n, "legendre")
        us: list[Real] = []
        weights: list[Real] = []
        top = mpf(1) / 2
        for x, w in zip(xs, ws, strict=True):
            v = (x + 1) * top / 2
            us.append(v * v)
            weights.append(w * top / 2 * g_weight(v))
        far = mpf(1) / mpmath.sqrt(2)
        pieces = []
        for x, w in zip(xs, ws, strict=True):
            z = (x + 1) * far / 2
            u = mpf(1) / 2 - z**4
            pieces.append((u, w * far / 2 * 4 * z**3 * g_density(u)))
        for u, weight in sorted(pieces):
            us.append(u)
            weights.append(weight)
        return Nodes(u=tuple(us), weights=tuple(weights), dps=dps)


def model_count(x: Real, grid: Nodes | None = None) -> Real:
    """Return the integral over t in [0, 1/3] of x^(1-t) g(t), the model of B(x).

    Args:
        x: Real, at least 2.
        grid: The nodes; ``nodes()`` if None.

    Returns:
        The integral, at the nodes' precision.
    """
    grid = grid or nodes()
    with mp.workdps(grid.dps):
        x = mpf(x)
        return mpmath.fsum(w * x ** (1 - u) for u, w in zip(grid.u, grid.weights, strict=True))


def integral_b(x: Real, grid: Nodes | None = None) -> Real:
    """Return I_{0}(x), the integral of rho from 2 to x.

    Args:
        x: Real, at least 2.
        grid: The nodes; ``nodes()`` if None.

    Returns:
        I_{0}(x) = model_count(x) - model_count(2).

    Raises:
        ValueError: If x is below 2.

    Example:
        >>> print(mpmath.nstr(integral_b(10**9), 12))
        173156829.085
    """
    if x < 2:
        raise ValueError(f"I(x) starts at 2, got x = {x}")
    grid = grid or nodes()
    with mp.workdps(grid.dps):
        return model_count(x, grid) - model_count(2, grid)


def integral_b_tanh_sinh(x: Real, dps: int = DEFAULT_DPS, endpoint: Fraction = THIRD) -> Real:
    """Return I_{0}(x) by mpmath's tanh-sinh quadrature in u, the second method.

    Tanh-sinh copes with the singularities of g at 0 and, for the endpoint
    1/2, at 1/2, without any change of variable.

    Args:
        x: Real, at least 2.
        dps: The decimal digits to work with.
        endpoint: 1/3 or 1/2.

    Returns:
        I_{0}(x).
    """
    with mp.workdps(dps):
        x = mpf(x)
        top = mpf(endpoint.numerator) / endpoint.denominator
        return mpmath.quad(lambda u: g_density(u) * (x ** (1 - u) - mpf(2) ** (1 - u)), [0, top])


def rho(t: Real, grid: Nodes | None = None) -> Real:
    """Return the density of B at t: the integral over u of (1-u) g(u) t^(-u).

    Args:
        t: Real, at least 2.
        grid: The nodes; ``nodes()`` if None.

    Returns:
        rho(t), about K / sqrt(log t).
    """
    grid = grid or nodes()
    with mp.workdps(grid.dps):
        t = mpf(t)
        return mpmath.fsum(
            w * (1 - u) * t ** (-u) for u, w in zip(grid.u, grid.weights, strict=True)
        )


def _t_integral(sigma: npt.NDArray[np.float64], x: float) -> npt.NDArray[np.float64]:
    """Return the integral of t^(-sigma) from 2 to x, at each sigma.

    It is (x^(1-sigma) - 2^(1-sigma)) / (1 - sigma); written with expm1 so
    that sigma near 1 (a triple of tilts near 1/3) loses nothing.

    Args:
        sigma: Sums of tilts.
        x: The upper limit, at least 2.

    Returns:
        The integrals.
    """
    a = 1 - sigma
    log_x = np.log(x)
    log_2 = np.log(2.0)
    small = np.abs(a) < 1e-12
    safe = np.where(small, 1.0, a)
    general = (np.expm1(safe * log_x) - np.expm1(safe * log_2)) / safe
    return np.asarray(np.where(small, log_x - log_2, general), dtype=np.float64)


def integral_h(
    h_set: Sequence[int],
    xs: Sequence[float],
    n: int = DEFAULT_NODES,
    endpoint: Fraction = THIRD,
    two_adic_cap: int | None = None,
) -> list[float]:
    """Return I_H(x) at each x, by a tensor Gauss--Legendre rule in v = sqrt(u).

    Raises ValueError, from ``tilted.series_grid``, if H is not increasing
    and distinct.

    I_H(x) is the integral over u in [0, 1/3]^k of S(H; u) prod_j (1 - u_j)
    g(u_j) times the integral of t^(-u_1 - ... - u_k) from 2 to x. S(H; u)
    is evaluated on the grid once (``tilted.series_grid``, double
    precision); each x is then one weighted sum.

    Args:
        h_set: The set H, increasing.
        xs: The values of x, each at least 2.
        n: Nodes along each axis (per piece, for the endpoint 1/2).
        endpoint: 1/3, the paper's rho, or 1/2, rho_{1/2}: the u integral
            over [0, endpoint]^k.
        two_adic_cap: None (exact) or a cap on the 2-adic valuations kept
            in S(H; u), as ``tilted.series_grid`` takes it.

    Returns:
        I_H(x) for each x, in double precision (8 digits are claimed; the
        tests check that more nodes change none).
    """
    hs = tuple(h_set)
    u = np.array([float(a) for a in nodes(n, endpoint=endpoint).u])
    grid = series_grid(hs, u, two_adic_cap=two_adic_cap)
    return _tensor_integral(grid, len(hs), xs, n, endpoint)


def _tensor_integral(
    series: npt.NDArray[np.float64] | float,
    k: int,
    xs: Sequence[float],
    n: int,
    endpoint: Fraction = THIRD,
) -> list[float]:
    """Return the integral over [0, 1/3]^k of series prod (1 - u_j) g(u_j) times the t integral.

    Args:
        series: The values of S(H; u) on the grid, or a constant.
        k: The number of axes.
        xs: The values of x, each at least 2.
        n: Nodes along each axis.
        endpoint: 1/3 or 1/2, as ``nodes`` takes it.

    Returns:
        One value per x.
    """
    weight, sigma = _weight_and_sigma(series, k, n, endpoint)
    return [float(np.sum(weight * _t_integral(sigma, float(x)))) for x in xs]


def _weight_and_sigma(
    series: npt.NDArray[np.float64] | float, k: int, n: int, endpoint: Fraction
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the weights S(H; u) prod (1 - u_j) g(u_j) dw and the sums of u, on the grid.

    The density of I_H at t is then the sum of weight * t^(-sigma).

    Args:
        series: The values of S(H; u) on the grid, or a constant.
        k: The number of axes.
        n: Nodes along each axis.
        endpoint: 1/3 or 1/2, as ``nodes`` takes it.

    Returns:
        The weights and the sums of tilts, both with one axis per element.
    """
    grid = nodes(n, endpoint=endpoint)
    u = np.array([float(a) for a in grid.u])
    w = np.array([float(b) for b in grid.weights]) * (1 - u)
    size = len(grid.u)
    weight = np.broadcast_to(np.asarray(series, dtype=np.float64), (size,) * k)
    sigma = np.zeros((size,) * k)
    for j in range(k):
        shape = [1] * k
        shape[j] = size
        weight = weight * w.reshape(shape)
        sigma = sigma + u.reshape(shape)
    return np.asarray(weight, dtype=np.float64), sigma


FAMILY_DIRECT = 2000


def family_expectation(
    h_set: Sequence[int],
    c: int,
    xs: Sequence[int],
    n: int = DEFAULT_NODES,
    endpoint: Fraction = THIRD,
) -> list[float]:
    """Return the sum over a = 1 .. isqrt(x // c) of rho_H(c a^2), the density of I_H.

    That is the model's count of H among the n = c a^2 up to x.

    rho_H(t), the density of I_H, is the sum over the grid of weight *
    t^(-sigma). The first FAMILY_DIRECT terms are summed one by one; the
    rest as the integral of rho_H(c a^2) over a, in closed form on the
    grid, plus the trapezoidal end terms (f(A) - f(A0))/2. The next correction,
    (f'(A) - f'(A0))/12, is below f(A0)/(6 A0) and is left out.

    Args:
        h_set: The set H.
        c: The multiplier, at least 1.
        xs: The x, each at least c.
        n: Nodes along each axis.
        endpoint: 1/3 or 1/2.

    Returns:
        One value per x.

    Raises:
        ValueError: If c is below 1 or an x below c.
    """
    if c < 1 or any(x < c for x in xs):
        raise ValueError(f"need c >= 1 and every x >= c, got c = {c}, x = {list(xs)}")
    hs = tuple(h_set)
    u = np.array([float(a) for a in nodes(n, endpoint=endpoint).u])
    weight, sigma = _weight_and_sigma(series_grid(hs, u), len(hs), n, endpoint)
    weight, sigma = weight.ravel(), sigma.ravel()

    def density(a: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        logs = np.log(c * a * a)
        return np.asarray(np.exp(-np.outer(logs, sigma)) @ weight, dtype=np.float64)

    out = []
    for x in xs:
        top = math.isqrt(x // c)
        direct = min(top, FAMILY_DIRECT)
        total = float(np.sum(density(np.arange(1, direct + 1, dtype=np.float64))))
        if top > direct:
            b = 1 - 2 * sigma
            log_top, log_low = math.log(top), math.log(direct)
            small = np.abs(b) < 1e-12
            safe = np.where(small, 1.0, b)
            part = (np.expm1(safe * log_top) - np.expm1(safe * log_low)) / safe
            part = np.where(small, log_top - log_low, part)
            total += float(np.sum(weight * np.power(float(c), -sigma) * part))
            ends = density(np.array([float(top), float(direct)]))
            total += float(ends[0] - ends[1]) / 2
        out.append(total)
    return out


def integral_rho_power(k: int, xs: Sequence[float], n: int = DEFAULT_NODES) -> list[float]:
    """Return the integral of rho(t)^k from 2 to x at each x.

    rho(t)^k is the integral over [0, 1/3]^k of prod (1 - u_j) g(u_j)
    t^(-sum u), so the t integral is I_H(x) with S(H; u) replaced by 1: the
    same grid, and S(H) times it is the frozen conjecture's main term.

    Args:
        k: The power, at least 1.
        xs: The values of x, each at least 2.
        n: Nodes along each axis.

    Returns:
        The integrals, in double precision.

    Raises:
        ValueError: If k is below 1.

    Example:
        >>> a, = integral_rho_power(1, [1e9])
        >>> b = float(integral_b(1e9))
        >>> abs(a / b - 1) < 1e-14
        True
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return _tensor_integral(1.0, k, xs, n)


def predicted_ratio(
    h_set: Sequence[int],
    xs: Sequence[float],
    n: int = DEFAULT_NODES,
    counts: Sequence[int] | None = None,
) -> list[float]:
    """Return I_H(x) / (x S(H) d(x)^k) at each x: the paper's predicted ratio.

    The density d(x) is I_{0}(x)/x, the version the paper's columns use, or,
    given the counts, B(x)/x, the version its caption names (the owner
    chooses; both are computed until then).

    Raises ValueError, from ``integral_h``, if H is not valid.

    Args:
        h_set: The set H, increasing.
        xs: The values of x, each above 2.
        n: Nodes along each axis.
        counts: B(x) at each x, for the second version.

    Returns:
        The ratios; in the first version they tend to 1 like 1 + D_H/log x
        + E_H/(log x)^2.

    Raises:
        ValueError: If the counts are not one per x.
    """
    if counts is not None and len(counts) != len(xs):
        raise ValueError(f"need one count per x: {len(counts)} counts, {len(xs)} x")
    k = len(h_set)
    s = float(singular_series(list(h_set)))
    values = integral_h(h_set, xs, n)
    out = []
    for i, (x, value) in enumerate(zip(xs, values, strict=True)):
        if counts is None:
            with mp.workdps(30):
                density = float(integral_b(x) / x)
        else:
            density = counts[i] / float(x)
        out.append(value / (float(x) * s * density**k))
    return out
