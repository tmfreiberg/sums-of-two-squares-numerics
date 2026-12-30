"""Unit tests of g, rho and I_{0}(x).

Independent methods: A(s) against the direct product over primes and
against 2K^2 from ``series`` (which sums primes; A here sums none); G
against its limit 2K/sqrt(pi) at 0; Gauss--Legendre against more nodes
and against mpmath's tanh-sinh in u; rho against I_{0} by integrating it
over t; and the paper's check values B(x)/I_{0}(x) at 10^9 and 9 * 10^9.
"""

from __future__ import annotations

from fractions import Fraction

import mpmath
import pytest
from mpmath import mpf

from sums_of_two_squares_numerics.arith import primes_up_to
from sums_of_two_squares_numerics.integrals import (
    HALF,
    _minus_t_zeta,
    g_density,
    g_weight,
    inert_product,
    integral_b,
    integral_b_tanh_sinh,
    nodes,
    rho,
)
from sums_of_two_squares_numerics.series import landau_ramanujan


def test_a_of_two_is_twice_k_squared() -> None:
    """A(2) = 2K^2: two routes, one summing primes and one not."""
    k = landau_ramanujan(dps=40)
    with mpmath.workdps(40):
        assert abs(inert_product(2) - 2 * k**2) < mpf(10) ** -35


def test_a_matches_the_direct_product_at_three() -> None:
    """At s = 3 the product over p = 3 mod 4 up to 10^5 is short by about 10^-10."""
    with mpmath.workdps(30):
        direct = mpf(1)
        for p in primes_up_to(10**5):
            if p % 4 == 3:
                direct /= 1 - mpf(p) ** -3
        gap = inert_product(3) - direct
        assert 0 < gap < mpf(10) ** -9


def test_minus_t_zeta_keeps_its_digits_near_zero() -> None:
    """-t zeta(1-t) at t = 10^-20 is 1 - gamma t (zeta(1-t) = -1/t + gamma + O(t)), to 29 digits.

    Formed without extra bits, 1 - t would cost about 10^-10.
    """
    t = mpf(10) ** -20
    with mpmath.workdps(30):
        assert abs(_minus_t_zeta(t) - (1 - mpmath.euler * t)) < mpf(10) ** -29


def test_g_weight_tends_to_its_limit_and_matches_g() -> None:
    """G(v) -> 2K/sqrt(pi) as v -> 0, and g(t) = G(sqrt t) / (2 sqrt t)."""
    k = landau_ramanujan()
    with mpmath.workdps(30):
        limit = 2 * k / mpmath.sqrt(mpmath.pi)
        assert abs(g_weight(mpf(10) ** -7) - limit) < mpf(10) ** -12
        assert abs(g_density(mpf("0.04")) - g_weight(mpf("0.2")) / mpf("0.4")) < mpf(10) ** -25


@pytest.mark.slow
@pytest.mark.parametrize("x", [10**4, 10**9, 10**12, 10**13])
def test_more_nodes_change_nothing(x: int) -> None:
    """48 against 72 Gauss--Legendre nodes: equal to 10^-18 relative."""
    with mpmath.workdps(30):
        assert abs(integral_b(x) / integral_b(x, nodes(72)) - 1) < mpf(10) ** -18


@pytest.mark.slow
def test_tanh_sinh_in_u_agrees() -> None:
    """The tanh-sinh rule of mpmath, in u and with the singularity, agrees to 10^-10 relative.

    At 20 digits tanh-sinh itself is good to about 10^-12 here (10^-17 at
    30, which takes 20 s): ample for the 8 digits the integrals need.
    """
    with mpmath.workdps(30):
        assert abs(integral_b(10**9) / integral_b_tanh_sinh(10**9, dps=20) - 1) < mpf(10) ** -10


@pytest.mark.slow
def test_rho_one_half_agrees_with_tanh_sinh() -> None:
    """I_{0} with rho_{1/2}: the split Gauss--Legendre rule against tanh-sinh on [0, 1/2].

    Tanh-sinh takes g's (1/2 - u)^(-1/4) at 1/2 as it comes; the rule
    removes it by w = (1/2 - u)^(1/4). They agree to 10^-13 relative (1.2e-14
    with tanh-sinh at 25 digits, 17 s), and 24 nodes a piece already match
    48 to 10^-17.
    """
    with mpmath.workdps(30):
        value = integral_b(10**12, nodes(48, endpoint=HALF))
        assert abs(value / integral_b_tanh_sinh(10**12, dps=25, endpoint=HALF) - 1) < 1e-13
        assert abs(integral_b(10**12, nodes(24, endpoint=HALF)) / value - 1) < 1e-17
        assert value > integral_b(10**12)


def test_rho_integrates_to_i() -> None:
    """The integral of rho from 2 to 10^4, by mpmath, is I_{0}(10^4)."""
    with mpmath.workdps(25):
        total = mpmath.quad(rho, [2, 10, 100, 1000, 10**4])
        assert abs(total / integral_b(10**4) - 1) < mpf(10) ** -18


@pytest.mark.parametrize(
    ("x", "count", "ratio"),
    [(10**9, 173229059, "1.00042"), (9 * 10**9, 1477457208, "1.00019")],
)
def test_the_papers_check_values_of_b_over_i(x: int, count: int, ratio: str) -> None:
    """B(x)/I_{0}(x) as the brief gives it, with its B(x) (FKR2017 Fig. 2, from n = 0)."""
    with mpmath.workdps(30):
        assert mpmath.nstr(count / integral_b(x), 6) == ratio


def test_bad_arguments_are_refused() -> None:
    """A(s) needs s > 1, the nodes need one at least, and I starts at 2."""
    with pytest.raises(ValueError, match="s > 1"):
        inert_product(1)
    with pytest.raises(ValueError, match="at least one node"):
        nodes(0)
    with pytest.raises(ValueError, match="1/3 or 1/2"):
        nodes(8, endpoint=Fraction(1, 4))
    with pytest.raises(ValueError, match="starts at 2"):
        integral_b(1)


@pytest.mark.parametrize("k", [2, 3])
def test_the_integral_of_rho_power_matches_a_quadrature_in_t(k: int) -> None:
    """int_2^x rho^k on the u grid against mpmath's quadrature in log t of rho(t)^k, to 10^-13."""
    from sums_of_two_squares_numerics.integrals import integral_rho_power, rho

    with mpmath.workdps(20):
        direct = mpmath.quad(
            lambda s: rho(mpmath.exp(s)) ** k * mpmath.exp(s),
            [mpmath.log(2), 3, 8, mpmath.log(10**6)],
        )
    assert abs(integral_rho_power(k, [1e6])[0] / float(direct) - 1) < 1e-13
    with pytest.raises(ValueError, match="at least 1"):
        integral_rho_power(0, [1e6])


def test_the_family_expectation_matches_a_direct_sum() -> None:
    """Direct up to a = 2000, an integral beyond: against summing every a, to 1e-8."""
    import math

    import numpy as np

    from sums_of_two_squares_numerics import integrals
    from sums_of_two_squares_numerics.tilted import series_grid

    x, c = 10**9, 5
    top = math.isqrt(x // c)
    u = np.array([float(a) for a in nodes(16, endpoint=HALF).u])
    weight, sigma = integrals._weight_and_sigma(series_grid((0, 5), u), 2, 16, HALF)
    a = np.arange(1, top + 1, dtype=np.float64)
    direct = float(np.sum(np.exp(-np.outer(np.log(c * a * a), sigma.ravel())) @ weight.ravel()))
    fast = integrals.family_expectation((0, 5), c, [x], n=16, endpoint=HALF)[0]
    assert top > integrals.FAMILY_DIRECT
    assert abs(fast / direct - 1) < 1e-8
    small = integrals.family_expectation((0, 5), c, [500], n=16, endpoint=HALF)[0]
    assert small == pytest.approx(
        float(np.sum(np.exp(-np.outer(np.log(c * a[:10] ** 2), sigma.ravel())) @ weight.ravel()))
    )
    with pytest.raises(ValueError, match="c >= 1"):
        integrals.family_expectation((0, 5), 0, [x])
