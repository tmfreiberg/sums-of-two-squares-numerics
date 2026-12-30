"""Unit tests of the singular series S(H) and the tilted series S(H; u).

Each method is checked against one the module does not use:

- The ball recursion against the definition: p^(-alpha) times the sum over
  a mod p^alpha of the product of the weights, cut to 0 where a valuation
  exceeds alpha - 2, in floats; and at u = 0 against the exact
  ``local.local_factor``.
- The generic closed form against the ball recursion at primes dividing no
  difference.
- The log expansion against the log of the closed form at a large p.
- The prime sums beyond P against direct sums.
- K against an identity that uses no prime sum: with A(s) the product over
  p = 3 mod 4 of (1 - p^-s)^-1, A(s)^2 = zeta(s) (1 - 2^-s) A(2s) / L(s,
  chi_-4), iterated from s = 2.
- S({0,1}) against 1/(2K^2), S({0,5}) against S({0,1}) (dilation by 5),
  and the precision claim by two settings of P and W.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import mpmath
import pytest
from mpmath import mpf

from sums_of_two_squares_numerics.arith import primes_up_to, valuation
from sums_of_two_squares_numerics.local import in_local_set, local_factor
from sums_of_two_squares_numerics.series import (
    CHI_MINUS_4,
    _l_and_derivatives,
    correction_terms,
    generic_factor,
    landau_ramanujan,
    local_tilted_factor,
    log_derivative_l1,
    log_expansion,
    log_series_derivatives,
    prime_sum_tail,
    prime_sum_tail_derivatives,
    shanks_beta,
    singular_series,
)

SETS = [(0, 1), (0, 2), (0, 9), (0, 1, 2), (0, 1, 4), (0, 3, 4), (0, 5), (0, 2, 6)]


def float_weight(p: int, m: int, u: float, alpha: int) -> float:
    """Return w_p(m; u), cut to 0 where nu_p(m) > alpha - 2, in floats."""
    if m % p**alpha == 0:
        return 0.0
    v = valuation(p, m)
    if v > alpha - 2 or not in_local_set(p, m):
        return 0.0
    if p == 2:
        c = 4 * (1 - 2 ** (u - 1))
    else:
        r = p ** (u - 1) if p % 4 == 1 else p ** (2 * u - 2)
        c = (1 - r) / (1 - 1 / p)
    return float(c * p ** (u * v))


def by_definition(hs: tuple[int, ...], p: int, u: tuple[float, ...], alpha: int) -> float:
    """Return p^-alpha times the sum over a mod p^alpha of the cut weights' product."""
    modulus = int(p**alpha)  # int ** int is Any to mypy (a negative power is a float)
    total = 0.0
    for a in range(modulus):
        product = 1.0
        for h, t in zip(hs, u, strict=True):
            product *= float_weight(p, a + h, t, alpha)
            if product == 0.0:
                break
        total += product
    return total / modulus


@pytest.mark.parametrize("p", [2, 3, 5, 7, 13])
@pytest.mark.parametrize("u", [0.0, 0.3, -1 / 3, 1 / 3])
def test_a_single_weight_integrates_to_one(p: int, u: float) -> None:
    """S_p({h}; u) = 1: the constant c_p(u) normalises the weight."""
    with mpmath.workdps(30):
        assert abs(local_tilted_factor([7], p, [u]) - 1) < mpf(10) ** -28


@pytest.mark.parametrize("hs", SETS)
@pytest.mark.parametrize("p", [2, 3, 5, 7, 11, 13])
def test_the_ball_recursion_at_zero_is_the_exact_local_factor(hs: tuple[int, ...], p: int) -> None:
    """At u = 0 the weights are 1/delta_p on S_p, so S_p(H; 0) = delta_H(p)/delta_p^k."""
    exact = local_factor(hs, p)
    with mpmath.workdps(40):
        value = local_tilted_factor(hs, p)
        assert abs(value - mpf(exact.numerator) / exact.denominator) < mpf(10) ** -35


@pytest.mark.parametrize(
    ("hs", "p", "u", "alpha"),
    [
        ((0, 1), 2, (-0.2, 0.1), 16),
        ((0, 1, 2), 2, (-1 / 3, 0.0, 0.2), 15),
        ((0, 1), 3, (0.25, -1 / 3), 10),
        ((0, 3, 4), 3, (0.1, 0.0, -0.3), 10),
        ((0, 5), 5, (0.2, -0.2), 7),
        ((0, 1, 2), 5, (0.3, 0.3, -0.1), 7),
    ],
)
def test_the_ball_recursion_matches_the_definition(
    hs: tuple[int, ...], p: int, u: tuple[float, ...], alpha: int
) -> None:
    """The cut sum at alpha is within k p^(-(alpha-2)(1 - max u)) times a small constant."""
    with mpmath.workdps(30):
        exact = float(local_tilted_factor(hs, p, u))
    gap = abs(by_definition(hs, p, u, alpha) - exact)
    bound = 8 * len(hs) * p ** (-(alpha - 2) * (1 - max(0.0, *u)))
    assert gap < bound


@pytest.mark.parametrize(
    ("hs", "u"),
    [((0, 1), (0.25, -0.1)), ((0, 1, 3), (1 / 3, -1 / 3, 0.0)), ((0, 2, 6), (0.1, 0.2, 0.3))],
)
@pytest.mark.parametrize("p", [7, 11, 13, 17])
def test_the_generic_closed_form_matches_the_ball_recursion(
    hs: tuple[int, ...], u: tuple[float, ...], p: int
) -> None:
    """At a prime dividing no difference the closed form is exact."""
    with mpmath.workdps(40):
        assert abs(generic_factor(p, u) - local_tilted_factor(hs, p, u)) < mpf(10) ** -35


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("p", [10007, 10009])
def test_the_log_expansion_matches_the_log_of_the_closed_form(k: int, p: int) -> None:
    """Summed at a large p, the expansion gives log of the generic factor to about p^-W."""
    u = [mpf(1) / 3, mpf(-1) / 5, mpf(1) / 7][:k]
    with mpmath.workdps(60):
        scale = 1 if p % 4 == 1 else 2
        exponents = [scale * (1 - t) for t in u]
        total = mpf(0)
        for mono, c in log_expansion(k, 7).items():
            s = mono[0] + sum(b * e for b, e in zip(mono[1:], exponents, strict=True))
            total += mpf(c.numerator) / c.denominator * mpf(p) ** (-s)
        assert abs(total - mpmath.log(generic_factor(p, u))) < mpf(p) ** -6


def test_the_log_expansion_has_no_linear_term_and_none_for_one_element() -> None:
    """The linear terms cancel, so every prime sum converges; for k = 1 the factor is 1."""
    assert log_expansion(1, 7) == {}
    for k in (2, 3, 4):
        assert all(sum(mono) >= 2 for mono in log_expansion(k, 5))


@pytest.mark.parametrize("s", [mpf(4) / 3, 2, mpf(7) / 2])
@pytest.mark.parametrize("residue", [1, 3])
def test_the_prime_sums_beyond_two_cutoffs_differ_by_the_primes_between(
    s: object, residue: int
) -> None:
    """Moving P from 10 to 1000 moves exactly the primes in between."""
    with mpmath.workdps(50):
        direct = mpmath.fsum(
            mpf(p) ** (-mpf(s)) for p in primes_up_to(1000) if p > 10 and p % 4 == residue
        )
        moved = prime_sum_tail(s, residue, 10) - prime_sum_tail(s, residue, 1000)
        assert abs(moved - direct) < mpf(10) ** -45


@pytest.mark.parametrize("residue", [1, 3])
def test_a_prime_sum_beyond_p_matches_a_direct_sum(residue: int) -> None:
    """At s = 3 the sum beyond 10 is the sum up to 10^6 plus less than 10^-12."""
    with mpmath.workdps(30):
        direct = mpmath.fsum(
            mpf(p) ** -3 for p in primes_up_to(10**6) if p > 10 and p % 4 == residue
        )
        gap = prime_sum_tail(3, residue, 10) - direct
        assert 0 < gap < mpf(10) ** -12


def test_k_matches_an_identity_with_no_prime_sum() -> None:
    """K from the prime sums equals K from iterating A(s)^2 = zeta(s)(1 - 2^-s) A(2s) / L(s)."""
    with mpmath.workdps(50):
        log_a = mpf(0)
        s, w = mpf(2), mpf(1) / 2
        while s < 400:
            log_a += w * mpmath.log(
                mpmath.zeta(s) * (1 - mpf(2) ** (-s)) / mpmath.dirichlet(s, CHI_MINUS_4)
            )
            s, w = 2 * s, w / 2
        independent = mpmath.exp(log_a / 2) / mpmath.sqrt(2)
        for cutoff in (100, 1000):
            assert abs(landau_ramanujan(cutoff=cutoff, dps=40) - independent) < mpf(10) ** -38
        assert mpmath.nstr(independent, 10) == "0.7642236536"


def test_the_series_of_0_1_is_one_over_twice_k_squared() -> None:
    """S({0,1}) = 1/(2K^2), the brief's check, to 24 digits at W = 8."""
    k = landau_ramanujan(dps=40)
    with mpmath.workdps(40):
        target = 1 / (2 * k**2)
        value = singular_series([0, 1], weight=8, dps=30)
        assert abs(value / target - 1) < mpf(10) ** -24
        assert mpmath.nstr(value, 6) == "0.856109"


def test_dilation_by_a_prime_one_mod_four_keeps_s() -> None:
    """S({0,5}) = S({0,1}) and S({0,5,10}) = S({0,1,2}): dilation by 5."""
    with mpmath.workdps(40):
        assert abs(singular_series([0, 5]) - singular_series([0, 1])) < mpf(10) ** -30
        assert abs(singular_series([0, 5, 10]) - singular_series([0, 1, 2])) < mpf(10) ** -30


def test_the_paper_value_of_s_0_1_2() -> None:
    """S({0,1,2}) = 0.262089..., as the paper prints it (rounded)."""
    assert mpmath.nstr(singular_series([0, 1, 2]), 6) == "0.262089"


@pytest.mark.parametrize(
    ("hs", "u", "cutoff", "weight"),
    [
        ((0, 1), None, 2000, 7),
        ((0, 1, 2), None, 2000, 7),
        pytest.param((0, 9), (0.25, -0.1), 2000, 7, marks=pytest.mark.slow),
        ((0, 1, 2), (1 / 3, 1 / 3, 1 / 3), 1000, 7),
        pytest.param((0, 3, 4), (-1 / 3, 0.2, 0.1), 1000, 7, marks=pytest.mark.slow),
    ],
)
def test_two_settings_agree_to_thirteen_digits(
    hs: tuple[int, ...], u: tuple[float, ...] | None, cutoff: int, weight: int
) -> None:
    """The default P = 1000, W = 6 against a larger P or W: no reported digit moves.

    For three tilted elements only W grows (a larger P there costs seconds,
    and moving P is tested exactly by the prime sums between two cut-offs).
    """
    a = singular_series(hs, u)
    b = singular_series(hs, u, cutoff=cutoff, weight=weight)
    with mpmath.workdps(40):
        assert abs(a / b - 1) < mpf(10) ** -13


def test_the_closed_form_of_l_prime_over_l_at_one() -> None:
    """L'/L(1, chi_-4) against -(4/pi) sum_n (-1)^n log(2n+1)/(2n+1)."""
    with mpmath.workdps(30):
        series = mpmath.nsum(
            lambda n: (-1) ** n * mpmath.log(2 * n + 1) / (2 * n + 1), [0, mpmath.inf]
        )
        assert abs(log_derivative_l1() + 4 / mpmath.pi * series) < mpf(10) ** -25


@pytest.mark.slow
def test_beta_does_not_depend_on_the_cutoff() -> None:
    """Beta at P = 100 and P = 1000 agree; its prime sum is also checked directly to 10^5."""
    with mpmath.workdps(40):
        assert (
            abs(shanks_beta(cutoff=100, dps=30) - shanks_beta(cutoff=1000, dps=30)) < mpf(10) ** -28
        )
    prime_sum = math.fsum(math.log(p) / (p * p - 1) for p in primes_up_to(10**5) if p % 4 == 3)
    with mpmath.workdps(30):
        beta = shanks_beta()
        rough = (mpmath.log(2) - mpmath.euler - log_derivative_l1() + 2 * prime_sum) / 2
        # The direct sum misses the primes above 10^5: about 5 * 10^-6 of beta.
        assert 0 < beta - rough < mpf(10) ** -5


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: singular_series([0, 1], [0.1]), "one tilt per element"),
        (lambda: singular_series([0, 1], [0.5, 0]), "at most 1/3"),
        (lambda: singular_series([0, 100], cutoff=50), "largest difference"),
        (lambda: local_tilted_factor([0, 1], 9), "must be prime"),
        (lambda: log_expansion(0, 6), "need k >= 1"),
        (lambda: prime_sum_tail(2, 2, 10), "residue must be 1 or 3"),
        (lambda: prime_sum_tail(1, 1, 10), "need s > 1"),
        (lambda: singular_series([0, 0]), "distinct"),
    ],
)
def test_bad_arguments_are_refused(call: Callable[[], object], message: str) -> None:
    """Each refusal says what was wrong."""
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.slow
def test_the_exact_derivatives_match_central_differences() -> None:
    """Gradient and Hessian of log S({0,1}; u) at 0 against differences with step 10^-4."""
    grad, hess = log_series_derivatives([0, 1])
    h = mpf("1e-4")

    def f(a: Any, b: Any) -> Any:
        return mpmath.log(singular_series([0, 1], [a, b], dps=25))

    with mpmath.workdps(30):
        f00 = f(0, 0)
        assert abs((f(h, 0) - f(-h, 0)) / (2 * h) - grad[0]) < 1e-7
        assert abs((f(0, h) - f(0, -h)) / (2 * h) - grad[1]) < 1e-7
        assert abs((f(h, 0) - 2 * f00 + f(-h, 0)) / h**2 - hess[0][0]) < 1e-7
        assert abs((f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h) - hess[0][1]) < 1e-7


@pytest.mark.parametrize(
    ("hs", "d_paper", "digits"), [((0, 1), "0.15688", 5), ((0, 1, 2), "1.58548", 6)]
)
def test_d_matches_the_paper(hs: tuple[int, ...], d_paper: str, digits: int) -> None:
    """D_{0,1} = 0.15688 and D_{0,1,2} = 1.58548, as the brief prints them."""
    d, _ = correction_terms(hs)
    assert mpmath.nstr(d, digits) == d_paper


def test_l_derivatives_of_chi_minus_4_match_the_alternating_series() -> None:
    """L' and L'' at 7/3 from Hurwitz zeta against sum (-1)^n (-log(2n+1))^m (2n+1)^-s."""
    with mpmath.workdps(30):
        s = mpf(7) / 3
        _, first, second = _l_and_derivatives(s, twisted=True)
        for order, value in ((1, first), (2, second)):
            series = mpmath.nsum(
                lambda n, order=order: (
                    (-1) ** n * (-mpmath.log(2 * n + 1)) ** order / (2 * n + 1) ** s
                ),
                [0, mpmath.inf],
                method="alternating",
            )
            assert abs(value - series) < mpf(10) ** -25


def test_prime_sum_derivatives_match_differences_of_the_sum() -> None:
    """Pi' and Pi'' at s = 2 against central differences of prime_sum_tail."""
    with mpmath.workdps(40):
        h = mpf("1e-6")
        for residue in (1, 3):
            d1, d2 = prime_sum_tail_derivatives(2, residue, 100)
            f = [prime_sum_tail(2 + j * h, residue, 100) for j in (-1, 0, 1)]
            assert abs((f[2] - f[0]) / (2 * h) - d1) < mpf(10) ** -10
            assert abs((f[2] - 2 * f[1] + f[0]) / h**2 - d2) < mpf(10) ** -8
