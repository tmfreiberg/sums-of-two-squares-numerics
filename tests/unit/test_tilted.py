"""Unit tests of S(H; u) on grids, and of I_H(x).

The grid is checked point by point against ``series.singular_series``
(high precision, one point at a time); the prime-sum interpolant against
exact prime sums; I_H against more nodes, against I_{0} for one element,
and against the paper's check values.
"""

from __future__ import annotations

import itertools

import mpmath
import numpy as np
import pytest
from mpmath import mpf

from sums_of_two_squares_numerics.integrals import (
    HALF,
    integral_b,
    integral_h,
    nodes,
    predicted_ratio,
)
from sums_of_two_squares_numerics.series import correction_terms, prime_sum_tail, singular_series
from sums_of_two_squares_numerics.tilted import (
    S_BOTTOM,
    S_TOP,
    interpolant,
    near_one,
    prime_sum_grid,
    series_grid,
)

POINTS = np.array([0.0, 0.07, 0.2, 1 / 3])


@pytest.mark.parametrize("residue", [1, 3])
def test_the_interpolant_matches_exact_prime_sums(residue: int) -> None:
    """Pi_c(s) from the Chebyshev fit is within 10^-12 relative of the exact sum."""
    pi = interpolant(residue, 1000)
    with mpmath.workdps(50):
        for s in np.linspace(S_BOTTOM, S_TOP - 0.01, 9):
            exact = float(prime_sum_tail(mpf(float(s)), residue, 1000))
            assert abs(pi(np.array([s]))[0] / exact - 1) < 1e-12
    assert pi(np.array([S_TOP + 1]))[0] == 0.0


@pytest.mark.parametrize(
    "hs",
    [(0, 1), (0, 5), (0, 9), (0, 3, 4), pytest.param((0, 1, 2), marks=pytest.mark.slow)],
)
def test_the_grid_matches_the_series_point_by_point(hs: tuple[int, ...]) -> None:
    """Every third grid point agrees with the high-precision series to 10^-13 relative."""
    grid = series_grid(hs, POINTS)
    for index in itertools.product(range(POINTS.size), repeat=len(hs)):
        if sum(index) % 3:
            continue
        exact = float(singular_series(hs, [POINTS[i] for i in index]))
        assert abs(grid[index] / exact - 1) < 1e-13


def test_pi_one_near_s_one_matches_exact_prime_sums() -> None:
    """Pi_1(s) on (1, 4/3], log singularity and all, within 10^-12 relative of the exact sum."""
    pi = near_one(1000)
    with mpmath.workdps(30):
        for s in [1 + 1e-12, 1 + 1e-6, 1.001, 1.05, 1.2, S_BOTTOM]:
            exact = float(prime_sum_tail(mpf(s), 1, 1000))
            assert abs(pi(np.array([s]))[0] / exact - 1) < 1e-12


def test_the_prime_sum_grid_takes_each_s_from_its_interpolant() -> None:
    """Below 4/3 from near_one, above from the Chebyshev fit; Pi_3 and s <= 1 refused there."""
    s = np.array([1.01, 1.5, 1.2, 3.0])
    got = prime_sum_grid(1, 1000, s)
    assert got[0] == near_one(1000)(np.array([1.01]))[0]
    assert got[1] == interpolant(1, 1000)(np.array([1.5]))[0]
    assert prime_sum_grid(3, 1000, np.array([2.0]))[0] == interpolant(3, 1000)(np.array([2.0]))[0]
    with pytest.raises(ValueError, match="Pi_3"):
        prime_sum_grid(3, 1000, s)
    with pytest.raises(ValueError, match="NearOne"):
        interpolant(1, 1000)(np.array([1.2]))
    with pytest.raises(ValueError, match=r"\(1, "):
        near_one(1000)(np.array([1.0]))


@pytest.mark.parametrize("hs", [(0, 1), (0, 2), (0, 1, 2)])
def test_the_grid_matches_the_series_up_to_one_half(hs: tuple[int, ...]) -> None:
    """Above 1/3, where Pi_1 is needed near s = 1, the grid agrees with the series to 10^-13."""
    points = np.array([0.0, 0.4, 0.49, 0.499])
    grid = series_grid(hs, points)
    for corner in [(1, 2, 3), (3, 3, 3), (3, 0, 3), (2, 1, 0)]:
        index = corner[: len(hs)]
        exact = float(singular_series(hs, [points[i] for i in index]))
        assert abs(grid[index] / exact - 1) < 1e-13


def test_the_grid_refuses_what_it_cannot_do() -> None:
    """H out of order, a node outside [0, 1/2), or P below a difference."""
    with pytest.raises(ValueError, match="increasing"):
        series_grid((1, 0), POINTS)
    with pytest.raises(ValueError, match=r"\[0, 1/2\)"):
        series_grid((0, 1), np.array([0.5]))
    with pytest.raises(ValueError, match="largest difference"):
        series_grid((0, 2000), POINTS)


def test_one_element_gives_i_of_b_with_either_endpoint() -> None:
    """For H = {0}, S = 1 and I_H is I_{0}, with rho_{1/2} as with rho."""
    value = integral_h((0,), [1e9], n=32, endpoint=HALF)[0]
    with mpmath.workdps(30):
        assert abs(value / float(integral_b(10**9, nodes(32, endpoint=HALF))) - 1) < 1e-13


@pytest.mark.parametrize(
    ("hs", "n"), [((0, 1), 24), pytest.param((0, 1, 2), 16, marks=pytest.mark.slow)]
)
def test_with_rho_one_half_more_nodes_change_nothing(hs: tuple[int, ...], n: int) -> None:
    """I_H with rho_{1/2}: n against 32 nodes a piece, to 10^-10 relative at 10^9 and 10^12."""
    few = integral_h(hs, [1e9, 1e12], n=n, endpoint=HALF)
    many = integral_h(hs, [1e9, 1e12], n=32, endpoint=HALF)
    for a, b in zip(few, many, strict=True):
        assert abs(a / b - 1) < 1e-10


def test_one_element_gives_i_of_b() -> None:
    """For H = {0}, S = 1 and I_H is I_{0}."""
    value = integral_h((0,), [1e9])[0]
    with mpmath.workdps(30):
        assert abs(value / float(integral_b(10**9)) - 1) < 1e-13


@pytest.mark.parametrize("hs", [(0, 1), (0, 9)])
def test_more_nodes_change_nothing(hs: tuple[int, ...]) -> None:
    """48 against 64 nodes a side: the ratio agrees to 10^-13, at 10^9 and 10^13."""
    a = predicted_ratio(hs, [1e9, 1e13])
    b = predicted_ratio(hs, [1e9, 1e13], n=64)
    assert all(abs(x / y - 1) < 1e-13 for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize(
    ("hs", "at_1e9", "at_1e12"),
    [
        ((0, 1), "1.00901", "1.00645"),
        ((0, 2), "1.04666", "1.03385"),
        ((0, 3), "0.98598", "0.98982"),
        ((0, 13), "1.00950", "1.00671"),
    ],
)
def test_the_papers_predicted_ratios(hs: tuple[int, ...], at_1e9: str, at_1e12: str) -> None:
    """I_H / (x S(H) (I_{0}(x)/x)^k) as the brief's table prints it.

    Pairs only: a triple takes a minute on the default grid.
    """
    r9, r12 = predicted_ratio(hs, [1e9, 1e12])
    assert f"{r9:.5f}" == at_1e9
    assert f"{r12:.5f}" == at_1e12


def test_the_papers_check_value_of_b_h_over_i_h() -> None:
    """B_{0,1}(x)/I_{0,1}(x) = 1.00104 and 1.00048 at 10^9 and 9 * 10^9 (FKR2017 Fig. 2 counts)."""
    i9, i99 = integral_h((0, 1), [1e9, 9e9])
    assert f"{25927011 / i9:.5f}" == "1.00104"
    assert f"{209327441 / i99:.5f}" == "1.00048"


@pytest.mark.slow
def test_e_from_the_formula_is_what_the_integral_shows() -> None:
    """E_{0,1} from the derivatives against a fit of the integral at log x = 40 .. 700.

    (ratio - 1 - D/L) L^2 = E + F/L + G/L^2 + J/L^3, fitted by least squares,
    gives E to about 10^-4; the brief's 0.4885 came from double-precision
    differences.
    """
    d, e = correction_terms((0, 1))
    logs = np.array([40, 60, 90, 135, 200, 300, 450, 700], dtype=float)
    ratios = np.array(predicted_ratio((0, 1), [float(np.exp(v)) for v in logs], n=96))
    y = (ratios - 1 - float(d) / logs) * logs**2
    fitted = np.linalg.lstsq(np.vstack([logs**-j for j in range(4)]).T, y, rcond=None)[0][0]
    assert abs(fitted - float(e)) < 3e-4


def test_the_old_cutoff_moves_the_ratio_in_the_seventh_digit() -> None:
    """Primes to 10^5 and no tail, as the old script did, change I_H by about 5 * 10^-7."""
    from sums_of_two_squares_numerics.integrals import _t_integral, nodes

    grid = nodes()
    u = np.array([float(a) for a in grid.u])
    w = np.array([float(b) for b in grid.weights]) * (1 - u)
    weights = w[:, None] * w[None, :] * _t_integral(u[:, None] + u[None, :], 1e9)
    exact = np.sum(weights * series_grid((0, 1), u))
    cut = np.sum(weights * series_grid((0, 1), u, cutoff=10**5, tail=False))
    assert 4e-7 < cut / exact - 1 < 7e-7


def test_a_two_adic_cap_drops_the_tail_of_the_geometric_sum() -> None:
    """For {0,3,4} the one open ball (h = 3 from depth 2) loses q^(cap - 1), q = 2^(u - 1)."""
    u = np.array([0.0, 0.3, 0.49])
    exact = series_grid((0, 3, 4), u)
    for cap in (5, 20):
        ratio = series_grid((0, 3, 4), u, two_adic_cap=cap) / exact
        want = 1 - np.power(2.0, (u - 1) * (cap - 1))
        assert np.allclose(ratio, want[None, :, None], rtol=1e-13, atol=0)
    assert np.allclose(series_grid((0, 1, 4), u, two_adic_cap=200), series_grid((0, 1, 4), u))
    assert np.all(series_grid((0, 1, 4), u, two_adic_cap=2) < series_grid((0, 1, 4), u))
