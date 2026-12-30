"""Tests for plots and the residuals they draw, from invented data."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from sums_of_two_squares_numerics.integrals import HALF, integral_h
from sums_of_two_squares_numerics.plots import (
    FIGURES,
    SECOND,
    SERIES,
    ratio_figure,
    residual_figure,
    save,
    sign_figure,
    zeros_figure,
)
from sums_of_two_squares_numerics.tables import (
    HALF_NODES,
    Residuals,
    checkpoints,
    endpoint,
    endpoint_share,
    excess_over_root_x,
    pair_families,
    pairs_root_x,
    pairs_squarefree,
    residuals,
    sign_exact,
    sign_test,
    sign_zeros,
    single_families,
    two_adic_cap,
)

ONE = Residuals((0, 1), (1000, 10000, 100000), (121, 1110, 9900), (121.0, 1100.0, 10000.0))


def test_normalised_residuals_are_in_units_of_the_poisson_scale() -> None:
    """(B - I)/sqrt(I): 0, 10/sqrt(1100), -1."""
    got = ONE.normalised()
    assert got[0] == 0
    assert got[1] == pytest.approx(10 / math.sqrt(1100))
    assert got[2] == -1


def test_one_panel_per_set_and_the_spare_panels_hidden() -> None:
    """Five sets fill two rows of four; the three spare panels are hidden; axes are shared."""
    figure = residual_figure([ONE] * 5)
    visible = [axes for axes in figure.axes if axes.get_visible()]
    assert len(figure.axes) == 8
    assert len(visible) == 5
    assert visible[0].get_title() == "$H = \\{0, 1\\}$"
    assert visible[0].get_xscale() == "log"
    assert visible[1].get_shared_y_axes().joined(visible[0], visible[1])


def test_nothing_to_draw_is_refused() -> None:
    """An empty list of sets is refused."""
    with pytest.raises(ValueError, match="no set"):
        residual_figure([])


def test_only_pdf_and_png_are_saved() -> None:
    """A .svg is refused before anything is written."""
    with pytest.raises(ValueError, match=r"\.pdf or \.png"):
        save(residual_figure([ONE]), Path("figure.svg"))


def test_checkpoints_start_at_10_to_the_3() -> None:
    """Only the run's x from 10^3 up, increasing; none there is refused."""
    counts = {(10, "0"): 1, (5000, "0"): 2, (1000, "0"): 3, (1000, "0 1"): 4}
    assert checkpoints(counts, (0,)) == [1000, 5000]
    with pytest.raises(ValueError, match=r"\{0 2\} at x >= 1000"):
        checkpoints(counts, (0, 2))


def test_the_residuals_table_from_counts_equal_to_the_integrals() -> None:
    """With B = round(I): residuals within 0.5/sqrt(I) of 0, ratios within 0.5/I of 1."""
    xs = [1000, 10**6]
    values = integral_h((0, 1), [float(x) for x in xs])
    counts = {(x, "0 1"): round(v) for x, v in zip(xs, values, strict=True)}
    table = residuals(counts, [(0, 1)])
    assert [row[:2] for row in table.rows] == [("{0 1}", "1e3"), ("{0 1}", "1e6")]
    for row, value in zip(table.rows, values, strict=True):
        assert abs(float(row[5])) <= 0.5 / math.sqrt(value) + 1e-4
        assert abs(float(row[4]) - 1) <= 0.5 / value + 1e-8


def test_relative_excess_is_count_over_integral_less_one() -> None:
    """B/I - 1: 0, 10/1100, -0.01."""
    got = ONE.relative()
    assert got[0] == 0
    assert got[1] == pytest.approx(10 / 1100)
    assert got[2] == pytest.approx(-0.01)


def test_the_ratio_figure_is_log_log_when_every_value_is_positive() -> None:
    """All positive: both axes logarithmic; one value not positive: y symmetric-log, 0 marked."""
    positive = Residuals((0,), (1000, 10000), (130, 1110), (121.0, 1100.0))
    panel = ratio_figure([positive]).axes[0]
    assert (panel.get_xscale(), panel.get_yscale()) == ("log", "log")
    assert not panel.lines[:-1]
    panel = ratio_figure([ONE]).axes[0]
    assert panel.get_yscale() == "symlog"
    assert len(panel.lines) == 2
    assert set(FIGURES) == {
        "residuals",
        "ratios",
        "residuals-endpoint",
        "ratios-endpoint",
        "sign",
        "zeros",
    }


def test_rho_one_half_is_drawn_beside_rho_one_third() -> None:
    """Two lines a panel and a legend; a ratio below 0 makes the y axis symmetric-log."""
    positive = Residuals((0,), (1000, 10000), (130, 1110), (121.0, 1100.0))
    half = Residuals((0,), (1000, 10000), (130, 1110), (128.0, 1112.0), endpoint=HALF)
    figure = ratio_figure([positive], [half])
    panel = figure.axes[0]
    assert panel.get_yscale() == "symlog"
    colours = {line.get_color() for line in panel.lines}
    assert {SERIES, SECOND} <= colours
    assert [t.get_text() for t in figure.legends[0].get_texts()] == [
        "$\\rho = \\rho_{1/3}$",
        "$\\rho = \\rho_{1/2}$",
    ]
    assert len(residual_figure([positive], [half]).axes[0].lines) == 3
    with pytest.raises(ValueError, match="same sets"):
        ratio_figure([positive], [Residuals((0, 1), (1000,), (1,), (1.0,))])


def test_the_endpoint_tables_from_counts_equal_to_the_rho_one_half_integrals() -> None:
    """With B = round(I_H[rho_{1/2}]): its residual within 0.5/sqrt(I) of 0, and the share 1."""
    xs = [1000, 10**6]
    half = integral_h((0, 1), [float(x) for x in xs], n=HALF_NODES, endpoint=HALF)
    counts = {(x, "0 1"): round(v) for x, v in zip(xs, half, strict=True)}
    table = endpoint(counts, [(0, 1)])
    assert [row[:2] for row in table.rows] == [("{0 1}", "1e3"), ("{0 1}", "1e6")]
    for row, value in zip(table.rows, half, strict=True):
        assert abs(float(row[8])) <= 0.5 / math.sqrt(value) + 1e-4
        assert float(row[7]) > 0
    share = endpoint_share(counts, [(0, 1)], xs)
    for row, value in zip(share.rows, half, strict=True):
        excess = float(row[3])
        assert abs(float(row[5]) - 1) <= (0.5 + 0.1) / excess + 1e-4
        assert abs(float(row[6])) <= 0.5 / math.sqrt(value) + 1e-4


def test_the_cap_and_root_x_tables_from_invented_counts() -> None:
    """Rows per set and x; cap columns below the exact I_H; B - I over sqrt(x) as written."""
    xs = [10**6, 10**7]
    counts = {(x, "0 1"): 1000 * i + 500 for i, x in enumerate(xs)}
    table = two_adic_cap(counts, [(0, 1)], xs)
    assert [row[:2] for row in table.rows] == [("{0 1}", "1e6"), ("{0 1}", "1e7")]
    for row in table.rows:
        assert float(row[5]) < float(row[7]) < 0
    root = excess_over_root_x(counts, [(0, 1)])
    half = integral_h((0, 1), [1e6], n=HALF_NODES, endpoint=HALF)[0]
    assert float(root.rows[0][4]) == pytest.approx((500 - half) / 1000, abs=1e-5)


def test_the_pairs_root_x_table_from_invented_counts() -> None:
    """{0} first, then each pair; h in B and h = m^2 or 2m^2 marked; excess over sqrt(x)."""
    x = 10**6
    counts = {(x, "0"): 200000, (x, "0 1"): 30000, (x, "0 3"): 15000, (x, "0 8"): 9000}
    table = pairs_root_x(counts, [(0, 1), (0, 3), (0, 8)], [x])
    assert [row[:4] for row in table.rows] == [
        ("{0}", "", "", ""),
        ("{0 1}", "1", "yes", "yes"),
        ("{0 3}", "3", "no", "no"),
        ("{0 8}", "8", "yes", "yes"),
    ]
    half = integral_h((0, 3), [1e6], n=HALF_NODES, endpoint=HALF)[0]
    row = table.rows[2]
    assert float(row[7]) == pytest.approx((15000 - half) / 1000, abs=1e-5)
    assert float(row[8]) == pytest.approx(float(row[7]) * math.sqrt(3), abs=1e-4)
    assert float(row[9]) == pytest.approx(math.sqrt(half / x), abs=1e-5)
    assert table.rows[0][8] == ""
    with pytest.raises(ValueError, match="pairs"):
        pairs_root_x(counts, [(0, 1, 2)], [x])


def test_every_n_equal_to_c_a_squared_is_a_pair_when_h_is_in_b() -> None:
    """For h in B, h = c m^2: n = c a^2 and n + h are in B for every a (checked to a = 300)."""
    from sums_of_two_squares_numerics.arith import squarefree_part
    from sums_of_two_squares_numerics.reference import is_in_b

    for h in [h for h in range(1, 101) if is_in_b(h)]:
        c = squarefree_part(h)
        assert all(is_in_b(c * a * a) and is_in_b(c * a * a + h) for a in range(1, 301))


def test_the_squarefree_and_family_tables_from_invented_counts() -> None:
    """c(h) and the products for h in B only; the family is isqrt(x // c); h not in B refused."""
    x = 10**6
    counts = {(x, "0 3"): 15000, (x, "0 8"): 9000}
    table = pairs_squarefree(counts, [(0, 3), (0, 8)], [x])
    three, eight = table.rows
    assert three[:3] == ("3", "3", "no")
    assert three[5] == ""
    assert eight[:3] == ("8", "2", "yes")
    assert float(eight[5]) == pytest.approx(float(eight[4]) * math.sqrt(2), abs=1e-4)
    families = pair_families(counts, [(0, 8)], [x])
    row = families.rows[0]
    assert row[:4] == ("8", "2", "1e6", str(math.isqrt(x // 2)))
    assert float(row[5]) == pytest.approx(int(row[3]) - float(row[4]), abs=0.1)
    with pytest.raises(ValueError, match="not in B"):
        pair_families(counts, [(0, 3)], [x])


def test_the_single_families_table_splits_b_minus_i_exactly() -> None:
    """Family excess + rest excess = whole excess; the family is isqrt(x // c); only {0}."""
    x = 10**6
    counts = {(x, "0"): 200000}
    table = single_families(counts, [(0,)], [x])
    assert [row[0] for row in table.rows] == ["1", "2", "9", "49"]
    for row in table.rows:
        assert int(row[2]) == math.isqrt(x // int(row[0]))
        assert float(row[4]) + float(row[5]) == pytest.approx(float(row[6]), abs=2e-5)
        assert float(row[7]) + float(row[8]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="only"):
        single_families(counts, [(0, 1)], [x])


def test_the_sign_tables_from_invented_counts() -> None:
    """sign-test by decade from 10^2; sign-exact refuses a run its sieve disagrees with."""
    counts = {(100, "0"): 43, (1000, "0"): 330, (5000, "0"): 1500, (10000, "0"): 2749}
    table = sign_test(counts, [(0,)])
    assert [row[:3] for row in table.rows] == [("1e2", "1", "0"), ("1e3", "3", "0")]
    with pytest.raises(ValueError, match="only"):
        sign_test(counts, [(0, 1)])
    with pytest.raises(ValueError, match="disagrees"):
        sign_exact({(100, "0"): 44}, [(0,)])


def test_the_sign_figure_draws_r_and_kappa() -> None:
    """One panel: R and the line kappa; anything but {0} with rho_{1/2} refused."""
    half = Residuals((0,), (1000, 10000), (330, 2749), (322.25, 2729.06), endpoint=HALF)
    panel = sign_figure([], [half]).axes[0]
    assert panel.get_xscale() == "log"
    assert len(panel.lines) == 2
    with pytest.raises(ValueError, match="sign figure"):
        sign_figure([], None)


def test_the_zeros_table_and_figure_from_invented_counts() -> None:
    """sign-zeros by decade; the zeros figure draws one series and the line 0."""
    counts = {(100, "0"): 43, (1000, "0"): 330, (5000, "0"): 1500, (10000, "0"): 2749}
    table = sign_zeros(counts, [(0,)])
    assert [row[:2] for row in table.rows] == [("1e2", "1"), ("1e3", "3")]
    assert 0 <= float(table.rows[1][10]) <= 1
    half = Residuals((0,), (1000, 10000), (330, 2749), (322.25, 2729.06), endpoint=HALF)
    panel = zeros_figure([], [half]).axes[0]
    assert len(panel.lines) == 2
    with pytest.raises(ValueError, match="zeros figure"):
        zeros_figure([], None)
    with pytest.raises(ValueError, match="only"):
        sign_zeros(counts, [(0, 1)])
