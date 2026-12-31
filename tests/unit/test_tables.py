"""Tests for tables: the paper's tables, from invented counts."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from sums_of_two_squares_numerics.integrals import integral_b, integral_h, integral_rho_power
from sums_of_two_squares_numerics.series import correction_terms, singular_series
from sums_of_two_squares_numerics.tables import (
    MAIN_TERMS_LATEX,
    Table,
    _latex_cell,
    count_of,
    main_terms,
    power_of_ten,
    refined,
)

SMALL = Table(
    title="a title",
    header=("set", "x", "value"),
    rows=(("{0 1}", "1e9", "1.5"),),
    notes=("a note",),
)


def test_csv_puts_title_and_notes_in_comments() -> None:
    """The CSV has the title and notes as # lines, then the header and the rows."""
    assert SMALL.csv_text() == "# a title\n# a note\nset,x,value\n{0 1},1e9,1.5\n"


def test_latex_writes_sets_and_powers_of_ten_in_math() -> None:
    r"""A set becomes $\{0, 1\}$ and 1e9 becomes $10^{9}$, inside a booktabs tabular."""
    text = SMALL.latex_text(["$H$", "$x$", "v"])
    assert "\\begin{tabular}{lrr}" in text
    assert "$H$ & $x$ & v \\\\" in text
    assert "$\\{0, 1\\}$ & $10^{9}$ & 1.5 \\\\" in text
    assert text.startswith("% a title\n% a note\n")


def test_latex_needs_one_heading_per_column() -> None:
    """Two headings for three columns are refused."""
    with pytest.raises(ValueError, match="need 3 headings"):
        SMALL.latex_text(["a", "b"])


@pytest.mark.parametrize(
    ("cell", "latex"),
    [("{0}", "$\\{0\\}$"), ("1e12", "$10^{12}$"), ("9e9", "$9 \\cdot 10^{9}$"), ("0.5", "0.5")],
)
def test_latex_cells(cell: str, latex: str) -> None:
    """Sets, powers of ten and plain numbers."""
    assert _latex_cell(cell) == latex


def test_power_of_ten() -> None:
    """10^9 is 1e9 and 9 * 10^9 is 9e9; 25 * 10^8 and 0 are refused."""
    assert power_of_ten(10**9) == "1e9"
    assert power_of_ten(9 * 10**9) == "9e9"
    for x in (25 * 10**8, 0):
        with pytest.raises(ValueError, match="j from 1 to 9"):
            power_of_ten(x)


def test_a_missing_count_is_named() -> None:
    """A set or x the run lacks is refused, with both named."""
    with pytest.raises(ValueError, match=r"\{0 1\} at x = 1000"):
        count_of({(100, "0 1"): 5}, (0, 1), 1000)


@pytest.mark.parametrize(
    "sets", [[(0,), (0, 1)], pytest.param([(0, 1, 2)], marks=pytest.mark.slow)]
)
def test_main_terms_from_counts_equal_to_the_integrals(sets: list[tuple[int, ...]]) -> None:
    """Counts set to round(I_H) give ratios 1 to I_H; for {0} the frozen term is I_{0} too."""
    xs = [10**6, 10**9]
    counts = {}
    for h_set in sets:
        for x, value in zip(xs, integral_h(h_set, [float(x) for x in xs]), strict=True):
            counts[(x, " ".join(map(str, h_set)))] = round(value)
    table = main_terms(counts, sets, xs)
    rows = 2 * len(sets)
    assert len(table.rows) == rows
    assert (
        len(table.latex_text(MAIN_TERMS_LATEX).splitlines()) == 1 + len(table.notes) + 4 + rows + 2
    )
    by_key = {(row[0], row[1]): row for row in table.rows}
    for row in table.rows:
        assert abs(float(row[6]) - 1) <= 0.5 / int(row[2]) + 5e-7
    if (0,) in sets:
        zero = by_key[("{0}", "1e9")]
        assert zero[3] == zero[4] == f"{float(integral_b(10**9)):.1f}"
    h_set = sets[-1]
    name = " ".join(map(str, h_set))
    last = by_key[("{" + name + "}", "1e9")]
    frozen = float(singular_series(list(h_set))) * integral_rho_power(len(h_set), [1e9])[0]
    assert last[3] == f"{frozen:.1f}"
    assert last[5] == f"{counts[(10**9, name)] / frozen:.6f}"


def test_refined_from_counts_equal_to_the_integrals() -> None:
    """With B = round(I_0) and B_H = round(I_H), observed is the integral column and B_H/I_H is 1.

    The expansion columns are 1 + D/L and 1 + D/L + E/L^2 from the exact D
    and E; the second order lies nearer the integral than the first.
    """
    xs = [10**6, 9 * 10**9]
    counts = {}
    for x in xs:
        counts[(x, "0")] = round(float(integral_b(x)))
        counts[(x, "0 1")] = round(integral_h((0, 1), [float(x)])[0])
    table = refined(counts, [(0, 1)], xs)
    d, e = (float(v) for v in correction_terms((0, 1)))
    for row, x in zip(table.rows, xs, strict=True):
        assert row[:2] == ("{0 1}", power_of_ten(x))
        first, second, integral, observed, ratio = (float(c) for c in row[2:])
        log_x = math.log(x)
        assert first == pytest.approx(1 + d / log_x, abs=6e-7)
        assert second == pytest.approx(1 + d / log_x + e / log_x**2, abs=6e-7)
        assert observed == pytest.approx(integral, abs=1e-5)
        assert ratio == pytest.approx(1, abs=1e-5)
        assert abs(second - integral) < abs(first - integral)
    with pytest.raises(ValueError, match=r"\{0\} at x = 1000000"):
        refined({}, [(0, 1)], [10**6])


def test_refined_half_moves_only_the_integral_columns() -> None:
    """rho_{1/2}: columns 1, 2, 4 as with rho_{1/3}; counts at its integrals give ratio 1."""
    from sums_of_two_squares_numerics.integrals import HALF
    from sums_of_two_squares_numerics.tables import HALF_NODES, refined_excess, refined_half

    xs = [10**6, 9 * 10**9]
    counts = {}
    for x in xs:
        counts[(x, "0")] = round(integral_h((0,), [float(x)], n=HALF_NODES, endpoint=HALF)[0])
        counts[(x, "0 1")] = round(integral_h((0, 1), [float(x)], n=HALF_NODES, endpoint=HALF)[0])
    half = refined_half(counts, [(0, 1)], xs)
    third = refined(counts, [(0, 1)], xs)
    for a, b in zip(half.rows, third.rows, strict=True):
        assert (a[2], a[3], a[5]) == (b[2], b[3], b[5])
        assert a[4] != b[4]
        assert float(a[6]) == pytest.approx(1, abs=1e-5)
        assert float(b[6]) > 1
    excess = refined_excess(counts, [(0, 1)], xs)
    assert [row[0] for row in excess.rows] == ["{0}", "{0}", "{0 1}", "{0 1}"]
    assert all(abs(float(row[4])) < 1e-3 < float(row[3]) for row in excess.rows)


def test_a_pair_point_follows_the_expansion() -> None:
    """With invented S, D, E, I and B, each column is the formula the module states."""
    from sums_of_two_squares_numerics.tables import _pair_point, _SetData

    one = _SetData(series=2.0, d=0.5, e=1.0, integrals=(100.0,), counts=(400,))
    pair = _SetData(series=3.0, d=0.2, e=1.5, integrals=(160.0,), counts=(625,))
    x = 10**6
    log_x = math.log(x)
    first = _pair_point(one, pair, 0, x, 1)
    dd, de = -0.3, 0.5
    assert first.observed == pytest.approx((625 / 400 / 1.5 - 1) * log_x)
    assert first.first == pytest.approx(dd)
    assert first.second == pytest.approx(dd + (de - 0.5 * dd) / log_x)
    assert first.integral == pytest.approx((160 / 100 / 1.5 - 1) * log_x)
    assert first.noise == pytest.approx(log_x * math.sqrt(1 / 625 + 1 / 400))
    second = _pair_point(one, pair, 0, x, 2)
    assert second.second == pytest.approx(dd * log_x + de - 0.5 * dd)
    assert second.observed == pytest.approx(first.observed * log_x)


def _counts_from_integrals(
    sets: Sequence[tuple[int, ...]], xs: Sequence[int]
) -> dict[tuple[int, str], int]:
    """Invent counts: B_H(x) = round(I_H(x))."""
    counts = {}
    for h_set in sets:
        for x, value in zip(xs, integral_h(h_set, [float(x) for x in xs]), strict=True):
            counts[(x, " ".join(map(str, h_set)))] = round(value)
    return counts


def test_pair_tables_from_counts_equal_to_the_integrals() -> None:
    """With B = round(I), observed is the integral column within rounding, in all three tables."""
    from sums_of_two_squares_numerics.tables import pairs, pairs_summary, split_pairs

    xs = [10**8, 10**9]
    sets = [(0, 1), (0, 5), (0, 6)]
    counts = _counts_from_integrals(sets, xs)
    table = pairs(counts, sets, xs)
    assert [row[:2] for row in table.rows[:2]] == [("1", "1e8"), ("1", "1e9")]
    for row in table.rows:
        observed, integral = float(row[5]), float(row[8])
        assert abs(observed - integral) < 1e-4
    six = [row for row in table.rows if row[0] == "6"][-1]
    assert abs(float(six[7]) - float(six[8])) < abs(float(six[6]) - float(six[8]))
    summary = pairs_summary(counts, sets, xs)
    assert [row[0] for row in summary.rows] == ["1e8", "1e9"]
    assert all(row[9] == "6" for row in summary.rows)
    assert float(summary.rows[-1][7]) < 1e-4
    split = split_pairs(counts, [(0, 5)], xs)
    for row in split.rows:
        assert float(row[2]) == 0
        assert float(row[3]) == 0
        assert abs(float(row[4]) - float(row[6])) < 2e-3
    assert any("largest |observed|" in note for note in split.notes)


@pytest.mark.parametrize("bad", [[(0, 1, 2)], [(1, 2)], [(0, 0)]])
def test_pair_tables_take_only_pairs_from_zero(bad: list[tuple[int, ...]]) -> None:
    """A triple, a pair not from 0, and {0, 0} are refused."""
    from sums_of_two_squares_numerics.tables import pairs

    with pytest.raises(ValueError, match="pairs"):
        pairs({}, bad, [10**6])


@pytest.mark.slow
def test_reflection_from_counts_equal_to_the_integrals() -> None:
    """With B = round(I), the observed ratio is I_1/I_2 and S's ratio 3/2; 3 sets are refused."""
    from sums_of_two_squares_numerics.tables import reflection

    xs = [10**8, 10**9]
    sets = [(0, 1, 4), (0, 3, 4)]
    table = reflection(_counts_from_integrals(sets, xs), sets, xs)
    for row in table.rows:
        assert row[2] == "1.500000"
        assert abs(float(row[1]) - float(row[5])) < 2e-5
    assert table.notes[0].startswith("S ratio 1.500000000000")
    with pytest.raises(ValueError, match="two sets"):
        reflection({}, [*sets, (0, 1, 2)], xs)


def test_the_pair_tables_with_rho_half_and_the_paper_pairs() -> None:
    """Counts at the rho_{1/2} integrals: pairs-paper's miss is 0; pairs-half moves one column."""
    from sums_of_two_squares_numerics.integrals import HALF
    from sums_of_two_squares_numerics.runs import set_name
    from sums_of_two_squares_numerics.tables import HALF_NODES, TABLES, pairs, pairs_paper

    xs = [10**6, 10**9]
    counts = {}
    for h_set in ((0, 1), (0, 2)):
        values = integral_h(h_set, [float(x) for x in xs], n=HALF_NODES, endpoint=HALF)
        for x, value in zip(xs, values, strict=True):
            counts[(x, set_name(h_set))] = round(value)
    table = pairs_paper(counts, [(0, 2)], xs)
    assert [row[:2] for row in table.rows] == [("2", "1e6"), ("2", "1e9")]
    assert all(abs(float(row[6])) < 0.05 for row in table.rows)
    d_two, d_one = (float(correction_terms(h)[0]) for h in ((0, 2), (0, 1)))
    assert table.rows[0][2] == f"{d_two - d_one:.4f}"
    half = TABLES["pairs-half"][0](counts, [(0, 2)], xs)
    third = pairs(counts, [(0, 2)], xs)
    for a, b in zip(half.rows, third.rows, strict=True):
        assert a[:8] == b[:8]
        assert a[8] != b[8]
    assert half.notes[-1] == "integrals with rho_{1/2}"
