"""Tests for tables: the paper's tables, from invented counts."""

from __future__ import annotations

import pytest

from sums_of_two_squares_numerics.integrals import integral_b, integral_h, integral_rho_power
from sums_of_two_squares_numerics.series import singular_series
from sums_of_two_squares_numerics.tables import (
    MAIN_TERMS_LATEX,
    Table,
    _latex_cell,
    count_of,
    main_terms,
    power_of_ten,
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
    ("cell", "latex"), [("{0}", "$\\{0\\}$"), ("1e12", "$10^{12}$"), ("0.5", "0.5")]
)
def test_latex_cells(cell: str, latex: str) -> None:
    """Sets, powers of ten and plain numbers."""
    assert _latex_cell(cell) == latex


def test_power_of_ten() -> None:
    """10^9 is 1e9; 2 * 10^9 is refused."""
    assert power_of_ten(10**9) == "1e9"
    with pytest.raises(ValueError, match="power of ten"):
        power_of_ten(2 * 10**9)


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
