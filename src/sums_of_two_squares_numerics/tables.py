"""Tables for the paper, each made from a finished run's stored counts.

A table is rows of strings with a header, written as CSV and as a LaTeX
tabular. Every number in it comes from the run's counts.csv and from the
integrals and series of this package; nothing is fitted.

main-terms: B_H(x) against the frozen main term S(H) int_2^x rho^k and the
refined one I_H(x), for the sets and x of the paper's numerical section.

refined: the paper's table of the refined conjecture against the data,
with the expansion to first and second order in 1/log x, the integral,
the observed ratio and B_H/I_H.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mpmath import mp

from sums_of_two_squares_numerics.integrals import integral_b, integral_h, integral_rho_power
from sums_of_two_squares_numerics.runs import set_name
from sums_of_two_squares_numerics.series import correction_terms, singular_series

Counts = dict[tuple[int, str], int]

MAIN_TERM_SETS: tuple[tuple[int, ...], ...] = (
    (0,),
    (0, 1),
    (0, 2),
    (0, 5),
    (0, 13),
    (0, 1, 2),
    (0, 1, 4),
    (0, 3, 4),
)
REFINED_SETS: tuple[tuple[int, ...], ...] = ((0, 1), (0, 1, 2))
PAPER_XS: tuple[int, ...] = (10**9, 10**10, 10**11, 10**12)
DIGITS = 6


def read_counts(path: Path) -> Counts:
    """Read a run's counts.csv.

    Args:
        path: The file.

    Returns:
        B_H(x) by (x, the set's name as the file writes it).

    Raises:
        ValueError: If the header is not x, set, count.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.reader(line for line in handle if not line.startswith("#"))
        header = next(rows)
        if header != ["x", "set", "count"]:
            raise ValueError(f"{path}: expected the header x,set,count, got {header}")
        return {(int(x), name): int(count) for x, name, count in rows}


def count_of(counts: Counts, h_set: Sequence[int], x: int) -> int:
    """Return B_H(x) from the counts.

    Args:
        counts: As read_counts returns.
        h_set: The set H.
        x: A checkpoint of the run.

    Returns:
        The count.

    Raises:
        ValueError: If the run has no count of H at x.
    """
    key = (x, set_name(h_set))
    if key not in counts:
        raise ValueError(f"the run has no count of {{{set_name(h_set)}}} at x = {x}")
    return counts[key]


@dataclass(frozen=True)
class Table:
    """A table: its title, its column names and its rows, all as text.

    Attributes:
        title: One line saying what the table is.
        header: The column names.
        rows: The rows, each a value per column.
        notes: Lines saying how the numbers were made, for both files.
    """

    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    notes: tuple[str, ...]

    def csv_text(self) -> str:
        """Return the table as CSV, its title and notes as # comments.

        Returns:
            The text, with LF line ends.
        """
        lines = [f"# {self.title}", *(f"# {note}" for note in self.notes), ",".join(self.header)]
        lines += [",".join(row) for row in self.rows]
        return "\n".join(lines) + "\n"

    def latex_text(self, columns: Sequence[str] | None = None) -> str:
        """Return the table as a LaTeX tabular (booktabs), the notes as % comments.

        Args:
            columns: The column headings in LaTeX, one per column; the
                header if None.

        Returns:
            The text, with LF line ends.

        Raises:
            ValueError: If the headings are not one per column.
        """
        heads = list(columns) if columns is not None else list(self.header)
        if len(heads) != len(self.header):
            raise ValueError(f"need {len(self.header)} headings, got {len(heads)}")
        lines = [f"% {self.title}", *(f"% {note}" for note in self.notes)]
        lines += [
            "\\begin{tabular}{l" + "r" * (len(heads) - 1) + "}",
            "\\toprule",
            " & ".join(heads) + " \\\\",
            "\\midrule",
        ]
        lines += [" & ".join(_latex_cell(cell) for cell in row) + " \\\\" for row in self.rows]
        lines += ["\\bottomrule", "\\end{tabular}"]
        return "\n".join(lines) + "\n"


def _latex_cell(cell: str) -> str:
    r"""Return a CSV cell as LaTeX: a set as $\{0, 1\}$, 9e9 as $9 \cdot 10^{9}$.

    Args:
        cell: The cell as the CSV holds it.

    Returns:
        The cell in LaTeX.
    """
    if cell.startswith("{"):
        return "$\\{" + ", ".join(cell.strip("{}").split()) + "\\}$"
    if len(cell) > 2 and cell[0].isdigit() and cell[1] == "e":
        power = f"10^{{{int(cell[2:])}}}"
        return f"${power}$" if cell[0] == "1" else f"${cell[0]} \\cdot {power}$"
    return cell


def power_of_ten(x: int) -> str:
    """Return x = j * 10^m, j from 1 to 9, as je<m>: the run's checkpoints.

    Args:
        x: A number j * 10^m.

    Returns:
        The text, e.g. 1e9 or 9e9.

    Raises:
        ValueError: If x is not of that form.
    """
    text = str(x)
    if x < 1 or text[1:].strip("0"):
        raise ValueError(f"x must be j * 10^m with j from 1 to 9, got {x}")
    return f"{text[0]}e{len(text) - 1}"


def main_terms(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = MAIN_TERM_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return B_H(x) over the frozen main term and over I_H(x).

    The frozen main term is S(H) int_2^x rho(t)^k dt; the refined one is
    I_H(x). For H = {0} both are I_{0}(x). The integrals are good to about
    10^-13 (48 nodes against 64), far below the 6 decimals printed.

    Args:
        counts: As read_counts returns.
        sets: The sets H.
        xs: The x, checkpoints of the run (j * 10^m).

    Returns:
        One row per H and x: H, x, B_H(x), the two main terms and the two
        ratios.

    Raises ValueError, from ``count_of`` or ``power_of_ten``, if the run
    lacks a count or an x is not a checkpoint j * 10^m.
    """
    rows = []
    for h_set in sets:
        k = len(h_set)
        s = float(singular_series(list(h_set)))
        frozen = [s * value for value in integral_rho_power(k, [float(x) for x in xs])]
        refined = integral_h(h_set, [float(x) for x in xs])
        for x, f, r in zip(xs, frozen, refined, strict=True):
            b = count_of(counts, h_set, x)
            rows.append(
                (
                    "{" + set_name(h_set) + "}",
                    power_of_ten(x),
                    str(b),
                    f"{f:.1f}",
                    f"{r:.1f}",
                    f"{b / f:.{DIGITS}f}",
                    f"{b / r:.{DIGITS}f}",
                )
            )
    return Table(
        title="B_H(x) against the frozen main term S(H) int_2^x rho^k and the refined I_H(x)",
        header=("set", "x", "count", "frozen", "integral", "count/frozen", "count/integral"),
        rows=tuple(rows),
        notes=(
            "count: B_H(x) = #{1 <= n <= x : n + H in B}, 0 in B, from the run's counts.csv",
            "frozen: S(H) int_2^x rho(t)^k dt; integral: I_H(x); both to about 1e-13 relative",
            "S(H) to 12 digits or more; nothing fitted",
        ),
    )


MAIN_TERMS_LATEX = (
    "$H$",
    "$x$",
    "$B_H(x)$",
    "$\\mathfrak{S}(H)\\int_2^x \\rho^k$",
    "$I_H(x)$",
    "$B_H/\\mathfrak{S}\\!\\int\\!\\rho^k$",
    "$B_H/I_H$",
)


def refined(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = REFINED_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return the paper's table of the refined conjecture against the data.

    With L = log x and k = |H|, the columns are: the expansion to first
    order, 1 + D_H/L, and to second, 1 + D_H/L + E_H/L^2 (D_H and E_H from
    the exact derivatives of log S(H; u), not differences); the integral,
    I_H(x) / (x S(H) (I_{0}(x)/x)^k); the observed ratio, B_H(x) / (x S(H)
    (B(x)/x)^k); and B_H(x)/I_H(x). As the paper's caption says, the
    predicted ratio divides by the model's I_{0}(x), the observed one by
    the exact B(x).

    Args:
        counts: As read_counts returns; must hold B(x), the set {0}.
        sets: The sets H, each of two or more elements.
        xs: The x, checkpoints of the run (j * 10^m).

    Returns:
        One row per H and x.

    Raises ValueError, from ``count_of`` or ``power_of_ten``, if the run
    lacks a count or an x is not a checkpoint j * 10^m.
    """
    rows = []
    for h_set in sets:
        k = len(h_set)
        s = float(singular_series(list(h_set)))
        d, e = (float(value) for value in correction_terms(h_set))
        values = integral_h(h_set, [float(x) for x in xs])
        for x, i_h in zip(xs, values, strict=True):
            log_x = math.log(x)
            with mp.workdps(30):
                model = float(integral_b(x))
            b = count_of(counts, (0,), x)
            b_h = count_of(counts, h_set, x)
            cells = (
                1 + d / log_x,
                1 + d / log_x + e / log_x**2,
                i_h / (x * s * (model / x) ** k),
                b_h / (x * s * (b / x) ** k),
                b_h / i_h,
            )
            rows.append(
                ("{" + set_name(h_set) + "}", power_of_ten(x), *(f"{c:.{DIGITS}f}" for c in cells))
            )
    return Table(
        title="The refined conjecture against the data: B_H / (x S(H) d(x)^k), predicted, seen",
        header=(
            "set",
            "x",
            "first order",
            "second order",
            "integral",
            "observed",
            "count/integral",
        ),
        rows=tuple(rows),
        notes=(
            "first order: 1 + D_H/log x; second order: 1 + D_H/log x + E_H/(log x)^2; D, E exact",
            "integral: I_H(x)/(x S(H) (I_0(x)/x)^k); observed: B_H(x)/(x S(H) (B(x)/x)^k)",
            "count/integral: B_H(x)/I_H(x); integrals to about 1e-13 relative; nothing fitted",
            "counts: n from 1 to x, 0 in B, from the run's counts.csv",
        ),
    )


REFINED_LATEX = (
    "$H$",
    "$x$",
    "$1 + D_H/L$",
    "$1 + D_H/L + E_H/L^2$",
    "integral",
    "observed",
    "$B_H/I_H$",
)

TABLES = {"main-terms": (main_terms, MAIN_TERMS_LATEX), "refined": (refined, REFINED_LATEX)}
DEFAULT_SETS = {"main-terms": MAIN_TERM_SETS, "refined": REFINED_SETS}
