"""Tables for the paper, each made from a finished run's stored counts.

A table is rows of strings with a header, written as CSV and as a LaTeX
tabular. Every number in it comes from the run's counts.csv and from the
integrals and series of this package; nothing is fitted.

main-terms: B_H(x) against the frozen main term S(H) int_2^x rho^k and the
refined one I_H(x), for the sets and x of the paper's numerical section.

refined: the paper's table of the refined conjecture against the data,
with the expansion to first and second order in 1/log x, the integral,
the observed ratio and B_H/I_H.

residuals: B_H(x)/I_H(x) and (B_H(x) - I_H(x))/sqrt(I_H(x)) at every
checkpoint from 10^3 up, the numbers the residual plots draw.

endpoint, endpoint-share: the same with rho_{1/2} (the u integral over
[0, 1/2]^k, the paper's remark on the endpoint 1/3) beside rho_{1/3}; and
at the paper's x, (I_H[rho_{1/2}] - I_H[rho_{1/3}]) / (B_H - I_H[rho_{1/3}]),
the share of the excess over the integral that the endpoint accounts for.

two-adic-cap: I_H with rho_{1/2} when the 2-adic valuations in S(H; u)
are capped at 20 and 30, against the exact I_H (no cap). excess-root-x:
(B_H - I_H)/sqrt(x) at every checkpoint from 10^6. pairs-root-x: the
same with rho_{1/2} for {0} and the pairs {0, h}, h <= 100, at the paper's
x, and times sqrt(h), with whether h is in B. pairs-squarefree: the same
times sqrt(c(h)), c(h) the squarefree part of h. pair-families: for h in
B, the n = c a^2 <= x (all in B_H) against the model's count of them.
single-families: the same for k = 1, c = 1, 2, 9, 49, with the rest of B.
sign-test: R(x) = (B - I_{0}) (log x)^(3/4)/sqrt(x) on a run's grid, by
decade, and the signs of B - I_{0}; sign-exact: B(m) - I_{0}(m+1) at
every integer m to 10^8, which decides every real x there. sign-zeros:
Z = B - I_{0} - M(2) - J(x), J the paper repo's left-cut term.

pairs, pairs-summary, split-pairs, reflection: the second-order
constants against ratios of counts. With R_h = B_{0,h}/B_{0,1} and
sigma(h) = S({0,h})/S({0,1}), the model gives

    (R_h/sigma(h) - 1) L = dD + (dE - D_{0,1} dD)/L + O(1/L^2),

dD = D_{0,h} - D_{0,1}, dE = E_{0,h} - E_{0,1}, L = log x: from the
quotient of 1 + D/L + E/L^2 for the two sets. Where dD = 0 the second
term is the first, so (R_h/sigma(h) - 1) L^2 is compared with dE. Each
is also compared with the same quantity from the integrals, which keep
every order. Noise is the Poisson scale with the two counts taken as
independent.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from mpmath import mp

from sums_of_two_squares_numerics import signs
from sums_of_two_squares_numerics.arith import squarefree_part
from sums_of_two_squares_numerics.crosscheck import indicator
from sums_of_two_squares_numerics.integrals import (
    DEFAULT_NODES,
    HALF,
    THIRD,
    family_expectation,
    integral_b,
    integral_h,
    integral_rho_power,
)
from sums_of_two_squares_numerics.reference import is_in_b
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
    endpoint: Fraction = THIRD,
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
        endpoint: The top of the u integral in rho: 1/3 (the paper's rho)
            or 1/2; both I_H and I_{0} use it. Columns 1, 2 and 4 do not
            depend on it.

    Returns:
        One row per H and x.

    Raises ValueError, from ``count_of`` or ``power_of_ten``, if the run
    lacks a count or an x is not a checkpoint j * 10^m.
    """
    half = endpoint == HALF
    floats = [float(x) for x in xs]
    models = (
        integral_h((0,), floats, n=HALF_NODES, endpoint=HALF)
        if half
        else [_integral_b_at(x) for x in xs]
    )
    rows = []
    for h_set in sets:
        k = len(h_set)
        s = float(singular_series(list(h_set)))
        d, e = (float(value) for value in correction_terms(h_set))
        values = (
            integral_h(h_set, floats, n=HALF_NODES, endpoint=HALF)
            if half
            else integral_h(h_set, floats)
        )
        for x, i_h, model in zip(xs, values, models, strict=True):
            log_x = math.log(x)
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
    rho = "rho_{1/2}" if half else "rho = rho_{1/3}"
    return Table(
        title="The refined conjecture against the data: B_H / (x S(H) d(x)^k), predicted, seen"
        + (", rho_{1/2}" if half else ""),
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
            f"I_H and I_0 = int_2^x rho with {rho}",
        ),
    )


def _integral_b_at(x: int) -> float:
    """Return I_{0}(x) = int_2^x rho(t) dt with the paper's rho, at 30 digits.

    Args:
        x: At least 2.

    Returns:
        I_{0}(x).
    """
    with mp.workdps(30):
        return float(integral_b(x))


def refined_half(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = REFINED_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return the refined table with rho_{1/2} in I_H and I_{0}: see ``refined``.

    Args:
        counts: As read_counts returns; must hold B(x).
        sets: The sets H, each of two or more elements.
        xs: The x, checkpoints of the run.

    Returns:
        One row per H and x.
    """
    return refined(counts, sets, xs, endpoint=HALF)


def refined_excess(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = REFINED_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return B_H/I_H - 1, in percent, with rho_{1/3} and rho_{1/2}, for {0} and each H.

    Args:
        counts: As read_counts returns; must hold B(x).
        sets: The sets H; {0} is put first.
        xs: The x, checkpoints of the run.

    Returns:
        One row per set and x.
    """
    floats = [float(x) for x in xs]
    rows = []
    for h_set in [(0,), *(h for h in sets if h != (0,))]:
        third = [_integral_b_at(x) for x in xs] if h_set == (0,) else integral_h(h_set, floats)
        half = integral_h(h_set, floats, n=HALF_NODES, endpoint=HALF)
        for x, a, b_ in zip(xs, third, half, strict=True):
            count = count_of(counts, h_set, x)
            rows.append(
                (
                    "{" + set_name(h_set) + "}",
                    power_of_ten(x),
                    str(count),
                    f"{100 * (count / a - 1):.5f}",
                    f"{100 * (count / b_ - 1):.5f}",
                )
            )
    return Table(
        title="B_H/I_H - 1 in percent, rho = rho_{1/3} and rho_{1/2}",
        header=("set", "x", "count", "excess 1/3 (%)", "excess 1/2 (%)"),
        rows=tuple(rows),
        notes=(
            "excess: 100 (B_H(x)/I_H(x) - 1); for {0}, I_H = I_0 = int_2^x rho",
            "counts: n from 1 to x, 0 in B, from the run's counts.csv; nothing fitted",
        ),
    )


@dataclass(frozen=True)
class _SetData:
    """What the model gives for one set, and its counts.

    Attributes:
        series: S(H).
        d: D_H.
        e: E_H.
        integrals: I_H(x), one per x.
        counts: B_H(x), one per x.
    """

    series: float
    d: float
    e: float
    integrals: tuple[float, ...]
    counts: tuple[int, ...]


def _set_data(
    counts: Counts, h_set: tuple[int, ...], xs: Sequence[int], endpoint: Fraction = THIRD
) -> _SetData:
    """Compute S(H), D_H, E_H and I_H(x), and look up B_H(x).

    Raises ValueError, from ``count_of``, if the run lacks a count.

    Args:
        counts: As read_counts returns.
        h_set: The set H.
        xs: The x.
        endpoint: The top of the u integral in rho: 1/3 or 1/2 (HALF_NODES
            nodes a piece).

    Returns:
        The set's data.
    """
    d, e = (float(value) for value in correction_terms(h_set))
    return _SetData(
        series=float(singular_series(list(h_set))),
        d=d,
        e=e,
        integrals=tuple(
            integral_h(
                h_set,
                [float(x) for x in xs],
                n=HALF_NODES if endpoint == HALF else DEFAULT_NODES,
                endpoint=endpoint,
            )
        ),
        counts=tuple(count_of(counts, h_set, x) for x in xs),
    )


def _pair_sets(sets: Sequence[tuple[int, ...]]) -> list[int]:
    """Return the h of sets that must all be {0, h} with h >= 1.

    Args:
        sets: The sets.

    Returns:
        The h, in the order given.

    Raises:
        ValueError: If a set is not {0, h} with h >= 1.
    """
    hs = []
    for h_set in sets:
        if len(h_set) != 2 or h_set[0] != 0 or h_set[1] < 1:
            raise ValueError(f"this table takes pairs {{0, h}} with h >= 1, got {h_set}")
        hs.append(h_set[1])
    return hs


@dataclass(frozen=True)
class _PairPoint:
    """One pair at one x, scaled by L^power.

    Attributes:
        observed: (R_h/sigma(h) - 1) L^power.
        first: The first-order prediction, dD L^(power-1).
        second: The prediction to second order.
        integral: The same quantity from the integrals.
        noise: The Poisson scale of the observed value.
    """

    observed: float
    first: float
    second: float
    integral: float
    noise: float


def _pair_point(one: _SetData, pair: _SetData, i: int, x: int, power: int) -> _PairPoint:
    """Compare {0, h} with {0, 1} at the i-th x, scaled by L^power.

    Args:
        one: The data of {0, 1}.
        pair: The data of {0, h}.
        i: The index of x.
        x: The x.
        power: 1 for the first-order comparison, 2 for the second.

    Returns:
        The point.
    """
    log_x = math.log(x)
    scale = log_x**power
    sigma = pair.series / one.series
    dd = pair.d - one.d
    second_term = (pair.e - one.e - one.d * dd) / log_x
    return _PairPoint(
        observed=(pair.counts[i] / one.counts[i] / sigma - 1) * scale,
        first=dd * scale / log_x,
        second=(dd + second_term) * scale / log_x,
        integral=(pair.integrals[i] / one.integrals[i] / sigma - 1) * scale,
        noise=scale * math.sqrt(1 / pair.counts[i] + 1 / one.counts[i]),
    )


PAIR_SETS: tuple[tuple[int, ...], ...] = tuple((0, h) for h in range(1, 101))
SPLIT_SETS: tuple[tuple[int, ...], ...] = tuple(
    (0, h) for h in (5, 13, 17, 25, 29, 37, 41, 53, 61, 65, 73, 85, 89, 97)
)
REFLECTION_SETS: tuple[tuple[int, ...], ...] = ((0, 1, 4), (0, 3, 4))
PAIR_NOTES = (
    "R_h = B_{0,h}/B_{0,1}; sigma(h) = S({0,h})/S({0,1}); L = log x; D, E exact",
    "dD = D_{0,h} - D_{0,1}; dE = E_{0,h} - E_{0,1}",
    "integral: the same quantity with I_H(x) for B_H(x), to all orders; nothing fitted",
    "noise: L^power sqrt(1/B_{0,h} + 1/B_{0,1}), the Poisson scale, counts taken as independent",
)


def _pair_table(
    counts: Counts, sets: Sequence[tuple[int, ...]], xs: Sequence[int], endpoint: Fraction
) -> tuple[list[int], _SetData, dict[int, _SetData]]:
    """Compute the data the pair tables share.

    Raises ValueError, from ``_pair_sets`` or ``count_of``, if a set is not
    a pair {0, h} or the run lacks a count.

    Args:
        counts: As read_counts returns.
        sets: The pairs {0, h}.
        xs: The x.
        endpoint: The top of the u integral in rho, for the integrals.

    Returns:
        The h, the data of {0, 1}, and the data of each pair by h.
    """
    hs = _pair_sets(sets)
    one = _set_data(counts, (0, 1), xs, endpoint)
    data = {h: one if h == 1 else _set_data(counts, (0, h), xs, endpoint) for h in hs}
    return hs, one, data


def pairs(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = PAIR_SETS,
    xs: Sequence[int] = PAPER_XS,
    endpoint: Fraction = THIRD,
) -> Table:
    """Return (R_h/sigma(h) - 1) log x against dD, the second order and the integral.

    Args:
        counts: As read_counts returns; must hold {0, 1} and each pair.
        sets: The pairs {0, h}, h >= 1.
        xs: The x, checkpoints of the run.
        endpoint: The top of the u integral in rho, for the integral column.

    Returns:
        One row per h and x.

    Raises ValueError, from ``_pair_table``, if a set is not a pair {0, h}
    or the run lacks a count.
    """
    hs, one, data = _pair_table(counts, sets, xs, endpoint)
    rows = []
    for h in hs:
        pair = data[h]
        for i, x in enumerate(xs):
            point = _pair_point(one, pair, i, x, 1)
            rows.append(
                (
                    str(h),
                    power_of_ten(x),
                    f"{pair.series / one.series:.12f}",
                    f"{pair.d - one.d:.8f}",
                    f"{pair.e - one.e:.8f}",
                    f"{point.observed:.5f}",
                    f"{point.first:.5f}",
                    f"{point.second:.5f}",
                    f"{point.integral:.5f}",
                    f"{point.noise:.5f}",
                )
            )
    return Table(
        title="(R_h/sigma(h) - 1) log x, observed and predicted, for the pairs {0, h}",
        header=("h", "x", "sigma", "dD", "dE", "observed", "first", "second", "integral", "noise"),
        rows=tuple(rows),
        notes=(
            *PAIR_NOTES,
            "first: dD; second: dD + (dE - D_{0,1} dD)/L; power 1",
            _rho_note(endpoint),
        ),
    )


def _rms(values: Sequence[float]) -> float:
    """Return the root mean square.

    Args:
        values: The values, at least one.

    Returns:
        sqrt(mean of the squares).
    """
    return math.sqrt(sum(v * v for v in values) / len(values))


def pairs_summary(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = PAIR_SETS,
    xs: Sequence[int] = PAPER_XS,
    endpoint: Fraction = THIRD,
) -> Table:
    """Return, at each x, the RMS over h of the pairs table's columns and of the misses.

    The RMS runs over every pair given, {0, 1} included (it contributes
    0), as the paper repo's count-ratios script takes it.

    Args:
        counts: As read_counts returns; must hold {0, 1} and each pair.
        sets: The pairs {0, h}, h >= 1.
        xs: The x, checkpoints of the run.
        endpoint: The top of the u integral in rho, for the integral column.

    Returns:
        One row per x.

    Raises ValueError, from ``_pair_table``, if a set is not a pair {0, h}
    or the run lacks a count.
    """
    hs, one, data = _pair_table(counts, sets, xs, endpoint)
    rows = []
    for i, x in enumerate(xs):
        points = {h: _pair_point(one, data[h], i, x, 1) for h in hs}
        largest = max(hs, key=lambda h: abs(points[h].observed))
        values = list(points.values())
        rows.append(
            (
                power_of_ten(x),
                f"{_rms([p.observed for p in values]):.4f}",
                f"{_rms([p.first for p in values]):.4f}",
                f"{_rms([p.second for p in values]):.4f}",
                f"{_rms([p.integral for p in values]):.4f}",
                f"{_rms([p.observed - p.first for p in values]):.4f}",
                f"{_rms([p.observed - p.second for p in values]):.4f}",
                f"{_rms([p.observed - p.integral for p in values]):.4f}",
                f"{_rms([p.noise for p in values]):.4f}",
                str(largest),
                f"{points[largest].observed:.4f}",
            )
        )
    return Table(
        title="RMS over the pairs {0, h} of (R_h/sigma(h) - 1) log x and of its misses",
        header=(
            "x",
            "observed",
            "first",
            "second",
            "integral",
            "observed-first",
            "observed-second",
            "observed-integral",
            "noise",
            "largest h",
            "its value",
        ),
        rows=tuple(rows),
        notes=(
            *PAIR_NOTES,
            f"RMS over the {len(hs)} pairs given, {{0, 1}} included (it contributes 0)",
            _rho_note(endpoint),
        ),
    )


def split_pairs(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = SPLIT_SETS,
    xs: Sequence[int] = PAPER_XS,
    endpoint: Fraction = THIRD,
) -> Table:
    """Return (R_h/sigma(h) - 1) (log x)^2 against dE and the integral.

    For the default h, every prime factor is 1 mod 4: there sigma(h) = 1
    and dD = 0, so the second-order prediction is dE.

    Args:
        counts: As read_counts returns; must hold {0, 1} and each pair.
        sets: The pairs {0, h}, h >= 1.
        xs: The x, checkpoints of the run.
        endpoint: The top of the u integral in rho, for the integral column.

    Returns:
        One row per h and x.

    Raises ValueError, from ``_pair_table``, if a set is not a pair {0, h}
    or the run lacks a count.
    """
    hs, one, data = _pair_table(counts, sets, xs, endpoint)
    rows = []
    for h in hs:
        pair = data[h]
        for i, x in enumerate(xs):
            point = _pair_point(one, pair, i, x, 2)
            rows.append(
                (
                    str(h),
                    power_of_ten(x),
                    f"{pair.series / one.series - 1:.1e}",
                    f"{pair.d - one.d:.1e}",
                    f"{point.observed:.4f}",
                    f"{point.second:.4f}",
                    f"{point.integral:.4f}",
                    f"{point.noise:.4f}",
                )
            )
    largest = [
        max(abs(_pair_point(one, data[h], i, x, 2).observed) for h in hs) for i, x in enumerate(xs)
    ]
    return Table(
        title="(R_h/sigma(h) - 1) (log x)^2, observed and predicted, for split h",
        header=("h", "x", "sigma-1", "dD", "observed", "second", "integral", "noise"),
        rows=tuple(rows),
        notes=(
            *PAIR_NOTES,
            "second: dD L + dE - D_{0,1} dD, which is dE where dD = 0; power 2",
            "largest |observed| at each x: " + ", ".join(f"{v:.4f}" for v in largest),
            _rho_note(endpoint),
        ),
    )


def reflection(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = REFLECTION_SETS,
    xs: Sequence[int] = PAPER_XS,
    endpoint: Fraction = THIRD,
) -> Table:
    """Return B_{H_1}(x)/B_{H_2}(x) against S(H_1)/S(H_2) and its corrections.

    With s = S(H_1)/S(H_2) (3/2 for {0,1,4} and {0,3,4}), dD and dE the
    differences of D and E: first order s (1 + dD/L), second order s (1 +
    dD/L + (dE - D_{H_2} dD)/L^2), and I_{H_1}(x)/I_{H_2}(x).

    Args:
        counts: As read_counts returns.
        sets: The two sets H_1 and H_2.
        xs: The x, checkpoints of the run.
        endpoint: The top of the u integral in rho, for the integral column.

    Returns:
        One row per x.

    Raises:
        ValueError: If there are not exactly two sets. Also, from
            ``count_of``, if the run lacks a count.
    """
    if len(sets) != 2:
        raise ValueError(f"this table takes two sets, got {len(sets)}")
    first, second = (_set_data(counts, h_set, xs, endpoint) for h_set in sets)
    s = first.series / second.series
    dd = first.d - second.d
    de = first.e - second.e
    rows = []
    for i, x in enumerate(xs):
        log_x = math.log(x)
        rows.append(
            (
                power_of_ten(x),
                f"{first.counts[i] / second.counts[i]:.6f}",
                f"{s:.6f}",
                f"{s * (1 + dd / log_x):.6f}",
                f"{s * (1 + dd / log_x + (de - second.d * dd) / log_x**2):.6f}",
                f"{first.integrals[i] / second.integrals[i]:.6f}",
                f"{s * math.sqrt(1 / first.counts[i] + 1 / second.counts[i]):.6f}",
            )
        )
    names = " and ".join("{" + set_name(h_set) + "}" for h_set in sets)
    return Table(
        title=f"The ratio of the counts of {names}, observed and predicted",
        header=("x", "observed", "S ratio", "first", "second", "integral", "noise"),
        rows=tuple(rows),
        notes=(
            f"S ratio {s:.12f}; dD = {dd:.10f}; dE = {de:.10f}; L = log x; D, E exact",
            "first: s (1 + dD/L); second: s (1 + dD/L + (dE - D_2 dD)/L^2); integral: I_1/I_2",
            "noise: s sqrt(1/B_1 + 1/B_2), the Poisson scale, counts taken as independent",
            _rho_note(endpoint),
        ),
    )


def _rho_note(endpoint: Fraction) -> str:
    """Return the table note that says which rho the integrals use.

    Args:
        endpoint: 1/3 or 1/2.

    Returns:
        The note.
    """
    name = "rho_{1/2}" if endpoint == HALF else "rho = rho_{1/3}, the paper's"
    return f"integrals with {name}"


def _with_half(build: Callable[..., Table]) -> Callable[..., Table]:
    """Return build with the endpoint 1/2.

    Args:
        build: A table taking counts, sets, xs and endpoint.

    Returns:
        The same table with rho_{1/2}.
    """

    def half(counts: Counts, sets: Sequence[tuple[int, ...]], xs: Sequence[int]) -> Table:
        return build(counts, sets, xs, endpoint=HALF)

    return half


PAPER_PAIRS: tuple[tuple[int, ...], ...] = tuple(
    (0, h) for h in (2, 3, 4, 5, 7, 8, 9, 12, 13, 21, 25, 49, 64, 65, 81)
)


def pairs_paper(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = PAPER_PAIRS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return, for the paper's table of pairs, dD and (R_h/sigma(h) - 1) log x against rho_{1/2}.

    Columns: dD = D_{0,h} - D_{0,1} (the first-order prediction of the
    observed value), the observed value, the rho_{1/2} integral's, the
    Poisson scale, and (observed - integral) / noise.

    Args:
        counts: As read_counts returns; must hold {0, 1} and each pair.
        sets: The pairs {0, h}, h >= 2.
        xs: The x, checkpoints of the run.

    Returns:
        One row per h and x.

    Raises ValueError, from ``_pair_table``, if a set is not a pair {0, h}
    or the run lacks a count.
    """
    hs, one, data = _pair_table(counts, sets, xs, HALF)
    rows = []
    for h in hs:
        for i, x in enumerate(xs):
            point = _pair_point(one, data[h], i, x, 1)
            rows.append(
                (
                    str(h),
                    power_of_ten(x),
                    f"{data[h].d - one.d:.4f}",
                    f"{point.observed:.4f}",
                    f"{point.integral:.4f}",
                    f"{point.noise:.4f}",
                    f"{(point.observed - point.integral) / point.noise:.2f}",
                )
            )
    return Table(
        title="The paper's pairs: dD against (R_h/sigma(h) - 1) log x, and the rho_{1/2} integral",
        header=("h", "x", "dD", "observed", "integral", "noise", "obs-int (noise)"),
        rows=tuple(rows),
        notes=(
            *PAIR_NOTES,
            "dD is the first-order prediction of observed; obs-int (noise): (observed -"
            " integral) / noise",
            _rho_note(HALF),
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

REFINED_EXCESS_LATEX = (
    "$H$",
    "$x$",
    "$B_H(x)$",
    "excess, $\\rho_{1/3}$ (\\%)",
    "excess, $\\rho_{1/2}$ (\\%)",
)

PAIRS_PAPER_LATEX = (
    "$h$",
    "$x$",
    "$\\Delta D$",
    "observed",
    "integral",
    "noise",
    "obs$-$int (noise)",
)

RESIDUALS_FROM = 1000
HALF_NODES = 32


def checkpoints(counts: Counts, h_set: Sequence[int], start: int = RESIDUALS_FROM) -> list[int]:
    """Return the run's checkpoints for H from start up.

    Args:
        counts: As read_counts returns.
        h_set: The set H.
        start: The smallest x.

    Returns:
        The x, increasing.

    Raises:
        ValueError: If the run has no count of H from start up.
    """
    name = set_name(h_set)
    xs = sorted(x for x, other in counts if other == name and x >= start)
    if not xs:
        raise ValueError(f"the run has no count of {{{name}}} at x >= {start}")
    return xs


@dataclass(frozen=True)
class Residuals:
    """B_H(x) against I_H(x) at every checkpoint, for one set.

    Attributes:
        h_set: The set H.
        xs: The checkpoints.
        counts: B_H(x).
        integrals: I_H(x).
        endpoint: The top of the u integral: 1/3 (rho, the paper's) or
            1/2 (rho_{1/2}).
    """

    h_set: tuple[int, ...]
    xs: tuple[int, ...]
    counts: tuple[int, ...]
    integrals: tuple[float, ...]
    endpoint: Fraction = THIRD

    def normalised(self) -> tuple[float, ...]:
        """Return (B_H(x) - I_H(x)) / sqrt(I_H(x)) at each x.

        Returns:
            The residuals in units of the Poisson scale.
        """
        return tuple(
            (b - i) / math.sqrt(i) for b, i in zip(self.counts, self.integrals, strict=True)
        )

    def relative(self) -> tuple[float, ...]:
        """Return B_H(x)/I_H(x) - 1 at each x.

        Returns:
            The relative excess of the count over the integral.
        """
        return tuple(b / i - 1 for b, i in zip(self.counts, self.integrals, strict=True))


def residuals_of(
    counts: Counts,
    h_set: tuple[int, ...],
    start: int = RESIDUALS_FROM,
    endpoint: Fraction = THIRD,
) -> Residuals:
    """Return B_H and I_H at every checkpoint of the run from start up.

    For the endpoint 1/2 the rule has HALF_NODES nodes per piece (two
    pieces a side): 24 and 32 agree to 1e-11 for {0,1,2}, 48 and 64 to
    1e-15 for {0,1}.

    Raises ValueError, from ``checkpoints``, if the run has no count of H
    there.

    Args:
        counts: As read_counts returns.
        h_set: The set H.
        start: The smallest x.
        endpoint: 1/3 or 1/2.

    Returns:
        The residuals of H.
    """
    xs = checkpoints(counts, h_set, start)
    n = HALF_NODES if endpoint == HALF else DEFAULT_NODES
    return Residuals(
        h_set=h_set,
        xs=tuple(xs),
        counts=tuple(count_of(counts, h_set, x) for x in xs),
        integrals=tuple(integral_h(h_set, [float(x) for x in xs], n=n, endpoint=endpoint)),
        endpoint=endpoint,
    )


def residuals(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = MAIN_TERM_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return B_H/I_H and (B_H - I_H)/sqrt(I_H) at every checkpoint from 10^3 up.

    Args:
        counts: As read_counts returns.
        sets: The sets H.
        xs: Ignored: every checkpoint is used. Kept so all tables are
            called alike.

    Returns:
        One row per H and checkpoint.

    Raises ValueError, from ``residuals_of``, if the run has no count of a
    set from 10^3 up.
    """
    del xs
    rows = []
    for h_set in sets:
        data = residuals_of(counts, h_set)
        for x, b, i, r in zip(data.xs, data.counts, data.integrals, data.normalised(), strict=True):
            rows.append(
                (
                    "{" + set_name(h_set) + "}",
                    power_of_ten(x),
                    str(b),
                    f"{i:.1f}",
                    f"{b / i:.8f}",
                    f"{r:.4f}",
                )
            )
    return Table(
        title="B_H(x) against I_H(x) at every checkpoint from 10^3 up",
        header=("set", "x", "count", "integral", "count/integral", "residual"),
        rows=tuple(rows),
        notes=(
            "count: B_H(x), n from 1 to x, 0 in B; integral: I_H(x), to about 1e-13 relative",
            "residual: (B_H(x) - I_H(x)) / sqrt(I_H(x)), in units of the Poisson scale",
        ),
    )


def endpoint(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = MAIN_TERM_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return B_H/I_H - 1 and the residual with rho_{1/3} and with rho_{1/2}, at every checkpoint.

    Args:
        counts: As read_counts returns.
        sets: The sets H.
        xs: Ignored: every checkpoint from 10^3 up is used.

    Returns:
        One row per H and checkpoint.

    Raises ValueError, from ``residuals_of``, if the run has no count of a
    set from 10^3 up.
    """
    del xs
    rows = []
    for h_set in sets:
        third = residuals_of(counts, h_set)
        half = residuals_of(counts, h_set, endpoint=HALF)
        for i, x in enumerate(third.xs):
            rows.append(
                (
                    "{" + set_name(h_set) + "}",
                    power_of_ten(x),
                    str(third.counts[i]),
                    f"{third.integrals[i]:.1f}",
                    f"{half.integrals[i]:.1f}",
                    f"{third.relative()[i]:.3e}",
                    f"{half.relative()[i]:.3e}",
                    f"{third.normalised()[i]:.4f}",
                    f"{half.normalised()[i]:.4f}",
                )
            )
    return Table(
        title="B_H(x) against I_H(x) with rho_{1/3} and with rho_{1/2}, at every checkpoint",
        header=(
            "set",
            "x",
            "count",
            "integral 1/3",
            "integral 1/2",
            "excess 1/3",
            "excess 1/2",
            "residual 1/3",
            "residual 1/2",
        ),
        rows=tuple(rows),
        notes=(
            "integral 1/3, 1/2: I_H(x) with the u integral over [0, 1/3]^k (rho, the paper's)"
            " and over [0, 1/2]^k (rho_{1/2})",
            "excess: B_H/I_H - 1; residual: (B_H - I_H)/sqrt(I_H); nothing fitted",
            "rho_{1/2}: g ~ (1/2 - u)^(-1/4) at 1/2, integrated in w = (1/2 - u)^(1/4)"
            " on [1/4, 1/2]",
        ),
    )


def endpoint_share(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = MAIN_TERM_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return the share of the excess B_H - I_H[rho_{1/3}] that the endpoint accounts for.

    The share is (I_H[rho_{1/2}] - I_H[rho_{1/3}]) / (B_H - I_H[rho_{1/3}]):
    1 if moving the endpoint from 1/3 to 1/2 closes the gap exactly.

    Args:
        counts: As read_counts returns.
        sets: The sets H.
        xs: The x, checkpoints of the run.

    Returns:
        One row per H and x.

    Raises ValueError, from ``count_of``, if the run lacks a count.
    """
    rows = []
    for h_set in sets:
        floats = [float(x) for x in xs]
        third = integral_h(h_set, floats)
        half = integral_h(h_set, floats, n=HALF_NODES, endpoint=HALF)
        for x, a, b in zip(xs, third, half, strict=True):
            count = count_of(counts, h_set, x)
            rows.append(
                (
                    "{" + set_name(h_set) + "}",
                    power_of_ten(x),
                    str(count),
                    f"{count - a:.1f}",
                    f"{b - a:.1f}",
                    f"{(b - a) / (count - a):.4f}",
                    f"{(count - b) / math.sqrt(b):.4f}",
                )
            )
    return Table(
        title="How much of B_H - I_H[rho_{1/3}] the endpoint 1/2 accounts for",
        header=("set", "x", "count", "excess", "endpoint", "share", "residual 1/2"),
        rows=tuple(rows),
        notes=(
            "excess: B_H - I_H[rho_{1/3}]; endpoint: I_H[rho_{1/2}] - I_H[rho_{1/3}]",
            "share: endpoint / excess; residual 1/2: (B_H - I_H[rho_{1/2}])/sqrt(I_H[rho_{1/2}])",
            "integrals to about 1e-11 relative or better; nothing fitted",
        ),
    )


TWO_ADIC_SETS: tuple[tuple[int, ...], ...] = ((0, 1, 4), (0, 3, 4))
TWO_ADIC_CAPS: tuple[int, ...] = (20, 30)
ROOT_X_SETS: tuple[tuple[int, ...], ...] = ((0, 1, 4), (0, 3, 4), (0, 1))
ROOT_X_FROM = 10**6


def two_adic_cap(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = TWO_ADIC_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return I_H with rho_{1/2} when the 2-adic valuations in S(H; u) are capped, against exact.

    I_H is exact in every 2-adic valuation: the final balls sum the tail
    over v >= m in closed form. A cap at c leaves out every n with
    nu_2(n + h) > c for some h; the table shows what that costs, at each
    cap in TWO_ADIC_CAPS.

    Args:
        counts: As read_counts returns.
        sets: The sets H.
        xs: The x, checkpoints of the run.

    Returns:
        One row per H and x.

    Raises ValueError, from ``count_of``, if the run lacks a count.
    """
    rows = []
    floats = [float(x) for x in xs]
    for h_set in sets:
        exact = integral_h(h_set, floats, n=HALF_NODES, endpoint=HALF)
        capped = [
            integral_h(h_set, floats, n=HALF_NODES, endpoint=HALF, two_adic_cap=cap)
            for cap in TWO_ADIC_CAPS
        ]
        for i, x in enumerate(xs):
            count = count_of(counts, h_set, x)
            row = ["{" + set_name(h_set) + "}", power_of_ten(x), str(count), f"{exact[i]:.1f}"]
            for values in capped:
                row.append(f"{values[i]:.1f}")
                row.append(f"{values[i] / exact[i] - 1:.3e}")
            row.append(f"{(count - exact[i]) / math.sqrt(exact[i]):.4f}")
            row.extend(f"{(count - v[i]) / math.sqrt(v[i]):.4f}" for v in capped)
            rows.append(tuple(row))
    caps = [str(c) for c in TWO_ADIC_CAPS]
    header = ["set", "x", "count", "integral exact"]
    for c in caps:
        header += [f"integral cap {c}", f"change cap {c}"]
    header += ["residual exact"] + [f"residual cap {c}" for c in caps]
    return Table(
        title="I_H with rho_{1/2}: the 2-adic valuations capped, against all of them",
        header=tuple(header),
        rows=tuple(rows),
        notes=(
            "exact: every 2-adic valuation, as I_H is always computed (the tail summed in"
            " closed form)",
            "cap c: n with nu_2(n + h) > c for some h left out of S_2(H; u); change: I_cap/I - 1",
            "residual: (B_H - I_H)/sqrt(I_H); other primes as always; nothing fitted",
        ),
    )


def excess_over_root_x(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = ROOT_X_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return (B_H - I_H)/sqrt(x) with rho_{1/3} and rho_{1/2}, at every checkpoint from 10^6.

    Args:
        counts: As read_counts returns.
        sets: The sets H.
        xs: Ignored: every checkpoint from ROOT_X_FROM up is used.

    Returns:
        One row per H and checkpoint.

    Raises ValueError, from ``residuals_of``, if the run has no count of a
    set from 10^6 up.
    """
    del xs
    rows = []
    for h_set in sets:
        third = residuals_of(counts, h_set, ROOT_X_FROM)
        half = residuals_of(counts, h_set, ROOT_X_FROM, endpoint=HALF)
        for i, x in enumerate(third.xs):
            root = math.sqrt(x)
            rows.append(
                (
                    "{" + set_name(h_set) + "}",
                    power_of_ten(x),
                    str(third.counts[i]),
                    f"{(third.counts[i] - third.integrals[i]) / root:.5f}",
                    f"{(half.counts[i] - half.integrals[i]) / root:.5f}",
                )
            )
    return Table(
        title="(B_H(x) - I_H(x))/sqrt(x), with rho_{1/3} and with rho_{1/2}",
        header=("set", "x", "count", "excess/sqrt(x) 1/3", "excess/sqrt(x) 1/2"),
        rows=tuple(rows),
        notes=(
            "every checkpoint from 10^6; I_H with the u integral over [0, 1/3]^k and [0, 1/2]^k",
            "nothing fitted",
        ),
    )


def _square_or_twice(h: int) -> bool:
    """Say whether h is m^2 or 2 m^2 for some integer m.

    Args:
        h: A positive integer.

    Returns:
        True for 1, 2, 4, 8, 9, 16, 18, ...
    """
    odd = h // 2 if h % 2 == 0 and math.isqrt(h) ** 2 != h else h
    return math.isqrt(odd) ** 2 == odd


def pairs_root_x(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = PAIR_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return (B_H - I_H)/sqrt(x) with rho_{1/2} for {0} and each pair {0, h}, and times sqrt(h).

    Args:
        counts: As read_counts returns.
        sets: The pairs {0, h}; {0} is always added first.
        xs: The x, checkpoints of the run.

    Returns:
        One row per set and x.

    Raises ValueError, from ``_pair_sets``, if a set is not {0, h}, and
    from ``count_of`` if the run lacks a count.
    """
    hs = _pair_sets(sets)
    floats = [float(x) for x in xs]
    rows = []
    for h_set in [(0,), *((0, h) for h in hs)]:
        values = integral_h(h_set, floats, n=HALF_NODES, endpoint=HALF)
        h = h_set[-1]
        for x, value in zip(xs, values, strict=True):
            excess = (count_of(counts, h_set, x) - value) / math.sqrt(x)
            rows.append(
                (
                    "{" + set_name(h_set) + "}",
                    str(h) if h else "",
                    "yes" if h and is_in_b(h) else ("no" if h else ""),
                    ("yes" if _square_or_twice(h) else "no") if h else "",
                    power_of_ten(x),
                    str(count_of(counts, h_set, x)),
                    f"{value:.1f}",
                    f"{excess:.5f}",
                    f"{excess * math.sqrt(h):.5f}" if h else "",
                    f"{math.sqrt(value / x):.5f}",
                )
            )
    return Table(
        title="(B_H(x) - I_H(x))/sqrt(x) with rho_{1/2}, for {0} and the pairs {0, h}",
        header=(
            "set",
            "h",
            "h in B",
            "h = m^2 or 2m^2",
            "x",
            "count",
            "integral 1/2",
            "excess/sqrt(x)",
            "times sqrt(h)",
            "noise",
        ),
        rows=tuple(rows),
        notes=(
            "integral 1/2: I_H(x) with the u integral over [0, 1/2]^k; for {0}, I_{0}(x)",
            "excess/sqrt(x): (B_H - I_H)/sqrt(x); times sqrt(h): that times sqrt(h)",
            "h in B: h a sum of two squares; h = m^2 or 2m^2: for some integer m",
            "noise: sqrt(I_H/x), the Poisson scale of excess/sqrt(x); nothing fitted",
        ),
    )


FAMILY_SETS: tuple[tuple[int, ...], ...] = ((0, 1), (0, 2), (0, 5), (0, 10), (0, 13))


def pairs_squarefree(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = PAIR_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return (B_H - I_H)/sqrt(x) with rho_{1/2} for each pair {0, h}, and times sqrt(c(h)).

    c(h) is the squarefree part of h, h = c m^2. If h is in B, so is c,
    and every n = c a^2 has n and n + h = c (a^2 + m^2) in B: a family of
    about sqrt(x/c) pairs, whose size depends on c alone. Times sqrt(c),
    the excess is in units of that family's size.

    Args:
        counts: As read_counts returns.
        sets: The pairs {0, h}.
        xs: The x, checkpoints of the run.

    Returns:
        One row per pair and x.

    Raises ValueError, from ``_pair_sets``, if a set is not {0, h}, and
    from ``count_of`` if the run lacks a count.
    """
    floats = [float(x) for x in xs]
    rows = []
    for h in _pair_sets(sets):
        values = integral_h((0, h), floats, n=HALF_NODES, endpoint=HALF)
        c = squarefree_part(h)
        member = is_in_b(h)
        for x, value in zip(xs, values, strict=True):
            excess = (count_of(counts, (0, h), x) - value) / math.sqrt(x)
            noise = math.sqrt(value / x)
            rows.append(
                (
                    str(h),
                    str(c),
                    "yes" if member else "no",
                    power_of_ten(x),
                    f"{excess:.5f}",
                    f"{excess * math.sqrt(c):.5f}" if member else "",
                    f"{noise * math.sqrt(c):.5f}" if member else "",
                    f"{noise:.5f}",
                )
            )
    return Table(
        title="(B_H - I_H)/sqrt(x) with rho_{1/2} for the pairs, against the squarefree part of h",
        header=(
            "h",
            "c(h)",
            "h in B",
            "x",
            "excess/sqrt(x)",
            "times sqrt(c)",
            "noise times sqrt(c)",
            "noise",
        ),
        rows=tuple(rows),
        notes=(
            "c(h): squarefree, h = c m^2; times sqrt(c): the excess per sqrt(x/c), h in B only",
            "noise: sqrt(I_H/x), the Poisson scale of excess/sqrt(x); nothing fitted",
        ),
    )


def pair_families(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = FAMILY_SETS,
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return the family n = c a^2 of each pair {0, h}, h in B, against the model's count of it.

    Every n = c a^2 <= x, c = c(h), has n and n + h in B; there are
    isqrt(x // c) of them. The model (I_H with rho_{1/2}) counts sum
    rho_H(c a^2) of them (integrals.family_expectation). Their excess is
    set beside the whole excess B_H - I_H.

    Args:
        counts: As read_counts returns.
        sets: Pairs {0, h} with h in B.
        xs: The x, checkpoints of the run.

    Returns:
        One row per pair and x.

    Raises:
        ValueError: If h is not in B (it has no such family); from
            ``_pair_sets`` if a set is not {0, h}.
    """
    rows = []
    for h in _pair_sets(sets):
        if not is_in_b(h):
            raise ValueError(f"h = {h} is not in B: no family n = c a^2")
        c = squarefree_part(h)
        expected = family_expectation((0, h), c, list(xs), n=HALF_NODES, endpoint=HALF)
        values = integral_h((0, h), [float(x) for x in xs], n=HALF_NODES, endpoint=HALF)
        for x, model, value in zip(xs, expected, values, strict=True):
            size = math.isqrt(x // c)
            family = size - model
            whole = count_of(counts, (0, h), x) - value
            rows.append(
                (
                    str(h),
                    str(c),
                    power_of_ten(x),
                    str(size),
                    f"{model:.1f}",
                    f"{family:.1f}",
                    f"{family / math.sqrt(x / c):.5f}",
                    f"{whole:.1f}",
                    f"{whole / family:.4f}",
                )
            )
    return Table(
        title="The family n = c a^2 of each pair {0, h} against the whole excess, rho_{1/2}",
        header=(
            "h",
            "c(h)",
            "x",
            "family",
            "model",
            "family excess",
            "per sqrt(x/c)",
            "whole excess",
            "whole/family",
        ),
        rows=tuple(rows),
        notes=(
            "family: the n = c a^2 <= x, all in B_H; model: the sum of rho_H(c a^2) over them",
            "family excess: family - model; whole excess: B_H - I_H",
            "model summed directly to a = 2000, then by an integral and the trapezoidal"
            " end terms (1e-9 relative against a direct sum); nothing fitted",
        ),
    )


SINGLE_FAMILIES: tuple[int, ...] = (1, 2, 9, 49)
PAPER_BIAS = 0.786


def single_families(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = ((0,),),
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return the n = c a^2 in B against the model, and the rest of B, for k = 1.

    For each c in SINGLE_FAMILIES (each in B, so every c a^2 is in B):
    the family's size isqrt(x // c), the model's count of it (the sum of
    rho_{1/2}(c a^2), integrals.family_expectation), and per sqrt(x) the
    family's excess, the excess of the rest of B, (B - family) - (I_{0} -
    model), and the whole B - I_{0}. Beside them the paper repo's
    heuristic PAPER_BIAS (log x)^(-3/4) and 1 minus it: a constant given
    by the paper repo, not computed here.

    Args:
        counts: As read_counts returns.
        sets: Only {0}.
        xs: The x, checkpoints of the run.

    Returns:
        One row per c and x.

    Raises:
        ValueError: If a set other than {0} is given; from ``count_of`` if
            the run lacks a count.
    """
    if list(sets) != [(0,)]:
        raise ValueError(f"this table is for {{0}} only, got {list(sets)}")
    whole = integral_h((0,), [float(x) for x in xs], n=HALF_NODES, endpoint=HALF)
    rows = []
    for c in SINGLE_FAMILIES:
        expected = family_expectation((0,), c, list(xs), n=HALF_NODES, endpoint=HALF)
        for x, model, value in zip(xs, expected, whole, strict=True):
            size = math.isqrt(x // c)
            count = count_of(counts, (0,), x)
            root = math.sqrt(x)
            bias = PAPER_BIAS * math.log(x) ** -0.75
            rows.append(
                (
                    str(c),
                    power_of_ten(x),
                    str(size),
                    f"{model:.1f}",
                    f"{(size - model) / root:.5f}",
                    f"{((count - size) - (value - model)) / root:.5f}",
                    f"{(count - value) / root:.5f}",
                    f"{bias:.5f}",
                    f"{1 - bias:.5f}",
                )
            )
    return Table(
        title="k = 1: the n = c a^2 against the model, and the rest of B, rho_{1/2}",
        header=(
            "c",
            "x",
            "family",
            "model",
            "family excess/sqrt(x)",
            "rest excess/sqrt(x)",
            "whole excess/sqrt(x)",
            "0.786 (log x)^(-3/4)",
            "1 - that",
        ),
        rows=tuple(rows),
        notes=(
            "family: the n = c a^2 <= x, all in B; model: the sum of rho_{1/2}(c a^2) over them",
            "rest: (B - family) - (I_{0} - model); whole: B - I_{0}, I_{0} with rho_{1/2}",
            "0.786 (log x)^(-3/4): the paper repo's heuristic, given, not computed here",
            "9 a^2 and 49 a^2 are squares, so subsets of the family c = 1; nothing fitted",
        ),
    )


EXACT_UP_TO = 10**8


def _zero_checkpoints(counts: Counts, start: int) -> list[int]:
    """Return the run's checkpoints for {0} from start up, increasing.

    Args:
        counts: As read_counts returns.
        start: The least x.

    Returns:
        The x.

    Raises:
        ValueError: If there is none.
    """
    xs = sorted(x for (x, name) in counts if name == "0" and x >= start)
    if not xs:
        raise ValueError(f"the run has no count of {{0}} at x >= {start}")
    return xs


def sign_test(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = ((0,),),
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return R(x) = (B - I_{0}) (log x)^(3/4)/sqrt(x), rho_{1/2}, by decade on the run's grid.

    Args:
        counts: As read_counts returns; every checkpoint of {0} from 10^2.
        sets: Only {0}.
        xs: Ignored.

    Returns:
        One row per decade.

    Raises:
        ValueError: If a set other than {0} is given, or the run has no
            checkpoint from 10^2.
    """
    del xs
    if list(sets) != [(0,)]:
        raise ValueError(f"this table is for {{0}} only, got {list(sets)}")
    points = _zero_checkpoints(counts, 100)
    rows = []
    for d in signs.decades(points, [counts[(x, "0")] for x in points]):
        r, dev = d.r_values, d.deviations
        rows.append(
            (
                power_of_ten(d.low),
                str(d.points),
                str(d.negatives),
                str(d.last_negative or ""),
                f"{min(r):.4f}",
                f"{max(r):.4f}",
                f"{statistics.mean(r):.4f}",
                f"{statistics.median(r):.4f}",
                f"{min(dev):.4f}",
                f"{max(dev):.4f}",
                f"{statistics.mean(dev):.4f}",
                f"{statistics.median(dev):.4f}",
            )
        )
    return Table(
        title="R(x) = (B(x) - I_{0}(x)) (log x)^(3/4) / sqrt(x), rho_{1/2}, by decade",
        header=(
            "decade",
            "points",
            "B < I",
            "last B < I",
            "R min",
            "R max",
            "R mean",
            "R median",
            "D min",
            "D max",
            "D mean",
            "D median",
        ),
        rows=tuple(rows),
        notes=(
            "every checkpoint of the run in [10^d, 10^(d+1)); 10^12 joins the decade below",
            f"D = (R - kappa) (log x)^(3/4), kappa = {signs.KAPPA}: the paper repo's constant,"
            " given, not computed here",
            "B < I: checkpoints with B(x) < I_{0}(x); nothing fitted",
        ),
    )


def sign_exact(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = ((0,),),
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return the least of B(m) - I_{0}(m + 1) over every integer m, by decade, to EXACT_UP_TO.

    That decides the sign of B(x) - I_{0}(x) at every real x in [2,
    EXACT_UP_TO]. B comes from ``crosscheck.indicator``, checked first
    against the run's count at every checkpoint up to EXACT_UP_TO.

    Args:
        counts: As read_counts returns.
        sets: Only {0}.
        xs: Ignored.

    Returns:
        One row per decade of m.

    Raises:
        ValueError: If a set other than {0} is given, or the sieve
            disagrees with the run.
    """
    del xs
    if list(sets) != [(0,)]:
        raise ValueError(f"this table is for {{0}} only, got {list(sets)}")
    member = indicator(EXACT_UP_TO)
    totals = np.cumsum(member[1:], dtype=np.int64)
    checked = [x for x in _zero_checkpoints(counts, 1) if x <= EXACT_UP_TO]
    wrong = [x for x in checked if int(totals[x - 1]) != counts[(x, "0")]]
    if wrong:
        raise ValueError(f"the sieve disagrees with the run at x = {wrong[:5]}")
    rows = tuple(
        (
            str(m.low),
            str(m.high),
            f"{m.least:.4f}",
            str(m.at),
            str(m.negatives),
            str(m.last_negative or ""),
        )
        for m in signs.exact_margins(EXACT_UP_TO, member)
    )
    return Table(
        title="B(m) - I_{0}(m + 1), rho_{1/2}, its least over every integer m, by decade",
        header=("from m", "to m", "least", "at m", "below 0", "last below 0"),
        rows=rows,
        notes=(
            "B(x) - I_{0}(x) is least on [m, m+1) just before m + 1: so this decides every real x",
            f"B by crosscheck's numpy sieve, equal to the run's count at all {len(checked)}"
            f" checkpoints up to {EXACT_UP_TO}",
            "nothing fitted",
        ),
    )


def sign_zeros(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = ((0,),),
    xs: Sequence[int] = PAPER_XS,
) -> Table:
    """Return Z(x) = B - I_{0} - M(2) - J(x), rho_{1/2}, decade by decade on the run's grid.

    J is the paper repo's left-cut term (signs.left_cut, computed here);
    what is left should be the zeros' part, oscillating about 0.

    Args:
        counts: As read_counts returns; every checkpoint of {0} from 10^2.
        sets: Only {0}.
        xs: Ignored.

    Returns:
        One row per decade.

    Raises:
        ValueError: If a set other than {0} is given, or the run has no
            checkpoint from 10^2.
    """
    del xs
    if list(sets) != [(0,)]:
        raise ValueError(f"this table is for {{0}} only, got {list(sets)}")
    points = _zero_checkpoints(counts, 100)
    rows = []
    for d in signs.zero_decades(points, [counts[(x, "0")] for x in points]):
        z, s = d.z_values, d.scaled
        rows.append(
            (
                power_of_ten(d.low),
                str(len(z)),
                f"{min(z):.1f}",
                f"{max(z):.1f}",
                f"{statistics.mean(z):.1f}",
                f"{statistics.median(z):.1f}",
                f"{min(s):.4f}",
                f"{max(s):.4f}",
                f"{statistics.mean(s):.4f}",
                f"{statistics.median(s):.4f}",
                f"{sum(v > 0 for v in z) / len(z):.3f}",
            )
        )
    return Table(
        title="Z(x) = B(x) - I_{0}(x) - M(2) - J(x), rho_{1/2}, by decade",
        header=(
            "decade",
            "points",
            "Z min",
            "Z max",
            "Z mean",
            "Z median",
            "S min",
            "S max",
            "S mean",
            "S median",
            "Z > 0",
        ),
        rows=tuple(rows),
        notes=(
            "J(x) = (1/(pi sqrt 2)) int_{1/4}^{1/2} x^s |F(s)|/s ds, the paper repo's left-cut"
            " term, computed here (Gauss, 32 nodes a piece; tanh-sinh agrees to 1e-15)",
            f"M(2) = {signs.model_count_at_two():.12f}, so I_{{0}} = M(x) - M(2);"
            " S = Z (log x)^(3/2) / sqrt(x); Z > 0: the fraction of checkpoints",
            "every checkpoint in [10^d, 10^(d+1)), 10^12 with the decade below; nothing fitted",
        ),
    )


ENDPOINT_LATEX = (
    "$H$",
    "$x$",
    "$B_H(x)$",
    "$I_H[\\rho_{1/3}]$",
    "$I_H[\\rho_{1/2}]$",
    "$B_H/I_H[\\rho_{1/3}] - 1$",
    "$B_H/I_H[\\rho_{1/2}] - 1$",
    "residual, $\\rho_{1/3}$",
    "residual, $\\rho_{1/2}$",
)
SHARE_LATEX = (
    "$H$",
    "$x$",
    "$B_H(x)$",
    "$B_H - I_H[\\rho_{1/3}]$",
    "$I_H[\\rho_{1/2}] - I_H[\\rho_{1/3}]$",
    "share",
    "residual, $\\rho_{1/2}$",
)

TWO_ADIC_LATEX = (
    "$H$",
    "$x$",
    "$B_H(x)$",
    "$I_H$",
    "$I_H$, cap 20",
    "change",
    "$I_H$, cap 30",
    "change",
    "residual",
    "residual, cap 20",
    "residual, cap 30",
)
ROOT_X_LATEX = (
    "$H$",
    "$x$",
    "$B_H(x)$",
    "$(B_H - I_H[\\rho_{1/3}])/\\sqrt{x}$",
    "$(B_H - I_H[\\rho_{1/2}])/\\sqrt{x}$",
)

PAIRS_ROOT_X_LATEX = (
    "$H$",
    "$h$",
    "$h \\in \\mathbb{B}$",
    "$h = m^2, 2m^2$",
    "$x$",
    "$B_H(x)$",
    "$I_H[\\rho_{1/2}]$",
    "$(B_H - I_H)/\\sqrt{x}$",
    "$\\times \\sqrt{h}$",
    "$\\sqrt{I_H/x}$",
)

SQUAREFREE_LATEX = (
    "$h$",
    "$c(h)$",
    "$h \\in \\mathbb{B}$",
    "$x$",
    "$(B_H - I_H)/\\sqrt{x}$",
    "$\\times \\sqrt{c}$",
    "noise $\\times \\sqrt{c}$",
    "noise",
)
FAMILY_LATEX = (
    "$h$",
    "$c(h)$",
    "$x$",
    "family",
    "model",
    "family excess",
    "per $\\sqrt{x/c}$",
    "$B_H - I_H$",
    "ratio",
)

SINGLE_FAMILY_LATEX = (
    "$c$",
    "$x$",
    "family",
    "model",
    "family",
    "rest",
    "$B - I_{0}$",
    "$0.786 (\\log x)^{-3/4}$",
    "$1 - $ that",
)

SIGN_TEST_LATEX = (
    "decade",
    "points",
    "$B < I$",
    "last",
    "$R$ min",
    "$R$ max",
    "$R$ mean",
    "$R$ median",
    "$D$ min",
    "$D$ max",
    "$D$ mean",
    "$D$ median",
)
SIGN_EXACT_LATEX = ("from $m$", "to $m$", "least", "at $m$", "below 0", "last")

SIGN_ZEROS_LATEX = (
    "decade",
    "points",
    "$Z$ min",
    "$Z$ max",
    "$Z$ mean",
    "$Z$ median",
    "$S$ min",
    "$S$ max",
    "$S$ mean",
    "$S$ median",
    "$Z > 0$",
)

RESIDUALS_LATEX = ("$H$", "$x$", "$B_H(x)$", "$I_H(x)$", "$B_H/I_H$", "$(B_H - I_H)/\\sqrt{I_H}$")

PAIRS_LATEX = (
    "$h$",
    "$x$",
    "$\\sigma(h)$",
    "$\\Delta D$",
    "$\\Delta E$",
    "observed",
    "first",
    "second",
    "integral",
    "noise",
)
PAIRS_SUMMARY_LATEX = (
    "$x$",
    "observed",
    "first",
    "second",
    "integral",
    "obs.$-$first",
    "obs.$-$second",
    "obs.$-$integral",
    "noise",
    "largest $h$",
    "its value",
)
SPLIT_LATEX = (
    "$h$",
    "$x$",
    "$\\sigma(h)-1$",
    "$\\Delta D$",
    "observed",
    "$\\Delta E$",
    "integral",
    "noise",
)
REFLECTION_LATEX = (
    "$x$",
    "observed",
    "$\\mathfrak{S}$ ratio",
    "first",
    "second",
    "integral",
    "noise",
)

TABLES = {
    "main-terms": (main_terms, MAIN_TERMS_LATEX),
    "refined": (refined, REFINED_LATEX),
    "refined-half": (refined_half, REFINED_LATEX),
    "refined-excess": (refined_excess, REFINED_EXCESS_LATEX),
    "pairs": (pairs, PAIRS_LATEX),
    "pairs-summary": (pairs_summary, PAIRS_SUMMARY_LATEX),
    "split-pairs": (split_pairs, SPLIT_LATEX),
    "reflection": (reflection, REFLECTION_LATEX),
    "pairs-half": (_with_half(pairs), PAIRS_LATEX),
    "pairs-summary-half": (_with_half(pairs_summary), PAIRS_SUMMARY_LATEX),
    "split-pairs-half": (_with_half(split_pairs), SPLIT_LATEX),
    "reflection-half": (_with_half(reflection), REFLECTION_LATEX),
    "pairs-paper": (pairs_paper, PAIRS_PAPER_LATEX),
    "residuals": (residuals, RESIDUALS_LATEX),
    "endpoint": (endpoint, ENDPOINT_LATEX),
    "endpoint-share": (endpoint_share, SHARE_LATEX),
    "two-adic-cap": (two_adic_cap, TWO_ADIC_LATEX),
    "excess-root-x": (excess_over_root_x, ROOT_X_LATEX),
    "pairs-root-x": (pairs_root_x, PAIRS_ROOT_X_LATEX),
    "pairs-squarefree": (pairs_squarefree, SQUAREFREE_LATEX),
    "pair-families": (pair_families, FAMILY_LATEX),
    "single-families": (single_families, SINGLE_FAMILY_LATEX),
    "sign-test": (sign_test, SIGN_TEST_LATEX),
    "sign-exact": (sign_exact, SIGN_EXACT_LATEX),
    "sign-zeros": (sign_zeros, SIGN_ZEROS_LATEX),
}
DEFAULT_SETS = {
    "main-terms": MAIN_TERM_SETS,
    "refined": REFINED_SETS,
    "refined-half": REFINED_SETS,
    "refined-excess": REFINED_SETS,
    "pairs": PAIR_SETS,
    "pairs-summary": PAIR_SETS,
    "split-pairs": SPLIT_SETS,
    "reflection": REFLECTION_SETS,
    "pairs-half": PAIR_SETS,
    "pairs-summary-half": PAIR_SETS,
    "split-pairs-half": SPLIT_SETS,
    "reflection-half": REFLECTION_SETS,
    "pairs-paper": PAPER_PAIRS,
    "residuals": MAIN_TERM_SETS,
    "endpoint": MAIN_TERM_SETS,
    "endpoint-share": MAIN_TERM_SETS,
    "two-adic-cap": TWO_ADIC_SETS,
    "excess-root-x": ROOT_X_SETS,
    "pairs-root-x": PAIR_SETS,
    "pairs-squarefree": PAIR_SETS,
    "pair-families": FAMILY_SETS,
    "single-families": ((0,),),
    "sign-test": ((0,),),
    "sign-exact": ((0,),),
    "sign-zeros": ((0,),),
}
