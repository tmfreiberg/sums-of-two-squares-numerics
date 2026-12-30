"""Figures for the paper, each drawn from a finished run's stored counts.

residuals: (B_H(x) - I_H(x)) / sqrt(I_H(x)) against x, one panel per set,
every checkpoint from 10^3 up. The residual is in units of the Poisson
scale sqrt(I_H); a dotted line marks 0. Panels share both axes so the
sets can be compared at a glance.

ratios: B_H(x)/I_H(x) - 1 against x, the same panels, on a logarithmic y
axis when every value is positive (a linear one, with 0 marked, if not).

The figure is a static image (PDF for the paper, PNG to look at): one
series per panel, so no legend; the panel's title names the set. Colours
are the first categorical slot of a validated palette and two text inks
on white; nothing depends on colour alone. How a file was made (the
command, the commit, the checksum of the counts) goes in its metadata,
not on the image: the PDF's Subject, the PNG's Description.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
from matplotlib.transforms import blended_transform_factory

from sums_of_two_squares_numerics.integrals import THIRD
from sums_of_two_squares_numerics.runs import set_name
from sums_of_two_squares_numerics.signs import KAPPA, left_cut, model_count_at_two
from sums_of_two_squares_numerics.tables import MAIN_TERM_SETS, Counts, Residuals, residuals_of

SERIES = "#257de0"
SECOND = "#f47230"
RATIO_LINEAR_BELOW = 1e-7
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
COLUMNS = 4


def _small_multiples(
    data: Sequence[Residuals],
    values: Callable[[Residuals], Sequence[float]],
    label: str,
    half: Sequence[Residuals] | None = None,
    linear_below: float | None = None,
) -> Figure:
    """Draw one quantity of each set in a panel of its own, axes shared.

    The x axis is logarithmic. The y axis is logarithmic too when every
    value is positive; otherwise it is linear, with a dotted line at 0.
    With half, each panel draws the quantity with rho_{1/3} (blue) and
    with rho_{1/2} (orange), and a legend names them.

    Args:
        data: The residuals, one per set, in panel order.
        values: What to draw of each set, one value per checkpoint.
        label: The y axis's label, in matplotlib's mathtext.
        half: The same sets' residuals with rho_{1/2}, or None.
        linear_below: If given, and not every value is positive, the y
            axis is symmetric-log, linear within this distance of 0: a
            choice of display, which values of either sign that span many
            decades need.

    Returns:
        The figure, not yet saved.

    Raises:
        ValueError: If there is no set to draw.
    """
    if not data:
        raise ValueError("no set to draw")
    if half is not None and [h.h_set for h in half] != [d.h_set for d in data]:
        raise ValueError("the rho_{1/2} residuals must be of the same sets, in order")
    series = [values(item) for item in data]
    seconds = [values(item) for item in half] if half is not None else []
    logarithmic = all(v > 0 for vs in series + seconds for v in vs)
    rows = math.ceil(len(data) / COLUMNS)
    columns = min(COLUMNS, len(data))
    figure = Figure(figsize=(2.2 * columns + 0.6, 1.9 * rows + 0.7))
    axes = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False)
    exponents = sorted({round(math.log10(x)) for d in data for x in d.xs})
    for index, panel in enumerate(axes.flat):
        if index >= len(data):
            panel.set_visible(False)
            continue
        item = data[index]
        if not logarithmic:
            panel.axhline(0, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
        panel.plot(item.xs, series[index], color=SERIES, linewidth=1.5, zorder=2)
        if half is not None:
            panel.plot(half[index].xs, seconds[index], color=SECOND, linewidth=1.5, zorder=3)
        panel.set_xscale("log")
        if logarithmic:
            panel.set_yscale("log")
        elif linear_below is not None:
            panel.set_yscale("symlog", linthresh=linear_below)
            top = math.ceil(math.log10(max(abs(v) for vs in series + seconds for v in vs)))
            low = round(math.log10(linear_below))
            marks = [10.0**e for e in range(low, top + 1, 2)]
            panel.yaxis.set_major_locator(FixedLocator([-m for m in marks[::-1]] + [0.0] + marks))
        panel.set_title(
            "$H = \\{" + ", ".join(set_name(item.h_set).split()) + "\\}$", color=TEXT, fontsize=9
        )
        panel.grid(True, color=GRID, linewidth=0.6)
        panel.set_axisbelow(True)
        panel.xaxis.set_major_locator(FixedLocator([10.0**e for e in exponents if e % 3 == 0]))
        panel.xaxis.set_minor_locator(NullLocator())
        panel.yaxis.set_minor_locator(NullLocator())
        panel.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8, length=3)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            panel.spines[side].set_color(MUTED)
    figure.supxlabel("$x$", color=TEXT, fontsize=9)
    figure.supylabel(label, color=TEXT, fontsize=9)
    if half is None:
        figure.tight_layout()
        return figure
    figure.legend(
        handles=[
            Line2D([], [], color=SERIES, linewidth=1.5, label="$\\rho = \\rho_{1/3}$"),
            Line2D([], [], color=SECOND, linewidth=1.5, label="$\\rho = \\rho_{1/2}$"),
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=8,
        labelcolor=TEXT,
    )
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.3 / figure.get_figheight()))
    return figure


def residual_figure(data: Sequence[Residuals], half: Sequence[Residuals] | None = None) -> Figure:
    """Draw (B_H - I_H)/sqrt(I_H) of each set in a panel of its own.

    Args:
        data: The residuals, one per set, in panel order.
        half: The same with rho_{1/2}, drawn beside them; or None.

    Returns:
        The figure, not yet saved.

    Raises ValueError, from ``_small_multiples``, if there is no set.

    Example:
        >>> from sums_of_two_squares_numerics.tables import Residuals
        >>> one = Residuals((0, 1), (1000, 10000), (130, 1100), (121.0, 1100.0))
        >>> len(residual_figure([one]).axes)
        1
    """
    return _small_multiples(
        data, lambda item: item.normalised(), "$(B_H(x) - I_H(x))\\,/\\sqrt{I_H(x)}$", half
    )


def ratio_figure(data: Sequence[Residuals], half: Sequence[Residuals] | None = None) -> Figure:
    """Draw B_H/I_H - 1 of each set in a panel of its own.

    On a logarithmic y axis when every value is positive, as it is in the
    run to 10^12 with rho_{1/3}; a power of x then shows as a straight line.
    Otherwise (rho_{1/2} goes below 0) it is symmetric-log, linear within
    RATIO_LINEAR_BELOW of 0.

    Args:
        data: The residuals, one per set, in panel order.
        half: The same with rho_{1/2}, drawn beside them; or None.

    Returns:
        The figure, not yet saved.

    Raises ValueError, from ``_small_multiples``, if there is no set.

    Example:
        >>> from sums_of_two_squares_numerics.tables import Residuals
        >>> one = Residuals((0, 1), (1000, 10000), (130, 1110), (121.0, 1100.0))
        >>> ratio_figure([one]).axes[0].get_yscale()
        'log'
    """
    return _small_multiples(
        data, lambda item: item.relative(), "$B_H(x)/I_H(x) - 1$", half, RATIO_LINEAR_BELOW
    )


def sign_figure(data: Sequence[Residuals], half: Sequence[Residuals] | None = None) -> Figure:
    """Draw R(x) = (B - I_{0}) (log x)^(3/4) / sqrt(x) with rho_{1/2} against x, and KAPPA.

    Args:
        data: Ignored (rho_{1/3}); the figure is of half.
        half: The residuals of {0} with rho_{1/2}.

    Returns:
        The figure, not yet saved.

    Raises:
        ValueError: If half is not the residuals of {0} alone.
    """
    del data
    if half is None or [item.h_set for item in half] != [(0,)]:
        raise ValueError("the sign figure takes the residuals of {0} with rho_{1/2}")
    item = half[0]
    r_values = [
        (b - i) * math.log(x) ** 0.75 / math.sqrt(x)
        for x, b, i in zip(item.xs, item.counts, item.integrals, strict=True)
    ]
    figure = Figure(figsize=(7.0, 3.2))
    panel = figure.subplots()
    panel.axhline(KAPPA, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
    panel.plot(item.xs, r_values, color=SERIES, linewidth=1.0, zorder=2)
    panel.set_xscale("log")
    panel.text(
        1.01,
        KAPPA,
        f"$\\kappa = {KAPPA}$",
        transform=blended_transform_factory(panel.transAxes, panel.transData),
        color=MUTED,
        fontsize=8,
        va="center",
        ha="left",
    )
    panel.set_xlabel("$x$", color=TEXT, fontsize=9)
    panel.set_ylabel("$(B(x) - I_{0}(x))\\,(\\log x)^{3/4} / \\sqrt{x}$", color=TEXT, fontsize=9)
    panel.grid(True, color=GRID, linewidth=0.6)
    panel.set_axisbelow(True)
    panel.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8, length=3)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color(MUTED)
    figure.tight_layout()
    return figure


def zeros_figure(data: Sequence[Residuals], half: Sequence[Residuals] | None = None) -> Figure:
    """Draw Z(x) (log x)^(3/2) / sqrt(x), Z = B - I_{0} - M(2) - J, against x, with 0.

    Args:
        data: Ignored (rho_{1/3}); the figure is of half.
        half: The residuals of {0} with rho_{1/2}.

    Returns:
        The figure, not yet saved.

    Raises:
        ValueError: If half is not the residuals of {0} alone.
    """
    del data
    if half is None or [item.h_set for item in half] != [(0,)]:
        raise ValueError("the zeros figure takes the residuals of {0} with rho_{1/2}")
    item = half[0]
    cut = left_cut([float(x) for x in item.xs])
    at_two = model_count_at_two()
    scaled = [
        (b - i - at_two - float(j)) * math.log(x) ** 1.5 / math.sqrt(x)
        for x, b, i, j in zip(item.xs, item.counts, item.integrals, cut, strict=True)
    ]
    figure = Figure(figsize=(7.0, 3.2))
    panel = figure.subplots()
    panel.axhline(0, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
    panel.plot(item.xs, scaled, color=SERIES, linewidth=1.0, zorder=2)
    panel.set_xscale("log")
    panel.set_xlabel("$x$", color=TEXT, fontsize=9)
    panel.set_ylabel("$Z(x)\\,(\\log x)^{3/2} / \\sqrt{x}$", color=TEXT, fontsize=9)
    panel.grid(True, color=GRID, linewidth=0.6)
    panel.set_axisbelow(True)
    panel.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8, length=3)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color(MUTED)
    figure.tight_layout()
    return figure


FIGURES = {
    "residuals": residual_figure,
    "ratios": ratio_figure,
    "residuals-endpoint": residual_figure,
    "ratios-endpoint": ratio_figure,
    "sign": sign_figure,
    "zeros": zeros_figure,
}
WITH_HALF = frozenset({"residuals-endpoint", "ratios-endpoint", "sign", "zeros"})


def residuals(
    counts: Counts,
    sets: Sequence[tuple[int, ...]] = MAIN_TERM_SETS,
    endpoint: Fraction = THIRD,
) -> list[Residuals]:
    """Return the residuals of each set, ready to draw.

    Raises ValueError, from ``tables.residuals_of``, if the run has no count
    of a set from 10^3 up.

    Args:
        counts: As read_counts returns.
        sets: The sets H.
        endpoint: 1/3 (rho) or 1/2 (rho_{1/2}).

    Returns:
        One Residuals per set.
    """
    return [residuals_of(counts, tuple(h_set), endpoint=endpoint) for h_set in sets]


def save(figure: Figure, path: Path, provenance: str = "") -> None:
    """Save a figure as its suffix says (.pdf or .png), with no date in it.

    Args:
        figure: The figure.
        path: The file; replaced if it exists.
        provenance: How it was made, for the file's metadata.

    Raises:
        ValueError: If the suffix is not .pdf or .png.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        figure.savefig(
            path, metadata={"CreationDate": None, "ModDate": None, "Subject": provenance}
        )
    elif suffix == ".png":
        figure.savefig(path, dpi=200, metadata={"Description": provenance})
    else:
        raise ValueError(f"a figure is saved as .pdf or .png, not {path.name}")
