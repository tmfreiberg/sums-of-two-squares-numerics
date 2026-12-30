"""Figures for the paper, each drawn from a finished run's stored counts.

residuals: (B_H(x) - I_H(x)) / sqrt(I_H(x)) against x, one panel per set,
every checkpoint from 10^3 up. The residual is in units of the Poisson
scale sqrt(I_H); a dotted line marks 0. Panels share both axes so the
sets can be compared at a glance.

The figure is a static image (PDF for the paper, PNG to look at): one
series per panel, so no legend; the panel's title names the set. Colours
are the first categorical slot of a validated palette and two text inks
on white; nothing depends on colour alone. How a file was made (the
command, the commit, the checksum of the counts) goes in its metadata,
not on the image: the PDF's Subject, the PNG's Description.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, NullLocator

from sums_of_two_squares_numerics.runs import set_name
from sums_of_two_squares_numerics.tables import MAIN_TERM_SETS, Counts, Residuals, residuals_of

SERIES = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
COLUMNS = 4


def residual_figure(data: Sequence[Residuals]) -> Figure:
    """Draw the residuals of each set in a panel of its own.

    Args:
        data: The residuals, one per set, in panel order.

    Returns:
        The figure, not yet saved.

    Raises:
        ValueError: If there is no set to draw.

    Example:
        >>> from sums_of_two_squares_numerics.tables import Residuals
        >>> one = Residuals((0, 1), (1000, 10000), (130, 1100), (121.0, 1100.0))
        >>> len(residual_figure([one]).axes)
        1
    """
    if not data:
        raise ValueError("no set to draw")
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
        panel.axhline(0, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
        panel.plot(item.xs, item.normalised(), color=SERIES, linewidth=1.5, zorder=2)
        panel.set_xscale("log")
        panel.set_title(
            "$H = \\{" + ", ".join(set_name(item.h_set).split()) + "\\}$", color=TEXT, fontsize=9
        )
        panel.grid(True, color=GRID, linewidth=0.6)
        panel.set_axisbelow(True)
        panel.xaxis.set_major_locator(FixedLocator([10.0**e for e in exponents if e % 3 == 0]))
        panel.xaxis.set_minor_locator(NullLocator())
        panel.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=8, length=3)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            panel.spines[side].set_color(MUTED)
    figure.supxlabel("$x$", color=TEXT, fontsize=9)
    figure.supylabel("$(B_H(x) - I_H(x))\\,/\\sqrt{I_H(x)}$", color=TEXT, fontsize=9)
    figure.tight_layout()
    return figure


def residuals(counts: Counts, sets: Sequence[tuple[int, ...]] = MAIN_TERM_SETS) -> list[Residuals]:
    """Return the residuals of each set, ready to draw.

    Raises ValueError, from ``tables.residuals_of``, if the run has no count
    of a set from 10^3 up.

    Args:
        counts: As read_counts returns.
        sets: The sets H.

    Returns:
        One Residuals per set.
    """
    return [residuals_of(counts, tuple(h_set)) for h_set in sets]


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
