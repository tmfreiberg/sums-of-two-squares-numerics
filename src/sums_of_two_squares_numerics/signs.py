"""The sign of B(x) - I_{0}(x), I_{0} the integral of rho_{1/2}, exactly and on a grid.

Exactly: B(x) - I_{0}(x) is least on [m, m + 1) just before x reaches
m + 1, so B(m) - I_{0}(m + 1) for every integer m decides the sign at
every real x. B comes from ``crosscheck.indicator``, the numpy sieve
that is the counter's second method; ``exact_margins`` runs the test
decade by decade.

On a grid: a run's checkpoints, R(x) = (B(x) - I_{0}(x)) (log x)^(3/4) /
sqrt(x), against the constant KAPPA given by the paper repo (not computed
here), and (R - KAPPA) (log x)^(3/4).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sums_of_two_squares_numerics.crosscheck import indicator
from sums_of_two_squares_numerics.integrals import HALF, _weight_and_sigma

KAPPA = 0.785944
SIGN_NODES = 32
CHUNK = 10**6

type Bools = npt.NDArray[np.bool_]
type Floats = npt.NDArray[np.float64]


def _integral_at(xs: Floats) -> Floats:
    """Return I_{0}(x) with rho_{1/2} at each x (at least 2), on SIGN_NODES nodes a piece.

    Args:
        xs: The x.

    Returns:
        I_{0}(x).
    """
    weight, sigma = _weight_and_sigma(1.0, 1, SIGN_NODES, HALF)
    w, s = weight.ravel(), sigma.ravel()
    start = float(np.sum(w * np.power(2.0, 1 - s) / (1 - s)))
    values = np.exp(np.outer(np.log(xs), 1 - s)) @ (w / (1 - s)) - start
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class Margin:
    """The least of B(m) - I_{0}(m + 1) over the integers m in one range.

    Attributes:
        low: The first m.
        high: The last m.
        least: The least value; below 0 means B < I_{0} just before m + 1.
        at: An m where it is least.
        negatives: How many m have it below 0.
        last_negative: The last such m, or None.
    """

    low: int
    high: int
    least: float
    at: int
    negatives: int
    last_negative: int | None


def exact_margins(n: int, member: Bools | None = None) -> list[Margin]:
    """Return the margins on [2, 9], [10, 99], [100, 999], ... up to m = n - 1.

    Args:
        n: The x up to which every real x is decided, at least 3.
        member: ``crosscheck.indicator(n)``, if already computed.

    Returns:
        One Margin per decade of m (the first from m = 2).

    Raises:
        ValueError: If n is below 3.
    """
    if n < 3:
        raise ValueError(f"n must be at least 3, got {n}")
    inb = indicator(n) if member is None else member
    counts = np.cumsum(inb[1:], dtype=np.int64)  # counts[m - 1] = B(m), n from 1
    out = []
    low = 2
    while low <= n - 1:
        high = min(9 if low == 2 else 10 * low - 1, n - 1)
        least, at, negatives, last = math.inf, low, 0, None
        for start in range(low, high + 1, CHUNK):
            ms = np.arange(start, min(start + CHUNK, high + 1), dtype=np.int64)
            gap = counts[ms - 1] - _integral_at((ms + 1).astype(np.float64))
            k = int(np.argmin(gap))
            if gap[k] < least:
                least, at = float(gap[k]), int(ms[k])
            below = np.nonzero(gap < 0)[0]
            negatives += int(below.size)
            if below.size:
                last = int(ms[below[-1]])
        out.append(Margin(low, high, least, at, negatives, last))
        low = high + 1
    return out


@dataclass(frozen=True)
class Decade:
    """R(x) on a run's checkpoints in one decade [10^d, 10^(d+1)).

    Attributes:
        low: 10^d.
        points: How many checkpoints.
        negatives: How many have B < I_{0}.
        last_negative: The last such x, or None.
        r_values: R at each checkpoint.
        deviations: (R - KAPPA) (log x)^(3/4) at each.
    """

    low: int
    points: int
    negatives: int
    last_negative: int | None
    r_values: tuple[float, ...]
    deviations: tuple[float, ...]


def decades(xs: Sequence[int], counts: Sequence[int]) -> list[Decade]:
    """Return R(x) and the signs of B - I_{0} decade by decade (10^12 joins the last).

    Args:
        xs: The checkpoints, increasing, each at least 10.
        counts: B(x) at each.

    Returns:
        One Decade per decade that has a checkpoint.
    """
    values = _integral_at(np.array(xs, dtype=np.float64))
    top = math.floor(math.log10(xs[-1]))
    groups: dict[int, list[int]] = {}
    for i, x in enumerate(xs):
        d = min(len(str(x)) - 1, top - 1 if x == 10**top else top)
        groups.setdefault(d, []).append(i)
    out = []
    for d in sorted(groups):
        r_values, deviations, negative = [], [], []
        for i in groups[d]:
            x, excess = xs[i], counts[i] - float(values[i])
            scale = math.log(x) ** 0.75
            r = excess * scale / math.sqrt(x)
            r_values.append(r)
            deviations.append((r - KAPPA) * scale)
            if excess < 0:
                negative.append(x)
        out.append(
            Decade(
                10**d,
                len(groups[d]),
                len(negative),
                negative[-1] if negative else None,
                tuple(r_values),
                tuple(deviations),
            )
        )
    return out
