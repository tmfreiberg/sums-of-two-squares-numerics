"""Predictions for the counts of n + H in B restricted to valuation classes.

Fix a prime p, a cap and a vector V = (v_1, ..., v_k). The class C is the
set of n with min(nu_p(n + h_j), cap) = v_j for every j, the classes the
counter's histograms tally. The refined model (the paper's Section on the
tilted series) restricts the local factor at p to the class: on it each
weight w_p(x + h_j; u_j) = c_p(u_j) p^(u_j nu_p(x + h_j)), so

    S_p(H; u; V) = integral over {x in Z_p : x in C, x + h_j in S_p}
                   of prod_j c_p(u_j) p^(u_j nu_p(x + h_j)),

and the prediction is

    I_H(x; C) = integral over 2 <= t <= x and [0, 1/3]^k of
                S_p(H; u; V) prod_{q != p} S_q(H; u) t^(-sum u)
                prod_j (1 - u_j) g(u_j).

The classes partition Z_p, so the S_p(H; u; V) add up to S_p(H; u) and
the I_H(x; C) to I_H(x). The frozen conjecture predicts the share of C as
S_p(H; 0; V) / S_p(H; 0), whatever x; the refined one tilts it, deeper
classes up, by a factor that tends to 1 like 1/log x.

Ported from the paper repo's notes/valuation-class-predictions.py, with
two changes: the classes are capped as the histograms are, the top class
holding every valuation from the cap up, summed in closed form rather
than cut at a fixed depth; and S(H; u) is that of the tilted module.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sums_of_two_squares_numerics.integrals import DEFAULT_NODES, _t_integral, nodes
from sums_of_two_squares_numerics.series import final_balls
from sums_of_two_squares_numerics.tilted import Floats, _along, _ball_weight, _c, series_grid

Vector = tuple[int, ...]


def _lambda(p: int, v: int) -> float:
    """Return the Haar measure of {y in S_p : nu_p(y) = v}.

    Args:
        p: A prime.
        v: A valuation, at least 0.

    Returns:
        2^(-v-2) at 2; 0 at p = 3 mod 4 and v odd; else p^(-v) (1 - 1/p).
    """
    if p == 2:
        return 2.0 ** (-v - 2)
    if p % 4 == 3 and v % 2:
        return 0.0
    return float(p) ** -v * (1 - 1 / p)


def class_factors(h_set: Sequence[int], p: int, cap: int, u: Floats) -> dict[Vector, Floats]:
    """Return S_p(H; u; V) on the tensor grid u^k for every class V.

    A final ball (series.final_balls) fixes the valuation of every element
    but at most one. That one runs over v >= m, the ball's depth: each v
    below the cap is a class of its own, with measure lambda_p(v) and weight
    c_p(u) p^(u v); the rest go to the class at the cap, summed in closed
    form. Classes of measure 0 are left out.

    Args:
        h_set: The set H, distinct integers, increasing.
        p: A prime.
        cap: The cap on each valuation, at least 1.
        u: The nodes along each axis.

    Returns:
        For each class, an array with one axis per element of H.

    Raises:
        ValueError: If cap is below 1. Also, from ``final_balls``, if p is
            not prime.

    Example:
        >>> f = class_factors([0], 2, 3, np.array([0.0]))
        >>> {v: round(float(a[0]), 6) for v, a in sorted(f.items())}
        {(0,): 0.5, (1,): 0.25, (2,): 0.125, (3,): 0.125}
    """
    if cap < 1:
        raise ValueError(f"the cap must be at least 1, got {cap}")
    hs = tuple(h_set)
    k = len(hs)
    out: dict[Vector, Floats] = {}

    def add(vector: Vector, term: Floats) -> None:
        out[vector] = (
            out[vector] + term if vector in out else np.broadcast_to(term, (u.size,) * k).copy()
        )

    for m, parts in final_balls(hs, p):
        fixed: Floats | float = 1.0
        known = [0] * k
        loose = None
        for j, (undecided, v) in enumerate(parts):
            if undecided:
                loose = j
                continue
            known[j] = min(v, cap)
            fixed = fixed * _along(_c(p, u) * np.power(float(p), u * v), j, k)
        if loose is None:
            add(tuple(known), np.asarray(fixed * float(p) ** -m))
            continue
        for v in range(m, cap):
            measure = _lambda(p, v)
            if measure:
                known[loose] = v
                weight = measure * _c(p, u) * np.power(float(p), u * v)
                add(tuple(known), np.asarray(fixed * _along(weight, loose, k)))
        known[loose] = cap
        add(tuple(known), np.asarray(fixed * _along(_ball_weight(p, max(m, cap), u), loose, k)))
    return out


@dataclass(frozen=True)
class ClassPrediction:
    """The predictions for one valuation class.

    Attributes:
        vector: V, the capped valuations of n + h_j in the order of H.
        frozen: The frozen conjecture's share of the class.
        counts: I_H(x; C), one per x.
        totals: I_H(x), one per x, the same for every class.
    """

    vector: Vector
    frozen: float
    counts: tuple[float, ...]
    totals: tuple[float, ...]

    def tilts(self) -> tuple[float, ...]:
        """Return the predicted share over the frozen share, one per x.

        Returns:
            I_H(x; C) / I_H(x) / frozen share; the frozen conjecture says 1.
        """
        return tuple(c / t / self.frozen for c, t in zip(self.counts, self.totals, strict=True))


def class_predictions(
    h_set: Sequence[int], p: int, cap: int, xs: Sequence[float], n: int = DEFAULT_NODES
) -> list[ClassPrediction]:
    """Return the predicted count and tilt of every valuation class at p.

    Args:
        h_set: The set H, distinct integers, increasing.
        p: A prime.
        cap: The cap on each valuation, as in the histograms (10 at 2, 6
            at 3 and 5).
        xs: The x, each at least 2.
        n: Gauss--Legendre nodes along each axis.

    Returns:
        One prediction per class of positive measure, by vector.

    Raises ValueError, from ``class_factors`` or ``series_grid``, if H, p or
    the cap is not valid.

    Example:
        >>> rows = class_predictions([0, 1], 3, 6, [1e9])
        >>> [(r.vector, round(r.tilts()[0], 5)) for r in rows[:2]]
        [((0, 0), 0.97717), ((0, 2), 1.03516)]
    """
    grid = nodes(n)
    u = np.array([float(a) for a in grid.u])
    w = np.array([float(b) for b in grid.weights]) * (1 - u)
    hs = tuple(h_set)
    k = len(hs)
    factors = class_factors(hs, p, cap, u)
    local = sum(factors.values())
    rest = series_grid(hs, u) / local
    sigma: Floats | float = 0.0
    weights: Floats | float = 1.0
    for j in range(k):
        sigma = sigma + _along(u, j, k)
        weights = weights * _along(w, j, k)
    kernels = [np.asarray(weights * _t_integral(np.asarray(sigma), x) * rest) for x in xs]
    totals = tuple(float(np.sum(kernel * local)) for kernel in kernels)
    at_zero = {v: float(a.flat[0]) for v, a in class_factors(hs, p, cap, np.zeros(1)).items()}
    density = sum(at_zero.values())
    return [
        ClassPrediction(
            vector=vector,
            frozen=at_zero[vector] / density,
            counts=tuple(float(np.sum(kernel * factor)) for kernel in kernels),
            totals=totals,
        )
        for vector, factor in sorted(factors.items())
    ]
