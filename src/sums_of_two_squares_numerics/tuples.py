"""Sets H as k-tuples: normal forms, equivalence, enumeration of admissible sets.

Three moves change H without changing the problem much. A translation
H + t leaves B_H(x) the same up to O(1) and S(H) the same. A dilation
qH by a prime q = 1 mod 4 leaves S(H) the same: q is a unit at every other
prime, and multiplying by a unit 1 mod 4 maps each S_p onto itself; at q
every factor is 1. A reflection -H leaves the factors at odd primes the
same but NOT the factor at 2, since -1 is not in S_2: {0, 1, 4} and
{0, 3, 4} differ there by 3/2. So ``canonical`` takes reflection as an
option, off by default.

This module enumerates and classifies sets only; admissibility comes from
``local``, counts from ``reference``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from functools import reduce
from itertools import combinations
from math import gcd

from sums_of_two_squares_numerics.arith import factorize
from sums_of_two_squares_numerics.local import as_tuple, is_admissible


def normalize(h_set: Iterable[int]) -> tuple[int, ...]:
    """Translate H so that its least element is 0.

    Raises ValueError, from ``as_tuple``, if H is empty or repeats an element.

    Args:
        h_set: The set H, distinct integers.

    Returns:
        The translate, increasing, starting at 0.

    Example:
        >>> normalize([7, 3, 4])
        (0, 1, 4)
    """
    hs = as_tuple(h_set)
    return tuple(h - hs[0] for h in hs)


def reflect(h_set: Iterable[int]) -> tuple[int, ...]:
    """Return -H, normalized.

    Raises ValueError, from ``as_tuple``, if H is empty or repeats an element.

    Args:
        h_set: The set H, distinct integers.

    Returns:
        The normal form of -H.

    Example:
        >>> reflect([0, 1, 4])
        (0, 3, 4)
    """
    return normalize(-h for h in as_tuple(h_set))


def split_one_mod_four(g: int) -> int:
    """Return the part of g made of primes 1 mod 4.

    Raises ValueError, from ``factorize``, if g is less than 1.

    Args:
        g: A positive integer.

    Returns:
        The product of p^e over the p^e exactly dividing g with p = 1 mod 4.

    Example:
        >>> split_one_mod_four(2 * 3 * 5 * 5 * 13)
        325
    """
    part = 1
    for p, e in factorize(g).items():
        if p % 4 == 1:
            part *= p**e
    return part


def canonical(h_set: Iterable[int], *, reflection: bool = False) -> tuple[int, ...]:
    """Return a normal form of H under translation, dilation and, as asked, reflection.

    Raises ValueError, from ``as_tuple``, if H is empty or repeats an element.

    The set is translated to start at 0, then divided by the part of the gcd
    of its elements made of primes 1 mod 4 (the dilations, both ways). With
    reflection, the lesser of that form and the form of -H is taken. Two sets
    are equivalent exactly when their canonical forms are equal.

    Args:
        h_set: The set H, distinct integers.
        reflection: Whether -H counts as equivalent to H. Off by default,
            because reflection changes the factor of S(H) at 2.

    Returns:
        The canonical form, increasing, starting at 0.

    Example:
        >>> canonical([3, 13]), canonical([0, 3, 4]), canonical([0, 3, 4], reflection=True)
        ((0, 2), (0, 3, 4), (0, 1, 4))
    """
    hs = normalize(h_set)
    g = reduce(gcd, hs)
    if g > 1:
        part = split_one_mod_four(g)
        hs = tuple(h // part for h in hs)
    if reflection:
        return min(hs, canonical(reflect(hs)))
    return hs


def admissible_sets(k: int, width: int) -> list[tuple[int, ...]]:
    """List the admissible sets {0 = h_1 < ... < h_k <= width}.

    Args:
        k: The number of elements, at least 1.
        width: The largest element allowed.

    Returns:
        The admissible sets, in lexicographic order.

    Raises:
        ValueError: If k is less than 1.

    Example:
        >>> admissible_sets(3, 4)
        [(0, 1, 2), (0, 1, 3), (0, 1, 4), (0, 2, 3), (0, 2, 4), (0, 3, 4)]
    """
    if k < 1:
        raise ValueError(f"a set has at least one element, got k = {k}")
    return [
        (0, *rest) for rest in combinations(range(1, width + 1), k - 1) if is_admissible((0, *rest))
    ]


def equivalence_classes(
    sets: Iterable[Iterable[int]], *, reflection: bool = False
) -> dict[tuple[int, ...], list[tuple[int, ...]]]:
    """Group sets by their canonical form.

    Raises ValueError, from ``as_tuple``, if a set is empty or repeats an element.

    Args:
        sets: The sets, each of distinct integers.
        reflection: Whether -H counts as equivalent to H (see ``canonical``).

    Returns:
        Each canonical form mapped to the normalized sets in its class, in
        the order given.

    Example:
        >>> equivalence_classes([[0, 1], [0, 5], [0, 2]])
        {(0, 1): [(0, 1), (0, 5)], (0, 2): [(0, 2)]}
    """
    classes: defaultdict[tuple[int, ...], list[tuple[int, ...]]] = defaultdict(list)
    for h_set in sets:
        classes[canonical(h_set, reflection=reflection)].append(normalize(h_set))
    return dict(classes)
