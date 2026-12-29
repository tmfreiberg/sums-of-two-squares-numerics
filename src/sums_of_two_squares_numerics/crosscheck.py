"""The second method: every tally of the counter, recomputed by a numpy sieve.

Ported from the paper repo's notes/valuation-class-sieve-check.py, the sieve
decides membership differently from the counter. It strips every prime p
<= sqrt(N) from every n <= N, recording the parity of nu_p(n) for p = 3 mod
4; what is left is 1 or one prime q > sqrt(N), and n is in B when every
parity is even and q is not 3 mod 4. The counter instead looks at the 2-free
part mod 4 and the primes 3 mod 4 up to sqrt(n). Counts, residue classes
and valuation histograms are then made with whole-array numpy operations
(searchsorted, bincount), sharing no code with the counter's kernels.

It holds the whole range in memory, about 10 bytes per n and more for the
sets (about 1 GB at its limit), so it refuses x_max above MAX_N (5 * 10^7, the paper repo's range).
``compare`` runs both methods on a spec and lists every difference. The
prediction tables of the original script are not ported here; they belong
with the predictions.
"""

from __future__ import annotations

from math import isqrt

import numpy as np
import numpy.typing as npt

from sums_of_two_squares_numerics.arith import primes_up_to
from sums_of_two_squares_numerics.counter import (
    HIST_CAPS,
    HIST_PRIMES,
    CountSpec,
    Tally,
    histogram_cells,
    run,
)

MAX_N = 5 * 10**7

Flags = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]


def indicator(n_max: int) -> Flags:
    """Decide membership in B for 0 <= n <= n_max by stripping small primes.

    Args:
        n_max: The last n, at least 1.

    Returns:
        A boolean array, entry n true when n is in B (entry 0 true).

    Raises:
        ValueError: If n_max is less than 1.

    Example:
        >>> [int(n) for n in np.flatnonzero(indicator(20))]
        [0, 1, 2, 4, 5, 8, 9, 10, 13, 16, 17, 18, 20]
    """
    if n_max < 1:
        raise ValueError(f"n_max must be at least 1, got {n_max}")
    cofactor = np.arange(n_max + 1, dtype=np.int64)
    odd_exponent = np.zeros(n_max + 1, dtype=bool)
    for p in primes_up_to(isqrt(n_max)):
        if p % 4 == 3:
            # nu_p(pm) is odd when nu_p(m) is even: flip the parity at each power.
            parity = np.zeros(n_max // p + 1, dtype=bool)
            power = p
            while power <= n_max:
                parity[power // p :: power // p] ^= True
                power *= p
            odd_exponent[::p] |= parity
        power = p
        while power <= n_max:
            cofactor[power::power] //= p
            power *= p
    in_b: Flags = ~odd_exponent & ((cofactor == 1) | (cofactor % 4 != 3))
    in_b[0] = True
    return in_b


def capped_valuations(values: Ints, p: int, cap: int) -> Ints:
    """Return min(nu_p(v), cap) for each positive v of an array.

    Args:
        values: Positive integers.
        p: The prime.
        cap: The largest value returned.

    Returns:
        The capped valuations, one per value.
    """
    rest = values.copy()
    result = np.zeros(values.shape, dtype=np.int64)
    for _ in range(cap):
        divisible = rest % p == 0
        if not divisible.any():
            break
        result += divisible
        rest = np.where(divisible, rest // p, rest)
    return result


def tallies(spec: CountSpec) -> list[Tally]:
    """Recompute every tally of a spec, at every checkpoint, by the numpy sieve.

    Args:
        spec: What to count; x_max at most MAX_N.

    Returns:
        The tallies, as ``counter.run`` returns them.

    Raises:
        ValueError: If x_max is above MAX_N.
    """
    if spec.x_max > MAX_N:
        raise ValueError(f"the second method holds every n in memory: x_max at most {MAX_N}")
    reach = max(max(h) for h in spec.sets)
    in_b = indicator(spec.x_max + reach)
    counts: dict[tuple[int, ...], list[int]] = {}
    classes: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    histograms: dict[tuple[int, ...], list[tuple[tuple[int, ...], ...]]] = {}
    # One set at a time, keeping only its results, so memory stays near the sieve's.
    for h_set in spec.sets:
        ok = np.ones(spec.x_max, dtype=bool)
        for h in h_set:
            ok &= in_b[1 + h : spec.x_max + 1 + h]
        found: Ints = np.flatnonzero(ok).astype(np.int64) + 1
        del ok
        upto = [int(np.searchsorted(found, x, side="right")) for x in spec.checkpoints]
        counts[h_set] = upto
        if h_set in spec.class_sets:
            residues = found % spec.modulus
            classes[h_set] = [
                tuple(int(c) for c in np.bincount(residues[:u], minlength=spec.modulus))
                for u in upto
            ]
        if h_set in spec.histogram_sets:
            per_prime = []
            for k, (p, cap) in enumerate(zip(HIST_PRIMES, HIST_CAPS, strict=True)):
                index = np.zeros(found.shape, dtype=np.int64)
                for j, h in enumerate(h_set):
                    index += capped_valuations(found + h, p, cap) * (cap + 1) ** j
                cells = histogram_cells(len(h_set), k)
                per_prime.append(
                    [tuple(int(c) for c in np.bincount(index[:u], minlength=cells)) for u in upto]
                )
            histograms[h_set] = [tuple(row[i] for row in per_prime) for i in range(len(upto))]
    return [
        Tally(
            x=x,
            counts=tuple(counts[h][i] for h in spec.sets),
            classes=tuple(classes[h][i] for h in spec.class_sets),
            histograms=tuple(histograms[h][i] for h in spec.histogram_sets),
        )
        for i, x in enumerate(spec.checkpoints)
    ]


def differences(spec: CountSpec, first: list[Tally], second: list[Tally]) -> list[str]:
    """List where two lists of tallies for one spec disagree.

    Args:
        spec: The spec both were made for.
        first: The counter's tallies.
        second: The second method's tallies.

    Returns:
        One line per checkpoint and field that differs; empty if none.
    """
    if [t.x for t in first] != [t.x for t in second]:
        return ["the two methods reached different checkpoints"]
    lines = []
    for a, b in zip(first, second, strict=True):
        for h, ca, cb in zip(spec.sets, a.counts, b.counts, strict=True):
            if ca != cb:
                lines.append(f"x = {a.x}, H = {h}: count {ca} against {cb}")
        for h, ra, rb in zip(spec.class_sets, a.classes, b.classes, strict=True):
            if ra != rb:
                lines.append(f"x = {a.x}, H = {h}: classes {ra} against {rb}")
        for h, ha, hb in zip(spec.histogram_sets, a.histograms, b.histograms, strict=True):
            for p, cells_a, cells_b in zip(HIST_PRIMES, ha, hb, strict=True):
                if cells_a != cells_b:
                    lines.append(f"x = {a.x}, H = {h}: histogram at {p} differs")
    return lines


def compare(spec: CountSpec, threads: int | None = None) -> list[str]:
    """Run the counter and the second method on a spec, and list their differences.

    Raises ValueError, from ``tallies``, if x_max is above MAX_N.

    Args:
        spec: What to count.
        threads: How many threads the counter uses; every core if None.

    Returns:
        One line per difference; empty if the two agree everywhere.
    """
    second = tallies(spec)
    return differences(spec, run(spec, threads=threads), second)
