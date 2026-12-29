"""The compiled counter: B(x), B_H(x), valuation histograms and residue classes, exactly.

For n from 1 to x_max, a segment at a time, the counter sieves membership in
B by the paper's criterion (S_2, and nu_p even for the primes p = 3 mod 4 up
to sqrt(n); ``reference.is_in_b_by_small_primes`` is the slow form, and the
tests hold the two together). The membership bits of a segment are packed
into 64-bit words; for each set H the words shifted by each h are ANDed, so
64 values of n are tested at once, and the population count gives B_H on
the segment. For the sets that ask, each n found is also tallied by its
residue class mod a modulus, and by the vector of capped valuations
(nu_p(n + h_1), ..., nu_p(n + h_k)) at p = 2, 3, 5, caps 10, 6, 6: one
histogram per prime, joint over the h, never joint over the primes.

Segments end at every checkpoint, so each checkpoint's counts are exact,
cumulative from n = 1. ``run`` takes a ``Tally`` to start from and calls back
at each checkpoint: restarting, and writing files, are the caller's (the
logic here touches no disk). Every count is an integer; nothing is floating
point.

The kernels are compiled with numba. Each one is also an ordinary Python
function (numba keeps it as ``py_func``), which the tests run on small
inputs against the compiled form, so that what is compiled is what is
covered.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isqrt
from typing import Any, cast

import numba
import numpy as np
import numpy.typing as npt

from sums_of_two_squares_numerics.arith import primes_up_to
from sums_of_two_squares_numerics.local import as_tuple

HIST_PRIMES = (2, 3, 5)
HIST_CAPS = (10, 6, 6)
# A histogram has (cap + 1)^k cells; past this many it is refused, not built.
MAX_CELLS = 10**6
DEFAULT_SEGMENT = 1 << 24
# A segment is sieved in chunks of this many n, one thread each; about the
# largest prime used at 10^12, so few primes are looped over for nothing.
CHUNK = 1 << 20

Words = npt.NDArray[np.uint64]
Ints = npt.NDArray[np.int64]

ALL_ONES = np.uint64(0xFFFFFFFFFFFFFFFF)
M1 = np.uint64(0x5555555555555555)
M2 = np.uint64(0x3333333333333333)
M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
U1 = np.uint64(1)


def compiled[F: Callable[..., Any]](func: F) -> F:
    """Compile a kernel with numba, keeping its type for mypy.

    Args:
        func: The kernel, written in the subset of Python numba compiles.

    Returns:
        The compiled kernel; its Python original is its ``py_func``.
    """
    return cast(F, numba.njit(cache=True)(func))


def compiled_parallel[F: Callable[..., Any]](func: F) -> F:
    """Compile a kernel with numba, its ``numba.prange`` loops spread over threads.

    The Python original runs ``prange`` as ``range``, one thread.

    Args:
        func: The kernel; iterations of its prange loops must write to
            disjoint places.

    Returns:
        The compiled kernel; its Python original is its ``py_func``.
    """
    return cast(F, numba.njit(cache=True, parallel=True)(func))


@compiled
def popcount(x: np.uint64) -> int:
    """Count the set bits of a 64-bit word.

    The classic halving sums, ending in shifts rather than a multiplication,
    so that nothing overflows when the Python original runs.

    Args:
        x: The word.

    Returns:
        The number of bits set, 0 to 64.
    """
    x = x - ((x >> U1) & M1)
    x = (x & M2) + ((x >> np.uint64(2)) & M2)
    x = (x + (x >> np.uint64(4))) & M4
    x = x + (x >> np.uint64(8))
    x = x + (x >> np.uint64(16))
    x = x + (x >> np.uint64(32))
    return int(x & np.uint64(0x7F))


@compiled
def bits_at(words: Words, start: int) -> np.uint64:
    """Read the 64 bits starting at a bit offset.

    Args:
        words: The packed bits, bit i of word w standing for position 64w + i;
            one word past the last read must exist.
        start: The offset of the first bit, at least 0.

    Returns:
        The word whose bit i is the bit at start + i.
    """
    w = start >> 6
    shift = start & 63
    low = np.uint64(words[w] >> np.uint64(shift))
    if shift == 0:
        return low
    return np.uint64(low | (words[w + 1] << np.uint64(64 - shift)))


@compiled
def sieve_range(lo: int, length: int, primes: Ints, out: npt.NDArray[np.uint8], at: int) -> None:
    """Mark the n in [lo, lo + length) that are in B, into out[at:at + length].

    Every n starts in or out by S_2 (0, or a 2-free part 1 mod 4); then each
    prime p = 3 mod 4 with p^2 below the range's end strikes out the n with
    nu_p(n) odd: the multiples of p^a, a odd, that p^(a+1) does not divide.

    Args:
        lo: The first n, at least 0.
        length: How many n, at least 1.
        primes: The primes 3 mod 4, increasing, at least up to the square
            root of the last n; larger ones are ignored.
        out: Where the marks go: 1 if n is in B, else 0.
        at: The place in ``out`` of the mark for lo.
    """
    for i in range(length):
        n = lo + i
        if n == 0:
            out[at + i] = 1
        else:
            out[at + i] = 1 if (n // (n & -n)) % 4 == 1 else 0
    last = lo + length - 1
    for p in primes:
        if p * p > last:
            break
        q = p
        while True:
            start = ((lo + q - 1) // q) * q
            for m in range(start, last + 1, q):
                if (m // q) % p != 0:
                    out[at + m - lo] = 0
            if q > last // (p * p):
                break
            q *= p * p


@compiled_parallel
def sieve_segment(lo: int, length: int, primes: Ints) -> npt.NDArray[np.uint8]:
    """Mark the n in [lo, lo + length) that are in B, in chunks of CHUNK on threads.

    Args:
        lo: The first n, at least 0.
        length: How many n, at least 1.
        primes: The primes 3 mod 4, increasing, at least up to the square
            root of the last n.

    Returns:
        One byte per n: 1 if n is in B, else 0.
    """
    out = np.empty(length, np.uint8)
    chunks = (length + CHUNK - 1) // CHUNK
    for c in numba.prange(chunks):
        start = c * CHUNK
        sieve_range(lo + start, min(CHUNK, length - start), primes, out, start)
    return out


@compiled
def capped_valuation(n: int, p: int, cap: int) -> int:
    """Return min(nu_p(n), cap) for n >= 1.

    Args:
        n: A positive integer.
        p: The prime.
        cap: The largest value returned.

    Returns:
        The capped valuation.
    """
    v = 0
    while v < cap and n % p == 0:
        n //= p
        v += 1
    return v


@compiled_parallel
def tally_segment(
    words: Words,
    length: int,
    lo: int,
    sets: Ints,
    sizes: Ints,
    class_row: Ints,
    hist_row: Ints,
    modulus: int,
    counts: Ints,
    classes: Ints,
    hists: Ints,
    blocks: int,
) -> None:
    """Add one segment's counts to the running totals.

    The words are split into ``blocks`` runs, one thread each; every block
    counts every set into partial arrays of its own, summed at the end. So
    a set that walks its n (classes, histograms) is shared out too, and the
    totals, being sums of integers, do not depend on the split.

    Args:
        words: The membership bits of n = lo, lo + 1, ..., packed, covering
            the segment plus the largest h, and one spare word.
        length: How many n the segment holds: lo to lo + length - 1.
        lo: The first n of the segment.
        sets: One row per set, its elements from column 0 (all >= 0).
        sizes: The number of elements of each set.
        class_row: For each set, its row in ``classes``, or -1 for none.
        hist_row: For each set, its row in ``hists``, or -1 for none.
        modulus: The modulus of the residue classes.
        counts: B_H so far, one per set; added to.
        classes: Counts by residue of n, one row per set that asks.
        hists: Counts by valuation cell, [row, prime, cell]; added to.
        blocks: How many runs of words to split the segment into, at least 1.
    """
    nwords = (length + 63) // 64
    tail = length % 64
    nsets = sets.shape[0]
    per = (nwords + blocks - 1) // blocks
    part_counts = np.zeros((blocks, nsets), np.int64)
    part_classes = np.zeros((blocks, classes.shape[0], classes.shape[1]), np.int64)
    part_hists = np.zeros((blocks, hists.shape[0], hists.shape[1], hists.shape[2]), np.int64)
    for b in numba.prange(blocks):
        for w in range(b * per, min(nwords, (b + 1) * per)):
            for s in range(nsets):
                found = ALL_ONES
                for j in range(sizes[s]):
                    found &= bits_at(words, w * 64 + sets[s, j])
                    if found == 0:
                        break
                if w == nwords - 1 and tail != 0:
                    found &= (U1 << np.uint64(tail)) - U1
                if found == 0:
                    continue
                part_counts[b, s] += popcount(found)
                if class_row[s] < 0 and hist_row[s] < 0:
                    continue
                rest = found
                while rest != 0:
                    lowest = rest & (~rest + U1)
                    rest ^= lowest
                    n = lo + w * 64 + popcount(lowest - U1)
                    if class_row[s] >= 0:
                        part_classes[b, class_row[s], n % modulus] += 1
                    if hist_row[s] >= 0:
                        for k in range(len(HIST_PRIMES)):
                            cell = 0
                            place = 1
                            for j in range(sizes[s]):
                                v = capped_valuation(n + sets[s, j], HIST_PRIMES[k], HIST_CAPS[k])
                                cell += v * place
                                place *= HIST_CAPS[k] + 1
                            part_hists[b, hist_row[s], k, cell] += 1
    for b in range(blocks):
        counts += part_counts[b]
        classes += part_classes[b]
        hists += part_hists[b]


def pack_bits(flags: npt.NDArray[np.uint8]) -> Words:
    """Pack one byte per position into 64-bit words, with one spare zero word.

    Args:
        flags: 0 or 1 for each position.

    Returns:
        The words: bit i of word w is the flag of position 64w + i.

    Raises:
        RuntimeError: On a big-endian machine, where the words would read
            the bytes in the wrong order.
    """
    if sys.byteorder != "little":
        raise RuntimeError("the bit packing assumes a little-endian machine")
    packed = np.packbits(flags, bitorder="little")
    padded = np.zeros(((packed.size + 7) // 8 + 1) * 8, np.uint8)
    padded[: packed.size] = packed
    return padded.view(np.uint64)


def standard_checkpoints(x_max: int) -> tuple[int, ...]:
    """Return the checkpoints j * 10^m (j = 1..9, m >= 0) up to x_max, and x_max.

    Args:
        x_max: The last n counted, at least 1.

    Returns:
        The checkpoints, increasing, x_max last.

    Raises:
        ValueError: If x_max is less than 1.

    Example:
        >>> standard_checkpoints(35)
        (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 35)
    """
    if x_max < 1:
        raise ValueError(f"x_max must be at least 1, got {x_max}")
    points = {x_max}
    power = 1
    while power <= x_max:
        points.update(j * power for j in range(1, 10) if j * power <= x_max)
        power *= 10
    return tuple(sorted(points))


def histogram_cells(size: int, prime_index: int) -> int:
    """Return the number of cells of one histogram: (cap + 1)^size.

    Args:
        size: The number of elements of the set.
        prime_index: The prime's place in ``HIST_PRIMES``.

    Returns:
        The number of cells.
    """
    return int((HIST_CAPS[prime_index] + 1) ** size)


def cell_vector(cell: int, size: int, prime_index: int) -> tuple[int, ...]:
    """Return the capped valuations a histogram cell stands for.

    Args:
        cell: The cell's index.
        size: The number of elements of the set.
        prime_index: The prime's place in ``HIST_PRIMES``.

    Returns:
        (min(nu_p(n + h_1), cap), ..., min(nu_p(n + h_k), cap)).

    Example:
        >>> cell_vector(13, 2, 0)
        (2, 1)
    """
    base = HIST_CAPS[prime_index] + 1
    return tuple((cell // base**j) % base for j in range(size))


@dataclass(frozen=True)
class CountSpec:
    """What one run counts.

    Attributes:
        x_max: The last n counted.
        sets: The sets H, each normalized (least element 0), in output order;
            (0,) gives B(x).
        histogram_sets: The sets, among ``sets``, with valuation histograms.
        class_sets: The sets, among ``sets``, counted by residue of n.
        modulus: The modulus of those residue classes.
        checkpoints: Where counts are reported; the standard ones if empty.
        segment: How many n are sieved at a time.
    """

    x_max: int
    sets: tuple[tuple[int, ...], ...]
    histogram_sets: tuple[tuple[int, ...], ...] = ()
    class_sets: tuple[tuple[int, ...], ...] = ()
    modulus: int = 5
    checkpoints: tuple[int, ...] = ()
    segment: int = DEFAULT_SEGMENT

    def __post_init__(self) -> None:
        """Check the spec, and fill in the standard checkpoints.

        Raises:
            ValueError: If a value is out of range, a set is not normalized
                or repeats, a histogram or class set is not among the sets,
                a histogram would be too large, or a checkpoint is outside
                [1, x_max] or x_max is not one.
        """
        if self.x_max < 1 or self.segment < 1 or self.modulus < 1:
            raise ValueError("x_max, segment and modulus must each be at least 1")
        for h_set in self.sets:
            if as_tuple(h_set) != h_set or h_set[0] != 0:
                raise ValueError(f"each set must be increasing from 0, got {h_set}")
        if len(set(self.sets)) != len(self.sets):
            raise ValueError("a set is listed twice")
        for h_set in (*self.histogram_sets, *self.class_sets):
            if h_set not in self.sets:
                raise ValueError(f"{h_set} is not among the sets counted")
        for h_set in self.histogram_sets:
            if histogram_cells(len(h_set), 0) > MAX_CELLS:
                raise ValueError(f"the histograms of {h_set} would have too many cells")
        points = self.checkpoints or standard_checkpoints(self.x_max)
        if list(points) != sorted(set(points)) or points[0] < 1 or points[-1] != self.x_max:
            raise ValueError("checkpoints must increase, start at 1 or more, and end at x_max")
        object.__setattr__(self, "checkpoints", tuple(points))


@dataclass(frozen=True)
class Tally:
    """The counts for n from 1 to x, cumulative.

    Attributes:
        x: The last n counted; 0 before any.
        counts: B_H(x) for each set of the spec, in its order.
        classes: For each class set, the count of each residue r of n.
        histograms: For each histogram set, for each prime of
            ``HIST_PRIMES``, the count in each cell (see ``cell_vector``).
    """

    x: int
    counts: tuple[int, ...]
    classes: tuple[tuple[int, ...], ...] = field(default=())
    histograms: tuple[tuple[tuple[int, ...], ...], ...] = field(default=())


def empty_tally(spec: CountSpec) -> Tally:
    """Return the tally of a run that has counted nothing.

    Args:
        spec: The run.

    Returns:
        Every count 0, at x = 0.
    """
    return Tally(
        x=0,
        counts=(0,) * len(spec.sets),
        classes=tuple((0,) * spec.modulus for _ in spec.class_sets),
        histograms=tuple(
            tuple((0,) * histogram_cells(len(h), i) for i in range(len(HIST_PRIMES)))
            for h in spec.histogram_sets
        ),
    )


def _check_start(spec: CountSpec, start: Tally) -> None:
    """Refuse a starting tally whose shape does not fit the spec.

    Args:
        spec: The run.
        start: The tally to continue from.

    Raises:
        ValueError: If the tally's counts do not fit the spec, or it lies
            outside [0, x_max].
    """
    blank = empty_tally(spec)
    shapes = (
        len(start.counts),
        [len(c) for c in start.classes],
        [[len(c) for c in h] for h in start.histograms],
    )
    expected = (
        len(blank.counts),
        [len(c) for c in blank.classes],
        [[len(c) for c in h] for h in blank.histograms],
    )
    if shapes != expected:
        raise ValueError("the starting tally does not fit the spec")
    if not 0 <= start.x <= spec.x_max:
        raise ValueError(f"the starting tally's x = {start.x} is outside [0, {spec.x_max}]")


def run(
    spec: CountSpec,
    *,
    start: Tally | None = None,
    on_checkpoint: Callable[[Tally], None] | None = None,
    threads: int | None = None,
) -> list[Tally]:
    """Count from where ``start`` left off to x_max, a segment at a time.

    Raises ValueError, from ``_check_start``, if ``start`` does not fit the spec.

    Args:
        spec: What to count.
        start: The tally to continue from; an empty one if None.
        on_checkpoint: Called with each checkpoint's tally as it is reached,
            to save it; the counting does not wait on anything it returns.
        threads: How many threads the kernels use; numba's default (every
            core) if None. The counts do not depend on it.

    Returns:
        The tallies at the checkpoints beyond the start, increasing.
    """
    tally = start if start is not None else empty_tally(spec)
    _check_start(spec, tally)
    # numba.config sets its attributes at import; mypy cannot see them.
    every_core = int(numba.config.NUMBA_NUM_THREADS)  # type: ignore[attr-defined]
    numba.set_num_threads(threads if threads is not None else every_core)
    # A few blocks per thread, so that a slow block does not hold up the rest.
    blocks = 4 * numba.get_num_threads()
    reach = max(max(h) for h in spec.sets)
    primes = np.array(
        [p for p in primes_up_to(isqrt(spec.x_max + reach)) if p % 4 == 3], dtype=np.int64
    )
    width = max(len(h) for h in spec.sets)
    sets = np.zeros((len(spec.sets), width), np.int64)
    for s, h_set in enumerate(spec.sets):
        sets[s, : len(h_set)] = h_set
    sizes = np.array([len(h) for h in spec.sets], np.int64)
    class_row = np.array(
        [spec.class_sets.index(h) if h in spec.class_sets else -1 for h in spec.sets], np.int64
    )
    hist_row = np.array(
        [spec.histogram_sets.index(h) if h in spec.histogram_sets else -1 for h in spec.sets],
        np.int64,
    )
    counts = np.array(tally.counts, np.int64)
    classes = np.zeros((max(len(spec.class_sets), 1), spec.modulus), np.int64)
    for row, values in enumerate(tally.classes):
        classes[row] = values
    cells = max([histogram_cells(len(h), 0) for h in spec.histogram_sets], default=1)
    hists = np.zeros((max(len(spec.histogram_sets), 1), len(HIST_PRIMES), cells), np.int64)
    for row, per_prime in enumerate(tally.histograms):
        for k, values in enumerate(per_prime):
            hists[row, k, : len(values)] = values

    reached: list[Tally] = []
    position = tally.x
    for checkpoint in spec.checkpoints:
        if checkpoint <= position:
            continue
        while position < checkpoint:
            end = min(position + spec.segment, checkpoint)
            lo, length = position + 1, end - position
            flags = sieve_segment(lo, length + reach, primes)
            tally_segment(
                pack_bits(flags),
                length,
                lo,
                sets,
                sizes,
                class_row,
                hist_row,
                spec.modulus,
                counts,
                classes,
                hists,
                blocks,
            )
            position = end
        snapshot = Tally(
            x=checkpoint,
            counts=tuple(int(c) for c in counts),
            classes=tuple(tuple(int(c) for c in classes[r]) for r in range(len(spec.class_sets))),
            histograms=tuple(
                tuple(
                    tuple(int(c) for c in hists[r, k, : histogram_cells(len(h), k)])
                    for k in range(len(HIST_PRIMES))
                )
                for r, h in enumerate(spec.histogram_sets)
            ),
        )
        reached.append(snapshot)
        if on_checkpoint is not None:
            on_checkpoint(snapshot)
    return reached
