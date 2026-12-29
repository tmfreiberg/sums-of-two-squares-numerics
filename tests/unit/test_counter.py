"""Unit tests of the compiled counter against the reference implementations.

Every count is compared, at every checkpoint, with counts made one n at a
time from ``reference.is_in_b`` and ``arith.valuation``, which share no code
with the sieve or the bit tally. Segment lengths that are not multiples of
64 (and one of 7) put segment and word boundaries everywhere. Each kernel's
Python original is run against its compiled form, so the lines compiled are
the lines covered.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pytest

from sums_of_two_squares_numerics.arith import primes_up_to, valuation
from sums_of_two_squares_numerics.counter import (
    HIST_CAPS,
    HIST_PRIMES,
    CountSpec,
    Tally,
    bits_at,
    capped_valuation,
    cell_vector,
    empty_tally,
    histogram_cells,
    pack_bits,
    popcount,
    run,
    sieve_range,
    sieve_segment,
    standard_checkpoints,
    tally_segment,
)
from sums_of_two_squares_numerics.reference import is_in_b

X = 5000
SETS = ((0,), (0, 1), (0, 2), (0, 9), (0, 1, 2), (0, 4, 8, 12), (0, 100))
HIST_SETS = ((0,), (0, 1), (0, 9), (0, 1, 2))
CLASS_SETS = ((0,), (0, 1))
IN_B = [is_in_b(n) for n in range(X + 200)]
PRIMES = np.array([p for p in primes_up_to(2000) if p % 4 == 3], np.int64)


def python(kernel: Any) -> Any:
    """Return a compiled kernel's Python original."""
    return kernel.py_func


def found(h_set: tuple[int, ...], x: int) -> list[int]:
    """Return the n in [1, x] with every n + h in B, one n at a time."""
    return [n for n in range(1, x + 1) if all(IN_B[n + h] for h in h_set)]


def expected_histogram(h_set: tuple[int, ...], x: int, k: int) -> list[int]:
    """Return the histogram of capped valuations at the k-th prime, by direct count."""
    p, cap = HIST_PRIMES[k], HIST_CAPS[k]
    cells = [0] * histogram_cells(len(h_set), k)
    for n in found(h_set, x):
        cell = sum(min(valuation(p, n + h), cap) * (cap + 1) ** j for j, h in enumerate(h_set))
        cells[cell] += 1
    return cells


@pytest.fixture(scope="module", params=[7, 64, 1000, 4999])
def tallies(request: pytest.FixtureRequest) -> list[Tally]:
    """Run the counter to X with the given segment length."""
    spec = CountSpec(
        x_max=X,
        sets=SETS,
        histogram_sets=HIST_SETS,
        class_sets=CLASS_SETS,
        segment=request.param,
    )
    return run(spec)


def test_the_checkpoints_are_the_standard_ones(tallies: list[Tally]) -> None:
    """1..9, 10..90, ..., 1000..5000, in order."""
    assert [t.x for t in tallies] == list(standard_checkpoints(X))


def test_every_count_matches_the_reference(tallies: list[Tally]) -> None:
    """B_H(x) at every checkpoint, for every set, equals the one-at-a-time count."""
    for tally in tallies:
        assert tally.counts == tuple(len(found(h, tally.x)) for h in SETS), tally.x


def test_the_residue_classes_match_the_reference(tallies: list[Tally]) -> None:
    """The counts by n mod 5 equal the one-at-a-time counts, and sum to B_H(x)."""
    for tally in tallies[-3:]:
        for h_set, row in zip(CLASS_SETS, tally.classes, strict=True):
            ns = found(h_set, tally.x)
            assert row == tuple(sum(1 for n in ns if n % 5 == r) for r in range(5))


def test_the_histograms_match_the_reference_and_sum_to_the_count(tallies: list[Tally]) -> None:
    """Each histogram equals the direct count of valuation vectors, and sums to B_H(x)."""
    for tally in (tallies[9], tallies[-1]):
        for h_set, per_prime in zip(HIST_SETS, tally.histograms, strict=True):
            total = tally.counts[SETS.index(h_set)]
            for k, cells in enumerate(per_prime):
                assert sum(cells) == total
                assert list(cells) == expected_histogram(h_set, tally.x, k), (h_set, k)


def test_a_run_restarted_from_a_checkpoint_ends_the_same() -> None:
    """Counting to 900, then from there to X, gives what one run to X gives."""
    spec = CountSpec(x_max=X, sets=SETS, histogram_sets=HIST_SETS, class_sets=CLASS_SETS)
    whole = run(spec)
    first = next(t for t in whole if t.x == 900)
    resumed = run(spec, start=first)
    assert resumed == [t for t in whole if t.x > 900]


def test_the_callback_sees_every_checkpoint_in_order() -> None:
    """on_checkpoint is called once per checkpoint, with the tally returned."""
    seen: list[Tally] = []
    spec = CountSpec(x_max=250, sets=((0,),), checkpoints=(10, 100, 250))
    assert run(spec, on_checkpoint=seen.append) == seen
    assert [t.x for t in seen] == [10, 100, 250]


def test_the_sieve_is_right_just_below_10_to_the_12() -> None:
    """Near the run's end, where p^3 and p^2 products are large, membership matches."""
    lo = 10**12 - 30
    primes = np.array([p for p in primes_up_to(10**6 + 10) if p % 4 == 3], np.int64)
    flags = sieve_segment(lo, 60, primes)
    assert [bool(f) for f in flags] == [is_in_b(n) for n in range(lo, lo + 60)]


@pytest.mark.parametrize("lo", [0, 1, 2, 999, 4096])
def test_the_sieve_matches_its_python_original_and_the_reference(lo: int) -> None:
    """Compiled and Python sieves agree, and both match is_in_b, from 0 on."""
    compiled = sieve_segment(lo, 700, PRIMES)
    assert np.array_equal(compiled, python(sieve_segment)(lo, 700, PRIMES))
    assert [bool(f) for f in compiled] == [is_in_b(n) for n in range(lo, lo + 700)]


def test_popcount_and_bits_at_match_their_python_originals_and_numpy() -> None:
    """Population counts agree with numpy's bit unpacking; bit windows with Python integers."""
    rng = np.random.default_rng(2026)
    words = rng.integers(0, 2**63, size=40, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    words[-1] = 0
    for w in words:
        expected = int(np.unpackbits(np.array([w]).view(np.uint8)).sum())
        assert popcount(w) == python(popcount)(w) == expected
    as_int = sum(int(w) << (64 * i) for i, w in enumerate(words))
    for start in (0, 1, 63, 64, 65, 200, 64 * 38 + 5):
        want = (as_int >> start) & (2**64 - 1)
        assert int(bits_at(words, start)) == int(python(bits_at)(words, start)) == want


def test_capped_valuation_matches_its_python_original() -> None:
    """min(nu_p(n), cap) for n up to 3000 and p = 2, 3, 5."""
    for n in range(1, 3001):
        for p, cap in zip(HIST_PRIMES, HIST_CAPS, strict=True):
            want = min(valuation(p, n), cap)
            assert capped_valuation(n, p, cap) == python(capped_valuation)(n, p, cap) == want


def test_the_tally_matches_its_python_original() -> None:
    """One segment tallied by the compiled and the Python kernel gives the same arrays."""
    lo, length = 1, 300
    words = pack_bits(sieve_segment(lo, length + 12, PRIMES))
    sets = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 2], [0, 4, 12]], np.int64)
    sizes = np.array([1, 2, 3, 3], np.int64)
    class_row = np.array([0, -1, 1, -1], np.int64)
    hist_row = np.array([0, 1, -1, -1], np.int64)
    results = []
    for kernel in (tally_segment, python(tally_segment)):
        counts = np.zeros(4, np.int64)
        classes = np.zeros((2, 5), np.int64)
        hists = np.zeros((2, 3, 121), np.int64)
        kernel(words, length, lo, sets, sizes, class_row, hist_row, 5, counts, classes, hists, 3)
        results.append((counts, classes, hists))
    for a, b in zip(*results, strict=True):
        assert np.array_equal(a, b)
    assert results[0][0].tolist() == [
        len(found(h, 300)) for h in [(0,), (0, 1), (0, 1, 2), (0, 4, 12)]
    ]


def test_pack_bits_puts_position_i_at_bit_i() -> None:
    """Position 64w + i is bit i of word w, and a spare zero word follows."""
    flags = np.zeros(130, np.uint8)
    flags[[0, 63, 64, 129]] = 1
    words = pack_bits(flags)
    assert [int(w) for w in words] == [1 | 1 << 63, 1, 1 << 1, 0]


def test_cell_vectors_invert_the_cell_index() -> None:
    """The cell of (v_1, ..., v_k) is sum v_j (cap + 1)^j, for every cell of a triple at 3."""
    for cell in range(histogram_cells(3, 1)):
        vector = cell_vector(cell, 3, 1)
        assert sum(v * 7**j for j, v in enumerate(vector)) == cell


def test_standard_checkpoints_end_at_x_max() -> None:
    """x_max is always the last checkpoint, even when it is not j * 10^m."""
    assert standard_checkpoints(1) == (1,)
    assert standard_checkpoints(100)[-3:] == (80, 90, 100)
    with pytest.raises(ValueError, match="at least 1"):
        standard_checkpoints(0)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"x_max": 0}, "at least 1"),
        ({"sets": ((1, 2),)}, "increasing from 0"),
        ({"sets": ((0,), (0,))}, "twice"),
        ({"histogram_sets": ((0, 3),)}, "not among"),
        ({"sets": ((0, 1, 2, 3, 4, 5, 6),), "histogram_sets": ((0, 1, 2, 3, 4, 5, 6),)}, "cells"),
        ({"checkpoints": (5, 3, 10)}, "checkpoints"),
        ({"checkpoints": (5,)}, "checkpoints"),
    ],
)
def test_a_bad_spec_is_refused(changes: dict[str, Any], message: str) -> None:
    """Out-of-range values, unnormalized or repeated sets, and bad checkpoints raise ValueError."""
    arguments: dict[str, Any] = {"x_max": 10, "sets": ((0,), (0, 1))} | changes
    with pytest.raises(ValueError, match=message):
        CountSpec(**arguments)


def test_a_starting_tally_that_does_not_fit_is_refused() -> None:
    """A tally from another spec, or beyond x_max, raises ValueError."""
    spec = CountSpec(x_max=10, sets=((0,), (0, 1)))
    with pytest.raises(ValueError, match="does not fit"):
        run(spec, start=Tally(x=0, counts=(0,)))
    with pytest.raises(ValueError, match="outside"):
        run(spec, start=Tally(x=11, counts=(0, 0)))
    assert empty_tally(spec) == Tally(x=0, counts=(0, 0))


def test_the_python_sieve_runs_past_its_last_prime() -> None:
    """With too few primes the loop ends by itself; the S_2 test still holds."""
    tiny = np.array([3], np.int64)
    out = np.zeros(40, np.uint8)
    python(sieve_range)(50, 30, tiny, out, 10)
    assert np.array_equal(out[10:], sieve_segment(50, 30, tiny))
    assert not out[:10].any()


def test_the_python_sieve_range_matches_the_reference() -> None:
    """The serial kernel, run as Python, marks B correctly from 0, at an offset."""
    out = np.zeros(705, np.uint8)
    python(sieve_range)(0, 700, PRIMES, out, 5)
    assert [bool(f) for f in out[5:]] == [is_in_b(n) for n in range(700)]


def test_the_counts_do_not_depend_on_the_number_of_threads() -> None:
    """One thread, two, and every core give the same tallies, chunks spanning segments."""
    spec = CountSpec(
        x_max=3 * 10**6 + 17,
        sets=SETS,
        histogram_sets=HIST_SETS,
        class_sets=CLASS_SETS,
        segment=2_500_001,
    )
    one = run(spec, threads=1)
    assert run(spec, threads=2) == one
    assert run(spec) == one


def test_the_python_tally_skips_words_with_nothing_found() -> None:
    """All-zero membership words leave every count at 0, by the early exits."""
    words = np.zeros(8, np.uint64)
    counts = np.zeros(2, np.int64)
    classes = np.zeros((1, 5), np.int64)
    hists = np.zeros((1, 3, 121), np.int64)
    python(tally_segment)(
        words,
        100,
        1,
        np.array([[0, 1], [0, 0]], np.int64),
        np.array([2, 1], np.int64),
        np.array([0, -1], np.int64),
        np.array([-1, 0], np.int64),
        5,
        counts,
        classes,
        hists,
        2,
    )
    assert counts.tolist() == [0, 0]
    assert not classes.any()
    assert not hists.any()


def test_packing_is_refused_on_a_big_endian_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """The words assume little-endian bytes; elsewhere packing stops with a message."""
    monkeypatch.setattr(sys, "byteorder", "big")
    with pytest.raises(RuntimeError, match="little-endian"):
        pack_bits(np.zeros(8, np.uint8))
