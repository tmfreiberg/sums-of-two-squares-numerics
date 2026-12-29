"""Run files for the counter: the spec file, the run directory, restarting, data files.

A run is a directory. It holds the spec as given (spec.toml), the tallies
reached so far (state.json, replaced whole at each checkpoint, so that an
interrupted run resumes from its last checkpoint), and, when the run ends,
the data files: counts.csv, classes.csv and histograms.csv, each opened for
exclusive creation, so that nothing is ever written over, and
MANIFEST.sha256, their checksums. Each data file starts with comment lines
("#") giving the program, its source, the range, the conventions and the
spec's checksum.

Planning (``plan_run``) only reads; ``apply_run`` writes. The clock, the
program's description and the progress report are passed in, so that the
logic is tested without them. The counting itself is ``counter.run``; the
sets come from the spec file, generated where it asks (``pairs_up_to``,
``admissible``) by ``tuples``.

This module never deletes a file, never writes outside the run directory,
and never writes a data file that exists.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
import tomllib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sums_of_two_squares_numerics.counter import (
    DEFAULT_SEGMENT,
    HIST_CAPS,
    HIST_PRIMES,
    CountSpec,
    Tally,
    cell_vector,
    run,
)
from sums_of_two_squares_numerics.tuples import admissible_sets

SPEC_NAME = "spec.toml"
STATE_NAME = "state.json"
MANIFEST_NAME = "MANIFEST.sha256"
COUNTS_NAME = "counts.csv"
CLASSES_NAME = "classes.csv"
HISTOGRAMS_NAME = "histograms.csv"
DATA_NAMES = (COUNTS_NAME, CLASSES_NAME, HISTOGRAMS_NAME)
STATE_FORMAT = 1
SPEC_KEYS = frozenset(
    {
        "x_max",
        "sets",
        "pairs_up_to",
        "admissible",
        "histogram_sets",
        "class_sets",
        "modulus",
        "checkpoints",
        "segment",
    }
)
CONVENTIONS = (
    "n runs over 1 <= n <= x; B is the set of sums of two squares, 0 included;",
    "a set H counts the n with n + h in B for every h in H; a set is written",
    "as its elements separated by spaces; residues are of n; valuations are",
    "capped (nu_2 at 10, nu_3 and nu_5 at 6), the cap standing for 'cap or",
    "more'; a histogram cell not listed is 0.",
)
# Indexers, antivirus and sync clients can hold a new file for a moment.
REPLACE_TRIES = 10


class RunError(Exception):
    """A run directory or spec file that cannot be used as asked."""


def set_name(h_set: Sequence[int]) -> str:
    """Write a set as its elements separated by spaces.

    Args:
        h_set: The set.

    Returns:
        The name used in the data files.

    Example:
        >>> set_name((0, 1, 4))
        '0 1 4'
    """
    return " ".join(str(h) for h in h_set)


def _int(data: dict[str, Any], key: str, default: int | None = None) -> int:
    """Read an integer from the spec, or its default.

    Args:
        data: The parsed spec.
        key: The key.
        default: The value if the key is absent; None makes it required.

    Returns:
        The integer.

    Raises:
        ValueError: If the key is required and absent, or not an integer.
    """
    value = data.get(key, default)
    if value is None:
        raise ValueError(f"the spec needs {key}")
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    return value


def _sets(data: dict[str, Any], key: str) -> list[tuple[int, ...]]:
    """Read a list of sets from the spec.

    Args:
        data: The parsed spec.
        key: The key.

    Returns:
        The sets, as tuples, in the order given; empty if absent.

    Raises:
        ValueError: If the value is not a list of lists of integers.
    """
    value = data.get(key, [])
    if not isinstance(value, list) or not all(
        isinstance(s, list) and all(isinstance(h, int) for h in s) for s in value
    ):
        raise ValueError(f"{key} must be a list of lists of integers")
    return [tuple(s) for s in value]


def parse_spec(text: str) -> CountSpec:
    """Read a spec file's text into a CountSpec.

    The sets counted are, in this order and without repeats: those listed
    under ``sets``; {0, h} for 1 <= h <= ``pairs_up_to``; and for each
    [k, width] under ``admissible``, the admissible k-sets in [0, width].

    Args:
        text: The TOML text.

    Returns:
        The spec, checked.

    Raises:
        ValueError: If the text is not TOML, has an unknown key, or a value
            of the wrong type or out of range (CountSpec's own checks).
    """
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"the spec is not valid TOML: {error}") from error
    unknown = sorted(set(data) - SPEC_KEYS)
    if unknown:
        raise ValueError(f"unknown keys in the spec: {', '.join(unknown)}")
    sets = _sets(data, "sets")
    sets += [(0, h) for h in range(1, _int(data, "pairs_up_to", 0) + 1)]
    windows = data.get("admissible", [])
    if not isinstance(windows, list) or not all(
        isinstance(w, list) and len(w) == 2 and all(isinstance(v, int) for v in w) for w in windows
    ):
        raise ValueError("admissible must be a list of [k, width] pairs")
    for k, width in windows:
        sets += admissible_sets(k, width)
    checkpoints = data.get("checkpoints", [])
    if not isinstance(checkpoints, list) or not all(isinstance(c, int) for c in checkpoints):
        raise ValueError("checkpoints must be a list of integers")
    return CountSpec(
        x_max=_int(data, "x_max"),
        sets=tuple(dict.fromkeys(sets)),
        histogram_sets=tuple(_sets(data, "histogram_sets")),
        class_sets=tuple(_sets(data, "class_sets")),
        modulus=_int(data, "modulus", 5),
        checkpoints=tuple(checkpoints),
        segment=_int(data, "segment", DEFAULT_SEGMENT),
    )


def tally_to_json(tally: Tally) -> dict[str, Any]:
    """Return a tally as JSON-ready data.

    Args:
        tally: The tally.

    Returns:
        Its fields as lists of integers.
    """
    return {
        "x": tally.x,
        "counts": list(tally.counts),
        "classes": [list(c) for c in tally.classes],
        "histograms": [[list(c) for c in h] for h in tally.histograms],
    }


def tally_from_json(data: dict[str, Any]) -> Tally:
    """Return the tally that ``tally_to_json`` wrote.

    Args:
        data: The JSON data.

    Returns:
        The tally.
    """
    return Tally(
        x=int(data["x"]),
        counts=tuple(int(c) for c in data["counts"]),
        classes=tuple(tuple(int(c) for c in row) for row in data["classes"]),
        histograms=tuple(
            tuple(tuple(int(c) for c in cells) for cells in per_prime)
            for per_prime in data["histograms"]
        ),
    )


def count_rows(spec: CountSpec, tallies: Iterable[Tally]) -> list[list[str]]:
    """Return the rows of counts.csv: x, set, count.

    Args:
        spec: The run.
        tallies: The tallies at the checkpoints, increasing.

    Returns:
        One row per checkpoint and set, as strings.
    """
    return [
        [str(t.x), set_name(h), str(c)]
        for t in tallies
        for h, c in zip(spec.sets, t.counts, strict=True)
    ]


def class_rows(spec: CountSpec, tallies: Iterable[Tally]) -> list[list[str]]:
    """Return the rows of classes.csv: x, set, modulus, residue, count.

    Args:
        spec: The run.
        tallies: The tallies at the checkpoints, increasing.

    Returns:
        One row per checkpoint, class set and residue, as strings.
    """
    return [
        [str(t.x), set_name(h), str(spec.modulus), str(r), str(c)]
        for t in tallies
        for h, row in zip(spec.class_sets, t.classes, strict=True)
        for r, c in enumerate(row)
    ]


def histogram_rows(spec: CountSpec, tallies: Iterable[Tally]) -> list[list[str]]:
    """Return the rows of histograms.csv: x, set, prime, cap, valuations, count.

    Only cells with a non-zero count are written.

    Args:
        spec: The run.
        tallies: The tallies at the checkpoints, increasing.

    Returns:
        One row per checkpoint, histogram set, prime and non-empty cell.
    """
    rows = []
    for t in tallies:
        for h, per_prime in zip(spec.histogram_sets, t.histograms, strict=True):
            for k, cells in enumerate(per_prime):
                for cell, c in enumerate(cells):
                    if c:
                        vector = set_name(cell_vector(cell, len(h), k))
                        rows.append(
                            [
                                str(t.x),
                                set_name(h),
                                str(HIST_PRIMES[k]),
                                str(HIST_CAPS[k]),
                                vector,
                                str(c),
                            ]
                        )
    return rows


def csv_text(comments: Sequence[str], header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Write comment lines, a header and rows as CSV text with LF line ends.

    Args:
        comments: Lines to put first, each after "# ".
        header: The column names.
        rows: The rows.

    Returns:
        The text.
    """
    buffer = io.StringIO()
    for line in comments:
        buffer.write(f"# {line}\n")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def sha256_text(text: str) -> str:
    """Return the SHA-256 of a text, encoded as UTF-8.

    Args:
        text: The text.

    Returns:
        The hex digest.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Plan:
    """A run as planned: what to count, where, and from where.

    Attributes:
        spec: What to count.
        spec_text: The spec file's text, as read.
        out: The run directory.
        reached: The tallies already saved there, increasing; empty for a
            new run.
    """

    spec: CountSpec
    spec_text: str
    out: Path
    reached: tuple[Tally, ...]

    @property
    def start(self) -> Tally | None:
        """The tally to continue from: the last one saved, or None."""
        return self.reached[-1] if self.reached else None


def plan_run(spec_path: Path, out: Path) -> Plan:
    """Read a spec and look at the run directory, writing nothing.

    A run directory that does not exist is a new run. One that exists must
    hold the same spec and a state, and no data files: it is resumed.

    Args:
        spec_path: The spec file.
        out: The run directory.

    Returns:
        The plan.

    Raises:
        RunError: If the spec cannot be read or is invalid, or the
            directory exists and is not an unfinished run of the same spec.
    """
    try:
        spec_text = spec_path.read_text(encoding="utf-8")
    except OSError as error:
        raise RunError(f"cannot read the spec {spec_path}: {error.strerror}") from error
    try:
        spec = parse_spec(spec_text)
    except ValueError as error:
        raise RunError(f"{spec_path}: {error}") from error
    if not out.exists():
        return Plan(spec, spec_text, out, ())
    if not out.is_dir():
        raise RunError(f"{out} exists and is not a directory")
    finished = [name for name in (*DATA_NAMES, MANIFEST_NAME) if (out / name).exists()]
    if finished:
        raise RunError(
            f"{out} holds a finished run ({', '.join(finished)}); choose a new directory"
        )
    if not (out / SPEC_NAME).is_file() or not (out / STATE_NAME).is_file():
        raise RunError(f"{out} exists but is not a run directory (no {SPEC_NAME} and {STATE_NAME})")
    if (out / SPEC_NAME).read_text(encoding="utf-8") != spec_text:
        raise RunError(f"{out} was started with a different spec")
    state = json.loads((out / STATE_NAME).read_text(encoding="utf-8"))
    if state.get("format") != STATE_FORMAT or state.get("spec_sha256") != sha256_text(spec_text):
        raise RunError(f"{out / STATE_NAME} does not match the spec or this program's format")
    reached = tuple(tally_from_json(t) for t in state["reached"])
    return Plan(spec, spec_text, out, reached)


def describe(plan: Plan) -> list[str]:
    """Say in a few lines what a plan will do.

    Args:
        plan: The plan.

    Returns:
        The lines, without line ends.
    """
    spec = plan.spec
    remaining = [c for c in spec.checkpoints if plan.start is None or c > plan.start.x]
    lines = [
        f"Count n = 1 .. {spec.x_max} for {len(spec.sets)} sets "
        f"({len(spec.histogram_sets)} with histograms, {len(spec.class_sets)} by n mod "
        f"{spec.modulus}), {len(spec.checkpoints)} checkpoints, segments of {spec.segment}.",
        f"Run directory: {plan.out}",
    ]
    if plan.start is None:
        lines.append("A new run.")
    else:
        lines.append(f"Resumes after x = {plan.start.x}; {len(remaining)} checkpoints to go.")
    return lines


def write_new(path: Path, text: str) -> None:
    """Write a file that must not exist yet, with LF line ends.

    Args:
        path: The file.
        text: Its text.

    Raises:
        RunError: If the file exists.
    """
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    except FileExistsError as error:
        raise RunError(f"{path} exists; data files are never written over") from error


def replace_file(path: Path, text: str, sleep: Callable[[float], None] = time.sleep) -> None:
    """Replace a file whole, by writing a temporary file beside it and renaming.

    Args:
        path: The file.
        text: Its new text.
        sleep: Waits between retries.

    Raises:
        PermissionError: If the rename is still refused after the retries.
    """
    temporary = path.with_name(path.name + ".new")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    for attempt in range(REPLACE_TRIES):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            sleep(0.1 * (attempt + 1))


def apply_run(
    plan: Plan,
    *,
    program: str,
    source: str,
    clock: Callable[[], float],
    report: Callable[[str], None],
    threads: int | None = None,
) -> list[Path]:
    """Count as planned, saving the state at each checkpoint, then write the data files.

    Args:
        plan: The plan, from ``plan_run``.
        program: The program and its version, for the files' comments.
        source: Where the code came from (a commit, say), for the same.
        clock: Seconds, for the progress report.
        report: Called with one line at each checkpoint.
        threads: How many threads to count with; every core if None.

    Returns:
        The data files and the manifest written.
    """
    out = plan.out
    if not plan.reached:
        out.mkdir(parents=True, exist_ok=True)
        write_new(out / SPEC_NAME, plan.spec_text)
    spec_sha = sha256_text(plan.spec_text)
    reached = list(plan.reached)
    started = clock()

    def save(tally: Tally) -> None:
        reached.append(tally)
        state = {
            "format": STATE_FORMAT,
            "spec_sha256": spec_sha,
            "reached": [tally_to_json(t) for t in reached],
        }
        replace_file(out / STATE_NAME, json.dumps(state) + "\n")
        report(f"x = {tally.x}: saved, {clock() - started:.1f} s")

    run(plan.spec, start=plan.start, on_checkpoint=save, threads=threads)
    comments = [
        f"{program}, source {source}",
        f"n from 1 to {plan.spec.x_max}; spec sha256 {spec_sha}",
        *CONVENTIONS,
    ]
    tables = {
        COUNTS_NAME: (("x", "set", "count"), count_rows(plan.spec, reached)),
        CLASSES_NAME: (
            ("x", "set", "modulus", "residue", "count"),
            class_rows(plan.spec, reached),
        ),
        HISTOGRAMS_NAME: (
            ("x", "set", "prime", "cap", "valuations", "count"),
            histogram_rows(plan.spec, reached),
        ),
    }
    written = []
    manifest = []
    for name, (header, rows) in tables.items():
        text = csv_text(comments, header, rows)
        write_new(out / name, text)
        manifest.append(f"{sha256_text(text)}  {name}\n")
        written.append(out / name)
    write_new(out / MANIFEST_NAME, "".join(manifest))
    written.append(out / MANIFEST_NAME)
    return written


def verify_run(out: Path) -> list[str]:
    """Check a finished run's data files against its manifest.

    Args:
        out: The run directory.

    Returns:
        One line per problem; empty if every file matches.
    """
    manifest = out / MANIFEST_NAME
    if not manifest.is_file():
        return [f"no {MANIFEST_NAME} in {out}: the run is not finished"]
    problems = []
    listed = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        listed.add(name)
        path = out / name
        if not path.is_file():
            problems.append(f"missing: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"changed since the run: {name}")
    problems += [f"not in the manifest: {name}" for name in DATA_NAMES if name not in listed]
    return problems
