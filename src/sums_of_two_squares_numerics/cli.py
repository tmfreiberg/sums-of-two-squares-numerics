"""The ``sots`` command.

Numerical data on sums of two squares to test theory and conjectures.

Subcommands:

- ``count SPEC OUT``: plan a counter run from a spec file into a run
  directory and say what it would do; with ``--apply``, count, saving the
  state at each checkpoint, then write the data files. Run again on an
  unfinished directory, it resumes.
- ``verify OUT``: check a finished run's data files against its manifest.
- ``crosscheck SPEC``: count as the spec says (x_max at most 5 * 10^7) by
  the counter and by the second method of ``crosscheck``, and list every
  difference. It writes nothing.
- ``table NAME RUN``: make one of the paper's tables from a finished run's
  counts (the run is verified first) and print it; with ``--apply``, also
  write it to the CSV and LaTeX files named by ``--csv`` and ``--tex``.
- ``plot NAME RUN FILE...``: draw a figure (residuals, or ratios: B_H/I_H
  - 1) from a finished run's counts (verified first); with ``--apply``,
  save it to each FILE named (.pdf or .png).

Without a subcommand it prints its help. It stays thin: it parses, calls
``runs``, prints, and turns an expected failure into one line and exit
status 2 (1 when a check finds a problem). The clock and the code's source
(a git commit, where there is one) are taken here and passed in.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

from sums_of_two_squares_numerics import crosscheck, plots, tables
from sums_of_two_squares_numerics.integrals import HALF
from sums_of_two_squares_numerics.runs import (
    RunError,
    apply_run,
    describe,
    parse_spec,
    plan_run,
    replace_file,
    set_name,
    verify_run,
)

PROG = "sots"
DIST = "sums-of-two-squares-numerics"


def as_path(text: str) -> Path:
    """Read a path given on the command line, Git Bash's /c/... form included.

    Args:
        text: The path as typed.

    Returns:
        The path; on Windows "/c/x" becomes "C:/x".

    Example:
        >>> as_path("data/run").as_posix()
        'data/run'
    """
    match = re.fullmatch(r"/([a-zA-Z])(/.*)?", text)
    if os.name == "nt" and match:
        return Path(f"{match[1].upper()}:{match[2] or '/'}")
    return Path(text)


def code_source() -> str:
    """Say which commit the package's code comes from, and whether it was changed.

    Returns:
        The commit's hash, with " plus uncommitted changes" where the
        tracked files differ from it; "unknown" outside a git checkout.
    """
    here = Path(__file__).resolve().parent
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=here,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head} plus uncommitted changes" if changed else head


def parse_set(text: str) -> tuple[int, ...]:
    """Read a set H as typed: its elements separated by spaces.

    Args:
        text: The set, e.g. "0 1 4".

    Returns:
        Its elements, increasing.

    Raises:
        argparse.ArgumentTypeError: If an element is not an integer, or H is
            empty or repeats one.

    Example:
        >>> parse_set("0 4 1")
        (0, 1, 4)
    """
    try:
        elements = [int(part) for part in text.split()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"a set is integers separated by spaces, got {text!r}"
        ) from error
    if not elements or len(set(elements)) != len(elements):
        raise argparse.ArgumentTypeError(f"a set needs distinct elements, got {text!r}")
    return tuple(sorted(elements))


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser, with the subcommands count, verify, crosscheck, table and plot.
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Numerical data on sums of two squares to test theory and conjectures.",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {version(DIST)}")
    commands = parser.add_subparsers(dest="command")
    count = commands.add_parser(
        "count",
        help="count B_H(x) as a spec file says (a dry run unless --apply)",
        description="Plan a counter run; with --apply, count and write the data files. "
        "An unfinished run directory is resumed from its last checkpoint.",
    )
    count.add_argument("spec", help="the spec file (TOML)")
    count.add_argument("out", help="the run directory: new, or an unfinished run to resume")
    count.add_argument(
        "--apply", action="store_true", help="count and write; without it, nothing is written"
    )
    count.add_argument("--threads", type=int, help="threads to count with (default: every core)")
    check = commands.add_parser(
        "verify",
        help="check a finished run's data files against its manifest",
        description="Check each data file of a finished run against MANIFEST.sha256.",
    )
    check.add_argument("out", help="the run directory")
    second = commands.add_parser(
        "crosscheck",
        help="compare the counter with a second method (x_max at most 5 * 10^7)",
        description="Count as the spec says by the counter and by an independent numpy "
        "sieve, and list every difference. Writes nothing.",
    )
    second.add_argument("spec", help="the spec file (TOML)")
    second.add_argument("--threads", type=int, help="threads for the counter (default: every core)")
    table = commands.add_parser(
        "table",
        help="make a table for the paper from a finished run (prints it; writes with --apply)",
        description="Verify the run, make the table from its counts and print it as CSV; "
        "with --apply, write it to the files named by --csv and --tex, replacing them.",
    )
    table.add_argument("name", choices=sorted(tables.TABLES), help="the table")
    table.add_argument("run", help="a finished run directory")
    table.add_argument("--csv", help="the CSV file to write")
    table.add_argument("--tex", help="the LaTeX file to write")
    table.add_argument(
        "--set",
        dest="sets",
        type=parse_set,
        action="append",
        help='a set H, its elements in quotes, e.g. "0 1 4"; repeat for several '
        "(default: the paper's sets)",
    )
    table.add_argument(
        "--x",
        type=int,
        action="append",
        help="an x, a checkpoint of the run (j * 10^m); repeat for several "
        "(default: 10^9, 10^10, 10^11, 10^12)",
    )
    table.add_argument(
        "--apply", action="store_true", help="write the named files; without it, nothing is written"
    )
    figure = commands.add_parser(
        "plot",
        help="draw a figure for the paper from a finished run (saves with --apply)",
        description="Verify the run and draw the figure from its counts; with --apply, "
        "save it to each file named (.pdf or .png), replacing it.",
    )
    figure.add_argument("name", choices=sorted(plots.FIGURES), help="the figure")
    figure.add_argument("run", help="a finished run directory")
    figure.add_argument("files", nargs="*", help="the files to save: .pdf or .png")
    figure.add_argument(
        "--set",
        dest="sets",
        type=parse_set,
        action="append",
        help='a set H, e.g. "0 1 4"; repeat for several (default: the paper\'s sets)',
    )
    figure.add_argument(
        "--apply", action="store_true", help="save the files; without it, nothing is written"
    )
    return parser


def count_command(spec: str, out: str, apply: bool, threads: int | None = None) -> int:
    """Plan a run, and carry it out if asked.

    Args:
        spec: The spec file, as typed.
        out: The run directory, as typed.
        apply: Whether to count and write.
        threads: Threads to count with; every core if None.

    Returns:
        0 done, 2 could not run.
    """
    try:
        plan = plan_run(as_path(spec), as_path(out))
    except RunError as error:
        print(f"{PROG} count: {error}", file=sys.stderr)
        return 2
    for line in describe(plan):
        print(line)
    if not apply:
        print("Dry run: nothing written. Run again with --apply to count.")
        return 0
    try:
        written = apply_run(
            plan,
            program=f"{PROG} {version(DIST)}",
            source=code_source(),
            clock=time.monotonic,
            report=lambda line: print(line, flush=True),
            threads=threads,
        )
    except (RunError, OSError) as error:
        print(f"{PROG} count: {error}", file=sys.stderr)
        return 2
    for path in written:
        print(f"Wrote {path}")
    print(f"Next: {PROG} verify {out}")
    return 0


def verify_command(out: str) -> int:
    """Check a finished run against its manifest and say what was found.

    Args:
        out: The run directory, as typed.

    Returns:
        0 if every file matches, 1 otherwise.
    """
    problems = verify_run(as_path(out))
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print(f"{out}: every data file matches the manifest")
    return 0


def crosscheck_command(spec: str, threads: int | None = None) -> int:
    """Compare the counter with the second method on a spec, and say what was found.

    Args:
        spec: The spec file, as typed.
        threads: Threads for the counter; every core if None.

    Returns:
        0 if the two agree, 1 if they differ, 2 if they could not run.
    """
    try:
        parsed = parse_spec(as_path(spec).read_text(encoding="utf-8"))
        problems = crosscheck.compare(parsed, threads)
    except (OSError, ValueError) as error:
        print(f"{PROG} crosscheck: {error}", file=sys.stderr)
        return 2
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print(
        f"The counter and the second method agree at all {len(parsed.checkpoints)} "
        f"checkpoints up to {parsed.x_max}: {len(parsed.sets)} sets, "
        f"{len(parsed.class_sets)} by class, {len(parsed.histogram_sets)} with histograms."
    )
    return 0


def table_command(
    name: str,
    run: str,
    csv_out: str | None,
    tex_out: str | None,
    apply: bool,
    xs: Sequence[int] | None = None,
    sets: Sequence[tuple[int, ...]] | None = None,
) -> int:
    """Make a table from a finished run, print it, and write it if asked.

    Args:
        name: The table, a key of ``tables.TABLES``.
        run: The run directory, as typed.
        csv_out: The CSV file to write, as typed, or None.
        tex_out: The LaTeX file to write, as typed, or None.
        apply: Whether to write.
        xs: The x; the paper's if None.
        sets: The sets H; the table's own if None.

    Returns:
        0 done, 1 the run fails verification, 2 could not run.
    """
    if apply and not (csv_out or tex_out):
        print(f"{PROG} table: --apply needs --csv or --tex", file=sys.stderr)
        return 2
    directory = as_path(run)
    problems = verify_run(directory)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"{PROG} table: {run} fails verification; no table made", file=sys.stderr)
        return 1
    build, headings = tables.TABLES[name]
    counts_file = directory / "counts.csv"
    try:
        made = build(
            tables.read_counts(counts_file),
            sets=sets or tables.DEFAULT_SETS[name],
            xs=xs or tables.PAPER_XS,
        )
    except (OSError, ValueError) as error:
        print(f"{PROG} table: {error}", file=sys.stderr)
        return 2
    digest = hashlib.sha256(counts_file.read_bytes()).hexdigest()
    made = dataclasses.replace(
        made,
        notes=(
            *made.notes,
            f"made by {PROG} {version(DIST)}, source {code_source()}: {PROG} table {name} {run}",
            f"from {run}/counts.csv, sha256 {digest}",
        ),
    )
    print(made.csv_text(), end="")
    if not apply:
        print("Dry run: nothing written. Run again with --apply and --csv or --tex to write.")
        return 0
    try:
        for target, text in ((csv_out, made.csv_text()), (tex_out, made.latex_text(headings))):
            if target:
                replace_file(as_path(target), text)
                print(f"Wrote {target}")
    except OSError as error:
        print(f"{PROG} table: {error}", file=sys.stderr)
        return 2
    return 0


def _verified_counts(command: str, run: str) -> tuple[tables.Counts, str] | int:
    """Verify a run and read its counts.

    Args:
        command: The subcommand, for messages.
        run: The run directory, as typed.

    Returns:
        The counts and the sha256 of counts.csv; or the exit status, 1 if
        the run fails verification, 2 if it could not be read.
    """
    directory = as_path(run)
    problems = verify_run(directory)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"{PROG} {command}: {run} fails verification; nothing made", file=sys.stderr)
        return 1
    counts_file = directory / "counts.csv"
    try:
        return tables.read_counts(counts_file), hashlib.sha256(counts_file.read_bytes()).hexdigest()
    except (OSError, ValueError) as error:
        print(f"{PROG} {command}: {error}", file=sys.stderr)
        return 2


def plot_command(
    name: str,
    run: str,
    files: Sequence[str],
    apply: bool,
    sets: Sequence[tuple[int, ...]] | None = None,
) -> int:
    """Draw a figure from a finished run, say what it holds, and save it if asked.

    Args:
        name: The figure, a key of ``plots.FIGURES``.
        run: The run directory, as typed.
        files: The files to save, as typed.
        apply: Whether to save.
        sets: The sets H; the paper's if None.

    Returns:
        0 done, 1 the run fails verification, 2 could not run.
    """
    if apply and not files:
        print(f"{PROG} plot: --apply needs a file to save", file=sys.stderr)
        return 2
    bad = [f for f in files if Path(f).suffix.lower() not in (".pdf", ".png")]
    if bad:
        print(f"{PROG} plot: a figure is saved as .pdf or .png, not {bad[0]}", file=sys.stderr)
        return 2
    read = _verified_counts("plot", run)
    if isinstance(read, int):
        return read
    counts, digest = read
    chosen = sets or tables.MAIN_TERM_SETS
    try:
        data = plots.residuals(counts, chosen)
        half = plots.residuals(counts, chosen, HALF) if name in plots.WITH_HALF else None
    except ValueError as error:
        print(f"{PROG} plot: {error}", file=sys.stderr)
        return 2
    for label, items in (("rho_{1/3}", data), ("rho_{1/2}", half or [])):
        for item in items:
            values = item.normalised()
            print(
                f"{label} {{{set_name(item.h_set)}}}: {len(values)} checkpoints from "
                f"{item.xs[0]} to {item.xs[-1]}; residual at the last {values[-1]:.2f}, "
                f"range {min(values):.2f} to {max(values):.2f}; "
                f"B_H/I_H - 1 at the last {item.relative()[-1]:.3e}"
            )
    if not apply:
        print("Dry run: nothing written. Run again with --apply and the files to save.")
        return 0
    provenance = (
        f"made by {PROG} {version(DIST)}, source {code_source()}: {PROG} plot {name} {run}; "
        f"from {run}/counts.csv, sha256 {digest}"
    )
    figure = plots.FIGURES[name](data, half)
    try:
        for target in files:
            plots.save(figure, as_path(target), provenance)
            print(f"Wrote {target}")
    except OSError as error:
        print(f"{PROG} plot: {error}", file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Args:
        argv: The arguments; ``sys.argv[1:]`` if None.

    Returns:
        The exit status: 0 done, 1 a check failed, 2 could not run.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "count":
        return count_command(args.spec, args.out, args.apply, args.threads)
    if args.command == "verify":
        return verify_command(args.out)
    if args.command == "crosscheck":
        return crosscheck_command(args.spec, args.threads)
    if args.command == "plot":
        return plot_command(args.name, args.run, args.files, args.apply, args.sets)
    if args.command == "table":
        return table_command(args.name, args.run, args.csv, args.tex, args.apply, args.x, args.sets)
    parser.print_help(sys.stdout)
    return 0
