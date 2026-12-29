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

Without a subcommand it prints its help. It stays thin: it parses, calls
``runs``, prints, and turns an expected failure into one line and exit
status 2 (1 when a check finds a problem). The clock and the code's source
(a git commit, where there is one) are taken here and passed in.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

from sums_of_two_squares_numerics import crosscheck
from sums_of_two_squares_numerics.runs import (
    RunError,
    apply_run,
    describe,
    parse_spec,
    plan_run,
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


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser, with the subcommands count, verify and crosscheck.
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
    parser.print_help(sys.stdout)
    return 0
