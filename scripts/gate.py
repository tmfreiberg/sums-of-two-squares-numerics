"""The gate: every check this repository must pass before anything is committed.

Run it from the repository root:

    python scripts/gate.py

(the repository's own command, where it has one, runs the same and saves the
output in tmp/gate.txt.)

Every check runs, even after one fails, and the last line says PASS or FAIL.
The exit status is 0 only if every check passed. The list of checks is
written once, here, so the gate means the same thing at the terminal, in the
notes and in CI.

The tool checks run through ``uv run --locked``, so they use the versions in
``uv.lock`` and refuse a lock that no longer matches ``pyproject.toml``. The
last check, hygiene, is done here: no CRLF in the index or the working tree, no
conflict markers left by a merge or a template update, notes in ASCII with
lines of at most 79 columns (their project_notes/ and summaries/ too), and
every Markdown file matched byte for byte by
a plain-text copy beside it (but AGENTS.md and CLAUDE.md, the agents' own).

Standard library only, and nothing from the package it checks, so that it runs
with any Python 3.12 and still runs when the package is broken.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

LOCKED = ("uv", "run", "--locked")
# The folder of plain-text notes, which hygiene checks: ASCII, lines of at
# most WIDTH columns. None in a repo that keeps no notes of its own. The
# notes in WIDE are exempt from the width: a copy of another project's file
# keeps its widths, and a list of commands is never wrapped.
NOTES: Path | None = None
WIDE: frozenset[str] = frozenset()
WIDTH = 79
# The notes' own subfolders, checked as the notes are: one file per session
# of how the project is made, and the summaries written from them.
NOTE_FOLDERS = ("project_notes", "summaries")
# Markdown whose names coding agents fix (they read them; no person needs a
# rendering), so they need no text copy.
AGENT_MARKDOWN: frozenset[str] = frozenset({"AGENTS.md", "CLAUDE.md"})
# Built from pieces so that this file does not trip its own check.
CONFLICT_MARKERS = (b"<" * 7 + b" ", b">" * 7 + b" ", b"<" * 7 + b"\n", b">" * 7 + b"\n")


@dataclass(frozen=True)
class Step:
    """One check of the gate.

    Attributes:
        name: A short name, shown in the summary.
        command: The command to run.
    """

    name: str
    command: tuple[str, ...]


STEPS = (
    Step("format", (*LOCKED, "ruff", "format", "--check", ".")),
    Step("lint", (*LOCKED, "ruff", "check", ".")),
    Step("types", (*LOCKED, "mypy")),
    Step("docstrings", (*LOCKED, "pydoclint", "src", "scripts")),
    Step("dependencies", (*LOCKED, "deptry", ".")),
    Step(
        "tests",
        (*LOCKED, "pytest", "-m", "not network and not slow", "--cov", "--cov-fail-under=90"),
    ),
)


def git_lines(root: Path, *args: str) -> list[str]:
    """Run git and return its output lines.

    Args:
        root: The repository.
        *args: The git subcommand and its arguments.

    Returns:
        The lines, empty if git failed.
    """
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=False
    )
    return result.stdout.splitlines() if result.returncode == 0 else []


def crlf_files(root: Path) -> list[str]:
    """List text files with CRLF in the index or the working tree.

    Files marked ``-text`` or ``binary`` in ``.gitattributes`` are left alone:
    their bytes are their content.

    Args:
        root: The repository.

    Returns:
        The paths, each with where the CRLF is.
    """
    found = []
    for entry in git_lines(root, "ls-files", "--eol"):
        info, _, path = entry.partition("\t")
        if "-text" in info or "binary" in info:
            continue
        fields = info.split()
        where = [f for f in fields[:2] if f.endswith(("/crlf", "/mixed"))]
        if where:
            found.append(f"{path} ({' '.join(where)})")
    return found


def has_conflict_marker(data: bytes) -> bool:
    """Say whether file contents hold a merge conflict marker at a line start.

    Args:
        data: The file's bytes.

    Returns:
        True if a line starts with seven ``<`` or seven ``>`` and a space or the line end.
    """
    return any(data.startswith(m) or b"\n" + m in data for m in CONFLICT_MARKERS)


def note_problems(name: str, data: bytes) -> list[str]:
    """Check one note: ASCII, and no line wider than ``WIDTH``.

    Args:
        name: The note's path, as git gives it.
        data: Its bytes.

    Returns:
        One line per problem; empty if there is none.
    """
    if not data.isascii():
        return [f"not ASCII: {name}"]
    if Path(name).name in WIDE:
        return []
    wide = [n for n, line in enumerate(data.decode("ascii").splitlines(), 1) if len(line) > WIDTH]
    if wide:
        where = ", ".join(map(str, wide[:5]))
        return [f"lines over {WIDTH} columns in {name}: {where}"]
    return []


def is_note(name: str) -> bool:
    """Say whether a file is one of the notes hygiene checks.

    Args:
        name: The file's path, as git gives it.

    Returns:
        True for a .txt file in ``NOTES``, or in one of its ``NOTE_FOLDERS``.
    """
    if NOTES is None or not name.endswith(".txt"):
        return False
    folder = Path(name).parent
    return folder == NOTES or (folder.parent == NOTES and folder.name in NOTE_FOLDERS)


def hygiene(root: Path) -> list[str]:
    """Check line endings, conflict markers, the notes, and Markdown's text copies.

    Args:
        root: The repository.

    Returns:
        One line per problem; empty if there is none.
    """
    problems = [f"CRLF: {path}" for path in crlf_files(root)]
    candidates = git_lines(root, "ls-files", "--cached", "--others", "--exclude-standard")
    for name in sorted(set(candidates)):
        path = root / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        if has_conflict_marker(data):
            problems.append(f"conflict marker: {name}")
        if is_note(name):
            problems += note_problems(name, data)
        if name.endswith(".md") and Path(name).name not in AGENT_MARKDOWN:
            mirror = path.with_suffix(".txt")
            if not mirror.is_file() or mirror.read_bytes() != data:
                problems.append(f"no identical text copy beside it ({mirror.name}): {name}")
    return problems


def run_step(step: Step, root: Path) -> bool:
    """Run one step, its output going straight through.

    Args:
        step: The step.
        root: The folder to run it in.

    Returns:
        True if it passed.
    """
    print(f"== {step.name}: {shlex.join(step.command)}", flush=True)
    try:
        return subprocess.run(step.command, cwd=root, check=False).returncode == 0
    except FileNotFoundError:
        print(f"{step.command[0]} is not installed or not on PATH", flush=True)
        return False


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check and print a summary.

    Args:
        argv: Unused; the gate takes no arguments.

    Returns:
        0 if every check passed, 1 otherwise.
    """
    del argv
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    root = Path.cwd()
    results = {step.name: run_step(step, root) for step in STEPS}
    print("== hygiene: line endings, conflict markers, notes, text copies", flush=True)
    problems = hygiene(root)
    for problem in problems:
        print(f"  {problem}")
    results["hygiene"] = not problems
    print("== summary")
    for name, passed in results.items():
        print(f"  {'pass' if passed else 'FAIL'}  {name}")
    passed = all(results.values())
    print("GATE: PASS" if passed else "GATE: FAIL", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
