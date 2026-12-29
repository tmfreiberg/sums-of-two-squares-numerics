"""End-to-end tests: the command run in a child process, as a user runs it."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "sums_of_two_squares_numerics"
SHORT = "sots"
NAME = "sums-of-two-squares-numerics"


def command(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the command with ``python -m``, stdin closed and a pinned environment."""
    env = os.environ | {"PYTHONIOENCODING": "utf-8", "NO_COLOR": "1"}
    return subprocess.run(
        [sys.executable, "-m", PACKAGE, *args],
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_version() -> None:
    """--version prints the installed version and exits 0."""
    result = command("--version")
    assert (result.returncode, result.stdout.strip()) == (0, f"{SHORT} {version(NAME)}")


def test_help() -> None:
    """--help prints the usage line and exits 0."""
    result = command("--help")
    assert (result.returncode, result.stdout.startswith(f"usage: {SHORT}")) == (0, True)


def test_an_unknown_subcommand_is_a_usage_error() -> None:
    """Exit status 2 from argparse, with the usage line."""
    result = command("frobnicate")
    assert result.returncode == 2
    assert f"usage: {SHORT}" in result.stderr
