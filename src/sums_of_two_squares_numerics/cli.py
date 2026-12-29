"""The ``sots`` command.

Numerical data on sums of two squares to test theory and conjectures.

The project's subcommands are added here as it grows; until then the
command has ``--version`` and ``--help``, and without arguments prints its
help. It stays thin: it parses, calls, and turns an expected failure into
one line and exit status 2.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import version

PROG = "sots"
DIST = "sums-of-two-squares-numerics"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser. The first subcommand the project adds brings
        ``add_subparsers`` with it.
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Numerical data on sums of two squares to test theory and conjectures.",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {version(DIST)}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Args:
        argv: The arguments; ``sys.argv[1:]`` if None.

    Returns:
        The exit status: 0 done, 1 a check failed, 2 could not run.
    """
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help(sys.stdout)
    return 0
