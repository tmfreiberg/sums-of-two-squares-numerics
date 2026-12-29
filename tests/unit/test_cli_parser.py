"""Unit tests of the command's parser and entry point."""

from __future__ import annotations

import runpy
import sys
from importlib.metadata import version

import pytest

from sums_of_two_squares_numerics import cli

PACKAGE = "sums_of_two_squares_numerics"
SHORT = "sots"
NAME = "sums-of-two-squares-numerics"


def test_without_a_subcommand_the_help_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    """No subcommand yet: the command prints its help and exits 0."""
    assert cli.main([]) == 0
    assert capsys.readouterr().out.startswith(f"usage: {SHORT}")


def test_python_dash_m_runs_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``python -m`` and the package's name, with --version, print the installed version."""
    monkeypatch.setattr(sys, "argv", [SHORT, "--version"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module(PACKAGE, run_name="__main__")
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"{SHORT} {version(NAME)}"
