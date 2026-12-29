"""Integration tests of the command in-process: count, verify, and where the code came from."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from sums_of_two_squares_numerics import cli, crosscheck
from sums_of_two_squares_numerics.runs import RunError

SPEC = "x_max = 300\nsets = [[0], [0, 1]]\n"


def spec_file(folder: Path, text: str = SPEC) -> Path:
    """Write a spec file and return its path."""
    path = folder / "spec.toml"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def test_count_and_verify_in_process(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Dry run, then --apply, then verify: exit 0 each time, and the files are there."""
    spec, out = spec_file(tmp_path), tmp_path / "run"
    assert cli.main(["count", str(spec), str(out)]) == 0
    assert not out.exists()
    assert cli.main(["count", str(spec), str(out), "--apply"]) == 0
    assert (out / "counts.csv").is_file()
    assert cli.main(["verify", str(out)]) == 0
    assert "every data file matches" in capsys.readouterr().out


def test_failures_are_one_line_with_exit_status_2_or_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bad spec and a failed write give 2 with one line; a run that does not verify gives 1."""
    assert cli.main(["count", str(spec_file(tmp_path, "x_max = 0")), str(tmp_path / "r")]) == 2
    assert capsys.readouterr().err.count("\n") == 1

    def refuse(*args: Any, **kwargs: Any) -> list[Path]:
        raise RunError("refused for the test")

    monkeypatch.setattr(cli, "apply_run", refuse)
    assert cli.main(["count", str(spec_file(tmp_path)), str(tmp_path / "r"), "--apply"]) == 2
    assert capsys.readouterr().err == "sots count: refused for the test\n"
    assert cli.main(["verify", str(tmp_path)]) == 1


def test_the_source_is_a_commit_or_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """In this checkout the source is a commit hash; without git it is 'unknown'."""
    assert re.fullmatch(r"[0-9a-f]{40}( plus uncommitted changes)?", cli.code_source())

    def no_git(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert cli.code_source() == "unknown"


def test_crosscheck_agrees_and_reports_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agreement exits 0 with a summary; a difference exits 1; a missing spec exits 2."""
    spec = spec_file(tmp_path, SPEC + "histogram_sets = [[0, 1]]\nclass_sets = [[0]]\n")
    assert cli.main(["crosscheck", str(spec)]) == 0
    assert "agree at all 21 checkpoints up to 300" in capsys.readouterr().out
    monkeypatch.setattr(crosscheck, "compare", lambda spec, threads: ["x = 1: differs"])
    assert cli.main(["crosscheck", str(spec)]) == 1
    assert capsys.readouterr().out == "x = 1: differs\n"
    assert cli.main(["crosscheck", str(tmp_path / "missing.toml")]) == 2
