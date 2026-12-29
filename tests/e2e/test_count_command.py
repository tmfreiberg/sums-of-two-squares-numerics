"""End-to-end tests of ``sots count`` and ``sots verify``, run as a user runs them."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "sums_of_two_squares_numerics"

SPEC = """
x_max = 500
sets = [[0], [0, 1]]
histogram_sets = [[0, 1]]
class_sets = [[0]]
"""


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


def test_count_without_apply_writes_nothing(tmp_path: Path) -> None:
    """The dry run describes the run, says how to start it, and creates no directory."""
    spec = tmp_path / "spec.toml"
    spec.write_text(SPEC, encoding="utf-8", newline="\n")
    result = command("count", str(spec), str(tmp_path / "run"))
    assert result.returncode == 0
    assert "Count n = 1 .. 500 for 2 sets" in result.stdout
    assert "Run again with --apply" in result.stdout
    assert not (tmp_path / "run").exists()


def test_count_with_apply_writes_a_run_that_verify_accepts(tmp_path: Path) -> None:
    """--apply reports each checkpoint and the files; verify then exits 0, and 1 after an edit."""
    spec = tmp_path / "spec.toml"
    spec.write_text(SPEC, encoding="utf-8", newline="\n")
    out = tmp_path / "run"
    result = command("count", str(spec), str(out), "--apply")
    assert result.returncode == 0, result.stderr
    assert "x = 500: saved" in result.stdout
    assert f"Next: sots verify {out}" in result.stdout
    assert command("verify", str(out)).returncode == 0
    counts = out / "counts.csv"
    counts.write_text(
        counts.read_text(encoding="utf-8") + "1,0,1\n", encoding="utf-8", newline="\n"
    )
    checked = command("verify", str(out))
    assert (checked.returncode, checked.stdout.strip()) == (1, "changed since the run: counts.csv")


def test_a_bad_spec_gives_one_line_and_exit_status_2(tmp_path: Path) -> None:
    """An unknown key in the spec is reported in one line on stderr, no traceback."""
    spec = tmp_path / "spec.toml"
    spec.write_text("x_max = 10\ncolour = 1\n", encoding="utf-8", newline="\n")
    result = command("count", str(spec), str(tmp_path / "run"))
    assert result.returncode == 2
    assert result.stderr.strip() == f"sots count: {spec}: unknown keys in the spec: colour"
