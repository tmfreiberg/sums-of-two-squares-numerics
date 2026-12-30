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


TABLE_SPEC = """
x_max = 1000
sets = [[0], [0, 1], [0, 2], [0, 5], [0, 13], [0, 1, 2], [0, 1, 4], [0, 3, 4]]
"""


def test_table_prints_and_with_apply_writes_the_named_files(tmp_path: Path) -> None:
    """A dry run prints the table and writes nothing; --apply writes the CSV and the LaTeX."""
    spec = tmp_path / "spec.toml"
    spec.write_text(TABLE_SPEC, encoding="utf-8", newline="\n")
    out = tmp_path / "run"
    assert command("count", str(spec), str(out), "--apply").returncode == 0
    csv_file, tex_file = tmp_path / "t.csv", tmp_path / "t.tex"
    args = [
        "table",
        "main-terms",
        str(out),
        "--x",
        "100",
        "--x",
        "1000",
        "--set",
        "0",
        "--set",
        "1 0",
    ]
    dry = command(*args, "--csv", str(csv_file), "--tex", str(tex_file))
    assert dry.returncode == 0, dry.stderr
    assert "{0 1},1e3," in dry.stdout
    assert "Dry run: nothing written" in dry.stdout
    assert not csv_file.exists()
    real = command(*args, "--csv", str(csv_file), "--tex", str(tex_file), "--apply")
    assert real.returncode == 0, real.stderr
    assert csv_file.read_text(encoding="utf-8").count("\n{0 1},") == 2
    assert "$\\{0, 1\\}$ & $10^{3}$" in tex_file.read_text(encoding="utf-8")


def test_table_refuses_a_run_that_fails_verification_or_lacks_an_x(tmp_path: Path) -> None:
    """An edited run exits 1; an x the run never reached exits 2; --apply alone exits 2."""
    spec = tmp_path / "spec.toml"
    spec.write_text(TABLE_SPEC, encoding="utf-8", newline="\n")
    out = tmp_path / "run"
    assert command("count", str(spec), str(out), "--apply").returncode == 0
    assert command("table", "main-terms", str(out), "--set", "0 0").returncode == 2
    missing = command("table", "main-terms", str(out), "--set", "0")
    assert missing.returncode == 2
    assert "at x = 1000000000" in missing.stderr
    assert command("table", "main-terms", str(out), "--apply").returncode == 2
    counts = out / "counts.csv"
    counts.write_text(
        counts.read_text(encoding="utf-8") + "1,0,1\n", encoding="utf-8", newline="\n"
    )
    edited = command("table", "main-terms", str(out), "--x", "1000")
    assert edited.returncode == 1
    assert "fails verification" in edited.stderr


def test_plot_draws_from_a_run_and_saves_only_with_apply(tmp_path: Path) -> None:
    """A dry run reports the residuals and writes nothing; --apply saves a PDF and a PNG."""
    spec = tmp_path / "spec.toml"
    spec.write_text("x_max = 20000\nsets = [[0], [0, 1]]\n", encoding="utf-8", newline="\n")
    out = tmp_path / "run"
    assert command("count", str(spec), str(out), "--apply").returncode == 0
    pdf, png = tmp_path / "r.pdf", tmp_path / "r.png"
    args = ["plot", "residuals", str(out), str(pdf), str(png), "--set", "0", "--set", "0 1"]
    dry = command(*args)
    assert dry.returncode == 0, dry.stderr
    assert "{0 1}: 11 checkpoints from 1000 to 20000" in dry.stdout
    assert not pdf.exists()
    real = command(*args, "--apply")
    assert real.returncode == 0, real.stderr
    assert pdf.read_bytes().startswith(b"%PDF")
    assert png.read_bytes().startswith(b"\x89PNG")
    ratios = tmp_path / "q.png"
    assert command("plot", "ratios", str(out), str(ratios), "--set", "0", "--apply").returncode == 0
    assert ratios.read_bytes().startswith(b"\x89PNG")
    both = command("plot", "ratios-endpoint", str(out), "--set", "0")
    assert both.returncode == 0, both.stderr
    assert "rho_{1/2} {0}: 11 checkpoints from 1000 to 20000" in both.stdout
    assert command("plot", "residuals", str(out), "--apply").returncode == 2
    bad = command("plot", "residuals", str(out), str(tmp_path / "r.svg"))
    assert bad.returncode == 2
    assert ".pdf or .png" in bad.stderr
