"""Integration tests of run directories: writing, refusing, resuming, verifying."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from sums_of_two_squares_numerics import runs
from sums_of_two_squares_numerics.reference import count_bh
from sums_of_two_squares_numerics.runs import (
    COUNTS_NAME,
    DATA_NAMES,
    MANIFEST_NAME,
    STATE_NAME,
    RunError,
    apply_run,
    plan_run,
    replace_file,
    verify_run,
)

SPEC = """
x_max = 2000
sets = [[0], [0, 1], [0, 2], [0, 1, 2]]
histogram_sets = [[0], [0, 1, 2]]
class_sets = [[0], [0, 1]]
segment = 300
"""


class StopRunError(Exception):
    """Stands in for a run stopped part way."""


def write_spec(folder: Path, text: str = SPEC) -> Path:
    """Write a spec file into a folder and return its path."""
    path = folder / "spec.toml"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def apply(plan: runs.Plan, lines: list[str] | None = None) -> list[Path]:
    """Carry out a plan with a fixed clock and the lines collected."""
    collected = lines if lines is not None else []
    return apply_run(
        plan, program="sots test", source="test", clock=lambda: 0.0, report=collected.append
    )


def read_rows(path: Path) -> list[list[str]]:
    """Read a data file's rows, skipping its comment lines and header."""
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")
    ]
    return list(csv.reader(io.StringIO("\n".join(lines))))[1:]


def test_a_new_run_writes_its_files_and_counts_match_the_reference(tmp_path: Path) -> None:
    """counts.csv holds B_H(x) at every checkpoint, equal to the one-at-a-time count."""
    out = tmp_path / "run"
    lines: list[str] = []
    written = apply(plan_run(write_spec(tmp_path), out), lines)
    assert [p.name for p in written] == [*DATA_NAMES, MANIFEST_NAME]
    assert lines[-1] == "x = 2000: saved, 0.0 s"
    names = {"0": (0,), "0 1": (0, 1), "0 2": (0, 2), "0 1 2": (0, 1, 2)}
    rows = read_rows(out / COUNTS_NAME)
    assert len(rows) == 4 * 29  # 1..9, 10..90, 100..900, 1000, 2000
    for x, name, count in rows[-8:]:
        assert int(count) == count_bh(names[name], int(x))
    assert (out / COUNTS_NAME).read_text(encoding="utf-8").startswith("# sots test, source test\n")
    assert verify_run(out) == []


def test_each_histogram_sums_to_its_count_in_the_files(tmp_path: Path) -> None:
    """For every checkpoint, set and prime, the cells in histograms.csv sum to B_H(x)."""
    out = tmp_path / "run"
    apply(plan_run(write_spec(tmp_path), out))
    counts = {(x, name): int(c) for x, name, c in read_rows(out / COUNTS_NAME)}
    sums: dict[tuple[str, str, str], int] = {}
    for x, name, prime, _cap, _vector, count in read_rows(out / "histograms.csv"):
        sums[(x, name, prime)] = sums.get((x, name, prime), 0) + int(count)
    assert sums
    for (x, name, _prime), total in sums.items():
        assert total == counts[(x, name)]


def test_an_interrupted_run_resumes_and_ends_with_the_same_files(tmp_path: Path) -> None:
    """Stopped after the 15th checkpoint and resumed, a run writes what an unbroken run writes."""
    whole = tmp_path / "whole"
    apply(plan_run(write_spec(tmp_path), whole))

    broken = tmp_path / "broken"
    seen: list[str] = []

    def stop_after_fifteen(line: str) -> None:
        seen.append(line)
        if len(seen) == 15:
            raise StopRunError

    with pytest.raises(StopRunError):
        apply_run(
            plan_run(write_spec(tmp_path), broken),
            program="sots test",
            source="test",
            clock=lambda: 0.0,
            report=stop_after_fifteen,
        )
    assert not (broken / COUNTS_NAME).exists()
    plan = plan_run(write_spec(tmp_path), broken)
    assert plan.start is not None
    assert plan.start.x == 60
    apply(plan)
    for name in (*DATA_NAMES, MANIFEST_NAME):
        assert (broken / name).read_bytes() == (whole / name).read_bytes(), name


def test_a_finished_run_is_never_written_over(tmp_path: Path) -> None:
    """Planning into a finished run directory is refused, and a data file is opened exclusively."""
    out = tmp_path / "run"
    apply(plan_run(write_spec(tmp_path), out))
    with pytest.raises(RunError, match="finished run"):
        plan_run(write_spec(tmp_path), out)
    with pytest.raises(RunError, match="never written over"):
        runs.write_new(out / COUNTS_NAME, "x\n")


def test_a_directory_with_another_spec_or_no_state_is_refused(tmp_path: Path) -> None:
    """A run started with another spec, a non-run folder, or a file, is not resumed."""
    out = tmp_path / "run"
    plan = plan_run(write_spec(tmp_path), out)
    with pytest.raises(StopRunError):
        apply_run(plan, program="p", source="s", clock=lambda: 0.0, report=_raise)
    with pytest.raises(RunError, match="different spec"):
        plan_run(write_spec(tmp_path, SPEC.replace("2000", "3000")), out)
    (out / STATE_NAME).write_text('{"format": 0}', encoding="utf-8")
    with pytest.raises(RunError, match="does not match"):
        plan_run(write_spec(tmp_path), out)
    (tmp_path / "plain").mkdir()
    with pytest.raises(RunError, match="not a run directory"):
        plan_run(write_spec(tmp_path), tmp_path / "plain")
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    with pytest.raises(RunError, match="not a directory"):
        plan_run(write_spec(tmp_path), tmp_path / "afile")


def _raise(line: str) -> None:
    """Stop a run at its first checkpoint."""
    raise StopRunError(line)


def test_an_unreadable_or_invalid_spec_is_refused(tmp_path: Path) -> None:
    """A missing spec file, or one CountSpec refuses, gives a RunError naming the file."""
    with pytest.raises(RunError, match="cannot read"):
        plan_run(tmp_path / "missing.toml", tmp_path / "run")
    with pytest.raises(RunError, match="needs x_max"):
        plan_run(write_spec(tmp_path, "sets = [[0]]"), tmp_path / "run")


def test_verify_finds_a_changed_a_missing_and_an_unlisted_file(tmp_path: Path) -> None:
    """Edits after the run, deleted files, a short manifest, and an unfinished run are reported."""
    out = tmp_path / "run"
    apply(plan_run(write_spec(tmp_path), out))
    with (out / COUNTS_NAME).open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("1,0,1\n")
    (out / "classes.csv").rename(tmp_path / "moved.csv")
    manifest = out / MANIFEST_NAME
    lines = manifest.read_text(encoding="utf-8").splitlines()
    manifest.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8", newline="\n")
    assert verify_run(out) == [
        f"changed since the run: {COUNTS_NAME}",
        "missing: classes.csv",
        "not in the manifest: histograms.csv",
    ]
    assert verify_run(tmp_path) == [f"no {MANIFEST_NAME} in {tmp_path}: the run is not finished"]


def test_replace_file_retries_while_the_file_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rename refused twice succeeds on the third try; refused every time, it raises."""
    target = tmp_path / "state.json"
    real_replace = Path.replace
    refusals = [PermissionError, PermissionError]

    def flaky(source: Path, destination: Path) -> Path:
        if refusals:
            raise refusals.pop()
        return real_replace(source, destination)

    monkeypatch.setattr(Path, "replace", flaky)
    waits: list[float] = []
    replace_file(target, "{}\n", sleep=waits.append)
    assert target.read_text(encoding="utf-8") == "{}\n"
    assert len(waits) == 2

    def always(source: Path, destination: Path) -> Path:
        raise PermissionError("held")

    monkeypatch.setattr(Path, "replace", always)
    with pytest.raises(PermissionError):
        replace_file(target, "{}\n", sleep=waits.append)
