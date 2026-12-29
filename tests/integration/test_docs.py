"""Integration tests of the documentation: each Markdown file has its text copy."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHORT = "sots"


def test_every_markdown_file_has_a_text_copy() -> None:
    """X.md and X.txt hold the same bytes; AGENTS.md and CLAUDE.md, the agents', need none."""
    tracked = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for name in tracked or ["README.md"]:
        if Path(name).name in ("AGENTS.md", "CLAUDE.md"):
            continue
        markdown = ROOT / name
        assert markdown.read_bytes() == markdown.with_suffix(".txt").read_bytes(), name


def test_the_readme_names_the_command() -> None:
    """The README says how the command runs."""
    assert f"uv run {SHORT}" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_readme_spec_example_parses_to_the_sets_it_claims() -> None:
    """The spec file shown in the README is valid, and gives the 167 sets its timing names."""
    from sums_of_two_squares_numerics.runs import parse_spec

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = text.split("A spec file:\n\n", 1)[1].split("\n\n", 1)[0]
    spec = parse_spec("\n".join(line[4:] for line in block.splitlines()))
    assert len(spec.sets) == 167
    assert "167 sets" in text
    assert "sots count" in text
    assert "sots verify" in text
    assert "sots crosscheck" in text
