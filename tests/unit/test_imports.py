"""The gate must run when the package is broken: it imports only the standard library."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STANDALONE = [
    ROOT / "scripts" / "gate.py",
]


def imported_modules(path: Path) -> set[str]:
    """Return the top-level names of every module a file imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(".relative" if node.level else (node.module or "").split(".")[0])
    return names


@pytest.mark.parametrize("path", STANDALONE, ids=lambda p: p.name)
def test_imports_only_the_standard_library(path: Path) -> None:
    """Nothing from the package, nothing installed, no relative imports."""
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    assert imported_modules(path) - allowed == set()
