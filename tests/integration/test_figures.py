"""Integration tests: figures saved to files, with how they were made in their metadata."""

from __future__ import annotations

from pathlib import Path

from sums_of_two_squares_numerics.plots import residual_figure, save
from sums_of_two_squares_numerics.tables import Residuals

ONE = Residuals((0,), (1000, 10000), (130, 1100), (121.0, 1100.0))


def test_a_pdf_carries_its_provenance_and_no_date(tmp_path: Path) -> None:
    """The PDF holds the provenance as its Subject, no CreationDate; two saves are identical."""
    first, second = tmp_path / "a.pdf", tmp_path / "b.pdf"
    save(residual_figure([ONE]), first, "made by a test")
    save(residual_figure([ONE]), second, "made by a test")
    data = first.read_bytes()
    assert data.startswith(b"%PDF")
    assert b"made by a test" in data
    assert b"CreationDate" not in data
    assert data == second.read_bytes()


def test_a_png_carries_its_provenance(tmp_path: Path) -> None:
    """The PNG holds the provenance in a Description text chunk."""
    path = tmp_path / "a.png"
    save(residual_figure([ONE]), path, "made by a test")
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG")
    assert b"Description" in data
    assert b"made by a test" in data
