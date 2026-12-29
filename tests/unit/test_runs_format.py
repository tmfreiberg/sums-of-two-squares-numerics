"""Unit tests of the run files' formats: the spec, the tally's JSON, the CSV rows."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from sums_of_two_squares_numerics.cli import as_path
from sums_of_two_squares_numerics.counter import CountSpec, Tally, standard_checkpoints
from sums_of_two_squares_numerics.runs import (
    Plan,
    class_rows,
    count_rows,
    csv_text,
    describe,
    histogram_rows,
    parse_spec,
    tally_from_json,
    tally_to_json,
)
from sums_of_two_squares_numerics.tuples import admissible_sets

SPEC = """
x_max = 1000
sets = [[0], [0, 1, 2]]
pairs_up_to = 3
admissible = [[3, 6]]
histogram_sets = [[0, 1]]
class_sets = [[0], [0, 2]]
segment = 100
"""


def test_the_spec_lists_its_sets_then_pairs_then_admissible_sets_without_repeats() -> None:
    """Explicit sets first, {0,h} for h <= pairs_up_to, then admissible triples in [0, 6]."""
    spec = parse_spec(SPEC)
    triples = [t for t in admissible_sets(3, 6) if t != (0, 1, 2)]
    assert spec.sets == ((0,), (0, 1, 2), (0, 1), (0, 2), (0, 3), *triples)
    assert spec.checkpoints == standard_checkpoints(1000)
    assert (spec.segment, spec.modulus, spec.class_sets) == (100, 5, ((0,), (0, 2)))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("x_max = ", "not valid TOML"),
        ("x_max = 10\ncolour = 3", "unknown keys"),
        ("sets = [[0]]", "needs x_max"),
        ('x_max = "ten"', "integer"),
        ("x_max = true", "integer"),
        ("x_max = 10\nsets = [0, 1]", "list of lists"),
        ("x_max = 10\nadmissible = [[3]]", "k, width"),
        ("x_max = 10\ncheckpoints = [1.5]", "checkpoints"),
        ("x_max = 10\nsets = [[0]]\nclass_sets = [[0, 1]]", "not among"),
    ],
)
def test_a_bad_spec_is_refused_with_a_reason(text: str, message: str) -> None:
    """Bad TOML, unknown keys, missing or mistyped values, and CountSpec's own checks."""
    with pytest.raises(ValueError, match=message):
        parse_spec(text)


def test_a_tally_survives_json() -> None:
    """tally_from_json(tally_to_json(t)) == t."""
    tally = Tally(x=10, counts=(5, 2), classes=((1, 1, 1, 1, 1),), histograms=(((1, 2), (3,)),))
    assert tally_from_json(tally_to_json(tally)) == tally


def test_the_rows_name_each_set_and_skip_empty_cells() -> None:
    """counts, classes by residue, and histogram cells with their valuation vectors."""
    spec = CountSpec(x_max=10, sets=((0,), (0, 1)), histogram_sets=((0,),), class_sets=((0, 1),))
    cells_2 = [0] * 11
    cells_2[3] = 4
    tally = Tally(
        x=10,
        counts=(7, 3),
        classes=((0, 1, 1, 0, 1),),
        histograms=((tuple(cells_2), (6, 1) + (0,) * 5, (7,) + (0,) * 6),),
    )
    assert count_rows(spec, [tally]) == [["10", "0", "7"], ["10", "0 1", "3"]]
    assert class_rows(spec, [tally])[1] == ["10", "0 1", "5", "1", "1"]
    assert histogram_rows(spec, [tally]) == [
        ["10", "0", "2", "10", "3", "4"],
        ["10", "0", "3", "6", "0", "6"],
        ["10", "0", "3", "6", "1", "1"],
        ["10", "0", "5", "6", "0", "7"],
    ]


def test_csv_text_puts_comments_first_and_reads_back() -> None:
    """Comment lines start with '# '; the rest is CSV a reader parses to the rows given."""
    text = csv_text(["made here"], ["x", "set"], [["1", "0 1"]])
    assert text.startswith("# made here\n")
    body = [line for line in text.splitlines(keepends=True) if not line.startswith("#")]
    assert list(csv.reader(io.StringIO("".join(body)))) == [["x", "set"], ["1", "0 1"]]
    assert "\r" not in text


def test_describe_says_whether_the_run_is_new_or_resumed() -> None:
    """A plan with no tallies is new; one with tallies says where it resumes."""
    spec = parse_spec(SPEC)
    new = describe(Plan(spec, SPEC, Path("run"), ()))
    assert new[0].startswith("Count n = 1 .. 1000 for ")
    assert new[-1] == "A new run."
    resumed = describe(Plan(spec, SPEC, Path("run"), (Tally(x=100, counts=()),)))
    assert resumed[-1] == "Resumes after x = 100; 9 checkpoints to go."


def test_git_bash_paths_are_read_as_windows_paths() -> None:
    """/c/x is C:/x on Windows; other paths are left alone."""
    assert as_path("out/run").as_posix() == "out/run"
    expected = "D:/data/x" if as_path("/d").drive else "/d/data/x"
    assert as_path("/d/data/x").as_posix() == expected
