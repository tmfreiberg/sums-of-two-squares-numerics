sums-of-two-squares-numerics
============================

Numerical data on sums of two squares to test theory and conjectures.

This file is also README.txt, byte for byte, for reading as plain text.


Install
-------

With uv installed, in a clone:

    uv sync

uv sync builds .venv from uv.lock, the development tools included (a
dependency group).


Commands
--------

    uv run sots --version
    uv run sots --help

Exit status: 0 done, 1 a check failed, 2 could not run.


Checks
------

    uv run --locked python scripts/gate.py

runs every check: ruff format and lint, mypy, pydoclint, deptry, pytest
(unit, integration and end-to-end tests, with a 90 per cent coverage
floor), and hygiene (line endings, conflict markers, each Markdown file
matched by its plain-text copy). Nothing is merged until it passes.


Licence
-------

MIT: see LICENSE.


Layout
------

    src/sums_of_two_squares_numerics/    the package
    scripts/gate.py       the checks
    tests/                unit/, integration/, e2e/, marked by folder
    docs/dev/             the developer guide
