# AGENTS.md: sums-of-two-squares-numerics

Numerical data on sums of two squares to test theory and conjectures.

Notes for coding agents working in this repo. Claude Code reads this
file through `CLAUDE.md`, which holds the one line `@AGENTS.md`.

## The gate

Run from the repo root before every commit:

    uv run --locked python scripts/gate.py

## Layout

- `docs/dev/standards.txt`: how the code, the tests and the documents are
  written. Read it before writing code.
- `docs/dev/architecture.txt`: the developer guide: the layout, each module's
  job, how a run flows, how it is tested.
- `src/sums_of_two_squares_numerics/`: the package; its command is `sots`.
- `tests/`: unit, integration and e2e tests, one folder each; the network tier
  is marked by hand and never part of the gate.
- `scripts/gate.py`: the gate above; CI runs the same.
- `README.md`: the user's guide, with `README.txt` its plain-text copy, kept
  identical.
- `.github/`: the check and audit workflows, and Dependabot's settings.

## Do not touch

- `LICENSE`: the licence; never changed without the author.
- `uv.lock`: written by uv; changed only by `uv lock` or `uv sync`.
