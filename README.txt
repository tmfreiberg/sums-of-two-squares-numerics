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
    uv run sots count SPEC OUT [--apply] [--threads N]
    uv run sots verify OUT
    uv run sots crosscheck SPEC [--threads N]
    uv run sots table NAME RUN [--set "0 1"]... [--x X]...
                          [--csv FILE] [--tex FILE] [--apply]
    uv run sots plot NAME RUN [FILE...] [--set "0 1"]... [--apply]

Exit status: 0 done, 1 a check failed, 2 could not run.

count reads a spec file (TOML) and says what it would count, writing
nothing; with --apply it counts B(x) and B_H(x) exactly for n from 1 to
x_max, saving its state in the run directory OUT at each checkpoint. Run
again on an unfinished OUT, it resumes from the last checkpoint. At the
end it writes counts.csv, classes.csv and histograms.csv, each once (a
file that exists is never written over), and MANIFEST.sha256 with their
checksums. Each data file begins with comment lines ("#") giving the
program, the commit it came from, the range and the conventions. verify
checks the data files against the manifest. crosscheck counts as a spec
says twice, by the counter and by an independent numpy sieve that holds
every n in memory (so x_max is at most 5 * 10^7, about 1 GB), and lists
every count, class or histogram where the two differ; it writes nothing.
--threads sets how many threads count (default: every core); the counts
do not depend on it.

table checks a finished run against its manifest, makes one of the
paper's tables from its counts and prints it as CSV; with --apply it
writes it to the CSV and LaTeX files named, replacing them. --set and
--x choose the sets and the x (checkpoints j * 10^m the run reached);
the defaults are the paper's. The tables:

    main-terms   B_H(x) against the frozen main term S(H) int_2^x rho^k
                 and the refined I_H(x), with the two ratios
    refined      the predicted ratio to first and second order in
                 1/log x (exact D_H, E_H), by the integral, the observed
                 ratio, and B_H/I_H; for {0,1} and {0,1,2}
    refined-half the same with rho_{1/2} in I_H and I_0
    refined-excess  B_H/I_H - 1 in percent, rho_{1/3} and rho_{1/2},
                 for {0} and the refined sets
    pairs        (R_h/sigma(h) - 1) log x for {0,h}, h <= 100, where R_h
                 = B_{0,h}/B_{0,1} and sigma(h) = S({0,h})/S({0,1}),
                 against D_{0,h} - D_{0,1}, the second order and the
                 integrals
    pairs-summary  the RMS over h of those columns and of their misses
    pairs-half, pairs-summary-half, split-pairs-half, reflection-half
                 the same with rho_{1/2} in the integral column
    pairs-paper  for the paper's fifteen pairs: dD, the observed value,
                 the rho_{1/2} integral, and their gap in Poisson units
    split-pairs  (R_h - 1) (log x)^2 for the 14 h <= 100 with every
                 prime factor 1 mod 4, against E_{0,h} - E_{0,1}
    reflection   B_{0,1,4}/B_{0,3,4} against 3/2 and its corrections
    residuals    B_H/I_H and (B_H - I_H)/sqrt(I_H) at every checkpoint
                 from 10^3 up, for the main-terms sets
    endpoint     the same with rho_{1/3} (the u integral over [0, 1/3],
                 the paper's rho) beside rho_{1/2} (over [0, 1/2])
    endpoint-share  at the paper's x, (I_H[rho_{1/2}] - I_H[rho_{1/3}])
                 / (B_H - I_H[rho_{1/3}]): how much of the excess of the
                 count over I_H the endpoint accounts for
    two-adic-cap  I_H with rho_{1/2} for {0,1,4} and {0,3,4} with the
                 2-adic valuations in S(H; u) capped at 20 and 30,
                 against the exact I_H (which caps nothing), and the
                 residuals
    excess-root-x  (B_H - I_H)/sqrt(x) with each rho at every checkpoint
                 from 10^6, for {0,1,4}, {0,3,4} and {0,1}
    pairs-root-x  (B_H - I_H)/sqrt(x) with rho_{1/2} for {0} and the
                 pairs {0, h}, h <= 100, at the paper's x; times sqrt(h);
                 whether h is in B, and is m^2 or 2m^2; the noise
                 scale sqrt(I_H/x)
    pairs-squarefree  the same times sqrt(c(h)), c(h) the squarefree
                 part of h (h = c m^2), for h in B
    pair-families  for h = 1, 2, 5, 10, 13: the n = c(h) a^2 <= x, all
                 in B_{0,h}, against the model's count of them and the
                 whole excess B_H - I_H
    single-families  the same for {0}: the n = c a^2 <= x (c = 1, 2, 9,
                 49) against the model, the rest of B, and the paper
                 repo's heuristic 0.786 (log x)^(-3/4) beside them
    sign-test    R(x) = (B - I_{0}) (log x)^(3/4)/sqrt(x), rho_{1/2}, by
                 decade on a run's grid, the signs of B - I_{0}, and
                 (R - 0.785944) (log x)^(3/4) (the paper repo's kappa)
    sign-exact   B(m) - I_{0}(m+1) at every integer m to 10^8, by the
                 crosscheck sieve: the sign of B - I_{0} at every real x
    sign-zeros   Z = B - I_{0} - M(2) - J(x) by decade on a run's grid,
                 J the paper repo's left-cut term (computed here), and
                 Z (log x)^(3/2)/sqrt(x)

plot draws a figure from a finished run (checked against its manifest
first), prints what it shows, and with --apply saves it to each FILE
named, .pdf or .png. residuals: (B_H - I_H)/sqrt(I_H) against x, one
panel per set; ratios: B_H/I_H - 1 against x, the same panels, on a log
scale when every value is positive (symmetric-log, linear within 10^-7
of 0, otherwise). residuals-endpoint and ratios-endpoint draw the same
with rho_{1/3} and rho_{1/2} in each panel. sign: R(x) against x with
the line kappa, from a run with {0} (--set 0); zeros: Z (log
x)^(3/2)/sqrt(x) against x. How a figure was made is in the file's
metadata (the PDF's Subject, the PNG's Description), not on the image.

The files in results/ were made by

    uv run sots table main-terms runs/1e12 --apply \
        --csv results/main-terms-1e12.csv --tex results/main-terms-1e12.tex
    uv run sots table refined runs/1e12 --apply \
        --csv results/refined-1e12.csv --tex results/refined-1e12.tex

and the same for pairs, pairs-summary, split-pairs and reflection, each
to results/NAME-1e12.csv and .tex (also endpoint-share, two-adic-cap,
excess-root-x, pairs-root-x, pairs-squarefree, the four -half pair
tables, pairs-paper (at --x 1000000000000), refined-half,
refined-excess (at --x 1000000000 --x 9000000000 --x 1000000000000),
pair-families, single-families, sign-test, sign-exact and sign-zeros,
the last three from runs/sign-1e12); residuals and endpoint to their
CSV only; and

    uv run sots plot residuals runs/1e12 --apply \
        results/residuals-1e12.pdf results/residuals-1e12.png
    uv run sots plot ratios runs/1e12 --apply \
        results/ratios-1e12.pdf results/ratios-1e12.png

and the same for residuals-endpoint and ratios-endpoint, to
results/NAME-1e12.pdf and .png.

Each file's comment lines name the command, the commit and the checksum
of the counts it read. A table takes up to two minutes (the pair tables
compute D and E exactly for 100 pairs).

A spec file:

    x_max = 1000000000
    sets = [[0], [0, 1, 2], [0, 1, 4], [0, 3, 4]]
    pairs_up_to = 100          # adds {0, h} for 1 <= h <= 100
    admissible = [[3, 12]]     # adds the admissible triples in [0, 12]
    histogram_sets = [[0], [0, 1], [0, 2], [0, 9], [0, 1, 2]]
    class_sets = [[0], [0, 1], [0, 2], [0, 5]]
    modulus = 5                # residue classes of n, for class_sets
    checkpoints = []           # empty: j * 10^m (j = 1..9) and x_max
    segment = 16777216         # how many n are sieved at a time

Sets are written from 0 upwards. histogram_sets get, for p = 2, 3, 5, the
counts of (nu_p(n + h_1), ..., nu_p(n + h_k)), capped at 10, 6 and 6.
The counter needs about 3 seconds per 10^8 on one core for the 167 sets
of this example (measured once, on one machine).


Data
----

runs/1e12 is that spec with x_max = 10^12: counts.csv, classes.csv and
histograms.csv at 109 checkpoints, with spec.toml and MANIFEST.sha256
(check it with sots verify runs/1e12). It took 4 h 6 min on 6 threads.
B(x) is one less than DDNS2022 Table 2 at 10^9 to 10^12, and N(10^12;
5, 0) one less than its Table 3, as they count n = 0; the other classes
agree exactly. Of its Table 4, the rows a = 1 agree exactly; the rows a
= 0 print 3906419030 for h = 1 and 4062607000 for h = 5, where this run
gives 3906418942 and 4062607214 (one less for n = 0 would be 3906419029
and 4062606999).
The counts of {0, 1} and {0, 1, 2} at x = 1, ..., 9 * 10^9 are each one
less than in FKR2017 Figures 2 and 3, which count n from 0.


Checks
------

    uv run --locked python scripts/gate.py

runs every check: ruff format and lint, mypy, pydoclint, deptry, pytest
(unit, integration and end-to-end tests, with a 90 per cent coverage
floor), and hygiene (line endings, conflict markers, each Markdown file
matched by its plain-text copy). Nothing is merged until it passes.
Tests marked slow (second quadratures, larger cut-offs, a fit at large x)
are left out of it; run them with

    uv run --locked pytest -m slow

before a release and after changing the numerical modules.


Citing
------

CITATION.cff holds the citation; GitHub's "Cite this repository" and
Zenodo read it. Each release is archived on Zenodo with a DOI. To cite
the software, use the concept DOI, which covers every version and
resolves to the latest:

    https://doi.org/10.5281/zenodo.25819582

Version 0.1.0 alone is https://doi.org/10.5281/zenodo.25819583.


Licence
-------

MIT: see LICENSE.


Layout
------

    src/sums_of_two_squares_numerics/    the package
    scripts/gate.py       the checks
    tests/                unit/, integration/, e2e/, marked by folder
    runs/                 finished runs: the data files and their manifest
    results/              the paper's tables, made from runs/ by sots table
    docs/dev/             the developer guide
    CITATION.cff          how to cite the software
