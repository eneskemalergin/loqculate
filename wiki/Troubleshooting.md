# Troubleshooting

## `loqculate: command not found`

The environment that ran the install is not the one on `PATH`. Use `uv run loqculate` from the checkout, or see [Installation](Installation).

## `--fast requires --model piecewise_cf`

`--fast` is [PiecewiseCF](PiecewiseCF) only. The Python `loq(method="delta")` path does not fall back to bootstrap; the CLI flag does, once, when delta LOQ is infinite.

## Infinite LOD or LOQ

A stored result. Causes depend on the model:

- [PiecewiseCF](PiecewiseCF) / [PiecewiseWLS](PiecewiseWLS): $a\le 0$, too few noise observations, LOD above $\max(x)$, or the CV grid never holds `<= cv_thresh` for `sliding_window` consecutive **grid** points.
- Delta: $n_L<3$, no covariance, or the kink band covers the crossing.
- [OriginalWLS](OriginalWLS): different LOD inner-point guard; LOQ needs a grid point with CV **strictly** `<` threshold.
- [EmpiricalCV](EmpiricalCV) / [OriginalCV](OriginalCV): no LOD. LOQ infinite if no qualifying concentration level.

Look at `--plot y` before lowering `cv_thresh`.

## `--cv_thresh` or `--bootreps` seemed to do nothing

Each model uses only some flags ([CLI reference](CLI-Reference), Shared flags). A flag the chosen model does not use prints `WARNING: --<flag> does not apply to <model>`. Check stderr.

## Peptide count looks low

Runs without a map entry are left out, and stderr lists them (`runs in the data have no entry in the concentration map`). Check the case and the extension of the names in the map. A multiplier file also leaves out peptides it does not list, and says how many. Join rules: [Input formats](Input-Formats).

## `WARNING: Use DIA-NN diann_report.tsv instead of pr_matrix!`

Header had `Stripped.Sequence` without `Precursor.Quantity`. Detection chose `diann_matrix`.

## Generic CSV still wants a map path

The second positional is always required. Generic layout does not join on it.

## Skyline or Spectronaut not detected

Header substrings, not extensions. Skyline needs `Total Area Fragment`, `Peptide Sequence`, and `File Name`. Spectronaut needs `PEP.StrippedSequence`. Pass `--format` if the header was rewritten.

## No `figuresofmerit.csv` from `compare`

`compare` only writes overlay plots.

## `ERROR processing ...` on one peptide

Logged to stderr. The row is written with `nan` for each value that was not computed, so it cannot be mistaken for an undetermined (infinite) LOD or LOQ. The run continues and exits 0 as long as one peptide has a result.

## `ERROR: a worker failed on ...` and exit status 1

A worker process died, for example when the machine ran out of memory, and its peptides are written as `nan`. `figuresofmerit.csv` still has every peptide. Rerun with a lower `--n_threads`. Exit statuses: [CLI reference](CLI-Reference).
