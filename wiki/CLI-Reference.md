# CLI reference

loqculate v0.4.2. Subcommands: `fit`, `compare`. Both take `curve_data` then `filename_concentration_map`.

```bash
loqculate --version
loqculate fit --help
loqculate compare --help
```

## Shared flags (parsed for both commands)

| Flag                  | Default            | Used by                   |
| --------------------- | ------------------ | ------------------------- |
| `--std_mult`          | `2`                | piecewise, `original_wls` |
| `--cv_thresh`         | `0.20`             | every model               |
| `--bootreps`          | `100`              | piecewise, `original_wls` |
| `--min_noise_points`  | `2`                | piecewise                 |
| `--min_linear_points` | `1`                | piecewise                 |
| `--sliding_window`    | `3`                | piecewise, `cv_empirical` |
| `--multiplier_file`   | unset              | every model               |
| `--output_path`       | cwd                | both commands             |
| `--plot`              | `y`                | both commands             |
| `--format`            | `auto`             | both commands             |
| `--chunk_size`        | `100`              | `fit`                     |
| `--n_threads`         | `max(1, CPUs - 2)` | `fit`                     |

- "piecewise" is `piecewise_cf` and `piecewise_wls`. [OriginalWLS](OriginalWLS) takes `--std_mult`, `--cv_thresh`, and `--bootreps` in its constructor, [OriginalCV](OriginalCV) takes `--cv_thresh`, and [EmpiricalCV](EmpiricalCV) takes `--sliding_window`.
- A flag set to a value other than its default that a chosen model does not use prints a warning naming the model. `compare` warns the same way about `--n_threads` and `--chunk_size`, since it runs in one process.
- The threshold sense is `<=` for every model except OriginalWLS, which uses strict `<`.
- `--chunk_size` is at least 1. `--n_threads` is at least 1, or `-1` for all CPUs.
- `--multiplier_file` is a CSV with `peptide` and `multiplier` ([Input formats](Input-Formats)). `--output_path` is created if missing. `--plot` is `y` or `n`.

The LOD formula is not `noise + std_mult * sigma`. For the piecewise models it is $(c + \mathrm{std\_mult}\cdot\sigma - b)/a$. See [PiecewiseCF](PiecewiseCF).

## `fit`

```bash
loqculate fit DATA MAP [--model piecewise_cf] [--fast]
```

`--model`: `piecewise_cf`, `piecewise_wls`, `cv_empirical`, `original_wls`, `original_cv`.

`--fast`: [PiecewiseCF](PiecewiseCF) only. Delta LOQ first; bootstrap once if that value is infinite. Other models `sys.exit` with an error.

With `--plot y`, each peptide's figure comes from a refit with the same options and seed, so it marks the LOD and LOQ of its row in `figuresofmerit.csv`; with `--fast` it marks the row's LOQ. A peptide whose fit failed gets no figure.

A peptide that raises during the fit or the LOD or LOQ computation is logged to stderr and still written, with `nan` for each value that was not computed. `inf` means undetermined, never an error. The run continues, and a closing line on stderr counts these peptides.

`figuresofmerit.csv` has one row per peptide, in the order the peptides first appear in the input. A field with a comma or a quote is quoted. Rows go to a new temporary file in the same directory first (`.figuresofmerit.csv.<random>.tmp`), which replaces an earlier `figuresofmerit.csv` only when every row is written, so a run stopped before then leaves the earlier table as it was.

When a worker process fails, the peptides it was given are written as `nan`, and stderr names the error and counts them.

Exit status:

- `0`: every peptide was processed and at least one has a result. Some fits may have failed; stderr counts them.
- `1`: a worker failed, no peptide has a result, or the input could not be read.
- `2`: the command line is invalid, for example `--chunk_size 0`.

## `compare`

```bash
loqculate compare DATA MAP [--models piecewise_cf,piecewise_wls]
```

Each model is built with the shared flags it uses, and `--std_mult` and `--cv_thresh` reach the overlay. Unknown names exit and print `MODEL_REGISTRY` keys. Failed models on one peptide are logged and omitted from that peptide's overlay. The run ends with how many plots it wrote. No CSV of LOD/LOQ.
