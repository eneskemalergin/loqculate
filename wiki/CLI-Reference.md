# CLI reference

loqculate v0.4.1. Subcommands: `fit`, `compare`. Both take `curve_data` then `filename_concentration_map`.

```bash
loqculate --version
loqculate fit --help
loqculate compare --help
```

## Shared flags (parsed for both commands)

| Flag | Default | Who actually uses it |
| --- | --- | --- |
| `--std_mult` | `2` | Passed to `lod(std_mult)` after fit. [PiecewiseCF](PiecewiseCF) and [PiecewiseWLS](PiecewiseWLS) honor it. [OriginalWLS](OriginalWLS) computes LOD inside `fit()` and ignores the later argument. |
| `--cv_thresh` | `0.20` | Passed to `loq(cv_thresh)` after fit. Honored by PiecewiseCF, PiecewiseWLS, [EmpiricalCV](EmpiricalCV). OriginalWLS and [OriginalCV](OriginalCV) ignore it after fit. Threshold sense is `<=` for `find_loq_threshold`, strict `<` for OriginalWLS. |
| `--bootreps` | `100` | Forwarded only when `--model` starts with `piecewise`. OriginalWLS keeps constructor `n_boot=100`. |
| `--min_noise_points` | `2` | Piecewise constructors only. OriginalWLS stores the value and does not use it in LOD. |
| `--min_linear_points` | `1` | Piecewise constructors only. Unused in OriginalWLS LOD. |
| `--sliding_window` | `3` | Piecewise constructors only. EmpiricalCV keeps constructor `3`. |
| `--multiplier_file` | unset | All models. CSV `peptide,multiplier`. Inner join. |
| `--output_path` | cwd | Created if missing. |
| `--plot` | `y` | `y` or `n`. |
| `--format` | `auto` | See [Input formats](Input-Formats). |
| `--chunk_size` | `100` | Peptides per worker batch (`fit`). At least 1. |
| `--n_threads` | `cpu_count - 2` | Worker processes. At least 1; `-1` means all CPUs. |

The LOD formula is not `noise + std_mult * sigma`. For the piecewise models it is $(c + \mathrm{std\_mult}\cdot\sigma - b)/a$. See [PiecewiseCF](PiecewiseCF).

## `fit`

```bash
loqculate fit DATA MAP [--model piecewise_cf] [--fast]
```

`--model`: `piecewise_cf`, `piecewise_wls`, `cv_empirical`, `original_wls`, `original_cv`.

`--fast`: [PiecewiseCF](PiecewiseCF) only. Delta LOQ first; bootstrap once if that value is infinite. Other models `sys.exit` with an error.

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

Unknown names exit and print `MODEL_REGISTRY` keys. Failed models on one peptide are logged and omitted from that peptide's overlay. No CSV of LOD/LOQ.
