# Changelog

<!-- markdownlint-disable MD024 -->

All notable changes to `loqculate` are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [0.4.2] - 2026-12-11

Correctness release. Input files are checked before any join, a `fit` run keeps one row per peptide and never loses an earlier table, each model gets the flags it takes, and the Pino 2020 ports state where they differ from the scripts. With the default flags, LOD and LOQ values on the datasets in `data/` do not change; inputs the models cannot use now raise an error or are reported instead of giving numbers. A failed fit is written as `nan`, and `fit` exits 1 when peptides were not processed or none has a result.

### Changed

- **Citation.** The README cites the Pino 2020 paper by its published title, journal, and DOI (*Journal of Proteome Research* 19(3), 1147-1153, doi:10.1021/acs.jproteome.9b00666). The previous entry gave another title and a DOI that belongs to an unrelated paper. `CITATION.cff` lists the paper under `references`.
- A `vX.Y.Z` tag runs the same CI workflow before it creates a GitHub Release. Lint or test failure stops the release.
- Linux 3.12 CI still prints a coverage report. It does not upload to Codecov.
- Dependabot is one monthly PR into `dev`, grouping `uv` and GitHub Actions. Not one PR per package.
- **Concentration map.** The map is checked before any join: a file name listed twice, a concentration that is not a number, or a negative one raises `ValueError` naming the entry; spaces around names and values are stripped. Every format but generic joins its runs to the map the same way, and runs or map entries that do not match are reported on stderr. A read where no run matches raises `ValueError` instead of returning nothing. The generic format no longer opens the map.
- **Missing areas** still count as 0 (not detected), as in the Pino 2020 scripts; the reader now reports how many it filled.
- **Multiplier file.** A peptide listed twice, or a multiplier that is blank, zero, negative, or not a number, raises `ValueError`. Peptide IDs get the reader's `:` removal for DIA-NN and Spectronaut, and the number of peptides left out is reported.
- **`fit` output.** `figuresofmerit.csv` lists peptides in the order they first appear in the input, and is written to a new temporary file in the same directory first (from `tempfile`, so no existing path or symlink is opened), which replaces an earlier table only when every row is written. `stream_csv_writer` works the same way and quotes fields that need it.
- **`fit` exit status.** 1 when a worker failed or no peptide has a result; the peptides of a failed worker are written as `nan`. A run where only some fits failed still exits 0, and stderr counts those peptides.
- **`--chunk_size`** must be at least 1, and **`--n_threads`** at least 1 or `-1`; other values stop at parsing with status 2.
- Each worker process receives only its own chunk of the data, not the whole table.
- **Model flags.** `fit`, its figures, and `compare` build each model with the flags it takes: `--bootreps`, `--std_mult`, and `--cv_thresh` reach `OriginalWLS`, `--cv_thresh` reaches `OriginalCV`, and `--sliding_window` reaches `EmpiricalCV`; these models ignored them before. A flag set to a non-default value that the chosen model does not use prints a warning, as do `--n_threads` and `--chunk_size` with `compare`. With the default flags no value changes.
- **`fit` figures** come from a refit with the run's flags, so each marks the LOD and LOQ of its row, including the delta-method LOQ under `--fast`; a peptide whose fit failed gets no figure. `plot_calibration` takes an optional `loq` to mark instead of `model.loq(cv_thresh)`.
- **`compare`** passes `--std_mult` and `--cv_thresh` to the overlay and ends with the number of plots it wrote.
- **`OriginalWLS`** returns an infinite LOD, not `nan`, when fewer than two points lie below the knot, and an infinite LOQ when `n_boot` is 0 instead of raising. Its docstring and the wiki page list where it differs from `old/calculate-loq.py`: the solver, the two LOD guards the script computes but does not return, and these cases.
- **`OriginalCV.fit`** raises `ValueError` for empty input or concentrations and areas of different lengths.
- **`fit --help` and `compare --help`** show each option's default and a help string that names the models it applies to.
- **Packaging.** The license is the SPDX expression `MIT` with `license-files` (PEP 639), so the build no longer warns; the build needs setuptools 77 or later. The `py.typed` declaration is gone: the file never existed, and the package does not claim to be typed.
- **CI** builds the wheel and the sdist, installs the wheel into a clean environment, and runs `loqculate` on the demo data; checks that every version string agrees and that `CHANGELOG.md` has a valid section for that version, as the release workflow now does with the tag; runs the suite on the lowest dependency versions `pyproject.toml` allows, on Python 3.10; syncs with `uv sync --locked`; and pins `actions/checkout` by commit.
- **Compat regression tests** compare `OriginalWLS` and `OriginalCV` with the Pino 2020 scripts' outputs on the demo data, stored in `tests/fixtures/pino2020_demo_reference.csv`, so they run on every checkout and in CI instead of skipping without the benchmark JSON. A port that raises on a demo peptide fails them.
- **Piecewise fits.** `PiecewiseCF.fit` and `PiecewiseWLS.fit` raise `ValueError` for NaN or infinite values, a negative concentration, mismatched lengths, or fewer than three concentration levels; `PiecewiseWLS` accepted two. A linear segment whose observations share one concentration is fitted flat instead of through that one level: `config.KNOT_SEARCH_SINGULAR_THRESHOLD`, an absolute bound, is replaced by the relative `KNOT_SEARCH_SINGULAR_RTOL`. LOD and LOQ of the demo and full datasets in `data/` do not change.
- **CV of a signal at or below zero.** A calibration level or grid point whose mean signal is zero or negative has no CV, so the LOQ is never placed there; a negative mean gave a negative CV that passed the threshold. This applies to `EmpiricalCV` and to the bootstrap and delta-method LOQs. `OriginalWLS` and `OriginalCV` keep the Pino 2020 scripts' rule. LOQs of the datasets in `data/` do not change.
- **Delta-method LOQ** raises `ValueError` when `fit()` received weights other than the default `1/sqrt(x)`, which the CV grid needs at every concentration.
- **`PiecewiseWLS.prediction_interval`** is documented as a bootstrap band of the fitted curve, and raises `ValueError` when `n_boot_reps` is 0.
- **Failed fits.** `loqculate fit` writes `nan` in `figuresofmerit.csv` for each LOD or LOQ it could not compute because the fit or the computation raised an error (the message is on stderr). `inf` now means undetermined only; earlier versions wrote `inf` in both cases.

### Removed

- Codecov badge. Nothing was reaching Codecov; `main` is a protected branch and uploads need a token.
- `loqculate.io.write_figures_of_merit`, which nothing in the package called. `stream_csv_writer` or `pandas.DataFrame.to_csv` write the same table.

### Fixed

- **Lost peptides.** A worker that died dropped its peptides from `figuresofmerit.csv`, and the run still exited 0.
- **Earlier results.** An error before the first row, for example at worker start, cut an earlier `figuresofmerit.csv` down to its header.
- **Commas in IDs.** A peptide ID with a comma shifted the columns of its row.
- **Open figures.** A figure whose drawing or save raised stayed open, one per failing peptide.
- **Duplicated observations.** A file name listed twice in the map duplicated observations in the Skyline and DIA-NN report readers, and a peptide listed twice in the multiplier file duplicated that peptide; both are rejected now.
- **DIA-NN report** kept runs whose map concentration was blank, as NaN concentrations; they are skipped as in the other formats.
- **Skyline** turned a map entry without data rows into an observation of a peptide named `nan`, which `fit` then fitted.
- **Spectronaut** split `EG.PrecursorId` at every dot, so a modification with a decimal point merged charge states; it splits at the last dot.
- **Byte-order mark.** A data file starting with a UTF-8 byte-order mark lost its first column name.
- **PiecewiseWLS bootstrap.** A resample with one concentration level raised `IndexError` from the initial guess; it is now left out of the bootstrap as a NaN replicate.
- **`EmpiricalCV.compute_loqs_bulk`** gives the same LOQ as fitting each peptide: a level a peptide was not measured at no longer breaks its sliding window, and a window below 1 raises `ValueError` instead of returning the first level. `EmpiricalCV` also rejects a window below 1.
- **Per-level CV** is computed from values centred on their level's mean, so a mean far larger than the spread no longer cancels the variance.
- **Loop bootstrap.** The `PiecewiseCF` loop bootstrap, used when the vectorized one would pass its memory limit, no longer redraws resamples whose areas are all equal, so both give the same replicates.
- **Plot files.** Figure names come from peptide IDs, and an ID with `/`, `\`, or `..` could save its figure outside `--output_path`. IDs with characters that Windows does not allow in file names, such as the `:` in UniMod notation, did not produce a normal file there. Each of `< > : " / \ | ? *` and every control character in an ID now becomes `_` in the file name, so every figure lands in the output directory.

---

## [0.4.1] - 2026-09-11

Docs, install, and repository layout. LOD and LOQ estimators are unchanged from 0.4.0. A source checkout installs with uv. The README is the short path to a first `fit`; the wiki has the rest. Runtime install no longer includes `lmfit`.

### Added

- **Wiki** in `wiki/`: installation, getting started, CLI, Python API, input formats, benchmarks, troubleshooting, and one page per calibration model.
- **`CITATION.cff`** for citing this software next to the Pino 2020 paper.
- **GitHub Releases** on `vX.Y.Z` tags. Notes are this changelog section.

### Changed

- Package version is 0.4.1.
- **README** is install, one demo `fit`, wiki links, and citation. CI and coverage badges are live shields. Status stays `alpha`.
- **Install** is `uv sync` on Python 3.12 locally. The package still supports 3.10-3.12. `uv sync --extra legacy` adds `lmfit` only if you run `old/calculate-loq.py`.
- **CLI `--model` help** names the discrete knot search. It does not call that search globally optimal.
- **Pull requests** go to `dev`. `main` is the last release. CI runs on those branches, other branches, and pull requests.

### Removed

- `requirements.txt`, `requirements-dev.txt`, and `pytest.ini`. Dependencies and pytest config are in `pyproject.toml` with `uv.lock`.
- `Makefile` and pre-commit hooks. Ruff and pytest run through `uv run` and CI.

---

## [0.4.0] - 2026-07-28

Opt-in delta-method LOQ for `PiecewiseCF`: an analytical prediction-variance CV path beside the existing bootstrap default. Use `loq(method="delta")` / `loq_delta()` in Python, or `loqculate fit --fast` on the CLI (delta first; bootstrap once if delta LOQ is infinite). Default `loq()` and `summary()["loq"]` stay bootstrap. Delta and bootstrap are different estimators and can disagree; `--fast` is CF-only; LOD/knot uncertainty is not propagated into the analytical point estimate.

On the demo 27-peptide set (`PiecewiseCF`, $B=200$, seed 42), measured LOQ-only medians were about $32\,\mathrm{ms}$ (bootstrap) vs $0.16\,\mathrm{ms}$ (delta), roughly $200\times$ on that workload. Full `fit`+LOQ medians were about $34\,\mathrm{ms}$ vs $1.0\,\mathrm{ms}$ (about $35\times$). Those gains come from a vectorized CV grid and a vectorized sliding-window threshold search, not from closed-form LOQ confidence intervals.

### Added

- **Delta-method analytical LOQ** (`loqculate/models/delta_method.py`): prediction-variance CV on the linear segment ($x > \kappa$), kink band around the piecewise join $x^{*}=(c-b)/a$, and LOQ via `find_loq_threshold` (non-strict $\le$).
- **`PiecewiseCF.loq_delta(...)`** and **`PiecewiseCF.loq(..., method="bootstrap"|"delta")`**. Pure delta never falls back to bootstrap.
- **CLI `loqculate fit --fast`** for `piecewise_cf` only; refused for other models.
- **Config** defaults `DEFAULT_DELTA_GRID_POINTS = 1000` and `DEFAULT_KINK_GUARD_FACTOR = 2`.
- **`benchmarks/bench_delta_vs_boot.py`** for wall time and agreement on the demo set.
- **Tests** for delta variance, kink band, small-$n_L$ warnings, cache isolation, CLI `--fast` vs pure API, and threshold edges.
- CI on Linux, macOS, and Windows (x64 and arm64). Full Python 3.10–3.12 on Linux x64; Python 3.12 on the other five runners. Dependabot weekly updates for pip and GitHub Actions.

### Changed

- `__version__` bumped from `0.3.0` to `0.4.0`.
- LOQ cache keys include method as well as CV threshold, so bootstrap and delta cannot overwrite each other.
- Missing weights after fit raise on the delta path; missing covariance or undefined MSE yield infinite analytical LOQ.
- Delta path emits `UserWarning` when $3 \le n_L < 5$; it still computes.
- Some regression float tolerances widened slightly so the same checks hold across OS and CPU architectures.

### Removed

- Unused runtime dependency `numba` (not imported anywhere; no Windows arm64 wheel on PyPI).

### Fixed

- **`PiecewiseCF.covariance()`** returns `None` when $n_{L} < 3$, avoiding division by zero in the residual MSE ($n_{L}-2$).
- **`find_loq_threshold`** returns infinite LOQ for `window < 1` instead of raising inside the window scan.
- Project URLs in `pyproject.toml` point at the current GitHub repository.
- **`PiecewiseWLS.fit()`** treats constant-area curves (including all zeros) as flat: slope 0 and infinite LOD. Avoids a platform-dependent tiny TRF slope that produced a finite LOD on arm64.

---

## [0.3.0] - 2026-04-01

### Added

- **`PiecewiseCF` model** (`loqculate/models/piecewise_cf.py`): closed-form piecewise WLS solver using a discrete knot search. Replaces `scipy.optimize.curve_fit` (TRF) for all default-path fitting. Same statistical model as `PiecewiseWLS` ($y = \max(c, ax + b)$, weights $1/\sqrt{x}$), different solver. Zero convergence failures on the 27-peptide reference dataset; finds the globally optimal partition on 13/18 cases where it differs from TRF.
- **`utils/normal_equations.py`**: scalar `solve_2x2_wls`, batch `solve_2x2_wls_batch`, and `weighted_mean`. Pure NumPy, no state.
- **`utils/knot_search.py`**: `find_knot` (scalar) and `find_knot_batch` (vectorized). Searches all interior unique-concentration candidates, enforces constraints analytically ($\hat{a} \geq 0$; $\hat{c} \geq \hat{b}$), returns `KnotResult` namedtuple.
- **`PiecewiseCF.covariance()`**: returns the 2x2 parameter covariance matrix for the linear segment, computed from the Gram matrix inverse stored during `fit()`. Storage cost is negligible; retained to support delta-method CI in v0.4.0.
- **Vectorized bootstrap path** in `PiecewiseCF`: builds the full resample matrix upfront via `find_knot_batch`. Default path for all fits. Falls back to loop bootstrap with a `ResourceWarning` when the matrix exceeds 100 MB. Agreement with loop path: worst cv_diff = 2.0e-15 across 26 finite-LOD peptides.
- **`config.DEFAULT_MODEL = "piecewise_cf"`**: central constant used by CLI and API.
- **`benchmarks/bench_knot_vs_curvefit.py`** and **`benchmarks/bench_vectorized_boot.py`**: timing and correctness benchmarks for the new solver and bootstrap paths.
- **numba** added as a runtime dependency (incompatible with `@njit` on the closed-form path as-is without refactoring; retained for future use).

### Changed

- **`PiecewiseCF` is the new default model.** `--model piecewise_cf` is the CLI default. All previous outputs used `PiecewiseWLS` (TRF). LOD/LOQ values will differ on the same dataset whenever the two solvers select different partition boundaries (13/27 reference peptides). The CF result is better-fitting (lower RSS) in 13 of those 18 cases. Max relative LOD deviation on same-partition peptides: 3.1e-6 (numerical only).
- `PiecewiseWLS` is preserved. Pass `--model piecewise_wls` to restore the TRF solver path.
- CLI `--models` compare default changed from `piecewise_wls,cv_empirical` to `piecewise_cf,piecewise_wls`.
- `__version__` bumped from `0.2.2` to `0.3.0`.

### Performance

Full-pipeline speedup (vectorized CF vs WLS, n_boot=200): **15.8x**. Single-fit speedup: **2.7x median** (range 1.3-6.3x across 27 peptides). Vectorized bootstrap vs loop bootstrap: **6.8x** at 500 replicates.

### Known Limitations

- Numba `@njit` is not compatible with `solve_2x2_wls` without refactoring (untyped global name; TypingError in nopython mode on Numba 0.64.0). The v0.8.0 Numba path requires a rewrite.
- LOD/LOQ values differ from v0.2.x `PiecewiseWLS` wherever the two solvers disagree on the partition boundary. This is expected behavior, not a regression. Use `--model piecewise_wls` to reproduce v0.2.x results exactly.

---

## [0.2.2] - 2026-03-15

### Added

- **`loqculate.compat` subpackage**: verbatim API ports of the original Pino 2020 scripts:
    - `OriginalWLS` (`loqculate/compat/wls.py`): ports `old/calculate-loq.py` `process_peptide(model='piecewise')` exactly, using legacy initialisation (slope from top-two concentration points), scipy TRF solver with the same bounds as lmfit, the original LOD formula (flat noise floor), and single-point bootstrap LOQ rule (no sliding window).  Bootstrap seeding uses `SeedSequence(i)` for `i in range(n_boot)` identical to the original script.
    - `OriginalCV` (`loqculate/compat/cv.py`): ports `old/loq_by_cv.py` `calculate_LOQ_byCV()` exactly, using per-concentration Bessel-corrected CV and the non-strict `≤` threshold (original uses `<= 0.2`, not `< 0.2`).
    - Both classes implement the `CalibrationModel` ABC and are registered in `MODEL_REGISTRY` as `'original_wls'` and `'original_cv'`.
- **`loqculate.utils.cv`**: extracted `vectorized_cv_stats()` helper shared between `EmpiricalCV` and `OriginalCV`.
- **`tests/test_compat.py`**: 37 tests covering interface compliance, MODEL_REGISTRY integration, synthetic edge cases, and regression against `bench_real_data.json` (LOD within 20%, matching benchmark's own tolerance) and `bench_empirical.json` (OriginalCV LOQ exact match).

### Changed

- `loqculate.models.cv_empirical` now imports `vectorized_cv_stats` from `loqculate.utils.cv` instead of defining it inline.
- `__version__` bumped from `0.2.0` to `0.2.2`.

### Known Limitations

- `OriginalWLS` uses scipy TRF instead of lmfit Levenberg-Marquardt. For 2/27 peptides in the demo dataset, the solvers find different local optima (up to 29% LOD difference), consistent with `bench_real_data.json` `diverge` entries.
- LOQ from `OriginalWLS` is seeding-exact but solver-approximate: for peptides with unstable CV profiles (bouncy LOQ), the scipy TRF bootstrap may produce different finite/inf outcomes than lmfit.  LOD regression is robust; LOQ is tested at the category level only.

---

## [0.2.0] - 2026-03-12

### Added

- **EmpiricalCV model**: model-free LOQ estimation from raw replicate CVs
- **Sliding-window LOQ rule** (`window` parameter, default=3): requires `window` consecutive concentration points below the CV threshold, reducing FDR from ~100% to <5%
- **Bootstrap guard**: prevents infinite loops when all replicates in a bootstrap resample are zero
- **6 input formats**: DIA-NN report, DIA-NN pr_matrix, Spectronaut, Skyline, EncyclopeDIA, generic CSV
- **Parallel processing** via `ProcessPoolExecutor` for whole-proteome runs
- **`loqculate compare`** CLI sub-command for side-by-side model comparison
- **Multiplier file support** for applying dilution/concentration correction factors
- Simulation framework (`loqculate.testing`) for benchmark and unit-test generation
- Full benchmark suite (`benchmarks/`) with frozen JSON results
- `comparison_report.ipynb`: reproducible 12-section validation report
- MIT License
- GitHub Actions CI (Python 3.10 / 3.11 / 3.12)

### Changed

- Optimizer changed from lmfit Levenberg-Marquardt to scipy TRF for PiecewiseWLS (same numeric results, no lmfit dependency at runtime for the new path)
- LOQ window=1 now matches original tools exactly (regression-tested)

### Fixed

- Bootstrap infinite-loop on all-zero peptide data

---

## [0.1.0] - 2024 (original scripts)

Original `calculate-loq.py` and `loq_by_cv.py` from Pino 2020.
