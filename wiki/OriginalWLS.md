# OriginalWLS

CLI: `--model original_wls`. Class: `loqculate.compat.wls.OriginalWLS`. Registered on `MODEL_REGISTRY` when you `import loqculate`.

Port of `old/calculate-loq.py` `process_peptide(model='piecewise')`. I keep it so a rewrite can still be compared to the paper script. It is not a drop-in for PiecewiseCF: the LOQ rule is different, and LOD guards are different. Where it differs from the script on purpose is listed under [Differences from the script](#differences-from-the-script).

The original script used lmfit. This class uses `scipy.optimize.least_squares(..., method="trf")` with the same $(a, b, c-b)$ bounds. CHANGELOG 0.2.2 already records that 2 of 27 demo peptides can land in a different local optimum than lmfit.

## Fit

- At least 3 observations and at least 2 unique $x$, else `ValueError`.
- Weights: `min(1/(sqrt(x)+eps), 1000)`, same cap as `inverse_sqrt_weights`.
- Init: `_initialize_params_legacy` (top-two concentrations).
- Solver: TRF, `max_nfev=5000`. Unlike PiecewiseWLS, a solver failure is not caught; `result.x` is used as returned.
- LOD and bootstrap LOQ are computed **inside** `fit()`, not lazily.

`lod(std_mult)` and `loq(cv_thresh)` after fit ignore those arguments and return the values stored at fit time. Constructor `std_mult`, `cv_thresh`, and `n_boot` (defaults 2, 0.20, and 100) are the ones that matter, and the CLI builds the model with `--std_mult`, `--cv_thresh`, and `--bootreps`. `--min_noise_points`, `--min_linear_points`, and `--sliding_window` are unused, and a non-default value prints a warning.

## LOD

`_calculate_lod_legacy`:

1. $a \le 0$ $\to$ $\infty$.
2. $x_{\mathrm{int}} = (c-b)/a$.
3. $\sigma$ from all $y$ with $x < x_{\mathrm{int}}$, `ddof=1`. Fewer than two such points: $\infty$.
4. $\mathrm{LOD} = (c + \mathrm{std\_mult}\cdot\sigma - b)/a$.
5. If $\mathrm{LOD} > \max(x)$, $\infty$.
6. Let `inner_points` be unique $x$ with the global min and max removed. If that set is empty, or $\mathrm{LOD} < \min(\mathrm{inner\_points})$, $\infty$.

`min_noise_points` and `min_linear_points` are accepted on the constructor and not used, as in the script's piecewise rule.

## LOQ

Bootstrap predictions on `np.linspace(LOD, max(x), 100)`. Per-replicate seed `SeedSequence(i)` for `i in range(n_boot)`, matching the original `_bootstrap_once`. CV is `std/mean` with `ddof=1` on the bootstrap matrix.

Single-point rule, **strict** inequality:

$$\mathrm{LOQ} = \min\{ x_{\mathrm{grid}} : x_{\mathrm{grid}} > \mathrm{LOD},\ \mathrm{CV}(x_{\mathrm{grid}}) < \tau \}$$

No sliding window. If none, or the min is $\le 0$ or $\ge \max(x_{\mathrm{grid}})$, $\infty$. With `n_boot` below 1, or areas that are all equal, there is no bootstrap and the LOQ is $\infty$.

This is not `find_loq_threshold`, and it is not `<=`.

## Differences from the script

Checked against `old/calculate-loq.py` with lmfit 1.3.4.

- **Solver.** lmfit's Levenberg-Marquardt and SciPy's TRF can reach different optima. On the demo data the LOD of `DDTAQTVSEAR` is 0.0401 in the script and 0.0285 here, and that of `HYGDQTFSSSTVK` differs by 14.6 percent; 23 of the other 25 peptides agree within 0.02 percent, and the last two have no LOD in either (see below).
- **LOD guards.** The script computes "LOD above the top level" and "LOD below the second-lowest level" as $\infty$, then returns the unguarded LOD. This class applies both. A curve with LOD 12.46 and a top level of 4 gets $\infty$ here and 12.46 from the script.
- **Too few noise points.** With fewer than two points below the knot, the script's `np.std(..., ddof=1)` and its LOD are `nan`. This class returns $\infty$, because `nan` in loqculate means a failed computation. Two demo peptides take this path.
- **No bootstrap.** `n_boot=0` gives an LOQ of $\infty$; the script raises. Equal areas skip the bootstrap, where the script would redraw resamples forever.
