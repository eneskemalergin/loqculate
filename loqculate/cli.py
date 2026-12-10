"""Unified CLI entry-point for loqculate.

Usage examples
--------------
# PiecewiseCF (default since v0.3.0)
loqculate fit data.tsv conc_map.csv

# Analytical delta-method LOQ with bootstrap fallback when infinite
loqculate fit data.tsv conc_map.csv --fast

# PiecewiseWLS
loqculate fit data.tsv conc_map.csv --model piecewise_wls

# Empirical CV
loqculate fit data.tsv conc_map.csv --model cv_empirical

# v0.2.2 original implementations (compat)
loqculate fit data.tsv conc_map.csv --model original_wls
loqculate fit data.tsv conc_map.csv --model original_cv

# Two models side-by-side
loqculate compare data.tsv conc_map.csv --models piecewise_cf,piecewise_wls
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from loqculate import __version__
from loqculate.config import (
    DEFAULT_BOOT_REPS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CV_THRESH,
    DEFAULT_MIN_LINEAR_POINTS,
    DEFAULT_MIN_NOISE_POINTS,
    DEFAULT_MODEL,
    DEFAULT_SLIDING_WINDOW,
    DEFAULT_STD_MULT,
)
from loqculate.io import apply_multiplier, read_calibration_data, stream_csv_writer
from loqculate.models import MODEL_REGISTRY


def _process_chunk(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    peptides_sorted: np.ndarray,
    chunk: list,  # list of (start, end) index pairs
    model_name: str,
    model_kwargs: dict,
    std_mult: float,
    cv_thresh: float,
    fast: bool = False,
) -> list[dict]:
    """Process a chunk of peptides and return one result dict per peptide, in chunk order.

    ``inf`` in ``LOD`` or ``LOQ`` means the value is undetermined for that
    peptide.  When the fit or the LOD or LOQ computation raises, the error is
    written to stderr, each value that was not computed stays ``nan``, and the
    row gets an ``error`` key with the message.
    """
    if fast and model_name != "piecewise_cf":
        raise ValueError(f"--fast requires model 'piecewise_cf' (got {model_name!r}).")

    model_class = MODEL_REGISTRY[model_name]
    results = []

    for start, end in chunk:
        pep = str(peptides_sorted[start])
        x = x_sorted[start:end]
        y = y_sorted[start:end]

        row = {"peptide": pep, "LOD": np.nan, "LOQ": np.nan}
        try:
            model = model_class(**model_kwargs)
            model.fit(x, y)
            row["LOD"] = model.lod(std_mult) if model.supports_lod() else np.inf
            row["LOQ"] = _loq_for_cli(model, cv_thresh=cv_thresh, fast=fast)
            row.update(model.params_)
        except Exception as exc:
            sys.stderr.write(f"ERROR processing {pep}: {exc}\n")
            row["error"] = str(exc)

        results.append(row)

    return results


def _loq_for_cli(model: object, *, cv_thresh: float, fast: bool) -> float:
    """Return LOQ for CLI output.

    With ``fast``, use analytical delta-method LOQ and fall back to bootstrap
    once when that value is infinite.  Without ``fast``, use default bootstrap
    ``loq()``.
    """
    if not fast:
        return float(model.loq(cv_thresh))

    loq_val = float(model.loq(cv_thresh, method="delta"))
    if np.isfinite(loq_val):
        return loq_val
    return float(model.loq(cv_thresh, method="bootstrap"))


def _run_fit(args: argparse.Namespace) -> int:
    """Fit every peptide, write ``figuresofmerit.csv``, and return the exit status.

    The table has one row per peptide, in the order the peptides first appear
    in the input.  It replaces an earlier table only when every row is written.
    The status is 1 when a chunk of peptides could not be processed or no
    peptide has a result, and 0 otherwise.
    """
    if args.fast and args.model != "piecewise_cf":
        sys.exit(
            f"--fast requires --model piecewise_cf (got {args.model!r}). "
            "Other models do not support analytical delta-method LOQ."
        )

    data = read_calibration_data(args.curve_data, args.filename_concentration_map, fmt=args.format)

    if args.multiplier_file:
        data = apply_multiplier(data, args.multiplier_file)

    # Each peptide's observations sit together, peptides in order of first
    # appearance, so a chunk is one contiguous slice of the three arrays.
    codes, uniq_peps = pd.factorize(data.peptide)
    sort_idx = np.argsort(codes, kind="stable")
    peps_s = data.peptide[sort_idx]
    x_s = data.concentration[sort_idx]
    y_s = data.area[sort_idx]

    counts = np.bincount(codes, minlength=len(uniq_peps))
    group_ends = np.cumsum(counts)
    group_starts = group_ends - counts

    cs = args.chunk_size
    chunk_list = [
        list(zip(group_starts[i : i + cs].tolist(), group_ends[i : i + cs].tolist()))
        for i in range(0, len(uniq_peps), cs)
    ]

    piecewise_kwargs: dict = {
        "n_boot_reps": args.bootreps,
        "min_noise_points": args.min_noise_points,
        "min_linear_points": args.min_linear_points,
        "sliding_window": args.sliding_window,
    }
    # Only piecewise models accept the full kwargs set.
    model_kwargs = piecewise_kwargs if args.model.startswith("piecewise") else {}

    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    fom_path = output_dir / "figuresofmerit.csv"
    columns = ["peptide", "LOD", "LOQ", "slope", "intercept_linear", "intercept_noise"]

    n_threads = args.n_threads if args.n_threads != -1 else None
    n_peptides = len(uniq_peps)
    n_fit_failed = 0
    n_lost = 0

    with stream_csv_writer(fom_path, columns) as write_row:
        with ProcessPoolExecutor(max_workers=n_threads) as executor:
            # A worker gets only its chunk's slice, with positions relative to it.
            futures = []
            for chunk in chunk_list:
                lo, hi = chunk[0][0], chunk[-1][1]
                futures.append(
                    executor.submit(
                        _process_chunk,
                        x_s[lo:hi],
                        y_s[lo:hi],
                        peps_s[lo:hi],
                        [(s - lo, e - lo) for s, e in chunk],
                        args.model,
                        model_kwargs,
                        args.std_mult,
                        args.cv_thresh,
                        args.fast,
                    )
                )

            for chunk, future in tqdm(
                zip(chunk_list, futures), total=len(futures), desc="processing peptides"
            ):
                try:
                    rows = future.result()
                except Exception as exc:
                    sys.stderr.write(
                        f"ERROR: a worker failed on {len(chunk)} peptides starting at "
                        f"{peps_s[chunk[0][0]]} ({type(exc).__name__}: {exc}); "
                        "they are written as nan.\n"
                    )
                    rows = [
                        {"peptide": str(peps_s[s]), "LOD": np.nan, "LOQ": np.nan} for s, _ in chunk
                    ]
                    n_lost += len(chunk)
                else:
                    n_fit_failed += sum("error" in row for row in rows)

                for row, (s, e) in zip(rows, chunk):
                    write_row(row)
                    if args.plot == "y":
                        _plot_one(row, x_s[s:e], y_s[s:e], args)

    sys.stdout.write(f"Results written to {fom_path}\n")
    if n_fit_failed:
        sys.stderr.write(
            f"WARNING: {n_fit_failed} of {n_peptides} peptides could not be fitted and are "
            "written as nan; their errors are above.\n"
        )
    if n_lost:
        sys.stderr.write(
            f"ERROR: {n_lost} of {n_peptides} peptides were not processed because a worker "
            "failed.\n"
        )
    if n_fit_failed + n_lost == n_peptides:
        sys.stderr.write("ERROR: no peptide has a result.\n")
        return 1
    return 1 if n_lost else 0


def _plot_one(row: dict, x: np.ndarray, y: np.ndarray, args: argparse.Namespace) -> None:
    """Fit and plot one peptide from its own observations (called from the main process)."""
    from loqculate.models import MODEL_REGISTRY
    from loqculate.plotting import plot_calibration, plot_cv_profile

    pep = row["peptide"]
    try:
        model = MODEL_REGISTRY[args.model]()
        model.fit(x, y)
        if args.model == "cv_empirical":
            plot_cv_profile(model, pep, output_path=args.output_path)
        else:
            plot_calibration(model, x, y, pep, output_path=args.output_path)
    except Exception as exc:
        sys.stderr.write(f"Plot error for {pep}: {exc}\n")


def _run_compare(args: argparse.Namespace) -> None:
    from loqculate.models import MODEL_REGISTRY
    from loqculate.plotting import plot_model_comparison

    data = read_calibration_data(args.curve_data, args.filename_concentration_map, fmt=args.format)
    if args.multiplier_file:
        data = apply_multiplier(data, args.multiplier_file)

    model_names = [m.strip() for m in args.models.split(",")]
    for nm in model_names:
        if nm not in MODEL_REGISTRY:
            sys.exit(f"Unknown model '{nm}'.  Available: {list(MODEL_REGISTRY.keys())}")

    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    sort_idx = np.argsort(data.peptide, kind="stable")
    peps_s = data.peptide[sort_idx]
    x_s = data.concentration[sort_idx]
    y_s = data.area[sort_idx]

    uniq_peps, group_starts = np.unique(peps_s, return_index=True)
    group_ends = np.append(group_starts[1:], len(peps_s))

    for pep_idx, pep in enumerate(tqdm(uniq_peps, desc="comparing models")):
        s, e = int(group_starts[pep_idx]), int(group_ends[pep_idx])
        x = x_s[s:e]
        y = y_s[s:e]

        fitted_models = {}
        for nm in model_names:
            try:
                m = MODEL_REGISTRY[nm]()
                m.fit(x, y)
                fitted_models[nm] = m
            except Exception as exc:
                sys.stderr.write(f"{nm} failed on {pep}: {exc}\n")

        if args.plot == "y" and fitted_models:
            plot_model_comparison(
                fitted_models, x, y, peptide_name=str(pep), output_path=output_dir
            )

    sys.stdout.write(f"Comparison plots written to {output_dir}\n")


def _at_least_one(text: str) -> int:
    """Parse an integer of at least 1 (``--chunk_size``)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _worker_count(text: str) -> int:
    """Parse a worker count: an integer of at least 1, or -1 for all CPUs (``--n_threads``)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 1 and value != -1:
        raise argparse.ArgumentTypeError(f"must be at least 1, or -1 for all CPUs; got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``loqculate`` argument parser with fit/compare subcommands."""
    _default_threads = max(1, (os.cpu_count() or 1) - 2)

    parser = argparse.ArgumentParser(
        prog="loqculate",
        description="loqculate: fit LOD/LOQ calibration curves.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("curve_data", type=str, help="Quantitative data file")
    shared.add_argument(
        "filename_concentration_map", type=str, help="CSV mapping filenames to concentrations"
    )
    shared.add_argument("--std_mult", default=DEFAULT_STD_MULT, type=float)
    shared.add_argument("--cv_thresh", default=DEFAULT_CV_THRESH, type=float)
    shared.add_argument("--bootreps", default=DEFAULT_BOOT_REPS, type=int)
    shared.add_argument("--min_noise_points", default=DEFAULT_MIN_NOISE_POINTS, type=int)
    shared.add_argument("--min_linear_points", default=DEFAULT_MIN_LINEAR_POINTS, type=int)
    shared.add_argument("--sliding_window", default=DEFAULT_SLIDING_WINDOW, type=int)
    shared.add_argument("--multiplier_file", type=str, default=None)
    shared.add_argument("--output_path", default=os.getcwd(), type=str)
    shared.add_argument("--plot", default="y", choices=["y", "n"])
    shared.add_argument(
        "--format",
        default="auto",
        choices=[
            "auto",
            "encyclopedia",
            "skyline",
            "diann_report",
            "diann_matrix",
            "spectronaut",
            "generic",
        ],
    )
    shared.add_argument(
        "--chunk_size",
        default=DEFAULT_CHUNK_SIZE,
        type=_at_least_one,
        help="Peptides per worker task",
    )
    shared.add_argument(
        "--n_threads",
        default=_default_threads,
        type=_worker_count,
        help="Worker processes (-1 = all CPUs)",
    )

    p_fit = sub.add_parser(
        "fit", parents=[shared], help="Fit a single model and write figuresofmerit.csv"
    )
    p_fit.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(MODEL_REGISTRY.keys()),
        help=(
            "Calibration model. "
            "piecewise_cf (default): discrete knot search, closed-form WLS. "
            "piecewise_wls: same mean function, scipy TRF. "
            "cv_empirical: replicate CVs, no LOD. "
            "original_wls: Pino 2020 WLS port. "
            "original_cv: Pino 2020 CV port."
        ),
    )
    p_fit.add_argument(
        "--fast",
        action="store_true",
        help=(
            "For piecewise_cf only: compute analytical delta-method LOQ first; "
            "if that LOQ is infinite, fall back to bootstrap once. "
            "Refused for other models."
        ),
    )

    p_cmp = sub.add_parser(
        "compare", parents=[shared], help="Run multiple models and generate overlay plots"
    )
    p_cmp.add_argument(
        "--models",
        default="piecewise_cf,piecewise_wls",
        help="Comma-separated list of model keys to compare. "
        f"Available: {list(MODEL_REGISTRY.keys())}",
    )

    return parser


def main() -> None:
    """Parse CLI arguments and dispatch the fit or compare subcommand."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "fit":
        status = _run_fit(args)
        if status:
            sys.exit(status)
    elif args.command == "compare":
        _run_compare(args)


if __name__ == "__main__":
    main()
