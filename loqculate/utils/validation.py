"""Input checks shared by the readers and the calibration models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def check_curve(x: np.ndarray, y: np.ndarray, model: str) -> None:
    """Raise ``ValueError`` unless ``x`` and ``y`` describe a curve a model can fit.

    A usable curve has as many areas as concentrations, finite values, no
    negative concentration, and at least three distinct concentrations: the
    fewest a noise plateau joined to a line can be fitted to.

    Parameters
    ----------
    x:
        Concentrations.
    y:
        Areas, one per concentration. Negative areas are allowed.
    model:
        Class name used in the error message.

    Raises
    ------
    ValueError
        If any of the conditions above fails.
    """
    if x.shape != y.shape:
        raise ValueError(
            f"{model}.fit() needs one area per concentration, got {x.size} and {y.size}."
        )
    if x.size < 3:
        raise ValueError(f"{model}.fit() requires at least 3 data points, got {x.size}.")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError(f"{model}.fit() needs finite concentrations and areas (no NaN or inf).")
    if np.any(x < 0):
        raise ValueError(f"{model}.fit() needs concentrations >= 0, got {float(np.min(x))}.")
    n_levels = int(np.unique(x).size)
    if n_levels < 3:
        raise ValueError(
            f"{model}.fit() requires at least 3 unique x values (concentration levels), "
            f"got {n_levels}."
        )


def read_concentration_map(conc_map_path: str | Path) -> pd.DataFrame:
    """Read the concentration map and return one concentration per run.

    The map is a CSV with columns ``filename`` and ``concentration``. Names and
    values are stripped of surrounding whitespace. A row with a blank
    concentration (empty or ``NA``) is skipped with a warning on stderr that
    names the run.

    Parameters
    ----------
    conc_map_path:
        Path to the map.

    Returns
    -------
    pandas.DataFrame
        Columns ``filename`` (str) and ``concentration`` (float), one row per run.

    Raises
    ------
    FileNotFoundError
        If the map does not exist.
    ValueError
        If a column is missing, a concentration is not a number or is negative,
        a filename appears more than once, or no run is left.
    """
    path = Path(conc_map_path)
    if not path.is_file():
        raise FileNotFoundError(f"Concentration map not found: {path}")
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    missing = sorted({"filename", "concentration"} - set(df.columns))
    if missing:
        raise ValueError(
            f"The concentration map needs columns 'filename' and 'concentration'; missing: {missing}."
        )
    filename = df["filename"].fillna("").str.strip()
    raw = df["concentration"].fillna("").str.strip()
    keep = filename != ""

    blank = keep & raw.str.upper().isin(["", "NA", "NAN", "N/A"])
    if blank.any():
        sys.stderr.write(
            f"WARNING: {int(blank.sum())} row(s) in the concentration map have a "
            "blank concentration and are skipped:\n"
        )
        for name in filename[blank]:
            sys.stderr.write(f"  {name}\n")
    keep &= ~blank

    filename, raw = filename[keep], raw[keep]
    conc = pd.to_numeric(raw, errors="coerce")
    bad = conc.isna()
    if bad.any():
        raise ValueError(
            f"The concentration map has {int(bad.sum())} concentration(s) that are not numbers, "
            f"for example {raw[bad].iloc[0]!r} for {filename[bad].iloc[0]!r}."
        )
    negative = conc < 0
    if negative.any():
        raise ValueError(
            f"Concentrations must be >= 0; the map gives {conc[negative].iloc[0]} "
            f"for {filename[negative].iloc[0]!r}."
        )
    duplicated = filename.duplicated(keep=False)
    if duplicated.any():
        names = sorted(set(filename[duplicated]))
        raise ValueError(
            f"The concentration map lists {names[:5]} more than once; "
            "each run needs exactly one concentration."
        )
    if filename.empty:
        raise ValueError("The concentration map has no run with a concentration.")
    return pd.DataFrame(
        {"filename": filename.to_numpy(dtype=str), "concentration": conc.to_numpy(dtype=float)}
    )
