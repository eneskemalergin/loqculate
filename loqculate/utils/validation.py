"""Input checks shared by the readers and the calibration models."""

from __future__ import annotations

import sys
from typing import Optional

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


def validate_concentration_map(conc_map_path: str) -> Optional[pd.DataFrame]:
    """Load and sanity-check the concentration map file.

    Writes warnings to stderr for common problems but does *not* raise so that
    the main reader can produce a more context-rich error if needed.
    """
    try:
        df = pd.read_csv(conc_map_path)
    except Exception:
        return None

    if df.empty or "concentration" not in df.columns:
        sys.stderr.write(
            "WARNING: the concentration map appears to be blank or is missing "
            'a "concentration" column. No curve points will be mapped.\n'
        )
        return df

    blank = df["concentration"].isna() | (df["concentration"].astype(str).str.strip() == "")
    n_blank = int(blank.sum())
    if n_blank:
        sys.stderr.write(
            f"WARNING: {n_blank} row(s) in the concentration map have a "
            f"blank/unannotated concentration value and will be skipped:\n"
        )
        fname_col = "filename" if "filename" in df.columns else df.columns[0]
        for fname in df.loc[blank, fname_col].tolist():
            sys.stderr.write(f"  {fname}\n")

    return df
