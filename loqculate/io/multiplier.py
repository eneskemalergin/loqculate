"""Single-point calibration multiplier."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Union

import pandas as pd

from loqculate.io.readers import CalibrationData

# Formats whose readers remove ':' from peptide IDs; their multiplier IDs get the same rewrite.
_COLON_FREE_FORMATS = {"diann_report", "diann_matrix", "spectronaut"}


def apply_multiplier(
    data: CalibrationData,
    multiplier_path: Union[str, Path],
) -> CalibrationData:
    """Scale concentrations by a per-peptide multiplier.

    Reads a CSV with columns ``peptide`` and ``multiplier``.  Peptide IDs get
    the same rewrite as the reader gave the data (``:`` removed for DIA-NN and
    Spectronaut), then the file is inner-joined on peptide: only peptides in
    both the data and the file are kept, and the number left out is reported
    on stderr.

    Parameters
    ----------
    data:
        Input :class:`~loqculate.io.readers.CalibrationData`.
    multiplier_path:
        Path to the multiplier CSV.

    Returns
    -------
    CalibrationData
        New object with ``concentration`` scaled by the multiplier.

    Raises
    ------
    ValueError
        If a column is missing, a peptide is listed more than once, a
        multiplier is blank, not a number, or not positive, or no peptide of
        the data has a multiplier.
    """
    mult_df = pd.read_csv(multiplier_path, dtype={"peptide": str}, encoding="utf-8-sig")
    if "peptide" not in mult_df.columns or "multiplier" not in mult_df.columns:
        raise ValueError("Multiplier file must have columns 'peptide' and 'multiplier'.")

    mult_df = mult_df[["peptide", "multiplier"]].copy()
    mult_df["peptide"] = mult_df["peptide"].astype(str).str.strip()
    if data.metadata.get("format") in _COLON_FREE_FORMATS:
        mult_df["peptide"] = mult_df["peptide"].str.replace(":", "", regex=False)

    duplicated = mult_df["peptide"].duplicated(keep=False)
    if duplicated.any():
        names = sorted(set(mult_df.loc[duplicated, "peptide"]))
        raise ValueError(
            f"The multiplier file lists {names[:5]} more than once; "
            "each peptide needs exactly one multiplier."
        )
    multiplier = pd.to_numeric(mult_df["multiplier"], errors="coerce")
    bad = ~(multiplier > 0)
    if bad.any():
        raise ValueError(
            "Multipliers must be positive numbers; got "
            f"{mult_df['multiplier'][bad].iloc[0]!r} for {mult_df['peptide'][bad].iloc[0]!r}."
        )
    mult_df["multiplier"] = multiplier

    df = pd.DataFrame(
        {
            "peptide": data.peptide,
            "concentration": data.concentration,
            "area": data.area,
        }
    )
    merged = pd.merge(df, mult_df, on="peptide", how="inner", validate="many_to_one")
    n_data = int(df["peptide"].nunique())
    n_kept = int(merged["peptide"].nunique())
    if n_kept == 0:
        raise ValueError("No peptide of the data has a multiplier in the multiplier file.")
    if n_kept < n_data:
        sys.stderr.write(
            f"WARNING: {n_data - n_kept} of {n_data} peptides have no multiplier and are left out.\n"
        )
    merged["concentration"] = merged["concentration"] * merged["multiplier"]

    return CalibrationData(
        peptide=merged["peptide"].to_numpy(dtype=str),
        concentration=merged["concentration"].to_numpy(dtype=float),
        area=merged["area"].to_numpy(dtype=float),
        metadata={**data.metadata, "multiplier_applied": True},
    )
