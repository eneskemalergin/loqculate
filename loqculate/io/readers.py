"""Auto-detect and parse all supported calibration curve formats."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from loqculate.utils.validation import read_concentration_map


@dataclass
class CalibrationData:
    """Standardised container returned by all format readers."""

    peptide: np.ndarray  # string array of peptide IDs
    concentration: np.ndarray  # float array
    area: np.ndarray  # float array
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------


def read_calibration_data(
    filepath: Union[str, Path],
    conc_map_filepath: Union[str, Path],
    fmt: str = "auto",
) -> CalibrationData:
    """Read any supported calibration curve file.

    Every format except ``generic`` joins its runs to the concentration map by
    file name (:func:`~loqculate.utils.validation.read_concentration_map`).
    A run missing from the map, or a map entry missing from the data, is
    reported on stderr and left out. A missing area counts as 0 (not
    detected), and the number of such areas is reported on stderr.

    Parameters
    ----------
    filepath:
        Path to the quantitative data file, UTF-8 text (a byte-order mark is
        allowed).
    conc_map_filepath:
        Path to the concentration map CSV (columns ``filename``,
        ``concentration``). The ``generic`` format does not read it.
    fmt:
        Force a specific format instead of auto-detecting.  One of:
        ``'auto'``, ``'encyclopedia'``, ``'skyline'``, ``'diann_report'``,
        ``'diann_matrix'``, ``'spectronaut'``, ``'generic'``.

    Returns
    -------
    CalibrationData

    Raises
    ------
    FileNotFoundError
        If the concentration map is missing for a format that reads it.
    ValueError
        If the data file is not UTF-8 text, the format is unknown, the map or a
        generic file holds a concentration that is not a non-negative number,
        the map repeats a file name, or no observation is left after the join.
    """
    filepath = Path(filepath)
    conc_map_filepath = Path(conc_map_filepath)

    try:
        with open(filepath, encoding="utf-8-sig") as fh:
            header = fh.readline()
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{filepath.name} is not UTF-8 text; export or save it as UTF-8."
        ) from error

    if fmt == "auto":
        fmt = _detect_format(header)

    dispatch = {
        "encyclopedia": _read_encyclopedia,
        "skyline": _read_skyline,
        "diann_report": _read_diann_report,
        "diann_matrix": _read_diann_matrix,
        "spectronaut": _read_spectronaut,
    }

    if fmt == "generic":
        df = _read_generic(filepath)
    elif fmt in dispatch:
        conc_map = read_concentration_map(conc_map_filepath)
        df = _join_map(dispatch[fmt](filepath), conc_map)
    else:
        raise ValueError(f"Unknown format '{fmt}'.  Supported: {[*dispatch, 'generic']}")

    n_missing = int(df["area"].isna().sum())
    if n_missing:
        sys.stderr.write(
            f"{n_missing} of {len(df)} areas are missing and count as 0 (not detected).\n"
        )
        df = df.fillna({"area": 0})

    n_peptides = int(df["peptide"].nunique())
    n_points = len(df)
    sys.stdout.write(
        f"Read {n_peptides} peptides, {n_points} total measurements (format: {fmt}).\n"
    )

    return CalibrationData(
        peptide=df["peptide"].to_numpy(dtype=str),
        concentration=df["concentration"].to_numpy(dtype=float),
        area=df["area"].to_numpy(dtype=float),
        metadata={"format": fmt, "n_peptides": n_peptides, "n_measurements": n_points},
    )


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def _detect_format(header: str) -> str:
    if "numFragments" in header:
        sys.stdout.write("Input assumed to be EncyclopeDIA *.elib.peptides.txt\n")
        return "encyclopedia"
    if all(c in header for c in ("Total Area Fragment", "Peptide Sequence", "File Name")):
        sys.stdout.write("Input assumed to be Skyline export\n")
        return "skyline"
    if "Stripped.Sequence" in header and "Precursor.Quantity" in header:
        sys.stdout.write("Input assumed to be DIA-NN diann_report.tsv\n")
        return "diann_report"
    if "Stripped.Sequence" in header:
        sys.stdout.write("Input assumed to be DIA-NN *.pr_matrix.tsv\n")
        sys.stderr.write("WARNING: Use DIA-NN diann_report.tsv instead of pr_matrix!\n")
        return "diann_matrix"
    if "PEP.StrippedSequence" in header:
        sys.stdout.write("Input assumed to be Spectronaut output\n")
        return "spectronaut"
    # Generic fallback
    sys.stdout.write("Input assumed to be generic CSV (peptide/concentration/area)\n")
    return "generic"


# ---------------------------------------------------------------------------
# Joining runs to the concentration map
# ---------------------------------------------------------------------------


def _report_names(message: str, names: list[str]) -> None:
    """Write a warning with up to ten of the names it concerns."""
    shown = ", ".join(names[:10]) + (f", and {len(names) - 10} more" if len(names) > 10 else "")
    sys.stderr.write(f"WARNING: {message} ({len(names)}): {shown}\n")


def _join_map(long: pd.DataFrame, conc_map: pd.DataFrame) -> pd.DataFrame:
    """Join observations to the map by file name, one concentration per run.

    ``long`` has columns ``peptide``, ``filename``, ``area``. The map has one
    row per file name, so the join never duplicates an observation. Runs and
    map entries that do not match are reported and left out.

    Raises
    ------
    ValueError
        If no run in the data matches a map entry.
    """
    long = long.assign(filename=long["filename"].astype(str).str.strip())
    data_runs = set(long["filename"])
    map_runs = set(conc_map["filename"])
    unmapped = sorted(data_runs - map_runs)
    unused = sorted(map_runs - data_runs)
    if unmapped:
        _report_names("runs in the data have no entry in the concentration map", unmapped)
    if unused:
        _report_names("concentration map entries match no run in the data", unused)
    joined = long.merge(conc_map, on="filename", how="inner", validate="many_to_one")
    if joined.empty:
        raise ValueError(
            "No run in the data matches a file name in the concentration map; "
            "check that the map uses the run names exactly as the data file does."
        )
    return joined[["peptide", "concentration", "area"]]


def _melt_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Turn a wide table (``peptide`` plus one column per run) into long form."""
    runs = [c for c in df.columns if c != "peptide"]
    return df.melt(id_vars=["peptide"], value_vars=runs, var_name="filename", value_name="area")


# ---------------------------------------------------------------------------
# Per-format private readers
# All but generic return a DataFrame with columns: peptide, filename, area
# ---------------------------------------------------------------------------


def _read_table(filepath: Path, **kwargs) -> pd.DataFrame:
    """Read a delimited text file, accepting a UTF-8 byte-order mark."""
    return pd.read_csv(filepath, sep=None, engine="python", encoding="utf-8-sig", **kwargs)


def _read_encyclopedia(filepath: Path) -> pd.DataFrame:
    df = _read_table(filepath)
    df = df.drop(["numFragments", "Protein"], axis="columns").rename(columns={"Peptide": "peptide"})
    return _melt_runs(df)


def _read_skyline(filepath: Path) -> pd.DataFrame:
    df = _read_table(filepath)
    return df.rename(
        columns={
            "File Name": "filename",
            "Peptide Sequence": "peptide",
            "Total Area Fragment": "area",
        }
    )[["peptide", "filename", "area"]]


def _read_diann_report(filepath: Path) -> pd.DataFrame:
    df = _read_table(filepath)
    df = df[["Precursor.Id", "File.Name", "Precursor.Quantity"]].rename(
        columns={
            "File.Name": "filename",
            "Precursor.Id": "peptide",
            "Precursor.Quantity": "area",
        }
    )
    df["peptide"] = df["peptide"].str.replace(":", "", regex=False)
    return df


def _read_diann_matrix(filepath: Path) -> pd.DataFrame:
    df = _read_table(filepath)
    df["Precursor.Charge"] = df["Precursor.Charge"].astype(str)
    df["Modified.Sequence"] = df["Modified.Sequence"].astype(str)
    df["peptide"] = (df["Modified.Sequence"] + "_" + df["Precursor.Charge"]).str.replace(
        ":", "", regex=False
    )
    drop_cols = [
        "Protein.Group",
        "Modified.Sequence",
        "Protein.Ids",
        "Protein.Names",
        "Genes",
        "First.Protein.Description",
        "Proteotypic",
        "Stripped.Sequence",
        "Precursor.Charge",
        "Precursor.Id",
    ]
    df = df.drop([c for c in drop_cols if c in df.columns], axis=1)
    return _melt_runs(df)


def _read_spectronaut(filepath: Path) -> pd.DataFrame:
    df = _read_table(filepath)
    # The charge follows the last dot; a modification inside the sequence may hold a dot.
    parts = df["EG.PrecursorId"].str.rsplit(".", n=1, expand=True)
    sequence = parts[0].str.strip("_")
    df["peptide"] = (sequence + "_" + parts[1]).str.replace(":", "", regex=False)
    drop_cols = [
        "PG.ProteinGroups",
        "PG.Organisms",
        "PG.ProteinNames",
        "PEP.StrippedSequence",
        "PEP.PeptidePosition",
        "EG.PrecursorId",
        "EG.ModifiedSequence",
    ]
    df = df.drop([c for c in drop_cols if c in df.columns], axis=1)
    return _melt_runs(df)


def _read_generic(filepath: Path) -> pd.DataFrame:
    """Read a generic CSV with columns peptide / concentration / area.

    A row with a blank concentration is skipped with a warning; any other
    value that is not a non-negative number raises ``ValueError``.
    """
    df = _read_table(filepath)
    df = df.rename(columns={c: c.lower() for c in df.columns})
    required = {"peptide", "concentration", "area"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Generic format requires columns {required}; missing: {missing}.  "
            f"Columns found: {list(df.columns)}"
        )
    raw = df["concentration"]
    blank = raw.isna() | (raw.astype(str).str.strip() == "")
    if blank.any():
        sys.stderr.write(
            f"WARNING: {int(blank.sum())} row(s) have a blank concentration and are skipped.\n"
        )
        df = df[~blank]
    conc = pd.to_numeric(df["concentration"], errors="coerce")
    bad = conc.isna() | (conc < 0)
    if bad.any():
        raise ValueError(
            f"Concentrations must be non-negative numbers; got {df['concentration'][bad].iloc[0]!r} "
            f"for peptide {df['peptide'][bad].iloc[0]!r}."
        )
    return df.assign(concentration=conc)[["peptide", "concentration", "area"]]
