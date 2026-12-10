"""Reader round-trip tests against hand-crafted fixture files."""

from pathlib import Path

import numpy as np
import pytest

from loqculate.io import read_calibration_data

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    ("data_file", "fmt", "peptides", "first", "last"),
    [
        (
            "encyclopedia_sample.elib.peptides.txt",
            "encyclopedia",
            ["PEPTIDEA", "PEPTIDEB", "PEPTIDEC"],
            ("PEPTIDEA", 0.0, 480.0),
            ("PEPTIDEC", 10.0, 50100.0),
        ),
        (
            "skyline_sample.csv",
            "skyline",
            ["PEPTIDEA", "PEPTIDEB"],
            ("PEPTIDEA", 0.0, 480.0),
            ("PEPTIDEB", 10.0, 49800.0),
        ),
        (
            "diann_report_sample.tsv",
            "diann_report",
            ["PEPTIDEA.1", "PEPTIDEB.2"],
            ("PEPTIDEA.1", 0.0, 480.0),
            ("PEPTIDEB.2", 10.0, 49800.0),
        ),
        (
            "diann_matrix_sample.pr_matrix.tsv",
            "diann_matrix",
            ["PEPTIDEA_1", "PEPTIDEB_2"],
            ("PEPTIDEA_1", 0.0, 480.0),
            ("PEPTIDEB_2", 10.0, 49800.0),
        ),
        (
            "spectronaut_sample.tsv",
            "spectronaut",
            ["PEPTIDEA_1", "PEPTIDEB_2"],
            ("PEPTIDEA_1", 0.0, 480.0),
            ("PEPTIDEB_2", 10.0, 49800.0),
        ),
        (
            "generic_sample.csv",
            "generic",
            ["PEPTIDEA", "PEPTIDEB"],
            ("PEPTIDEA", 0.0, 480.0),
            ("PEPTIDEB", 10.0, 49800.0),
        ),
    ],
)
def test_reader_parses_fixture(data_file, fmt, peptides, first, last):
    """Each fixture is detected as its format and gives every peptide at the six mapped levels."""
    data = read_calibration_data(str(FIXTURE_DIR / data_file), str(FIXTURE_DIR / "conc_map.csv"))
    order = np.lexsort((data.concentration, data.peptide))
    rows = list(
        zip(
            data.peptide[order].tolist(),
            data.concentration[order].tolist(),
            data.area[order].tolist(),
        )
    )

    assert data.metadata["format"] == fmt
    assert data.concentration.dtype == float
    assert data.area.dtype == float
    assert sorted(set(data.peptide.tolist())) == peptides
    assert len(rows) == 6 * len(peptides)
    assert rows[0] == first
    assert rows[-1] == last


def test_generic_fallback_requires_correct_columns(tmp_path):
    """Generic reader raises a clear error when mandatory columns are missing."""
    import pandas as pd

    bad_file = tmp_path / "bad.csv"
    pd.DataFrame({"sample": ["a"], "value": [1]}).to_csv(bad_file, index=False)

    conc_map = tmp_path / "map.csv"
    pd.DataFrame({"filename": ["a"], "concentration": [1.0]}).to_csv(conc_map, index=False)

    with pytest.raises(ValueError, match="concentration"):
        read_calibration_data(str(bad_file), str(conc_map), fmt="generic")
