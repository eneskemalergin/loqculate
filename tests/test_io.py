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


# ---------------------------------------------------------------------------
# Concentration map and reader checks
# ---------------------------------------------------------------------------

MAP_ROWS = (FIXTURE_DIR / "conc_map.csv").read_text().splitlines()


def _map(tmp_path, *extra, replace=None):
    """Write the fixture map, with rows replaced or appended, and return its path."""
    rows = list(MAP_ROWS)
    if replace:
        rows = [replace.get(r.split(",")[0], r) for r in rows]
    path = tmp_path / "map.csv"
    path.write_text("\n".join([*rows, *extra]) + "\n")
    return path


@pytest.mark.parametrize(
    "data_file",
    ["skyline_sample.csv", "diann_report_sample.tsv", "encyclopedia_sample.elib.peptides.txt"],
)
def test_map_listing_a_run_twice_is_rejected(tmp_path, data_file):
    """A run with two concentrations would duplicate its observations, so the map is refused."""
    path = _map(tmp_path, "sample_1.raw,2.0")

    with pytest.raises(ValueError, match="more than once"):
        read_calibration_data(str(FIXTURE_DIR / data_file), str(path))


@pytest.mark.parametrize("data_file", ["skyline_sample.csv", "diann_report_sample.tsv"])
def test_blank_map_concentration_skips_that_run(tmp_path, data_file, capsys):
    """A run whose concentration is blank is left out of every format, with a warning."""
    path = _map(tmp_path, replace={"sample_1.raw": "sample_1.raw,"})

    data = read_calibration_data(str(FIXTURE_DIR / data_file), str(path))

    assert len(data.peptide) == 10
    assert not np.isnan(data.concentration).any()
    assert "sample_1.raw" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["1 uM", "0,5"])
def test_non_numeric_map_concentration_is_rejected(tmp_path, value):
    """A concentration that is not a number raises, naming the value."""
    path = _map(tmp_path, replace={"sample_1.raw": f'sample_1.raw,"{value}"'})

    with pytest.raises(ValueError, match="not numbers"):
        read_calibration_data(str(FIXTURE_DIR / "skyline_sample.csv"), str(path))


def test_negative_map_concentration_is_rejected(tmp_path):
    """A negative concentration raises."""
    path = _map(tmp_path, replace={"sample_1.raw": "sample_1.raw,-1.0"})

    with pytest.raises(ValueError, match=">= 0"):
        read_calibration_data(str(FIXTURE_DIR / "skyline_sample.csv"), str(path))


def test_map_names_are_matched_after_stripping_spaces(tmp_path):
    """Spaces around a map file name do not drop its run."""
    path = _map(tmp_path, replace={"sample_blank.raw": " sample_blank.raw ,0.0"})

    data = read_calibration_data(str(FIXTURE_DIR / "diann_report_sample.tsv"), str(path))

    assert len(data.peptide) == 12


def test_map_run_without_data_adds_no_observation(tmp_path, capsys):
    """A mapped run absent from a Skyline export adds nothing and is reported."""
    path = _map(tmp_path, "extra_run.raw,5.0")

    data = read_calibration_data(str(FIXTURE_DIR / "skyline_sample.csv"), str(path))

    assert sorted(set(data.peptide.tolist())) == ["PEPTIDEA", "PEPTIDEB"]
    assert len(data.peptide) == 12
    assert "extra_run.raw" in capsys.readouterr().err


def test_map_matching_no_run_is_rejected(tmp_path):
    """When no run matches the map (here by case), the read fails instead of returning nothing."""
    upper = [MAP_ROWS[0]] + [r.upper().replace(".RAW", ".raw") for r in MAP_ROWS[1:]]
    path = tmp_path / "map.csv"
    path.write_text("\n".join(upper) + "\n")

    with pytest.raises(ValueError, match="No run in the data matches"):
        read_calibration_data(str(FIXTURE_DIR / "diann_report_sample.tsv"), str(path))


def test_missing_map_is_reported_for_formats_that_read_it(tmp_path):
    """A missing map raises for a format that joins on it."""
    with pytest.raises(FileNotFoundError, match="Concentration map"):
        read_calibration_data(str(FIXTURE_DIR / "skyline_sample.csv"), str(tmp_path / "none.csv"))


def test_generic_format_does_not_read_the_map(tmp_path, capsys):
    """The generic format takes concentrations from its own column; the map path is not read."""
    data = read_calibration_data(
        str(FIXTURE_DIR / "generic_sample.csv"), str(tmp_path / "none.csv"), fmt="generic"
    )

    assert len(data.peptide) == 12
    assert "concentration map" not in capsys.readouterr().err


def test_generic_non_numeric_concentration_is_rejected(tmp_path):
    """A generic file with decimal commas raises instead of reading nothing."""
    path = tmp_path / "comma.csv"
    path.write_text("peptide;concentration;area\nPEPTIDEA;0,5;3050\nPEPTIDEA;1,0;5300\n")

    with pytest.raises(ValueError, match="non-negative numbers"):
        read_calibration_data(str(path), str(FIXTURE_DIR / "conc_map.csv"), fmt="generic")


def test_spectronaut_id_splits_charge_at_the_last_dot(tmp_path):
    """A dotted mass shift inside the sequence stays in the ID; charge states stay apart."""
    rows = (FIXTURE_DIR / "spectronaut_sample.tsv").read_text().splitlines()
    rows[1] = rows[1].replace("_PEPTIDEA_.1", "_PEPT[+1.5]IDEA_.2")
    rows[2] = rows[2].replace("_PEPTIDEB_.2", "_PEPT[+1.5]IDEA_.3")
    path = tmp_path / "spectronaut.tsv"
    path.write_text("\n".join(rows) + "\n")

    data = read_calibration_data(str(path), str(FIXTURE_DIR / "conc_map.csv"))

    assert sorted(set(data.peptide.tolist())) == ["PEPT[+1.5]IDEA_2", "PEPT[+1.5]IDEA_3"]


def test_data_file_with_byte_order_mark_is_read(tmp_path):
    """A UTF-8 byte-order mark before the header does not hide the first column."""
    path = tmp_path / "bom.csv"
    path.write_bytes(b"\xef\xbb\xbf" + (FIXTURE_DIR / "generic_sample.csv").read_bytes())

    data = read_calibration_data(str(path), str(FIXTURE_DIR / "conc_map.csv"))

    assert len(data.peptide) == 12


def test_utf16_data_file_is_rejected_with_a_clear_message(tmp_path):
    """A UTF-16 file raises a message that names the encoding."""
    path = tmp_path / "utf16.csv"
    path.write_text((FIXTURE_DIR / "generic_sample.csv").read_text(), encoding="utf-16")

    with pytest.raises(ValueError, match="UTF-8"):
        read_calibration_data(str(path), str(FIXTURE_DIR / "conc_map.csv"))


def test_missing_area_counts_as_zero_and_is_reported(tmp_path, capsys):
    """A blank area becomes 0 (not detected), and the reader says how many it filled."""
    rows = (FIXTURE_DIR / "diann_report_sample.tsv").read_text().splitlines()
    rows[1] = "\t".join(rows[1].split("\t")[:-1] + [""])
    path = tmp_path / "report.tsv"
    path.write_text("\n".join(rows) + "\n")

    data = read_calibration_data(str(path), str(FIXTURE_DIR / "conc_map.csv"))

    assert np.count_nonzero(data.area == 0.0) == 1
    assert "1 of 12 areas are missing and count as 0" in capsys.readouterr().err
