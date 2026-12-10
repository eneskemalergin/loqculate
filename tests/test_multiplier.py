"""Tests for the per-peptide concentration multiplier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from loqculate.io import apply_multiplier, read_calibration_data

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _data(name: str = "diann_report_sample.tsv"):
    return read_calibration_data(str(FIXTURE_DIR / name), str(FIXTURE_DIR / "conc_map.csv"))


def _multiplier(tmp_path, text: str) -> Path:
    path = tmp_path / "multiplier.csv"
    path.write_text(text)
    return path


def test_concentrations_are_scaled_per_peptide(tmp_path):
    """Each peptide's concentrations are multiplied by its own factor."""
    data = _data()
    path = _multiplier(tmp_path, "peptide,multiplier\nPEPTIDEA.1,2.0\nPEPTIDEB.2,0.5\n")

    out = apply_multiplier(data, path)

    for pep, factor in (("PEPTIDEA.1", 2.0), ("PEPTIDEB.2", 0.5)):
        np.testing.assert_allclose(
            np.sort(out.concentration[out.peptide == pep]),
            np.sort(data.concentration[data.peptide == pep]) * factor,
        )


def test_peptide_listed_twice_is_rejected(tmp_path):
    """A duplicated peptide would double its observations, so the file is refused."""
    path = _multiplier(tmp_path, "peptide,multiplier\nPEPTIDEA.1,2.0\nPEPTIDEA.1,2.0\n")

    with pytest.raises(ValueError, match="more than once"):
        apply_multiplier(_data(), path)


@pytest.mark.parametrize("value", ["", "0", "-1", "abc"])
def test_multiplier_that_is_not_positive_is_rejected(tmp_path, value):
    """A blank, zero, negative, or non-numeric multiplier raises, naming the peptide."""
    path = _multiplier(tmp_path, f"peptide,multiplier\nPEPTIDEA.1,{value}\nPEPTIDEB.2,1.0\n")

    with pytest.raises(ValueError, match="PEPTIDEA.1"):
        apply_multiplier(_data(), path)


def test_multiplier_ids_get_the_readers_colon_rewrite(tmp_path):
    """A DIA-NN ID written with ':' in the multiplier file matches the reader's ID without it."""
    rows = (
        (FIXTURE_DIR / "diann_report_sample.tsv")
        .read_text()
        .replace("PEPTIDEA.1", "PEPTC(UniMod:4)IDE.2")
    )
    data_path = tmp_path / "report.tsv"
    data_path.write_text(rows)
    data = read_calibration_data(str(data_path), str(FIXTURE_DIR / "conc_map.csv"))
    path = _multiplier(tmp_path, "peptide,multiplier\nPEPTC(UniMod:4)IDE.2,2.0\nPEPTIDEB.2,1.0\n")

    out = apply_multiplier(data, path)

    assert "PEPTC(UniMod4)IDE.2" in set(out.peptide.tolist())


def test_peptides_without_a_multiplier_are_counted(tmp_path, capsys):
    """Peptides missing from the file are left out, and the count is reported."""
    path = _multiplier(tmp_path, "peptide,multiplier\nPEPTIDEA.1,2.0\n")

    out = apply_multiplier(_data(), path)

    assert set(out.peptide.tolist()) == {"PEPTIDEA.1"}
    assert "1 of 2 peptides have no multiplier" in capsys.readouterr().err


def test_no_matching_peptide_is_rejected(tmp_path):
    """A multiplier file that matches no peptide raises instead of returning nothing."""
    path = _multiplier(tmp_path, "peptide,multiplier\nOTHER,2.0\n")

    with pytest.raises(ValueError, match="No peptide"):
        apply_multiplier(_data(), path)
