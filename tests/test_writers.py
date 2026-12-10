"""Tests for the figures-of-merit CSV writer."""

from __future__ import annotations

import os
import sys

import pytest

from loqculate.io import stream_csv_writer

COLUMNS = ["peptide", "LOD", "LOQ"]
posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="symlinks and umask modes are POSIX behavior"
)


@posix_only
def test_symlink_at_the_old_temporary_name_is_not_followed(tmp_path) -> None:
    """A symlink planted beside the table is never opened, so its target stays untouched."""
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n")
    os.symlink(victim, tmp_path / "figuresofmerit.csv.tmp")

    with stream_csv_writer(tmp_path / "figuresofmerit.csv", COLUMNS) as write:
        write({"peptide": "P", "LOD": 1.0, "LOQ": 2.0})

    assert victim.read_text() == "keep me\n"
    assert (tmp_path / "figuresofmerit.csv").read_text() == "peptide,LOD,LOQ\nP,1.0,2.0\n"


@posix_only
def test_table_gets_the_mode_of_an_ordinary_new_file(tmp_path) -> None:
    """The table is not left readable by its owner only, as a raw mkstemp file would be."""
    umask = os.umask(0o022)
    try:
        with stream_csv_writer(tmp_path / "figuresofmerit.csv", COLUMNS) as write:
            write({"peptide": "P", "LOD": 1.0, "LOQ": 2.0})
    finally:
        os.umask(umask)

    assert (tmp_path / "figuresofmerit.csv").stat().st_mode & 0o777 == 0o644


def test_no_temporary_file_is_left_after_success_or_error(tmp_path) -> None:
    """The temporary file is renamed on success and removed when the block raises."""
    target = tmp_path / "figuresofmerit.csv"
    with stream_csv_writer(target, COLUMNS) as write:
        write({"peptide": "P", "LOD": 1.0, "LOQ": 2.0})

    with pytest.raises(RuntimeError, match="stopped"):
        with stream_csv_writer(target, COLUMNS) as write:
            write({"peptide": "Q", "LOD": 3.0, "LOQ": 4.0})
            raise RuntimeError("stopped")

    assert [p.name for p in tmp_path.iterdir()] == ["figuresofmerit.csv"]
    assert target.read_text() == "peptide,LOD,LOQ\nP,1.0,2.0\n"
