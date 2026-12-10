"""Tests for where loqculate.plotting saves per-peptide figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from loqculate import EmpiricalCV, PiecewiseCF
from loqculate.plotting import plot_calibration, plot_cv_profile, plot_model_comparison
from loqculate.plotting._files import figure_path


def _calibration_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Return a noisy plateau-then-line curve with three replicates per level."""
    rng = np.random.default_rng(7)
    levels = np.array([0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
    x = np.repeat(levels, 3)
    y = np.maximum(5.0, 2.0 * x) + rng.normal(0.0, 0.2, size=x.shape)
    return x, y


@pytest.mark.parametrize("peptide_id", ["../escape", "a/b", "/abs", "a\\b", "..", "."])
def test_id_with_separators_or_dots_names_a_file_in_the_directory(
    tmp_path: Path, peptide_id: str
) -> None:
    """A peptide ID with path separators or dot names stays inside the output directory."""
    path = figure_path(tmp_path, peptide_id)

    assert path.parent == tmp_path
    assert path.suffix == ".png"
    assert path.stem not in ("", ".", "..")


def test_characters_invalid_on_windows_become_underscores(tmp_path: Path) -> None:
    """A UniMod-style ID loses the colon, which Windows forbids in file names."""
    path = figure_path(tmp_path, "PEPM(UniMod:35)IDE", "_cv")

    assert path == tmp_path / "PEPM(UniMod_35)IDE_cv.png"


def test_id_with_only_valid_characters_keeps_its_name(tmp_path: Path) -> None:
    """A bracketed modification ID is used as written."""
    path = figure_path(tmp_path, "PEPC[+57.0214635]TIDE")

    assert path == tmp_path / "PEPC[+57.0214635]TIDE.png"


def test_file_path_is_returned_unchanged(tmp_path: Path) -> None:
    """A path that is not an existing directory is the file to write."""
    target = tmp_path / "chosen.png"

    assert figure_path(target, "../escape") == target


def _cf(x: np.ndarray, y: np.ndarray) -> PiecewiseCF:
    return PiecewiseCF(n_boot_reps=10, seed=1).fit(x, y)


_PLOTS = [
    pytest.param(
        lambda x, y, out: plot_calibration(_cf(x, y), x, y, "../escape", output_path=out),
        ".._escape.png",
        id="calibration",
    ),
    pytest.param(
        lambda x, y, out: plot_cv_profile(EmpiricalCV().fit(x, y), "../escape", output_path=out),
        ".._escape_cv.png",
        id="cv_profile",
    ),
    pytest.param(
        lambda x, y, out: plot_model_comparison(
            {"cf": _cf(x, y)}, x, y, "../escape", output_path=out
        ),
        ".._escape_comparison.png",
        id="comparison",
    ),
]


@pytest.mark.parametrize(("plot", "expected_name"), _PLOTS)
def test_plot_with_escaping_id_writes_inside_output_directory(
    tmp_path: Path, plot, expected_name: str
) -> None:
    """Each plot function saves a figure for ``../escape`` inside the output directory."""
    x, y = _calibration_arrays()
    out = tmp_path / "out"
    out.mkdir()

    plot(x, y, out)

    assert [p.name for p in out.iterdir()] == [expected_name]
    assert [p.name for p in tmp_path.iterdir()] == ["out"]


@pytest.mark.parametrize(("plot", "expected_name"), _PLOTS)
def test_figure_is_closed_when_saving_fails(
    tmp_path: Path, monkeypatch, plot, expected_name
) -> None:
    """A figure whose save raises is closed before the error reaches the caller."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    def _fail(self, *args, **kwargs):
        raise OSError("disk full")

    x, y = _calibration_arrays()
    monkeypatch.setattr(Figure, "savefig", _fail)
    open_before = plt.get_fignums()

    with pytest.raises(OSError, match="disk full"):
        plot(x, y, tmp_path)

    assert plt.get_fignums() == open_before
