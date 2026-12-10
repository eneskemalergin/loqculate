"""Edge-case scenario tests: degenerate inputs must not crash, hang, or give a wrong value.

Each test builds one named scenario from ``loqculate.testing.scenarios`` or a
small constructed curve.
"""

from __future__ import annotations

import numpy as np
import pytest

from loqculate.models import EmpiricalCV, PiecewiseWLS
from loqculate.testing.scenarios import get_scenario
from loqculate.utils.threshold import find_loq_threshold


def _first_peptide(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the concentration and area arrays of a scenario's first peptide."""
    dataset = get_scenario(name).generate()
    mask = dataset.peptide == dataset.peptide[0]
    return dataset.concentration[mask], dataset.area[mask]


# ---------------------------------------------------------------------------
# PiecewiseWLS edge cases
# ---------------------------------------------------------------------------


def test_all_zero_does_not_hang():
    """All-zero areas fit flat and give an infinite LOD."""
    x, y = _first_peptide("all_zero")

    model = PiecewiseWLS(n_boot_reps=10).fit(x, y)

    assert model.params_["slope"] == 0.0
    assert model.lod() == np.inf


def test_constant_area_fit_is_flat():
    """Constant (nonzero) areas are also no-signal: slope 0, LOD infinite."""
    x = np.array([0.0, 1.0, 10.0, 100.0, 0.0, 1.0, 10.0, 100.0])
    y = np.full_like(x, 42.0)
    model = PiecewiseWLS(n_boot_reps=0).fit(x, y)
    assert model.params_["slope"] == 0.0
    assert model.params_["intercept_noise"] == 42.0
    assert model.lod() == np.inf


def test_all_noise_lod_inf():
    """No linear signal gives an infinite LOD, never NaN."""
    x, y = _first_peptide("all_noise")

    lod = PiecewiseWLS(n_boot_reps=10).fit(x, y).lod()

    assert lod == np.inf


def test_model_loq_is_the_sliding_window_threshold_of_its_cv_profile():
    """loq() applies the sliding-window rule to the model's own bootstrap CV grid."""
    x, y = _first_peptide("ideal_curve")
    model = PiecewiseWLS(n_boot_reps=30, seed=42, sliding_window=3).fit(x, y)

    loq = model.loq(cv_thresh=0.2)
    expected = find_loq_threshold(model._x_grid, model._boot_summary["cv"], cv_thresh=0.2, window=3)

    assert np.isfinite(loq)
    assert loq == expected


@pytest.mark.parametrize("name", ["sparse_curve", "wide_dynamic_range"])
def test_sparse_or_wide_curve_gives_ordered_finite_limits(name):
    """Four levels, or five orders of magnitude in x, still give 0 < LOD <= LOQ < max(x)."""
    x, y = _first_peptide(name)

    model = PiecewiseWLS(n_boot_reps=10).fit(x, y)
    lod, loq = model.lod(), model.loq()

    assert 0 < lod <= loq < np.max(x)


# ---------------------------------------------------------------------------
# EmpiricalCV edge cases
# ---------------------------------------------------------------------------


def test_empirical_cv_loq_skips_a_level_that_bounces_back():
    """A level that passes the CV threshold but is followed by one that fails is not the LOQ.

    Three replicates m * (1 - d, 1, 1 + d) have a CV of exactly d.
    """
    levels = [1.0, 2.0, 3.0, 4.0, 5.0]
    cvs = [0.10, 0.50, 0.05, 0.05, 0.05]
    x = np.repeat(levels, 3)
    y = np.concatenate(
        [1000.0 * c * np.array([1.0 - d, 1.0, 1.0 + d]) for c, d in zip(levels, cvs)]
    )

    assert EmpiricalCV(sliding_window=1).fit(x, y).loq() == 1.0
    assert EmpiricalCV(sliding_window=3).fit(x, y).loq() == 3.0


def test_single_replicate_rejects_empirical_cv():
    """One replicate per concentration leaves CV undefined, so fit raises ValueError."""
    x, y = _first_peptide("single_replicate")

    with pytest.raises(ValueError, match="replicate"):
        EmpiricalCV().fit(x, y)


def test_blank_with_low_cv_is_never_the_loq():
    """A blank whose CV passes the threshold is skipped; the LOQ is the first positive level."""
    x, y = _first_peptide("blank_only_low_cv")

    model = EmpiricalCV().fit(x, y)

    assert model.cv_table_[0.0] < 0.2
    assert model.loq() == 0.5
