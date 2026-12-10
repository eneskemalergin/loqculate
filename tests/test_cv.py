"""Tests for the per-level CV helper."""

from __future__ import annotations

import numpy as np
import pytest

from loqculate.utils.cv import vectorized_cv_stats


def test_cv_is_accurate_when_the_mean_dwarfs_the_spread():
    """Areas near 1e9 with a spread of 3 give CV 3e-9, not 0 from cancellation."""
    x = np.zeros(3)
    y = np.array([1e9, 1e9 + 3.0, 1e9 + 6.0])

    _, _, _, cvs = vectorized_cv_stats(x, y)

    assert cvs[0] == pytest.approx(3.0 / (1e9 + 3.0), rel=1e-6)


def test_cv_matches_numpy_per_level():
    """Each level's CV equals numpy's sample standard deviation over its mean."""
    x = np.repeat([1.0, 2.0], 4)
    y = np.array([10.0, 11.0, 9.5, 10.5, 20.0, 22.0, 19.0, 21.0])

    concs, counts, _, cvs = vectorized_cv_stats(x, y)

    np.testing.assert_array_equal(concs, [1.0, 2.0])
    np.testing.assert_array_equal(counts, [4.0, 4.0])
    for i, c in enumerate(concs):
        level = y[x == c]
        assert cvs[i] == pytest.approx(np.std(level, ddof=1) / np.mean(level), rel=1e-12)


def test_single_replicate_level_has_nan_cv():
    """A level with one observation has no CV."""
    _, _, _, cvs = vectorized_cv_stats(np.array([1.0, 2.0, 2.0]), np.array([5.0, 6.0, 7.0]))

    assert np.isnan(cvs[0])
    assert np.isfinite(cvs[1])
