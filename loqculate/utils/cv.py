"""Shared CV computation utilities used by EmpiricalCV and OriginalCV."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def vectorized_cv_stats(
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-group count, mean, std (ddof=1), and CV using bincount.

    Parameters
    ----------
    x:
        Concentration values (one per observation).
    y:
        Signal/area values (one per observation).

    Returns
    -------
    unique_concs : ndarray
        Sorted unique concentrations.
    counts : ndarray
        Number of observations at each concentration.
    means : ndarray
        Mean signal at each concentration.
    cvs : ndarray
        CV = std/mean at each concentration. NaN where count < 2 or mean == 0.
    """
    unique_concs, inverse = np.unique(x, return_inverse=True)
    n_groups = len(unique_concs)

    counts = np.bincount(inverse, minlength=n_groups).astype(float)
    sums = np.bincount(inverse, weights=y, minlength=n_groups)
    means = sums / counts

    # Bessel-corrected variance from values centred on their group mean, so a
    # mean far larger than the spread does not cancel the variance away.
    centred = y - means[inverse]
    sum_sq = np.bincount(inverse, weights=centred * centred, minlength=n_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = sum_sq / (counts - 1.0)
    stds = np.sqrt(var)

    with np.errstate(invalid="ignore", divide="ignore"):
        cvs = np.where(means != 0, stds / means, np.nan)

    cvs[counts < 2] = np.nan

    return unique_concs, counts, means, cvs
