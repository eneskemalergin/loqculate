"""Configuration constants for loqculate.

Centralizes defaults for LOD/LOQ thresholds, bootstrap size, grid density,
weights, knot search, and CLI batching. Keep I/O and fitting policy out of
this module.
"""

from __future__ import annotations

DEFAULT_STD_MULT = 2  # multiplier of noise std for LOD
DEFAULT_CV_THRESH = 0.2  # 20 % CV threshold for LOQ
DEFAULT_BOOT_REPS = 100  # number of bootstrap replicates
DEFAULT_LOQ_GRID_POINTS = 100  # grid bins between LOD and max(x)
DEFAULT_DELTA_GRID_POINTS = 1000  # grid bins for analytical (delta) LOQ CV profile
DEFAULT_MIN_NOISE_POINTS = 2  # minimum calibration points below LOD
DEFAULT_MIN_LINEAR_POINTS = 1  # minimum calibration points above LOD
DEFAULT_WEIGHT_CAP = 1000  # max value for WLS weight 1/sqrt(x)
DEFAULT_SLIDING_WINDOW = 3  # consecutive points that must stay below CV threshold
DEFAULT_KINK_GUARD_FACTOR = 2  # kink band half-width, in units of the smallest calibration spacing
DEFAULT_CHUNK_SIZE = 100  # peptides per multiprocessing batch
DEFAULT_MODEL = "piecewise_cf"  # default model for the fit sub-command

# Relative tolerance on det(G) of a WLS line fit, against sum(W*x^2) * sum(W): at or below it the
# segment has one concentration, and the line falls back to a flat weighted mean.
KNOT_SEARCH_SINGULAR_RTOL = 1e-12
VECTORIZED_BOOTSTRAP_MEMORY_LIMIT_MB = 100  # max bootstrap matrix size before falling back to loop
