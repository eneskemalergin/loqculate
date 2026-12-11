"""Tests for loqculate.compat: OriginalWLS and OriginalCV.

Structure:
  * Interface/ABC compliance for both classes
  * MODEL_REGISTRY registration
  * Synthetic-data unit tests (deterministic, no external files)
  * Regression tests against the Pino 2020 scripts' outputs on the demo data,
    stored in ``tests/fixtures/pino2020_demo_reference.csv`` (OriginalWLS LOD,
    OriginalCV LOQ)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from loqculate.compat import OriginalCV, OriginalWLS
from loqculate.models import MODEL_REGISTRY
from loqculate.models.base import CalibrationModel

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
DEMO_DATA = ROOT / "data" / "demo" / "one_protein.csv"
DEMO_MAP = ROOT / "data" / "demo" / "filename2samplegroup_map.csv"
REFERENCE = Path(__file__).parent / "fixtures" / "pino2020_demo_reference.csv"

# lmfit's Levenberg-Marquardt (the script) and SciPy's TRF (the port) reach
# different minima for this demo peptide: LOD 0.0401 in the script, 0.0285 in
# the port.
SOLVER_DIVERGES = {"DDTAQTVSEAR"}


# ---------------------------------------------------------------------------
# Shared synthetic data
# ---------------------------------------------------------------------------


def _make_simple_curve(
    concs=(0.001, 0.01, 0.1, 1.0, 10.0),
    n_reps=4,
    seed=0,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic piecewise-linear calibration data with clear LOD/LOQ."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in concs:
        signal = max(c * 1e7, 5e4)  # piecewise: plateau at 5e4
        for _ in range(n_reps):
            xs.append(c)
            ys.append(signal * rng.lognormal(0, 0.05))
    return np.array(xs), np.array(ys)


def _make_low_cv_curve(
    concs=(0.01, 0.05, 0.1, 0.5, 1.0),
    cv_target=0.05,
    n_reps=4,
    seed=1,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic curve where every concentration has CV < 20%."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in concs:
        signal = c * 1e7
        for _ in range(n_reps):
            xs.append(c)
            ys.append(abs(signal * rng.normal(1.0, cv_target)))
    return np.array(xs), np.array(ys)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reference() -> dict[str, dict[str, float]]:
    """Read the scripts' values per peptide; ``nan`` is what a script writes when it finds none."""
    with open(REFERENCE, newline="") as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        return {
            row["peptide"]: {"wls_lod": float(row["wls_lod"]), "cv_loq": float(row["cv_loq"])}
            for row in rows
        }


def _load_demo_peptides() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load one_protein.csv via loqculate's reader."""
    from loqculate.io import read_calibration_data

    data = read_calibration_data(str(DEMO_DATA), str(DEMO_MAP))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pep in np.unique(data.peptide):
        mask = data.peptide == pep
        out[pep] = (data.concentration[mask], data.area[mask])
    return out


# ---------------------------------------------------------------------------
# 1. Interface / ABC compliance
# ---------------------------------------------------------------------------


class TestOriginalWLSInterface:
    def test_is_calibration_model(self):
        assert isinstance(OriginalWLS(), CalibrationModel)

    def test_fit_returns_self(self):
        x, y = _make_simple_curve()
        m = OriginalWLS()
        assert m.fit(x, y) is m

    def test_is_fitted_after_fit(self):
        x, y = _make_simple_curve()
        m = OriginalWLS().fit(x, y)
        assert m.is_fitted_

    def test_predict_shape(self):
        x, y = _make_simple_curve()
        m = OriginalWLS().fit(x, y)
        x_new = np.array([0.01, 0.1, 1.0])
        pred = m.predict(x_new)
        assert pred.shape == x_new.shape

    def test_predict_non_negative(self):
        x, y = _make_simple_curve()
        m = OriginalWLS().fit(x, y)
        x_new = np.linspace(0.001, 10.0, 50)
        assert np.all(m.predict(x_new) >= 0)

    def test_lod_finite(self):
        x, y = _make_simple_curve()
        m = OriginalWLS().fit(x, y)
        lod = m.lod()
        assert math.isfinite(lod), f"Expected finite LOD, got {lod}"

    def test_loq_ge_lod(self):
        x, y = _make_simple_curve()
        m = OriginalWLS().fit(x, y)
        lod = m.lod()
        loq = m.loq()
        if math.isfinite(loq):
            assert loq >= lod, f"LOQ ({loq}) < LOD ({lod})"

    def test_supports_lod_true(self):
        assert OriginalWLS().supports_lod() is True

    def test_summary_keys(self):
        x, y = _make_simple_curve()
        m = OriginalWLS().fit(x, y)
        s = m.summary()
        for key in ("slope", "intercept_linear", "intercept_noise", "lod", "loq"):
            assert key in s, f"Missing key '{key}' in summary"

    def test_slope_positive(self):
        x, y = _make_simple_curve()
        m = OriginalWLS().fit(x, y)
        assert m.params_["slope"] > 0

    def test_not_fitted_before_fit(self):
        m = OriginalWLS()
        with pytest.raises(RuntimeError):
            m.predict(np.array([1.0]))


class TestOriginalCVInterface:
    def test_is_calibration_model(self):
        assert isinstance(OriginalCV(), CalibrationModel)

    def test_fit_returns_self(self):
        x, y = _make_low_cv_curve()
        m = OriginalCV()
        assert m.fit(x, y) is m

    def test_is_fitted_after_fit(self):
        x, y = _make_low_cv_curve()
        m = OriginalCV().fit(x, y)
        assert m.is_fitted_

    def test_loq_finite(self):
        x, y = _make_low_cv_curve()
        m = OriginalCV().fit(x, y)
        assert math.isfinite(m.loq()), f"Expected finite LOQ, got {m.loq()}"

    def test_lod_always_inf(self):
        x, y = _make_low_cv_curve()
        m = OriginalCV().fit(x, y)
        assert not math.isfinite(m.lod())

    def test_supports_lod_false(self):
        assert OriginalCV().supports_lod() is False

    def test_predict_raises(self):
        x, y = _make_low_cv_curve()
        m = OriginalCV().fit(x, y)
        with pytest.raises(NotImplementedError):
            m.predict(np.array([1.0]))

    def test_cv_table_populated(self):
        x, y = _make_low_cv_curve(concs=(0.01, 0.1, 1.0))
        m = OriginalCV().fit(x, y)
        assert set(m.cv_table_.keys()) == {0.01, 0.1, 1.0}

    def test_not_fitted_before_fit(self):
        m = OriginalCV()
        with pytest.raises(RuntimeError):
            m.loq()


# ---------------------------------------------------------------------------
# 2. MODEL_REGISTRY
# ---------------------------------------------------------------------------


class TestModelRegistry:
    def test_original_wls_in_registry(self):
        assert "original_wls" in MODEL_REGISTRY

    def test_original_cv_in_registry(self):
        assert "original_cv" in MODEL_REGISTRY

    def test_registry_returns_correct_classes(self):
        assert MODEL_REGISTRY["original_wls"] is OriginalWLS
        assert MODEL_REGISTRY["original_cv"] is OriginalCV

    def test_can_instantiate_from_registry(self):
        m = MODEL_REGISTRY["original_wls"]()
        assert isinstance(m, OriginalWLS)


# ---------------------------------------------------------------------------
# 3. Synthetic unit tests
# ---------------------------------------------------------------------------


class TestOriginalWLSSynthetic:
    def test_loq_below_max_concentration(self):
        x, y = _make_simple_curve(concs=(0.001, 0.01, 0.1, 1.0, 10.0), n_reps=5)
        m = OriginalWLS(n_boot=20).fit(x, y)
        loq = m.loq()
        if math.isfinite(loq):
            assert loq <= 10.0

    def test_cv_thresh_effect(self):
        """Stricter CV threshold should give equal or higher LOQ."""
        x, y = _make_simple_curve(concs=(0.001, 0.01, 0.1, 1.0, 10.0), n_reps=5)
        m_loose = OriginalWLS(cv_thresh=0.5, n_boot=30).fit(x, y)
        m_strict = OriginalWLS(cv_thresh=0.05, n_boot=30).fit(x, y)
        loose_loq = m_loose.loq()
        strict_loq = m_strict.loq()
        # a stricter threshold can only give an LOQ >= the looser one's (or inf)
        if math.isfinite(loose_loq) and math.isfinite(strict_loq):
            assert strict_loq >= loose_loq - 1e-9

    def test_few_points_raises(self):
        with pytest.raises(ValueError):
            OriginalWLS().fit(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    def test_single_unique_conc_raises(self):
        with pytest.raises(ValueError):
            OriginalWLS().fit(np.full(5, 1.0), np.ones(5))

    def test_deterministic_lod(self):
        """LOD is deterministic: two fits on the same data give identical LODs."""
        x, y = _make_simple_curve()
        # LOD is computed before the bootstrap; fitting twice yields the same value.
        lod1 = OriginalWLS(n_boot=10).fit(x, y)._lod_val
        lod2 = OriginalWLS(n_boot=10).fit(x, y)._lod_val
        assert lod1 == lod2


class TestOriginalCVSynthetic:
    def test_loq_exact_threshold(self):
        """A CV equal to the threshold passes (``<=``); one just above it does not."""
        x = np.repeat([0.001, 0.01, 0.1], 4)
        y = np.array([1.0, 3.0, 1.0, 3.0, 8.0, 12.0, 8.0, 12.0, 95.0, 105.0, 95.0, 105.0])
        cv_at_001 = OriginalCV().fit(x, y).cv_table_[0.01]

        assert OriginalCV(cv_thresh=cv_at_001).fit(x, y).loq() == 0.01
        below = np.nextafter(cv_at_001, 0.0)
        assert OriginalCV(cv_thresh=below).fit(x, y).loq() == 0.1

    def test_all_high_cv_gives_inf(self):
        """All CVs above the threshold give LOQ = inf."""
        rng = np.random.default_rng(0)
        xs, ys = [], []
        for c in [0.01, 0.1, 1.0]:
            for _ in range(5):
                xs.append(c)
                ys.append(abs(c * 1e7 * rng.normal(1.0, 0.8)))  # CV ~80%
        m = OriginalCV(cv_thresh=0.20).fit(np.array(xs), np.array(ys))
        assert not math.isfinite(m.loq())

    def test_zero_concentration_excluded(self):
        """Zero-concentration entries (blanks) must not be the LOQ."""
        rng = np.random.default_rng(2)
        xs, ys = [], []
        for c in [0.0, 0.01, 0.1]:
            for _ in range(5):
                xs.append(c)
                # blank (c=0) gets a tiny low-CV signal
                if c == 0.0:
                    ys.append(abs(rng.normal(500, 10)))
                else:
                    ys.append(abs(c * 1e7 * rng.normal(1.0, 0.05)))
        m = OriginalCV(cv_thresh=0.20).fit(np.array(xs), np.array(ys))
        assert m.cv_table_[0.0] < 0.20
        assert m.loq() == 0.01, "LOQ must be the first positive concentration, not the blank (0)"

    def test_loq_is_min_good_concentration(self):
        """All positive concentrations have CV <= threshold, so LOQ = min positive conc."""
        rng = np.random.default_rng(3)
        concs = [0.01, 0.05, 0.1, 0.5]
        xs, ys = [], []
        for c in concs:
            for _ in range(10):
                xs.append(c)
                ys.append(abs(c * 1e7 * rng.normal(1.0, 0.03)))  # CV ~3%
        m = OriginalCV(cv_thresh=0.20).fit(np.array(xs), np.array(ys))
        assert math.isfinite(m.loq())
        assert math.isclose(m.loq(), min(concs), rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 4. Regression: OriginalWLS vs old/calculate-loq.py
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference() -> dict[str, dict[str, float]]:
    return _reference()


@pytest.fixture(scope="module")
def wls_results() -> dict[str, dict[str, float]]:
    """Fit OriginalWLS on every demo peptide; an exception fails the tests."""
    results = {}
    for pep, (x, y) in _load_demo_peptides().items():
        m = OriginalWLS(n_boot=100, cv_thresh=0.2, std_mult=2.0).fit(x, y)
        results[pep] = {"lod": m.lod(), "loq": m.loq()}
    return results


@pytest.fixture(scope="module")
def cv_results() -> dict[str, float]:
    """Fit OriginalCV on every demo peptide; an exception fails the tests."""
    return {
        pep: OriginalCV(cv_thresh=0.2).fit(x, y).loq()
        for pep, (x, y) in _load_demo_peptides().items()
    }


class TestOriginalWLSRegression:
    """Compare OriginalWLS LOD with ``old/calculate-loq.py`` on every demo peptide.

    LOQ values are not compared: the script's bootstrap CV depends on the
    solver's result on each replicate (lmfit Levenberg-Marquardt there, SciPy
    TRF here), so borderline LOQs differ.  Only the case without an LOD is
    checked, where no LOQ can exist with either solver.
    """

    # 20%, the agreement tolerance of benchmarks/bench_real_data.py.
    LOD_RTOL = 0.20

    def test_every_reference_peptide_is_fitted(self, reference, wls_results):
        assert set(wls_results) == set(reference)
        assert len(reference) == 27

    def test_lod_agreement(self, reference, wls_results):
        """Where the script finds an LOD, the port's LOD is within LOD_RTOL of it."""
        failures = []
        for pep, ref in reference.items():
            expected, got = ref["wls_lod"], wls_results[pep]["lod"]
            if pep in SOLVER_DIVERGES or math.isnan(expected):
                continue
            if not math.isfinite(got):
                failures.append(f"{pep}: expected={expected:.6g}, got={got}")
                continue
            rdiff = abs(got - expected) / max(abs(expected), abs(got))
            if rdiff > self.LOD_RTOL:
                failures.append(f"{pep}: expected={expected:.6g}, got={got:.6g}, rdiff={rdiff:.1%}")

        assert not failures, f"{len(failures)} LOD regression failure(s):\n" + "\n".join(failures)

    def test_no_lod_where_the_script_finds_none(self, reference, wls_results):
        """Where the script writes nan for the LOD, the port gives inf, and so does its LOQ."""
        no_lod = [pep for pep, ref in reference.items() if math.isnan(ref["wls_lod"])]
        assert no_lod == ["RGEGFMVVTATGDNTFVGR", "SAADIVFLAPGLSAIIDALK"]
        for pep in no_lod:
            assert wls_results[pep]["lod"] == np.inf, pep
            assert wls_results[pep]["loq"] == np.inf, pep

    def test_solver_divergence_is_still_present(self, reference, wls_results):
        """The peptides left out of the LOD comparison still differ by more than LOD_RTOL."""
        for pep in SOLVER_DIVERGES:
            expected, got = reference[pep]["wls_lod"], wls_results[pep]["lod"]
            assert abs(got - expected) / max(expected, got) > self.LOD_RTOL, pep


# ---------------------------------------------------------------------------
# 5. Regression: OriginalCV vs old/loq_by_cv.py
# ---------------------------------------------------------------------------


class TestOriginalCVRegression:
    """Compare OriginalCV LOQ with ``old/loq_by_cv.py`` on every demo peptide."""

    def test_loq_exact_match(self, reference, cv_results):
        """The LOQ equals the script's (deterministic, no bootstrap); its nan is the port's inf."""
        assert set(cv_results) == set(reference)
        failures = []
        for pep, ref in reference.items():
            expected, got = ref["cv_loq"], cv_results[pep]
            if math.isnan(expected):
                if got != np.inf:
                    failures.append(f"{pep}: script found no LOQ, port gave {got}")
            elif got != expected:
                failures.append(f"{pep}: expected={expected!r}, got={got!r}")

        assert not failures, f"{len(failures)} LOQ regression failure(s):\n" + "\n".join(failures)


# ---------------------------------------------------------------------------
# 6. Where OriginalWLS and OriginalCV differ from the scripts on purpose
# ---------------------------------------------------------------------------


class TestOriginalWLSDifferencesFromScript:
    """Each case where the port gives ``inf`` and old/calculate-loq.py does not.

    The script's values in the docstrings come from ``process_peptide`` with
    lmfit 1.3.4, 100 replicates, ``std_mult`` 2, and ``cv_thresh`` 0.2.
    """

    def test_one_point_below_the_knot_gives_inf_not_nan(self):
        """One noise point has no sample standard deviation; the script writes LOD nan."""
        m = OriginalWLS().fit([0, 0.5, 1, 2, 4, 8], [10, 50, 100, 200, 400, 800])
        assert m.lod() == np.inf
        assert m.loq() == np.inf

    def test_lod_above_the_top_level_is_inf(self):
        """The script returns its unguarded LOD of 12.46 here, above the top level 4."""
        x = np.array([0, 0, 1, 1, 2, 2, 4, 4], dtype=float)
        y = np.array([100, 300, 120, 280, 110, 290, 150, 330], dtype=float)
        assert OriginalWLS().fit(x, y).lod() == np.inf

    def test_lod_below_the_second_level_is_inf(self):
        """The script returns its unguarded LOD of 0.052 here, below the second level 1."""
        x = np.repeat([0.0, 1.0, 2.0, 4.0], 3)
        y = np.where(x == 0, 100.0, 1000 * x + 50) + np.tile([0.0, 1.0, -1.0], 4)
        m = OriginalWLS().fit(x, y)
        assert m.lod() == np.inf
        assert m.loq() == np.inf

    def test_no_bootstrap_replicate_gives_an_inf_loq(self):
        """With n_boot=0 the LOD is still computed and the LOQ is inf; the script raises."""
        x, y = _make_simple_curve()
        m = OriginalWLS(n_boot=0).fit(x, y)
        assert math.isfinite(m.lod())
        assert m.loq() == np.inf

    def test_equal_areas_give_no_bootstrap(self):
        """Every resample of equal areas is constant, so there is no bootstrap to redraw."""
        from loqculate.compat.wls import _bootstrap_many_legacy

        x = np.repeat([0.0, 1.0, 2.0], 3)
        assert _bootstrap_many_legacy(x, np.full(x.size, 50.0), np.linspace(0, 2, 5), 10) is None

    def test_min_noise_and_min_linear_points_are_unused(self):
        """The script's piecewise LOD rule reads neither option, and the port keeps that."""
        x, y = _make_simple_curve()
        base = OriginalWLS(n_boot=10).fit(x, y)
        other = OriginalWLS(n_boot=10, min_noise_points=9, min_linear_points=9).fit(x, y)
        assert (other.lod(), other.loq()) == (base.lod(), base.loq())


class TestOriginalCVInput:
    def test_empty_input_is_rejected(self):
        with pytest.raises(ValueError, match="at least one observation"):
            OriginalCV().fit(np.array([]), np.array([]))

    def test_lengths_must_match(self):
        with pytest.raises(ValueError, match="one area per concentration"):
            OriginalCV().fit(np.array([1.0, 2.0]), np.array([1.0]))
