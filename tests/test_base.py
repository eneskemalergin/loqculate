"""Base class tests: every model must implement these methods."""

import numpy as np
import pytest

from loqculate.models import EmpiricalCV, PiecewiseCF, PiecewiseWLS
from loqculate.models.base import CalibrationModel

# Concrete models under test
_MODEL_CLASSES = [PiecewiseWLS, EmpiricalCV]


@pytest.fixture(params=_MODEL_CLASSES, ids=[m.__name__ for m in _MODEL_CLASSES])
def empty_model(request):
    return request.param()


@pytest.fixture
def simple_xy():
    """Minimal valid dataset: 3 concentration levels, 3 reps each."""
    concs = np.repeat([1.0, 10.0, 100.0], 3)
    areas = np.array(
        [
            550,
            560,
            540,  # noise plateau
            5200,
            5100,
            5300,  # linear
            50200,
            49800,
            50500,
        ],
        dtype=float,
    )
    return concs, areas


class TestBaseContract:
    def test_is_calibration_model(self, empty_model):
        assert isinstance(empty_model, CalibrationModel)

    def test_not_fitted_before_fit(self, empty_model):
        assert not empty_model.is_fitted_

    def test_predict_before_fit_raises(self, empty_model):
        with pytest.raises(RuntimeError, match=r"fit\(\)"):
            empty_model.predict(np.array([1.0]))

    def test_fit_returns_self(self, empty_model, simple_xy):
        x, y = simple_xy
        result = empty_model.fit(x, y)
        assert result is empty_model

    def test_is_fitted_after_fit(self, empty_model, simple_xy):
        x, y = simple_xy
        empty_model.fit(x, y)
        assert empty_model.is_fitted_

    def test_predict_returns_array(self, empty_model, simple_xy):
        x, y = simple_xy
        empty_model.fit(x, y)
        out = empty_model.predict(np.array([5.0, 50.0]))
        assert isinstance(out, np.ndarray)
        assert out.shape == (2,)

    def test_lod_is_float(self, empty_model, simple_xy):
        x, y = simple_xy
        empty_model.fit(x, y)
        lod = empty_model.lod()
        assert isinstance(lod, float)

    def test_loq_is_float(self, empty_model, simple_xy):
        x, y = simple_xy
        empty_model.fit(x, y)
        loq = empty_model.loq()
        assert isinstance(loq, float)

    def test_summary_is_dict(self, empty_model, simple_xy):
        x, y = simple_xy
        empty_model.fit(x, y)
        s = empty_model.summary()
        assert isinstance(s, dict)
        assert "loq" in s

    def test_supports_uloq_false_by_default(self, empty_model):
        assert not empty_model.supports_uloq()

    def test_uloq_returns_inf(self, empty_model):
        assert empty_model.uloq() == np.inf

    def test_stored_training_data(self, empty_model, simple_xy):
        x, y = simple_xy
        empty_model.fit(x, y)
        np.testing.assert_array_equal(empty_model.x_, x)
        np.testing.assert_array_equal(empty_model.y_, y)


class TestPiecewiseWLS:
    def test_lod_finite_on_clear_curve(self, ideal_single_peptide):
        x, y = ideal_single_peptide
        model = PiecewiseWLS(n_boot_reps=10).fit(x, y)
        assert np.isfinite(model.lod())

    def test_params_keys(self, simple_xy):
        x, y = simple_xy
        model = PiecewiseWLS().fit(x, y)
        assert "slope" in model.params_
        assert "intercept_linear" in model.params_
        assert "intercept_noise" in model.params_

    def test_fit_too_few_points_raises(self):
        with pytest.raises(ValueError, match="3 data points"):
            PiecewiseWLS().fit(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    def test_slope_positive(self, simple_xy):
        x, y = simple_xy
        model = PiecewiseWLS().fit(x, y)
        assert model.params_["slope"] > 0


class TestLODGuards:
    """Each LOD guard turns a value the data cannot support into inf.

    The base curve has a plateau near 11 and a line of slope 100, so two
    observations lie below the intersection and the LOD is finite by default.
    """

    X = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    Y = np.array([10.0, 12.0, 100.0, 200.0, 300.0, 400.0, 500.0])

    @pytest.mark.parametrize("model_cls", [PiecewiseCF, PiecewiseWLS])
    def test_default_lod_is_finite(self, model_cls):
        """Two noise observations and five levels above the LOD give a finite LOD."""
        lod = model_cls(n_boot_reps=0).fit(self.X, self.Y).lod()

        assert lod == pytest.approx(0.138284271247, rel=1e-6)

    @pytest.mark.parametrize("model_cls", [PiecewiseCF, PiecewiseWLS])
    def test_too_few_noise_points_gives_inf(self, model_cls):
        """Fewer observations below the intersection than min_noise_points give inf."""
        lod = model_cls(n_boot_reps=0, min_noise_points=3).fit(self.X, self.Y).lod()

        assert lod == np.inf

    @pytest.mark.parametrize("model_cls", [PiecewiseCF, PiecewiseWLS])
    def test_too_few_levels_above_lod_gives_inf(self, model_cls):
        """Fewer concentration levels above the LOD than min_linear_points give inf."""
        lod = model_cls(n_boot_reps=0, min_linear_points=10).fit(self.X, self.Y).lod()

        assert lod == np.inf

    @pytest.mark.parametrize("model_cls", [PiecewiseCF, PiecewiseWLS])
    def test_lod_above_highest_level_gives_inf(self, model_cls):
        """A noisy plateau puts the raw LOD (about 11) above the highest level (4): inf.

        ``min_linear_points=0`` keeps the levels-above-LOD guard out of the way,
        so only the highest-level guard can make the LOD infinite.
        """
        x = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0])
        y = np.array([0.0, 900.0, 0.0, 900.0, 600.0, 700.0, 800.0])

        lod = model_cls(n_boot_reps=0, min_linear_points=0).fit(x, y).lod()

        assert lod == np.inf

    def test_piecewise_cf_fewer_than_three_levels_raises(self):
        """PiecewiseCF needs three concentration levels to place a knot."""
        with pytest.raises(ValueError, match="3 unique x"):
            PiecewiseCF(n_boot_reps=0).fit(
                np.array([1.0, 1.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0, 4.0])
            )


class TestEmpiricalCV:
    def test_lod_inf(self, simple_xy):
        x, y = simple_xy
        model = EmpiricalCV().fit(x, y)
        assert model.lod() == np.inf

    def test_supports_lod_false(self, simple_xy):
        x, y = simple_xy
        model = EmpiricalCV().fit(x, y)
        assert not model.supports_lod()

    def test_cv_table_populated(self, simple_xy):
        x, y = simple_xy
        model = EmpiricalCV().fit(x, y)
        assert len(model.cv_table_) == 3

    def test_loq_excludes_zero_conc(self):
        """A blank whose CV passes the threshold is skipped; the LOQ is the first positive level."""
        concs = np.repeat([0.0, 1.0, 10.0, 100.0], 5)
        areas = np.repeat([100, 600, 5500, 51000], 5).astype(float)
        rng = np.random.default_rng(0)
        areas += rng.normal(0, 10, size=len(areas))

        model = EmpiricalCV().fit(concs, areas)

        assert model.cv_table_[0.0] < 0.2
        assert model.loq(cv_thresh=0.2) == 1.0

    def test_single_replicate_raises(self):
        """Fitting with n=1 at every concentration must raise ValueError (CV undefined)."""
        concs = np.array([1.0, 10.0, 100.0])
        areas = np.array([500.0, 5000.0, 50000.0])
        with pytest.raises(ValueError, match="replicate"):
            EmpiricalCV().fit(concs, areas)

    def test_two_reps_warns_not_raises(self):
        """With 2 reps per concentration CV is computable, so only a warning."""
        concs = np.repeat([1.0, 10.0, 100.0], 2)
        areas = np.array([495.0, 505.0, 4950.0, 5050.0, 49500.0, 50500.0])
        with pytest.warns(UserWarning, match="replicate"):
            EmpiricalCV(min_replicates=3).fit(concs, areas)


class TestFitInputChecks:
    """Both piecewise models reject a curve they cannot fit, with a message naming the problem."""

    X = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    Y = np.array([10.0, 12.0, 100.0, 200.0, 300.0, 400.0, 500.0])

    @pytest.mark.parametrize("model_cls", [PiecewiseCF, PiecewiseWLS])
    @pytest.mark.parametrize(
        ("change", "match"),
        [
            (lambda x, y: (x, np.where(np.arange(y.size) == 3, np.nan, y)), "finite"),
            (lambda x, y: (np.where(np.arange(x.size) == 3, np.nan, x), y), "finite"),
            (lambda x, y: (np.where(np.arange(x.size) == 0, -1.0, x), y), ">= 0"),
            (lambda x, y: (np.where(x > 1.0, 1.0, x), y), "3 unique x"),
            (lambda x, y: (x, y[:-1]), "one area per concentration"),
        ],
        ids=["nan-area", "nan-concentration", "negative-concentration", "two-levels", "length"],
    )
    def test_bad_curve_raises_value_error(self, model_cls, change, match):
        """NaN, a negative concentration, two levels, or mismatched lengths raise ValueError."""
        x, y = change(self.X.copy(), self.Y.copy())

        with pytest.raises(ValueError, match=match):
            model_cls(n_boot_reps=0).fit(x, y)


class TestPiecewiseWLSBootstrap:
    def test_one_level_resample_gives_nan_replicate_not_a_crash(self):
        """A resample with one concentration level and differing areas becomes a NaN replicate."""
        from loqculate.models.piecewise_wls import _bootstrap_lean_piecewise

        x = np.array([1.0, 1.0, 2.0, 4.0])
        y = np.array([10.0, 12.0, 40.0, 100.0])

        predictions, _ = _bootstrap_lean_piecewise(
            x, y, sigma_all=np.ones(4), x_grid=np.array([1.0, 2.0, 4.0]), n_reps=100, seed=42
        )

        # Resamples with one level and two distinct areas reach the initial guess
        # (constant-area resamples are redrawn before it).
        one_level = 0
        for cs in np.random.SeedSequence(42).spawn(100):
            idx = np.random.default_rng(cs).choice(4, size=4, replace=True)
            one_level += np.unique(x[idx]).size == 1 and np.unique(y[idx]).size > 1
        assert one_level > 0, "pre-condition: some resamples hold one level"
        assert np.isnan(predictions).all(axis=1).sum() == one_level

    def test_prediction_interval_brackets_the_fitted_curve(self, ideal_single_peptide):
        """The bootstrap band of the curve contains the fitted curve at most of its own levels."""
        x, y = ideal_single_peptide
        model = PiecewiseWLS(n_boot_reps=20, seed=1).fit(x, y)
        levels = np.unique(x)[1:]

        lower, upper = model.prediction_interval(levels, alpha=0.05)
        fitted = model.predict(levels)

        assert np.all(lower <= upper)
        assert np.mean((lower <= fitted) & (fitted <= upper)) >= 0.8

    def test_prediction_interval_needs_replicates(self, ideal_single_peptide):
        """With n_boot_reps=0 there is no band to compute."""
        x, y = ideal_single_peptide
        model = PiecewiseWLS(n_boot_reps=0).fit(x, y)

        with pytest.raises(ValueError, match="n_boot_reps"):
            model.prediction_interval(np.array([1.0, 2.0]))


class TestCVFromPositiveMeanOnly:
    """A mean of zero or less gives no CV, so no LOQ can sit there."""

    def test_empirical_cv_negative_levels_have_no_cv(self):
        """Levels whose mean area is negative get no CV, and the LOQ is undetermined."""
        x = np.repeat([1.0, 2.0, 4.0], 3)
        y = np.array([-1.0, -100.0, -50.0] * 3)

        model = EmpiricalCV().fit(x, y)

        assert all(np.isnan(cv) for cv in model.cv_table_.values())
        assert model.loq() == np.inf

    def test_piecewise_cf_loq_is_not_placed_on_a_negative_mean(self):
        """The bootstrap LOQ moves past grid points whose mean signal is negative."""
        x = np.repeat([0, 0.5, 1, 2, 4, 8, 16], 3).astype(float)
        y = 10 * x - 5 + 0.3 * np.random.default_rng(3).normal(size=x.size)
        model = PiecewiseCF().fit(x, y)

        lod, loq = model.lod(), model.loq()
        grid, mean = model._x_grid, model._boot_summary["mean"]

        assert mean[0] < 0, "pre-condition: the signal at the LOD is negative"
        assert np.isfinite(loq) and loq > lod
        assert mean[np.argmin(np.abs(grid - loq))] > 0


class TestEmpiricalCVBatchPath:
    """compute_loqs_bulk gives the same LOQ as fitting each peptide."""

    def test_bulk_matches_per_peptide_on_the_demo_data(self):
        """Every demo peptide gets the same LOQ from both paths."""
        from pathlib import Path

        from loqculate.io import read_calibration_data

        demo = Path(__file__).parent.parent / "data" / "demo"
        data = read_calibration_data(
            str(demo / "one_protein.csv"), str(demo / "filename2samplegroup_map.csv")
        )

        bulk = EmpiricalCV.compute_loqs_bulk(data.peptide, data.concentration, data.area)

        for pep in np.unique(data.peptide):
            mask = data.peptide == pep
            single = EmpiricalCV().fit(data.concentration[mask], data.area[mask]).loq()
            assert bulk[str(pep)] == single, pep

    def test_missing_level_does_not_break_the_window(self):
        """A peptide not measured at one level gets the LOQ that fit() gives it."""
        rng = np.random.default_rng(1)
        rows = []
        for pep, levels in (("A", [0, 1, 4, 8]), ("B", [0, 1, 2, 4, 8])):
            for c in levels:
                for _ in range(3):
                    rows.append((pep, float(c), 100 * c * (1 + 0.01 * rng.normal())))
        peps = np.array([r[0] for r in rows])
        concs = np.array([r[1] for r in rows])
        areas = np.array([r[2] for r in rows])

        bulk = EmpiricalCV.compute_loqs_bulk(peps, concs, areas)

        a = peps == "A"
        assert bulk["A"] == EmpiricalCV().fit(concs[a], areas[a]).loq() == 1.0
        assert bulk["B"] == 1.0

    def test_window_below_one_is_rejected(self):
        """A sliding window below 1 is refused by the model and by the batch path."""
        with pytest.raises(ValueError, match="sliding_window"):
            EmpiricalCV(sliding_window=0)
        with pytest.raises(ValueError, match="sliding_window"):
            EmpiricalCV.compute_loqs_bulk(
                np.array(["A"] * 3), np.array([1.0, 2.0, 4.0]), np.ones(3), sliding_window=0
            )
