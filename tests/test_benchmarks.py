"""Tests for src.benchmarks and src.data_loader.

Run from the project root with::

    pytest tests/

All tests operate on small synthetic datasets to stay fast (< 5 s total).
No mocks are used; every test exercises real code paths.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import (
    compute_gaussian_qloglik,
    compute_qlike_loss,
    diebold_mariano_test,
    fit_garch,
    fit_har_rv,
    forecast_har_rv_one_step,
)
from src.data_loader import generate_synthetic_asset_data, get_assets_list


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_df():
    """Small synthetic asset DataFrame (n=300) reused across tests."""
    return generate_synthetic_asset_data(n=300, seed=0)


@pytest.fixture(scope="module")
def returns_arr(synthetic_df):
    return synthetic_df["return"].to_numpy(dtype=np.float64)


@pytest.fixture(scope="module")
def rv_arr(synthetic_df):
    return synthetic_df["realized_variance"].to_numpy(dtype=np.float64)


@pytest.fixture(scope="module")
def har_model(rv_arr):
    """Fitted HAR-RV model reused across forecasting tests."""
    return fit_har_rv(rv_arr, h=1)


# ---------------------------------------------------------------------------
# compute_qlike_loss
# ---------------------------------------------------------------------------

class TestQlikeLoss:
    def test_qlike_loss_positive(self):
        """QLIKE ≥ 0 for arbitrary positive inputs; equals 0 when h == RV."""
        rng = np.random.default_rng(7)
        forecasts = rng.uniform(0.5, 2.0, size=200)
        realized = rng.uniform(0.5, 2.0, size=200)
        losses = compute_qlike_loss(forecasts, realized)
        assert np.all(losses >= 0.0), "QLIKE loss must be non-negative."

    def test_qlike_zero_when_equal(self):
        """Loss is 0 when forecast equals realized variance."""
        x = np.array([1.0, 2.0, 0.5])
        losses = compute_qlike_loss(x, x)
        np.testing.assert_allclose(losses, 0.0, atol=1e-14)

    def test_qlike_loss_known(self):
        """L(forecast=1, realized=2) = 2 - log(2) - 1 = 1 - log(2) ≈ 0.3069."""
        expected = 1.0 - math.log(2.0)
        result = float(compute_qlike_loss(1.0, 2.0))
        assert math.isclose(result, expected, rel_tol=1e-10), (
            f"Expected {expected:.6f}, got {result:.6f}"
        )

    def test_qlike_vectorised(self):
        """compute_qlike_loss handles 1-D arrays element-wise."""
        fc = np.array([1.0, 2.0])
        rv = np.array([2.0, 1.0])
        losses = compute_qlike_loss(fc, rv)
        assert losses.shape == (2,)
        expected_0 = 2.0 - math.log(2.0) - 1.0   # ratio = 2
        expected_1 = 0.5 - math.log(0.5) - 1.0   # ratio = 0.5
        np.testing.assert_allclose(losses, [expected_0, expected_1], rtol=1e-10)


# ---------------------------------------------------------------------------
# diebold_mariano_test
# ---------------------------------------------------------------------------

class TestDieboldMariano:
    def test_dm_test_returns_tuple(self):
        """diebold_mariano_test returns a 2-tuple (stat, p_value)."""
        rng = np.random.default_rng(1)
        loss1 = rng.random(100) + 0.1
        loss2 = rng.random(100) + 0.1
        result = diebold_mariano_test(loss1, loss2)
        assert isinstance(result, tuple), "Must return a tuple."
        assert len(result) == 2, "Tuple must have exactly 2 elements."

    def test_dm_test_same_loss(self):
        """DM statistic is 0 and p-value is 1 when both loss series are identical."""
        rng = np.random.default_rng(2)
        loss = rng.random(200) + 0.1
        dm_stat, p_value = diebold_mariano_test(loss, loss)
        assert math.isclose(dm_stat, 0.0, abs_tol=1e-12), (
            f"Expected DM ≈ 0 for identical losses; got {dm_stat}"
        )
        assert math.isclose(p_value, 1.0, abs_tol=1e-12), (
            f"Expected p-value = 1 for identical losses; got {p_value}"
        )

    def test_dm_stat_finite(self):
        """DM test produces finite stat and p-value in [0, 1] for typical inputs."""
        rng = np.random.default_rng(3)
        loss1 = rng.exponential(scale=0.5, size=150)
        loss2 = rng.exponential(scale=0.6, size=150)
        dm_stat, p_value = diebold_mariano_test(loss1, loss2)
        assert math.isfinite(dm_stat), "DM statistic must be finite."
        assert 0.0 <= p_value <= 1.0, f"p-value out of [0, 1]: {p_value}"

    def test_dm_bandwidth_default(self):
        """Default bandwidth is floor(n^(1/3)) – verify no error for various n."""
        rng = np.random.default_rng(4)
        for n in [30, 100, 500, 1000]:
            loss1 = rng.random(n) + 0.01
            loss2 = rng.random(n) + 0.01
            stat, pv = diebold_mariano_test(loss1, loss2)
            assert math.isfinite(stat)
            assert 0.0 <= pv <= 1.0

    def test_dm_custom_lag(self):
        """max_lag parameter is respected without error."""
        rng = np.random.default_rng(5)
        loss1 = rng.random(100)
        loss2 = rng.random(100)
        stat, pv = diebold_mariano_test(loss1, loss2, max_lag=5)
        assert math.isfinite(stat)

    def test_dm_mismatched_shapes(self):
        """Mismatched array lengths raise ValueError."""
        with pytest.raises(ValueError, match="same shape"):
            diebold_mariano_test(np.ones(10), np.ones(11))


# ---------------------------------------------------------------------------
# compute_gaussian_qloglik
# ---------------------------------------------------------------------------

class TestGaussianQloglik:
    def test_gaussian_qloglik_negative_typical(self):
        """QMLE is negative for typical σ² ~ 2–3, η ~ 0.3–0.8."""
        eta = np.array([0.5, -0.3, 0.8], dtype=np.float64)
        sigma2 = np.array([2.0, 1.5, 3.0], dtype=np.float64)
        result = compute_gaussian_qloglik(eta, sigma2)
        assert result < 0.0, f"Expected negative qloglik; got {result}"

    def test_gaussian_qloglik_finite(self):
        """Result is finite for valid positive sigma2."""
        eta = np.array([0.1, -0.2, 0.3])
        sigma2 = np.array([1.0, 1.0, 1.0])
        result = compute_gaussian_qloglik(eta, sigma2)
        assert math.isfinite(result)

    def test_gaussian_qloglik_known_value(self):
        """Manual calculation: -(1/2)(log(4) + 0.0/4) × 1 obs."""
        # Single observation: eta=0, sigma2=4
        # qloglik = -(1/2)(log(4) + 0) = -log(2)
        result = compute_gaussian_qloglik(np.array([0.0]), np.array([4.0]))
        expected = -math.log(2.0)
        assert math.isclose(result, expected, rel_tol=1e-10), (
            f"Expected {expected:.8f}, got {result:.8f}"
        )

    def test_gaussian_qloglik_monotone_in_sigma(self):
        """Holding η fixed, qloglik decreases as σ² moves away from η²."""
        eta = np.array([1.0])
        # At sigma2 = eta^2 = 1, qloglik is maximised at -(1/2)(0 + 1) = -0.5
        ql_optimal = compute_gaussian_qloglik(eta, np.array([1.0]))
        ql_too_large = compute_gaussian_qloglik(eta, np.array([5.0]))
        ql_too_small = compute_gaussian_qloglik(eta, np.array([0.1]))
        assert ql_optimal > ql_too_large, "qloglik should be highest near η²."
        assert ql_optimal > ql_too_small

    def test_gaussian_qloglik_invalid_sigma(self):
        """Raises ValueError if any sigma2 is non-positive."""
        with pytest.raises(ValueError, match="strictly positive"):
            compute_gaussian_qloglik(np.array([1.0]), np.array([0.0]))
        with pytest.raises(ValueError, match="strictly positive"):
            compute_gaussian_qloglik(np.array([1.0, 1.0]), np.array([1.0, -0.5]))


# ---------------------------------------------------------------------------
# data_loader
# ---------------------------------------------------------------------------

class TestSyntheticData:
    def test_synthetic_data_shape(self):
        """generate_synthetic_asset_data returns DataFrame of the requested length."""
        df = generate_synthetic_asset_data(n=500, seed=1)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 500

    def test_synthetic_data_columns(self):
        """DataFrame has the required columns."""
        df = generate_synthetic_asset_data(n=100, seed=2)
        assert "return" in df.columns
        assert "realized_variance" in df.columns

    def test_synthetic_data_types(self):
        """All value columns are float64."""
        df = generate_synthetic_asset_data(n=100, seed=3)
        assert df["return"].dtype == np.float64
        assert df["realized_variance"].dtype == np.float64

    def test_synthetic_rv_positive(self):
        """Realized variance values are strictly positive."""
        df = generate_synthetic_asset_data(n=500, seed=4)
        assert (df["realized_variance"] > 0).all(), "RV must be strictly positive."

    def test_synthetic_datetime_index(self):
        """Index is a DatetimeIndex (business days)."""
        df = generate_synthetic_asset_data(n=50, seed=5)
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_synthetic_reproducibility(self):
        """Same seed produces identical data."""
        df1 = generate_synthetic_asset_data(n=200, seed=99)
        df2 = generate_synthetic_asset_data(n=200, seed=99)
        pd.testing.assert_frame_equal(df1, df2)

    def test_synthetic_different_seeds(self):
        """Different seeds produce different data."""
        df1 = generate_synthetic_asset_data(n=200, seed=10)
        df2 = generate_synthetic_asset_data(n=200, seed=11)
        assert not df1["return"].equals(df2["return"])


class TestAssetsList:
    def test_assets_list_length(self):
        """get_assets_list() returns exactly 6 asset names."""
        assets = get_assets_list()
        assert len(assets) == 6, f"Expected 6 assets, got {len(assets)}"

    def test_assets_list_contains_expected(self):
        """All six expected tickers are present."""
        assets = get_assets_list()
        expected = {"SPX", "FTSE", "DAX", "N225", "KS11", "BTC"}
        assert set(assets) == expected

    def test_assets_list_returns_list(self):
        """Return type is a list of strings."""
        assets = get_assets_list()
        assert isinstance(assets, list)
        assert all(isinstance(a, str) for a in assets)


# ---------------------------------------------------------------------------
# fit_garch
# ---------------------------------------------------------------------------

class TestFitGarch:
    def test_fit_garch_runs(self, returns_arr):
        """GARCH(1,1) fitting completes without error on synthetic returns."""
        result = fit_garch(returns_arr, model_type="GARCH")
        assert "params" in result
        assert "conditional_variance" in result
        assert "loglik" in result
        assert "result" in result

    def test_fit_garch_variance_positive(self, returns_arr):
        """Fitted conditional variances are strictly positive."""
        result = fit_garch(returns_arr, model_type="GARCH")
        cv = result["conditional_variance"]
        assert np.all(cv > 0), "Conditional variances must be strictly positive."

    def test_fit_garch_variance_shape(self, returns_arr):
        """Conditional variance array has the same length as input."""
        result = fit_garch(returns_arr, model_type="GARCH")
        assert len(result["conditional_variance"]) == len(returns_arr)

    def test_fit_garch_loglik_finite(self, returns_arr):
        """Log-likelihood is a finite scalar."""
        result = fit_garch(returns_arr, model_type="GARCH")
        assert math.isfinite(result["loglik"])

    def test_fit_gjr_runs(self, returns_arr):
        """GJR-GARCH fitting completes without error."""
        result = fit_garch(returns_arr, model_type="GJR")
        assert "loglik" in result
        assert math.isfinite(result["loglik"])

    def test_fit_egarch_runs(self, returns_arr):
        """EGARCH fitting completes without error."""
        result = fit_garch(returns_arr, model_type="EGARCH")
        assert "loglik" in result
        assert math.isfinite(result["loglik"])

    def test_fit_garch_invalid_model_type(self, returns_arr):
        """Unknown model_type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown model_type"):
            fit_garch(returns_arr, model_type="INVALID")


# ---------------------------------------------------------------------------
# fit_har_rv and forecast_har_rv_one_step
# ---------------------------------------------------------------------------

class TestHarRv:
    def test_har_rv_fit(self, rv_arr):
        """HAR-RV fitting returns a statsmodels result with 4 parameters."""
        result = fit_har_rv(rv_arr, h=1)
        assert len(result.params) == 4, (
            f"Expected 4 params (β0, βd, βw, βm), got {len(result.params)}"
        )

    def test_har_rv_fit_has_predict(self, rv_arr):
        """Fitted result has a predict() method."""
        result = fit_har_rv(rv_arr, h=1)
        assert callable(result.predict)

    def test_har_rv_insufficient_data(self):
        """fit_har_rv raises ValueError when series is too short."""
        rv_short = np.ones(10)
        with pytest.raises(ValueError):
            fit_har_rv(rv_short, h=1)

    def test_forecast_har_rv(self, har_model, rv_arr):
        """One-step forecast from HAR-RV model is a finite scalar."""
        forecast = forecast_har_rv_one_step(har_model, rv_arr)
        assert isinstance(forecast, float)
        assert math.isfinite(forecast)

    def test_forecast_har_rv_positive(self, har_model, rv_arr):
        """HAR-RV one-step forecast is positive for synthetic positive-RV data."""
        forecast = forecast_har_rv_one_step(har_model, rv_arr)
        assert forecast > 0.0, (
            f"Expected positive forecast for positive-RV inputs; got {forecast}"
        )

    def test_forecast_har_rv_insufficient_history(self, har_model):
        """forecast_har_rv_one_step raises ValueError when history too short."""
        short_rv = np.ones(10)
        with pytest.raises(ValueError, match="22 observations"):
            forecast_har_rv_one_step(har_model, short_rv)
