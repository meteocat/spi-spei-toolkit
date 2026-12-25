import numpy as np
import pandas as pd
import scipy.stats as scs
import xarray as xr

from spei.core.spei_spi_functions import (
    data_preparation_grid,
    fit_distribution,
    fit_gaussian_mixture,
    compute_monthly_params,
    calculate_spi,
    calculate_spi_grid,
    calculate_spei_grid
)

# ------------------------------------------------------------------
# DATA PREPARATION GRID
# ------------------------------------------------------------------

def test_data_preparation_grid():
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    lat = [0.0, 1.0]
    lon = [0.0, 1.0]

    values = np.ones((10, 2, 2))

    ds = xr.Dataset(
        {"value": (("date", "lat", "lon"), values)},
        coords={"date": dates, "lat": lat, "lon": lon}
    )

    acc = data_preparation_grid(ds, acc_time=5)

    assert np.isnan(acc.value.isel(date=0)).all()

    assert acc.value.isel(date=5, lat=0, lon=0) == 5.0


# ------------------------------------------------------------------
# FIT DISTRIBUTION
# ------------------------------------------------------------------

def test_fit_distribution_gamma():
    data = np.array([1, 2, 3, 4, 5], dtype=float)

    shape, loc, scale = fit_distribution(data, "gamma")

    assert np.isfinite(shape)
    assert np.isfinite(loc)
    assert np.isfinite(scale)


# ------------------------------------------------------------------
# FIT GAUSSIAN MIXTURE
# ------------------------------------------------------------------

def test_fit_gaussian_mixture():
    data = np.array([1, 2, 3, 10, 11, 12], dtype=float)

    means, stds, weights = fit_gaussian_mixture(data, n_components=2)

    assert len(means) == 2
    assert len(stds) == 2
    assert len(weights) == 2

    assert np.isclose(weights.sum(), 1.0)
    assert np.all(np.isfinite(means))


# ------------------------------------------------------------------
# COMPUTE MONTHLY PARAMS
# ------------------------------------------------------------------

def test_compute_monthly_params_gamma():
    dates = pd.date_range("2000-01-01", periods=24, freq="M")
    lat = [0.0]
    lon = [0.0]

    values = np.random.rand(24, 1, 1) + 1.0

    da = xr.DataArray(
        values,
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": lat, "lon": lon},
        name="value"
    )

    da = da.assign_coords(month=("date", da.date.dt.month.data))

    params = compute_monthly_params(da, dist_name="gamma")

    assert "shape" in params
    assert "location" in params
    assert "scale" in params


# ------------------------------------------------------------------
# SPI GRID
# ------------------------------------------------------------------

def test_calculate_spi_grid():
    dates = pd.date_range("2000-01-01", periods=12, freq="M")
    lat = [0.0]
    lon = [0.0]

    data_vals = np.random.rand(12, 1, 1) * 10 + 1

    data = xr.DataArray(
        data_vals,
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": lat, "lon": lon}
    )

    params = xr.Dataset(
        {
            "shape": (("lat", "lon"), np.array([[2.0]])),
            "location": (("lat", "lon"), np.array([[0.0]])),
            "scale": (("lat", "lon"), np.array([[5.0]]))
        },
        coords={"lat": lat, "lon": lon}
    )

    spi = calculate_spi_grid(data, "gamma", params)

    assert "SPI" in spi
    assert np.all(np.isfinite(spi["SPI"].values))


# ------------------------------------------------------------------
# SPEI GRID
# ------------------------------------------------------------------

def test_calculate_spei_grid_GM():
    dates = pd.date_range("2000-01-01", periods=12, freq="M")
    lat = [0.0]
    lon = [0.0]

    data_vals = np.linspace(-10, 10, 12).reshape(12, 1, 1)
    data = xr.DataArray(
        data_vals,
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": lat, "lon": lon}
    )

    params = xr.Dataset(
        {
            "means": (("lat", "lon", "component"), np.array([[[ -5.0, 5.0]]])),
            "stds": (("lat", "lon", "component"), np.array([[[1.0, 1.0]]])),
            "weights": (("lat", "lon", "component"), np.array([[[0.5, 0.5]]]))
        },
        coords={
            "lat": lat,
            "lon": lon,
            "component": [0, 1]
        }
    )

    spei = calculate_spei_grid(data, "GaussianMixture", params)

    assert "SPEI" in spei
    assert np.all(np.isfinite(spei["SPEI"].values))


# ------------------------------------------------------------------
# SPI EDGE CASES (NaN, ZERO PRECIPITATION, EXTREME CDF, IMMUTABILITY)
# ------------------------------------------------------------------

def test_calculate_spi_grid_preserves_nan_and_zero():
    dates = pd.date_range("2020-01-01", periods=6, freq="D")
    lat = [41.0, 42.0]
    lon = [1.0]

    land_vals = np.array([np.nan, 0.0, 0.5, 1.0, 5.0, 10.0])
    sea_vals = np.full(6, np.nan)
    data_vals = np.stack([land_vals, sea_vals], axis=1).reshape(6, 2, 1)

    data = xr.DataArray(
        data_vals,
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": lat, "lon": lon}
    )

    params = xr.Dataset(
        {
            "shape": (("lat", "lon"), np.array([[1.0], [np.nan]])),
            "location": (("lat", "lon"), np.array([[0.0], [np.nan]])),
            "scale": (("lat", "lon"), np.array([[2.0], [np.nan]]))
        },
        coords={"lat": lat, "lon": lon}
    )

    spi_grid = calculate_spi_grid(data, "gamma", params)["SPI"].values
    land_spi = spi_grid[:, 0, 0]
    sea_spi = spi_grid[:, 1, 0]

    # Missing input must remain NaN instead of being replaced with 1
    assert np.isnan(land_spi[0])
    assert np.all(np.isnan(sea_spi))

    # Zero precipitation must use H(0) = prob_zero (gamma CDF(0) = 0), not gamma CDF(1)
    expected_zero_spi = scs.norm.ppf(1.0 / 6.0)
    assert np.isclose(land_spi[1], expected_zero_spi)

    # Trace values strictly in (0, 1) are floored to 1
    assert np.isclose(land_spi[2], land_spi[3])

    # Grid and point SPI implementations must match identically
    point_series = pd.Series(land_vals, index=dates)
    spi_point = calculate_spi(point_series, "gamma", (1.0, 0.0, 2.0))
    np.testing.assert_allclose(land_spi, spi_point.values, equal_nan=True)


def test_calculate_spi_grid_clamps_extreme_cdf():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    lat = [0.0]
    lon = [0.0]

    params = xr.Dataset(
        {
            "shape": (("lat", "lon"), np.array([[2.0]])),
            "location": (("lat", "lon"), np.array([[0.0]])),
            "scale": (("lat", "lon"), np.array([[5.0]]))
        },
        coords={"lat": lat, "lon": lon}
    )

    # Extreme wet value saturating gamma CDF to 1.0
    wet_data = xr.DataArray(
        np.array([1.0, 2.0, 3.0, 4.0, 1e6]).reshape(5, 1, 1),
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": lat, "lon": lon}
    )
    wet_spi = calculate_spi_grid(wet_data, "gamma", params)["SPI"].values
    assert np.all(np.isfinite(wet_spi))

    # All-zero precipitation where prob_zero == 1.0
    zero_data = xr.DataArray(
        np.zeros((5, 1, 1)),
        dims=("date", "lat", "lon"),
        coords={"date": dates, "lat": lat, "lon": lon}
    )
    zero_spi = calculate_spi_grid(zero_data, "gamma", params)["SPI"].values
    assert np.all(np.isfinite(zero_spi))


def test_calculate_spi_point_no_mutation_and_edge_cases():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    series = pd.Series([np.nan, 0.0, 0.5, 5.0, 1e6], index=dates)
    original = series.copy()

    spi_gamma = calculate_spi(series, "gamma", (2.0, 0.0, 5.0))

    # Caller's input series must not be modified in place
    pd.testing.assert_series_equal(series, original)
    assert np.isnan(spi_gamma.iloc[0])
    assert np.all(np.isfinite(spi_gamma.iloc[1:].values))

    # Non-gamma upper tail saturation must also remain finite
    spi_p3 = calculate_spi(series, "pearson3", (1.0, 0.0, 2.0))
    assert np.isnan(spi_p3.iloc[0])
    assert np.all(np.isfinite(spi_p3.iloc[1:].values))

    # Empty series must not raise ZeroDivisionError
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    spi_empty = calculate_spi(empty, "gamma", (2.0, 0.0, 5.0))
    assert len(spi_empty) == 0
