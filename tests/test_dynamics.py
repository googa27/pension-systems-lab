import numpy as np
import pytest

from chile_demographic_pde.dynamics.penalized_trend import (
    FittedPoissonTrend,
    PenalizedPoissonTrend,
)


def test_penalized_trend_fits_and_forecasts_positive_counts() -> None:
    y = np.array([100, 105, 103, 108, 111, 109, 115, 118], dtype=float)
    fit = PenalizedPoissonTrend(penalty=20.0).fit(y)
    assert fit.fitted.shape == y.shape
    assert np.all(fit.fitted > 0.0)
    forecast = fit.forecast(4)
    assert forecast.mean.shape == (4,)
    assert np.all(forecast.lower > 0.0)
    assert np.all(forecast.upper > forecast.lower)


def test_forecast_interval_matches_accumulated_second_difference_innovations() -> None:
    values = np.log(np.full(4, 100.0))
    fit = FittedPoissonTrend(
        np.exp(values),
        values,
        np.exp(values),
        30.0,
        innovation_scale=0.05,
        endpoint_covariance=np.zeros((2, 2)),
    )
    horizon = 12
    forecast = fit.forecast(horizon)
    # Independent value: each unit shock enters the level through two cumulative sums.
    loadings = np.cumsum(np.cumsum(np.eye(horizon), axis=0), axis=0)
    expected = 0.05 * np.sqrt(np.sum(loadings**2, axis=1))
    half_width = (np.log(forecast.upper) - np.log(forecast.lower)) / 2.0
    np.testing.assert_allclose(half_width / 1.959963984540054, expected, rtol=1e-12)


@pytest.mark.parametrize("innovation_scale", [0.003, 0.03])
def test_forecast_intervals_cover_simulated_trends(innovation_scale: float) -> None:
    rng = np.random.default_rng(20261224)
    observed, horizon, replications = 24, 12, 300
    inside = np.empty((replications, horizon), dtype=bool)
    half_width = np.empty_like(inside, dtype=float)
    error = np.empty_like(half_width)
    scales = np.empty(replications)
    for index in range(replications):
        innovations = rng.normal(0.0, innovation_scale, observed + horizon)
        log_mean = np.log(12_000.0) + np.cumsum(np.cumsum(innovations))
        fit = PenalizedPoissonTrend(30.0).fit(rng.poisson(np.exp(log_mean[:observed])))
        forecast = fit.forecast(horizon)
        future = np.exp(log_mean[observed:])
        inside[index] = (forecast.lower <= future) & (future <= forecast.upper)
        half_width[index] = np.log(forecast.upper / forecast.mean)
        error[index] = log_mean[observed:] - np.log(forecast.mean)
        scales[index] = fit.innovation_scale
    coverage = inside.mean(axis=0)[[0, 5, 11]]
    assert np.all((coverage > 0.85) & (coverage < 0.985)), coverage
    # The interval is as wide as the simulated forecast errors, not many times wider.
    width_ratio = np.median(half_width, axis=0) / (1.96 * np.sqrt(np.mean(error**2, axis=0)))
    assert np.all((width_ratio > 0.7) & (width_ratio < 1.3)), width_ratio
    assert np.sqrt(np.mean(scales**2)) == pytest.approx(innovation_scale, rel=0.35)


def test_observation_noise_is_not_counted_as_trend_innovation() -> None:
    counts = np.random.default_rng(3).poisson(12_000, 60)
    forecast = PenalizedPoissonTrend(30.0).fit(counts).forecast(12)
    # Extrapolating two nearly unsmoothed points: Var = ((1 + h)^2 + h^2) / 12000.
    expected = np.sqrt((13.0**2 + 12.0**2) / 12_000.0)
    half_width = np.log(forecast.upper[-1] / forecast.mean[-1]) / 1.959963984540054
    assert half_width == pytest.approx(expected, rel=0.1)
