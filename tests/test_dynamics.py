import numpy as np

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
    fit = FittedPoissonTrend(np.exp(values), values, np.exp(values), 30.0, innovation_scale=0.05)
    horizon = 12
    forecast = fit.forecast(horizon)
    # Independent value: each unit shock enters the level through two cumulative sums.
    loadings = np.cumsum(np.cumsum(np.eye(horizon), axis=0), axis=0)
    expected = 0.05 * np.sqrt(np.sum(loadings**2, axis=1))
    half_width = (np.log(forecast.upper) - np.log(forecast.lower)) / 2.0
    np.testing.assert_allclose(half_width / 1.959963984540054, expected, rtol=1e-12)
