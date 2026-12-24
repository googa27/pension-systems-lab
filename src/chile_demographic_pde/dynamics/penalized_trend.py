"""Smooth dynamic Poisson trends and extrapolative forecasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.stats import norm
from statsmodels.tsa.statespace.structural import UnobservedComponents

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class TrendForecast:
    __hash__ = None  # type: ignore[assignment]

    mean: FloatArray
    lower: FloatArray
    upper: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class FittedPoissonTrend:
    __hash__ = None  # type: ignore[assignment]

    observed: FloatArray
    log_fitted: FloatArray
    fitted: FloatArray
    penalty: float
    innovation_scale: float
    endpoint_covariance: FloatArray

    def forecast(self, horizon: int, confidence: float = 0.95) -> TrendForecast:
        """Extrapolate the last fitted slope, with an interval for the latent mean count.

        The interval covers the error of the last two fitted log means and future slope
        innovations. It leaves out the noise of future counts and the uncertainty of the
        estimated variances.
        """
        if horizon < 1:
            raise ValueError("horizon must be positive")
        slope = self.log_fitted[-1] - self.log_fitted[-2] if self.log_fitted.size > 1 else 0.0
        steps = np.arange(1, horizon + 1, dtype=float)
        log_mean = self.log_fitted[-1] + slope * steps
        z_score = float(norm.ppf(0.5 + confidence / 2.0))
        # Second-difference innovations accumulate to var_h = sigma^2 * sum(j^2, j=1..h).
        innovation_variance = (
            self.innovation_scale**2 * steps * (steps + 1.0) * (2.0 * steps + 1.0) / 6.0
        )
        # The extrapolated level is (1 + h) * z[-1] - h * z[-2].
        loadings = np.column_stack((-steps, 1.0 + steps))
        endpoint_variance = np.sum((loadings @ self.endpoint_covariance) * loadings, axis=1)
        standard_error = np.sqrt(innovation_variance + endpoint_variance)
        return TrendForecast(
            mean=np.exp(log_mean),
            lower=np.exp(log_mean - z_score * standard_error),
            upper=np.exp(log_mean + z_score * standard_error),
        )


def _noise_variances(log_observations: FloatArray) -> tuple[float, float]:
    """Observation and slope-innovation variances of a smooth local-linear trend.

    Maximum likelihood separates the two: raw second differences carry six times the
    observation variance. Percent units keep the optimizer well scaled.
    """
    model = UnobservedComponents(100.0 * log_observations, level="smooth trend")
    observation, innovation = model.fit(disp=False).params / 100.0**2
    return float(observation), float(innovation)


class PenalizedPoissonTrend:
    """Poisson trend with a second-difference penalty on latent log means."""

    def __init__(self, penalty: float = 30.0) -> None:
        if penalty < 0.0:
            raise ValueError("penalty must be nonnegative")
        self.penalty = penalty

    def fit(self, observations: ArrayLike, offset: ArrayLike | None = None) -> FittedPoissonTrend:
        y = np.asarray(observations, dtype=float)
        if y.ndim != 1 or y.size < 3 or np.any(y < 0.0):
            raise ValueError(
                "observations must be a nonnegative vector with at least three entries"
            )
        exposure = np.ones_like(y) if offset is None else np.asarray(offset, dtype=float)
        if exposure.shape != y.shape or np.any(exposure <= 0.0):
            raise ValueError("offset must be strictly positive and match observations")
        initial = np.log((y + 0.5) / exposure)
        d2 = np.diff(np.eye(y.size), n=2, axis=0)

        def objective(z: FloatArray) -> tuple[float, FloatArray]:
            mean = exposure * np.exp(np.clip(z, -30.0, 30.0))
            difference = d2 @ z
            value = float(
                np.sum(mean - y * (np.log(exposure) + z))
                + 0.5 * self.penalty * np.sum(difference**2)
            )
            gradient = mean - y + self.penalty * (d2.T @ difference)
            return value, gradient

        result = minimize(
            lambda z: objective(z)[0],
            initial,
            jac=lambda z: objective(z)[1],
            method="L-BFGS-B",
            options={"maxiter": 2_000, "ftol": 1e-12, "gtol": 1e-8},
        )
        log_rate = np.asarray(result.x, dtype=float)
        fitted = exposure * np.exp(log_rate)
        observation_variance, innovation_variance = _noise_variances(initial)
        # Error of the penalized fit: (H^-1)(score noise - penalty * D'D z), H the Hessian.
        curvature = d2.T @ d2
        inverse_hessian = np.linalg.inv(np.diag(fitted) + self.penalty * curvature)
        score_variance = np.maximum(fitted, observation_variance * fitted**2)
        error_variance = np.diag(score_variance) + self.penalty**2 * innovation_variance * curvature
        covariance = inverse_hessian @ error_variance @ inverse_hessian
        return FittedPoissonTrend(
            observed=y,
            log_fitted=log_rate,
            fitted=fitted,
            penalty=self.penalty,
            innovation_scale=float(np.sqrt(innovation_variance)),
            endpoint_covariance=covariance[-2:, -2:],
        )
