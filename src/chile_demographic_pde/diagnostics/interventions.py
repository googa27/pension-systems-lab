"""Counterfactual interventions propagated through the structural PDE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from chile_demographic_pde.calibration.pde_constrained import PDEConstrainedCalibration
from chile_demographic_pde.pde.model import (
    AgeFunction,
    SimulationResult,
    TwoSexDemographicModel,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class ScenarioResult:
    __hash__ = None  # type: ignore[assignment]

    simulation: SimulationResult
    age: FloatArray
    population_total: FloatArray
    annual_births: FloatArray
    annual_deaths: FloatArray


def fertility_boost(lower: float, upper: float, multiplier: float) -> AgeFunction:
    if lower < 0.0 or upper <= lower or multiplier <= 0.0:
        raise ValueError("Invalid fertility intervention")

    def intervention(age: FloatArray) -> FloatArray:
        return np.where((age >= lower) & (age < upper), multiplier, 1.0)

    return intervention


def mortality_reduction(lower: float, upper: float, multiplier: float) -> AgeFunction:
    if lower < 0.0 or upper <= lower or not 0.0 < multiplier <= 1.0:
        raise ValueError("Invalid mortality intervention")

    def intervention(age: FloatArray) -> FloatArray:
        return np.where((age >= lower) & (age < upper), multiplier, 1.0)

    return intervention


def _annual_aggregate(values: FloatArray, periods_per_year: int) -> FloatArray:
    complete_years = values.size // periods_per_year
    if complete_years == 0:
        return np.asarray([values.sum()], dtype=float)
    main = values[: complete_years * periods_per_year].reshape(complete_years, periods_per_year)
    result = list(np.sum(main, axis=1))
    remainder = values[complete_years * periods_per_year :]
    if remainder.size:
        result.append(float(np.sum(remainder)))
    return np.asarray(result, dtype=float)


def simulate_scenario(
    calibration: PDEConstrainedCalibration,
    *,
    years: float = 10.0,
    fertility_multiplier: AgeFunction | None = None,
    mortality_multiplier: AgeFunction | None = None,
) -> ScenarioResult:
    """Hold the fitted period effects of an average month and apply an intervention.

    These are conditional scenarios, not unconditional population projections:
    age-specific migration remains zero and the future rate multipliers are held at
    their mean over the last year of periods, so the season of the last month is not
    projected, unless a counterfactual multiplier is supplied.
    """

    if years <= 0.0:
        raise ValueError("years must be positive")
    reference = calibration.reference
    grid = calibration.simulation.grid
    periods_per_year = round(1.0 / grid.step)
    if calibration.fertility_scale.size < periods_per_year:
        raise ValueError("scenarios need a calibrated year to average the season")
    periods = max(round(years * periods_per_year), 1)

    def with_effect(rate: AgeFunction, effect: AgeFunction | None) -> AgeFunction:
        return rate if effect is None else lambda age: rate(age) * effect(age)

    simulation = TwoSexDemographicModel(grid, calibration.config.sex_ratio_male).simulate_separable(
        calibration.simulation.states_male[-1],
        calibration.simulation.states_female[-1],
        with_effect(reference.fertility.rate, fertility_multiplier),
        with_effect(reference.mortality_male.rate, mortality_multiplier),
        with_effect(reference.mortality_female.rate, mortality_multiplier),
        np.full(periods, np.mean(calibration.fertility_scale[-periods_per_year:])),
        np.full(periods, np.mean(calibration.mortality_scale[-periods_per_year:])),
    )
    return ScenarioResult(
        simulation=simulation,
        age=grid.cell_centers,
        population_total=simulation.population_total,
        annual_births=_annual_aggregate(simulation.predicted_births, periods_per_year),
        annual_deaths=_annual_aggregate(simulation.predicted_deaths, periods_per_year),
    )
