"""Reference end-to-end calibration and PDE simulation pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from chile_demographic_pde.config import ModelConfig
from chile_demographic_pde.data.age_groups import (
    aggregate_deaths_to_population_bins,
    censo_age_bins,
    fertility_age_bins,
)
from chile_demographic_pde.data.loaders import ProjectData
from chile_demographic_pde.data.reconstruction import (
    GridSensitivityComparison,
    ReconstructionResult,
    compare_reconstruction_grids,
    reconstruct_grouped_density,
)
from chile_demographic_pde.dynamics.penalized_trend import FittedPoissonTrend, PenalizedPoissonTrend
from chile_demographic_pde.pde.model import SimulationResult, TwoSexDemographicModel
from chile_demographic_pde.pde.transport import AgeGrid
from chile_demographic_pde.rates.poisson_spline import (
    BinnedPoissonSplineRate,
    FittedBinnedPoissonSplineRate,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceModelResult:
    """Fitted schedules; the initial densities are values at the nodes ``age``."""

    __hash__ = None  # type: ignore[assignment]

    age: FloatArray
    initial_male: FloatArray
    initial_female: FloatArray
    censo_reconstruction_male: ReconstructionResult
    censo_reconstruction_female: ReconstructionResult
    censo_grid_comparison_male: GridSensitivityComparison
    censo_grid_comparison_female: GridSensitivityComparison
    fertility: FittedBinnedPoissonSplineRate
    mortality_male: FittedBinnedPoissonSplineRate
    mortality_female: FittedBinnedPoissonSplineRate
    birth_trend: FittedPoissonTrend
    death_trend: FittedPoissonTrend
    simulation: SimulationResult
    fertility_scale: FloatArray
    mortality_scale: FloatArray

    @property
    def states_male(self) -> FloatArray:
        return self.simulation.states_male

    @property
    def states_female(self) -> FloatArray:
        return self.simulation.states_female

    @property
    def predicted_births(self) -> FloatArray:
        return self.simulation.predicted_births

    @property
    def predicted_deaths(self) -> FloatArray:
        return self.simulation.predicted_deaths


def _scale_from_profile_month(
    trend: FittedPoissonTrend, monthly: pd.DataFrame, age_profile: pd.DataFrame
) -> FloatArray:
    """Monthly multipliers relative to the month in which the age profile was observed."""
    profile_periods = age_profile["period"].unique()
    in_profile_month = monthly["period"].isin(profile_periods).to_numpy()
    if profile_periods.size != 1 or np.count_nonzero(in_profile_month) != 1:
        raise ValueError(
            "The age profile needs one period that occurs once in the monthly series; "
            f"got {sorted(profile_periods)}"
        )
    return np.asarray(trend.fitted / trend.fitted[in_profile_month], dtype=float)


def fit_reference_model(
    data: ProjectData, config: ModelConfig | None = None
) -> ReferenceModelResult:
    """Fit age schedules, dynamic multipliers, and the coupled age-transport PDE.

    The available official age profile is April 2026 while monthly totals span
    January 2025--April 2026.  The identifiable reference specification is
    therefore separable: each age schedule is fixed up to a smooth monthly
    multiplicative factor.  This limitation is explicit rather than hidden.
    """

    cfg = ModelConfig() if config is None else config
    age = np.linspace(0.0, cfg.maximum_age, cfg.age_nodes)
    population_bins = censo_age_bins(data.population_age)
    censo_reconstruction_male = reconstruct_grouped_density(
        age,
        population_bins,
        data.population_age["population_male"].to_numpy(dtype=float),
        open_bin_end=cfg.maximum_age,
    )
    censo_reconstruction_female = reconstruct_grouped_density(
        age,
        population_bins,
        data.population_age["population_female"].to_numpy(dtype=float),
        open_bin_end=cfg.maximum_age,
    )
    initial_male = np.asarray(censo_reconstruction_male.density.values, dtype=float)
    initial_female = np.asarray(censo_reconstruction_female.density.values, dtype=float)
    censo_grid_comparison_male = compare_reconstruction_grids(
        age,
        population_bins,
        data.population_age["population_male"].to_numpy(dtype=float),
        open_bin_end=cfg.maximum_age,
        coarse_result=censo_reconstruction_male,
    )
    censo_grid_comparison_female = compare_reconstruction_grids(
        age,
        population_bins,
        data.population_age["population_female"].to_numpy(dtype=float),
        open_bin_end=cfg.maximum_age,
        coarse_result=censo_reconstruction_female,
    )

    fertility_bins, births_selected = fertility_age_bins(data.births_age)
    female_exposure_by_group = data.population_age.set_index("age_group")["population_female"]
    fertility_exposure_month = np.asarray(
        [female_exposure_by_group.loc[str(label)] / 12.0 for label in births_selected["age_group"]],
        dtype=float,
    )
    fertility_fit = BinnedPoissonSplineRate(
        df=cfg.fertility_spline_df,
        penalty=cfg.spline_penalty,
    ).fit(
        fertility_bins,
        births_selected["births_total"].to_numpy(dtype=float),
        fertility_exposure_month,
        exposure_nodes=age,
        exposure_density=initial_female,
        exposure_period_years=cfg.time_step_years,
        open_bin_end=cfg.maximum_age,
    )

    deaths_male = aggregate_deaths_to_population_bins(
        data.deaths_age, population_bins, "deaths_male", cfg.maximum_age
    )
    deaths_female = aggregate_deaths_to_population_bins(
        data.deaths_age, population_bins, "deaths_female", cfg.maximum_age
    )
    mortality_male_fit = BinnedPoissonSplineRate(
        df=cfg.mortality_spline_df,
        penalty=cfg.spline_penalty,
        monotone_from=cfg.mortality_monotone_from,
    ).fit(
        population_bins,
        deaths_male,
        data.population_age["population_male"].to_numpy(dtype=float) / 12.0,
        exposure_nodes=age,
        exposure_density=initial_male,
        exposure_period_years=cfg.time_step_years,
        open_bin_end=cfg.maximum_age,
    )
    mortality_female_fit = BinnedPoissonSplineRate(
        df=cfg.mortality_spline_df,
        penalty=cfg.spline_penalty,
        monotone_from=cfg.mortality_monotone_from,
    ).fit(
        population_bins,
        deaths_female,
        data.population_age["population_female"].to_numpy(dtype=float) / 12.0,
        exposure_nodes=age,
        exposure_density=initial_female,
        exposure_period_years=cfg.time_step_years,
        open_bin_end=cfg.maximum_age,
    )

    birth_trend = PenalizedPoissonTrend(cfg.dynamic_penalty).fit(
        data.monthly["births_total"].to_numpy(dtype=float)
    )
    death_trend = PenalizedPoissonTrend(cfg.dynamic_penalty).fit(
        data.monthly["deaths_total"].to_numpy(dtype=float)
    )
    fertility_scale = _scale_from_profile_month(birth_trend, data.monthly, data.births_age)
    mortality_scale = _scale_from_profile_month(death_trend, data.monthly, data.deaths_age)
    grid = AgeGrid(0.0, cfg.maximum_age, cfg.time_step_years)
    simulation = TwoSexDemographicModel(grid, cfg.sex_ratio_male).simulate_separable(
        grid.cell_averages(age, initial_male),
        grid.cell_averages(age, initial_female),
        fertility_fit.rate,
        mortality_male_fit.rate,
        mortality_female_fit.rate,
        fertility_scale,
        mortality_scale,
    )
    return ReferenceModelResult(
        age=age,
        initial_male=initial_male,
        initial_female=initial_female,
        censo_reconstruction_male=censo_reconstruction_male,
        censo_reconstruction_female=censo_reconstruction_female,
        censo_grid_comparison_male=censo_grid_comparison_male,
        censo_grid_comparison_female=censo_grid_comparison_female,
        fertility=fertility_fit,
        mortality_male=mortality_male_fit,
        mortality_female=mortality_female_fit,
        birth_trend=birth_trend,
        death_trend=death_trend,
        simulation=simulation,
        fertility_scale=fertility_scale,
        mortality_scale=mortality_scale,
    )
