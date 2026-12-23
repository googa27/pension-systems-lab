from dataclasses import replace
from pathlib import Path

import numpy as np

from chile_demographic_pde.calibration.pde_constrained import PDEConstrainedCalibrator
from chile_demographic_pde.config import ModelConfig
from chile_demographic_pde.data.loaders import load_project_data
from chile_demographic_pde.diagnostics.interventions import (
    fertility_boost,
    mortality_reduction,
    simulate_scenario,
)


def test_structural_interventions_move_the_expected_flows() -> None:
    data = load_project_data(Path("data/processed"))
    calibrated = PDEConstrainedCalibrator(ModelConfig(age_nodes=81), max_iterations=2).fit(data)
    baseline = simulate_scenario(calibrated, years=1.0)
    more_births = simulate_scenario(
        calibrated,
        years=1.0,
        fertility_multiplier=fertility_boost(25.0, 35.0, 1.10),
    )
    fewer_old_age_deaths = simulate_scenario(
        calibrated,
        years=1.0,
        mortality_multiplier=mortality_reduction(65.0, 105.0, 0.90),
    )
    assert (
        more_births.simulation.predicted_births.sum() > baseline.simulation.predicted_births.sum()
    )
    assert (
        fewer_old_age_deaths.simulation.predicted_deaths.sum()
        < baseline.simulation.predicted_deaths.sum()
    )


def test_scenario_keeps_the_calibrated_sex_ratio_and_diffusion() -> None:
    data = load_project_data(Path("data/processed"))
    config = ModelConfig(age_nodes=81, sex_ratio_male=0.46, artificial_diffusion=0.2)
    calibrated = PDEConstrainedCalibrator(config, max_iterations=1).fit(data)
    result = simulate_scenario(calibrated, years=1.0).simulation
    # The age-0 density is the birth inflow, so its male share is the sex ratio at birth.
    male, female = result.states_male[-1, 0], result.states_female[-1, 0]
    np.testing.assert_allclose(male / (male + female), 0.46, rtol=1e-12)

    less_diffusive = replace(
        calibrated, config=config.model_copy(update={"artificial_diffusion": 0.015})
    )
    other = simulate_scenario(less_diffusive, years=1.0).simulation
    assert not np.allclose(result.states_male[-1], other.states_male[-1], rtol=1e-6)
