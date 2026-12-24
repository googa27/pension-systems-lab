"""Two-sex McKendrick--von Foerster model solved by exact shifts along characteristics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from chile_demographic_pde.pde.transport import AgeGrid, finite_volume_step

FloatArray = NDArray[np.float64]
AgeFunction = Callable[[FloatArray], FloatArray]
RateFunction = Callable[[FloatArray, int], FloatArray]


@dataclass(frozen=True, slots=True, eq=False)
class SimulationResult:
    """Cell-averaged densities on ``grid`` and the people counts of every step.

    Without migration, the change in ``population_total`` is births minus deaths minus
    ``outflow``, the people who pass the maximum age.
    """

    __hash__ = None  # type: ignore[assignment]

    grid: AgeGrid
    states_male: FloatArray
    states_female: FloatArray
    predicted_births: FloatArray
    predicted_deaths_male: FloatArray
    predicted_deaths_female: FloatArray
    outflow: FloatArray

    @property
    def predicted_deaths(self) -> FloatArray:
        return self.predicted_deaths_male + self.predicted_deaths_female

    @property
    def population_total(self) -> FloatArray:
        total = self.grid.step * np.sum(self.states_male + self.states_female, axis=1)
        return np.asarray(total, dtype=float)


class TwoSexDemographicModel:
    """Propagate male and female age densities with an endogenous birth boundary.

    Each period lasts ``grid.step`` years, so that transport is an exact cell shift.
    """

    def __init__(self, grid: AgeGrid, sex_ratio_male: float = 0.5053) -> None:
        if not 0.0 < sex_ratio_male < 1.0:
            raise ValueError("sex_ratio_male must be in (0, 1)")
        self.grid = grid
        self.sex_ratio_male = sex_ratio_male

    def simulate(
        self,
        initial_male: ArrayLike,
        initial_female: ArrayLike,
        fertility_rate: RateFunction,
        mortality_male: RateFunction,
        mortality_female: RateFunction,
        periods: int,
        migration_male: RateFunction | None = None,
        migration_female: RateFunction | None = None,
    ) -> SimulationResult:
        """Simulate from cell-averaged initial densities.

        Migration is net people per year of age and per year. Half of it is added before
        and half after each shift.
        """
        grid = self.grid
        age = grid.cell_centers
        if np.shape(initial_male) != age.shape or np.shape(initial_female) != age.shape:
            raise ValueError("Initial states must match the age grid")
        states = np.empty((2, periods + 1, grid.n_cells), dtype=float)
        states[:, 0] = initial_male, initial_female
        births = np.empty(periods, dtype=float)
        deaths = np.empty((2, periods), dtype=float)
        outflow = np.zeros(periods, dtype=float)
        sex_shares = (self.sex_ratio_male, 1.0 - self.sex_ratio_male)
        mortality_rates = (mortality_male, mortality_female)
        migration_rates = (migration_male, migration_female)

        for period in range(periods):
            fertility = np.maximum(fertility_rate(age, period), 0.0)
            births[period] = grid.step**2 * float(np.sum(fertility * states[1, period]))
            for sex in (0, 1):
                migration = migration_rates[sex]
                half_migration = (
                    0.0 if migration is None else 0.5 * grid.step * migration(age, period)
                )
                state, report = finite_volume_step(
                    states[sex, period] + half_migration,
                    grid,
                    dt=grid.step,
                    mortality=np.maximum(mortality_rates[sex](age, period), 0.0),
                    inflow=sex_shares[sex] * births[period] / grid.step,
                )
                states[sex, period + 1] = state + half_migration
                deaths[sex, period] = report.deaths
                outflow[period] += report.outflow

        return SimulationResult(
            grid=grid,
            states_male=states[0],
            states_female=states[1],
            predicted_births=births,
            predicted_deaths_male=deaths[0],
            predicted_deaths_female=deaths[1],
            outflow=outflow,
        )

    def simulate_separable(
        self,
        initial_male: ArrayLike,
        initial_female: ArrayLike,
        fertility: AgeFunction,
        mortality_male: AgeFunction,
        mortality_female: AgeFunction,
        fertility_scale: FloatArray,
        mortality_scale: FloatArray,
    ) -> SimulationResult:
        """Simulate age schedules times one fertility and one mortality scale per period."""

        def scaled(schedule: AgeFunction, scale: FloatArray) -> RateFunction:
            rate = schedule(self.grid.cell_centers)
            return lambda _age, period: np.asarray(rate * scale[period], dtype=float)

        return self.simulate(
            initial_male,
            initial_female,
            scaled(fertility, fertility_scale),
            scaled(mortality_male, mortality_scale),
            scaled(mortality_female, mortality_scale),
            periods=fertility_scale.size,
        )
