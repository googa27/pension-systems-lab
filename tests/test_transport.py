from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from chile_demographic_pde.pde.fem import AgeTransportFEM
from chile_demographic_pde.pde.model import TwoSexDemographicModel
from chile_demographic_pde.pde.transport import (
    AgeGrid,
    constant_hazard_characteristics,
    finite_volume_step,
)

MONTH = 1.0 / 12.0


def gompertz(age: np.ndarray) -> np.ndarray:
    return 5e-5 * np.exp(0.1 * age)


def cumulative_gompertz(age: np.ndarray) -> np.ndarray:
    return gompertz(age) / 0.1


def test_step_matches_hand_computed_balance_and_boundary_outflow() -> None:
    grid = AgeGrid(0.0, 5.0, 1.0)
    density = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    new, report = finite_volume_step(density, grid, dt=1.0, mortality=0.1, inflow=7.0)
    survival = np.exp(-0.1)
    # People who enter or leave uniformly during the step are exposed for part of it.
    partial = (1.0 - survival) / 0.1
    np.testing.assert_allclose(new, [7.0 * partial, *(density[:-1] * survival)])
    assert report.births == 7.0
    assert report.outflow == pytest.approx(50.0 * partial)
    assert report.deaths == pytest.approx(
        100.0 * (1.0 - survival) + 50.0 * (1.0 - partial) + 7.0 * (1.0 - partial)
    )
    assert report.residual == pytest.approx(0.0, abs=1e-12)


def test_step_shorter_than_a_cell_reports_people_not_densities() -> None:
    grid = AgeGrid(0.0, 2.0, 0.5)
    density = np.array([4.0, 6.0, 8.0, 10.0])
    new, report = finite_volume_step(density, grid, dt=0.25, mortality=3.0, inflow=2.0)
    survived = density * np.exp(-0.75)
    partial = (1.0 - np.exp(-0.75)) / 0.75
    expected = 0.5 * survived + 0.5 * np.concatenate(([2.0 * partial], survived[:-1]))
    np.testing.assert_allclose(new, expected)
    assert report.initial_mass == pytest.approx(14.0)
    assert report.births == pytest.approx(0.5)
    assert report.outflow == pytest.approx(0.25 * 10.0 * partial)
    assert report.residual == pytest.approx(0.0, abs=1e-12)


@settings(deadline=None)
@given(
    density=arrays(float, 12, elements=st.floats(0.0, 1e6)),
    mortality=arrays(float, 12, elements=st.floats(0.0, 50.0)),
    inflow=st.floats(0.0, 1e6),
    courant=st.floats(0.01, 1.0),
)
def test_every_step_is_nonnegative_and_balanced(
    density: np.ndarray, mortality: np.ndarray, inflow: float, courant: float
) -> None:
    grid = AgeGrid(0.0, 3.0, 0.25)
    new, report = finite_volume_step(density, grid, courant * 0.25, mortality, inflow)
    assert np.all(new >= 0.0)
    assert min(report.deaths, report.outflow) >= 0.0
    assert abs(report.residual) <= 1e-12 * (report.initial_mass + report.births + 1.0)


def test_full_step_matches_the_constant_hazard_characteristics() -> None:
    grid = AgeGrid(0.0, 10.0, 0.5)
    density = 1.0 + grid.cell_centers / 10.0
    new, _ = finite_volume_step(density, grid, 0.5, mortality=0.03, inflow=1.25)
    exact = constant_hazard_characteristics(density, 0.5, 0.5, mortality=0.03, inflow=1.25)
    np.testing.assert_allclose(new, exact, rtol=1e-14)
    for dt in (-1.0, 0.25):
        with pytest.raises(ValueError):
            constant_hazard_characteristics(density, dt=dt, da=0.5, mortality=0.0)


def test_monthly_steps_carry_a_cohort_without_diffusion() -> None:
    grid = AgeGrid(0.0, 60.0, MONTH)
    state = np.zeros(grid.n_cells)
    state[240] = 1_000.0
    for _ in range(120):
        state, _ = finite_volume_step(state, grid, MONTH, mortality=0.0)
    assert np.flatnonzero(state).tolist() == [360]
    assert state[360] == 1_000.0


def test_age_varying_hazard_converges_with_second_order() -> None:
    errors = []
    for step in (0.5, 0.25, 0.125):
        grid = AgeGrid(0.0, 100.0, step)
        age = grid.cell_centers
        state = np.exp(-(((age - 60.0) / 8.0) ** 2))
        for _ in range(round(10.0 / step)):
            state, _ = finite_volume_step(state, grid, step, mortality=gompertz(age))
        start = age - 10.0
        exact = np.exp(-(((start - 60.0) / 8.0) ** 2)) * np.exp(
            cumulative_gompertz(start) - cumulative_gompertz(age)
        )
        errors.append(np.max(np.abs(state - exact)[age > 10.0]))
    assert errors[0] < 1e-4
    np.testing.assert_allclose(np.divide(errors[:-1], errors[1:]), 4.0, rtol=0.02)


def test_finite_element_solver_converges_to_the_shift() -> None:
    differences = []
    for step in (0.2, 0.1, 0.05):
        grid = AgeGrid(0.0, 10.0, step)
        fem = AgeTransportFEM(10.0, grid.n_cells + 1, artificial_diffusion=0.0)
        nodal = 1.0 + np.exp(-((fem.age - 4.0) ** 2))
        shifted = grid.cell_averages(fem.age, nodal)
        inflow = 1.0 + np.exp(-16.0)
        for _ in range(round(1.0 / step)):
            nodal = fem.step(nodal, 0.02 + 0.01 * fem.age, inflow=inflow, dt=step)
            shifted, _ = finite_volume_step(
                shifted, grid, step, mortality=0.02 + 0.01 * grid.cell_centers, inflow=inflow
            )
        difference = grid.cell_averages(fem.age, nodal) - shifted
        differences.append(np.sqrt(step * np.sum(difference**2)))
    assert differences[1] < 0.65 * differences[0]
    assert differences[2] < 0.65 * differences[1]


def test_cell_averages_keep_the_mass_of_an_unaligned_nodal_profile() -> None:
    nodes = np.linspace(0.0, 105.0, 81)
    values = np.where(nodes < 105.0, np.exp(-nodes / 30.0), 0.0)
    grid = AgeGrid(0.0, 105.0, MONTH)
    cells = grid.cell_averages(nodes, values)
    assert np.all(cells >= 0.0)
    assert grid.step * cells.sum() == pytest.approx(np.trapezoid(values, nodes), rel=1e-13)
    np.testing.assert_allclose(cells[0], np.interp(grid.cell_centers[0], nodes, values))
    with pytest.raises(ValueError, match="nodes"):
        grid.cell_averages(nodes[1:], values[1:])


def test_two_sex_model_balances_births_deaths_outflow_and_migration() -> None:
    grid = AgeGrid(0.0, 105.0, MONTH)
    age = grid.cell_centers
    initial = 100_000.0 * np.exp(-age / 60.0)

    def migration(ages: np.ndarray, _period: int) -> np.ndarray:
        return 500.0 * np.exp(-(((ages - 30.0) / 10.0) ** 2))

    result = TwoSexDemographicModel(grid).simulate(
        initial,
        initial,
        fertility_rate=lambda ages, _period: 0.12 * np.exp(-(((ages - 29.0) / 7.0) ** 2)),
        mortality_male=lambda ages, _period: 1.3 * gompertz(ages),
        mortality_female=lambda ages, _period: gompertz(ages),
        periods=120,
        migration_male=migration,
    )
    migrants = grid.step**2 * migration(age, 0).sum()
    change = np.diff(result.population_total)
    expected = result.predicted_births - result.predicted_deaths - result.outflow + migrants
    np.testing.assert_allclose(change, expected, atol=1e-6)
    assert np.all(result.states_male >= 0.0)
    assert result.outflow.min() > 0.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"density": [1.0, np.nan]},
        {"density": [1.0, -1.0]},
        {"density": [1.0]},
        {"mortality": -0.1},
        {"mortality": [0.1]},
        {"mortality": np.inf},
        {"dt": 0.0},
        {"dt": 1.5},
        {"dt": np.nan},
        {"inflow": -1.0},
        {"inflow": np.inf},
    ],
)
def test_step_rejects_invalid_input(overrides: dict[str, object]) -> None:
    arguments: dict[str, object] = {"density": [1.0, 2.0], "dt": 1.0, "mortality": 0.0}
    with pytest.raises(ValueError):
        finite_volume_step(grid=AgeGrid(0.0, 2.0, 1.0), **(arguments | overrides))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [(0.0, 1.0, 0.0), (0.0, 1.0, 0.3), (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (0.0, np.inf, 1.0)],
)
def test_age_grid_rejects_invalid_configuration(start: float, stop: float, step: float) -> None:
    with pytest.raises(ValueError):
        AgeGrid(start, stop, step)
