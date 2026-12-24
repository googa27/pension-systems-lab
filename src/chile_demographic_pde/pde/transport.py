"""Conservative age transport of cell-averaged densities along characteristics.

Ported from ``afp-operations`` (MIT). With ``dt`` equal to the age step the update is an
exact cell shift: it adds no numerical diffusion and keeps the density nonnegative.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class AgeGrid:
    """Uniform age cells on ``[start, stop]``."""

    start: float
    stop: float
    step: float

    def __post_init__(self) -> None:
        if not np.all(np.isfinite([self.start, self.stop, self.step])):
            raise ValueError("age grid values must be finite")
        if self.start < 0.0:
            raise ValueError("age grid start cannot be negative")
        if self.step <= 0.0 or self.stop <= self.start:
            raise ValueError("age grid requires stop > start and step > 0")
        cells = (self.stop - self.start) / self.step
        if abs(cells - round(cells)) > 1e-10:
            raise ValueError("age range must be an integer number of cells")

    @property
    def n_cells(self) -> int:
        return round((self.stop - self.start) / self.step)

    @property
    def edges(self) -> FloatArray:
        return np.linspace(self.start, self.stop, self.n_cells + 1, dtype=float)

    @property
    def cell_centers(self) -> FloatArray:
        edges = self.edges
        return np.asarray(0.5 * (edges[:-1] + edges[1:]), dtype=float)

    def cell_averages(self, nodes: ArrayLike, values: ArrayLike) -> FloatArray:
        """Exact cell averages of the piecewise-linear function through ``values``."""
        ages = np.asarray(nodes, dtype=float)
        if ages[0] != self.start or ages[-1] != self.stop:
            raise ValueError("nodes must start and end with the age grid")
        # The function is linear between the merged knots, so the trapezoid rule is exact.
        knots = np.union1d(self.edges, ages)
        at_knots = np.interp(knots, ages, np.asarray(values, dtype=float))
        integrals = 0.5 * np.diff(knots) * (at_knots[:-1] + at_knots[1:])
        first_knots = np.searchsorted(knots, self.edges[:-1])
        return np.asarray(np.add.reduceat(integrals, first_knots) / self.step, dtype=float)


@dataclass(frozen=True, slots=True)
class MassBalanceReport:
    """People counts of one step; ``residual`` is zero up to round-off."""

    initial_mass: float
    final_mass: float
    births: float
    deaths: float
    outflow: float
    residual: float


def _partial_step_survival(mortality: float, dt: float) -> float:
    """Mean survival over the step of people who cross an age boundary uniformly during it.

    It holds for newborns, who are exposed from entry, and for people reaching the maximum
    age, who are exposed until they leave.
    """
    exposure = mortality * dt
    return float(-np.expm1(-exposure) / exposure) if exposure > 0.0 else 1.0


def finite_volume_step(
    density: ArrayLike,
    grid: AgeGrid,
    dt: float,
    mortality: ArrayLike,
    inflow: float = 0.0,
) -> tuple[FloatArray, MassBalanceReport]:
    """Advance ``n_t + n_a = -mu n`` by one conservative upwind step.

    ``density`` holds people per year of age in each cell and ``inflow`` is births per
    year. A person who stays in a cell survives with ``exp(-mu dt)``. A person who moves up
    one cell spends half the step in each cell on average and survives with the mean of
    the two hazards, which is second order for an age-varying hazard. For ``dt < grid.step``
    upwinding adds the numerical age diffusion ``(grid.step - dt) / 2``; ``dt == grid.step``
    is the exact shift.
    """
    old = np.asarray(density, dtype=float)
    if old.shape != (grid.n_cells,) or not np.all(np.isfinite(old)) or np.any(old < 0.0):
        raise ValueError(f"density must be finite and nonnegative with shape ({grid.n_cells},)")
    mu = np.asarray(mortality, dtype=float)
    if mu.shape not in {(), old.shape} or not np.all(np.isfinite(mu)) or np.any(mu < 0.0):
        raise ValueError("mortality must be a finite, nonnegative scalar or cell array")
    mu = np.broadcast_to(mu, old.shape)
    if not np.isfinite(dt) or not 0.0 < dt <= grid.step:
        raise ValueError("dt must be finite and in (0, grid.step]")
    if not np.isfinite(inflow) or inflow < 0.0:
        raise ValueError("inflow must be finite and nonnegative")

    moving = dt / grid.step * old
    staying = old - moving
    stay_exposure = mu * dt
    move_exposure = 0.5 * dt * (mu[:-1] + mu[1:])
    births = dt * inflow
    entrants = births * _partial_step_survival(float(mu[0]), dt)
    leavers = grid.step * float(moving[-1])
    outflow = leavers * _partial_step_survival(float(mu[-1]), dt)

    new = staying * np.exp(-stay_exposure)
    new[1:] += moving[:-1] * np.exp(-move_exposure)
    new[0] += entrants / grid.step
    deaths = (
        grid.step * float(np.sum(staying * -np.expm1(-stay_exposure)))
        + grid.step * float(np.sum(moving[:-1] * -np.expm1(-move_exposure)))
        + (births - entrants)
        + (leavers - outflow)
    )
    initial = grid.step * float(np.sum(old))
    final = grid.step * float(np.sum(new))
    residual = final - initial - births + deaths + outflow
    return new, MassBalanceReport(initial, final, births, deaths, outflow, residual)


def constant_hazard_characteristics(
    density: ArrayLike,
    dt: float,
    da: float,
    mortality: float,
    inflow: float = 0.0,
) -> FloatArray:
    """Closed-form solution after one exact cell shift under a constant hazard."""
    old = np.asarray(density, dtype=float)
    if old.ndim != 1 or not np.all(np.isfinite(old)) or np.any(old < 0.0):
        raise ValueError("density must be a finite nonnegative vector")
    if (
        not np.all(np.isfinite([dt, da, mortality, inflow]))
        or min(dt, da) <= 0.0
        or min(mortality, inflow) < 0.0
    ):
        raise ValueError("dt, da, mortality, and inflow must be valid finite values")
    if abs(dt / da - 1.0) > 1e-12:
        raise ValueError("the closed form requires dt == da")
    entrants = inflow * _partial_step_survival(mortality, dt)
    return np.concatenate(([entrants], old[:-1] * np.exp(-mortality * dt)))
