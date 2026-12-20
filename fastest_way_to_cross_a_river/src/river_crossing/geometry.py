"""Geometry, physical conventions, reference parameters, and nondimensionalization."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray

# Provisional reference parameters (representative of Pyrimont, for Phase 1 development)
DEFAULT_RIVER_WIDTH: float = 80.0          # L [m]
DEFAULT_BOAT_SPEED: float = 1.5            # V [m/s]
DEFAULT_MEAN_CURRENT: float = 1.0          # U [m/s]
DEFAULT_RIVER_DEPTH: float = 4.0           # H [m]
DEFAULT_KINEMATIC_VISCOSITY: float = 1e-6  # nu [m^2/s]

# Default numerical tolerances (Phase 1 Section 3.3, tightened for high-precision cross-checks)
QUAD_ATOL: float = 1e-11
QUAD_RTOL: float = 1e-11
ROOT_TOL: float = 1e-12
ODE_RTOL: float = 1e-10
ODE_ATOL: float = 1e-12
ENDPOINT_TOL_DIMLESS: float = 1e-7
OPTIMALITY_GAP_TOL: float = 1e-7
DEFAULT_TRAJECTORY_SAMPLES: int = 501


@dataclass(frozen=True)
class RiverParameters:
    """Physical scales for a river-crossing problem in SI units."""

    river_width: float = DEFAULT_RIVER_WIDTH
    boat_speed: float = DEFAULT_BOAT_SPEED
    mean_current: float = DEFAULT_MEAN_CURRENT
    river_depth: float = DEFAULT_RIVER_DEPTH
    kinematic_viscosity: float = DEFAULT_KINEMATIC_VISCOSITY

    def __post_init__(self) -> None:
        if self.river_width <= 0.0 or not math.isfinite(self.river_width):
            raise ValueError(f"river_width must be positive and finite, got {self.river_width}.")
        if self.boat_speed <= 0.0 or not math.isfinite(self.boat_speed):
            raise ValueError(f"boat_speed must be positive and finite, got {self.boat_speed}.")
        if self.river_depth <= 0.0 or not math.isfinite(self.river_depth):
            raise ValueError(f"river_depth must be positive and finite, got {self.river_depth}.")
        if self.kinematic_viscosity <= 0.0 or not math.isfinite(self.kinematic_viscosity):
            raise ValueError(
                f"kinematic_viscosity must be positive and finite, got {self.kinematic_viscosity}."
            )

    @property
    def reference_time(self) -> float:
        """Still-water perpendicular crossing time T_0 = L / V [s]."""
        return self.river_width / self.boat_speed

    @property
    def beta(self) -> float:
        """Dimensionless current-to-propulsion ratio U / V."""
        return self.mean_current / self.boat_speed


@dataclass(frozen=True)
class Nondimensionalizer:
    """Bidirectional conversion between physical SI units and dimensionless variables.

    Dimensionless definitions:
        X = x / L,  Y = y / L,  tau = V * t / L = t / T_0,
        w(X, Y) = u(L * X, L * Y) / V,
        J_w(X, Y) = (L / V) * J_u(L * X, L * Y).
    """

    river_width: float
    boat_speed: float

    def __post_init__(self) -> None:
        if self.river_width <= 0.0 or not math.isfinite(self.river_width):
            raise ValueError(f"river_width must be positive and finite, got {self.river_width}.")
        if self.boat_speed <= 0.0 or not math.isfinite(self.boat_speed):
            raise ValueError(f"boat_speed must be positive and finite, got {self.boat_speed}.")

    @property
    def reference_time(self) -> float:
        """Reference crossing time T_0 = L / V [s]."""
        return self.river_width / self.boat_speed

    def to_dimless_length(self, length: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        return length / self.river_width

    def to_physical_length(self, dimless_length: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        return dimless_length * self.river_width

    def to_dimless_point(self, point: tuple[float, float]) -> tuple[float, float]:
        return (point[0] / self.river_width, point[1] / self.river_width)

    def to_physical_point(self, dimless_point: tuple[float, float]) -> tuple[float, float]:
        return (dimless_point[0] * self.river_width, dimless_point[1] * self.river_width)

    def to_dimless_time(self, time_s: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        return time_s / self.reference_time

    def to_physical_time(self, tau: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        return tau * self.reference_time

    def to_dimless_velocity(
        self, velocity_m_s: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
        return velocity_m_s / self.boat_speed

    def to_physical_velocity(
        self, dimless_velocity: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
        return dimless_velocity * self.boat_speed

    def to_dimless_derivative(
        self, dudy: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
        """Convert physical velocity gradient [1/s] to dimensionless gradient dw/dY."""
        return (self.river_width / self.boat_speed) * dudy

    def to_physical_derivative(
        self, dwdY: float | NDArray[np.float64]
    ) -> float | NDArray[np.float64]:
        """Convert dimensionless velocity gradient dw/dY to physical gradient [1/s]."""
        return (self.boat_speed / self.river_width) * dwdY


def validate_river_endpoints(
    river_width: float,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    tol: float = 1e-12,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return validated start A and destination B coordinates inside [0, L]."""
    pt_a = (0.0, 0.0) if start is None else (float(start[0]), float(start[1]))
    pt_b = (0.0, float(river_width)) if destination is None else (
        float(destination[0]),
        float(destination[1]),
    )
    for label, pt in (("start", pt_a), ("destination", pt_b)):
        if not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
            raise ValueError(f"{label} coordinates must be finite, got {pt}.")
        if pt[1] < -tol or pt[1] > river_width + tol:
            raise ValueError(
                f"{label} transverse coordinate y={pt[1]} lies outside [0, {river_width}]."
            )
    return pt_a, pt_b
