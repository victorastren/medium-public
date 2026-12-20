"""Abstract interfaces and dimensionless adapters for 1D longitudinal and 2D flow fields."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
import math
import numpy as np
from numpy.typing import NDArray

from .geometry import Nondimensionalizer

ArrayOrFloat = float | NDArray[np.float64]


class CriticalPeakClassification(str, Enum):
    """Behavior of 1 / sqrt(1 - w(Y)^2) when max |w(Y)| == 1 (Section 4.2)."""

    CONSTANT_PLATEAU = "constant_plateau"          # |w(Y)| = 1 on an interval -> divergent
    SMOOTH_EXPONENT_GE_2 = "smooth_exponent_ge_2"  # 1 - |w| ~ C |Y - Y_c|^a, a >= 2 -> divergent
    SHARP_CUSP_EXPONENT_LT_2 = "sharp_cusp_lt_2"   # 1 - |w| ~ C |Y - Y_c|^a, a < 2 -> finite
    UNKNOWN = "unknown"                            # Empirical/arbitrary profile -> numerical test


def validate_profile_width(
    profile: LongitudinalFlow,
    river_width: float,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> None:
    """Ensure solver river_width matches profile.river_width (Section 4.5)."""
    if not math.isclose(river_width, profile.river_width, rel_tol=rtol, abs_tol=atol):
        raise ValueError(
            f"Inconsistent river width: solver received river_width={river_width} m, "
            f"but profile.river_width={profile.river_width} m."
        )


class LongitudinalFlow(ABC):
    """Abstract interface for a 1D purely longitudinal river profile u(x, y) = u(y) e_x.

    Coordinates and velocities are in physical SI units (y in [0, L] meters, u in m/s).
    """

    @property
    @abstractmethod
    def river_width(self) -> float:
        """Channel width L [m]."""

    @abstractmethod
    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        """Evaluate longitudinal velocity u(y) [m/s] at transverse coordinate y [m]."""

    def velocity_barycentric(
        self, y_from_0: ArrayOrFloat, y_from_L: ArrayOrFloat
    ) -> ArrayOrFloat:
        """Evaluate u(y) given distances y and (L - y) from both banks to avoid cancellation near y = L."""
        del y_from_L
        return self.velocity(y_from_0)

    @abstractmethod
    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        """Evaluate transverse velocity gradient du/dy [1/s] at y [m]."""

    @abstractmethod
    def mean_velocity(self) -> float:
        """Return transverse mean longitudinal velocity U = (1/L) int_0^L u(y) dy [m/s]."""

    @abstractmethod
    def max_velocity(self) -> float:
        """Return maximum longitudinal velocity over y in [0, L] [m/s]."""

    @abstractmethod
    def min_velocity(self) -> float:
        """Return minimum longitudinal velocity over y in [0, L] [m/s]."""

    def critical_peak_classification(self) -> CriticalPeakClassification:
        """Classify local maximum behavior for singular straight-crossing convergence checks."""
        return CriticalPeakClassification.UNKNOWN

    def dimensionless(self, boat_speed: float) -> DimensionlessLongitudinalFlow:
        """Return a dimensionless view w(Y) = u(L * Y) / V for Y in [0, 1]."""
        return DimensionlessLongitudinalFlow(self, boat_speed=boat_speed)


class DimensionlessLongitudinalFlow:
    """Dimensionless longitudinal profile w(Y) = u(L * Y) / V on Y in [0, 1]."""

    def __init__(self, profile: LongitudinalFlow, boat_speed: float) -> None:
        self.profile = profile
        self.scaler = Nondimensionalizer(
            river_width=profile.river_width,
            boat_speed=boat_speed,
        )

    def velocity(self, Y: ArrayOrFloat) -> ArrayOrFloat:
        y = self.scaler.to_physical_length(Y)
        return self.scaler.to_dimless_velocity(self.profile.velocity(y))

    def velocity_barycentric(
        self, Y_from_0: ArrayOrFloat, Y_from_1: ArrayOrFloat
    ) -> ArrayOrFloat:
        y0 = self.scaler.to_physical_length(Y_from_0)
        y1 = self.scaler.to_physical_length(Y_from_1)
        return self.scaler.to_dimless_velocity(self.profile.velocity_barycentric(y0, y1))

    def derivative(self, Y: ArrayOrFloat) -> ArrayOrFloat:
        y = self.scaler.to_physical_length(Y)
        return self.scaler.to_dimless_derivative(self.profile.derivative(y))

    def mean_velocity(self) -> float:
        return float(self.scaler.to_dimless_velocity(self.profile.mean_velocity()))

    def max_velocity(self) -> float:
        return float(self.scaler.to_dimless_velocity(self.profile.max_velocity()))

    def min_velocity(self) -> float:
        return float(self.scaler.to_dimless_velocity(self.profile.min_velocity()))


class FlowField(ABC):
    """Abstract interface for a stationary two-dimensional velocity field.

    Can represent either a dimensionless velocity field w(X, Y) (when is_dimensionless=True)
    or a physical SI velocity field u(x, y) [m/s] (when is_dimensionless=False).
    """

    is_dimensionless: bool = True

    @abstractmethod
    def velocity(self, x: float, y: float) -> NDArray[np.float64]:
        """Return two-component velocity vector (v_x, v_y) at position (x, y)."""

    @abstractmethod
    def jacobian(self, x: float, y: float) -> NDArray[np.float64]:
        """Return 2x2 velocity Jacobian [[dv_x/dx, dv_x/dy], [dv_y/dx, dv_y/dy]]."""

    def velocity_grid(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate velocity components on broadcastable arrays x and y.

        Subclasses may override with vectorized expressions for plotting efficiency.
        """
        xb, yb = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        vx = np.empty_like(xb)
        vy = np.empty_like(yb)
        for idx in np.ndindex(xb.shape):
            v = self.velocity(float(xb[idx]), float(yb[idx]))
            vx[idx] = v[0]
            vy[idx] = v[1]
        return vx, vy

    def velocity_and_jacobian_grid(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Return `(vx, vy, j00, j01, j10, j11)` on broadcastable arrays `x` and `y`."""
        xb, yb = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        vx, vy = self.velocity_grid(xb, yb)
        j00 = np.empty_like(xb)
        j01 = np.empty_like(xb)
        j10 = np.empty_like(xb)
        j11 = np.empty_like(xb)
        for idx in np.ndindex(xb.shape):
            J = self.jacobian(float(xb[idx]), float(yb[idx]))
            j00[idx] = float(J[0, 0])
            j01[idx] = float(J[0, 1])
            j10[idx] = float(J[1, 0])
            j11[idx] = float(J[1, 1])
        return vx, vy, j00, j01, j10, j11

    def as_dimensionless(self, river_width: float, boat_speed: float) -> FlowField:
        """Return a dimensionless FlowField w(X, Y) = u(L * X, L * Y) / V."""
        if self.is_dimensionless:
            return self
        return PhysicalToDimensionlessFlow(self, river_width=river_width, boat_speed=boat_speed)

    def as_physical(self, river_width: float, boat_speed: float) -> FlowField:
        """Return a physical SI FlowField u(x, y) = V * w(x / L, y / L)."""
        if not self.is_dimensionless:
            return self
        return DimensionlessToPhysicalFlow(self, river_width=river_width, boat_speed=boat_speed)


class PhysicalToDimensionlessFlow(FlowField):
    """Wraps a physical SI FlowField u(x, y) into a dimensionless FlowField w(X, Y)."""

    is_dimensionless: bool = True

    def __init__(self, physical_flow: FlowField, river_width: float, boat_speed: float) -> None:
        if physical_flow.is_dimensionless:
            raise ValueError("Expected a physical (dimensional) FlowField.")
        self.physical_flow = physical_flow
        self.scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)

    def velocity(self, X: float, Y: float) -> NDArray[np.float64]:
        x = float(self.scaler.to_physical_length(X))
        y = float(self.scaler.to_physical_length(Y))
        return np.asarray(self.physical_flow.velocity(x, y), dtype=np.float64) / self.scaler.boat_speed

    def jacobian(self, X: float, Y: float) -> NDArray[np.float64]:
        x = float(self.scaler.to_physical_length(X))
        y = float(self.scaler.to_physical_length(Y))
        scale = self.scaler.river_width / self.scaler.boat_speed
        return scale * np.asarray(self.physical_flow.jacobian(x, y), dtype=np.float64)

    def velocity_grid(
        self, X: NDArray[np.float64], Y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        xb = np.asarray(self.scaler.to_physical_length(X), dtype=np.float64)
        yb = np.asarray(self.scaler.to_physical_length(Y), dtype=np.float64)
        ux, uy = self.physical_flow.velocity_grid(xb, yb)
        inv_v = 1.0 / self.scaler.boat_speed
        return ux * inv_v, uy * inv_v

    def velocity_and_jacobian_grid(
        self, X: NDArray[np.float64], Y: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        xb = np.asarray(self.scaler.to_physical_length(X), dtype=np.float64)
        yb = np.asarray(self.scaler.to_physical_length(Y), dtype=np.float64)
        ux, uy, j00, j01, j10, j11 = self.physical_flow.velocity_and_jacobian_grid(xb, yb)
        inv_v = 1.0 / self.scaler.boat_speed
        j_scale = self.scaler.river_width * inv_v
        return ux * inv_v, uy * inv_v, j00 * j_scale, j01 * j_scale, j10 * j_scale, j11 * j_scale


class DimensionlessToPhysicalFlow(FlowField):
    """Wraps a dimensionless FlowField w(X, Y) into a physical SI FlowField u(x, y)."""

    is_dimensionless: bool = False

    def __init__(self, dimless_flow: FlowField, river_width: float, boat_speed: float) -> None:
        if not dimless_flow.is_dimensionless:
            raise ValueError("Expected a dimensionless FlowField.")
        self.dimless_flow = dimless_flow
        self.scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)

    def velocity(self, x: float, y: float) -> NDArray[np.float64]:
        X = float(self.scaler.to_dimless_length(x))
        Y = float(self.scaler.to_dimless_length(y))
        return self.scaler.boat_speed * np.asarray(self.dimless_flow.velocity(X, Y), dtype=np.float64)

    def jacobian(self, x: float, y: float) -> NDArray[np.float64]:
        X = float(self.scaler.to_dimless_length(x))
        Y = float(self.scaler.to_dimless_length(y))
        scale = self.scaler.boat_speed / self.scaler.river_width
        return scale * np.asarray(self.dimless_flow.jacobian(X, Y), dtype=np.float64)

    def velocity_grid(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        Xb = np.asarray(self.scaler.to_dimless_length(x), dtype=np.float64)
        Yb = np.asarray(self.scaler.to_dimless_length(y), dtype=np.float64)
        wx, wy = self.dimless_flow.velocity_grid(Xb, Yb)
        v = self.scaler.boat_speed
        return wx * v, wy * v

    def velocity_and_jacobian_grid(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        Xb = np.asarray(self.scaler.to_dimless_length(x), dtype=np.float64)
        Yb = np.asarray(self.scaler.to_dimless_length(y), dtype=np.float64)
        wx, wy, j00, j01, j10, j11 = self.dimless_flow.velocity_and_jacobian_grid(Xb, Yb)
        v = self.scaler.boat_speed
        j_scale = v / self.scaler.river_width
        return wx * v, wy * v, j00 * j_scale, j01 * j_scale, j10 * j_scale, j11 * j_scale
