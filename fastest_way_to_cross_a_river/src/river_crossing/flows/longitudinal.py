"""Analytical one-dimensional longitudinal flow models (Models M0, M1, M2, M3)."""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.special import beta as beta_fn

from ..models import (
    ArrayOrFloat,
    CriticalPeakClassification,
    FlowField,
    LongitudinalFlow,
)


class StillWaterFlow(LongitudinalFlow):
    """Model M0: Water at rest, u(y) = 0."""

    def __init__(self, river_width: float) -> None:
        if river_width <= 0.0 or not math.isfinite(river_width):
            raise ValueError(f"river_width must be positive and finite, got {river_width}.")
        self._river_width = float(river_width)

    @property
    def river_width(self) -> float:
        return self._river_width

    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        if np.ndim(y) == 0:
            return 0.0
        return np.zeros_like(np.asarray(y, dtype=np.float64))

    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        if np.ndim(y) == 0:
            return 0.0
        return np.zeros_like(np.asarray(y, dtype=np.float64))

    def mean_velocity(self) -> float:
        return 0.0

    def max_velocity(self) -> float:
        return 0.0

    def min_velocity(self) -> float:
        return 0.0

    def critical_peak_classification(self) -> CriticalPeakClassification:
        return CriticalPeakClassification.CONSTANT_PLATEAU


class UniformLongitudinalFlow(LongitudinalFlow):
    """Model M1: Uniform longitudinal current, u(y) = U."""

    def __init__(self, river_width: float, current_speed: float) -> None:
        if river_width <= 0.0 or not math.isfinite(river_width):
            raise ValueError(f"river_width must be positive and finite, got {river_width}.")
        if not math.isfinite(current_speed):
            raise ValueError(f"current_speed must be finite, got {current_speed}.")
        self._river_width = float(river_width)
        self._current_speed = float(current_speed)

    @property
    def river_width(self) -> float:
        return self._river_width

    @property
    def current_speed(self) -> float:
        return self._current_speed

    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        if np.ndim(y) == 0:
            return self._current_speed
        arr = np.asarray(y, dtype=np.float64)
        return np.full_like(arr, self._current_speed)

    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        if np.ndim(y) == 0:
            return 0.0
        return np.zeros_like(np.asarray(y, dtype=np.float64))

    def mean_velocity(self) -> float:
        return self._current_speed

    def max_velocity(self) -> float:
        return self._current_speed

    def min_velocity(self) -> float:
        return self._current_speed

    def critical_peak_classification(self) -> CriticalPeakClassification:
        return CriticalPeakClassification.CONSTANT_PLATEAU


class ParabolicLongitudinalFlow(LongitudinalFlow):
    """Model M2: Poiseuille parabolic longitudinal current u(y) = 6 U (y/L) (1 - y/L)."""

    def __init__(self, river_width: float, mean_speed: float) -> None:
        if river_width <= 0.0 or not math.isfinite(river_width):
            raise ValueError(f"river_width must be positive and finite, got {river_width}.")
        if not math.isfinite(mean_speed):
            raise ValueError(f"mean_speed must be finite, got {mean_speed}.")
        self._river_width = float(river_width)
        self._mean_speed = float(mean_speed)

    @property
    def river_width(self) -> float:
        return self._river_width

    @property
    def mean_speed(self) -> float:
        return self._mean_speed

    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        Y = np.asarray(y, dtype=np.float64) / self._river_width
        val = 6.0 * self._mean_speed * Y * (1.0 - Y)
        if np.ndim(y) == 0:
            return float(val)
        return val

    def velocity_barycentric(
        self, y_from_0: ArrayOrFloat, y_from_L: ArrayOrFloat
    ) -> ArrayOrFloat:
        Y0 = np.asarray(y_from_0, dtype=np.float64) / self._river_width
        Y1 = np.asarray(y_from_L, dtype=np.float64) / self._river_width
        val = 6.0 * self._mean_speed * Y0 * Y1
        if np.ndim(y_from_0) == 0 and np.ndim(y_from_L) == 0:
            return float(val)
        return val

    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        Y = np.asarray(y, dtype=np.float64) / self._river_width
        val = (6.0 * self._mean_speed / self._river_width) * (1.0 - 2.0 * Y)
        if np.ndim(y) == 0:
            return float(val)
        return val

    def mean_velocity(self) -> float:
        return self._mean_speed

    def max_velocity(self) -> float:
        return 1.5 * self._mean_speed if self._mean_speed >= 0.0 else 0.0

    def min_velocity(self) -> float:
        return 0.0 if self._mean_speed >= 0.0 else 1.5 * self._mean_speed

    def critical_peak_classification(self) -> CriticalPeakClassification:
        return CriticalPeakClassification.SMOOTH_EXPONENT_GE_2


class GeneralizedLongitudinalFlow(LongitudinalFlow):
    """Model M3: Phenomenological power-shape profile on y in [0, L].

    Unregularized (reg_eps == 0):
        u(y) = C_p [4 (y/L) (1 - y/L)]^p,
        C_p = U / [4^p * B(p + 1, p + 1)].

    Consistently regularized (reg_eps > 0, Section 4.3):
        u(y) = C_{p,eps} ( [4 (y/L) (1 - y/L) + reg_eps]^p - reg_eps^p ),
        normalized so (1/L) int_0^L u(y) dy == U, with exact boundary values u(0) = u(L) = 0
        and exact finite derivative du/dy everywhere on [0, L] for gradient-based Zermelo solvers.
    """

    def __init__(
        self,
        river_width: float,
        mean_speed: float,
        exponent: float = 1.0,
        reg_eps: float = 0.0,
    ) -> None:
        if river_width <= 0.0 or not math.isfinite(river_width):
            raise ValueError(f"river_width must be positive and finite, got {river_width}.")
        if not math.isfinite(mean_speed):
            raise ValueError(f"mean_speed must be finite, got {mean_speed}.")
        if exponent <= 0.0 or not math.isfinite(exponent):
            raise ValueError(f"exponent p must be positive and finite, got {exponent}.")
        if reg_eps < 0.0 or not math.isfinite(reg_eps):
            raise ValueError(f"reg_eps must be nonnegative and finite, got {reg_eps}.")

        self._river_width = float(river_width)
        self._mean_speed = float(mean_speed)
        self._exponent = float(exponent)
        self._reg_eps = float(reg_eps)

        if self._reg_eps == 0.0:
            self._offset = 0.0
            self._peak_shape = 1.0
            self._c_p = float(
                self._mean_speed
                / ((4.0 ** self._exponent) * beta_fn(self._exponent + 1.0, self._exponent + 1.0))
            )
        else:
            self._offset = self._reg_eps ** self._exponent
            self._peak_shape = ((1.0 + self._reg_eps) ** self._exponent) - self._offset

            def _shape_integrand(alpha: float) -> float:
                sin_a = math.sin(alpha)
                s_val = sin_a * sin_a
                return (((s_val + self._reg_eps) ** self._exponent) - self._offset) * 0.5 * sin_a

            mean_shape, _ = quad(
                _shape_integrand, 0.0, math.pi, epsabs=1e-14, epsrel=1e-14, limit=200
            )
            self._c_p = float(self._mean_speed / mean_shape)

    @property
    def river_width(self) -> float:
        return self._river_width

    @property
    def exponent(self) -> float:
        return self._exponent

    @property
    def reg_eps(self) -> float:
        return self._reg_eps

    @property
    def normalization_constant(self) -> float:
        """Profile scale factor C_{p,eps} [m/s] (equals centerline peak velocity when reg_eps == 0)."""
        return self._c_p

    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        Y = np.asarray(y, dtype=np.float64) / self._river_width
        shape = np.maximum(0.0, 4.0 * Y * (1.0 - Y))
        if self._reg_eps == 0.0:
            val = self._c_p * np.power(shape, self._exponent)
        else:
            val = self._c_p * (np.power(shape + self._reg_eps, self._exponent) - self._offset)
        if np.ndim(y) == 0:
            return float(val)
        return val

    def velocity_barycentric(
        self, y_from_0: ArrayOrFloat, y_from_L: ArrayOrFloat
    ) -> ArrayOrFloat:
        Y0 = np.asarray(y_from_0, dtype=np.float64) / self._river_width
        Y1 = np.asarray(y_from_L, dtype=np.float64) / self._river_width
        shape = np.maximum(0.0, 4.0 * Y0 * Y1)
        if self._reg_eps == 0.0:
            val = self._c_p * np.power(shape, self._exponent)
        else:
            val = self._c_p * (np.power(shape + self._reg_eps, self._exponent) - self._offset)
        if np.ndim(y_from_0) == 0 and np.ndim(y_from_L) == 0:
            return float(val)
        return val

    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        L = self._river_width
        p = self._exponent
        if abs(p - 1.0) <= 1e-15 and self._reg_eps == 0.0:
            Y = np.asarray(y, dtype=np.float64) / L
            val = (6.0 * self._mean_speed / L) * (1.0 - 2.0 * Y)
            return float(val) if np.ndim(y) == 0 else val

        Y = np.asarray(y, dtype=np.float64) / L
        shape = np.maximum(0.0, 4.0 * Y * (1.0 - Y))
        ds_dy = (4.0 / L) * (1.0 - 2.0 * Y)

        if self._reg_eps > 0.0:
            val = self._c_p * p * np.power(shape + self._reg_eps, p - 1.0) * ds_dy
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                val = self._c_p * p * np.power(shape, p - 1.0) * ds_dy
            if p > 1.0:
                val = np.where(shape == 0.0, 0.0, val)

        if np.ndim(y) == 0:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def mean_velocity(self) -> float:
        return self._mean_speed

    def max_velocity(self) -> float:
        peak = self._c_p * self._peak_shape
        return peak if self._mean_speed >= 0.0 else 0.0

    def min_velocity(self) -> float:
        peak = self._c_p * self._peak_shape
        return 0.0 if self._mean_speed >= 0.0 else peak

    def critical_peak_classification(self) -> CriticalPeakClassification:
        return CriticalPeakClassification.SMOOTH_EXPONENT_GE_2


class LongitudinalAs2DFlow(FlowField):
    """Adapter exposing a physical 1D LongitudinalFlow as a 2D physical FlowField."""

    is_dimensionless: bool = False

    def __init__(self, profile: LongitudinalFlow) -> None:
        self.profile = profile

    def velocity(self, x: float, y: float) -> NDArray[np.float64]:
        del x
        return np.array([float(self.profile.velocity(y)), 0.0], dtype=np.float64)

    def jacobian(self, x: float, y: float) -> NDArray[np.float64]:
        del x
        du_dy = float(self.profile.derivative(y))
        return np.array([[0.0, du_dy], [0.0, 0.0]], dtype=np.float64)

    def velocity_grid(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        xb, yb = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        ux = np.asarray(self.profile.velocity(yb), dtype=np.float64)
        uy = np.zeros_like(xb)
        return ux, uy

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
        xb, yb = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        ux = np.asarray(self.profile.velocity(yb), dtype=np.float64)
        du_dy = np.asarray(self.profile.derivative(yb), dtype=np.float64)
        z = np.zeros_like(xb)
        return ux, z, z, du_dy, z, z
