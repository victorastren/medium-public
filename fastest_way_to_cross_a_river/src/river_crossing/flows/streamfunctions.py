"""Two-dimensional incompressible flow fields built from analytical streamfunctions (Models M4, M5)."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
import math
from typing import Literal
import numpy as np
from numpy.typing import NDArray

from scipy.interpolate import CubicSpline, PPoly

from ..flows.empirical import EmpiricalLongitudinalFlow
from ..models import FlowField, LongitudinalFlow

BackgroundType = Literal["parabolic", "uniform"]


@dataclass(frozen=True)
class VortexSpec:
    """Dimensionless parameters of a localized bank-impermeable vortex."""

    amplitude: float = 0.05
    x_center: float = 0.0
    y_center: float = 0.5
    length_scale: float = 0.15

    def __post_init__(self) -> None:
        if self.length_scale <= 0.0 or not math.isfinite(self.length_scale):
            raise ValueError(f"length_scale sigma must be positive and finite, got {self.length_scale}.")
        for name, val in (
            ("amplitude", self.amplitude),
            ("x_center", self.x_center),
            ("y_center", self.y_center),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}.")


class StreamfunctionFlow(FlowField):
    """Base class for dimensionless 2D incompressible flows defined by Psi(X, Y).

    Velocity and Jacobian follow from:
        w_x = dPsi/dY,  w_y = -dPsi/dX,
        J_w = [[Psi_XY, Psi_YY], [-Psi_XX, -Psi_XY]].
    """

    is_dimensionless: bool = True

    @abstractmethod
    def streamfunction(self, X: float, Y: float) -> float:
        """Evaluate dimensionless streamfunction Psi(X, Y)."""

    @abstractmethod
    def streamfunction_derivatives(
        self, X: float, Y: float
    ) -> tuple[float, float, float, float, float]:
        """Return (Psi_X, Psi_Y, Psi_XX, Psi_XY, Psi_YY) at (X, Y)."""

    def velocity(self, X: float, Y: float) -> NDArray[np.float64]:
        psi_x, psi_y, _, _, _ = self.streamfunction_derivatives(X, Y)
        return np.array([psi_y, -psi_x], dtype=np.float64)

    def jacobian(self, X: float, Y: float) -> NDArray[np.float64]:
        _, _, psi_xx, psi_xy, psi_yy = self.streamfunction_derivatives(X, Y)
        return np.array(
            [
                [psi_xy, psi_yy],
                [-psi_xx, -psi_xy],
            ],
            dtype=np.float64,
        )

    def vorticity(self, X: float, Y: float) -> float:
        """Evaluate dimensionless vertical vorticity omega_f = dw_y/dX - dw_x/dY = -laplacian(Psi) (Section 11.6)."""
        _, _, psi_xx, _, psi_yy = self.streamfunction_derivatives(X, Y)
        return float(-(psi_xx + psi_yy))

    def vorticity_grid(
        self, X: NDArray[np.float64], Y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Evaluate dimensionless vorticity on broadcastable coordinate arrays X and Y."""
        _, _, _, j01, j10, _ = self.velocity_and_jacobian_grid(X, Y)
        return j10 - j01

    def streamfunction_grid(
        self, X: NDArray[np.float64], Y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Evaluate dimensionless streamfunction Psi(X, Y) on broadcastable arrays."""
        Xb, Yb = np.broadcast_arrays(np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64))
        out = np.empty_like(Xb)
        for idx in np.ndindex(Xb.shape):
            out[idx] = self.streamfunction(float(Xb[idx]), float(Yb[idx]))
        return out


def _background_psi(Y: float, beta: float, background: BackgroundType) -> float:
    if background == "uniform":
        return beta * Y
    if background == "parabolic":
        return beta * (3.0 * Y * Y - 2.0 * Y * Y * Y)
    raise ValueError(f"Unsupported background profile '{background}'.")


def _background_derivatives(
    Y: float, beta: float, background: BackgroundType
) -> tuple[float, float]:
    """Return (Psi0_Y, Psi0_YY) for background streamfunction Psi0(Y)."""
    if background == "uniform":
        return (beta, 0.0)
    if background == "parabolic":
        return (6.0 * beta * Y * (1.0 - Y), 6.0 * beta * (1.0 - 2.0 * Y))
    raise ValueError(f"Unsupported background profile '{background}'.")


def _vortex_psi_and_derivatives(
    X: float, Y: float, vortex: VortexSpec
) -> tuple[float, float, float, float, float, float]:
    """Return (Psi_v, Psi_X, Psi_Y, Psi_XX, Psi_XY, Psi_YY) for a localized vortex.

    Psi_v(X, Y) = A * sin^2(pi * Y) * exp(-((X - X_c)^2 + (Y - Y_c)^2) / (2 * sigma^2)).
    """
    A = vortex.amplitude
    if A == 0.0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    dx = X - vortex.x_center
    dy = Y - vortex.y_center
    inv_sig2 = 1.0 / (vortex.length_scale * vortex.length_scale)

    exp_term = math.exp(-0.5 * (dx * dx + dy * dy) * inv_sig2)
    xi = dx * inv_sig2
    eta = dy * inv_sig2

    ex = -xi * exp_term
    ey = -eta * exp_term
    exx = (xi * xi - inv_sig2) * exp_term
    eyy = (eta * eta - inv_sig2) * exp_term
    exy = xi * eta * exp_term

    sin_pi_y = math.sin(math.pi * Y)
    s = sin_pi_y * sin_pi_y
    sp = math.pi * math.sin(2.0 * math.pi * Y)
    spp = 2.0 * (math.pi * math.pi) * math.cos(2.0 * math.pi * Y)

    psi = A * s * exp_term
    psi_x = A * s * ex
    psi_y = A * (sp * exp_term + s * ey)
    psi_xx = A * s * exx
    psi_xy = A * (sp * ex + s * exy)
    psi_yy = A * (spp * exp_term + 2.0 * sp * ey + s * eyy)
    return (psi, psi_x, psi_y, psi_xx, psi_xy, psi_yy)


class MultiVortexFlow(StreamfunctionFlow):
    """Model M5: Dimensionless background longitudinal flow superposed with N localized vortices."""

    def __init__(
        self,
        beta: float = 0.5,
        vortices: tuple[VortexSpec, ...] | list[VortexSpec] = (),
        background: BackgroundType = "parabolic",
    ) -> None:
        if not math.isfinite(beta):
            raise ValueError(f"beta must be finite, got {beta}.")
        if background not in ("parabolic", "uniform"):
            raise ValueError(f"background must be 'parabolic' or 'uniform', got '{background}'.")
        self.beta = float(beta)
        self.vortices = tuple(vortices)
        self.background: BackgroundType = background

    def streamfunction(self, X: float, Y: float) -> float:
        total = _background_psi(Y, self.beta, self.background)
        for v in self.vortices:
            psi_v, *_ = _vortex_psi_and_derivatives(X, Y, v)
            total += psi_v
        return total

    def streamfunction_derivatives(
        self, X: float, Y: float
    ) -> tuple[float, float, float, float, float]:
        psi_y, psi_yy = _background_derivatives(Y, self.beta, self.background)
        psi_x = 0.0
        psi_xx = 0.0
        psi_xy = 0.0
        for v in self.vortices:
            _, vx, vy, vxx, vxy, vyy = _vortex_psi_and_derivatives(X, Y, v)
            psi_x += vx
            psi_y += vy
            psi_xx += vxx
            psi_xy += vxy
            psi_yy += vyy
        return (psi_x, psi_y, psi_xx, psi_xy, psi_yy)

    def velocity_grid(
        self, X: NDArray[np.float64], Y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        Xb, Yb = np.broadcast_arrays(np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64))
        if self.background == "uniform":
            wx = np.full_like(Yb, self.beta)
        else:
            wx = 6.0 * self.beta * Yb * (1.0 - Yb)
        wy = np.zeros_like(Xb)

        s = np.sin(np.pi * Yb) ** 2
        sp = np.pi * np.sin(2.0 * np.pi * Yb)
        for v in self.vortices:
            if v.amplitude == 0.0:
                continue
            dx = Xb - v.x_center
            dy = Yb - v.y_center
            inv_sig2 = 1.0 / (v.length_scale * v.length_scale)
            exp_term = np.exp(-0.5 * (dx * dx + dy * dy) * inv_sig2)
            ex = -dx * inv_sig2 * exp_term
            ey = -dy * inv_sig2 * exp_term
            wx = wx + v.amplitude * (sp * exp_term + s * ey)
            wy = wy - v.amplitude * s * ex
        return wx, wy

    def streamfunction_grid(
        self, X: NDArray[np.float64], Y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        Xb, Yb = np.broadcast_arrays(np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64))
        if self.background == "uniform":
            psi = self.beta * Yb
        else:
            psi = self.beta * (3.0 * Yb * Yb - 2.0 * Yb * Yb * Yb)
        s = np.sin(np.pi * Yb) ** 2
        for v in self.vortices:
            if v.amplitude == 0.0:
                continue
            dx = Xb - v.x_center
            dy = Yb - v.y_center
            inv_sig2 = 1.0 / (v.length_scale * v.length_scale)
            psi = psi + v.amplitude * s * np.exp(-0.5 * (dx * dx + dy * dy) * inv_sig2)
        return psi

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
        Xb, Yb = np.broadcast_arrays(np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64))
        if self.background == "uniform":
            psi_y = np.full_like(Yb, self.beta)
            psi_yy = np.zeros_like(Yb)
        else:
            psi_y = 6.0 * self.beta * Yb * (1.0 - Yb)
            psi_yy = 6.0 * self.beta * (1.0 - 2.0 * Yb)
        psi_x = np.zeros_like(Xb)
        psi_xx = np.zeros_like(Xb)
        psi_xy = np.zeros_like(Xb)

        s = np.sin(np.pi * Yb) ** 2
        sp = np.pi * np.sin(2.0 * np.pi * Yb)
        spp = 2.0 * (np.pi * np.pi) * np.cos(2.0 * np.pi * Yb)
        for v in self.vortices:
            if v.amplitude == 0.0:
                continue
            dx = Xb - v.x_center
            dy = Yb - v.y_center
            inv_sig2 = 1.0 / (v.length_scale * v.length_scale)
            exp_term = np.exp(-0.5 * (dx * dx + dy * dy) * inv_sig2)
            xi = dx * inv_sig2
            eta = dy * inv_sig2
            ex = -xi * exp_term
            ey = -eta * exp_term
            exx = (xi * xi - inv_sig2) * exp_term
            eyy = (eta * eta - inv_sig2) * exp_term
            exy = xi * eta * exp_term
            A = v.amplitude
            psi_x = psi_x + A * s * ex
            psi_y = psi_y + A * (sp * exp_term + s * ey)
            psi_xx = psi_xx + A * s * exx
            psi_xy = psi_xy + A * (sp * ex + s * exy)
            psi_yy = psi_yy + A * (spp * exp_term + 2.0 * sp * ey + s * eyy)

        return psi_y, -psi_x, psi_xy, psi_yy, -psi_xx, -psi_xy


class SingleVortexFlow(MultiVortexFlow):
    """Model M4: Dimensionless background longitudinal current with one localized vortex."""

    def __init__(
        self,
        beta: float = 0.5,
        amplitude: float = 0.05,
        x_center: float = 0.0,
        y_center: float = 0.5,
        length_scale: float = 0.15,
        background: BackgroundType = "parabolic",
    ) -> None:
        vortex = VortexSpec(
            amplitude=amplitude,
            x_center=x_center,
            y_center=y_center,
            length_scale=length_scale,
        )
        super().__init__(beta=beta, vortices=(vortex,), background=background)
        self.vortex = vortex

    @property
    def amplitude(self) -> float:
        return self.vortex.amplitude

    @property
    def x_center(self) -> float:
        return self.vortex.x_center

    @property
    def y_center(self) -> float:
        return self.vortex.y_center

    @property
    def length_scale(self) -> float:
        return self.vortex.length_scale


class EmpiricalBackgroundVortexFlow(StreamfunctionFlow):
    """Empirical-inspired 2D incompressible flow Psi(X, Y) = Psi_emp(Y) + sum_k Psi_{v,k}(X, Y) (Section 11.10).

    Constructs a C^2 dimensionless cubic spline w_emp(Y) (or uses the exact PPoly of a C^2 cubic
    `EmpiricalLongitudinalFlow`) and evaluates `Psi_emp(Y)` via the exact polynomial antiderivative
    of that same interpolant so `dPsi_emp / dY == w_emp(Y)` identically.
    """

    def __init__(
        self,
        background_profile: LongitudinalFlow,
        boat_speed: float,
        vortices: tuple[VortexSpec, ...] | list[VortexSpec] = (),
        n_c2_knots: int = 121,
    ) -> None:
        if boat_speed <= 0.0 or not math.isfinite(boat_speed):
            raise ValueError(f"boat_speed must be positive and finite, got {boat_speed}.")
        self.vortices = tuple(vortices)
        self.boat_speed = float(boat_speed)
        self.river_width = float(background_profile.river_width)

        if (
            isinstance(background_profile, EmpiricalLongitudinalFlow)
            and background_profile.interpolation == "cubic"
            and background_profile.ppoly is not None
        ):
            Y_knots = background_profile.knots_y / self.river_width
            w_knots = background_profile.knots_velocity / self.boat_speed
            pp_w: PPoly = CubicSpline(Y_knots, w_knots, bc_type="natural", extrapolate=True)
        else:
            Y_knots = np.linspace(0.0, 1.0, max(11, int(n_c2_knots)), dtype=np.float64)
            w_knots = (
                np.asarray(background_profile.velocity(Y_knots * self.river_width), dtype=np.float64)
                / self.boat_speed
            )
            pp_w = CubicSpline(Y_knots, w_knots, bc_type="natural", extrapolate=True)

        self._pp_w: PPoly = pp_w
        self._pp_dw: PPoly = pp_w.derivative(1)
        self._pp_psi: PPoly = pp_w.antiderivative(1)
        self._psi0_offset: float = float(self._pp_psi(0.0))

    def streamfunction(self, X: float, Y: float) -> float:
        Yc = min(1.0, max(0.0, float(Y)))
        total = float(self._pp_psi(Yc)) - self._psi0_offset
        for v in self.vortices:
            pv, *_ = _vortex_psi_and_derivatives(X, Yc, v)
            total += pv
        return total

    def streamfunction_derivatives(
        self, X: float, Y: float
    ) -> tuple[float, float, float, float, float]:
        Yc = min(1.0, max(0.0, float(Y)))
        psi_y = float(self._pp_w(Yc))
        psi_yy = float(self._pp_dw(Yc))
        psi_x = 0.0
        psi_xx = 0.0
        psi_xy = 0.0
        for v in self.vortices:
            _, vx, vy, vxx, vxy, vyy = _vortex_psi_and_derivatives(X, Yc, v)
            psi_x += vx
            psi_y += vy
            psi_xx += vxx
            psi_xy += vxy
            psi_yy += vyy
        return (psi_x, psi_y, psi_xx, psi_xy, psi_yy)

    def velocity_grid(
        self, X: NDArray[np.float64], Y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        Xb, Yb = np.broadcast_arrays(np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64))
        Yc = np.clip(Yb, 0.0, 1.0)
        wx = np.asarray(self._pp_w(Yc), dtype=np.float64)
        wy = np.zeros_like(Xb)

        s = np.sin(np.pi * Yc) ** 2
        sp = np.pi * np.sin(2.0 * np.pi * Yc)
        for v in self.vortices:
            if v.amplitude == 0.0:
                continue
            dx = Xb - v.x_center
            dy = Yc - v.y_center
            inv_sig2 = 1.0 / (v.length_scale * v.length_scale)
            exp_term = np.exp(-0.5 * (dx * dx + dy * dy) * inv_sig2)
            ex = -dx * inv_sig2 * exp_term
            ey = -dy * inv_sig2 * exp_term
            wx = wx + v.amplitude * (sp * exp_term + s * ey)
            wy = wy - v.amplitude * s * ex
        return wx, wy

    def streamfunction_grid(
        self, X: NDArray[np.float64], Y: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        Xb, Yb = np.broadcast_arrays(np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64))
        Yc = np.clip(Yb, 0.0, 1.0)
        psi = np.asarray(self._pp_psi(Yc), dtype=np.float64) - self._psi0_offset
        s = np.sin(np.pi * Yc) ** 2
        for v in self.vortices:
            if v.amplitude == 0.0:
                continue
            dx = Xb - v.x_center
            dy = Yc - v.y_center
            inv_sig2 = 1.0 / (v.length_scale * v.length_scale)
            psi = psi + v.amplitude * s * np.exp(-0.5 * (dx * dx + dy * dy) * inv_sig2)
        return psi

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
        Xb, Yb = np.broadcast_arrays(np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64))
        Yc = np.clip(Yb, 0.0, 1.0)
        psi_y = np.asarray(self._pp_w(Yc), dtype=np.float64)
        psi_yy = np.asarray(self._pp_dw(Yc), dtype=np.float64)
        psi_x = np.zeros_like(Xb)
        psi_xx = np.zeros_like(Xb)
        psi_xy = np.zeros_like(Xb)

        s = np.sin(np.pi * Yc) ** 2
        sp = np.pi * np.sin(2.0 * np.pi * Yc)
        spp = 2.0 * (np.pi * np.pi) * np.cos(2.0 * np.pi * Yc)
        for v in self.vortices:
            if v.amplitude == 0.0:
                continue
            dx = Xb - v.x_center
            dy = Yc - v.y_center
            inv_sig2 = 1.0 / (v.length_scale * v.length_scale)
            exp_term = np.exp(-0.5 * (dx * dx + dy * dy) * inv_sig2)
            xi = dx * inv_sig2
            eta = dy * inv_sig2
            ex = -xi * exp_term
            ey = -eta * exp_term
            exx = (xi * xi - inv_sig2) * exp_term
            eyy = (eta * eta - inv_sig2) * exp_term
            exy = xi * eta * exp_term
            A = v.amplitude
            psi_x = psi_x + A * s * ex
            psi_y = psi_y + A * (sp * exp_term + s * ey)
            psi_xx = psi_xx + A * s * exx
            psi_xy = psi_xy + A * (sp * ex + s * exy)
            psi_yy = psi_yy + A * (spp * exp_term + 2.0 * sp * ey + s * eyy)

        return psi_y, -psi_x, psi_xy, psi_yy, -psi_xx, -psi_xy


