"""Exact analytical reference models for free fall to the solar center.

Implements the three closed-form and parametric analytical models:
1. Constant gravitational acceleration: gamma(x) = 1
2. Point-mass approximation: gamma(x) = 1 / x^2
3. Homogeneous-sphere approximation: gamma(x) = x
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import brentq

from src.constants import (
    G_SURFACE,
    METERS_PER_KILOMETER,
    R_SUN,
    SECONDS_PER_MINUTE,
    TAU_SUN,
    V_SUN,
)


@dataclass(frozen=True)
class AnalyticalModelSummary:
    """Reference summary quantities for an analytical free-fall model."""

    key: str
    label: str
    alpha: float
    fall_time_s: float
    fall_time_min: float
    speed_center_w: float
    speed_center_m_s: float
    speed_center_km_s: float
    accel_center_gamma: float
    accel_center_m_s2: float


class ConstantGravityModel:
    """Model 1: Constant gravitational acceleration equal to surface gravity."""

    key: str = "constant"
    label: str = "Constant gravity"
    u0: float = math.sqrt(2.0)
    w_center: float = math.sqrt(2.0)
    gamma_center: float = 1.0

    @staticmethod
    def gamma(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless gravitational acceleration magnitude gamma(x) = 1."""
        if np.ndim(x) == 0:
            return 1.0
        return np.ones_like(np.asarray(x, dtype=float))

    @staticmethod
    def signed_acceleration(x: float) -> float:
        """Smooth ODE right-hand side dw/du = -1 across the origin."""
        return -1.0

    @staticmethod
    def x_of_u(u: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless radial coordinate x(u) = 1 - u^2 / 2."""
        u_arr = np.asarray(u, dtype=float)
        res = 1.0 - 0.5 * (u_arr ** 2)
        return float(res) if np.ndim(u) == 0 else res

    @staticmethod
    def w_of_u(u: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless radial velocity w(u) = -u."""
        u_arr = np.asarray(u, dtype=float)
        res = -u_arr
        return float(res) if np.ndim(u) == 0 else res

    @staticmethod
    def speed_w_of_x(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless speed |w(x)| = sqrt(2(1 - x))."""
        x_arr = np.asarray(x, dtype=float)
        res = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - x_arr)))
        return float(res) if np.ndim(x) == 0 else res

    @staticmethod
    def u_of_x(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless elapsed time u(x) = sqrt(2(1 - x)) to reach x in [0, 1]."""
        x_arr = np.asarray(x, dtype=float)
        res = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - x_arr)))
        return float(res) if np.ndim(x) == 0 else res

    @classmethod
    def summary(cls) -> AnalyticalModelSummary:
        return AnalyticalModelSummary(
            key=cls.key,
            label=cls.label,
            alpha=cls.u0,
            fall_time_s=cls.u0 * TAU_SUN,
            fall_time_min=(cls.u0 * TAU_SUN) / SECONDS_PER_MINUTE,
            speed_center_w=cls.w_center,
            speed_center_m_s=cls.w_center * V_SUN,
            speed_center_km_s=(cls.w_center * V_SUN) / METERS_PER_KILOMETER,
            accel_center_gamma=cls.gamma_center,
            accel_center_m_s2=cls.gamma_center * G_SURFACE,
        )


class PointMassModel:
    """Model 2: Point-mass approximation with M_sun concentrated at r = 0.

    Divergences of acceleration and speed as x -> 0 are preserved explicitly
    as +inf / -inf without artificial regularization.
    """

    key: str = "point_mass"
    label: str = "Point mass"
    u0: float = math.pi / (2.0 * math.sqrt(2.0))
    w_center: float = math.inf
    gamma_center: float = math.inf

    @staticmethod
    def gamma(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless gravitational acceleration gamma(x) = 1 / x^2 (+inf at x=0)."""
        if np.ndim(x) == 0:
            xf = float(x)
            if xf == 0.0:
                return math.inf
            return 1.0 / (xf * xf)
        x_arr = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore"):
            return np.where(x_arr == 0.0, np.inf, 1.0 / (x_arr ** 2))

    @staticmethod
    def signed_acceleration(x: float) -> float:
        """ODE right-hand side dw/du = -1 / x^2 for x > 0."""
        if x <= 0.0:
            return -math.inf
        return -1.0 / (x * x)

    @staticmethod
    def w_of_x(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless radial velocity w(x) = -sqrt(2(1/x - 1)) (-inf at x=0)."""
        if np.ndim(x) == 0:
            xf = float(x)
            if xf == 0.0:
                return -math.inf
            if xf >= 1.0:
                return 0.0
            return -math.sqrt(2.0 * (1.0 / xf - 1.0))
        x_arr = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.where(
                x_arr == 0.0,
                -np.inf,
                -np.sqrt(np.maximum(0.0, 2.0 * (1.0 / x_arr - 1.0))),
            )
        return val

    @classmethod
    def speed_w_of_x(cls, x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless speed |w(x)| = sqrt(2(1/x - 1)) (+inf at x=0)."""
        res = np.abs(cls.w_of_x(x))
        return float(res) if np.ndim(x) == 0 else res

    @staticmethod
    def parametric_trajectory(
        theta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact cycloidal parametric trajectory for theta in [0, pi/2].

        Substitutions:
            x(theta) = cos^2(theta)
            u(theta) = (theta + sin(theta) cos(theta)) / sqrt(2)
            w(theta) = -sqrt(2) tan(theta)
            gamma(theta) = 1 / cos^4(theta)

        Returns:
            Tuple (u, x, w, gamma) as 1D NumPy arrays.
        """
        theta_arr = np.asarray(theta, dtype=float)
        cos_t = np.cos(theta_arr)
        sin_t = np.sin(theta_arr)
        x = np.where(theta_arr >= 0.5 * math.pi, 0.0, cos_t ** 2)
        u = (theta_arr + sin_t * cos_t) / math.sqrt(2.0)
        with np.errstate(divide="ignore"):
            w = np.where(theta_arr >= 0.5 * math.pi, -np.inf, -math.sqrt(2.0) * (sin_t / cos_t))
            gamma = np.where(theta_arr >= 0.5 * math.pi, np.inf, 1.0 / (cos_t ** 4))
        return u, x, w, gamma

    @staticmethod
    def u_of_x(x: np.ndarray | float) -> np.ndarray | float:
        """Exact dimensionless arrival time u(x) using x = cos^2(theta)."""
        if np.ndim(x) == 0:
            xf = float(x)
            if xf <= 0.0:
                return math.pi / (2.0 * math.sqrt(2.0))
            if xf >= 1.0:
                return 0.0
            theta = math.atan2(math.sqrt(1.0 - xf), math.sqrt(xf))
            return (theta + math.sqrt(xf * (1.0 - xf))) / math.sqrt(2.0)
        x_arr = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        theta = np.arctan2(np.sqrt(1.0 - x_arr), np.sqrt(x_arr))
        return (theta + np.sqrt(x_arr * (1.0 - x_arr))) / math.sqrt(2.0)

    @classmethod
    def remaining_time_from_eps(cls, eps: float) -> float:
        """Exact remaining dimensionless fall time from x = eps to x = 0."""
        return cls.u0 - float(cls.u_of_x(eps))

    @classmethod
    def x_of_u(cls, u: np.ndarray | float) -> np.ndarray | float:
        """Invert u(theta) = (theta + sin(theta)cos(theta)) / sqrt(2) for x = cos^2(theta)."""
        scalar = np.ndim(u) == 0
        u_arr = np.atleast_1d(np.asarray(u, dtype=float))
        out = np.empty_like(u_arr)
        for idx, u_val in enumerate(u_arr):
            if u_val <= 0.0:
                out[idx] = 1.0
            elif u_val >= cls.u0:
                out[idx] = 0.0
            else:
                target = math.sqrt(2.0) * float(u_val)
                theta = brentq(
                    lambda th: th + 0.5 * math.sin(2.0 * th) - target,
                    0.0,
                    0.5 * math.pi,
                    xtol=1e-15,
                    rtol=1e-15,
                )
                out[idx] = math.cos(theta) ** 2
        return float(out[0]) if scalar else out

    @classmethod
    def summary(cls) -> AnalyticalModelSummary:
        return AnalyticalModelSummary(
            key=cls.key,
            label=cls.label,
            alpha=cls.u0,
            fall_time_s=cls.u0 * TAU_SUN,
            fall_time_min=(cls.u0 * TAU_SUN) / SECONDS_PER_MINUTE,
            speed_center_w=math.inf,
            speed_center_m_s=math.inf,
            speed_center_km_s=math.inf,
            accel_center_gamma=math.inf,
            accel_center_m_s2=math.inf,
        )


class HomogeneousSphereModel:
    """Model 3: Homogeneous-sphere approximation with uniform solar density."""

    key: str = "homogeneous"
    label: str = "Homogeneous sphere"
    u0: float = 0.5 * math.pi
    w_center: float = 1.0
    gamma_center: float = 0.0

    @staticmethod
    def enclosed_mass(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless enclosed mass fraction m(x) = x^3."""
        x_arr = np.asarray(x, dtype=float)
        res = x_arr ** 3
        return float(res) if np.ndim(x) == 0 else res

    @staticmethod
    def gamma(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless gravitational acceleration magnitude gamma(x) = x."""
        x_arr = np.asarray(x, dtype=float)
        res = np.abs(x_arr)
        return float(res) if np.ndim(x) == 0 else res

    @staticmethod
    def signed_acceleration(x: float) -> float:
        """Odd regular ODE right-hand side dw/du = -x."""
        return -float(x)

    @staticmethod
    def x_of_u(u: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless radial coordinate x(u) = cos(u)."""
        u_arr = np.asarray(u, dtype=float)
        res = np.cos(u_arr)
        return float(res) if np.ndim(u) == 0 else res

    @staticmethod
    def w_of_u(u: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless radial velocity w(u) = -sin(u)."""
        u_arr = np.asarray(u, dtype=float)
        res = -np.sin(u_arr)
        return float(res) if np.ndim(u) == 0 else res

    @staticmethod
    def speed_w_of_x(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless speed |w(x)| = sqrt(1 - x^2)."""
        x_arr = np.asarray(x, dtype=float)
        res = np.sqrt(np.maximum(0.0, 1.0 - (x_arr ** 2)))
        return float(res) if np.ndim(x) == 0 else res

    @staticmethod
    def u_of_x(x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless arrival time u(x) = arccos(x) for x in [0, 1]."""
        x_arr = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        res = np.arccos(x_arr)
        return float(res) if np.ndim(x) == 0 else res

    @classmethod
    def summary(cls) -> AnalyticalModelSummary:
        return AnalyticalModelSummary(
            key=cls.key,
            label=cls.label,
            alpha=cls.u0,
            fall_time_s=cls.u0 * TAU_SUN,
            fall_time_min=(cls.u0 * TAU_SUN) / SECONDS_PER_MINUTE,
            speed_center_w=cls.w_center,
            speed_center_m_s=cls.w_center * V_SUN,
            speed_center_km_s=(cls.w_center * V_SUN) / METERS_PER_KILOMETER,
            accel_center_gamma=cls.gamma_center,
            accel_center_m_s2=cls.gamma_center * G_SURFACE,
        )


def convert_dimensionless_trajectory_to_si(
    u: np.ndarray,
    x: np.ndarray,
    w: np.ndarray,
    gamma: np.ndarray,
) -> dict[str, np.ndarray]:
    """Convert dimensionless trajectory arrays (u, x, w, gamma) to physical units."""
    t_s = u * TAU_SUN
    t_min = t_s / SECONDS_PER_MINUTE
    r_m = x * R_SUN
    v_m_s = np.abs(w) * V_SUN
    v_km_s = v_m_s / METERS_PER_KILOMETER
    vr_m_s = w * V_SUN
    g_m_s2 = gamma * G_SURFACE
    return {
        "u": u,
        "x": x,
        "w": w,
        "gamma": gamma,
        "t_s": t_s,
        "t_min": t_min,
        "r_m": r_m,
        "vr_m_s": vr_m_s,
        "speed_m_s": v_m_s,
        "speed_km_s": v_km_s,
        "g_m_s2": g_m_s2,
    }
