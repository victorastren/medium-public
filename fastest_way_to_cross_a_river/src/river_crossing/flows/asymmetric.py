"""Asymmetric Beta longitudinal current model M3b with optional near-bank regularization (Task P3-1)."""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betaln

from ..models import ArrayOrFloat, CriticalPeakClassification, LongitudinalFlow


def _f_reg(z: NDArray[np.float64], p: float, eps: float) -> NDArray[np.float64]:
    """Regularized bank factor f_{p,eps}(z) = (z + eps)^p - eps^p for p > 0, and 1 for p == 0."""
    if p == 0.0:
        return np.ones_like(z, dtype=np.float64)
    if eps == 0.0:
        return np.power(np.maximum(0.0, z), p)
    return np.power(np.maximum(0.0, z) + eps, p) - (eps ** p)


def _df_reg(z: NDArray[np.float64], p: float, eps: float) -> NDArray[np.float64]:
    """Exact derivative f'_{p,eps}(z) = p (z + eps)^{p - 1} for p > 0, and 0 for p == 0."""
    if p == 0.0:
        return np.zeros_like(z, dtype=np.float64)
    return p * np.power(np.maximum(0.0, z) + eps, p - 1.0)


def _f_reg_scalar(z: float, p: float, eps: float) -> float:
    if p == 0.0:
        return 1.0
    z_pos = max(0.0, z)
    if eps == 0.0:
        return z_pos ** p
    return ((z_pos + eps) ** p) - (eps ** p)


def _df_reg_scalar(z: float, p: float, eps: float) -> float:
    if p == 0.0:
        return 0.0
    return p * ((max(0.0, z) + eps) ** (p - 1.0))


class AsymmetricBetaLongitudinalFlow(LongitudinalFlow):
    """Model M3b: Asymmetric Beta longitudinal velocity profile on y in [0, L] (Section 4).

    Unregularized (reg_eps == 0):
        u_{a,b}(y) = [U / B(a + 1, b + 1)] (y / L)^a (1 - y / L)^b.

    Product-regularized (reg_eps > 0, Section 4.5):
        u_{a,b,eps}(y) = C_eps * f_{a,eps}(y / L) * f_{b,eps}(1 - y / L),
        f_{p,eps}(z) = (z + eps)^p - eps^p (for p > 0), f_{0,eps}(z) = 1,
        normalized so (1 / L) int_0^L u_{a,b,eps}(y) dy == U.

    Includes special cases:
      - a = b = 0: Uniform current (M1)
      - a = b = 1, reg_eps = 0: Parabolic current (M2)
      - a = b = p, reg_eps = 0: Symmetric generalized current (M3)
    """

    def __init__(
        self,
        river_width: float,
        mean_speed: float,
        exponent_a: float,
        exponent_b: float,
        reg_eps: float = 0.0,
    ) -> None:
        if river_width <= 0.0 or not math.isfinite(river_width):
            raise ValueError(f"river_width must be positive and finite, got {river_width}.")
        if mean_speed < 0.0 or not math.isfinite(mean_speed):
            raise ValueError(f"mean_speed U must be nonnegative and finite, got {mean_speed}.")
        if exponent_a < 0.0 or not math.isfinite(exponent_a):
            raise ValueError(f"exponent_a must be nonnegative and finite, got {exponent_a}.")
        if exponent_b < 0.0 or not math.isfinite(exponent_b):
            raise ValueError(f"exponent_b must be nonnegative and finite, got {exponent_b}.")
        if reg_eps < 0.0 or not math.isfinite(reg_eps):
            raise ValueError(f"reg_eps must be nonnegative and finite, got {reg_eps}.")

        self._river_width = float(river_width)
        self._mean_speed = float(mean_speed)
        self._a = float(exponent_a)
        self._b = float(exponent_b)
        self._reg_eps = float(reg_eps)

        a = self._a
        b = self._b
        eps = self._reg_eps

        if eps == 0.0:
            log_beta = float(betaln(a + 1.0, b + 1.0))
            self._inv_shape_integral = math.exp(-log_beta)
            self._norm_const = self._mean_speed * self._inv_shape_integral

            if a == 0.0 and b == 0.0:
                self._peak_loc = 0.5
                self._ku = 1.0
                self._min_shape = 1.0
            elif a == 0.0:
                self._peak_loc = 0.0
                self._ku = b + 1.0
                self._min_shape = 0.0
            elif b == 0.0:
                self._peak_loc = 1.0
                self._ku = a + 1.0
                self._min_shape = 0.0
            else:
                self._peak_loc = a / (a + b)
                log_peak_shape = (
                    a * math.log(a)
                    + b * math.log(b)
                    - (a + b) * math.log(a + b)
                    - log_beta
                )
                self._ku = math.exp(log_peak_shape)
                self._min_shape = 0.0

            self._centroid = (a + 1.0) / (a + b + 2.0)
            log_ratio = float(betaln(2.0 * a + 1.0, 2.0 * b + 1.0)) - 2.0 * log_beta
            self._cv = math.sqrt(max(0.0, math.exp(log_ratio) - 1.0))
        else:
            def _shape_alpha(alpha: float) -> tuple[float, float, float]:
                sh = math.sin(0.5 * alpha)
                ch = math.cos(0.5 * alpha)
                Y0 = sh * sh
                Y1 = ch * ch
                dY = sh * ch
                g = _f_reg_scalar(Y0, a, eps) * _f_reg_scalar(Y1, b, eps)
                return g, Y0, dY

            i0, _ = quad(
                lambda al: _shape_alpha(al)[0] * _shape_alpha(al)[2],
                0.0,
                math.pi,
                epsabs=1e-14,
                epsrel=1e-14,
                limit=250,
            )
            # Exploit exact reflection identity I_1(a,b) + I_1(b,a) = I_0 for machine-symmetric centroid
            i1_diff, _ = quad(
                lambda al: (2.0 * _shape_alpha(al)[1] - 1.0)
                * _shape_alpha(al)[0]
                * _shape_alpha(al)[2],
                0.0,
                math.pi,
                epsabs=1e-14,
                epsrel=1e-14,
                limit=250,
            )
            i2, _ = quad(
                lambda al: (_shape_alpha(al)[0] ** 2) * _shape_alpha(al)[2],
                0.0,
                math.pi,
                epsabs=1e-14,
                epsrel=1e-14,
                limit=250,
            )
            self._inv_shape_integral = 1.0 / float(i0)
            self._norm_const = self._mean_speed * self._inv_shape_integral
            self._centroid = 0.5 + 0.5 * float(i1_diff) / float(i0)
            self._cv = math.sqrt(max(0.0, float(i2) / (float(i0) * float(i0)) - 1.0))

            if a == 0.0 and b == 0.0:
                self._peak_loc = 0.5
                self._ku = 1.0
                self._min_shape = 1.0
            elif a == 0.0:
                self._peak_loc = 0.0
                g_max = _f_reg_scalar(1.0, b, eps)
                self._ku = g_max * self._inv_shape_integral
                self._min_shape = 0.0
            elif b == 0.0:
                self._peak_loc = 1.0
                g_max = _f_reg_scalar(1.0, a, eps)
                self._ku = g_max * self._inv_shape_integral
                self._min_shape = 0.0
            elif abs(a - b) <= 1e-15:
                self._peak_loc = 0.5
                g_max = _f_reg_scalar(0.5, a, eps) * _f_reg_scalar(0.5, b, eps)
                self._ku = g_max * self._inv_shape_integral
                self._min_shape = 0.0
            else:
                # Strict log-concavity of f_{p,eps} guarantees a unique interior root of dg/dY = 0
                def _dg_sym(delta: float) -> float:
                    # delta = Y - 0.5 in [-0.5, 0.5] preserves exact reflection symmetry
                    Y0 = 0.5 + delta
                    Y1 = 0.5 - delta
                    fa = _f_reg_scalar(Y0, a, eps)
                    fb = _f_reg_scalar(Y1, b, eps)
                    dfa = _df_reg_scalar(Y0, a, eps)
                    dfb = _df_reg_scalar(Y1, b, eps)
                    return dfa * fb - fa * dfb

                delta_star = float(brentq(_dg_sym, -0.5, 0.5, xtol=1e-15, rtol=1e-15))
                self._peak_loc = 0.5 + delta_star
                g_max = _f_reg_scalar(0.5 + delta_star, a, eps) * _f_reg_scalar(
                    0.5 - delta_star, b, eps
                )
                self._ku = g_max * self._inv_shape_integral
                self._min_shape = 0.0

    @property
    def river_width(self) -> float:
        return self._river_width

    @property
    def mean_speed(self) -> float:
        return self._mean_speed

    @property
    def exponent_a(self) -> float:
        return self._a

    @property
    def exponent_b(self) -> float:
        return self._b

    @property
    def reg_eps(self) -> float:
        return self._reg_eps

    @property
    def normalization_constant(self) -> float:
        """Scale prefactor C_{a,b} (or C_eps when reg_eps > 0) [m/s]."""
        return self._norm_const

    @property
    def peak_location(self) -> float:
        """Dimensionless transverse coordinate Y_max in [0, 1] of maximum velocity."""
        return self._peak_loc

    @property
    def peak_to_mean_ratio(self) -> float:
        """Dimensionless shape factor K_u = u_max / U."""
        return self._ku

    @property
    def velocity_centroid(self) -> float:
        """Dimensionless velocity-weighted centroid Y_c = int_0^1 Y w(Y) dY / int_0^1 w(Y) dY."""
        return self._centroid

    @property
    def coefficient_of_variation(self) -> float:
        """Dimensionless transverse velocity standard deviation divided by mean CV_u."""
        return self._cv

    @property
    def shape_scale_s(self) -> float:
        """Overall exponent scale s = (a + b) / 2 (Section 5.5)."""
        return 0.5 * (self._a + self._b)

    @property
    def asymmetry_eta(self) -> float:
        """Asymmetry index eta = (a - b) / (a + b) in [-1, 1] (0 when a = b = 0)."""
        denom = self._a + self._b
        if denom == 0.0:
            return 0.0
        return (self._a - self._b) / denom

    def velocity_barycentric(
        self, y_from_0: ArrayOrFloat, y_from_L: ArrayOrFloat
    ) -> ArrayOrFloat:
        """Evaluate u(y) directly from distances y and (L - y) to avoid cancellation near y = L."""
        is_scalar = np.ndim(y_from_0) == 0 and np.ndim(y_from_L) == 0
        if self._mean_speed == 0.0:
            if is_scalar:
                return 0.0
            b0, _ = np.broadcast_arrays(
                np.asarray(y_from_0, dtype=np.float64),
                np.asarray(y_from_L, dtype=np.float64),
            )
            return np.zeros_like(b0, dtype=np.float64)

        L = self._river_width
        Y0 = np.clip(np.asarray(y_from_0, dtype=np.float64) / L, 0.0, 1.0)
        Y1 = np.clip(np.asarray(y_from_L, dtype=np.float64) / L, 0.0, 1.0)

        fa = _f_reg(Y0, self._a, self._reg_eps)
        fb = _f_reg(Y1, self._b, self._reg_eps)
        val = self._norm_const * fa * fb
        if is_scalar:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        L = self._river_width
        y_arr = np.clip(np.asarray(y, dtype=np.float64), 0.0, L)
        val = self.velocity_barycentric(y_arr, L - y_arr)
        if np.ndim(y) == 0:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        """Evaluate du/dy [1/s] directly from differentiated power factors without 0 * inf products."""
        is_scalar = np.ndim(y) == 0
        L = self._river_width
        y_arr = np.clip(np.asarray(y, dtype=np.float64), 0.0, L)

        if self._mean_speed == 0.0 or (self._a == 0.0 and self._b == 0.0):
            if is_scalar:
                return 0.0
            return np.zeros_like(y_arr, dtype=np.float64)

        Y0 = np.clip(y_arr / L, 0.0, 1.0)
        Y1 = np.clip((L - y_arr) / L, 0.0, 1.0)
        a = self._a
        b = self._b
        eps = self._reg_eps
        pref = self._norm_const / L

        if eps > 0.0:
            fa = _f_reg(Y0, a, eps)
            fb = _f_reg(Y1, b, eps)
            dfa = _df_reg(Y0, a, eps)
            dfb = _df_reg(Y1, b, eps)
            out = pref * (dfa * fb - fa * dfb)
            return float(out) if is_scalar else np.asarray(out, dtype=np.float64)

        # Unregularized direct power evaluation avoiding indeterminate 0 * inf at Y0=0 or Y1=0
        Y0_b = np.atleast_1d(Y0)
        Y1_b = np.atleast_1d(Y1)

        # Term 1: a * Y0^{a-1} * Y1^b
        if a == 0.0:
            t1 = np.zeros_like(Y0_b)
        elif a == 1.0:
            t1 = np.ones_like(Y1_b) if b == 0.0 else np.power(Y1_b, b)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                pow_y0 = np.power(Y0_b, a - 1.0)
            pow_y1 = np.ones_like(Y1_b) if b == 0.0 else np.power(Y1_b, b)
            t1 = np.where(
                (Y1_b == 0.0) & (b > 0.0),
                0.0,
                a * pow_y0 * pow_y1,
            )
            if a > 1.0:
                t1 = np.where(Y0_b == 0.0, 0.0, t1)
            else:
                # 0 < a < 1: at Y0 == 0 (where Y1 == 1 > 0), derivative is +inf
                t1 = np.where(Y0_b == 0.0, np.inf, t1)

        # Term 2: b * Y0^a * Y1^{b-1}
        if b == 0.0:
            t2 = np.zeros_like(Y1_b)
        elif b == 1.0:
            t2 = np.ones_like(Y0_b) if a == 0.0 else np.power(Y0_b, a)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                pow_y1_m = np.power(Y1_b, b - 1.0)
            pow_y0_a = np.ones_like(Y0_b) if a == 0.0 else np.power(Y0_b, a)
            t2 = np.where(
                (Y0_b == 0.0) & (a > 0.0),
                0.0,
                b * pow_y0_a * pow_y1_m,
            )
            if b > 1.0:
                t2 = np.where(Y1_b == 0.0, 0.0, t2)
            else:
                # 0 < b < 1: at Y1 == 0 (where Y0 == 1 > 0), term 2 is +inf -> du/dy = -inf
                t2 = np.where(Y1_b == 0.0, np.inf, t2)

        out_arr = pref * (t1 - t2)
        if is_scalar:
            return float(out_arr[0])
        return out_arr.reshape(y_arr.shape)

    def mean_velocity(self) -> float:
        return self._mean_speed

    def max_velocity(self) -> float:
        return self._mean_speed * self._ku

    def min_velocity(self) -> float:
        return self._mean_speed * self._min_shape

    def critical_peak_classification(self) -> CriticalPeakClassification:
        if self._mean_speed == 0.0 or (self._a == 0.0 and self._b == 0.0):
            return CriticalPeakClassification.CONSTANT_PLATEAU
        if self._a > 0.0 and self._b > 0.0:
            # Interior smooth local maximum has u'(y_max) = 0 and u''(y_max) < 0 -> quadratic (alpha = 2)
            return CriticalPeakClassification.SMOOTH_EXPONENT_GE_2
        # Boundary maximum when one exponent is 0 and the other is p > 0:
        # Near the nonzero bank (e.g. a=0, b>0 at Y=0), 1 - u/u_max = 1 - (1 - Y)^b ~ b Y (alpha = 1 < 2)!
        return CriticalPeakClassification.SHARP_CUSP_EXPONENT_LT_2

