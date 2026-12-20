"""Empirical longitudinal velocity profile models compatible with Phase 1 solvers (Task 2.11)."""

from __future__ import annotations

import math
from typing import Literal
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.interpolate import CubicSpline, PPoly, PchipInterpolator
from scipy.optimize import minimize_scalar

from ..models import ArrayOrFloat, CriticalPeakClassification, LongitudinalFlow

InterpolationMethod = Literal["linear", "pchip", "cubic"]


def _ppoly_candidate_points_in_interval(
    ppoly: PPoly,
    y_min: float,
    y_max: float,
) -> NDArray[np.float64]:
    """Return all knots and exact analytical derivative roots of a cubic PPoly in [y_min, y_max]."""
    breaks = ppoly.x
    coeffs = ppoly.c  # shape (4, n_segments) for cubic PPoly
    n_seg = coeffs.shape[1]

    candidates: list[float] = [float(y_min), float(y_max)]
    for m in range(n_seg):
        x0 = float(breaks[m])
        x1 = float(breaks[m + 1])
        if x1 < y_min - 1e-15 or x0 > y_max + 1e-15:
            continue
        if y_min <= x0 <= y_max:
            candidates.append(x0)
        if y_min <= x1 <= y_max:
            candidates.append(x1)

        h = x1 - x0
        c0 = float(coeffs[0, m])
        c1 = float(coeffs[1, m])
        c2 = float(coeffs[2, m])

        # Solve p'(s) = 3 c0 s^2 + 2 c1 s + c2 = 0 for s in (0, h)
        a_q = 3.0 * c0
        b_q = 2.0 * c1
        roots_s: list[float] = []
        if abs(a_q) <= 1e-15 * (abs(b_q) + abs(c2) + 1.0):
            if abs(b_q) > 1e-15:
                roots_s.append(-c2 / b_q)
        else:
            disc = b_q * b_q - 4.0 * a_q * c2
            if disc >= 0.0:
                sqrt_d = math.sqrt(disc)
                roots_s.append((-b_q - sqrt_d) / (2.0 * a_q))
                roots_s.append((-b_q + sqrt_d) / (2.0 * a_q))

        for s in roots_s:
            if 0.0 < s < h:
                y_cand = x0 + s
                if y_min <= y_cand <= y_max:
                    candidates.append(y_cand)

    return np.unique(np.asarray(candidates, dtype=np.float64))


def _classify_ppoly_critical_peaks(
    ppoly: PPoly,
    y_min: float,
    y_max: float,
    candidates: NDArray[np.float64],
    u_cand: NDArray[np.float64],
) -> CriticalPeakClassification:
    """Determine singular straight-crossing convergence from exact cubic PPoly structure (Section 2.11.4)."""
    u_abs_max = float(np.max(np.abs(u_cand)))
    if u_abs_max <= 1e-15:
        return CriticalPeakClassification.CONSTANT_PLATEAU

    tol_u = 1e-12 * max(1.0, u_abs_max)
    breaks = ppoly.x
    coeffs = ppoly.c
    n_seg = coeffs.shape[1]

    # 1. Check for any constant critical segment on [y_min, y_max]
    for m in range(n_seg):
        x0 = float(breaks[m])
        x1 = float(breaks[m + 1])
        seg_lo = max(x0, y_min)
        seg_hi = min(x1, y_max)
        if seg_hi - seg_lo <= 1e-14:
            continue
        c0, c1, c2, c3 = (
            float(coeffs[0, m]),
            float(coeffs[1, m]),
            float(coeffs[2, m]),
            float(coeffs[3, m]),
        )
        if (
            abs(c0) <= 1e-14
            and abs(c1) <= 1e-14
            and abs(c2) <= 1e-14
            and abs(abs(c3) - u_abs_max) <= tol_u
        ):
            return CriticalPeakClassification.CONSTANT_PLATEAU

    # 2. Check all candidate locations attaining |u| == u_abs_max
    dp = ppoly.derivative(1)
    crit_pts = candidates[np.abs(np.abs(u_cand) - u_abs_max) <= tol_u]
    span = y_max - y_min
    end_tol = 1e-12 * max(1.0, span)

    for yc in crit_pts:
        yc_f = float(yc)
        is_left_end = abs(yc_f - y_min) <= end_tol
        is_right_end = abs(yc_f - y_max) <= end_tol
        slope = abs(float(dp(yc_f)))
        if not (is_left_end or is_right_end):
            # Any interior global maximum of a C^1 cubic interpolant has u'(y_c) = 0 -> alpha >= 2
            return CriticalPeakClassification.SMOOTH_EXPONENT_GE_2
        if slope <= 1e-11 * max(1.0, u_abs_max / max(span, 1e-12)):
            # Domain endpoint with zero one-sided slope -> alpha >= 2
            return CriticalPeakClassification.SMOOTH_EXPONENT_GE_2

    return CriticalPeakClassification.SHARP_CUSP_EXPONENT_LT_2


def _classify_linear_critical_peaks(
    y_knots: NDArray[np.float64],
    u_knots: NDArray[np.float64],
) -> CriticalPeakClassification:
    """Determine singular straight-crossing convergence for piecewise-linear profiles (Section 2.11.4)."""
    u_abs = np.abs(u_knots)
    u_abs_max = float(np.max(u_abs))
    if u_abs_max <= 1e-15:
        return CriticalPeakClassification.CONSTANT_PLATEAU

    tol_u = 1e-12 * max(1.0, u_abs_max)
    # Check if any adjacent pair of knots forms a constant critical plateau
    for m in range(y_knots.size - 1):
        if y_knots[m + 1] - y_knots[m] <= 1e-14:
            continue
        if (
            abs(u_abs[m] - u_abs_max) <= tol_u
            and abs(u_abs[m + 1] - u_abs_max) <= tol_u
            and (u_knots[m] * u_knots[m + 1] >= 0.0)
        ):
            return CriticalPeakClassification.CONSTANT_PLATEAU

    # Isolated piecewise-linear maxima have nonzero left/right slopes (alpha = 1 < 2)
    return CriticalPeakClassification.SHARP_CUSP_EXPONENT_LT_2


class EmpiricalLongitudinalFlow(LongitudinalFlow):
    """Empirical 1D longitudinal velocity profile u(y) on y in [0, L] (Section 2.11.1-2.11.4).

    Supports shape-preserving cubic Hermite ('pchip'), piecewise-linear ('linear'),
    and natural cubic spline ('cubic') interpolation, with exact polynomial integration,
    exact analytical extrema, and exact polynomial critical-peak classification.
    """

    def __init__(
        self,
        y_m: NDArray[np.float64],
        velocity_m_s: NDArray[np.float64],
        interpolation: InterpolationMethod = "pchip",
    ) -> None:
        y_arr = np.asarray(y_m, dtype=np.float64)
        u_arr = np.asarray(velocity_m_s, dtype=np.float64)
        if y_arr.ndim != 1 or u_arr.ndim != 1 or y_arr.size != u_arr.size:
            raise ValueError("y_m and velocity_m_s must be 1D arrays of equal length.")
        if y_arr.size < 2:
            raise ValueError("At least two spatial knots are required.")
        if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(u_arr))):
            raise ValueError("All y_m and velocity_m_s values must be finite.")
        if abs(float(y_arr[0])) > 1e-10:
            raise ValueError(
                f"Coordinates y_m must already be translated to [0, L] with y_m[0]=0, got {y_arr[0]}."
            )
        if np.any(np.diff(y_arr) <= 0.0):
            raise ValueError("Coordinates y_m must be strictly increasing.")

        y_arr = y_arr.copy()
        y_arr[0] = 0.0
        L = float(y_arr[-1])
        if L <= 0.0:
            raise ValueError(f"Domain width L = y_m[-1] must be positive, got {L}.")

        if interpolation not in ("linear", "pchip", "cubic"):
            raise ValueError(
                f"interpolation must be 'linear', 'pchip', or 'cubic', got '{interpolation}'."
            )
        if interpolation == "cubic" and y_arr.size < 3:
            interpolation = "linear"

        self._y = y_arr
        self._u = u_arr.copy()
        self._L = L
        self._interpolation: InterpolationMethod = interpolation

        if interpolation == "linear":
            slopes = np.diff(self._u) / np.diff(self._y)
            self._slopes = slopes
            self._ppoly: PPoly | None = None
            self._dppoly: PPoly | None = None
            self._mean_u = float(np.trapezoid(self._u, self._y) / self._L)
            self._max_u = float(np.max(self._u))
            self._min_u = float(np.min(self._u))
            self._peak_class = _classify_linear_critical_peaks(self._y, self._u)
        else:
            if interpolation == "pchip":
                pp = PchipInterpolator(self._y, self._u, extrapolate=True)
            else:
                pp = CubicSpline(self._y, self._u, bc_type="natural", extrapolate=True)
            self._slopes = np.empty(0, dtype=np.float64)
            self._ppoly = pp
            self._dppoly = pp.derivative(1)
            self._mean_u = float(pp.integrate(0.0, self._L) / self._L)

            cands = _ppoly_candidate_points_in_interval(pp, 0.0, self._L)
            u_cands = np.asarray(pp(cands), dtype=np.float64)
            self._max_u = float(np.max(u_cands))
            self._min_u = float(np.min(u_cands))
            self._peak_class = _classify_ppoly_critical_peaks(pp, 0.0, self._L, cands, u_cands)

    @property
    def river_width(self) -> float:
        return self._L

    @property
    def knots_y(self) -> NDArray[np.float64]:
        return self._y.copy()

    @property
    def knots_velocity(self) -> NDArray[np.float64]:
        return self._u.copy()

    @property
    def interpolation(self) -> InterpolationMethod:
        return self._interpolation

    @property
    def ppoly(self) -> PPoly | None:
        return self._ppoly

    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        y_clamped = np.clip(np.asarray(y, dtype=np.float64), 0.0, self._L)
        if self._ppoly is None:
            val = np.interp(y_clamped, self._y, self._u)
        else:
            val = self._ppoly(y_clamped)
        if np.ndim(y) == 0:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def velocity_barycentric(
        self, y_from_0: ArrayOrFloat, y_from_L: ArrayOrFloat
    ) -> ArrayOrFloat:
        y0 = np.asarray(y_from_0, dtype=np.float64)
        y1 = np.asarray(y_from_L, dtype=np.float64)
        # Use L - y1 when closer to right bank y = L so near-bank distance is preserved without cancellation
        y_eval = np.where(y0 <= 0.5 * self._L, y0, self._L - y1)
        val = self.velocity(y_eval)
        if np.ndim(y_from_0) == 0 and np.ndim(y_from_L) == 0:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        y_clamped = np.clip(np.asarray(y, dtype=np.float64), 0.0, self._L)
        if self._dppoly is None:
            idx = np.clip(
                np.searchsorted(self._y, y_clamped, side="right") - 1,
                0,
                self._slopes.size - 1,
            )
            val = self._slopes[idx]
        else:
            val = self._dppoly(y_clamped)
        if np.ndim(y) == 0:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def mean_velocity(self) -> float:
        return self._mean_u

    def max_velocity(self) -> float:
        return self._max_u

    def min_velocity(self) -> float:
        return self._min_u

    def max_abs_shear(self) -> float:
        """Return max_{y in [0, L]} |u'(y)| [1/s]."""
        if self._dppoly is None:
            return float(np.max(np.abs(self._slopes)))
        # Derivative of cubic PPoly is quadratic; its extrema lie at knots or d^2p/dy^2 == 0
        breaks = self._ppoly.x  # type: ignore[union-attr]
        coeffs = self._ppoly.c  # type: ignore[union-attr]
        pts: list[float] = list(map(float, breaks))
        for m in range(coeffs.shape[1]):
            c0 = float(coeffs[0, m])
            c1 = float(coeffs[1, m])
            h = float(breaks[m + 1] - breaks[m])
            if abs(c0) > 1e-15:
                s_inflect = -c1 / (3.0 * c0)
                if 0.0 < s_inflect < h:
                    pts.append(float(breaks[m]) + s_inflect)
        return float(np.max(np.abs(self._dppoly(np.asarray(pts, dtype=np.float64)))))

    def critical_peak_classification(self) -> CriticalPeakClassification:
        return self._peak_class


class RestrictedLongitudinalFlow(LongitudinalFlow):
    """Subdomain adapter representing u_tilde(y_tilde) = u(y_min + y_tilde) on [0, y_max - y_min] (Section 2.11.5)."""

    def __init__(
        self,
        profile: LongitudinalFlow,
        y_min: float,
        y_max: float,
    ) -> None:
        if not (math.isfinite(y_min) and math.isfinite(y_max)):
            raise ValueError(f"y_min and y_max must be finite, got ({y_min}, {y_max}).")
        L_orig = profile.river_width
        if y_min < -1e-12 or y_max > L_orig + 1e-12 or y_max <= y_min:
            raise ValueError(
                f"Require 0 <= y_min < y_max <= {L_orig}, got [{y_min}, {y_max}]."
            )

        self.base_profile = profile
        self.y_min = max(0.0, float(y_min))
        self.y_max = min(L_orig, float(y_max))
        self._L = self.y_max - self.y_min
        if self._L <= 0.0:
            raise ValueError("Restricted navigable width y_max - y_min must be positive.")

        if isinstance(profile, EmpiricalLongitudinalFlow):
            if profile.ppoly is not None:
                pp = profile.ppoly
                self._mean_u = float(pp.integrate(self.y_min, self.y_max) / self._L)
                cands = _ppoly_candidate_points_in_interval(pp, self.y_min, self.y_max)
                u_cands = np.asarray(pp(cands), dtype=np.float64)
                self._max_u = float(np.max(u_cands))
                self._min_u = float(np.min(u_cands))
                self._peak_class = _classify_ppoly_critical_peaks(
                    pp, self.y_min, self.y_max, cands, u_cands
                )
            else:
                yk = profile.knots_y
                inside = yk[(yk > self.y_min) & (yk < self.y_max)]
                y_sub = np.unique(np.concatenate([[self.y_min], inside, [self.y_max]]))
                u_sub = np.asarray(profile.velocity(y_sub), dtype=np.float64)
                self._mean_u = float(np.trapezoid(u_sub, y_sub) / self._L)
                self._max_u = float(np.max(u_sub))
                self._min_u = float(np.min(u_sub))
                self._peak_class = _classify_linear_critical_peaks(y_sub - self.y_min, u_sub)
        else:
            integral, _ = quad(
                lambda y: float(profile.velocity(y)),
                self.y_min,
                self.y_max,
                epsabs=1e-12,
                epsrel=1e-12,
                limit=200,
            )
            self._mean_u = float(integral / self._L)

            grid = np.linspace(self.y_min, self.y_max, 501, dtype=np.float64)
            u_grid = np.asarray(profile.velocity(grid), dtype=np.float64)
            cand_vals: list[float] = [float(u_grid[0]), float(u_grid[-1]), float(np.max(u_grid)), float(np.min(u_grid))]
            cand_locs: list[float] = [self.y_min, self.y_max]

            # Refine interior local extrema
            for k in range(1, grid.size - 1):
                if (u_grid[k] >= u_grid[k - 1] and u_grid[k] >= u_grid[k + 1]) or (
                    u_grid[k] <= u_grid[k - 1] and u_grid[k] <= u_grid[k + 1]
                ):
                    for sgn in (-1.0, 1.0):
                        opt = minimize_scalar(
                            lambda y, s=sgn: s * float(profile.velocity(y)),
                            bounds=(float(grid[k - 1]), float(grid[k + 1])),
                            method="bounded",
                            options={"xatol": 1e-13},
                        )
                        y_opt = float(opt.x)
                        cand_locs.append(y_opt)
                        cand_vals.append(float(profile.velocity(y_opt)))

            self._max_u = float(max(cand_vals))
            self._min_u = float(min(cand_vals))

            # Classify restricted analytical peak
            base_cls = profile.critical_peak_classification()
            u_abs_max = max(abs(self._max_u), abs(self._min_u))
            if base_cls == CriticalPeakClassification.CONSTANT_PLATEAU or u_abs_max <= 1e-15:
                self._peak_class = CriticalPeakClassification.CONSTANT_PLATEAU
            else:
                tol_u = 1e-11 * max(1.0, u_abs_max)
                end_only = True
                for yl in cand_locs:
                    if abs(abs(float(profile.velocity(yl))) - u_abs_max) <= tol_u:
                        if (yl - self.y_min) > 1e-9 * self._L and (self.y_max - yl) > 1e-9 * self._L:
                            end_only = False
                            break
                if end_only:
                    # Endpoint maximum with nonzero finite slope is integrable (alpha = 1)
                    end_slopes_ok = True
                    for y_end in (self.y_min, self.y_max):
                        if abs(abs(float(profile.velocity(y_end))) - u_abs_max) <= tol_u:
                            sl = abs(float(profile.derivative(y_end)))
                            if not math.isfinite(sl) or sl <= 1e-11:
                                end_slopes_ok = False
                    self._peak_class = (
                        CriticalPeakClassification.SHARP_CUSP_EXPONENT_LT_2
                        if end_slopes_ok
                        else base_cls
                    )
                else:
                    self._peak_class = base_cls

    @property
    def river_width(self) -> float:
        return self._L

    def velocity(self, y: ArrayOrFloat) -> ArrayOrFloat:
        y_clamped = np.clip(np.asarray(y, dtype=np.float64), 0.0, self._L)
        val = self.base_profile.velocity(self.y_min + y_clamped)
        if np.ndim(y) == 0:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def velocity_barycentric(
        self, y_from_0: ArrayOrFloat, y_from_L: ArrayOrFloat
    ) -> ArrayOrFloat:
        y0 = np.asarray(y_from_0, dtype=np.float64)
        y1 = np.asarray(y_from_L, dtype=np.float64)
        right_margin = self.base_profile.river_width - self.y_max
        val = self.base_profile.velocity_barycentric(self.y_min + y0, right_margin + y1)
        if np.ndim(y_from_0) == 0 and np.ndim(y_from_L) == 0:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def derivative(self, y: ArrayOrFloat) -> ArrayOrFloat:
        y_clamped = np.clip(np.asarray(y, dtype=np.float64), 0.0, self._L)
        val = self.base_profile.derivative(self.y_min + y_clamped)
        if np.ndim(y) == 0:
            return float(val)
        return np.asarray(val, dtype=np.float64)

    def mean_velocity(self) -> float:
        return self._mean_u

    def max_velocity(self) -> float:
        return self._max_u

    def min_velocity(self) -> float:
        return self._min_u

    def critical_peak_classification(self) -> CriticalPeakClassification:
        return self._peak_class

