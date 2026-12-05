"""Independent fall-time and speed calculation via mechanical energy conservation.

Evaluates the dimensionless speed and regularized fall-time integrals:
    (1/2) w^2(x) = int_x^1 gamma(s) ds
    u_0 = int_0^1 [ 2z / sqrt(2 int_{1-z^2}^1 gamma(s) ds) ] dz   (x = 1 - z^2)

Near the surface (x -> 1, z -> 0), exact polynomial Taylor expansion (for pure
PPoly profiles) or z^2-factored 16-point Gauss-Legendre quadrature on the smooth
outer subinterval [x_N, 1] eliminates subtraction cancellation in Phi(1) - Phi(x)
and analytically cancels the 0/0 surface singularity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.interpolate import PPoly

from src.constants import METERS_PER_KILOMETER, SECONDS_PER_MINUTE, TAU_SUN, V_SUN
from src.solar_model import SolarGravityProfile

_GL_NODES, _GL_WEIGHTS = leggauss(16)
_GL01_NODES: np.ndarray = 0.5 * (_GL_NODES + 1.0)
_GL01_WEIGHTS: np.ndarray = 0.5 * _GL_WEIGHTS


@dataclass(frozen=True)
class EnergyFallResult:
    """Fall time and center speed computed independently via energy quadrature."""

    profile_name: str
    u0: float
    quad_abs_error_est: float
    t_fall_s: float
    t_fall_min: float
    w_center: float
    v_center_m_s: float
    v_center_km_s: float
    potential_drop_total: float


class PotentialEvaluator:
    """Cancellation-free evaluator for Delta Phi(x) = int_x^1 gamma(s) ds."""

    def __init__(self, profile: SolarGravityProfile) -> None:
        self.profile = profile
        self.ppoly: PPoly | None = profile.ppoly
        self.inner_ppoly: PPoly | None = profile.inner_ppoly
        self._x_last_knot = float(profile.x_knots[-2])

        if self.ppoly is not None:
            self._anti = self.ppoly.antiderivative()
            self._anti_1 = float(self._anti(1.0))
            degree = self.ppoly.c.shape[0] - 1
            self._surface_taylor_coeffs = np.array(
                [
                    ((-1.0) ** j) * float(self.ppoly.derivative(j)(1.0)) / math.factorial(j)
                    for j in range(degree + 1)
                ],
                dtype=float,
            )
            self._inner_anti = None
            self._inner_anti_xn = 0.0
            self._outer_gap_total = 0.0
        elif self.inner_ppoly is not None:
            self._anti = None
            self._anti_1 = 0.0
            self._surface_taylor_coeffs = np.empty(0, dtype=float)
            self._inner_anti = self.inner_ppoly.antiderivative()
            self._inner_anti_xn = float(self._inner_anti(self._x_last_knot))
            # Smooth analytic outer gap [x_N, 1]: 16-pt Gauss-Legendre is exact to machine eps
            delta_n = 1.0 - self._x_last_knot
            pts = self._x_last_knot + delta_n * _GL01_NODES
            vals = np.asarray(profile(pts), dtype=float)
            self._outer_gap_total = delta_n * float(np.dot(_GL01_WEIGHTS, vals))
        else:
            self._anti = None
            self._anti_1 = 0.0
            self._inner_anti = None
            self._inner_anti_xn = 0.0
            self._outer_gap_total = 0.0
            self._surface_taylor_coeffs = np.empty(0, dtype=float)
            knots = profile.x_knots
            seg_integrals = np.empty(len(knots) - 1, dtype=float)
            for idx in range(len(knots) - 1):
                a = float(knots[idx])
                b = float(knots[idx + 1])
                pts = a + (b - a) * _GL01_NODES
                vals = np.asarray(profile(pts), dtype=float)
                seg_integrals[idx] = (b - a) * float(np.dot(_GL01_WEIGHTS, vals))
            self._knot_tail_integrals = np.concatenate(
                (np.cumsum(seg_integrals[::-1])[::-1], [0.0])
            )

    def _outer_gap_integral_from(self, x_arr: np.ndarray) -> np.ndarray:
        """Evaluate int_x^1 gamma(s) ds for x in [x_N, 1] without cancellation."""
        delta = 1.0 - x_arr  # shape (M,)
        pts = 1.0 - delta[:, None] * _GL01_NODES[None, :]
        vals = np.asarray(self.profile(pts.ravel()), dtype=float).reshape(pts.shape)
        return delta * (vals @ _GL01_WEIGHTS)

    def potential_drop(self, x: np.ndarray | float) -> np.ndarray | float:
        """Evaluate int_x^1 gamma(s) ds without subtraction cancellation near x = 1."""
        scalar = np.ndim(x) == 0
        x_arr = np.clip(np.atleast_1d(np.asarray(x, dtype=float)), 0.0, 1.0)
        out = np.empty_like(x_arr)

        if self.ppoly is not None and self._anti is not None:
            near_surface = x_arr >= self._x_last_knot
            if np.any(near_surface):
                delta = 1.0 - x_arr[near_surface]
                j_idx = np.arange(len(self._surface_taylor_coeffs), dtype=float)
                int_coeffs = (self._surface_taylor_coeffs / (j_idx + 1.0))[::-1]
                out[near_surface] = delta * np.polyval(int_coeffs, delta)
            if np.any(~near_surface):
                out[~near_surface] = self._anti_1 - np.asarray(
                    self._anti(x_arr[~near_surface]), dtype=float
                )
        elif self.inner_ppoly is not None and self._inner_anti is not None:
            near_surface = x_arr >= self._x_last_knot
            if np.any(near_surface):
                out[near_surface] = self._outer_gap_integral_from(x_arr[near_surface])
            if np.any(~near_surface):
                out[~near_surface] = self._outer_gap_total + (
                    self._inner_anti_xn
                    - np.asarray(self._inner_anti(x_arr[~near_surface]), dtype=float)
                )
        else:
            knots = self.profile.x_knots
            for idx, xv in enumerate(x_arr):
                if xv >= 1.0:
                    out[idx] = 0.0
                elif xv >= self._x_last_knot:
                    delta = 1.0 - float(xv)
                    pts = float(xv) + delta * _GL01_NODES
                    vals = np.asarray(self.profile(pts), dtype=float)
                    out[idx] = delta * float(np.dot(_GL01_WEIGHTS, vals))
                else:
                    k_idx = int(np.searchsorted(knots, xv, side="right"))
                    next_knot = float(knots[k_idx])
                    pts = float(xv) + (next_knot - float(xv)) * _GL01_NODES
                    vals = np.asarray(self.profile(pts), dtype=float)
                    head = (next_knot - float(xv)) * float(np.dot(_GL01_WEIGHTS, vals))
                    out[idx] = head + float(self._knot_tail_integrals[k_idx])

        return float(out[0]) if scalar else out

    def regularized_fall_integrand(self, z: float) -> float:
        """Evaluate 2z / sqrt(2 int_{1-z^2}^1 gamma(s) ds) cleanly on z in [0, 1]."""
        if z <= 0.0:
            g1 = float(self.profile(1.0))
            return math.sqrt(2.0 / g1)

        z2 = z * z
        x = 1.0 - z2

        if self.ppoly is not None and x >= self._x_last_knot:
            j_idx = np.arange(len(self._surface_taylor_coeffs), dtype=float)
            int_coeffs = (self._surface_taylor_coeffs / (j_idx + 1.0))[::-1]
            mean_gamma = float(np.polyval(int_coeffs, z2))
            return math.sqrt(2.0 / mean_gamma)

        if self.ppoly is None and x >= self._x_last_knot:
            # Factor out z^2 analytically: int_{1-z^2}^1 gamma(s) ds = z^2 int_0^1 gamma(1 - z^2 tau) dtau
            pts = 1.0 - z2 * _GL01_NODES
            vals = np.asarray(self.profile(pts), dtype=float)
            mean_gamma = float(np.dot(_GL01_WEIGHTS, vals))
            return math.sqrt(2.0 / mean_gamma)

        pot = float(self.potential_drop(x))
        return (2.0 * z) / math.sqrt(2.0 * pot)

    def speed_w_of_x(self, x: np.ndarray | float) -> np.ndarray | float:
        """Dimensionless speed |w(x)| = sqrt(2 int_x^1 gamma(s) ds)."""
        pot = self.potential_drop(x)
        if np.ndim(x) == 0:
            return math.sqrt(max(0.0, 2.0 * float(pot)))
        return np.sqrt(np.maximum(0.0, 2.0 * np.asarray(pot, dtype=float)))


def solve_radial_fall_energy(profile: SolarGravityProfile) -> EnergyFallResult:
    """Compute dimensionless fall time u0 and center speed |w(0)| via energy quadrature."""
    evaluator = PotentialEvaluator(profile)
    pot_total = float(evaluator.potential_drop(0.0))
    w_center = math.sqrt(2.0 * pot_total)

    z_break = math.sqrt(max(0.0, 1.0 - float(profile.x_knots[-2])))
    panel_edges = sorted({0.0, z_break, 0.25, 0.5, 0.75, 0.9, 0.98, 1.0})

    u0 = 0.0
    err_est = 0.0
    for z_a, z_b in zip(panel_edges[:-1], panel_edges[1:]):
        if z_b <= z_a:
            continue
        seg_val, seg_err = quad(
            evaluator.regularized_fall_integrand,
            z_a,
            z_b,
            epsabs=1.0e-10,
            epsrel=1.0e-10,
            limit=200,
        )
        u0 += float(seg_val)
        # Conservative linear sum of absolute subinterval error estimates
        err_est += abs(float(seg_err))

    return EnergyFallResult(
        profile_name=profile.name,
        u0=float(u0),
        quad_abs_error_est=float(err_est),
        t_fall_s=float(u0) * TAU_SUN,
        t_fall_min=(float(u0) * TAU_SUN) / SECONDS_PER_MINUTE,
        w_center=w_center,
        v_center_m_s=w_center * V_SUN,
        v_center_km_s=(w_center * V_SUN) / METERS_PER_KILOMETER,
        potential_drop_total=pot_total,
    )
