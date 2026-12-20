"""Unit tests for EmpiricalLongitudinalFlow, RestrictedLongitudinalFlow, and Phase 1 solver integration (Section 7.2)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.integrate import quad

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.flows import (
    EmpiricalLongitudinalFlow,
    ParabolicLongitudinalFlow,
    RestrictedLongitudinalFlow,
)
from river_crossing.models import CriticalPeakClassification
from river_crossing.results import NavigationStatus
from river_crossing.solvers import (
    solve_optimal_longitudinal,
    solve_straight_trajectory,
    solve_uniform_current,
)


class TestEmpiricalFlows(unittest.TestCase):
    def test_constant_sampled_velocity_recovers_uniform_solution(self) -> None:
        L = 75.0
        U = 0.9
        V = 1.5
        y = np.linspace(0.0, L, 15)
        u = np.full_like(y, U)

        for method in ("pchip", "linear"):
            emp = EmpiricalLongitudinalFlow(y, u, interpolation=method)
            self.assertAlmostEqual(emp.mean_velocity(), U, places=13)
            self.assertAlmostEqual(emp.max_velocity(), U, places=13)
            self.assertAlmostEqual(emp.min_velocity(), U, places=13)

            ref = solve_uniform_current(river_width=L, boat_speed=V, current_speed=U)
            res_str = solve_straight_trajectory(emp, river_width=L, boat_speed=V)
            res_opt = solve_optimal_longitudinal(emp, river_width=L, boat_speed=V)
            self.assertAlmostEqual(res_str.crossing_time, ref.crossing_time, places=10)
            self.assertAlmostEqual(res_opt.crossing_time, ref.crossing_time, places=10)

    def test_sampled_parabolic_profile_convergence_with_spatial_resolution(self) -> None:
        L = 80.0
        U = 0.75
        V = 1.5
        exact_flow = ParabolicLongitudinalFlow(river_width=L, mean_speed=U)
        ref_opt = solve_optimal_longitudinal(exact_flow, river_width=L, boat_speed=V)
        ref_str = solve_straight_trajectory(exact_flow, river_width=L, boat_speed=V)

        u_sup_errors: list[float] = []
        opt_errors: list[float] = []
        str_errors: list[float] = []
        y_dense = np.linspace(0.0, L, 2001)
        u_dense_ref = np.asarray(exact_flow.velocity(y_dense), dtype=np.float64)
        for n_pts in (11, 21, 41, 81, 161):
            y_k = np.linspace(0.0, L, n_pts)
            u_k = np.asarray(exact_flow.velocity(y_k), dtype=np.float64)
            emp = EmpiricalLongitudinalFlow(y_k, u_k, interpolation="pchip")

            u_sup_errors.append(float(np.max(np.abs(np.asarray(emp.velocity(y_dense)) - u_dense_ref))))
            t_opt = solve_optimal_longitudinal(emp, river_width=L, boat_speed=V).crossing_time
            t_str = solve_straight_trajectory(emp, river_width=L, boat_speed=V).crossing_time
            opt_errors.append(abs(t_opt - ref_opt.crossing_time))
            str_errors.append(abs(t_str - ref_str.crossing_time))

        # Profile sup-norm error and straight-crossing time error decrease strictly at every refinement;
        # optimal crossing-time error decreases strictly to < 1e-6 s by N = 81 and stays < 1e-6 s at N = 161.
        for k in range(len(str_errors) - 1):
            self.assertLess(u_sup_errors[k + 1], u_sup_errors[k])
            self.assertLess(str_errors[k + 1], str_errors[k])
        for k in range(3):
            self.assertLess(opt_errors[k + 1], opt_errors[k])
        self.assertLess(opt_errors[-1], 1e-6)
        self.assertLess(str_errors[-1], 1e-6)

    def test_linear_interpolator_exact_knot_extrema_and_mean_quadrature(self) -> None:
        y = np.array([0.0, 8.0, 22.0, 45.0, 60.0, 72.0], dtype=np.float64)
        u = np.array([0.15, 0.85, 1.62, 1.10, 1.48, 0.05], dtype=np.float64)
        emp_lin = EmpiricalLongitudinalFlow(y, u, interpolation="linear")

        self.assertAlmostEqual(emp_lin.max_velocity(), 1.62, places=15)
        self.assertAlmostEqual(emp_lin.min_velocity(), 0.05, places=15)
        q_val, _ = quad(lambda yy: float(emp_lin.velocity(yy)), 0.0, 72.0, points=y, epsabs=1e-13, epsrel=1e-13)
        self.assertAlmostEqual(emp_lin.mean_velocity(), q_val / 72.0, places=13)

    def test_pchip_derivative_and_exact_mean_quadrature(self) -> None:
        y = np.linspace(0.0, 68.0, 18)
        u = 1.4 * np.sin(math.pi * y / 68.0) + 0.25 * np.sin(2.0 * math.pi * y / 68.0) ** 2
        emp = EmpiricalLongitudinalFlow(y, u, interpolation="pchip")

        q_val, _ = quad(lambda yy: float(emp.velocity(yy)), 0.0, 68.0, points=y, epsabs=1e-13, epsrel=1e-13, limit=200)
        self.assertAlmostEqual(emp.mean_velocity(), q_val / 68.0, places=13)

        # Compare derivative against 4th-order central finite differences away from knots
        test_pts = 0.5 * (y[:-1] + y[1:])
        h = 1e-5
        for yp in test_pts:
            fd4 = (
                -float(emp.velocity(yp + 2 * h))
                + 8.0 * float(emp.velocity(yp + h))
                - 8.0 * float(emp.velocity(yp - h))
                + float(emp.velocity(yp - 2 * h))
            ) / (12.0 * h)
            self.assertAlmostEqual(float(emp.derivative(yp)), fd4, places=9)

    def test_multiple_isolated_critical_cusps_converge_while_critical_plateau_diverges(self) -> None:
        # Two isolated piecewise-linear peaks both equal to V = 1.50 m/s -> alpha = 1 < 2 -> finite!
        y_cusps = np.array([0.0, 15.0, 30.0, 45.0, 60.0], dtype=np.float64)
        u_cusps = np.array([0.0, 1.50, 0.75, 1.50, 0.0], dtype=np.float64)
        emp_cusps = EmpiricalLongitudinalFlow(y_cusps, u_cusps, interpolation="linear")

        self.assertEqual(
            emp_cusps.critical_peak_classification(),
            CriticalPeakClassification.SHARP_CUSP_EXPONENT_LT_2,
        )
        res_cusp = solve_straight_trajectory(emp_cusps, river_width=60.0, boat_speed=1.50)
        self.assertTrue(res_cusp.success)
        self.assertEqual(res_cusp.status, NavigationStatus.FEASIBLE_STRAIGHT)
        self.assertTrue(math.isfinite(res_cusp.crossing_time))

        # Flat plateau [20, 40] at u = 1.50 m/s -> divergent for both linear and pchip!
        y_plat = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
        u_plat = np.array([0.0, 1.50, 1.50, 0.0], dtype=np.float64)
        for method in ("linear", "pchip"):
            emp_plat = EmpiricalLongitudinalFlow(y_plat, u_plat, interpolation=method)
            self.assertEqual(
                emp_plat.critical_peak_classification(),
                CriticalPeakClassification.CONSTANT_PLATEAU,
            )
            res_plat = solve_straight_trajectory(emp_plat, river_width=60.0, boat_speed=1.50)
            self.assertFalse(res_plat.success)
            self.assertEqual(res_plat.status, NavigationStatus.UNREACHABLE)

    def test_restricted_longitudinal_flow_width_mean_extrema_and_derivative(self) -> None:
        y = np.linspace(0.0, 70.0, 36)
        u = 1.8 * (y / 70.0) * (1.0 - 0.75 * (y / 70.0))
        base = EmpiricalLongitudinalFlow(y, u, interpolation="pchip")

        sub = RestrictedLongitudinalFlow(base, y_min=5.0, y_max=61.0)
        self.assertAlmostEqual(sub.river_width, 56.0, places=13)

        inner_pts = y[(y > 5.0) & (y < 61.0)]
        q_sub, _ = quad(lambda yy: float(base.velocity(yy)), 5.0, 61.0, points=inner_pts, epsabs=1e-13, epsrel=1e-13, limit=200)
        self.assertAlmostEqual(sub.mean_velocity(), q_sub / 56.0, places=13)

        dense = np.linspace(0.0, 56.0, 5001)
        u_dense = np.asarray(sub.velocity(dense), dtype=np.float64)
        self.assertAlmostEqual(sub.max_velocity(), float(np.max(u_dense)), places=5)
        self.assertAlmostEqual(sub.min_velocity(), float(np.min(u_dense)), places=6)
        self.assertAlmostEqual(float(sub.derivative(17.3)), float(base.derivative(22.3)), places=13)

    def test_unsupported_interior_minimum_holding_arc_not_misclassified_as_unreachable(self) -> None:
        # Sharp piecewise-linear V-shaped minimum in the interior y = 30 m (u_min = 0.0) while
        # both boundaries have strong current u(0) = u(60) = 2.4 m/s and boat speed V = 1.0 m/s:
        # Destination IS physically reachable via upstream compensation near y = 30 m, and F(q_max=1) > 0
        # converges because the interior minimum is a linear cusp (alpha = 1) -> must return UNSUPPORTED!
        y = np.array([0.0, 30.0, 60.0], dtype=np.float64)
        u = np.array([2.4, 0.0, 2.4], dtype=np.float64)
        emp = EmpiricalLongitudinalFlow(y, u, interpolation="linear")

        res = solve_optimal_longitudinal(emp, river_width=60.0, boat_speed=1.0)
        self.assertFalse(res.success)
        self.assertEqual(res.status, NavigationStatus.UNSUPPORTED)


if __name__ == "__main__":
    unittest.main()
