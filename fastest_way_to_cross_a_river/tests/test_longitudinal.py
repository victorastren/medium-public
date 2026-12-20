#!/usr/bin/env python3
"""Unit tests for straight-trajectory and optimal longitudinal solvers (Task 1.4)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing import (  # noqa: E402
    GeneralizedLongitudinalFlow,
    LongitudinalFlow,
    NavigationStatus,
    ParabolicLongitudinalFlow,
    StillWaterFlow,
    UniformLongitudinalFlow,
    find_parabolic_critical_beta2,
    solve_optimal_longitudinal,
    solve_still_water,
    solve_straight_trajectory,
    solve_uniform_current,
)


class _CustomEmpiricalFlow(LongitudinalFlow):
    """Helper empirical-style profile (UNKNOWN classification) for testing Section 4.1 & 4.2."""

    def __init__(self, river_width: float, fn, u_max: float, u_min: float = 0.0) -> None:
        self._L = river_width
        self._fn = fn
        self._u_max = u_max
        self._u_min = u_min

    @property
    def river_width(self) -> float:
        return self._L

    def velocity(self, y):
        Y = np.asarray(y, dtype=np.float64) / self._L
        val = self._fn(Y)
        return float(val) if np.ndim(y) == 0 else val

    def derivative(self, y):
        eps = 1e-7 * self._L
        return (self.velocity(y + eps) - self.velocity(y - eps)) / (2.0 * eps)

    def mean_velocity(self) -> float:
        ys = np.linspace(0.0, self._L, 2001)
        return float(np.trapezoid(self.velocity(ys), ys) / self._L)

    def max_velocity(self) -> float:
        return self._u_max

    def min_velocity(self) -> float:
        return self._u_min


class TestLongitudinalSolvers(unittest.TestCase):
    """Validate longitudinal variational solvers, benchmark table 1.4.5, and optimality certificates."""

    def test_uniform_and_still_water_consistency(self) -> None:
        L = 80.0
        V = 1.5

        res_still_num = solve_optimal_longitudinal(StillWaterFlow(L), L, V)
        res_still_exact = solve_still_water(L, V)
        self.assertTrue(res_still_num.success)
        self.assertAlmostEqual(res_still_num.crossing_time, res_still_exact.crossing_time, places=10)
        self.assertAlmostEqual(res_still_num.multiplier or 0.0, 0.0, places=12)
        self.assertLess(abs(res_still_num.optimality_gap or 0.0), 1e-10)

        for beta in (0.2, 0.5, 0.8, 0.95):
            U = beta * V
            prof = UniformLongitudinalFlow(L, U)
            exact = solve_uniform_current(L, V, U)
            opt = solve_optimal_longitudinal(prof, L, V)
            straight = solve_straight_trajectory(prof, L, V)

            self.assertTrue(opt.success)
            self.assertTrue(straight.success)
            self.assertAlmostEqual(opt.crossing_time, exact.crossing_time, places=9)
            self.assertAlmostEqual(straight.crossing_time, exact.crossing_time, places=9)
            self.assertAlmostEqual(float(opt.heading[0]), float(exact.heading[0]), places=9)
            self.assertLess(abs(opt.optimality_gap or 0.0), 1e-10)

        # Unreachable uniform flow beta >= 1
        for beta in (1.0, 1.2):
            prof = UniformLongitudinalFlow(L, beta * V)
            opt = solve_optimal_longitudinal(prof, L, V)
            straight = solve_straight_trajectory(prof, L, V)
            self.assertFalse(opt.success)
            self.assertEqual(opt.status, NavigationStatus.UNREACHABLE)
            self.assertFalse(straight.success)
            self.assertEqual(straight.status, NavigationStatus.UNREACHABLE)

    def test_parabolic_critical_thresholds(self) -> None:
        beta_2 = find_parabolic_critical_beta2()
        self.assertAlmostEqual(beta_2, 0.765727, places=6)

        L = 80.0
        V = 1.5
        # Straight crossing feasible just below beta_1 = 2/3, divergent at beta_1 = 2/3 and above
        res_below = solve_straight_trajectory(ParabolicLongitudinalFlow(L, 0.65 * V), L, V)
        self.assertTrue(res_below.success)

        res_at = solve_straight_trajectory(ParabolicLongitudinalFlow(L, (2.0 / 3.0) * V), L, V)
        self.assertFalse(res_at.success)
        self.assertEqual(res_at.status, NavigationStatus.UNREACHABLE)

        res_above = solve_straight_trajectory(ParabolicLongitudinalFlow(L, 0.75 * V), L, V)
        self.assertFalse(res_above.success)

    def test_parabolic_benchmark_table_section_1_4_5(self) -> None:
        """Verify all 9 rows of Section 1.4.5 benchmark table and physical invariants."""
        L = 80.0
        V = 1.5
        # (beta, q_expected, tau_expected, expected_status)
        benchmarks = [
            (0.0, 0.000000, 1.000000, NavigationStatus.OPTIMAL_REGULAR),
            (0.2, 0.208187, 1.020614, NavigationStatus.OPTIMAL_REGULAR),
            (0.5, 0.635539, 1.151339, NavigationStatus.OPTIMAL_REGULAR),
            (2.0 / 3.0, 0.927623, 1.305121, NavigationStatus.OPTIMAL_REGULAR),
            (0.8, 1.000000, 1.463057, NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED),
            (1.0, 1.000000, 1.697142, NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED),
            (1.2, 1.000000, 1.923894, NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED),
            (1.5, 1.000000, 2.255015, NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED),
            (2.0, 1.000000, 2.792115, NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED),
        ]

        for beta, q_exp, tau_exp, status_exp in benchmarks:
            with self.subTest(beta=beta):
                prof = ParabolicLongitudinalFlow(L, beta * V)
                res = solve_optimal_longitudinal(prof, L, V, n_samples=601)
                self.assertTrue(res.success)
                self.assertEqual(res.status, status_exp)
                self.assertAlmostEqual(res.multiplier or 0.0, q_exp, places=6)
                self.assertAlmostEqual(res.normalized_time, tau_exp, places=6)

                # Global optimality gap certificate < 1e-7
                self.assertIsNotNone(res.optimality_gap)
                self.assertLess(abs(res.optimality_gap or 0.0), 1e-7)

                # Endpoint accuracy < 1e-7 * L
                self.assertLess(res.endpoint_error, 1e-7 * L)

                # River domain constraint 0 <= y(t) <= L
                self.assertGreaterEqual(float(np.min(res.y)), -1e-12)
                self.assertLessEqual(float(np.max(res.y)), L + 1e-12)

                # Constant propulsion speed ||r_dot - u|| = V
                rel_v = res.ground_velocity - res.current_velocity
                np.testing.assert_allclose(
                    np.hypot(rel_v[:, 0], rel_v[:, 1]), V, rtol=1e-12, atol=1e-12
                )

                # Crossing-time inequality T* <= T_straight whenever straight is feasible
                straight = solve_straight_trajectory(prof, L, V)
                if straight.success:
                    if beta == 0.0:
                        self.assertAlmostEqual(res.crossing_time, straight.crossing_time, places=10)
                    else:
                        self.assertLess(res.crossing_time, straight.crossing_time)

    def test_bank_navigation_disabled_flag_and_generalized_profile(self) -> None:
        L = 80.0
        V = 1.5
        prof_strong = ParabolicLongitudinalFlow(L, 1.0 * V)
        res_disallowed = solve_optimal_longitudinal(
            prof_strong, L, V, allow_bank_navigation=False
        )
        self.assertFalse(res_disallowed.success)
        self.assertEqual(res_disallowed.status, NavigationStatus.UNSUPPORTED)

        # Generalized profile M3 (p = 0.40) works in both regular and boundary-assisted regimes
        for beta in (0.4, 1.1):
            gen = GeneralizedLongitudinalFlow(L, beta * V, exponent=0.40)
            res_gen = solve_optimal_longitudinal(gen, L, V)
            self.assertTrue(res_gen.success)
            self.assertLess(abs(res_gen.optimality_gap or 0.0), 1e-7)
            self.assertLess(res_gen.endpoint_error, 1e-7 * L)

    def test_near_critical_straight_crossing_stress_test_section_4_1(self) -> None:
        """Verify Section 4.1 near-critical straight-crossing benchmarks for beta = 2/3 - eps."""
        L = 80.0
        V = 1.5
        stress_cases = [
            (1e-6, 5.343269, 6),
            (1e-9, 7.785525, 6),
            (1e-12, 10.227785, 3),
        ]
        for eps, expected_tau, places in stress_cases:
            with self.subTest(eps=eps):
                beta = (2.0 / 3.0) - eps
                prof = ParabolicLongitudinalFlow(L, beta * V)
                res = solve_straight_trajectory(prof, L, V, n_samples=501)
                self.assertTrue(res.success)
                self.assertAlmostEqual(res.normalized_time, expected_tau, places=places)
                # Monotonic transverse trajectory reaching exact opposite bank
                self.assertTrue(np.all(np.diff(res.y) >= 0.0))
                self.assertAlmostEqual(float(res.y[0]), 0.0, places=12)
                self.assertAlmostEqual(float(res.y[-1]), L, places=12)

        # Also test an off-center empirical peak at Y_c = 0.31 near critical speed (1 - 1e-10)
        off_peak_flow = _CustomEmpiricalFlow(
            L,
            lambda Y: V * (1.0 - 1e-10) * np.exp(-18.0 * (Y - 0.31) ** 2),
            u_max=V * (1.0 - 1e-10),
        )
        res_off = solve_straight_trajectory(off_peak_flow, L, V)
        self.assertTrue(res_off.success)
        self.assertGreater(res_off.normalized_time, 3.0)

    def test_singular_straight_crossing_classification_section_4_2(self) -> None:
        """Verify exponent alpha < 2 converges and alpha >= 2 / plateau diverges at U_max = V."""
        L = 80.0
        V = 1.5

        # 1. Piecewise-linear peak (exponent alpha = 1): w(Y) = 1 - |2Y - 1|
        # Exact analytical integral: int_0^1 dY / sqrt(1 - (1 - |2Y - 1|)^2) = pi / 2
        tri_flow = _CustomEmpiricalFlow(L, lambda Y: V * (1.0 - np.abs(2.0 * Y - 1.0)), u_max=V)
        res_tri = solve_straight_trajectory(tri_flow, L, V)
        self.assertTrue(res_tri.success)
        self.assertAlmostEqual(res_tri.normalized_time, 0.5 * math.pi, places=6)

        # 2. Smooth quadratic empirical peak (exponent alpha = 2) -> divergent
        quad_emp = _CustomEmpiricalFlow(L, lambda Y: V * 4.0 * Y * (1.0 - Y), u_max=V)
        res_quad = solve_straight_trajectory(quad_emp, L, V)
        self.assertFalse(res_quad.success)
        self.assertEqual(res_quad.status, NavigationStatus.UNREACHABLE)

        # 3. Smooth quartic empirical peak (exponent alpha = 4) -> divergent
        quart_emp = _CustomEmpiricalFlow(L, lambda Y: V * (1.0 - (2.0 * Y - 1.0) ** 4), u_max=V)
        res_quart = solve_straight_trajectory(quart_emp, L, V)
        self.assertFalse(res_quart.success)
        self.assertEqual(res_quart.status, NavigationStatus.UNREACHABLE)

        # 4. Constant critical velocity over an interval [0.35, 0.65] -> divergent
        plat_emp = _CustomEmpiricalFlow(
            L,
            lambda Y: V * np.where((Y >= 0.35) & (Y <= 0.65), 1.0, np.minimum(Y / 0.35, (1.0 - Y) / 0.35)),
            u_max=V,
        )
        res_plat = solve_straight_trajectory(plat_emp, L, V)
        self.assertFalse(res_plat.success)
        self.assertEqual(res_plat.status, NavigationStatus.UNREACHABLE)

    def test_width_consistency_check_section_4_5(self) -> None:
        """Ensure mismatched profile.river_width (e.g. 67 m) and solver river_width (80 m) raises ValueError."""
        prof_67 = ParabolicLongitudinalFlow(river_width=67.0, mean_speed=0.75)
        with self.assertRaises(ValueError):
            solve_straight_trajectory(prof_67, river_width=80.0, boat_speed=1.5)
        with self.assertRaises(ValueError):
            solve_optimal_longitudinal(prof_67, river_width=80.0, boat_speed=1.5)


if __name__ == "__main__":
    unittest.main()

