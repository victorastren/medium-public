#!/usr/bin/env python3
"""Unit tests for geometry nondimensionalization and exact analytical solvers (Tasks 1.1 & 1.2)."""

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
    DEFAULT_BOAT_SPEED,
    DEFAULT_RIVER_WIDTH,
    NavigationStatus,
    Nondimensionalizer,
    RiverParameters,
    solve_still_water,
    solve_uniform_current,
)


class TestGeometryAndAnalyticalSolvers(unittest.TestCase):
    """Validate coordinate conversions and Models M0 (still water) & M1 (uniform current)."""

    def test_nondimensionalizer_round_trip(self) -> None:
        params = RiverParameters()
        self.assertEqual(params.river_width, 80.0)
        self.assertEqual(params.boat_speed, 1.5)
        self.assertAlmostEqual(params.reference_time, 80.0 / 1.5, places=12)
        self.assertAlmostEqual(params.beta, 1.0 / 1.5, places=12)

        nd = Nondimensionalizer(river_width=80.0, boat_speed=1.5)
        self.assertAlmostEqual(float(nd.to_physical_length(nd.to_dimless_length(37.5))), 37.5, places=12)
        self.assertAlmostEqual(float(nd.to_physical_time(nd.to_dimless_time(42.0))), 42.0, places=12)
        self.assertAlmostEqual(float(nd.to_physical_velocity(nd.to_dimless_velocity(1.2))), 1.2, places=12)
        self.assertAlmostEqual(
            float(nd.to_physical_derivative(nd.to_dimless_derivative(0.045))), 0.045, places=12
        )

    def test_still_water_reference_and_diagonal(self) -> None:
        res = solve_still_water(DEFAULT_RIVER_WIDTH, DEFAULT_BOAT_SPEED)
        self.assertTrue(res.success)
        self.assertEqual(res.status, NavigationStatus.OPTIMAL_EXACT)
        self.assertAlmostEqual(res.crossing_time, 80.0 / 1.5, places=10)
        self.assertAlmostEqual(res.normalized_time, 1.0, places=12)
        self.assertAlmostEqual(math.degrees(float(res.heading[0])), 90.0, places=12)
        self.assertAlmostEqual(res.path_length, 80.0, places=10)
        self.assertLess(res.endpoint_error, 1e-12)
        self.assertEqual(res.optimality_gap, 0.0)

        # Arbitrary diagonal crossing (10, 0) -> (70, 80): distance = 100 m
        res_diag = solve_still_water(
            80.0, 2.0, start=(10.0, 0.0), destination=(70.0, 80.0), n_samples=201
        )
        self.assertTrue(res_diag.success)
        self.assertAlmostEqual(res_diag.crossing_time, 50.0, places=12)
        self.assertAlmostEqual(res_diag.path_length, 100.0, places=10)
        rel_speed = np.hypot(
            res_diag.ground_velocity[:, 0] - res_diag.current_velocity[:, 0],
            res_diag.ground_velocity[:, 1] - res_diag.current_velocity[:, 1],
        )
        np.testing.assert_allclose(rel_speed, 2.0, rtol=1e-14, atol=1e-14)

    def test_uniform_current_specification_table(self) -> None:
        """Verify all 8 rows of the Section 1.2 reference table (L=80 m, V=1.5 m/s)."""
        L = 80.0
        V = 1.5
        # Note: exact L / sqrt(V^2 - U^2) at U=1.485 (beta=0.99) is 80 / sqrt(0.044775) = 378.069976 s
        reachable_benchmarks = [
            (0.00, 0.00, 90.00, 53.3333),
            (0.30, 0.20, 101.54, 54.4331),
            (0.75, 0.50, 120.00, 61.5840),
            (1.20, 0.80, 143.13, 88.8889),
            (1.35, 0.90, 154.16, 122.3551),
            (1.485, 0.99, 171.89, 378.0700),
        ]
        for U, beta_exp, heading_deg_exp, time_exp in reachable_benchmarks:
            with self.subTest(U=U):
                res = solve_uniform_current(L, V, U)
                self.assertTrue(res.success)
                self.assertEqual(res.status, NavigationStatus.OPTIMAL_EXACT)
                self.assertAlmostEqual(res.metadata["beta"], beta_exp, places=10)
                self.assertAlmostEqual(math.degrees(float(res.heading[0])), heading_deg_exp, places=2)
                self.assertAlmostEqual(res.crossing_time, time_exp, places=4)
                self.assertLess(res.endpoint_error, 1e-11)

                # Constant propulsion speed ||r_dot - u|| = V
                rel_v = res.ground_velocity - res.current_velocity
                np.testing.assert_allclose(
                    np.hypot(rel_v[:, 0], rel_v[:, 1]), V, rtol=1e-13, atol=1e-13
                )
                # Domain check 0 <= y <= L
                self.assertGreaterEqual(float(np.min(res.y)), -1e-12)
                self.assertLessEqual(float(np.max(res.y)), L + 1e-12)

        for U_unreach in (1.50, 1.80):
            with self.subTest(U=U_unreach):
                res = solve_uniform_current(L, V, U_unreach)
                self.assertFalse(res.success)
                self.assertEqual(res.status, NavigationStatus.UNREACHABLE)
                self.assertTrue(math.isinf(res.crossing_time))

    def test_uniform_current_arbitrary_endpoints_and_resampling(self) -> None:
        # Supercritical uniform current U = 2.0 > V = 1.5: downstream target inside drift cone is reachable!
        res_down = solve_uniform_current(
            80.0, 1.5, 2.0, start=(0.0, 0.0), destination=(200.0, 80.0)
        )
        self.assertTrue(res_down.success)
        self.assertLess(res_down.endpoint_error, 1e-11)

        # Target too close to perpendicular in U = 2.0 > V = 1.5 is outside drift cone -> unreachable
        res_outside = solve_uniform_current(
            80.0, 1.5, 2.0, start=(0.0, 0.0), destination=(20.0, 80.0)
        )
        self.assertFalse(res_outside.success)
        self.assertEqual(res_outside.status, NavigationStatus.UNREACHABLE)

        # Resampling check
        resampled = res_down.resample(101)
        self.assertEqual(resampled.time.size, 101)
        self.assertAlmostEqual(float(resampled.x[-1]), 200.0, places=10)
        self.assertAlmostEqual(float(resampled.y[-1]), 80.0, places=10)


if __name__ == "__main__":
    unittest.main()
