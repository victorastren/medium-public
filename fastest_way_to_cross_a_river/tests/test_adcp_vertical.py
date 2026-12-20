"""Unit tests for vertical layer overlap averaging and coverage rejection (Section 7.1)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.adcp import (
    compute_layer_overlap_velocity,
    compute_measured_column_average,
)


class TestADCPVertical(unittest.TestCase):
    def test_constant_vertical_velocity_exact_weighted_means(self) -> None:
        # Variable cell thicknesses [0.15, 0.25, 0.35, 0.50] across 3 ensembles
        tops = np.array([[0.15, 0.30, 0.55, 0.90]] * 3, dtype=np.float64)
        bots = np.array([[0.30, 0.55, 0.90, 1.40]] * 3, dtype=np.float64)
        ux = np.full((3, 4), 1.42, dtype=np.float64)
        uy = np.full((3, 4), -0.08, dtype=np.float64)
        valid = np.ones((3, 4), dtype=np.bool_)

        ux_m, uy_m, h_m = compute_measured_column_average(tops, bots, ux, uy, valid)
        np.testing.assert_allclose(ux_m, 1.42, rtol=0, atol=1e-14)
        np.testing.assert_allclose(uy_m, -0.08, rtol=0, atol=1e-14)
        np.testing.assert_allclose(h_m, 1.25, rtol=0, atol=1e-14)

        ux_u, uy_u, cov, ok = compute_layer_overlap_velocity(
            tops, bots, ux, uy, valid, z_a=0.25, z_b=0.75, min_coverage=0.7
        )
        self.assertTrue(bool(np.all(ok)))
        np.testing.assert_allclose(cov, 1.0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(ux_u, 1.42, rtol=0, atol=1e-14)
        np.testing.assert_allclose(uy_u, -0.08, rtol=0, atol=1e-14)

    def test_partial_depth_cell_overlap_analytical_value(self) -> None:
        # Single ensemble with cells [0.20, 0.40], [0.40, 0.60], [0.60, 0.90]
        # Target interval [0.25, 0.75] (width 0.50 m):
        #   Cell 0 overlap [0.25, 0.40] = 0.15 m, u_x = 2.0
        #   Cell 1 overlap [0.40, 0.60] = 0.20 m, u_x = 1.5
        #   Cell 2 overlap [0.60, 0.75] = 0.15 m, u_x = 1.0
        # Exact weighted mean = (0.15*2.0 + 0.20*1.5 + 0.15*1.0) / 0.50 = 0.75 / 0.50 = 1.50
        tops = np.array([[0.20, 0.40, 0.60]], dtype=np.float64)
        bots = np.array([[0.40, 0.60, 0.90]], dtype=np.float64)
        ux = np.array([[2.0, 1.5, 1.0]], dtype=np.float64)
        uy = np.array([[0.1, 0.0, -0.1]], dtype=np.float64)
        valid = np.ones((1, 3), dtype=np.bool_)

        ux_u, uy_u, cov, ok = compute_layer_overlap_velocity(
            tops, bots, ux, uy, valid, z_a=0.25, z_b=0.75, min_coverage=0.7
        )
        self.assertTrue(bool(ok[0]))
        self.assertAlmostEqual(float(cov[0]), 1.0, places=14)
        self.assertAlmostEqual(float(ux_u[0]), 1.50, places=14)
        self.assertAlmostEqual(float(uy_u[0]), 0.0, places=14)

    def test_insufficient_layer_coverage_returns_explicit_nan(self) -> None:
        # First cell starts at z = 0.55 m -> overlap with [0.25, 0.75] is 0.20 / 0.50 = 0.40 < 0.70
        tops = np.array([[0.55, 0.75]], dtype=np.float64)
        bots = np.array([[0.75, 0.95]], dtype=np.float64)
        ux = np.array([[1.3, 1.1]], dtype=np.float64)
        uy = np.array([[0.0, 0.0]], dtype=np.float64)
        valid = np.ones((1, 2), dtype=np.bool_)

        ux_u, uy_u, cov, ok = compute_layer_overlap_velocity(
            tops, bots, ux, uy, valid, z_a=0.25, z_b=0.75, min_coverage=0.7
        )
        self.assertAlmostEqual(float(cov[0]), 0.40, places=14)
        self.assertFalse(bool(ok[0]))
        self.assertTrue(math.isnan(float(ux_u[0])))
        self.assertTrue(math.isnan(float(uy_u[0])))


if __name__ == "__main__":
    unittest.main()

