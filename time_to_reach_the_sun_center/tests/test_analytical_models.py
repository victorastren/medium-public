#!/usr/bin/env python3
"""Unit tests for physical constants and exact analytical free-fall models."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = ROOT_DIR / "code" if (ROOT_DIR / "code").is_dir() else ROOT_DIR
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytical_models import (  # noqa: E402
    ConstantGravityModel,
    HomogeneousSphereModel,
    PointMassModel,
)
from src.constants import (  # noqa: E402
    GM_SUN,
    G_SURFACE,
    R_SUN,
    TAU_SUN,
    V_SUN,
    V_SUN_KM_S,
)


class TestAnalyticalModels(unittest.TestCase):
    """Verify nominal solar scales and closed-form analytical reference solutions."""

    def test_derived_solar_scales(self) -> None:
        self.assertEqual(R_SUN, 6.957e8)
        self.assertEqual(GM_SUN, 1.3271244e20)
        self.assertAlmostEqual(G_SURFACE, 274.2001, places=4)
        self.assertAlmostEqual(TAU_SUN, 1592.8585, places=4)
        self.assertAlmostEqual(V_SUN_KM_S, 436.762, places=3)
        self.assertAlmostEqual(V_SUN, math.sqrt(GM_SUN / R_SUN), places=9)

    def test_constant_gravity_reference_values(self) -> None:
        s = ConstantGravityModel.summary()
        self.assertAlmostEqual(s.alpha, 1.414214, places=6)
        self.assertAlmostEqual(s.fall_time_s, 2252.64, places=2)
        self.assertAlmostEqual(s.fall_time_min, 37.5440, places=4)
        self.assertAlmostEqual(s.speed_center_km_s, 617.67, places=2)
        self.assertAlmostEqual(s.accel_center_m_s2, 274.20, places=2)

        # Initial and terminal conditions
        self.assertAlmostEqual(ConstantGravityModel.x_of_u(0.0), 1.0, places=15)
        self.assertAlmostEqual(
            ConstantGravityModel.x_of_u(ConstantGravityModel.u0), 0.0, places=15
        )
        self.assertAlmostEqual(
            abs(ConstantGravityModel.w_of_u(ConstantGravityModel.u0)),
            ConstantGravityModel.speed_w_of_x(0.0),
            places=15,
        )

    def test_point_mass_reference_values_and_divergences(self) -> None:
        s = PointMassModel.summary()
        self.assertAlmostEqual(s.alpha, 1.110721, places=6)
        self.assertAlmostEqual(s.fall_time_s, 1769.22, places=2)
        self.assertAlmostEqual(s.fall_time_min, 29.4870, places=4)
        self.assertTrue(math.isinf(s.speed_center_km_s))
        self.assertTrue(math.isinf(s.accel_center_m_s2))

        # Preserve explicit divergences at x = 0
        self.assertTrue(math.isinf(float(PointMassModel.gamma(0.0))))
        self.assertTrue(math.isinf(float(PointMassModel.speed_w_of_x(0.0))))

        # Parametric consistency between x(theta), u(theta), and u_of_x(x)
        theta = np.linspace(0.0, 0.5 * math.pi, 200)
        u_par, x_par, w_par, g_par = PointMassModel.parametric_trajectory(theta)
        self.assertAlmostEqual(float(u_par[0]), 0.0, places=15)
        self.assertAlmostEqual(float(u_par[-1]), PointMassModel.u0, places=15)
        self.assertAlmostEqual(float(x_par[-1]), 0.0, places=15)
        self.assertTrue(math.isinf(float(w_par[-1])))
        self.assertTrue(math.isinf(float(g_par[-1])))
        np.testing.assert_allclose(
            u_par[:-1], PointMassModel.u_of_x(x_par[:-1]), rtol=1e-13, atol=1e-14
        )
        np.testing.assert_allclose(
            np.abs(w_par[:-1]),
            PointMassModel.speed_w_of_x(x_par[:-1]),
            rtol=1e-13,
            atol=1e-14,
        )

    def test_homogeneous_sphere_reference_values(self) -> None:
        s = HomogeneousSphereModel.summary()
        self.assertAlmostEqual(s.alpha, 1.570796, places=6)
        self.assertAlmostEqual(s.fall_time_s, 2502.06, places=2)
        self.assertAlmostEqual(s.fall_time_min, 41.7009, places=4)
        self.assertAlmostEqual(s.speed_center_km_s, 436.76, places=2)
        self.assertEqual(s.accel_center_m_s2, 0.0)

        u_grid = np.linspace(0.0, HomogeneousSphereModel.u0, 100)
        x_grid = HomogeneousSphereModel.x_of_u(u_grid)
        np.testing.assert_allclose(
            np.abs(HomogeneousSphereModel.w_of_u(u_grid)),
            HomogeneousSphereModel.speed_w_of_x(x_grid),
            atol=1e-15,
        )


if __name__ == "__main__":
    unittest.main()
