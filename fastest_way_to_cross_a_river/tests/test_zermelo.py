#!/usr/bin/env python3
"""Unit tests for the general 2D Zermelo navigation solver (Task 1.5)."""

from __future__ import annotations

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
    NavigationStatus,
    ParabolicLongitudinalFlow,
    SingleVortexFlow,
    StillWaterFlow,
    UniformLongitudinalFlow,
    solve_optimal_longitudinal,
    solve_still_water,
    solve_uniform_current,
    solve_zermelo,
    solve_zermelo_cross_river,
    solve_zermelo_shooting,
)


class TestZermeloSolvers(unittest.TestCase):
    """Validate 1D event-based and 2D multi-start Zermelo shooting against analytical & variational models."""

    def test_zermelo_matches_still_water_and_uniform_current(self) -> None:
        L = 80.0
        V = 1.5

        res_still = solve_zermelo(StillWaterFlow(L), L, V)
        exact_still = solve_still_water(L, V)
        self.assertTrue(res_still.success)
        self.assertAlmostEqual(res_still.crossing_time, exact_still.crossing_time, places=8)
        self.assertLess(res_still.endpoint_error, 1e-7 * L)

        for beta in (0.2, 0.5, 0.8, 0.9):
            with self.subTest(beta=beta):
                U = beta * V
                unif = UniformLongitudinalFlow(L, U)
                exact = solve_uniform_current(L, V, U)
                z1 = solve_zermelo_cross_river(unif, L, V)
                z2 = solve_zermelo_shooting(unif, L, V)
                self.assertTrue(z1.success)
                self.assertTrue(z2.success)
                self.assertAlmostEqual(z1.crossing_time, exact.crossing_time, places=7)
                self.assertAlmostEqual(z2.crossing_time, exact.crossing_time, places=7)
                self.assertAlmostEqual(float(z1.heading[0]), float(exact.heading[0]), places=7)

        # Arbitrary interior endpoints in uniform current via 2D Zermelo shooting
        start_pt = (10.0, 15.0)
        dest_pt = (35.0, 68.0)
        exact_int = solve_uniform_current(L, V, 0.6 * V, start=start_pt, destination=dest_pt)
        z_int = solve_zermelo(
            UniformLongitudinalFlow(L, 0.6 * V), L, V, start=start_pt, destination=dest_pt
        )
        self.assertTrue(z_int.success)
        self.assertAlmostEqual(z_int.crossing_time, exact_int.crossing_time, places=7)
        self.assertLess(z_int.endpoint_error, 1e-7 * L)

    def test_zermelo_matches_regular_parabolic_solutions(self) -> None:
        """For 0 <= beta < beta_2 (~0.765727), Zermelo shooting must recover the scalar multiplier solution."""
        L = 80.0
        V = 1.5
        for beta in (0.0, 0.2, 0.5, 2.0 / 3.0, 0.74):
            with self.subTest(beta=beta):
                prof = ParabolicLongitudinalFlow(L, beta * V)
                opt_long = solve_optimal_longitudinal(prof, L, V, n_samples=501)
                z_res = solve_zermelo(prof, L, V, n_samples=501)

                self.assertTrue(z_res.success)
                self.assertAlmostEqual(
                    z_res.normalized_time, opt_long.normalized_time, places=7
                )
                self.assertAlmostEqual(
                    z_res.crossing_time, opt_long.crossing_time, places=6
                )
                np.testing.assert_allclose(z_res.x, opt_long.x, rtol=1e-6, atol=1e-5)
                np.testing.assert_allclose(z_res.y, opt_long.y, rtol=1e-6, atol=1e-5)
                np.testing.assert_allclose(z_res.heading, opt_long.heading, rtol=1e-6, atol=1e-6)

    def test_zermelo_single_vortex_zero_and_nonzero_amplitude(self) -> None:
        L = 80.0
        V = 1.5

        # Zero vortex amplitude recovers background parabolic optimal crossing
        flow_zero = SingleVortexFlow(beta=0.5, amplitude=0.0, background="parabolic")
        z_zero = solve_zermelo(flow_zero, L, V)
        opt_parab = solve_optimal_longitudinal(ParabolicLongitudinalFlow(L, 0.5 * V), L, V)
        self.assertTrue(z_zero.success)
        self.assertAlmostEqual(z_zero.normalized_time, opt_parab.normalized_time, places=7)

        # Nonzero localized vortex (Model M4 reference parameters: beta=0.5, A=+-0.05)
        for amp in (0.05, -0.05, 0.12):
            with self.subTest(amplitude=amp):
                vortex_flow = SingleVortexFlow(
                    beta=0.5,
                    amplitude=amp,
                    x_center=0.0,
                    y_center=0.5,
                    length_scale=0.15,
                    background="parabolic",
                )
                res_1d = solve_zermelo_cross_river(vortex_flow, L, V, n_samples=501)
                res_2d = solve_zermelo_shooting(vortex_flow, L, V, n_samples=501)

                self.assertTrue(res_1d.success)
                self.assertTrue(res_2d.success)
                self.assertAlmostEqual(res_1d.normalized_time, res_2d.normalized_time, places=7)
                self.assertLess(res_1d.endpoint_error, 1e-7 * L)

                # Constant propulsion speed ||r_dot - u|| = V
                rel_v = res_1d.ground_velocity - res_1d.current_velocity
                np.testing.assert_allclose(
                    np.hypot(rel_v[:, 0], rel_v[:, 1]), V, rtol=1e-12, atol=1e-12
                )
                # River domain constraint 0 <= y <= L
                self.assertGreaterEqual(float(np.min(res_1d.y)), -1e-9)
                self.assertLessEqual(float(np.max(res_1d.y)), L + 1e-9)

                # Pontryagin maximized Hamiltonian H = p . (w + e_theta) - 1 == 0
                # implies P(tau) * (w . e_theta + 1) == 1 > 0, so (w . e_theta + 1) > 0 everywhere!
                X_arr = res_1d.x / L
                Y_arr = res_1d.y / L
                wx, wy = vortex_flow.velocity_grid(X_arr, Y_arr)
                proj = wx * np.cos(res_1d.heading) + wy * np.sin(res_1d.heading) + 1.0
                self.assertTrue(np.all(proj > 0.0))

    def test_zermelo_regularized_generalized_profile_and_width_check(self) -> None:
        """Verify Section 4.3 & 4.5: singular p<1 bank rejected cleanly; regularized p<1 matches variational solver."""
        L = 80.0
        V = 1.5
        # Unregularized p = 0.40 has infinite bank Jacobian -> UNSUPPORTED in gradient-based Zermelo
        gen_unreg = GeneralizedLongitudinalFlow(L, 0.45 * V, exponent=0.40, reg_eps=0.0)
        z_unreg = solve_zermelo(gen_unreg, L, V)
        self.assertFalse(z_unreg.success)
        self.assertEqual(z_unreg.status, NavigationStatus.UNSUPPORTED)

        # Consistently regularized p = 0.40 (reg_eps = 2e-3) has exact finite derivative -> matches 1D optimal!
        gen_reg = GeneralizedLongitudinalFlow(L, 0.45 * V, exponent=0.40, reg_eps=2e-3)
        opt_1d = solve_optimal_longitudinal(gen_reg, L, V, n_samples=501)
        z_reg = solve_zermelo(gen_reg, L, V, n_samples=501)
        self.assertTrue(z_reg.success)
        self.assertAlmostEqual(z_reg.normalized_time, opt_1d.normalized_time, places=7)
        np.testing.assert_allclose(z_reg.x, opt_1d.x, rtol=1e-5, atol=2e-4)

        # Width mismatch check (67 m profile vs 80 m solver width)
        prof_67 = ParabolicLongitudinalFlow(river_width=67.0, mean_speed=0.5 * V)
        with self.assertRaises(ValueError):
            solve_zermelo(prof_67, river_width=80.0, boat_speed=V)


if __name__ == "__main__":
    unittest.main()

