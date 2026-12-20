"""Unit tests for Phase 3C/3D 2D streamfunctions, reflection symmetry, HJB solver, and constrained control."""

from __future__ import annotations

import unittest
import numpy as np

from river_crossing import (
    EmpiricalBackgroundVortexFlow,
    FlowField,
    ParabolicLongitudinalFlow,
    SingleVortexFlow,
    StillWaterFlow,
    UniformLongitudinalFlow,
    VortexSpec,
    compute_longitudinal_domain_bound_details,
    solve_hjb_minimum_time,
    solve_optimal_longitudinal,
    solve_steering_constrained_navigation,
    solve_zermelo_cross_river,
)


class TestPhase3TwoDimensionalAndHJB(unittest.TestCase):
    def test_streamfunction_jacobian_divergence_vorticity_and_impermeability(self) -> None:
        base_1d = ParabolicLongitudinalFlow(80.0, 0.75)
        flows = [
            SingleVortexFlow(beta=0.5, amplitude=0.12, x_center=-0.1, y_center=0.45, length_scale=0.15),
            EmpiricalBackgroundVortexFlow(
                base_1d,
                boat_speed=1.5,
                vortices=(VortexSpec(amplitude=0.09, x_center=0.1, y_center=0.55, length_scale=0.15),),
            ),
        ]
        eps = 1e-6
        for fl in flows:
            # Zero normal flow at riverbanks Y = 0 and Y = 1
            for xv in (-0.4, 0.0, 0.35):
                self.assertAlmostEqual(float(fl.velocity(xv, 0.0)[1]), 0.0, places=13)
                self.assertAlmostEqual(float(fl.velocity(xv, 1.0)[1]), 0.0, places=13)

            # Analytical Jacobian, zero divergence, and vorticity at interior point
            x0, y0 = 0.12, 0.42
            J = fl.jacobian(x0, y0)
            self.assertAlmostEqual(float(J[0, 0] + J[1, 1]), 0.0, places=13)
            self.assertAlmostEqual(fl.vorticity(x0, y0), float(J[1, 0] - J[0, 1]), places=13)

            dw_dx = (fl.velocity(x0 + eps, y0) - fl.velocity(x0 - eps, y0)) / (2.0 * eps)
            dw_dy = (fl.velocity(x0, y0 + eps) - fl.velocity(x0, y0 - eps)) / (2.0 * eps)
            np.testing.assert_allclose(J[:, 0], dw_dx, rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(J[:, 1], dw_dy, rtol=1e-7, atol=1e-8)

    def test_two_dimensional_reflection_symmetry_and_faster_than_still_water(self) -> None:
        L = 80.0
        V = 1.5
        f_pos = SingleVortexFlow(0.50, 0.10, 0.0, 0.50, 0.15)
        f_neg = SingleVortexFlow(0.50, -0.10, 0.0, 0.50, 0.15)
        r_pos = solve_zermelo_cross_river(f_pos, L, V, n_scan=361)
        r_neg = solve_zermelo_cross_river(f_neg, L, V, n_scan=361)
        self.assertTrue(r_pos.success and r_neg.success)
        rel_diff = abs(r_pos.normalized_time - r_neg.normalized_time) / r_pos.normalized_time
        self.assertLessEqual(rel_diff, 1e-6)

        # Updraft-aligned circulation achieves crossing faster than still water (tau < 1)
        f_fast = SingleVortexFlow(0.50, 0.15, -0.15, 0.50, 0.15)
        r_fast = solve_zermelo_cross_river(f_fast, L, V, n_scan=361)
        self.assertTrue(r_fast.success)
        self.assertLess(r_fast.normalized_time, 1.0)

    def test_hjb_solver_on_still_uniform_supercritical_and_boundary_assisted_benchmarks(self) -> None:
        L = 80.0
        V = 1.5

        # Still water: tau* == 1.0
        sol_still = solve_hjb_minimum_time(StillWaterFlow(L), L, V, grid_spacing_h=0.02, n_headings=64)
        self.assertTrue(sol_still.reachable)
        self.assertAlmostEqual(sol_still.value_at_start_tau, 1.0, delta=0.005)

        # Uniform subcritical beta = 0.5: tau* == 1 / sqrt(0.75) = 1.154701
        sol_u05 = solve_hjb_minimum_time(UniformLongitudinalFlow(L, 0.5 * V), L, V, grid_spacing_h=0.02, n_headings=64)
        self.assertTrue(sol_u05.reachable)
        self.assertAlmostEqual(sol_u05.value_at_start_tau, 1.0 / np.sqrt(0.75), delta=0.01)

        # Uniform supercritical beta = 1.1: destination unreachable!
        sol_u11 = solve_hjb_minimum_time(
            UniformLongitudinalFlow(L, 1.1 * V), L, V, grid_spacing_h=0.04, n_headings=32
        )
        self.assertFalse(sol_u11.reachable)

        # Parabolic boundary-assisted beta = 1.0: matches certified longitudinal solver within 1%
        para_ba = ParabolicLongitudinalFlow(L, 1.0 * V)
        cert_ba = solve_optimal_longitudinal(para_ba, L, V)
        sol_c = solve_hjb_minimum_time(para_ba, L, V, grid_spacing_h=0.02, n_headings=64)
        sol_f = solve_hjb_minimum_time(
            para_ba, L, V, grid_spacing_h=0.01, n_headings=128, coarse_init=sol_c
        )
        self.assertTrue(sol_f.reachable)
        rel_err = abs(sol_f.value_at_start_tau - cert_ba.normalized_time) / cert_ba.normalized_time
        self.assertLessEqual(rel_err, 0.01)

    def test_steering_constrained_relaxation_and_lower_bound(self) -> None:
        L = 80.0
        V = 1.5
        flow = ParabolicLongitudinalFlow(L, 0.85 * V)
        unc = solve_optimal_longitudinal(flow, L, V)

        r_20 = solve_steering_constrained_navigation(
            flow, L, V, omega_max_deg_s=20.0, n_intervals=80, unconstrained_seed=unc
        )
        r_05 = solve_steering_constrained_navigation(
            flow, L, V, omega_max_deg_s=5.0, n_intervals=80, unconstrained_seed=unc, warm_start_result=r_20
        )
        self.assertTrue(r_20.success and r_05.success)
        # Unconstrained lower bound and monotonic relaxation ordering
        self.assertGreaterEqual(r_20.crossing_time, unc.crossing_time - 0.05)
        self.assertGreaterEqual(r_05.crossing_time, r_20.crossing_time - 0.02)
        # Continuous ODE verification recorded in metadata (Task P3F-6)
        self.assertLess(float(r_20.metadata["continuous_ode_endpoint_error_m"]), 0.20)
        self.assertLess(float(r_05.metadata["continuous_ode_endpoint_error_m"]), 0.20)
        self.assertLess(float(r_05.metadata["continuous_domain_violation_m"]), 0.05)

    def test_domain_bound_certification_and_hjb_ode_reintegration(self) -> None:
        L = 80.0
        V = 1.5
        vort = SingleVortexFlow(0.50, 0.10, 0.0, 0.50, 0.15)

        det_v = compute_longitudinal_domain_bound_details(vort, L, V, tau_candidate=1.05)
        self.assertEqual(det_v["bound_type"], "analytical_upper_bound")
        self.assertTrue(bool(det_v["is_rigorous_upper_bound"]))
        self.assertGreaterEqual(
            float(det_v["analytical_m_x_upper_bound"]),
            float(det_v["sampled_m_x_estimate"]) - 1e-12,
        )

        # Custom black-box FlowField must be labeled sampled_grid_estimate, NOT certified analytical bound
        class _CustomFlow(FlowField):
            def velocity(self, x: float, y: float) -> np.ndarray:
                return np.array([0.4 * np.cos(x) * y, 0.0], dtype=np.float64)

            def jacobian(self, x: float, y: float) -> np.ndarray:
                return np.array([[-0.4 * np.sin(x) * y, 0.4 * np.cos(x)], [0.0, 0.0]], dtype=np.float64)

        det_c = compute_longitudinal_domain_bound_details(_CustomFlow(), L, V, tau_candidate=1.10)
        self.assertEqual(det_c["bound_type"], "sampled_grid_estimate")
        self.assertFalse(bool(det_c["is_rigorous_upper_bound"]))

        # HJB extracted route must carry independent continuous ODE re-integration check (Task P3F-4)
        sol_hjb = solve_hjb_minimum_time(vort, L, V, grid_spacing_h=0.02, n_headings=64)
        self.assertTrue(sol_hjb.reachable and sol_hjb.extracted_result.success)
        ode_err_m = float(sol_hjb.extracted_result.metadata["independent_ode_endpoint_error_m"])
        self.assertLess(ode_err_m, 0.60)
        self.assertLess(float(sol_hjb.extracted_result.metadata["independent_ode_domain_violation_dimless"]), 0.01)


if __name__ == "__main__":
    unittest.main()

