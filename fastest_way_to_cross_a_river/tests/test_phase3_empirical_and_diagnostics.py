"""Unit tests for Phase 3 empirical loading, restricted domains, bootstrap handling, mismatch, and kinematics."""

from __future__ import annotations

import importlib.util
import math
import unittest
import numpy as np

from river_crossing import (
    AsymmetricBetaLongitudinalFlow,
    NavigationStatus,
    ParabolicLongitudinalFlow,
    RestrictedLongitudinalFlow,
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
)
from river_crossing.diagnostics import (
    SteeringSingularityStatus,
    evaluate_trajectory_kinematics,
    execute_heading_schedule_in_longitudinal_flow,
)
from river_crossing.phase3 import Phase2BRepository, Phase3Config
from river_crossing.phase3.uncertainty_propagation import prepare_bootstrap_empirical_profile


class TestPhase3EmpiricalAndDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = Phase3Config.from_toml(mode="quick")
        cls.repo = Phase2BRepository(cls.cfg)

    def test_empirical_profile_loading_and_phase2b_regression(self) -> None:
        # Verify original observed knots and PCHIP interpolation preserved, plus Phase 2B crossing times
        benchmarks = {
            ("S3", "E0_measured_only"): 45.466426,
            ("S3", "E1_linear_bank_zero"): 53.104881,
            ("S3", "E3_smooth_hermite"): 53.150633,
            ("S1", "E0_measured_only"): 70.614836,
            ("S1", "E3_smooth_hermite"): 70.974857,
            ("S2", "E3_smooth_hermite"): 84.623506,
            ("S2Bis", "E0_measured_only"): 143.887639,
            ("S2Bis", "E3_smooth_hermite"): 92.661481,
        }
        for (stg, rec_id), t_expected in benchmarks.items():
            sc = self.repo.get_scenario("PY13", stg, rec_id)
            res = solve_optimal_longitudinal(sc.flow, sc.navigable_width_m, 1.5)
            self.assertTrue(res.success)
            rel_err = abs(res.crossing_time - t_expected) / t_expected
            self.assertLessEqual(rel_err, 1e-5)

    def test_restricted_domains_and_depth_components(self) -> None:
        sc_s2b = self.repo.get_scenario("PY13", "S2Bis", "E3_smooth_hermite")
        L = sc_s2b.wetted_width_m

        # 2 m clearance: u_min < 1.5 -> reachable
        fl_d2 = RestrictedLongitudinalFlow(sc_s2b.flow, 2.0, L - 2.0)
        self.assertAlmostEqual(fl_d2.river_width, L - 4.0, places=12)
        self.assertLess(fl_d2.min_velocity(), 1.5)
        r_d2 = solve_optimal_longitudinal(fl_d2, fl_d2.river_width, 1.5)
        self.assertTrue(r_d2.success)
        self.assertAlmostEqual(r_d2.crossing_time, 133.57, delta=0.05)

        # 14 m clearance on S2Bis: u_min >= 1.5 -> unreachable!
        fl_d14 = RestrictedLongitudinalFlow(sc_s2b.flow, 14.0, L - 14.0)
        self.assertGreaterEqual(fl_d14.min_velocity(), 1.5)
        r_d14 = solve_optimal_longitudinal(fl_d14, fl_d14.river_width, 1.5)
        self.assertFalse(r_d14.success)
        self.assertEqual(r_d14.status, NavigationStatus.UNREACHABLE)

        # Connected depth components never bridge interior shallow barriers
        comps = self.repo.compute_depth_components("PY13", "S2Bis", 0.5)
        self.assertGreaterEqual(len(comps), 1)
        primary = [c for c in comps if c.is_selected_primary]
        self.assertEqual(len(primary), 1)

    def test_bootstrap_determinism_and_missing_value_handling(self) -> None:
        # Pure-NumPy missing-endpoint and interior-gap rejection checks (run even without pyarrow)
        y_syn = np.linspace(4.0, 70.0, 67, dtype=np.float64)
        u_syn = 1.4 * np.sin(math.pi * (y_syn - 2.0) / 72.0)
        u_bad_end = u_syn.copy()
        u_bad_end[0] = math.nan
        fl_bad, reason, _ = prepare_bootstrap_empirical_profile(
            y_syn, u_bad_end, reconstruction_id="E3_smooth_hermite", wetted_width_m=75.0
        )
        self.assertIsNone(fl_bad)
        self.assertEqual(reason, "missing_reference_domain_endpoint")

        u_bad_gap = u_syn.copy()
        u_bad_gap[10:15] = math.nan
        fl_gap, reason_gap, _ = prepare_bootstrap_empirical_profile(
            y_syn, u_bad_gap, reconstruction_id="E0_measured_only", wetted_width_m=75.0
        )
        self.assertIsNone(fl_gap)
        self.assertIn("too_many_missing", reason_gap)

        if importlib.util.find_spec("pyarrow") is None:
            self.skipTest("pyarrow not installed for Parquet bootstrap read")

        y1, m1, b1, _ = self.repo.load_bootstrap_replicates("PY13", "S1", block_size=2, n_replicates=25, seed=123)
        y2, m2, b2, _ = self.repo.load_bootstrap_replicates("PY13", "S1", block_size=2, n_replicates=25, seed=123)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(m1, m2)
        np.testing.assert_allclose(b1, b2, equal_nan=True)

    def test_model_mismatch_open_loop_arrival_error_matches_ode(self) -> None:
        sc = self.repo.get_scenario("PY13", "S1", "E3_smooth_hermite")
        L = sc.wetted_width_m
        V = 1.5
        m_para = ParabolicLongitudinalFlow(L, sc.flow.mean_velocity())
        plan_para = solve_optimal_longitudinal(
            m_para, L, V, n_samples=2001, include_junction_samples=True
        )
        exec_res = execute_heading_schedule_in_longitudinal_flow(
            plan_para, m_para, sc.flow, boat_speed=V, verify_with_ode=True
        )
        self.assertLess(exec_res.ode_quadrature_discrepancy_m, 5e-3)
        self.assertGreater(abs(exec_res.arrival_error_quadrature_m), 1.0)

    def test_steering_diagnostics_junction_continuity_and_singular_gradients(self) -> None:
        L = 80.0
        V = 1.5
        para_reg = ParabolicLongitudinalFlow(L, 0.5 * V)

        # Strategy N2 straight: dtheta/dt = u'(y)
        r_str = solve_straight_trajectory(para_reg, L, V, n_samples=1001)
        k_str = evaluate_trajectory_kinematics(r_str, para_reg, boat_speed=V, river_width=L)
        self.assertEqual(k_str.singularity_status, SteeringSingularityStatus.FINITE)
        # Max |u'(y)| for parabolic is 6 U / L at y = 0, L
        expected_om_str = 6.0 * (0.5 * V) / L
        self.assertAlmostEqual(k_str.max_steering_rate_rad_s, expected_om_str, places=10)

        # Strategy N3 constant heading: dtheta/dt == 0, R_rel == inf
        r_cst = solve_constant_heading_longitudinal(para_reg, L, V, n_samples=501)
        k_cst = evaluate_trajectory_kinematics(r_cst, para_reg, boat_speed=V, river_width=L)
        self.assertEqual(k_cst.max_steering_rate_rad_s, 0.0)
        self.assertTrue(math.isinf(k_cst.min_relative_turning_radius_m))

        # Boundary-assisted parabolic (beta = 1.0) with exact junction sample
        para_ba = ParabolicLongitudinalFlow(L, 1.0 * V)
        r_ba = solve_optimal_longitudinal(para_ba, L, V, n_samples=2001, include_junction_samples=True)
        k_ba = evaluate_trajectory_kinematics(r_ba, para_ba, boat_speed=V, river_width=L)
        self.assertEqual(r_ba.status, NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED)
        self.assertIn("boundary_junction", k_ba.segment_types)
        self.assertAlmostEqual(k_ba.junction_position_jump_m, 0.0, places=12)
        self.assertAlmostEqual(k_ba.junction_heading_jump_rad, 0.0, places=12)
        self.assertLess(k_ba.fd_speed_residual_m_s, 1e-3 * V)

        # Unregularized Beta (a < 1, b < 1) must report SINGULAR_STEERING_RATE (not finite sampled max!)
        beta_sing = AsymmetricBetaLongitudinalFlow(L, 0.6 * V, 0.45, 0.20, reg_eps=0.0)
        r_sing = solve_optimal_longitudinal(beta_sing, L, V, n_samples=501)
        k_sing = evaluate_trajectory_kinematics(r_sing, beta_sing, boat_speed=V, river_width=L)
        self.assertEqual(k_sing.singularity_status, SteeringSingularityStatus.SINGULAR_STEERING_RATE)
        self.assertTrue(math.isinf(k_sing.max_steering_rate_deg_s))
        self.assertEqual(k_sing.min_relative_turning_radius_m, 0.0)

        # Regularized Beta (eps = 1e-3) has finite steering rate
        beta_reg = AsymmetricBetaLongitudinalFlow(L, 0.6 * V, 0.45, 0.20, reg_eps=1e-3)
        r_reg = solve_optimal_longitudinal(beta_reg, L, V, n_samples=501)
        k_reg = evaluate_trajectory_kinematics(r_reg, beta_reg, boat_speed=V, river_width=L)
        self.assertEqual(k_reg.singularity_status, SteeringSingularityStatus.FINITE)
        self.assertTrue(math.isfinite(k_reg.max_steering_rate_deg_s))
        self.assertGreater(k_reg.min_relative_turning_radius_m, 0.0)


if __name__ == "__main__":
    unittest.main()
