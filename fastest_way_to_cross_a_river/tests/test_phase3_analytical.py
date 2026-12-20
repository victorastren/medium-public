"""Unit tests for Phase 3A analytical models, critical thresholds, and constant-heading navigation."""

from __future__ import annotations

import math
import unittest
import numpy as np
from scipy.integrate import quad

from river_crossing import (
    AsymmetricBetaLongitudinalFlow,
    GeneralizedLongitudinalFlow,
    NavigationStatus,
    ParabolicLongitudinalFlow,
    UniformLongitudinalFlow,
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_perpendicular_drift,
    solve_straight_trajectory,
)
from river_crossing.phase3.critical_thresholds import compute_beta_critical_thresholds


class TestPhase3Analytical(unittest.TestCase):
    def test_asymmetric_beta_properties_and_nested_equivalence(self) -> None:
        L = 80.0
        U = 1.25
        y = np.linspace(0.0, L, 401, dtype=np.float64)

        # M1 equivalence (a = b = 0)
        m1_beta = AsymmetricBetaLongitudinalFlow(L, U, 0.0, 0.0)
        m1_ref = UniformLongitudinalFlow(L, U)
        np.testing.assert_allclose(m1_beta.velocity(y), m1_ref.velocity(y), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(m1_beta.derivative(y), 0.0, atol=1e-14)
        self.assertAlmostEqual(m1_beta.velocity_centroid, 0.5, places=13)
        self.assertAlmostEqual(m1_beta.coefficient_of_variation, 0.0, places=13)

        # M2 equivalence (a = b = 1)
        m2_beta = AsymmetricBetaLongitudinalFlow(L, U, 1.0, 1.0)
        m2_ref = ParabolicLongitudinalFlow(L, U)
        np.testing.assert_allclose(m2_beta.velocity(y), m2_ref.velocity(y), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(m2_beta.derivative(y), m2_ref.derivative(y), rtol=1e-13, atol=1e-13)
        self.assertAlmostEqual(m2_beta.max_velocity(), 1.5 * U, places=12)

        # M3 equivalence (a = b = 0.4)
        m3_beta = AsymmetricBetaLongitudinalFlow(L, U, 0.4, 0.4)
        m3_ref = GeneralizedLongitudinalFlow(L, U, exponent=0.4, reg_eps=0.0)
        np.testing.assert_allclose(m3_beta.velocity(y), m3_ref.velocity(y), rtol=1e-12, atol=1e-12)

        # General asymmetric Beta (a = 0.486, b = 0.176): normalization, peak, centroid, derivative
        prof = AsymmetricBetaLongitudinalFlow(L, U, 0.486, 0.176)
        self.assertAlmostEqual(prof.peak_location, 0.486 / (0.486 + 0.176), places=13)
        self.assertAlmostEqual(prof.velocity_centroid, 1.486 / (0.486 + 0.176 + 2.0), places=13)
        self.assertAlmostEqual(float(prof.velocity(prof.peak_location * L)), prof.max_velocity(), places=11)
        self.assertAlmostEqual(float(prof.derivative(prof.peak_location * L)), 0.0, places=11)

        # Finite-difference derivative check on interior points
        y_int = np.array([5.0, 25.0, 58.6, 74.0], dtype=np.float64)
        eps_fd = 1e-6
        fd_du = (np.asarray(prof.velocity(y_int + eps_fd)) - np.asarray(prof.velocity(y_int - eps_fd))) / (2.0 * eps_fd)
        np.testing.assert_allclose(prof.derivative(y_int), fd_du, rtol=1e-8, atol=1e-8)

    def test_profile_reflection_and_regularization(self) -> None:
        L = 80.0
        U = 1.15
        y = np.linspace(0.0, L, 301, dtype=np.float64)

        for eps in (0.0, 1e-4, 1e-3, 1e-2):
            p_ab = AsymmetricBetaLongitudinalFlow(L, U, 0.48, 0.18, reg_eps=eps)
            p_ba = AsymmetricBetaLongitudinalFlow(L, U, 0.18, 0.48, reg_eps=eps)

            # Reflection symmetry u_{a,b}(y) == u_{b,a}(L - y)
            np.testing.assert_allclose(p_ab.velocity(y), p_ba.velocity(L - y), rtol=1e-12, atol=1e-12)
            self.assertAlmostEqual(p_ab.peak_location, 1.0 - p_ba.peak_location, places=12)
            self.assertAlmostEqual(p_ab.velocity_centroid, 1.0 - p_ba.velocity_centroid, places=12)

            # Zero velocity at physical banks
            self.assertAlmostEqual(float(p_ab.velocity(0.0)), 0.0, places=14)
            self.assertAlmostEqual(float(p_ab.velocity(L)), 0.0, places=14)

            # High-accuracy numerical mean preservation (Section 13.5: relative error <= 1e-10)
            mean_num, _ = quad(lambda yv: float(p_ab.velocity(yv)), 0.0, L, epsabs=1e-13, epsrel=1e-13, limit=200)
            self.assertAlmostEqual(mean_num / L, U, delta=1e-11)

            if eps > 0.0:
                self.assertTrue(math.isfinite(float(p_ab.derivative(0.0))))
                self.assertTrue(math.isfinite(float(p_ab.derivative(L))))
            else:
                self.assertTrue(math.isinf(float(p_ab.derivative(0.0))))
                self.assertTrue(math.isinf(float(p_ab.derivative(L))))

        # Convergence toward unregularized profile as eps -> 0 (analytical rate O(eps^{min(a, b)}) = O(eps^{0.18}))
        p0 = AsymmetricBetaLongitudinalFlow(L, U, 0.48, 0.18, reg_eps=0.0)
        errs = [
            float(np.max(np.abs(np.asarray(AsymmetricBetaLongitudinalFlow(L, U, 0.48, 0.18, reg_eps=e).velocity(y)) - np.asarray(p0.velocity(y)))))
            for e in (1e-2, 1e-4, 1e-8, 1e-15)
        ]
        self.assertLess(errs[1], errs[0])
        self.assertLess(errs[2], errs[1])
        self.assertLess(errs[3], errs[2])
        self.assertLess(errs[3], 5e-3)

    def test_critical_thresholds_and_endpoint_integrability(self) -> None:
        # Parabolic Phase 1 regression
        c_para = compute_beta_critical_thresholds(1.0, 1.0)
        self.assertAlmostEqual(c_para.beta_1, 2.0 / 3.0, places=12)
        self.assertAlmostEqual(c_para.beta_2, 0.765727, places=5)
        self.assertGreater(c_para.delta_beta, 0.0)

        # Symmetric generalized p = 0.4 Phase 1 regression (inverted ordering)
        c_p04 = compute_beta_critical_thresholds(0.4, 0.4)
        self.assertAlmostEqual(c_p04.beta_1, 0.817576, places=5)
        self.assertAlmostEqual(c_p04.beta_2, 0.639931, places=5)
        self.assertLess(c_p04.delta_beta, 0.0)

        # Reflection invariance beta_i(a, b) == beta_i(b, a)
        c_ab = compute_beta_critical_thresholds(0.50, 1.35)
        c_ba = compute_beta_critical_thresholds(1.35, 0.50)
        self.assertAlmostEqual(c_ab.beta_1, c_ba.beta_1, places=12)
        self.assertAlmostEqual(c_ab.beta_2, c_ba.beta_2, places=11)

        # Endpoint integrability classification: < 2 finite, >= 2 divergent in unregularized model
        c_19 = compute_beta_critical_thresholds(1.9, 0.4)
        self.assertEqual(c_19.beta_2_status, "finite")
        self.assertTrue(math.isfinite(c_19.beta_2))

        for a_div, b_div in ((2.0, 0.4), (0.4, 2.0), (2.5, 0.6)):
            c_div = compute_beta_critical_thresholds(a_div, b_div, reg_eps=0.0)
            self.assertEqual(c_div.beta_2_status, "divergent_endpoint_exponent_ge_2")
            self.assertTrue(math.isnan(c_div.beta_2))

        # Regularization restores finite threshold for a = 2.0
        c_reg = compute_beta_critical_thresholds(2.0, 0.4, reg_eps=1e-3)
        self.assertEqual(c_reg.beta_2_status, "finite_regularized")
        self.assertTrue(math.isfinite(c_reg.beta_2))

    def test_constant_heading_and_strategy_ordering(self) -> None:
        L = 75.0
        V = 1.5
        # Case 1: Subcritical (all three feasible) -> strict T_opt < T_const < T_straight
        prof_sub = AsymmetricBetaLongitudinalFlow(L, 0.90, 0.486, 0.176)
        r_perp = solve_perpendicular_drift(prof_sub, L, V)
        r_str = solve_straight_trajectory(prof_sub, L, V)
        r_cst = solve_constant_heading_longitudinal(prof_sub, L, V)
        r_opt = solve_optimal_longitudinal(prof_sub, L, V)

        self.assertAlmostEqual(r_perp.crossing_time, L / V, places=12)
        self.assertAlmostEqual(float(r_perp.x[-1]), 0.90 * L / V, places=8)
        self.assertTrue(r_str.success and r_cst.success and r_opt.success)
        self.assertAlmostEqual(r_cst.crossing_time, L / math.sqrt(V * V - 0.90 * 0.90), places=11)
        self.assertAlmostEqual(float(r_cst.heading[0]), math.acos(-0.90 / V), places=12)
        self.assertAlmostEqual(float(r_cst.x[-1]), 0.0, places=9)
        self.assertLess(r_opt.crossing_time, r_cst.crossing_time)
        self.assertLess(r_cst.crossing_time, r_str.crossing_time)

        # Case 2: U < V < u_max -> straight impossible, constant heading still reaches B!
        prof_mid = ParabolicLongitudinalFlow(L, 1.20)  # U = 1.20 < 1.50, u_max = 1.80 > 1.50
        r_str_m = solve_straight_trajectory(prof_mid, L, V)
        r_cst_m = solve_constant_heading_longitudinal(prof_mid, L, V)
        r_opt_m = solve_optimal_longitudinal(prof_mid, L, V)
        self.assertFalse(r_str_m.success)
        self.assertEqual(r_str_m.status, NavigationStatus.UNREACHABLE)
        self.assertTrue(r_cst_m.success)
        self.assertAlmostEqual(float(r_cst_m.x[-1]), 0.0, places=9)
        self.assertLess(r_opt_m.crossing_time, r_cst_m.crossing_time)


if __name__ == "__main__":
    unittest.main()

