"""Unit tests for Subphase 3E Newtonian point-mass boat model with quadratic drag."""

from __future__ import annotations

import math
import unittest

from river_crossing import (
    DynamicBoatParameters,
    NavigationResult,
    NavigationStatus,
    ParabolicLongitudinalFlow,
    StillWaterFlow,
    UniformLongitudinalFlow,
    evaluate_kinematic_force_requirements,
    simulate_open_loop_dynamic_execution,
    solve_dynamic_minimum_time,
    solve_dynamic_uniform_analytical,
    solve_optimal_longitudinal,
    solve_still_water,
    solve_uniform_current,
)
import numpy as np


class TestPhase3EDynamics(unittest.TestCase):
    def test_still_water_and_uniform_analytical_benchmarks(self) -> None:
        boat = DynamicBoatParameters(effective_mass_kg=100.0, drag_coeff_kg_m=10.0, terminal_speed_m_s=1.5)
        self.assertAlmostEqual(boat.propulsion_force_n, 22.5, places=12)
        self.assertAlmostEqual(boat.equilibrium_power_w, 33.75, places=12)
        self.assertAlmostEqual(boat.response_time_s, 20.0 / 3.0, places=12)

        # Still water 75 m cold start: T_kin = 50.00 s, T_dyn ~= 54.621 s, Delta T ~= tc * ln(2) ~= 4.621 s
        res_still = solve_dynamic_uniform_analytical(75.0, 0.0, boat, start_condition="cold_start")
        self.assertAlmostEqual(float(res_still["kinematic_time_s"]), 50.0, places=12)
        self.assertAlmostEqual(float(res_still["dynamic_time_s"]), 54.621, places=2)
        self.assertAlmostEqual(float(res_still["delta_time_s"]), (20.0 / 3.0) * math.log(2.0), places=2)

        # Cruising start in uniform flow gives exact 0.0% error
        res_cruise = solve_dynamic_uniform_analytical(75.0, 0.75, boat, start_condition="cruising_start")
        self.assertAlmostEqual(float(res_cruise["delta_time_s"]), 0.0, places=12)

        # Inertial penalty amplifies monotonically with beta = U / V
        r_05 = solve_dynamic_uniform_analytical(75.0, 0.50 * 1.5, boat, start_condition="cold_start")
        r_075 = solve_dynamic_uniform_analytical(75.0, 0.75 * 1.5, boat, start_condition="cold_start")
        self.assertGreater(float(r_05["rel_error_pct"]), float(res_still["rel_error_pct"]))
        self.assertGreater(float(r_075["rel_error_pct"]), float(r_05["rel_error_pct"]))

    def test_dynamic_collocation_matches_analytical_and_equilibrium_thrust(self) -> None:
        L = 75.0
        V = 1.5
        boat = DynamicBoatParameters(100.0, 10.0, V)

        # Equilibrium uniform crossing has exact force ratio Gamma(t) == 1.0 everywhere
        fl_u = UniformLongitudinalFlow(L, 0.75)
        kin_u = solve_uniform_current(L, V, 0.75)
        freq = evaluate_kinematic_force_requirements(kin_u, fl_u, boat, river_width_m=L)
        self.assertAlmostEqual(float(freq["max_force_ratio_gamma"]), 1.0, places=11)
        self.assertAlmostEqual(float(freq["fraction_time_exceeding_max_thrust"]), 0.0, places=12)

        # Collocation matches exact cold-start analytical root in still water and uniform current
        for fl_test, u_val, seed in [
            (StillWaterFlow(L), 0.0, solve_still_water(L, V)),
            (fl_u, 0.75, kin_u),
        ]:
            exact = solve_dynamic_uniform_analytical(L, u_val, boat, start_condition="cold_start")
            colloc = solve_dynamic_minimum_time(
                fl_test, L, boat, start_condition="cold_start", kinematic_seed=seed, n_intervals=80
            )
            self.assertTrue(bool(colloc["success"]))
            rel_err = abs(float(colloc["crossing_time_s"]) - float(exact["dynamic_time_s"])) / float(
                exact["dynamic_time_s"]
            )
            self.assertLess(rel_err, 5e-4)

    def test_continuous_ode_feasibility_and_mesh_refinement(self) -> None:
        L = 80.0
        V = 1.5
        boat = DynamicBoatParameters(100.0, 10.0, V)
        fl = ParabolicLongitudinalFlow(L, 0.85 * V)
        kin_seed = solve_optimal_longitudinal(fl, L, V)

        sol_32 = solve_dynamic_minimum_time(
            fl, L, boat, start_condition="cruising_start", kinematic_seed=kin_seed, n_intervals=32
        )
        sol_100 = solve_dynamic_minimum_time(
            fl, L, boat, start_condition="cruising_start", kinematic_seed=kin_seed, n_intervals=100
        )
        self.assertTrue(bool(sol_32["success"]) and bool(sol_100["success"]))
        self.assertIn("optimizer_success", sol_100)
        self.assertIn("solution_classification", sol_100)
        self.assertEqual(
            sol_100["optimality_evidence"],
            "multi_start_local_collocation_candidate_no_global_certificate",
        )
        # Continuous ODE endpoint error must decrease markedly with mesh refinement
        err_32 = float(sol_32["continuous_ode_endpoint_error_m"])
        err_100 = float(sol_100["continuous_ode_endpoint_error_m"])
        self.assertLess(err_100, err_32)
        self.assertLess(err_100, 0.12)
        self.assertLess(float(sol_100["continuous_domain_violation_m"]), 0.05)

    def test_open_loop_unclipped_domain_exit_detection(self) -> None:
        L = 80.0
        V = 1.5
        boat = DynamicBoatParameters(100.0, 10.0, V)
        fl = StillWaterFlow(L)
        t_arr = np.linspace(0.0, 8.0, 81, dtype=np.float64)
        hdg_down = np.full_like(t_arr, -0.30 * math.pi)
        vx = V * math.cos(-0.30 * math.pi)
        vy = V * math.sin(-0.30 * math.pi)
        fake_plan = NavigationResult(
            success=True,
            status=NavigationStatus.CANDIDATE_EXTREMAL,
            crossing_time=8.0,
            normalized_time=8.0 * V / L,
            time=t_arr,
            x=vx * t_arr,
            y=vy * t_arr,
            heading=hdg_down,
            current_velocity=np.zeros((t_arr.size, 2), dtype=np.float64),
            ground_velocity=np.column_stack([np.full_like(t_arr, vx), np.full_like(t_arr, vy)]),
            path_length=8.0 * V,
            endpoint_error=0.0,
            metadata={"start": (0.0, 0.0), "destination": (0.0, L)},
        )
        ol = simulate_open_loop_dynamic_execution(
            fake_plan, fl, boat, river_width_m=L, start_condition="cruising_start"
        )
        self.assertTrue(bool(ol["domain_exit_detected"]))
        self.assertEqual(str(ol["navigation_outcome"]), "domain_exit_lower_bank")
        # Exported y_m trajectory must preserve actual negative integrated coordinates (not clipped to 0)
        self.assertLess(float(np.min(ol["y_m"])), -1.0)
        self.assertGreater(float(ol["domain_violation_m"]), 1.0)

    def test_zero_inertia_limit_convergence_to_kinematic(self) -> None:
        L = 80.0
        V = 1.5
        kd = 10.0
        fl = ParabolicLongitudinalFlow(L, 0.50 * V)
        kin = solve_optimal_longitudinal(fl, L, V)
        self.assertTrue(kin.success)

        rel_diffs: list[float] = []
        for st_b in (0.10, 0.02, 0.005):
            m_eff = st_b * kd * L
            boat_s = DynamicBoatParameters(m_eff, kd, V)
            sol_s = solve_dynamic_minimum_time(
                fl, L, boat_s, start_condition="cruising_start", kinematic_seed=kin, n_intervals=96
            )
            self.assertTrue(bool(sol_s["success"]))
            self.assertTrue(bool(sol_s["continuous_trajectory_feasible"]))
            rel_diffs.append(abs(float(sol_s["crossing_time_s"]) - kin.crossing_time) / kin.crossing_time)

        # Error wrt kinematic minimum time converges toward zero as St_b -> 0
        self.assertLess(rel_diffs[-1], rel_diffs[0])
        self.assertLess(rel_diffs[-1], 0.0025)


if __name__ == "__main__":
    unittest.main()

