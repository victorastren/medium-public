#!/usr/bin/env python3
"""Unit tests for DOP853 ODE solver, energy conservation solver, and model ordering."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = ROOT_DIR / "code" if (ROOT_DIR / "code").is_dir() else ROOT_DIR
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from main import run_pipeline  # noqa: E402
from src.comparison import verify_physical_inequalities  # noqa: E402
from src.energy_solver import solve_radial_fall_energy  # noqa: E402
from src.numerical_solver import solve_radial_fall_ode  # noqa: E402
from src.solar_model import build_solar_gravity_profile, load_bs2005_op  # noqa: E402
from src.validation import (  # noqa: E402
    compute_energy_conservation_residual,
    run_interpolation_sensitivity_study,
    run_solver_convergence_study,
    validate_against_analytical_models,
)

DATA_PATH = ROOT_DIR / "data" / "bs05op.dat"


class TestNumericalSolver(unittest.TestCase):
    """Verify solver accuracy, convergence, energy conservation, and exports."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_bs2005_op(DATA_PATH)
        cls.profile = build_solar_gravity_profile(cls.dataset, method="pchip")
        cls.ode_res = solve_radial_fall_ode(
            signed_accel_fn=cls.profile.signed_acceleration,
            gamma_fn=cls.profile,
        )
        cls.energy_res = solve_radial_fall_energy(cls.profile)

    def test_ode_matches_analytical_models(self) -> None:
        checks = validate_against_analytical_models()
        self.assertLess(checks["constant_gravity"]["u0_rel_error"], 1.0e-12)
        self.assertLess(checks["constant_gravity"]["max_trajectory_x_abs_error"], 1.0e-12)
        self.assertLess(checks["homogeneous_sphere"]["u0_rel_error"], 1.0e-12)
        self.assertLess(checks["homogeneous_sphere"]["max_trajectory_x_abs_error"], 1.0e-12)
        for pm in checks["point_mass_truncated"]:
            self.assertLess(pm["u_rel_error"], 1.0e-10)
            self.assertLess(pm["speed_w_rel_error"], 1.0e-9)
            self.assertLess(pm["total_u0_rel_error"], 1.0e-10)

    def test_ode_vs_energy_conservation_and_trajectory_energy_residual(self) -> None:
        rel_u0 = abs(self.ode_res.u0 - self.energy_res.u0) / self.energy_res.u0
        rel_v = (
            abs(self.ode_res.v_terminal_km_s - self.energy_res.v_center_km_s)
            / self.energy_res.v_center_km_s
        )
        self.assertLess(rel_u0, 1.0e-8)
        self.assertLess(rel_v, 1.0e-8)

        res = compute_energy_conservation_residual(self.ode_res, self.profile)
        self.assertLess(res["max_abs_energy_residual"], 1.0e-6)

    def test_solver_convergence_and_interpolation_sensitivity(self) -> None:
        _, conv_summary = run_solver_convergence_study(self.profile)
        self.assertTrue(conv_summary["criterion_CD_below_1e6"])
        self.assertTrue(conv_summary["criterion_ODE_vs_energy_below_1e6"])

        interp_df = run_interpolation_sensitivity_study(self.dataset)
        self.assertEqual(len(interp_df), 5)
        # All 5 interpolation/boundary variants agree to within < 0.05 s (< 3e-5 relative)
        self.assertLess(float(interp_df["abs_rel_diff_u0_vs_ref"].max()), 3.0e-5)
        self.assertTrue((interp_df["abs_diff_t_fall_s_vs_ref"] >= 0.0).all())

    def test_physical_inequalities_and_full_pipeline_exports(self) -> None:
        ineq = verify_physical_inequalities(self.dataset, self.profile, self.ode_res)
        self.assertTrue(ineq["m_solar_le_1"])
        self.assertTrue(ineq["m_solar_ge_x3"])
        self.assertTrue(ineq["gamma_solar_ge_gamma_hom"])
        self.assertTrue(ineq["gamma_solar_le_gamma_point"])
        self.assertLessEqual(float(ineq["max_implied_mass_fraction"]), 1.0 + 1.0e-15)
        self.assertTrue(ineq["fall_time_ordering_t_point_le_t_solar_le_t_hom"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_out = Path(tmp)
            res = run_pipeline(data_path=DATA_PATH, outputs_dir=tmp_out)
            comp_df = res["comparison_df"]
            solar_row = comp_df.loc[comp_df["model_key"] == "solar_bs2005"].iloc[0]
            # Causality check at maximum acceleration: remaining time > r_max / v_center
            r_max_km = float(solar_row["x_at_max_accel"]) * 695_700.0
            v_center_km_s = float(solar_row["speed_center_km_s"])
            t_rem_s = (float(solar_row["fall_time_min"]) - float(solar_row["t_at_max_accel_min"])) * 60.0
            self.assertGreater(t_rem_s, r_max_km / v_center_km_s)

            expected_files = (
                "solar_model.csv",
                "radial_profiles.csv",
                "trajectories.csv",
                "model_comparison.csv",
                "radial_crossings.csv",
                "solver_convergence.csv",
                "interpolation_sensitivity.csv",
                "validation_results.json",
                "metadata.json",
                "numerical_summary.md",
            )
            for fname in expected_files:
                fpath = tmp_out / fname
                self.assertTrue(fpath.exists(), f"Missing exported file {fname}")
                self.assertGreater(fpath.stat().st_size, 100)


if __name__ == "__main__":
    unittest.main()

