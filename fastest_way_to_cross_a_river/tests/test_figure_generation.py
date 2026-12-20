"""Smoke and integrity tests for the 18 scientific figures and bundled outputs."""

from __future__ import annotations

import pathlib
import unittest

from PIL import Image

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_ROOT / "images"

SCIENTIFIC_IMAGES = [
    "river_crossing_uniform_current_geometry.png",
    "river_crossing_navigation_strategies.png",
    "river_crossing_current_strength.png",
    "river_crossing_nonuniform_velocity_profiles.png",
    "river_crossing_nonuniform_navigation_strategies.png",
    "river_crossing_navigation_strategy_comparison.png",
    "river_crossing_optimal_heading.png",
    "river_crossing_bank_assisted_navigation.png",
    "river_crossing_optimal_travel_times.png",
    "river_crossing_two_dimensional_navigation_fields.png",
    "river_crossing_two_dimensional_navigation_analysis.png",
    "rhone_pyrimont_adcp_measurements.png",
    "rhone_pyrimont_mean_velocity_profiles.png",
    "rhone_pyrimont_analytical_empirical_profiles.png",
    "rhone_pyrimont_predicted_travel_times_overview.png",
    "rhone_pyrimont_predicted_travel_times_strategies.png",
    "rhone_pyrimont_predicted_travel_times_accuracy.png",
    "rhone_pyrimont_boat_inertia.png",
]

FIGURE_SCRIPTS = [
    "generate_figure3_uniform_current_geometry.py",
    "generate_figure4_current_strength.py",
    "generate_figure6_nonuniform_velocity_profiles.py",
    "generate_figure7_nonuniform_navigation_strategies.py",
    "generate_figure8_navigation_strategy_comparison.py",
    "generate_figure9_optimal_heading.py",
    "generate_figure10_bank_assisted_navigation.py",
    "generate_figure11_optimal_travel_times.py",
    "generate_figure12_two_dimensional_navigation.py",
    "generate_figure6_adcp_measurements.py",
    "generate_figure7_velocity_profiles.py",
    "generate_figure_p3_analytical_empirical_profiles.py",
    "generate_figure_p4_predicted_travel_times.py",
    "generate_figure_p5_boat_inertia.py",
]

REQUIRED_OUTPUTS = [
    "outputs/results/current_strength_sweep.csv",
    "outputs/results/parabolic_current_benchmarks.csv",
    "outputs/results/parabolic_sample_trajectories.csv",
    "outputs/results/critical_thresholds.csv",
    "outputs/phase2/inventory/transect_inventory.csv",
    "outputs/phase2/qc/transect_qc_summary.csv",
    "outputs/phase2/profiles/mean_velocity_profiles.csv",
    "outputs/phase2/profiles/transect_binned_profiles.parquet",
    "outputs/phase2/vertical/vertical_velocity_fields.nc",
    "outputs/phase2/bathymetry/bathymetry_profiles.csv",
    "outputs/phase2/bathymetry/cross_section_geometry.csv",
    "outputs/phase2/bathymetry/bank_position_estimates.csv",
    "outputs/phase2/bathymetry/navigable_width_sensitivity.csv",
    "outputs/phase2/reconstruction/reconstructed_profiles.csv",
    "outputs/phase2/reconstruction/near_bank_scenarios.csv",
    "outputs/phase2/comparisons/analytical_profile_fits.csv",
    "outputs/phase2/comparisons/session_summary.csv",
    "outputs/phase2/comparisons/shared_shape_comparison.csv",
    "outputs/phase2/comparisons/navigation_integration_validation.csv",
    "outputs/phase2/uncertainty/bootstrap_summary.csv",
    "outputs/phase3/analytical/critical_thresholds_ab.csv",
    "outputs/phase3/analytical/current_strength_sweep_asymmetric.csv",
    "outputs/phase3/vortical/vortex_amplitude_sweep_beta04_beta23.csv",
    "outputs/phase3/empirical/empirical_navigation_regimes.csv",
    "outputs/phase3/empirical/matched_mean_model_comparison.csv",
    "outputs/phase3/dynamics_e1/e1_dynamic_reoptimized_comparison.csv",
    "outputs/phase3/dynamics_e1/e1_open_loop_dynamic_execution.csv",
    "outputs/phase3/dynamics_e1/e1_dynamic_mesh_convergence.csv",
]


class TestFigureGenerationAssets(unittest.TestCase):
    def test_scientific_images_exist_and_are_valid_pngs(self) -> None:
        png_sig = b"\x89PNG\r\n\x1a\n"
        for name in SCIENTIFIC_IMAGES:
            path = IMAGES_DIR / name
            with self.subTest(image=name):
                self.assertTrue(path.is_file(), f"Missing image: {path}")
                with path.open("rb") as fh:
                    self.assertEqual(fh.read(8), png_sig, f"{name} is not a genuine PNG")
                with Image.open(path) as img:
                    self.assertGreaterEqual(img.width, 1200)
                    self.assertGreaterEqual(img.height, 600)

    def test_figure_scripts_present_and_parse(self) -> None:
        for script in FIGURE_SCRIPTS:
            path = PROJECT_ROOT / script
            with self.subTest(script=script):
                self.assertTrue(path.is_file(), f"Missing script: {path}")
                src = path.read_text(encoding="utf-8")
                compile(src, str(path), "exec")

    def test_required_precomputed_outputs_present(self) -> None:
        for rel in REQUIRED_OUTPUTS:
            path = PROJECT_ROOT / rel
            with self.subTest(output=rel):
                self.assertTrue(path.is_file(), f"Missing output file: {path}")
                self.assertGreater(path.stat().st_size, 0, f"Empty output file: {path}")

    def test_math_equation_images_present(self) -> None:
        math_dir = IMAGES_DIR / "math"
        self.assertTrue(math_dir.is_dir())
        eqs = sorted(math_dir.glob("eq_*.png"))
        self.assertGreaterEqual(len(eqs), 40)


if __name__ == "__main__":
    unittest.main()

