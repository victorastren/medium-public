#!/usr/bin/env python3
"""
Unit tests for publication figure generation, Table 1 & article quantitative
claims, and visual asset integrity for:
"How Long to Fall to the Sun's Center? From analytical approximations to a realistic solar model"
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from PIL import Image
import pandas as pd

TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent
CODE_DIR = PROJECT_DIR / "code" if (PROJECT_DIR / "code").is_dir() else PROJECT_DIR
OUTPUTS_DIR = PROJECT_DIR / "outputs"
IMAGES_DIR = PROJECT_DIR / "images"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

gen_all = importlib.import_module("generate_all_figures")
fig2_traj = importlib.import_module("plot_radial_trajectories")
fig3_kin = importlib.import_module("plot_acceleration_and_speed")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
SPEED_OF_LIGHT_KM_S = 299_792.458


class TestArticleDiagnosticsAndFigures(unittest.TestCase):
    """Verify article quantitative claims, plot input validation, and PNG rendering."""

    @classmethod
    def setUpClass(cls) -> None:
        gen_all.ensure_outputs_exist(OUTPUTS_DIR)
        cls.comp_df = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv").set_index("model_key")
        cls.cross_df = pd.read_csv(OUTPUTS_DIR / "radial_crossings.csv")
        cls.val_json = json.loads((OUTPUTS_DIR / "validation_results.json").read_text(encoding="utf-8"))

    def test_table_1_and_article_quantitative_diagnostics(self) -> None:
        """Verify every numerical value reported in Table 1 and physical interpretation."""
        c = self.comp_df

        # Table 1 rounded values
        self.assertEqual(f"{c.loc['constant', 'alpha']:.3f}", "1.414")
        self.assertEqual(f"{c.loc['constant', 'fall_time_min']:.2f}", "37.54")
        self.assertEqual(f"{c.loc['constant', 'relative_error_pct']:+.1f}%", "+22.5%")

        self.assertEqual(f"{c.loc['point_mass', 'alpha']:.3f}", "1.111")
        self.assertEqual(f"{c.loc['point_mass', 'fall_time_min']:.2f}", "29.49")
        self.assertEqual(f"{c.loc['point_mass', 'relative_error_pct']:+.1f}%", "-3.8%")

        self.assertEqual(f"{c.loc['homogeneous', 'alpha']:.3f}", "1.571")
        self.assertEqual(f"{c.loc['homogeneous', 'fall_time_min']:.2f}", "41.70")
        self.assertEqual(f"{c.loc['homogeneous', 'relative_error_pct']:+.1f}%", "+36.0%")

        self.assertEqual(f"{c.loc['solar_bs2005', 'alpha']:.3f}", "1.155")
        self.assertEqual(f"{c.loc['solar_bs2005', 'fall_time_min']:.2f}", "30.65")
        self.assertEqual(round(float(c.loc["solar_bs2005", "fall_time_s"])), 1839)  # 30 min 39 s

        # Half-radius enclosed mass (89% vs 12.5%) & peak gravity (8.6 g_sun at ~17%)
        diag = self.val_json["solar_structure_diagnostics"]
        self.assertEqual(round(100.0 * float(diag["m_at_0p5"])), 89)
        self.assertAlmostEqual(float(diag["gamma_max"]), 8.616, places=2)
        self.assertEqual(round(100.0 * float(diag["x_max_accel"])), 17)

        # Center arrival speed (~1,239 km s^-1, ~0.4% of speed of light)
        v_bs = float(c.loc["solar_bs2005", "speed_center_km_s"])
        self.assertEqual(round(v_bs), 1239)
        self.assertAlmostEqual(100.0 * v_bs / SPEED_OF_LIGHT_KM_S, 0.413, places=2)

        # Inner 25% radial stage (x = 0.25): ~92% elapsed, 156 s vs 102 s, ~77% of difference
        q_sub = self.cross_df.loc[self.cross_df["x_radius"] == 0.25].set_index("model_key")
        self.assertEqual(round(100.0 * float(q_sub.loc["solar_bs2005", "fraction_of_fall_time_elapsed"])), 92)
        self.assertEqual(round(float(q_sub.loc["solar_bs2005", "t_remaining_s"])), 156)
        self.assertEqual(round(float(q_sub.loc["point_mass", "t_remaining_s"])), 102)
        ineq = self.val_json["physical_inequalities"]
        self.assertEqual(round(float(ineq["pct_of_point_mass_diff_from_inner_quarter"])), 77)

    def test_plotting_data_validators_reject_corrupted_inputs(self) -> None:
        """Ensure figure data loaders validate physical initial and terminal invariants."""
        trajectories, summary = fig2_traj.load_and_validate_data()
        self.assertEqual(set(trajectories.keys()), {"constant", "point_mass", "homogeneous", "solar_bs2005"})
        self.assertEqual(set(summary.keys()), {"constant", "point_mass", "homogeneous", "solar_bs2005"})

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            bad_traj = pd.read_csv(OUTPUTS_DIR / "trajectories.csv")
            # Corrupt initial radial coordinate x(0) != 1
            bad_traj.loc[bad_traj["model_key"] == "constant", "x"] = 0.5
            bad_traj_path = tmp_dir / "bad_trajectories.csv"
            bad_traj.to_csv(bad_traj_path, index=False)
            with self.assertRaises(ValueError):
                fig2_traj.load_and_validate_data(
                    trajectories_path=bad_traj_path,
                    comparison_path=OUTPUTS_DIR / "model_comparison.csv",
                )

            bad_prof = pd.read_csv(OUTPUTS_DIR / "radial_profiles.csv")
            # Corrupt surface speed v(1) != 0
            idx_last = bad_prof.loc[bad_prof["model_key"] == "solar_bs2005"].index[-1]
            bad_prof.loc[idx_last, "speed_km_s"] = 10.0
            bad_prof_path = tmp_dir / "bad_profiles.csv"
            bad_prof.to_csv(bad_prof_path, index=False)
            with self.assertRaises(ValueError):
                fig3_kin.load_and_validate_data(
                    profiles_path=bad_prof_path,
                    comparison_path=OUTPUTS_DIR / "model_comparison.csv",
                )

    def test_isolated_generation_of_all_three_figures(self) -> None:
        """Render Figures 1–3 into an isolated temporary directory and verify PNG outputs."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            ok = gen_all.generate_all(tmp_dir)
            self.assertTrue(ok, "generate_all_figures.generate_all() returned False")

            expected = (
                "fig01_solar_mass_distribution.png",
                "fig02_radial_trajectories.png",
                "fig03_acceleration_and_speed.png",
            )
            for fname in expected:
                fpath = tmp_dir / fname
                self.assertTrue(fpath.exists(), f"Expected figure not generated: {fname}")
                self.assertGreater(fpath.stat().st_size, 100_000)
                with fpath.open("rb") as fh:
                    self.assertEqual(fh.read(8), PNG_MAGIC)
                with Image.open(fpath) as img:
                    self.assertEqual(img.format, "PNG")
                    self.assertEqual((img.width, img.height), (4680, 2880))

    def test_prerendered_figures_and_table_1_integrity(self) -> None:
        """Verify the 3 figures and table_1.png in images/ exist and are valid PNGs."""
        for fname in (
            "fig01_solar_mass_distribution.png",
            "fig02_radial_trajectories.png",
            "fig03_acceleration_and_speed.png",
        ):
            fpath = IMAGES_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing figure in images/: {fname}")
            with Image.open(fpath) as img:
                self.assertEqual(img.format, "PNG")
                self.assertEqual((img.width, img.height), (4680, 2880))

        tpath = IMAGES_DIR / "table_1.png"
        self.assertTrue(tpath.exists(), "Missing images/table_1.png")
        with Image.open(tpath) as img:
            self.assertEqual(img.format, "PNG")
            self.assertGreater(img.width, 600)
            self.assertGreater(img.height, 100)


if __name__ == "__main__":
    unittest.main()
