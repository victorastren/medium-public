"""Unit tests for Experiment B9 quantitative geometrical & pitch-angle comparison."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.b9_fig22_digitizer import digitize_gaia_figure22
from milky_way_spiral_structure.b9_geometry_comparison import run_b9_geometry_comparison
from milky_way_spiral_structure.b9_independent_models import (
    build_spiralmap_models,
    run_independent_parameter_and_math_validation,
)


class TestB9GeometryComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, _, cls.ind = run_independent_parameter_and_math_validation(BASE_DIR)
        cls.sm = build_spiralmap_models(BASE_DIR, r_sun_kpc=8.277)
        cls.dig = digitize_gaia_figure22(BASE_DIR, write_qa_overlay=False)
        cls.b6 = pd.read_csv(BASE_DIR / "outputs" / "experiment_b6" / "tables" / "spatial_displacements.csv")
        cls.gc = run_b9_geometry_comparison(cls.ind, cls.sm, cls.dig, cls.b6)

    def test_d25_three_outer_arms_match_fig22_and_scutum_offset_detected(self) -> None:
        g = self.gc["geometry_comparison"]
        d25 = g[g["model_id"] == "D25"].set_index("arm_label")
        self.assertLess(d25.loc["Perseus", "med_abs_dr_kpc"], 0.05)
        self.assertLess(d25.loc["Local", "med_abs_dr_kpc"], 0.05)
        self.assertLess(d25.loc["Sagittarius-Carina", "med_abs_dr_kpc"], 0.05)
        self.assertGreater(d25.loc["Scutum-Centaurus", "med_signed_dr_kpc"], 0.45)

    def test_hh14_variable_pitch_vs_fig22_constant_pitch(self) -> None:
        p = self.gc["pitch_angle_comparison"]
        hh = p[p["model_id"].isin(["HH14_HII", "HH14_MULTI"])]
        self.assertTrue((~hh["orig_is_constant_pitch"]).all())
        self.assertTrue(hh["fig22_consistent_with_const_pitch"].all())

    def test_all_five_models_classified(self) -> None:
        dc = self.gc["discrepancy_classification"]
        self.assertEqual(set(dc["model_id"]), {"L06", "HH14_HII", "HH14_MULTI", "S24", "D25"})


if __name__ == "__main__":
    unittest.main()

