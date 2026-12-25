"""Unit tests for Experiment B9 scientific impact on B7/B8 benchmarks & materiality checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.b9_fig22_digitizer import digitize_gaia_figure22
from milky_way_spiral_structure.b9_independent_models import (
    build_spiralmap_models,
    run_independent_parameter_and_math_validation,
)
from milky_way_spiral_structure.b9_scientific_impact import run_b9_scientific_impact


class TestB9ScientificImpact(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, _, cls.ind = run_independent_parameter_and_math_validation(BASE_DIR)
        cls.sm = build_spiralmap_models(BASE_DIR, r_sun_kpc=8.277)
        cls.dig = digitize_gaia_figure22(BASE_DIR, write_qa_overlay=False)
        cls.imp = run_b9_scientific_impact(BASE_DIR, cls.ind, cls.sm, cls.dig, n_boot=300, n_dig=40)

    def test_b6_b7_b8_non_regression_benchmarks(self) -> None:
        nr = self.imp["b8_non_regression_benchmarks"]
        self.assertTrue(nr["passed"].all(), f"Non-regression failures:\n{nr[~nr['passed']]}")

    def test_reid_xu_515_exact_reproduction(self) -> None:
        rx = self.imp["reid_xu_515"]
        self.assertEqual(rx["n"], 515)
        self.assertAlmostEqual(rx["R19_s25_pc"], 562.2, delta=0.3)
        self.assertAlmostEqual(rx["R19_dr4_pc"], 592.7, delta=0.3)
        self.assertAlmostEqual(rx["X23_s25_pc"], 418.9, delta=0.3)
        self.assertAlmostEqual(rx["X23_dr4_pc"], 465.5, delta=0.3)

    def test_outer_disk_n53_published_stability_vs_fig22_reversal(self) -> None:
        od = self.imp["outer_disk_sensitivity"]
        # Original & SpiralMap HH14 strictly positive; D25 compatible with zero
        for mid in ("HH14_HII", "HH14_MULTI"):
            orig_row = od[(od["model_id"] == mid) & (od["variant"] == "ORIGINAL_NATIVE")].iloc[0]
            b7_row = od[(od["model_id"] == mid) & (od["variant"] == "B7_B8_EXISTING")].iloc[0]
            f22_row = od[(od["model_id"] == mid) & (od["variant"] == "GAIA_FIG22")].iloc[0]
            self.assertAlmostEqual(orig_row["median_paired_delta_kpc"], b7_row["median_paired_delta_kpc"], delta=1e-3)
            self.assertTrue(orig_row["excludes_zero"])
            self.assertGreater(orig_row["median_paired_delta_kpc"], 0.10)
            self.assertLess(f22_row["median_paired_delta_kpc"], 0.0)
            self.assertTrue(f22_row["material_review_flag"])

        d25_orig = od[(od["model_id"] == "D25") & (od["variant"] == "ORIGINAL_NATIVE")].iloc[0]
        self.assertFalse(d25_orig["excludes_zero"])


if __name__ == "__main__":
    unittest.main()

