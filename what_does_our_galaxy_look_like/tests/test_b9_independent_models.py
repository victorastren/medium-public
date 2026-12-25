"""Unit tests for Experiment B9 independent reference implementations & mathematical validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.b9_independent_models import (
    build_independent_d25,
    build_independent_hh14,
    build_independent_l06,
    build_independent_s24,
    build_spiralmap_models,
    run_independent_parameter_and_math_validation,
)


class TestB9IndependentModels(unittest.TestCase):
    def test_independent_builders_counts_and_native_r0(self) -> None:
        l06 = build_independent_l06()
        self.assertEqual(len(l06), 4)
        self.assertAlmostEqual(l06[0].native_r_sun_kpc, 8.5)

        hh_hii = build_independent_hh14("HII_R83", include_local=True)
        self.assertEqual(len(hh_hii), 7)  # 6 PL + Table 4 Local Arm
        self.assertAlmostEqual(hh_hii[0].native_r_sun_kpc, 8.3)

        s24 = build_independent_s24("M2b")
        self.assertEqual(len(s24), 6)  # 3 arms x 2 gapped intervals
        self.assertAlmostEqual(s24[0].native_r_sun_kpc, 8.15)

        d25 = build_independent_d25(extrapolate=False)
        self.assertEqual(len(d25), 4)
        self.assertAlmostEqual(d25[0].native_r_sun_kpc, 8.277)

    def test_spiralmap_models_and_missing_sun2024(self) -> None:
        sm = build_spiralmap_models(BASE_DIR, r_sun_kpc=8.277)
        self.assertIn("L06", sm)
        self.assertIn("HH14_HII", sm)
        self.assertIn("HH14_MULTI", sm)
        self.assertIn("D25", sm)
        self.assertNotIn("S24", sm)  # Sun (2024) absent from pinned SpiralMap 3f0c3aa
        # SpiralMap omits Local Arm in HH14_HII (6 arms) vs includes it in HH14_MULTI (7 arms)
        self.assertEqual(len(sm["HH14_HII"]), 6)
        self.assertEqual(len(sm["HH14_MULTI"]), 7)

    def test_all_138_independent_validation_checks_pass(self) -> None:
        val_df, param_df, _ = run_independent_parameter_and_math_validation(BASE_DIR)
        self.assertGreaterEqual(len(val_df), 130)
        self.assertGreaterEqual(len(param_df), 20)
        failed = val_df[~val_df["passed"]]
        self.assertEqual(len(failed), 0, f"Failed B9 independent checks:\n{failed}")


if __name__ == "__main__":
    unittest.main()

