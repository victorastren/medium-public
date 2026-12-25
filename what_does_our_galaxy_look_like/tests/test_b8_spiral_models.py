"""Unit tests for Experiment B8 spiral-arm model builders & validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.b8_model_validation import run_b8_model_validation
from milky_way_spiral_structure.b8_spiral_models import (
    B8_ALL_MODELS,
    B8_HISTORICAL_BENCHMARKS,
    B8_PRIMARY_MODELS,
    build_all_b8_models,
)


class TestB8SpiralModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = build_all_b8_models(BASE_DIR)

    def test_model_counts_and_keys(self) -> None:
        self.assertEqual(len(B8_PRIMARY_MODELS), 10)
        self.assertEqual(len(B8_HISTORICAL_BENCHMARKS), 3)
        for mid in B8_ALL_MODELS:
            self.assertIn(mid, self.models)
            self.assertGreater(len(self.models[mid]), 0)

    def test_d00_nir_strictly_two_main_arms(self) -> None:
        segs = self.models["D00_NIR"]
        self.assertEqual(len(segs), 2)
        for s in segs:
            self.assertIn("NIR_Arm_", s.arm_id_native)

    def test_lem22_eighteen_segments_preserved(self) -> None:
        segs = self.models["LEM22"]
        self.assertEqual(len(segs), 18)

    def test_tc93_and_v95_native_radial_bounds(self) -> None:
        for s in self.models["V95"]:
            r = np.hypot(s.x_native_kpc, s.y_native_kpc)
            self.assertGreaterEqual(r.min(), 2.99)
            self.assertLessEqual(r.max(), 13.01)
        self.assertEqual(len(self.models["TC93"]), 4)

    def test_l26_unwrapped_azimuth_preserved(self) -> None:
        pers = next(s for s in self.models["L26_NEW"] if s.arm_id_native == "Perseus")
        self.assertLess(pers.azimuth_min_deg, 0.0)
        self.assertGreater(pers.azimuth_max_deg, 360.0)

    def test_all_b8_validation_checks_pass(self) -> None:
        val_df = run_b8_model_validation(BASE_DIR, self.models)
        self.assertGreater(len(val_df), 40)
        failed = val_df[~val_df["passed"]]
        self.assertEqual(len(failed), 0, f"Failed validation checks:\n{failed}")


if __name__ == "__main__":
    unittest.main()

