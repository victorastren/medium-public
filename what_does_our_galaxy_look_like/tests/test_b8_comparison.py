"""Unit tests for Experiment B8 comparison engine, f_sup, reconciliation, and non-regression."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.b8_catalog_matching import build_sample_reconciliation
from milky_way_spiral_structure.b8_lin_reproduction import (
    compute_supported_arm_fraction,
    published_lin_benchmarks,
)
from milky_way_spiral_structure.b8_model_comparison import (
    _paired_bootstrap_median,
    evaluate_b8_domain_mask,
    run_b8_full_comparison,
)
from milky_way_spiral_structure.b8_spiral_models import build_all_b8_models
from milky_way_spiral_structure.extended_spiral_models import ExtendedSpiralSegment


class TestB8Comparison(unittest.TestCase):
    def test_f_sup_analytical_straight_segment(self) -> None:
        # 10 kpc horizontal line from (0, 5) to (10, 5); 1 star at (2.5, 5), r_sup=0.5 -> ~1.0/10 = 0.10
        x = np.linspace(0.0, 10.0, 101)
        y = np.full_like(x, 5.0)
        seg = ExtendedSpiralSegment(
            model_id="TEST", variant_id="t", arm_id_native="a", arm_id_canonical="a",
            segment_id="s", geometry_origin="test", constraint_status="primary_fit",
            native_r_sun_kpc=8.122, native_rotation_model="test",
            azimuth_min_deg=0.0, azimuth_max_deg=10.0,
            source_reference="test", gaia_variant_status="test",
            x_native_kpc=x, y_native_kpc=y, x_harmonized_kpc=x, y_harmonized_kpc=y,
        )
        res = compute_supported_arm_fraction(
            np.array([2.5]), np.array([5.0]), [seg],
            frame_mode="harmonized", r_gc_max_kpc=20.0, r_sup_kpc=0.5, arc_step_kpc=0.01,
        )
        self.assertAlmostEqual(res["f_sup"], 0.10, delta=0.005)

    def test_lin_published_discrepancy_documented(self) -> None:
        df = published_lin_benchmarks()
        r19 = df[(df["sample_key"] == "all") & (df["model_id"] == "R19")].iloc[0]
        self.assertEqual(r19["pub_f_sup_table1"], 0.48)
        self.assertEqual(r19["pub_f_sup_prose"], 0.44)

    def test_bootstrap_reproducibility(self) -> None:
        d = np.array([-0.1, 0.0, 0.05, 0.12, 0.20, 0.30, 0.45])
        r1 = _paired_bootstrap_median(d, n_draws=500, seed=42)
        r2 = _paired_bootstrap_median(d, n_draws=500, seed=42)
        self.assertEqual(r1, r2)

    def test_sample_reconciliation_counts(self) -> None:
        recon = build_sample_reconciliation(BASE_DIR)
        s = recon["summary"].set_index("sample_id")["n_sources"].to_dict()
        self.assertEqual(s["S25_PARENT"], 3424)
        self.assertEqual(s["S25_SELECTED"], 983)
        self.assertEqual(s["B6_PAIRED"], 789)
        self.assertEqual(s["L26_PARENT_PUBLISHED"], 985)

    def test_domain_masks_return_bool_arrays(self) -> None:
        xs = np.array([0.0, 5.0, -10.0, 25.0])
        ys = np.array([8.122, 5.0, 10.0, 0.0])
        for mid in ("TC93", "CG21", "L26_NEW", "V95", "D00_NIR", "LEM22"):
            m = evaluate_b8_domain_mask(mid, xs, ys)
            self.assertEqual(m.dtype, bool)
            self.assertEqual(len(m), 4)

    def test_b6_b7_non_regression_benchmarks(self) -> None:
        models = build_all_b8_models(BASE_DIR)
        comp = run_b8_full_comparison(BASE_DIR, models, n_boot=200)
        bench = comp["non_regression_benchmarks"]
        failed = bench[~bench["passed"]]
        self.assertEqual(len(failed), 0, f"Non-regression benchmark failures:\n{failed}")


if __name__ == "__main__":
    unittest.main()

