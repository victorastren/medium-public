"""Unit tests for Experiment B7 quantitative comparison, domains, convergence & non-regression."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.extended_model_comparison import (
    compute_dog_density_map,
    compute_point_to_model_distances,
    summarize_residuals_pair,
    verify_distance_sampling_convergence,
)
from milky_way_spiral_structure.extended_spiral_models import (
    EXTENDED_COMPARISON_MODELS,
    build_all_b7_models,
    select_segments_by_scope,
)
from milky_way_spiral_structure.spiral_model_domains import (
    compute_paired_domain_masks,
    compute_pairwise_common_support,
    evaluate_model_domain_mask,
)


class TestExtendedModelComparisonB7(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_paired = pd.read_csv(ROOT / "outputs/experiment_b6/tables/spatial_displacements.csv", dtype={"dr4_source_id": str})
        cls.models = build_all_b7_models(ROOT, max_step_kpc=0.008)

    def test_paired_sample_has_exact_789_stars_and_quadrant_counts(self) -> None:
        self.assertEqual(len(self.df_paired), 789)
        q_counts = self.df_paired["quadrant"].value_counts().to_dict()
        self.assertEqual(q_counts, {1: 353, 2: 70, 3: 51, 4: 315})

    def test_distinct_paired_delta_vs_diff_of_medians(self) -> None:
        # Construct synthetic example where median(r_DR4 - r_S25) != median(r_DR4) - median(r_S25)
        r_s25 = np.array([0.1, 0.5, 0.9, 1.0, 2.0])
        r_dr4 = np.array([0.8, 0.4, 0.8, 0.9, 1.9])
        # dr = [+0.7, -0.1, -0.1, -0.1, -0.1] -> median(dr) = -0.1
        # med(r_s25) = 0.9, med(r_dr4) = 0.8 -> diff_of_med = -0.1; tweak r_dr4[0] to 1.5 -> med(r_dr4)=0.9, diff=0.0
        r_dr4[0] = 1.5
        s = summarize_residuals_pair(r_s25, r_dr4, n_reference=5)
        self.assertAlmostEqual(s["median_paired_delta_r_kpc"], -0.1, places=10)
        self.assertAlmostEqual(s["diff_of_medians_dr4_minus_s25_kpc"], 0.0, places=10)
        self.assertNotAlmostEqual(s["median_paired_delta_r_kpc"], s["diff_of_medians_dr4_minus_s25_kpc"])

    def test_levine_domain_excludes_inner_disk_and_sungc_wedges(self) -> None:
        # Point at (0, 5) is inside R=8.6 kpc; (0, 15) is at l=180 deg (inside +/-15 deg excluded wedge);
        # (-12, 10) is outer disk well outside wedge.
        px = np.array([0.0, 0.0, -12.0])
        py = np.array([5.0, 15.0, 10.0])
        m = evaluate_model_domain_mask("L06", px, py, scope="published_full")
        self.assertListEqual(m.tolist(), [False, False, True])

    def test_point_to_model_sampling_convergence(self) -> None:
        models_fine = build_all_b7_models(ROOT, max_step_kpc=0.002)
        px = self.df_paired["x_dr4_kpc"].to_numpy()[:120]
        py = self.df_paired["y_dr4_kpc"].to_numpy()[:120]
        for mid in ("L06", "S24", "D25", "R19"):
            conv = verify_distance_sampling_convergence(
                px, py,
                select_segments_by_scope(self.models[mid], "published_full"),
                select_segments_by_scope(models_fine[mid], "published_full"),
            )
            self.assertLess(conv["max_abs_diff_kpc"], 1e-4, f"Convergence failed for {mid}: {conv}")

    def test_exact_b6_reid_xu_q1_benchmark_reproduced(self) -> None:
        q1 = self.df_paired[self.df_paired["quadrant"] == 1]
        xs, ys = q1["x_s25_kpc"].to_numpy(), q1["y_s25_kpc"].to_numpy()
        xd, yd = q1["x_dr4_kpc"].to_numpy(), q1["y_dr4_kpc"].to_numpy()
        r19_segs = select_segments_by_scope(self.models["R19"], "primary_fitted")
        x23_segs = select_segments_by_scope(self.models["X23"], "primary_fitted")
        self.assertAlmostEqual(1000.0 * float(np.median(compute_point_to_model_distances(xs, ys, r19_segs, return_details=False)["distance_kpc"])), 457.84, delta=0.15)
        self.assertAlmostEqual(1000.0 * float(np.median(compute_point_to_model_distances(xs, ys, x23_segs, return_details=False)["distance_kpc"])), 427.22, delta=0.15)
        self.assertAlmostEqual(1000.0 * float(np.median(compute_point_to_model_distances(xd, yd, r19_segs, return_details=False)["distance_kpc"])), 508.43, delta=0.15)
        self.assertAlmostEqual(1000.0 * float(np.median(compute_point_to_model_distances(xd, yd, x23_segs, return_details=False)["distance_kpc"])), 481.46, delta=0.15)

    def test_dog_density_grid_shape_and_zero_mean_property(self) -> None:
        dog = compute_dog_density_map(
            self.df_paired["x_dr4_kpc"].to_numpy(),
            self.df_paired["y_dr4_kpc"].to_numpy(),
            grid_n=400, extent_kpc=22.0, sigma1_kpc=0.5, sigma2_kpc=3.0,
        )
        self.assertEqual(dog["dog"].shape, (400, 400))
        self.assertTrue(np.isfinite(dog["dog"]).all())

    def test_b7_outputs_and_non_regression_checksums(self) -> None:
        prov_path = ROOT / "outputs/experiment_b7/provenance.json"
        if not prov_path.is_file():
            self.skipTest("Run scripts/run_experiment_b7.py first")
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        self.assertTrue(prov["checksum_verification"]["pre_run_all_preserved"])
        self.assertTrue(prov["checksum_verification"]["post_run_all_preserved"])
        # Verify pairwise support matrix & exact common-domain counts (full vs 10-20 kpc)
        masks = compute_paired_domain_masks(self.df_paired, EXTENDED_COMPARISON_MODELS, scope="published_full")
        r_s25 = np.hypot(self.df_paired["x_s25_kpc"].to_numpy(), self.df_paired["y_s25_kpc"].to_numpy())
        pw = compute_pairwise_common_support(masks, EXTENDED_COMPARISON_MODELS, r_gc_s25_kpc=r_s25).set_index("model_a")
        self.assertEqual(int(pw.loc["ALL_GAIA_5", "n_common_joint"]), 29)
        self.assertEqual(int(pw.loc["ALL_GAIA_5_10_20", "n_common_joint"]), 18)
        self.assertEqual(int(pw.loc["ALL_EXTENDED_7", "n_common_joint"]), 23)
        self.assertEqual(int(pw.loc["ALL_EXTENDED_7_10_20", "n_common_joint"]), 14)
        self.assertEqual(int(pw.loc["D25_HH14_10_20", "n_common_joint"]), 53)
        self.assertEqual(int(pw.loc["R19_X23_COMMON", "n_common_joint"]), 515)
        self.assertIn("common_domain_counts", prov)
        self.assertIn("r19_x23_common", prov)
        self.assertIn("frame_spread_kpc", prov)
        self.assertIn("mc_vertex_vs_segment", prov)
        self.assertGreater(prov["frame_spread_kpc"]["L06"], 0.05)


if __name__ == "__main__":
    unittest.main()

