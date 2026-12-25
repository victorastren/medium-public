"""Unit tests for Experiment B5: Far-Side Maser Constraints (Lin et al. 2026)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from milky_way_spiral_structure.far_side_masers import (
    MC_SEED,
    build_lin_far_side_compilation_df,
    build_lin_new_masers_df,
    compute_parallax_likelihood_stats,
    run_b5_pipeline,
)

ROOT = Path(__file__).resolve().parents[1]


class TestFarSideMasersB5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.res = run_b5_pipeline(ROOT, seed=MC_SEED, n_draws=2000)

    def test_table_counts_and_foreground_exclusion(self) -> None:
        df_new = self.res["df_new"]
        df_b1 = self.res["df_b1"]
        self.assertEqual(len(df_new), 8)
        self.assertEqual(int(df_new["is_far_side"].sum()), 7)
        fg = df_new[~df_new["is_far_side"]]
        self.assertEqual(list(fg["source_id"]), ["G025.65+01.05"])
        self.assertEqual(len(df_b1), 41)
        self.assertEqual(int((df_b1["assigned_arm_b1"] == "Sagittarius").sum()), 20)
        self.assertEqual(int((df_b1["assigned_arm_b1"] == "Perseus").sum()), 21)
        self.assertEqual(int(df_b1["is_new_lin_2026"].sum()), 7)

    def test_no_duplicate_norm_ids_in_updated_or_expanded(self) -> None:
        # Baseline keeps exact 204 Xu rows (note G123.06-06.30 has 2 components in Xu 2023)
        self.assertEqual(len(self.res["samples"]["baseline"]), 204)
        for name in ("lin_7_far_side",):
            s = self.res["samples"][name]
            self.assertEqual(len(s), s["norm_id"].nunique(), f"Duplicates found in {name}")
        # Check no Table 1 source is duplicated in updated or expanded
        t1_ids = set(self.res["df_new"]["norm_id"])
        for name in ("updated", "expanded"):
            s = self.res["samples"][name]
            counts = s[s["norm_id"].isin(t1_ids)]["norm_id"].value_counts()
            self.assertTrue((counts == 1).all(), f"Duplicate Lin Table 1 source in {name}: {counts}")

    def test_preliminary_nominal_distance_benchmarks(self) -> None:
        benchmarks = {
            "G011.90-00.10": 1.11,
            "G015.09+00.19": 1.93,
            "G019.27+00.35": 2.42,
            "G018.74-00.23": 2.43,
            "G019.61-00.13": 2.95,
            "G027.87-00.24": 4.41,
            "G030.32+00.07": 5.09,
        }
        src_j = self.res["df_src_junction"].set_index("source_id")
        for sid, exp_sep in benchmarks.items():
            got = float(src_j.loc[sid, "s1_sep_nominal_kpc"])
            self.assertAlmostEqual(got, exp_sep, delta=0.05, msg=f"Benchmark mismatch for {sid}: got {got}, exp {exp_sep}")

    def test_baseline_junction_coverage_matches_experiment_b(self) -> None:
        cov = self.res["df_coverage"].set_index("sample")
        # Experiment B baseline: 0, 0, 0, 0, 1 for Xu 204 masers; 0, 0, 0, 2, 5 for Q<5 young Cepheids
        for col, exp_xu, exp_ceph in [
            ("r_0.5_kpc", 0, 0),
            ("r_1.0_kpc", 0, 0),
            ("r_1.5_kpc", 0, 0),
            ("r_2.0_kpc", 0, 2),
            ("r_3.0_kpc", 1, 5),
        ]:
            self.assertEqual(int(cov.loc["Xu2023_baseline_204", col]), exp_xu)
            self.assertEqual(int(cov.loc["Cepheids_lt100Myr_Qlt5_983", col]), exp_ceph)
        # New 7 Lin far-side masers: 0, 0, 1, 2, 5
        for col, exp_lin in [
            ("r_0.5_kpc", 0), ("r_1.0_kpc", 0), ("r_1.5_kpc", 1), ("r_2.0_kpc", 2), ("r_3.0_kpc", 5),
        ]:
            self.assertEqual(int(cov.loc["Lin2026_new_7_far_side", col]), exp_lin)

    def test_parallax_likelihood_handles_noisy_parallaxes(self) -> None:
        # G015.09+00.19 has sigma_plx/plx > 100% (0.034 +/- 0.055)
        st = compute_parallax_likelihood_stats(0.034, 0.055, prior="edsd_2kpc")
        self.assertTrue(np.isfinite(st["d_median_kpc"]))
        self.assertGreater(st["d_median_kpc"], 0.0)
        self.assertLess(st["d_p16_kpc"], st["d_median_kpc"])
        self.assertLess(st["d_median_kpc"], st["d_p84_kpc"])

    def test_mc_reproducibility_with_fixed_seed(self) -> None:
        r2 = run_b5_pipeline(ROOT, seed=MC_SEED, n_draws=2000)
        pd.testing.assert_frame_equal(self.res["df_src_junction"], r2["df_src_junction"])
        pd.testing.assert_frame_equal(self.res["df_mc"], r2["df_mc"])


if __name__ == "__main__":
    unittest.main()

