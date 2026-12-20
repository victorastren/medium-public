"""Unit tests for transverse spatial binning, duplicate-ensemble invariance, equal transect weighting, bootstrap reproducibility, and monotonic Hermite edge reconstruction (Sections 7.1-7.2)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from river_crossing.adcp import (
    Phase2Config,
    RawADCPTransect,
    SessionBankGeometry,
    TransectSampleTrack,
    assign_hydraulic_stages,
    bin_and_aggregate_transect_velocities,
    bootstrap_transect_profiles,
    estimate_section_geometry,
    evaluate_monotonic_hermite_edge,
    evaluate_transect_qc,
    quantify_axis_rotation_sensitivity,
    register_transects,
    run_section_8_4_validation,
    sort_transect_ids_chronologically,
    standardize_transect,
)
from river_crossing.adcp.validation import _kinematic_speed_residual
from river_crossing.flows import ParabolicLongitudinalFlow
from river_crossing.solvers import solve_optimal_longitudinal
from tests.test_adcp_reader import make_synthetic_mat_dict


class TestADCPProfiles(unittest.TestCase):
    def test_duplicate_ensembles_do_not_alter_spatial_weighting(self) -> None:
        # Three distinct observations in bin [0, 2] with values [1.0, 1.2, 2.0] -> median 1.2
        # If the value 2.0 were duplicated 10 times without deduplication, median would jump to 2.0!
        t_base = np.array([10.0, 11.0, 12.0], dtype=np.float64)
        y_base = np.array([0.4, 1.0, 1.6], dtype=np.float64)
        ux_base = np.array([1.0, 1.2, 2.0], dtype=np.float64)
        uy_base = np.zeros(3, dtype=np.float64)

        trk_clean = TransectSampleTrack(
            "T1", "PY13", "S1", "HQC", "373", "R_to_L",
            t_base, y_base, ux_base, uy_base, np.ones(3, dtype=np.bool_),
        )

        dup_idx = [0, 1, 2] + [2] * 10
        trk_dup = TransectSampleTrack(
            "T1", "PY13", "S1", "HQC", "373", "R_to_L",
            t_base[dup_idx], y_base[dup_idx], ux_base[dup_idx], uy_base[dup_idx],
            np.ones(len(dup_idx), dtype=np.bool_),
        )

        _, mp_clean = bin_and_aggregate_transect_velocities(
            [trk_clean], wetted_width_m=2.0, bin_width_m=2.0, min_contributing_transects=1
        )
        _, mp_dup = bin_and_aggregate_transect_velocities(
            [trk_dup], wetted_width_m=2.0, bin_width_m=2.0, min_contributing_transects=1
        )

        self.assertAlmostEqual(float(mp_clean.loc[0, "u_x_mean_m_s"]), 1.2, places=14)
        self.assertAlmostEqual(float(mp_dup.loc[0, "u_x_mean_m_s"]), 1.2, places=14)
        self.assertAlmostEqual(
            float(mp_clean.loc[0, "u_x_mean_of_means_m_s"]),
            float(mp_dup.loc[0, "u_x_mean_of_means_m_s"]),
            places=14,
        )

    def test_equal_transect_weighting_independent_of_sampling_density(self) -> None:
        # Slow survey transect has 400 samples at u_x = 1.0 m/s; fast survey transect has 4 samples at u_x = 2.0 m/s.
        # Equal-transect-weighted mean MUST be 1.50 m/s (NOT ensemble-weighted 408/404 = 1.0099 m/s).
        trk_slow = TransectSampleTrack(
            "SLOW", "PY13", "S1", "HQC", "373", "R_to_L",
            np.arange(400, dtype=np.float64),
            np.linspace(0.05, 0.95, 400),
            np.full(400, 1.0),
            np.zeros(400),
            np.ones(400, dtype=np.bool_),
        )
        trk_fast = TransectSampleTrack(
            "FAST", "PY13", "S1", "HQC", "373", "L_to_R",
            np.arange(4, dtype=np.float64),
            np.linspace(0.1, 0.9, 4),
            np.full(4, 2.0),
            np.zeros(4),
            np.ones(4, dtype=np.bool_),
        )

        _, mp = bin_and_aggregate_transect_velocities(
            [trk_slow, trk_fast], wetted_width_m=1.0, bin_width_m=1.0, min_contributing_transects=2
        )
        self.assertAlmostEqual(float(mp.loc[0, "u_x_mean_m_s"]), 1.50, places=14)

    def test_bootstrap_seed_reproducibility(self) -> None:
        rng = np.random.default_rng(99)
        mat = rng.normal(1.3, 0.15, size=(20, 12))
        b1 = bootstrap_transect_profiles(mat, n_replicates=250, seed=42)
        b2 = bootstrap_transect_profiles(mat, n_replicates=250, seed=42)
        b3 = bootstrap_transect_profiles(mat, n_replicates=250, seed=43)

        np.testing.assert_array_equal(b1["boot_ux"], b2["boot_ux"])
        np.testing.assert_array_equal(b1["ci_ux_low"], b2["ci_ux_low"])
        self.assertFalse(np.allclose(b1["boot_ux"], b3["boot_ux"]))

        # Verify block_size = 4 bootstrap runs cleanly and reproducibly
        b4_a = bootstrap_transect_profiles(mat, n_replicates=250, seed=42, block_size=4)
        b4_b = bootstrap_transect_profiles(mat, n_replicates=250, seed=42, block_size=4)
        np.testing.assert_array_equal(b4_a["boot_ux"], b4_b["boot_ux"])

    def test_chronological_transect_sorting_beats_lexicographical_numbers(self) -> None:
        # Sequential IDs (_1, _2, _10) sort lexicographically as (_1, _10, _2),
        # but chronological sorting by measurement start time must preserve (_1, _2, _10).
        df = pd.DataFrame(
            {
                "transect_id": ["S2_PY17_10", "S2_PY17_1", "S2_PY17_2", "S2_PY17_2"],
                "start_time_s": [340201000.0, 340200100.0, 340200200.0, 340200200.0],
            }
        )
        ordered, is_chrono = sort_transect_ids_chronologically(df)
        self.assertTrue(is_chrono)
        self.assertEqual(ordered, ["S2_PY17_1", "S2_PY17_2", "S2_PY17_10"])

    def test_hydraulic_stage_assignment_preserves_archive_session_and_flags_ramps(self) -> None:
        cfg = Phase2Config.from_toml()
        samples = [
            ("T_S2", "S2", "2010-10-13T13:20:00.00", "2010-10-13T13:24:00.00", "S2", False),
            ("T_RAMP1", "S2", "2010-10-13T14:15:00.00", "2010-10-13T14:19:00.00", "transition_S2_S2Bis", True),
            ("T_S2BIS", "S2", "2010-10-13T15:00:00.00", "2010-10-13T15:04:00.00", "S2Bis", False),
            ("T_RAMP2", "S4", "2010-10-14T14:35:00.00", "2010-10-14T14:39:00.00", "transition_S4_S4Bis", True),
            ("T_S4BIS", "S4", "2010-10-14T15:10:00.00", "2010-10-14T15:14:00.00", "S4Bis", False),
        ]
        transects = []
        for tid, arch_sess, t0_iso, t1_iso, _, _ in samples:
            tr = standardize_transect(
                RawADCPTransect(tid, f"{arch_sess}/{arch_sess}_PY13_M9_HQC/{tid}.mat", arch_sess, "PY13", "HQC", "M9", make_synthetic_mat_dict())
            )
            tr.metadata["start_time_iso"] = t0_iso
            tr.metadata["end_time_iso"] = t1_iso
            transects.append(tr)

        assigned = assign_hydraulic_stages(transects, cfg)
        for tr, (_, arch_sess, _, _, exp_stage, exp_ramp) in zip(assigned, samples):
            self.assertEqual(tr.metadata["archive_session_id"], arch_sess)
            self.assertEqual(tr.session_id, exp_stage)
            self.assertEqual(tr.metadata["is_transition_ramp"], exp_ramp)
            self.assertFalse(tr.metadata["stage_boundary_overlap"])
            self.assertFalse(tr.metadata["hydraulic_stage_unmatched"])

    def test_stage_boundary_overlap_and_unmatched_timestamps_are_flagged_and_rejected(self) -> None:
        cfg = Phase2Config.from_toml()

        def _make_tr(tid: str, t0_iso: str, t1_iso: str) -> object:
            md = make_synthetic_mat_dict(n_ens=25, n_cells=10, start_edge=1)
            md["System"]["Step"] = np.concatenate([[2], np.full(23, 3), [4]])
            md["Summary"]["Track"] = np.column_stack([np.zeros(25), np.linspace(0.0, 62.0, 25)])
            tr = standardize_transect(
                RawADCPTransect(tid, f"S2/S2_PY13_M9_HQC/{tid}.mat", "S2", "PY13", "HQC", "M9", md)
            )
            tr.easting_m = np.full(25, 717575.0)
            tr.northing_m = 5099900.0 + np.linspace(0.0, 62.0, 25)
            tr.metadata["start_time_iso"] = t0_iso
            tr.metadata["end_time_iso"] = t1_iso
            return tr

        tr_clean = _make_tr("T_CLEAN", "2010-10-13T13:10:00.00", "2010-10-13T13:14:00.00")
        tr_overlap = _make_tr("T_OVLP", "2010-10-13T13:59:30.00", "2010-10-13T14:03:20.00")
        tr_unmatched = _make_tr("T_UNM", "2010-10-15T12:00:00.00", "2010-10-15T12:04:00.00")

        assigned = assign_hydraulic_stages([tr_clean, tr_overlap, tr_unmatched], cfg)  # type: ignore[list-item]
        self.assertTrue(assigned[1].metadata["stage_boundary_overlap"])
        self.assertFalse(assigned[1].metadata["hydraulic_stage_unmatched"])
        self.assertEqual(assigned[1].session_id, "overlap_S2_to_transition_S2_S2Bis")

        self.assertTrue(assigned[2].metadata["hydraulic_stage_unmatched"])
        self.assertFalse(assigned[2].metadata["stage_boundary_overlap"])
        self.assertEqual(assigned[2].session_id, "unmatched")
        self.assertEqual(assigned[2].metadata["archive_session_id"], "S2")

        geom = estimate_section_geometry(assigned, "PY13")
        regs = register_transects(assigned, {"PY13": geom}, cfg)
        qc_ov = evaluate_transect_qc(regs[1])
        qc_un = evaluate_transect_qc(regs[2])
        self.assertFalse(qc_ov.accepted)
        self.assertIn("hydraulic_stage_boundary_overlap", qc_ov.rejection_reasons)
        self.assertFalse(qc_un.accepted)
        self.assertIn("unmatched_hydraulic_stage_timestamp", qc_un.rejection_reasons)

    def test_section_8_4_shared_shape_beta_recovery_and_blocked_cv(self) -> None:
        from scipy.special import betaln

        cfg = Phase2Config.from_toml()
        a_true, b_true = 0.65, 0.25
        log_c = -float(betaln(a_true + 1.0, b_true + 1.0))
        L = 75.0
        n_bins = 75
        centers = np.linspace(0.5, 74.5, n_bins)
        Y = centers / L
        shape = np.exp(log_c + a_true * np.log(Y) + b_true * np.log(1.0 - Y))

        rng = np.random.default_rng(7)
        tb_rows: list[dict[str, object]] = []
        mp_rows: list[dict[str, object]] = []
        bank_geoms: dict[tuple[str, str], SessionBankGeometry] = {}

        for stage_id, U_s in (("S3", 0.70), ("S1", 1.15), ("S2Bis", 1.80)):
            bank_geoms[("PY13", stage_id)] = SessionBankGeometry(
                "PY13", stage_id, 10, "synthetic", 0.0, L, L, 4.5, 70.5, 66.0, 4.5, 4.5, "Sloped", "Sloped", 0.5
            )
            mat = U_s * shape[None, :] + rng.normal(0.0, 0.015, size=(10, n_bins))
            for i in range(10):
                for b in range(4, 71):
                    tb_rows.append(
                        {
                            "section_id": "PY13",
                            "session_id": stage_id,
                            "representation": "upper_025_075",
                            "bin_width_m": 1.0,
                            "transect_id": f"{stage_id}_{i:02d}",
                            "start_time_s": 1000.0 + i * 60.0,
                            "bin_idx": b,
                            "u_x_median_m_s": float(mat[i, b]),
                        }
                    )
            for b in range(n_bins):
                mp_rows.append(
                    {
                        "section_id": "PY13",
                        "session_id": stage_id,
                        "representation": "upper_025_075",
                        "bin_width_m": 1.0,
                        "bin_idx": b,
                        "y_center_m": float(centers[b]),
                        "well_supported": bool(4 <= b <= 70),
                        "u_x_mean_m_s": float(np.mean(mat[:, b])),
                    }
                )

        cv_df, unc_df, sh_df = run_section_8_4_validation(
            pd.DataFrame(tb_rows), pd.DataFrame(mp_rows), bank_geoms, cfg, n_bootstrap=40
        )
        self.assertFalse(cv_df.empty)
        self.assertFalse(unc_df.empty)
        pooled_shape = sh_df.loc[
            (sh_df["session_id"] == "ALL_STABLE_STAGES_MEAN")
            & (sh_df["comparison_mode"] == "shape_only_matched_U")
        ].iloc[0]
        pooled_scale = sh_df.loc[
            (sh_df["session_id"] == "ALL_STABLE_STAGES_MEAN")
            & (sh_df["comparison_mode"] == "best_fit_scale_and_shape")
        ].iloc[0]
        self.assertAlmostEqual(float(pooled_shape["shared_a"]), a_true, delta=0.05)
        self.assertAlmostEqual(float(pooled_shape["shared_b"]), b_true, delta=0.05)
        self.assertLess(float(pooled_shape["shared_shape_blocked_cv_rmse_m_s"]), 0.035)
        self.assertLess(float(pooled_scale["shared_shape_blocked_cv_rmse_m_s"]), 0.015)

    def test_section_8_4_unequal_cv_folds_and_low_sample_exclusion(self) -> None:
        from scipy.special import betaln

        cfg = Phase2Config.from_toml()
        a_true, b_true = 0.50, 0.35
        log_c = -float(betaln(a_true + 1.0, b_true + 1.0))
        L = 80.0
        n_bins = 80
        centers = np.linspace(0.5, 79.5, n_bins)
        Y = centers / L
        shape = np.exp(log_c + a_true * np.log(Y) + b_true * np.log(1.0 - Y))

        rng = np.random.default_rng(19)
        tb_rows: list[dict[str, object]] = []
        mp_rows: list[dict[str, object]] = []
        bank_geoms: dict[tuple[str, str], SessionBankGeometry] = {}

        # Two well-sampled stages (n=10 -> 5 CV folds) + one low-sample stage (n=5 -> 2 CV folds)
        for stage_id, U_s, n_tr in (("S3", 0.70, 10), ("S1", 1.10, 10), ("S4Bis", 1.35, 5)):
            bank_geoms[("PY17", stage_id)] = SessionBankGeometry(
                "PY17", stage_id, n_tr, "synthetic", 0.0, L, L, 4.5, 75.5, 71.0, 4.5, 4.5, "Sloped", "Sloped", 0.5
            )
            mat = U_s * shape[None, :] + rng.normal(0.0, 0.02, size=(n_tr, n_bins))
            for i in range(n_tr):
                for b in range(4, 76):
                    tb_rows.append(
                        {
                            "section_id": "PY17",
                            "session_id": stage_id,
                            "representation": "upper_025_075",
                            "bin_width_m": 1.0,
                            "transect_id": f"{stage_id}_{i:02d}",
                            "start_time_s": 2000.0 + i * 60.0,
                            "bin_idx": b,
                            "u_x_median_m_s": float(mat[i, b]),
                        }
                    )
            for b in range(n_bins):
                mp_rows.append(
                    {
                        "section_id": "PY17",
                        "session_id": stage_id,
                        "representation": "upper_025_075",
                        "bin_width_m": 1.0,
                        "bin_idx": b,
                        "y_center_m": float(centers[b]),
                        "well_supported": bool(4 <= b <= 75),
                        "u_x_mean_m_s": float(np.mean(mat[:, b])),
                    }
                )

        _, _, sh_df = run_section_8_4_validation(
            pd.DataFrame(tb_rows), pd.DataFrame(mp_rows), bank_geoms, cfg, n_bootstrap=30
        )
        all_sub = sh_df.loc[
            (sh_df["stage_subset"] == "all_stable_stages")
            & (sh_df["comparison_mode"] == "shape_only_matched_U")
        ].set_index("session_id")
        # Well-sampled stages must retain all 5 folds instead of being truncated to 2 by S4Bis
        self.assertEqual(int(all_sub.loc["S3", "n_cv_blocks_evaluated"]), 5)
        self.assertEqual(int(all_sub.loc["S1", "n_cv_blocks_evaluated"]), 5)
        self.assertEqual(int(all_sub.loc["S4Bis", "n_cv_blocks_evaluated"]), 2)
        # Both block-1 and block-2 shared-shape CIs and LOSO RMSE must be populated
        self.assertTrue(math.isfinite(float(all_sub.loc["S1", "shared_a_block2_ci_low"])))
        self.assertTrue(math.isfinite(float(all_sub.loc["S1", "shared_a_block2_ci_high"])))
        self.assertTrue(math.isfinite(float(all_sub.loc["S1", "loso_shared_shape_rmse_m_s"])))
        # Exclusion subset without low-sample S4Bis must also be generated
        excl_sub = sh_df.loc[sh_df["stage_subset"] == "well_sampled_stages_excl_low_n"]
        self.assertFalse(excl_sub.empty)
        self.assertNotIn("S4Bis", set(excl_sub["session_id"].tolist()))

    def test_boundary_assisted_kinematic_residual_is_nan(self) -> None:
        fl = ParabolicLongitudinalFlow(river_width=80.0, mean_speed=1.5)
        res = solve_optimal_longitudinal(fl, river_width=80.0, boat_speed=1.5)
        self.assertEqual(res.status.value, "optimal_boundary_assisted")
        self.assertTrue(math.isnan(_kinematic_speed_residual(res, fl, 1.5)))

    def test_axis_rotation_sensitivity_matches_exact_sine_leakage(self) -> None:
        cfg = Phase2Config.from_toml()
        y = np.linspace(5.0, 65.0, 61)
        mp_df = pd.DataFrame(
            {
                "section_id": "PY13",
                "session_id": "S1",
                "representation": "upper_025_075",
                "bin_width_m": 1.0,
                "y_center_m": y,
                "well_supported": True,
                "u_x_mean_m_s": np.full_like(y, 1.5),
                "u_y_mean_m_s": np.zeros_like(y),
            }
        )
        rot_df = quantify_axis_rotation_sensitivity(mp_df, cfg)
        row_2 = rot_df.loc[np.isclose(rot_df["delta_alpha_deg"], 2.0)].iloc[0]
        self.assertAlmostEqual(float(row_2["u_y_mean_m_s"]), -1.5 * math.sin(math.radians(2.0)), places=10)
        self.assertAlmostEqual(float(row_2["R_perp"]), math.tan(math.radians(2.0)), places=10)
        self.assertAlmostEqual(float(row_2["zero_mean_uy_angle_deg"]), 0.0, places=10)

    def test_monotonic_hermite_edge_prevents_overshoot_and_reversal(self) -> None:
        xi = np.linspace(0.0, 5.0, 201)
        # Case with opposing interior derivative du/dxi = -0.35 while u_join = +1.1 > 0
        u_vals, _, _, clamped = evaluate_monotonic_hermite_edge(xi, d_edge=5.0, u_join=1.1, du_dxi_join=-0.35)
        self.assertTrue(clamped)
        self.assertAlmostEqual(float(u_vals[0]), 0.0, places=14)
        self.assertAlmostEqual(float(u_vals[-1]), 1.1, places=14)
        self.assertTrue(bool(np.all(np.diff(u_vals) >= -1e-14)))
        self.assertTrue(bool(np.all((u_vals >= 0.0) & (u_vals <= 1.1 + 1e-14))))


if __name__ == "__main__":
    unittest.main()

