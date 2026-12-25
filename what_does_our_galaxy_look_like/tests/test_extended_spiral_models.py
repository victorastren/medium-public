"""Unit tests for Experiment B7 extended spiral-arm model geometries and validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.extended_spiral_models import (
    EXTENDED_COMPARISON_MODELS,
    GAIA_COMPARISON_MODELS,
    HH14_TABLE4,
    LEVINE_2006_TABLE1,
    SUN_2024_TABLE1_VARIANTS,
    build_all_b7_models,
    evaluate_hh14_pl_pitch_deg,
    evaluate_hh14_pl_radius,
    evaluate_levine_radius,
    evaluate_sun24_radius,
    levine_polar_to_common_native,
    select_segments_by_scope,
)
from milky_way_spiral_structure.spiral_model_validation import (
    validate_all_new_models,
    verify_against_spiralmap_and_gaia_fig22,
)


class TestExtendedSpiralModelsB7(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = build_all_b7_models(ROOT, max_step_kpc=0.01)

    def test_all_seven_primary_models_and_groups_present(self) -> None:
        self.assertEqual(len(GAIA_COMPARISON_MODELS), 5)
        self.assertEqual(len(EXTENDED_COMPARISON_MODELS), 7)
        self.assertIn("HH14_HII", EXTENDED_COMPARISON_MODELS)
        self.assertIn("HH14_MULTI", EXTENDED_COMPARISON_MODELS)
        for mid in EXTENDED_COMPARISON_MODELS:
            self.assertIn(mid, self.models)
            self.assertGreater(len(self.models[mid]), 0)

    def test_levine_solar_circle_crossings_and_pitch_angles(self) -> None:
        for rec in LEVINE_2006_TABLE1:
            r0 = float(evaluate_levine_radius(rec["phi0_deg"], rec["phi0_deg"], rec["pitch_deg"], r0_kpc=8.5))
            self.assertAlmostEqual(r0, 8.5, places=10)
            eps = 1e-4
            rp = float(evaluate_levine_radius(rec["phi0_deg"] + 25.0 + eps, rec["phi0_deg"], rec["pitch_deg"], r0_kpc=8.5))
            rm = float(evaluate_levine_radius(rec["phi0_deg"] + 25.0 - eps, rec["phi0_deg"], rec["pitch_deg"], r0_kpc=8.5))
            psi_num = float(np.rad2deg(np.arctan((np.log(rp) - np.log(rm)) / np.deg2rad(2.0 * eps))))
            self.assertAlmostEqual(psi_num, rec["pitch_deg"], places=6)
        # Orientation: phi=180 deg points to Sun (+Y)
        x180, y180 = levine_polar_to_common_native(8.5, 180.0)
        self.assertAlmostEqual(float(x180), 0.0, places=10)
        self.assertAlmostEqual(float(y180), 8.5, places=10)

    def test_hou_han_two_prescriptions_distinct_and_radian_pitch_verified(self) -> None:
        # Retain HH14_HII and HH14_MULTI as separate prescriptions with distinct coefficients
        c_hii = HH14_TABLE4["HH14_HII_R83"]["pl_arms"][4]
        c_mul = HH14_TABLE4["HH14_MULTI_R83"]["pl_arms"][4]
        self.assertNotAlmostEqual(c_hii["a"], c_mul["a"], places=2)
        # Verify theta > 360 deg preserved in sampled segments
        max_az = max(s.azimuth_max_deg for s in self.models["HH14_MULTI"])
        self.assertGreater(max_az, 600.0)
        # Verify pitch derivative formula
        rec = HH14_TABLE4["HH14_HII_R83"]["pl_arms"][1]  # cubic arm-2
        th = 400.0
        psi_ana = float(evaluate_hh14_pl_pitch_deg(th, rec["b"], rec["c"], rec["d"]))
        eps = 1e-4
        rp = float(evaluate_hh14_pl_radius(th + eps, rec["a"], rec["b"], rec["c"], rec["d"]))
        rm = float(evaluate_hh14_pl_radius(th - eps, rec["a"], rec["b"], rec["c"], rec["d"]))
        psi_num = float(np.rad2deg(np.arctan((np.log(rp) - np.log(rm)) / np.deg2rad(2.0 * eps))))
        self.assertAlmostEqual(psi_ana, psi_num, places=5)

    def test_sun_2024_kink_continuity_and_gap_preservation(self) -> None:
        for vkey, recs in SUN_2024_TABLE1_VARIANTS.items():
            for rec in recs:
                pk = rec["phi_kink"]
                r_l = float(evaluate_sun24_radius(pk - 1e-9, rec["r_kink"], pk, rec["psi_low"], rec["psi_high"]))
                r_r = float(evaluate_sun24_radius(pk + 1e-9, rec["r_kink"], pk, rec["psi_low"], rec["psi_high"]))
                self.assertAlmostEqual(r_l, rec["r_kink"], places=7, msg=f"{vkey} {rec['arm']} left")
                self.assertAlmostEqual(r_r, rec["r_kink"], places=7, msg=f"{vkey} {rec['arm']} right")
        # Check that S24 primary preserves the anti-center gap (no segment spans across phi=0 deg)
        s24_pub = select_segments_by_scope(self.models["S24"], "published_full")
        for seg in s24_pub:
            self.assertFalse(seg.azimuth_min_deg < 0.0 < seg.azimuth_max_deg, f"Gap bridged in {seg.segment_id}")

    def test_all_validation_and_gaia_checks_pass(self) -> None:
        df_val = validate_all_new_models(ROOT)
        self.assertGreaterEqual(len(df_val), 20)
        self.assertTrue(bool(df_val["passed"].all()), df_val[~df_val["passed"]].to_string())
        df_gaia = verify_against_spiralmap_and_gaia_fig22(ROOT)
        self.assertEqual(len(df_gaia), 7)
        valid_statuses = {
            "coefficients_verified",
            "consistent_with_published_parameters",
            "consistent_variant",
            "approximate_match",
            "unresolved_variant",
            "not_in_gaia_fig22",
        }
        self.assertTrue(set(df_gaia["gaia_variant_status"]).issubset(valid_statuses))
        # Ensure AST-parsed HH14 coefficients match Table 4 identically
        for mid in ("HH14_HII", "HH14_MULTI"):
            row = df_gaia[df_gaia["model_id"] == mid].iloc[0]
            self.assertEqual(row["gaia_variant_status"], "coefficients_verified")
            self.assertEqual(float(row["max_native_vs_spiralmap_diff_kpc"]), 0.0)


if __name__ == "__main__":
    unittest.main()

