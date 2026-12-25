#!/usr/bin/env python3
"""Analytical spiral geometry, continuity, arc length, tangency, and intersection tests."""

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.geometry import (
    analytical_arc_length,
    evaluate_kinked_log_spiral,
    evaluate_log_spiral,
    find_log_spiral_intersection,
    find_tangencies,
    sample_segment_curve,
)
from milky_way_spiral_structure.models import load_all_models


class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.models = load_all_models()

    def test_reference_radius_and_pitch_behavior(self):
        self.assertAlmostEqual(float(evaluate_log_spiral(18.0, 9.5, 18.0, 11.0)), 9.5, places=10)
        # Zero pitch angle produces a circle
        b = np.linspace(-45.0, 135.0, 50)
        np.testing.assert_allclose(evaluate_log_spiral(b, 7.0, 10.0, 0.0), 7.0, atol=1e-12)
        # Positive pitch angle decreases R as beta increases
        r_vals = evaluate_log_spiral(np.array([0.0, 30.0, 60.0]), 8.0, 0.0, 12.0)
        self.assertTrue(r_vals[0] > r_vals[1] > r_vals[2])

    def test_r19_continuity_at_kinks(self):
        eps = 1e-9
        for seg in self.models["R19_fitted"]:
            r_lo = float(evaluate_kinked_log_spiral(seg.reference_azimuth_deg - eps, seg.reference_radius_kpc, seg.reference_azimuth_deg, seg.pitch_low_deg, seg.pitch_high_deg))
            r_hi = float(evaluate_kinked_log_spiral(seg.reference_azimuth_deg + eps, seg.reference_radius_kpc, seg.reference_azimuth_deg, seg.pitch_low_deg, seg.pitch_high_deg))
            self.assertLess(abs(r_lo - r_hi), 1e-8)
            self.assertAlmostEqual(float(seg.radius(seg.reference_azimuth_deg)), seg.reference_radius_kpc, places=10)

    def test_arc_length_analytical_vs_numerical(self):
        for key in ("R19_fitted", "X23_maser", "D25_fitted"):
            for seg in self.models[key]:
                curve = sample_segment_curve(seg, step_deg=0.1, max_spacing_kpc=0.025)
                l_num = float(curve["arc_length_kpc"][-1])
                l_ana = analytical_arc_length(seg)
                rel_err = abs(l_num - l_ana) / l_ana
                self.assertLess(rel_err, 1e-4, f"{seg.segment_id}: rel_err={rel_err}")

    def test_x23_perseus_sagittarius_intersection(self):
        x23 = {s.segment_id: s for s in self.models["X23_maser"]}
        p = x23["X23_maser_Perseus"]
        s = x23["X23_maser_Sagittarius"]
        inter = find_log_spiral_intersection(p, s)
        self.assertIsNotNone(inter)
        # Check benchmark values from A.10.3 & A.13.4
        self.assertAlmostEqual(inter["radius_kpc"], 5.9285, delta=1e-3)
        self.assertAlmostEqual(inter["beta_deg"], 157.76, delta=0.02)
        self.assertAlmostEqual(inter["heliocentric_distance_kpc"], 13.8210, delta=1e-2)
        self.assertAlmostEqual(inter["galactic_longitude_deg"], 9.34, delta=0.02)
        # Check satisfies both spiral equations
        self.assertAlmostEqual(float(p.radius(inter["beta_deg"])), inter["radius_kpc"], places=8)
        self.assertAlmostEqual(float(s.radius(inter["beta_deg"])), inter["radius_kpc"], places=8)
        self.assertTrue(inter["in_seg_a_fit"])
        self.assertFalse(inter["in_seg_b_fit"])  # Beyond Sagittarius 150 deg upper bound

    def test_tangency_condition_residual(self):
        for seg in self.models["R19_fitted"]:
            tans = find_tangencies(seg, solar_radius_kpc=seg.native_solar_radius_kpc)
            for t in tans:
                b = np.deg2rad(t["beta_deg"])
                psi_deg = seg.pitch_low_deg if t["beta_deg"] <= seg.reference_azimuth_deg else seg.pitch_high_deg
                rhs = seg.native_solar_radius_kpc * (np.cos(b) - np.tan(np.deg2rad(psi_deg)) * np.sin(b))
                self.assertAlmostEqual(t["radius_kpc"], float(rhs), places=7)


if __name__ == "__main__":
    unittest.main()

