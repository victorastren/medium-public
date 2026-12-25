#!/usr/bin/env python3
"""Comparison distance and sampling convergence tests (Section A.13.4)."""

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.comparisons import compare_nearest_curve_distances
from milky_way_spiral_structure.geometry import distance_points_to_polylines
from milky_way_spiral_structure.models import load_all_models
from milky_way_spiral_structure.uncertainties import first_order_radius_sigma


class TestComparisons(unittest.TestCase):
    def setUp(self):
        self.models = load_all_models()

    def test_exact_segment_distance(self):
        poly = [(np.array([0.0, 10.0]), np.array([0.0, 0.0]))]
        px = np.array([5.0, -3.0, 12.0])
        py = np.array([4.0, 4.0, 0.0])
        d = distance_points_to_polylines(px, py, poly)
        np.testing.assert_allclose(d, [4.0, 5.0, 2.0], atol=1e-12)

    def test_sampling_refinement_stability(self):
        coarse = compare_nearest_curve_distances(
            "R19", self.models["R19_fitted"], "X23", self.models["X23_maser"], resample_spacing_kpc=0.10
        )
        fine = compare_nearest_curve_distances(
            "R19", self.models["R19_fitted"], "X23", self.models["X23_maser"], resample_spacing_kpc=0.05
        )
        cg = coarse[coarse["mode"] == "geometry_only"]["median_dist_kpc"].to_numpy()
        fg = fine[fine["mode"] == "geometry_only"]["median_dist_kpc"].to_numpy()
        self.assertTrue(np.all(np.abs(cg - fg) < 0.005))

    def test_first_order_uncertainty_grows_with_extrapolation(self):
        x23_sgr = next(s for s in self.models["X23_maser"] if s.segment_id == "X23_maser_Sagittarius")
        _, sig_ref, _ = first_order_radius_sigma(x23_sgr.reference_azimuth_deg, x23_sgr)
        _, sig_far, _ = first_order_radius_sigma(x23_sgr.reference_azimuth_deg + 40.0, x23_sgr)
        self.assertGreater(float(sig_far), float(sig_ref))

    def test_harmonized_r19_x23_invariance_and_d25_bound(self):
        n_rx = compare_nearest_curve_distances("R19", self.models["R19_fitted"], "X23", self.models["X23_maser"], 0.05, frame_mode="native")
        h_rx = compare_nearest_curve_distances("R19", self.models["R19_fitted"], "X23", self.models["X23_maser"], 0.05, frame_mode="harmonized")
        np.testing.assert_allclose(
            n_rx["median_dist_kpc"].to_numpy(), h_rx["median_dist_kpc"].to_numpy(), atol=1e-10
        )
        np.testing.assert_allclose(
            n_rx["rms_dist_kpc"].to_numpy(), h_rx["rms_dist_kpc"].to_numpy(), atol=1e-10
        )
        # Differential translation between R19 (8.150) and D25 (8.277) is 0.127 kpc;
        # by the triangle inequality, nearest-curve distances shift by at most 0.127 kpc.
        n_rd = compare_nearest_curve_distances("R19", self.models["R19_fitted"], "D25", self.models["D25_fitted"], 0.05, frame_mode="native")
        h_rd = compare_nearest_curve_distances("R19", self.models["R19_fitted"], "D25", self.models["D25_fitted"], 0.05, frame_mode="harmonized")
        ng = n_rd[n_rd["mode"] == "geometry_only"]["median_dist_kpc"].to_numpy()
        hg = h_rd[h_rd["mode"] == "geometry_only"]["median_dist_kpc"].to_numpy()
        self.assertTrue(np.all(np.abs(hg - ng) <= 0.127 + 1e-8))


if __name__ == "__main__":
    unittest.main()

