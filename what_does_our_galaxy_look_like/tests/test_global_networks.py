"""Validation tests for Experiment A7 global spiral-arm networks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from milky_way_spiral_structure.global_networks import (
    R19_NATIVE_RSUN_KPC,
    X23_NATIVE_RSUN_KPC,
    build_global_networks,
)


class TestGlobalNetworksA7(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_r19, cls.df_x23, cls.df_meta, cls.prov = build_global_networks(ROOT)

    def test_harmonization_preserves_heliocentric_coords(self) -> None:
        rsun_c = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
        for df, rsun_n in [(self.df_r19, R19_NATIVE_RSUN_KPC), (self.df_x23, X23_NATIVE_RSUN_KPC)]:
            # Sun-centered vectors must match identically between native and harmonized frames
            dx_n = df["x_native_kpc"].to_numpy()
            dy_n = df["y_native_kpc"].to_numpy() - rsun_n
            dx_h = df["x_harmonized_kpc"].to_numpy()
            dy_h = df["y_harmonized_kpc"].to_numpy() - rsun_c
            self.assertTrue(np.allclose(dx_n, dx_h, atol=1e-12))
            self.assertTrue(np.allclose(dy_n, dy_h, atol=1e-12))

    def test_xu_vector_calibration_precision(self) -> None:
        cal = self.prov["sources"]["X23_arxiv_vector"]["svg_calibration"]["solid_curve_residuals_kpc"]
        self.assertEqual(len(cal), 6)
        for arm, stats in cal.items():
            self.assertLess(stats["max_err_kpc"], 0.01, f"Calibration drift on {arm}: {stats}")

    def test_x23_intersection_benchmark(self) -> None:
        inter = self.prov["benchmarks"]["x23_perseus_sagittarius_intersection"]
        self.assertAlmostEqual(inter["beta_deg"], 157.76, places=1)
        self.assertAlmostEqual(inter["radius_kpc"], 5.93, places=1)
        self.assertAlmostEqual(inter["heliocentric_distance_kpc"], 13.82, places=1)
        self.assertAlmostEqual(inter["galactic_longitude_deg"], 9.34, places=1)

    def test_provenance_categories_and_unresolved(self) -> None:
        valid_origins = {"published_analytic", "published_coordinates", "digitized_geometry"}
        self.assertTrue(set(self.df_meta["geometry_origin"]).issubset(valid_origins))
        self.assertEqual(len(self.prov["unresolved_connections"]), 3)
        # Ensure primary fits and BDC v2.4 extended segments are both present
        self.assertGreaterEqual(int((self.df_meta["model_id"] == "R19").sum()), 20)
        self.assertGreaterEqual(int((self.df_meta["model_id"] == "X23").sum()), 15)


if __name__ == "__main__":
    unittest.main()

