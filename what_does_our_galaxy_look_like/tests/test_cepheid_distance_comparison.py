"""Unit tests for B6 paired distance comparison, parallax residual, and spatial shifts."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from milky_way_spiral_structure.cepheid_distance_comparison import (
    compute_parallax_validation,
    compute_spatial_displacements,
    summarize_paired_distances,
)


class TestCepheidDistanceComparison(unittest.TestCase):
    def test_zero_difference_summary(self) -> None:
        df = pd.DataFrame({
            "dist_kpc": [5.0, 10.0, 15.0, 8.0],
            "d_dr4_kpc": [5.0, 10.0, 15.0, 8.0],
            "frac_d_err": [0.06, 0.06, 0.06, 0.06],
            "frac_err_dist": [0.04, 0.04, 0.04, 0.04],
        })
        s = summarize_paired_distances(df, "zero", n_boot=200)
        self.assertEqual(s["n"], 4)
        self.assertAlmostEqual(s["median_delta_d_kpc"], 0.0, places=12)
        self.assertAlmostEqual(s["median_delta_mu_mag"], 0.0, places=12)
        self.assertAlmostEqual(s["frac_within_5pct"], 1.0, places=12)

    def test_parallax_residual_sign_convention(self) -> None:
        # Delta_plx = plx_cat - plx_bias + epsilon - 1/d_phot
        # If d=10 kpc => 1/d=0.1 mas; bias=-0.02, eps=-0.014; for Delta_plx=0 => plx_cat = 0.094 mas
        df = pd.DataFrame({
            "parallax": [0.094, 0.094],
            "parallax_error": [0.005, 0.005],
            "tentative_parallax_bias": [-0.020, -0.020],
            "d_dr4_kpc": [10.0, 10.0],
            "d_err_sym_kpc": [0.5, 0.5],
        })
        res = compute_parallax_validation(df, epsilon_mas=-0.014)
        row10 = res[res["subset"] == "plx_err_lt_10pct"].iloc[0]
        self.assertAlmostEqual(row10["median_resid_uas"], 0.0, places=9)

    def test_spatial_displacement_radial_shift(self) -> None:
        # Along l=0, b=0, shifting d from 5 to 6 kpc moves Y by -1 kpc, delta_R_plane = 1.0 kpc exact
        df = pd.DataFrame({"GLON": [0.0], "GLAT": [0.0], "dist_kpc": [5.0], "d_dr4_kpc": [6.0]})
        out = compute_spatial_displacements(df, solar_radius_kpc=8.122)
        self.assertAlmostEqual(float(out["delta_r_plane_kpc"].iloc[0]), 1.0, places=12)
        self.assertAlmostEqual(float(out["x_s25_kpc"].iloc[0]), 0.0, places=12)
        self.assertAlmostEqual(float(out["y_s25_kpc"].iloc[0]), 3.122, places=12)
        self.assertAlmostEqual(float(out["y_dr4_kpc"].iloc[0]), 2.122, places=12)


if __name__ == "__main__":
    unittest.main()

