#!/usr/bin/env python3
"""Unit tests for Experiment B catalog loading, J2000->Galactic conversion, and quality flags."""

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.catalogs import (
    equatorial_j2000_to_galactic,
    load_skowron2025_cepheids,
    load_xu2023_masers,
)


class TestCatalogs(unittest.TestCase):
    def test_equatorial_to_galactic_known_points(self):
        # Galactic Center (Sgr A*: RA ~ 266.4168, Dec ~ -29.0078)
        l_gc, b_gc = equatorial_j2000_to_galactic(266.4168, -29.0078)
        l_wrap = l_gc if l_gc < 180.0 else l_gc - 360.0
        self.assertAlmostEqual(float(l_wrap), -0.056, delta=0.05)
        self.assertAlmostEqual(float(b_gc), -0.046, delta=0.05)
        # North Galactic Pole (RA = 192.8595, Dec = +27.1283)
        _, b_ngp = equatorial_j2000_to_galactic(192.8595, 27.1283)
        self.assertAlmostEqual(float(b_ngp), 90.0, delta=0.01)

    def test_xu2023_masers_counts_and_overlap(self):
        m = load_xu2023_masers()
        self.assertEqual(len(m), 204)
        self.assertEqual(int(m["in_r19_overlap"].sum()), 199)
        self.assertEqual(int((~m["in_r19_overlap"]).sum()), 5)
        self.assertTrue(np.all(np.isfinite(m["x_kpc"])))
        self.assertTrue(np.all(np.isfinite(m["y_kpc"])))
        self.assertTrue(np.all(m["dist_kpc"] > 0.0))

    def test_skowron2025_cepheids_counts_and_outliers(self):
        c = load_skowron2025_cepheids(max_disk_dist_kpc=25.0)
        self.assertEqual(len(c), 3424)
        self.assertEqual(int(c["is_age_lt100"].sum()), 1005)
        disk = c[c["is_disk_valid"]]
        self.assertEqual(int(disk["is_age_lt100"].sum()), 1000)
        self.assertEqual(int((disk["is_age_lt100"] & disk["is_quality_q5"]).sum()), 983)
        self.assertEqual(int((disk["is_age_20_60"] & disk["is_quality_q5"]).sum()), 313)
        self.assertEqual(int((disk["is_age_lt100"] & disk["in_d25_native_domain"]).sum()), 455)
        # Sources beyond 25 kpc (including OGLE-GD-CEP-1755 at ~180.9 kpc) flagged, not dropped
        self.assertEqual(int((~c["is_disk_valid"]).sum()), 52)
        self.assertFalse(bool(c.loc[c["dist_kpc"] > 100.0, "is_disk_valid"].all()))
        self.assertTrue(np.all(np.isfinite(c["x_kpc"])))
        self.assertTrue(np.all(np.isfinite(c["y_kpc"])))


if __name__ == "__main__":
    unittest.main()

