#!/usr/bin/env python3
"""Coordinate transformation tests (Section A.13.1)."""

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.coordinates import (
    drimmel_to_common,
    galactic_quadrant,
    galactocentric_cartesian_to_polar,
    galactocentric_polar_to_cartesian,
    galactocentric_to_heliocentric_plane,
    harmonize_galactocentric_cartesian,
    heliocentric_to_galactocentric,
)


class TestCoordinates(unittest.TestCase):
    def test_cardinal_polar_to_cartesian(self):
        cases = [
            (8.0, 0.0, 0.0, 8.0),
            (8.0, 90.0, 8.0, 0.0),
            (8.0, 180.0, 0.0, -8.0),
            (8.0, -90.0, -8.0, 0.0),
        ]
        for r, beta, x_exp, y_exp in cases:
            x, y = galactocentric_polar_to_cartesian(r, beta)
            self.assertAlmostEqual(float(x), x_exp, places=8)
            self.assertAlmostEqual(float(y), y_exp, places=8)

    def test_polar_cartesian_round_trip(self):
        r_in = np.array([3.5, 5.2, 8.122, 12.4, 19.0])
        b_in = np.array([-135.0, -42.5, 0.0, 37.2, 157.76])
        x, y = galactocentric_polar_to_cartesian(r_in, b_in)
        r_out, b_out = galactocentric_cartesian_to_polar(x, y)
        np.testing.assert_allclose(r_out, r_in, atol=1e-10)
        np.testing.assert_allclose(b_out, b_in, atol=1e-10)

    def test_heliocentric_origin_and_round_trip(self):
        r_sun = 8.122
        x0, y0 = heliocentric_to_galactocentric(0.0, 123.0, 0.0, solar_radius_kpc=r_sun)
        self.assertAlmostEqual(float(x0), 0.0, places=10)
        self.assertAlmostEqual(float(y0), r_sun, places=10)

        d_in = np.array([1.2, 4.5, 13.821, 9.7])
        l_in = np.array([9.34, 85.0, 180.0, 295.4])
        x, y = heliocentric_to_galactocentric(d_in, l_in, 0.0, solar_radius_kpc=r_sun)
        d_out, l_out = galactocentric_to_heliocentric_plane(x, y, solar_radius_kpc=r_sun)
        np.testing.assert_allclose(d_out, d_in, atol=1e-8)
        np.testing.assert_allclose(l_out, l_in, atol=1e-8)

    def test_drimmel_to_common_maps_sun(self):
        r_sun = 8.277
        # In D25 native frame: Sun is at (-R_sun, 0)
        x, y = drimmel_to_common(-r_sun, 0.0)
        self.assertAlmostEqual(float(x), 0.0, places=10)
        self.assertAlmostEqual(float(y), r_sun, places=10)
        # Check arbitrary point aligns phi' with beta
        d, l_deg = 4.2, 230.0
        l_rad = np.deg2rad(l_deg)
        x_d = d * np.cos(l_rad) - r_sun
        y_d = d * np.sin(l_rad)
        xc, yc = drimmel_to_common(x_d, y_d)
        xh, yh = heliocentric_to_galactocentric(d, l_deg, 0.0, solar_radius_kpc=r_sun)
        self.assertAlmostEqual(float(xc), float(xh), places=10)
        self.assertAlmostEqual(float(yc), float(yh), places=10)

    def test_galactic_quadrants(self):
        np.testing.assert_array_equal(galactic_quadrant([10, 120, 210, 330]), [1, 2, 3, 4])

    def test_harmonization_preserves_heliocentric_coordinates(self):
        r_sun_common = 8.122
        for r_sun_m, expected_dy in ((8.150, -0.028), (8.277, -0.155)):
            d_in = np.array([2.5, 6.1, 13.8])
            l_in = np.array([15.0, 95.0, 285.0])
            x_m, y_m = heliocentric_to_galactocentric(d_in, l_in, 0.0, solar_radius_kpc=r_sun_m)
            x_c, y_c, dy = harmonize_galactocentric_cartesian(
                x_m, y_m, native_solar_radius_kpc=r_sun_m, target_solar_radius_kpc=r_sun_common
            )
            self.assertAlmostEqual(dy, expected_dy, places=8)
            np.testing.assert_allclose(x_c, x_m, atol=1e-12)
            d_out, l_out = galactocentric_to_heliocentric_plane(x_c, y_c, solar_radius_kpc=r_sun_common)
            np.testing.assert_allclose(d_out, d_in, atol=1e-10)
            np.testing.assert_allclose(l_out, l_in, atol=1e-10)


if __name__ == "__main__":
    unittest.main()

