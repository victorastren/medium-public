"""Mathematical & validation unit tests for Experiment B6 (Gaia DR4 PWZ distances)."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from milky_way_spiral_structure.cepheid_pwz_distances import (
    PWZ_SEED,
    absolute_wesenheit,
    compute_star_mc_distance,
    distance_from_modulus,
    dynamic_wesenheit,
    fundamentalize_period,
    galactocentric_radius_kpc,
    intrinsic_color,
    load_pwz_calibration,
    rescale_sos_metallicity,
    solve_deterministic_distance,
)

ROOT = Path(__file__).resolve().parents[1]
CAL_PATH = ROOT / "data" / "gaia_dr4" / "calibration" / "gaia_dr4_pwz_calibration.yaml"


class TestCepheidPWZDistances(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cal = load_pwz_calibration(CAL_PATH)

    def test_analytical_10day_solar_zero_excess_benchmark(self) -> None:
        # P_F = 10 d, [Fe/H] = 0, E = 0 => C_0 = 0.881, W_G = -5.969, w_G = 9.031 => d = 10 kpc exact
        log_p = math.log10(10.0)
        c0 = float(intrinsic_color(log_p))
        self.assertAlmostEqual(c0, 0.881, places=12)
        w_abs = float(absolute_wesenheit(log_p, 0.0))
        self.assertAlmostEqual(w_abs, -5.969, places=12)
        # Pick BP=1.881, RP=1.000 => C=0.881 (E=0); G = 9.031 + 1.970*0.881 => w_G = 9.031 exact
        g_mag = 9.031 + 1.970 * c0
        w_g, c_obs, c0_out, excess = dynamic_wesenheit(g_mag, 1.881, 1.000, log_p)
        self.assertAlmostEqual(float(excess), 0.0, places=12)
        self.assertAlmostEqual(float(w_g), 9.031, places=12)
        d = float(distance_from_modulus(float(w_g) - w_abs))
        self.assertAlmostEqual(d, 10.0, places=11)

    def test_fundamentalization_of_first_overtone(self) -> None:
        pf = fundamentalize_period(1.0)
        self.assertAlmostEqual(float(pf), 1.418, places=12)
        pf10 = fundamentalize_period(10.0)
        self.assertAlmostEqual(float(pf10), 10.0 * (1.418 + 0.114), places=12)

    def test_sos_metallicity_rescaling(self) -> None:
        self.assertAlmostEqual(float(rescale_sos_metallicity(0.0)), 0.025, places=12)
        self.assertAlmostEqual(float(rescale_sos_metallicity(-0.5)), 1.367 * (-0.5) + 0.025, places=12)

    def test_gradient_iteration_converges_cleanly(self) -> None:
        res = solve_deterministic_distance(
            p_f_days=10.0, g_mag=11.0, bp_mag=1.9, rp_mag=0.8,
            l_deg=60.0, b_deg=1.0, cal=self.cal, feh_sos=None,
        )
        self.assertTrue(res["converged"])
        self.assertEqual(res["feh_flag"], "grad")
        self.assertLess(res["grad_conv_err_kpc"], 1e-6)
        r_check = float(galactocentric_radius_kpc(res["d_kpc"], 60.0, 1.0, 8.12))
        self.assertAlmostEqual(r_check, res["r_gc_kpc"], places=10)

    def test_mc_reproducibility(self) -> None:
        a = compute_star_mc_distance(5.0, 0.001, 12.0, 0.005, 12.8, 0.01, 11.4, 0.01, 45.0, 0.5, self.cal, feh_sos=-0.1, e_feh_sos=0.1, n_draws=500, seed=PWZ_SEED)
        b = compute_star_mc_distance(5.0, 0.001, 12.0, 0.005, 12.8, 0.01, 11.4, 0.01, 45.0, 0.5, self.cal, feh_sos=-0.1, e_feh_sos=0.1, n_draws=500, seed=PWZ_SEED)
        self.assertEqual(a["d_dr4_kpc"], b["d_dr4_kpc"])
        self.assertEqual(a["d_err_low_kpc"], b["d_err_low_kpc"])
        self.assertEqual(a["d_err_up_kpc"], b["d_err_up_kpc"])


if __name__ == "__main__":
    unittest.main()

