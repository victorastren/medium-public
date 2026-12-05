#!/usr/bin/env python3
"""Unit tests for BS2005-OP ingestion, validation, boundaries, and interpolation."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = ROOT_DIR / "code" if (ROOT_DIR / "code").is_dir() else ROOT_DIR
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.solar_model import (  # noqa: E402
    build_solar_gravity_profile,
    compute_solar_structure_diagnostics,
    load_bs2005_op,
    validate_solar_table,
    verify_density_mass_consistency,
)

DATA_PATH = ROOT_DIR / "data" / "bs05op.dat"


class TestSolarModel(unittest.TestCase):
    """Test BS2005-OP data validation, boundary conditions, and solar diagnostics."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_bs2005_op(DATA_PATH)
        cls.profile = build_solar_gravity_profile(cls.dataset, method="pchip")

    def test_bs2005_op_ingestion_and_table_bounds(self) -> None:
        self.assertEqual(self.dataset.n_rows, 1268)
        self.assertAlmostEqual(float(self.dataset.x[0]), 0.00160, places=5)
        self.assertAlmostEqual(float(self.dataset.x[-1]), 0.98338, places=5)
        self.assertAlmostEqual(float(self.dataset.m[0]), 4.0e-7, places=9)
        self.assertAlmostEqual(float(self.dataset.m[-1]), 0.9999897, places=7)
        self.assertAlmostEqual(float(self.dataset.rho_cgs[0]), 152.9, places=4)
        self.assertAlmostEqual(float(self.dataset.rho_cgs[-1]), 9.674e-4, places=7)
        self.assertAlmostEqual(self.dataset.footer_rsun_cm, 6.9598e10, delta=1.0e5)

        # SI density conversion check: 1 g cm^-3 = 1000 kg m^-3
        np.testing.assert_allclose(
            self.dataset.rho_si, self.dataset.rho_cgs * 1.0e3, rtol=1e-15
        )

    def test_validation_rejects_corrupted_tables(self) -> None:
        df_dup = self.dataset.table.copy()
        df_dup.loc[10, "x_radius"] = df_dup.loc[9, "x_radius"]
        with self.assertRaises(ValueError):
            validate_solar_table(df_dup)

        df_neg_rho = self.dataset.table.copy()
        df_neg_rho.loc[0, "density_cgs"] = -1.0
        with self.assertRaises(ValueError):
            validate_solar_table(df_neg_rho)

        # Reject truncated tables (exact 1,268-row requirement)
        with self.assertRaises(ValueError):
            validate_solar_table(self.dataset.table.iloc[:-1])
        self.assertEqual(len(self.dataset.sha256), 64)

    def test_interpolated_profiles_satisfy_boundary_and_positivity_conditions(self) -> None:
        for method in ("pchip", "linear", "cubic_spline", "mass_pchip", "pchip_alt_boundary"):
            prof = build_solar_gravity_profile(self.dataset, method=method)
            checks = prof.verify_physical_conditions()
            self.assertTrue(checks["boundary_zero_ok"], f"{method} failed gamma(0)=0")
            self.assertTrue(checks["boundary_one_ok"], f"{method} failed gamma(1)=1")
            self.assertTrue(checks["strictly_positive_ok"], f"{method} failed gamma(x)>0")

            # Odd symmetry for numerical solver excursions across x = 0
            self.assertAlmostEqual(
                prof.signed_acceleration(0.05), -prof.signed_acceleration(-0.05), places=14
            )
            self.assertEqual(prof.signed_acceleration(0.0), 0.0)

    def test_maximum_acceleration_and_extremum_density_relation(self) -> None:
        diag = compute_solar_structure_diagnostics(self.dataset, self.profile)
        self.assertGreater(diag["gamma_max"], 8.5)
        self.assertLess(diag["gamma_max"], 8.8)
        self.assertGreater(diag["x_max_accel"], 0.15)
        self.assertLess(diag["x_max_accel"], 0.18)

        # Extremum condition: rho(r_max) = (2/3) * mean_rho(r_max) within < 0.5% interpolation tolerance
        self.assertLess(abs(diag["extremum_density_condition_rel_diff"]), 5.0e-3)

    def test_density_mass_reconstruction_consistency(self) -> None:
        res = verify_density_mass_consistency(self.dataset)
        self.assertLess(res["max_abs_diff_bs05_norm"], 1.0e-4)
        self.assertLess(res["max_rel_diff_m_ge_1e4_bs05_norm"], 3.0e-3)


if __name__ == "__main__":
    unittest.main()

