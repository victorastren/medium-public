"""Unit tests for Experiment B9 Gaia DR4 Figure 22 extraction, calibration, and unconstrained digitization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.b9_fig22_digitizer import digitize_gaia_figure22


class TestB9Fig22Digitization(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dig = digitize_gaia_figure22(BASE_DIR, write_qa_overlay=False)

    def test_five_panels_calibrated_precisely(self) -> None:
        cal = self.dig["calibration"]
        self.assertEqual(len(cal), 5)
        for name, c in cal.items():
            self.assertAlmostEqual(c["r20_px"], 208.22, delta=1.0, msg=name)
            self.assertLess(c["kpc_per_px"], 0.10)
            self.assertLess(abs(c["sun_angle_deg"]), 0.5)
            self.assertAlmostEqual(c["sun_r_kpc"], 8.29, delta=0.15)

    def test_all_22_curves_digitized_within_target_uncertainty(self) -> None:
        unc = self.dig["uncertainties_df"]
        self.assertEqual(len(unc), 22)
        self.assertTrue((unc["status"] == "digitized").all())
        self.assertLess(float(unc["sigma_total_kpc"].max()), 0.15)

    def test_constant_pitch_log_spiral_finding_on_fig22(self) -> None:
        unc = self.dig["uncertainties_df"]
        # Every curve in Fig. 22 fits a constant-pitch log spiral with R^2 > 0.998 and RMS < 0.06 kpc
        self.assertGreater(float(unc["const_log_r2"].min()), 0.998)
        self.assertLess(float(unc["const_log_rms_kpc"].max()), 0.06)


if __name__ == "__main__":
    unittest.main()

