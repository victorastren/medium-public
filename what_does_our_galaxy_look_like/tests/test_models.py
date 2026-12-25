#!/usr/bin/env python3
"""Model parameter loading and A.13.3 numerical benchmark verification tests."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.models import load_all_models, load_connections


class TestModels(unittest.TestCase):
    def setUp(self):
        self.models = load_all_models()
        self.connections = load_connections()

    def test_segment_counts_and_unique_ids(self):
        self.assertEqual(len(self.models["R19_fitted"]), 7)
        self.assertEqual(len(self.models["X23_maser"]), 6)
        self.assertEqual(len(self.models["X23_ob2"]), 5)
        self.assertEqual(len(self.models["D25_fitted"]), 4)
        all_ids = [s.segment_id for segs in self.models.values() for s in segs]
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_a13_3_endpoint_benchmarks(self):
        benchmarks = {
            ("R19_fitted", "R19_Norma"): (4.4424, 3.5703),
            ("R19_fitted", "R19_Scutum_Centaurus"): (5.4309, 3.6263),
            ("R19_fitted", "R19_Sagittarius_Carina"): (6.7973, 5.9072),
            ("R19_fitted", "R19_Local"): (8.7692, 7.5643),
            ("R19_fitted", "R19_Perseus"): (10.8319, 7.2599),
            ("R19_fitted", "R19_Outer"): (12.6266, 10.5021),
            ("X23_maser", "X23_maser_Perseus"): (10.4744, 5.8837),
            ("X23_maser", "X23_maser_Sagittarius"): (6.2462, 5.9468),
            ("X23_maser", "X23_maser_Norma"): (5.2726, 3.0082),
            ("D25_fitted", "D25_Scutum"): (6.3490, 4.7588),
            ("D25_fitted", "D25_Sagittarius_Carina"): (11.1573, 7.3891),
            ("D25_fitted", "D25_Orion"): (14.7980, 9.4877),
            ("D25_fitted", "D25_Perseus"): (21.9497, 11.8224),
        }
        for (mkey, sid), (r_lo_exp, r_hi_exp) in benchmarks.items():
            seg = next(s for s in self.models[mkey] if s.segment_id == sid)
            r_lo = float(seg.radius(seg.azimuth_min_deg))
            r_hi = float(seg.radius(seg.azimuth_max_deg))
            self.assertLess(abs(r_lo - r_lo_exp), 1e-4, f"{sid} low: {r_lo} vs {r_lo_exp}")
            self.assertLess(abs(r_hi - r_hi_exp), 1e-4, f"{sid} high: {r_hi} vs {r_hi_exp}")

    def test_a10_1_beta_zero_benchmarks(self):
        r19 = {s.segment_id: s for s in self.models["R19_fitted"]}
        x23 = {s.segment_id: s for s in self.models["X23_maser"]}
        d25 = {s.segment_id: s for s in self.models["D25_fitted"]}
        self.assertAlmostEqual(float(r19["R19_Local"].radius(0.0)), 8.526, delta=1e-3)
        self.assertAlmostEqual(float(x23["X23_maser_Local"].radius(0.0)), 8.553, delta=1e-3)
        self.assertAlmostEqual(float(d25["D25_Orion"].radius(0.0)), 9.488, delta=1e-3)
        self.assertAlmostEqual(float(r19["R19_Perseus"].radius(0.0)), 10.070, delta=1e-3)
        self.assertAlmostEqual(float(x23["X23_maser_Perseus"].radius(0.0)), 10.125, delta=1e-3)
        self.assertAlmostEqual(float(d25["D25_Perseus"].radius(0.0)), 11.822, delta=1e-3)

    def test_d25_widths_and_sample_counts(self):
        for seg in self.models["D25_fitted"]:
            self.assertIsNone(seg.width_kpc)
            self.assertEqual(seg.n_sources_total, 2857)
            self.assertEqual(seg.n_sources_fit_sample, 1331)
            self.assertIsNone(seg.n_sources_arm)
            self.assertIsNone(seg.n_sources)

    def test_x23_unresolved_parent_arm_ids(self):
        x23_m = {s.segment_id: s for s in self.models["X23_maser"]}
        x23_o = {s.segment_id: s for s in self.models["X23_ob2"]}
        self.assertEqual(x23_m["X23_maser_Outer"].parent_arm_id, "unknown")
        self.assertEqual(x23_m["X23_maser_Carina"].parent_arm_id, "unknown")
        self.assertEqual(x23_o["X23_ob2_Outer_1"].parent_arm_id, "unknown")
        self.assertEqual(x23_o["X23_ob2_Outer_2"].parent_arm_id, "unknown")
        self.assertEqual(x23_o["X23_ob2_Carina"].parent_arm_id, "unknown")

    def test_connections_yaml_loaded(self):
        for m in ("R19", "X23", "D25"):
            self.assertIn(m, self.connections["models"])
        priors = self.connections["models"]["R19"]["q4_tangency_priors"]
        self.assertEqual(len(priors), 4)
        self.assertEqual({p["arm_name"] for p in priors}, {"3-kpc", "Norma", "Scutum-Centaurus", "Sagittarius-Carina"})


if __name__ == "__main__":
    unittest.main()

