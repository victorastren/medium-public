"""Unit tests for three-level ADCP quality control (Section 7.1)."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
for _p in (str(SRC_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from river_crossing.adcp import (
    Phase2Config,
    RawADCPTransect,
    estimate_section_geometry,
    evaluate_transect_qc,
    register_transects,
    standardize_transect,
)
from tests.test_adcp_reader import make_synthetic_mat_dict


class TestADCPQualityControl(unittest.TestCase):
    def _build_registered(
        self,
        n_ens: int = 25,
        n_cells: int = 12,
        start_edge: int = 1,
        reported_q: float = 220.0,
    ) -> object:
        cfg = Phase2Config.from_toml()
        md = make_synthetic_mat_dict(n_ens=n_ens, n_cells=n_cells, start_edge=start_edge)
        md["System"]["Step"] = np.concatenate([[2], np.full(n_ens - 2, 3), [4]])
        md["Summary"]["Track"] = np.column_stack([np.zeros(n_ens), np.linspace(0.0, 62.0, n_ens)])
        md["GPS"]["UTM"] = np.column_stack([np.full(n_ens, 717575.0), 5099900.0 + np.linspace(0.0, 62.0, n_ens)])
        md["Summary"]["Total_Q"] = np.full(n_ens, reported_q)

        # Populate cells: cell 0 has genuine ZERO velocity (0.0, 0.0, 0.0), cells 1..5 have normal flow,
        # cells 6..11 are NaN padded or below depth/sidelobe limit, and Correlation is 100% NaN!
        vel = np.full((n_cells, 4, n_ens), np.nan, dtype=np.float64)
        vel[0, :3, :] = 0.0
        vel[1:6, 0, :] = 0.0
        vel[1:6, 1, :] = -1.25
        vel[1:6, 2, :] = 0.0
        # Cell 10 is inside array with finite value but below 3.5 m depth
        vel[10, :3, :] = 0.5
        md["WaterTrack"]["Velocity"] = vel
        md["System"]["Cell_Start"] = np.full(n_ens, 0.20)
        md["System"]["Cell_Size"] = np.full(n_ens, 0.40)  # cell 10 bottom = 4.6 m > 3.5 m depth
        md["WaterTrack"]["Correlation"] = np.full((n_cells, 4, n_ens), np.nan)

        tr = standardize_transect(
            RawADCPTransect("QC_TR", "S1/S1_PY13_M9_HQC/qc.mat", "S1", "PY13", "HQC", "M9", md)
        )
        tr.easting_m = md["GPS"]["UTM"][:, 0].copy()
        tr.northing_m = md["GPS"]["UTM"][:, 1].copy()
        geom = estimate_section_geometry([tr], "PY13")
        return register_transects([tr], {"PY13": geom}, cfg)[0]

    def test_padded_and_sidelobe_cells_excluded_while_genuine_zero_velocity_and_nan_correlation_kept(self) -> None:
        rt = self._build_registered()
        res = evaluate_transect_qc(rt)

        self.assertTrue(res.accepted)
        # Cell 0 has exact zero water velocity (0.0, 0.0) and all-NaN correlation -> MUST remain valid!
        self.assertTrue(bool(np.all(res.valid_cell_mask[:, 0])))
        # Cells 1..5 (bottoms 1.0, 1.4, 1.8, 2.2, 2.6 m <= 3.5 * cos(25 deg) = 3.17 m) are valid
        self.assertTrue(bool(np.all(res.valid_cell_mask[:, 1:6])))
        # Padded NaN cells (6..9, 11) and below-bed cell (10) are excluded
        self.assertFalse(bool(np.any(res.valid_cell_mask[:, 6:])))

    def test_stricter_instrument_discard_percent_is_enforced(self) -> None:
        # Depth = 3.5 m, cell_start = 0.20 m, cell_size = 0.40 m ->
        # cell 5 has bottom 2.60 m (<= 3.17 m sidelobe limit, <= 3.15 m at 10% discard),
        # but with 30% configured discard (z_inst_limit = 2.45 m), cell 5 MUST be excluded!
        rt = self._build_registered()
        rt.transect.metadata["discard_percent"] = 30.0
        res = evaluate_transect_qc(rt)
        self.assertTrue(bool(np.all(res.valid_cell_mask[:, 0:5])))
        self.assertFalse(bool(np.any(res.valid_cell_mask[:, 5:])))

    def test_inverted_start_edge_transect_is_flagged_and_rejected(self) -> None:
        # Track moves Right -> Left (+62 m along e_y), but operator declared startEdge=0 (Left) -> negative Q
        rt_bad = self._build_registered(start_edge=0, reported_q=-215.0)
        self.assertTrue(rt_bad.start_edge_inverted)
        res = evaluate_transect_qc(rt_bad)
        self.assertFalse(res.accepted)
        self.assertIn("inverted_start_edge_negative_discharge", res.rejection_reasons)


if __name__ == "__main__":
    unittest.main()
