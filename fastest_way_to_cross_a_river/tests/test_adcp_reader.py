"""Unit tests for SonTek RiverSurveyor MATLAB reader and metadata standardization (Section 7.1)."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest
import zipfile
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.adcp import (
    Phase2Config,
    RawADCPTransect,
    read_matlab_transect,
    standardize_transect,
)


def make_synthetic_mat_dict(
    n_ens: int = 8,
    n_cells: int = 6,
    start_edge: int = 1,
    left_dist: float = 4.5,
    right_dist: float = 2.5,
    sensor_depth: float = 0.07,
) -> dict[str, object]:
    """Build a synthetic SonTek MATLAB export dictionary with variable cell thicknesses."""
    cell_size = np.linspace(0.10, 0.24, n_ens)
    cell_start = sensor_depth + 0.10 + 0.5 * cell_size

    vel = np.full((n_cells, 4, n_ens), np.nan, dtype=np.float64)
    for j in range(n_ens):
        vel[:4, 0, j] = 1.2
        vel[:4, 1, j] = -0.3
        vel[:4, 2, j] = 0.01
        vel[:4, 3, j] = 0.005

    return {
        "Setup": {
            "coordinateSystem": 2,
            "velocityReference": 1,
            "trackReference": 1,
            "depthReference": 0,
            "startEdge": start_edge,
            "sensorDepth": sensor_depth,
            "Edges_0__DistanceToBank": left_dist,
            "Edges_1__DistanceToBank": right_dist,
            "Edges_0__Method": 2,
            "Edges_1__Method": 2,
            "extrapolation_dDiscardPercent": 10.0,
        },
        "System": {
            "SerialNumber": 373,
            "Time": 340188754.0 + np.arange(n_ens, dtype=np.float64),
            "Step": np.array([2, 3, 3, 3, 3, 3, 3, 4][:n_ens], dtype=np.float64),
            "Cell_Start": cell_start,
            "Cell_Size": cell_size,
            "Temperature": np.full(n_ens, 14.2),
            "SNR": np.full((n_cells, 4, n_ens), 28.0),
        },
        "WaterTrack": {
            "Velocity": vel,
            "Vel_StdDev": np.full((n_cells, 4, n_ens), 0.02),
            "Correlation": np.full((n_cells, 4, n_ens), np.nan),
        },
        "Summary": {
            "Depth": np.full(n_ens, 3.5),
            "Mean_Vel": np.tile(np.array([[1.15, -0.25]]), (n_ens, 1)),
            "Boat_Vel": np.tile(np.array([[0.0, 0.8]]), (n_ens, 1)),
            "Track": np.column_stack([np.zeros(n_ens), np.linspace(0.0, 50.0, n_ens)]),
            "Track_Reference": np.ones(n_ens),
            "Total_Q": np.full(n_ens, 220.5),
            "Area": 185.0,
            "Cells": np.full(n_ens, 4),
        },
        "BottomTrack": {
            "VB_Depth": np.full(n_ens, 3.5),
            "BT_Depth": np.full(n_ens, 3.48),
            "BT_Vel": np.tile(np.array([[0.0, -0.8]]), (n_ens, 1)),
        },
        "GPS": {
            "Longitude": np.full(n_ens, 5.811132),
            "Latitude": np.full(n_ens, 46.022756),
            "UTM": np.tile(np.array([[717575.0, 5099900.0]]), (n_ens, 1)),
            "HDOP": np.full(n_ens, 1.2),
            "GPS_Quality": np.ones(n_ens),
        },
        "Compass": {
            "Pitch": np.zeros(n_ens),
            "Roll": np.zeros(n_ens),
        },
    }


class TestADCPReader(unittest.TestCase):
    def test_real_archive_first_matlab_file_dimensions(self) -> None:
        cfg = Phase2Config.from_toml()
        if not cfg.archive_path.exists():
            self.skipTest("Original Genissiat ZIP archive not present.")
        member = "2010_Genissiat_data/S1/S1_PY13_M9_HQC/20101013085234.mat"
        with zipfile.ZipFile(cfg.archive_path, "r") as zf:
            raw_bytes = zf.read(member)
        raw = read_matlab_transect(raw_bytes, archive_path=member)
        tr = standardize_transect(raw)

        self.assertEqual(tr.session_id, "S1")
        self.assertEqual(tr.section_id, "PY13")
        self.assertEqual(tr.team_id, "HQC")
        self.assertEqual(tr.n_ensembles, 295)
        self.assertEqual(tr.n_depth_cells, 35)
        self.assertEqual(tr.velocity_enu.shape, (295, 35, 3))
        self.assertEqual(tr.metadata["coordinate_system"], "ENU")
        self.assertEqual(tr.metadata["velocity_reference"], "BottomTrack")

    def test_variable_cell_size_boundaries_without_double_sensor_depth(self) -> None:
        md = make_synthetic_mat_dict(n_ens=8, n_cells=6, sensor_depth=0.07)
        raw = RawADCPTransect(
            transect_id="SYNTH_1",
            archive_path="S1/S1_PY13_M9_HQC/synth1.mat",
            session_id="S1",
            section_id="PY13",
            team_id="HQC",
            instrument_model="M9",
            mat_data=md,
        )
        tr = standardize_transect(raw)

        # Cell 0 upper boundary equals System.Cell_Start directly (already includes sensorDepth)
        np.testing.assert_allclose(tr.cell_top_m[:, 0], tr.cell_start_m, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            tr.cell_bottom_m - tr.cell_top_m,
            np.repeat(tr.cell_size_m[:, None], 6, axis=1),
            rtol=0,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            tr.cell_depth_m[:, 2],
            tr.cell_start_m + 2.5 * tr.cell_size_m,
            rtol=0,
            atol=1e-14,
        )

    def test_bank_distance_assignment_for_reciprocal_crossings(self) -> None:
        # startEdge = 1 -> starts at Right bank (2.5 m), ends at Left bank (4.5 m)
        raw_r = RawADCPTransect(
            "TR_R", "S1/S1_PY13_M9_HQC/r.mat", "S1", "PY13", "HQC", "M9",
            make_synthetic_mat_dict(start_edge=1, left_dist=4.5, right_dist=2.5),
        )
        tr_r = standardize_transect(raw_r)
        self.assertEqual(tr_r.metadata["start_bank"], "Right")
        self.assertAlmostEqual(tr_r.metadata["start_edge_distance_m"], 2.5)
        self.assertAlmostEqual(tr_r.metadata["end_edge_distance_m"], 4.5)

        # startEdge = 0 -> starts at Left bank (4.5 m), ends at Right bank (2.5 m)
        raw_l = RawADCPTransect(
            "TR_L", "S1/S1_PY13_M9_HQC/l.mat", "S1", "PY13", "HQC", "M9",
            make_synthetic_mat_dict(start_edge=0, left_dist=4.5, right_dist=2.5),
        )
        tr_l = standardize_transect(raw_l)
        self.assertEqual(tr_l.metadata["start_bank"], "Left")
        self.assertAlmostEqual(tr_l.metadata["start_edge_distance_m"], 4.5)
        self.assertAlmostEqual(tr_l.metadata["end_edge_distance_m"], 2.5)


if __name__ == "__main__":
    unittest.main()

