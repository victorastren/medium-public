"""Unit tests for geographical coordinate projection, velocity rotation, and reciprocal registration (Section 7.1)."""

from __future__ import annotations

import math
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
    estimate_and_apply_bank_positions,
    estimate_section_geometry,
    read_matlab_transect,
    register_transects,
    rotate_velocity_enu_to_local,
    standardize_transect,
    wgs84_to_utm31n_array,
)


def _make_reciprocal_pair_transects() -> tuple[object, object, np.ndarray, np.ndarray]:
    """Create two reciprocal GPS transects (R->L and L->R) across an asymmetric 70 m river angled at 35 deg."""
    az_y = math.radians(125.0)  # transverse e_y (Right -> Left bank)
    e_y = np.array([math.cos(az_y), math.sin(az_y)], dtype=np.float64)
    e_x = np.array([e_y[1], -e_y[0]], dtype=np.float64)  # right-handed downstream e_x
    r0_utm = np.array([717575.0, 5099900.0], dtype=np.float64)

    L = 70.0
    d_r, d_l = 3.0, 5.0
    y_main = np.linspace(d_r, L - d_l, 40)

    def _u_profile(y_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Y = y_vals / L
        ux = 1.8 * (Y ** 0.7) * ((1.0 - Y) ** 1.3) / 0.24
        uy = 0.06 * np.sin(2.0 * math.pi * Y)
        return ux, uy

    def _build_one(tid: str, r_to_l: bool) -> object:
        y_seq_main = y_main if r_to_l else y_main[::-1]
        y_start_edge = np.full(5, d_r if r_to_l else (L - d_l))
        y_end_edge = np.full(5, (L - d_l) if r_to_l else d_r)
        y_all = np.concatenate([y_start_edge, y_seq_main, y_end_edge])
        steps = np.concatenate([np.full(5, 2), np.full(40, 3), np.full(5, 4)])
        n_ens = y_all.size
        n_cells = 5

        utm_pts = r0_utm[None, :] + y_all[:, None] * e_y[None, :]
        ux_true, uy_true = _u_profile(y_all)
        vel_en = ux_true[:, None] * e_x[None, :] + uy_true[:, None] * e_y[None, :]

        vel_raw = np.zeros((n_cells, 4, n_ens), dtype=np.float64)
        for k in range(n_cells):
            vel_raw[k, 0, :] = vel_en[:, 0]
            vel_raw[k, 1, :] = vel_en[:, 1]

        # Inverse small linear approximation around Pyrimont just to populate non-zero lon/lat, then overwrite easting/northing
        md = {
            "Setup": {
                "coordinateSystem": 2,
                "velocityReference": 1,
                "trackReference": 1,
                "depthReference": 0,
                "startEdge": 1 if r_to_l else 0,
                "sensorDepth": 0.07,
                "Edges_0__DistanceToBank": d_l,
                "Edges_1__DistanceToBank": d_r,
                "Edges_0__Method": 2,
                "Edges_1__Method": 2,
            },
            "System": {
                "SerialNumber": 373,
                "Time": 340188000.0 + np.arange(n_ens, dtype=np.float64),
                "Step": steps,
                "Cell_Start": np.full(n_ens, 0.20),
                "Cell_Size": np.full(n_ens, 0.20),
                "Temperature": np.full(n_ens, 14.0),
                "SNR": np.full((n_cells, 4, n_ens), 30.0),
            },
            "WaterTrack": {
                "Velocity": vel_raw,
                "Vel_StdDev": np.full((n_cells, 4, n_ens), 0.01),
                "Correlation": np.full((n_cells, 4, n_ens), np.nan),
            },
            "Summary": {
                "Depth": np.full(n_ens, 3.0),
                "Mean_Vel": vel_en,
                "Boat_Vel": np.zeros((n_ens, 2)),
                "Track": utm_pts - utm_pts[0:1, :],
                "Track_Reference": np.ones(n_ens),
                "Total_Q": np.full(n_ens, 220.0),
                "Area": 180.0,
                "Cells": np.full(n_ens, n_cells),
            },
            "BottomTrack": {
                "VB_Depth": np.full(n_ens, 3.0),
                "BT_Depth": np.full(n_ens, 3.0),
                "BT_Vel": np.zeros((n_ens, 2)),
            },
            "GPS": {
                "Longitude": np.full(n_ens, 5.8111),
                "Latitude": np.full(n_ens, 46.0227),
                "UTM": utm_pts,
                "HDOP": np.full(n_ens, 1.0),
                "GPS_Quality": np.ones(n_ens),
            },
            "Compass": {"Pitch": np.zeros(n_ens), "Roll": np.zeros(n_ens)},
        }
        tr = standardize_transect(RawADCPTransect(tid, f"S1/S1_PY13_M9_HQC/{tid}.mat", "S1", "PY13", "HQC", "M9", md))
        tr.easting_m = utm_pts[:, 0].copy()
        tr.northing_m = utm_pts[:, 1].copy()
        return tr

    return _build_one("RECIP_RL", True), _build_one("RECIP_LR", False), e_x, e_y


class TestADCPCoordinates(unittest.TestCase):
    def test_velocity_rotation_preserves_magnitude_and_right_handedness(self) -> None:
        theta = math.radians(137.5)
        e_y = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        e_x = np.array([e_y[1], -e_y[0]], dtype=np.float64)
        det = e_x[0] * e_y[1] - e_x[1] * e_y[0]
        self.assertAlmostEqual(det, 1.0, places=14)

        rng = np.random.default_rng(123)
        u_e = rng.normal(0.5, 0.8, size=(25, 10))
        u_n = rng.normal(-1.1, 0.6, size=(25, 10))
        u_x, u_y = rotate_velocity_enu_to_local(u_e, u_n, e_x=e_x, e_y=e_y)

        np.testing.assert_allclose(np.hypot(u_x, u_y), np.hypot(u_e, u_n), rtol=1e-14, atol=1e-14)

    def test_reversed_crossing_direction_gives_identical_registered_profile(self) -> None:
        cfg = Phase2Config.from_toml()
        tr_rl, tr_lr, _, _ = _make_reciprocal_pair_transects()
        transects = [tr_rl, tr_lr]

        geom = estimate_section_geometry(transects, "PY13")
        reg = register_transects(transects, {"PY13": geom}, cfg)
        bank_geoms, _ = estimate_and_apply_bank_positions(reg, {"RECIP_RL": True, "RECIP_LR": True})

        self.assertAlmostEqual(bank_geoms[("PY13", "S1")].wetted_width_m, 70.0, places=9)
        self.assertEqual(reg[0].crossing_direction, "R_to_L")
        self.assertEqual(reg[1].crossing_direction, "L_to_R")

        m0 = reg[0].transect.step == 3
        m1 = reg[1].transect.step == 3
        # Reverse the L->R arrays so they match R->L physical transverse order
        np.testing.assert_allclose(reg[0].y_river_m[m0], reg[1].y_river_m[m1][::-1], rtol=0, atol=1e-11)
        np.testing.assert_allclose(reg[0].u_x_depth_avg[m0], reg[1].u_x_depth_avg[m1][::-1], rtol=0, atol=1e-11)
        np.testing.assert_allclose(reg[0].u_y_depth_avg[m0], reg[1].u_y_depth_avg[m1][::-1], rtol=0, atol=1e-11)

    def test_wgs84_to_utm31n_matches_sontek_gps_utm_to_submillimeter(self) -> None:
        cfg = Phase2Config.from_toml()
        if not cfg.archive_path.exists():
            self.skipTest("Original Genissiat ZIP archive not present.")
        member = "2010_Genissiat_data/S1/S1_PY13_M9_HQC/20101013085234.mat"
        with zipfile.ZipFile(cfg.archive_path, "r") as zf:
            tr = standardize_transect(read_matlab_transect(zf.read(member), archive_path=member))
        ok = tr.gps_quality > 0
        e_calc, n_calc = wgs84_to_utm31n_array(tr.longitude[ok], tr.latitude[ok])
        err_m = np.hypot(e_calc - tr.gps_utm_raw[ok, 0], n_calc - tr.gps_utm_raw[ok, 1])
        self.assertLess(float(np.max(err_m)), 1e-3)


if __name__ == "__main__":
    unittest.main()
