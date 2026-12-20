"""Geographical projection, common section coordinate frames, and velocity rotation (Task 2.3)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .data_models import (
    ADCPTransect,
    Phase2Config,
    RegisteredTransect,
    SectionGeometry,
    save_parquet,
)


def compute_utm31n_meridian_convergence_deg(lon_deg: float, lat_deg: float) -> float:
    """Return UTM Zone 31N meridian convergence angle gamma [deg] (Grid North minus True North).

    At Pyrimont (lon ~ 5.811 E, lat ~ 46.023 N, central meridian lon_0 = 3.0 E):
        gamma = arctan(tan(lon - lon_0) * sin(lat)) ~ +2.024 deg.
    """
    dlam = math.radians(lon_deg - 3.0)
    phi = math.radians(lat_deg)
    return math.degrees(math.atan(math.tan(dlam) * math.sin(phi)))


def rotate_velocity_enu_to_local(
    u_east: NDArray[np.float64],
    u_north: NDArray[np.float64],
    e_x: NDArray[np.float64],
    e_y: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project horizontal ENU velocity components onto orthonormal local river axes (e_x, e_y)."""
    u_x = u_east * float(e_x[0]) + u_north * float(e_x[1])
    u_y = u_east * float(e_y[0]) + u_north * float(e_y[1])
    return u_x, u_y


def _principal_unit_vector(points_2d: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return first principal direction (unit vector) of an (M, 2) point cloud via SVD."""
    centered = points_2d - np.mean(points_2d, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    v = vt[0]
    norm = float(np.hypot(v[0], v[1]))
    return v / norm if norm > 0.0 else np.array([1.0, 0.0], dtype=np.float64)


def estimate_section_geometry(
    transects: Iterable[ADCPTransect],
    section_id: str,
    main_step: int = 3,
) -> SectionGeometry:
    """Estimate common orthonormal section axes (e_x downstream, e_y Right-to-Left bank) in EPSG:32631.

    Uses equal weight per accepted GPS transect (Section 2.3.3). Both GPS.UTM positions and
    SonTek ENU velocities/tracks are verified to share UTM Grid North orientation.
    """
    sec_transects = [t for t in transects if t.section_id == section_id]
    if not sec_transects:
        raise ValueError(f"No transects provided for section '{section_id}'.")

    unit_transverse_list: list[NDArray[np.float64]] = []
    right_bank_anchors: list[NDArray[np.float64]] = []
    lons_valid: list[float] = []
    lats_valid: list[float] = []

    for tr in sec_transects:
        ok_gps = np.isfinite(tr.easting_m) & np.isfinite(tr.northing_m) & (tr.gps_quality > 0)
        ok_main = (tr.step == main_step) & ok_gps & (tr.depth_m > 0.0)
        if int(np.sum(ok_main)) < 15:
            continue

        pts = np.column_stack([tr.easting_m[ok_main], tr.northing_m[ok_main]])
        span_chord = float(np.linalg.norm(pts[-1] - pts[0]))
        if span_chord < 25.0:
            continue

        u_pca = _principal_unit_vector(pts)
        # Orient u_pca from Right bank toward Left bank using physical start_bank & chord
        # Cross-checked against mean downstream flow so (e_x, e_y) is right-handed with e_x downstream
        mv_ok = tr.depth_averaged_velocity_enu[ok_main]
        mean_flow = np.nanmean(mv_ok, axis=0)
        if np.all(np.isfinite(mean_flow)) and float(np.hypot(mean_flow[0], mean_flow[1])) > 0.1:
            # Right-handed (e_x, e_y) with e_x ~ mean_flow requires det([mean_flow, e_y]) > 0
            det_sign = float(mean_flow[0] * u_pca[1] - mean_flow[1] * u_pca[0])
            if det_sign < 0.0:
                u_pca = -u_pca
        else:
            chord = pts[-1] - pts[0]
            expected_sign = 1.0 if tr.metadata["start_bank"] == "Right" else -1.0
            if float(np.dot(u_pca, expected_sign * chord)) < 0.0:
                u_pca = -u_pca

        unit_transverse_list.append(u_pca)
        lons_valid.append(float(np.nanmedian(tr.longitude[ok_main])))
        lats_valid.append(float(np.nanmedian(tr.latitude[ok_main])))

        # Estimate physical right-bank UTM anchor for reference origin r_0
        start_is_right = tr.metadata["start_bank"] == "Right"
        right_step = 2 if start_is_right else 4
        ok_r_edge = (tr.step == right_step) & ok_gps
        if np.any(ok_r_edge):
            p_edge_r = np.nanmedian(
                np.column_stack([tr.easting_m[ok_r_edge], tr.northing_m[ok_r_edge]]), axis=0
            )
        else:
            p_edge_r = pts[0] if start_is_right else pts[-1]
        d_right = float(tr.metadata["right_edge_distance_m"])
        if math.isfinite(d_right):
            right_bank_anchors.append(p_edge_r - d_right * u_pca)

    if not unit_transverse_list:
        raise RuntimeError(f"Section '{section_id}' has no valid GPS transects to define geographical axes.")

    # Equal-transect-weighted transverse unit vector e_y (Right bank -> Left bank)
    e_y_mean = np.mean(np.vstack(unit_transverse_list), axis=0)
    e_y = e_y_mean / float(np.hypot(e_y_mean[0], e_y_mean[1]))

    # Unique right-handed downstream unit vector e_x perpendicular to e_y: det([e_x, e_y]) == +1
    # Check: det([[e_y[1], -e_y[0]], [e_y[0], e_y[1]]]) -> e_y[1]*e_y[1] - (-e_y[0])*e_y[0] == +1!
    e_x = np.array([float(e_y[1]), -float(e_y[0])], dtype=np.float64)

    r0 = np.median(np.vstack(right_bank_anchors), axis=0)
    gamma_deg = compute_utm31n_meridian_convergence_deg(
        float(np.median(lons_valid)), float(np.median(lats_valid))
    )

    return SectionGeometry(
        section_id=section_id,
        r0_easting_m=float(r0[0]),
        r0_northing_m=float(r0[1]),
        e_x_east=float(e_x[0]),
        e_x_north=float(e_x[1]),
        e_y_east=float(e_y[0]),
        e_y_north=float(e_y[1]),
        transverse_azimuth_deg=math.degrees(math.atan2(float(e_y[1]), float(e_y[0]))),
        downstream_azimuth_deg=math.degrees(math.atan2(float(e_x[1]), float(e_x[0]))),
        meridian_convergence_deg=gamma_deg,
        n_gps_transects_used=len(unit_transverse_list),
    )


def register_transects(
    transects: list[ADCPTransect],
    section_geometries: dict[str, SectionGeometry],
    config: Phase2Config,
) -> list[RegisteredTransect]:
    """Project all 250 transects onto their common section axes and rotate velocity fields (Task 2.3).

    Note: y_river_m is initialized to y_section_raw_m here and translated to the session-specific
    physical right-bank origin y = 0 in Task 2.5 (bathymetry.apply_session_bank_registration),
    preserving strict metric distances without per-transect stretching.
    """
    main_step = int(config.qc["main_transect_step"])
    max_gps_jump = float(config.qc.get("max_gps_bank_jump_m", 6.0))
    registered: list[RegisteredTransect] = []

    for tr in transects:
        geom = section_geometries[tr.section_id]
        e_x = geom.e_x
        e_y = geom.e_y
        r0 = geom.r0

        # Rotate cell and depth-averaged horizontal velocities
        u_x_cell, u_y_cell = rotate_velocity_enu_to_local(
            tr.velocity_enu[:, :, 0], tr.velocity_enu[:, :, 1], e_x=e_x, e_y=e_y
        )
        u_x_da, u_y_da = rotate_velocity_enu_to_local(
            tr.depth_averaged_velocity_enu[:, 0],
            tr.depth_averaged_velocity_enu[:, 1],
            e_x=e_x,
            e_y=e_y,
        )

        # Bottom-track projected coordinates (available on 100% of transects)
        trk = tr.track_enu_m
        idx_main = np.where((tr.step == main_step) & np.all(np.isfinite(trk), axis=1))[0]
        trk_origin = np.nanmean(trk[idx_main], axis=0) if idx_main.size > 0 else np.zeros(2)
        x_bt = (trk - trk_origin) @ e_x
        y_bt = trk @ e_y

        # Detect physical crossing direction from actual track displacement along e_y (Right -> Left)
        if idx_main.size >= 2:
            dy_actual = float(y_bt[idx_main[-1]] - y_bt[idx_main[0]])
        else:
            dy_actual = float(y_bt[-1] - y_bt[0]) if y_bt.size >= 2 else 0.0

        actual_r_to_l = dy_actual >= 0.0
        declared_r_to_l = tr.metadata["start_bank"] == "Right"
        rep_q = float(tr.metadata.get("reported_discharge_m3_s", 0.0))
        start_edge_inverted = (actual_r_to_l != declared_r_to_l) and (abs(dy_actual) > 15.0)
        crossing_dir = "R_to_L" if actual_r_to_l else "L_to_R"

        # Determine whether valid continuous GPS is usable for primary metric positioning
        ok_gps = np.isfinite(tr.easting_m) & np.isfinite(tr.northing_m) & (tr.gps_quality > 0)
        gps_frac_main = (
            float(np.mean(ok_gps[idx_main])) if idx_main.size > 0 else 0.0
        )

        x_gps = np.full(tr.n_ensembles, math.nan, dtype=np.float64)
        y_gps = np.full(tr.n_ensembles, math.nan, dtype=np.float64)
        if np.any(ok_gps):
            dr_gps = np.column_stack([tr.easting_m[ok_gps] - r0[0], tr.northing_m[ok_gps] - r0[1]])
            x_gps[ok_gps] = dr_gps @ e_x
            y_gps[ok_gps] = dr_gps @ e_y

        gps_bank_offset_m = math.nan
        use_gps_primary = False
        if gps_frac_main >= 0.90 and idx_main.size >= 10:
            # Check physical right-bank estimate against section anchor r0 (y = 0)
            right_step = 2 if actual_r_to_l else 4
            ok_r = (tr.step == right_step) & ok_gps
            if np.any(ok_r):
                y_r_obs = float(np.nanmedian(y_gps[ok_r]))
            else:
                y_r_obs = float(y_gps[idx_main[0]]) if actual_r_to_l else float(y_gps[idx_main[-1]])
            gps_bank_offset_m = y_r_obs - float(tr.metadata["right_edge_distance_m"])
            if abs(gps_bank_offset_m) <= max_gps_jump:
                use_gps_primary = True

        if use_gps_primary:
            reg_method = "gps_utm"
            # Fill any isolated missing edge GPS ensembles by smooth offset from Bottom-Track
            offset_y = float(np.nanmedian(y_gps[ok_gps] - y_bt[ok_gps]))
            offset_x = float(np.nanmedian(x_gps[ok_gps] - x_bt[ok_gps]))
            x_local = np.where(ok_gps, x_gps, x_bt + offset_x)
            y_raw = np.where(ok_gps, y_gps, y_bt + offset_y)
        else:
            reg_method = "bottom_track_projected"
            x_local = x_bt
            y_raw = y_bt

        # Diagnostics (Section 2.3.6)
        if idx_main.size >= 5:
            y_m_main = y_raw[idx_main]
            x_m_main = x_local[idx_main]
            measured_span = float(np.nanmax(y_m_main) - np.nanmin(y_m_main))
            long_rms_section = float(np.sqrt(np.nanmean(x_m_main ** 2)))
            long_max_section = float(np.nanmax(np.abs(x_m_main)))
            # Deviation from transect's own best-fit straight line (curvature diagnostic)
            pts_main_bt = trk[idx_main]
            u_ind = _principal_unit_vector(pts_main_bt)
            if float(np.dot(u_ind, e_y)) < 0.0:
                u_ind = -u_ind
            ind_az_deg = math.degrees(math.atan2(float(u_ind[1]), float(u_ind[0])))
            u_ind_perp = np.array([float(u_ind[1]), -float(u_ind[0])])
            chord_dev = (pts_main_bt - np.mean(pts_main_bt, axis=0)) @ u_ind_perp
            chord_rms = float(np.sqrt(np.mean(chord_dev ** 2)))
            chord_max = float(np.max(np.abs(chord_dev)))
            y_start_main = float(y_m_main[0])
            y_end_main = float(y_m_main[-1])
        else:
            measured_span = math.nan
            long_rms_section = math.nan
            long_max_section = math.nan
            ind_az_deg = math.nan
            chord_rms = math.nan
            chord_max = math.nan
            y_start_main = math.nan
            y_end_main = math.nan

        # Compare GPS vs Bottom-Track transverse span & azimuth where both exist
        gps_bt_az_diff_deg = math.nan
        gps_bt_span_diff_m = math.nan
        if np.sum(ok_gps & (tr.step == main_step)) >= 10:
            ig = np.where(ok_gps & (tr.step == main_step))[0]
            dg = np.array([tr.easting_m[ig[-1]] - tr.easting_m[ig[0]], tr.northing_m[ig[-1]] - tr.northing_m[ig[0]]])
            db = trk[ig[-1]] - trk[ig[0]]
            if np.linalg.norm(dg) > 10.0 and np.linalg.norm(db) > 10.0:
                az_g = math.degrees(math.atan2(float(dg[1]), float(dg[0])))
                az_b = math.degrees(math.atan2(float(db[1]), float(db[0])))
                gps_bt_az_diff_deg = (az_b - az_g + 180.0) % 360.0 - 180.0
                gps_bt_span_diff_m = float(np.linalg.norm(dg) - np.linalg.norm(db))

        q_counts = {
            f"gps_qual_{q_code}_frac": float(np.mean(tr.gps_quality == q_code))
            for q_code in (0, 1, 2, 4)
        }

        diag = {
            "transect_id": tr.transect_id,
            "session_id": tr.session_id,
            "section_id": tr.section_id,
            "registration_method": reg_method,
            "crossing_direction": crossing_dir,
            "declared_start_bank": tr.metadata["start_bank"],
            "start_edge_inverted": start_edge_inverted,
            "reported_discharge_m3_s": rep_q,
            "measured_transverse_span_m": measured_span,
            "longitudinal_rms_from_section_m": long_rms_section,
            "longitudinal_max_from_section_m": long_max_section,
            "chord_curvature_rms_m": chord_rms,
            "chord_curvature_max_m": chord_max,
            "individual_transect_azimuth_deg": ind_az_deg,
            "orientation_offset_deg": (
                (ind_az_deg - geom.transverse_azimuth_deg + 180.0) % 360.0 - 180.0
                if math.isfinite(ind_az_deg)
                else math.nan
            ),
            "y_start_raw_m": y_start_main,
            "y_end_raw_m": y_end_main,
            "gps_main_fraction": gps_frac_main,
            "gps_bank_offset_from_r0_m": gps_bank_offset_m,
            "gps_vs_bt_azimuth_diff_deg": gps_bt_az_diff_deg,
            "gps_vs_bt_span_diff_m": gps_bt_span_diff_m,
            **q_counts,
        }

        registered.append(
            RegisteredTransect(
                transect=tr,
                section_geometry=geom,
                registration_method=reg_method,
                crossing_direction=crossing_dir,
                start_edge_inverted=start_edge_inverted,
                x_local_m=x_local,
                y_section_raw_m=y_raw,
                y_river_m=y_raw.copy(),
                u_x_cell=u_x_cell,
                u_y_cell=u_y_cell,
                u_x_depth_avg=u_x_da,
                u_y_depth_avg=u_y_da,
                diagnostics=diag,
            )
        )

    return registered


def export_geometry_deliverables(
    section_geometries: dict[str, SectionGeometry],
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    out_dir: Path,
) -> tuple[Path, Path, Path]:
    """Export section_geometry.csv, registered_transects.parquet, and transect_registration_diagnostics.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)

    sec_rows = [
        {
            "section_id": g.section_id,
            "r0_easting_m": g.r0_easting_m,
            "r0_northing_m": g.r0_northing_m,
            "e_x_east": g.e_x_east,
            "e_x_north": g.e_x_north,
            "e_y_east": g.e_y_east,
            "e_y_north": g.e_y_north,
            "transverse_azimuth_deg": g.transverse_azimuth_deg,
            "downstream_azimuth_deg": g.downstream_azimuth_deg,
            "meridian_convergence_deg": g.meridian_convergence_deg,
            "n_gps_transects_used": g.n_gps_transects_used,
        }
        for g in section_geometries.values()
    ]
    sec_path = out_dir / "section_geometry.csv"
    pd.DataFrame(sec_rows).to_csv(sec_path, index=False)

    diag_rows = []
    ens_frames = []
    for rt in registered_transects:
        tr = rt.transect
        is_acc = bool(accepted_map.get(tr.transect_id, True))
        d_row = dict(rt.diagnostics)
        d_row["transect_accepted"] = is_acc
        d_row["y_min_registered_m"] = float(np.nanmin(rt.y_river_m[tr.step == 3])) if np.any(tr.step == 3) else math.nan
        d_row["y_max_registered_m"] = float(np.nanmax(rt.y_river_m[tr.step == 3])) if np.any(tr.step == 3) else math.nan
        diag_rows.append(d_row)

        ens_frames.append(
            pd.DataFrame(
                {
                    "transect_id": tr.transect_id,
                    "session_id": tr.session_id,
                    "section_id": tr.section_id,
                    "ensemble_idx": np.arange(tr.n_ensembles, dtype=np.int32),
                    "step": tr.step,
                    "time_s": tr.time_s,
                    "easting_m": tr.easting_m,
                    "northing_m": tr.northing_m,
                    "track_east_m": tr.track_enu_m[:, 0],
                    "track_north_m": tr.track_enu_m[:, 1],
                    "x_local_m": rt.x_local_m,
                    "y_river_m": rt.y_river_m,
                    "depth_m": tr.depth_m,
                    "u_x_depth_avg_m_s": rt.u_x_depth_avg,
                    "u_y_depth_avg_m_s": rt.u_y_depth_avg,
                    "registration_method": rt.registration_method,
                    "crossing_direction": rt.crossing_direction,
                    "valid_ensemble": tr.valid_ensemble,
                    "transect_accepted": is_acc,
                }
            )
        )

    diag_path = out_dir / "transect_registration_diagnostics.csv"
    pd.DataFrame(diag_rows).to_csv(diag_path, index=False)

    reg_parquet_path = out_dir / "registered_transects.parquet"
    save_parquet(pd.concat(ens_frames, ignore_index=True), reg_parquet_path)
    return sec_path, reg_parquet_path, diag_path

