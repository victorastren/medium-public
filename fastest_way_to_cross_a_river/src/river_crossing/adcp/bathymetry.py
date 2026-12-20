"""Physical bank estimation, coordinate translation to y=0 at Right Bank, and bathymetry (Task 2.5)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .data_models import Phase2Config, RegisteredTransect


@dataclass(frozen=True)
class SessionBankGeometry:
    """Estimated physical bank coordinates and wetted/measured widths for one (section, session)."""

    section_id: str
    session_id: str
    n_accepted_transects: int
    registration_mode: str
    y_right_raw_median_m: float
    y_left_raw_median_m: float
    wetted_width_m: float
    measured_y_min_m: float
    measured_y_max_m: float
    measured_width_m: float
    right_unmeasured_gap_m: float
    left_unmeasured_gap_m: float
    right_edge_method: str
    left_edge_method: str
    wetted_width_iqr_m: float


def estimate_and_apply_bank_positions(
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    main_step: int = 3,
) -> tuple[dict[tuple[str, str], SessionBankGeometry], pd.DataFrame]:
    """Estimate physical bank positions per (section, session) and shift y_river_m so Right Bank = 0 (Section 2.5.3).

    - On GPS-registered sessions, physical Right/Left bank positions are estimated in the common
      section coordinate using stationary edge phases (Step 2 and Step 4) plus reported DistancesToBank,
      and y_river_m = y_section_raw_m - y_R_hat.
    - On Bottom-Track-only sessions (PY13 S2, S2Bis, S3, S4), each transect's unstretched physical width
      L_i = (y_L_edge_i + d_L_i) - (y_R_edge_i - d_R_i) determines the session median wetted width
      L_river = median_i(L_i), and each transect is translated (never stretched!) so its physical bank
      midpoint (y_R_i + y_L_i)/2 aligns with L_river / 2.
    """
    grouped: dict[tuple[str, str], list[RegisteredTransect]] = {}
    for rt in registered_transects:
        key = (rt.transect.section_id, rt.transect.session_id)
        grouped.setdefault(key, []).append(rt)

    bank_geoms: dict[tuple[str, str], SessionBankGeometry] = {}
    per_transect_rows: list[dict[str, object]] = []

    for (sec_id, sess_id), tr_list in sorted(grouped.items()):
        acc_list = [
            rt for rt in tr_list if accepted_map.get(rt.transect.transect_id, True) and (not rt.start_edge_inverted)
        ]
        ref_list = acc_list if acc_list else tr_list

        n_gps_mode = sum(1 for rt in ref_list if rt.registration_method == "gps_utm")
        use_common_gps_frame = n_gps_mode >= max(3, int(0.6 * len(ref_list)))

        yr_ests: list[float] = []
        yl_ests: list[float] = []
        width_ests: list[float] = []
        right_methods: list[str] = []
        left_methods: list[str] = []

        # Per-transect raw bank coordinates in each transect's own y_section_raw_m
        raw_bounds: dict[str, tuple[float, float, float, float]] = {}

        for rt in tr_list:
            tr = rt.transect
            actual_r_to_l = rt.crossing_direction == "R_to_L"
            step_r = 2 if actual_r_to_l else 4
            step_l = 4 if actual_r_to_l else 2

            d_r = float(tr.metadata["right_edge_distance_m"])
            d_l = float(tr.metadata["left_edge_distance_m"])
            right_methods.append(str(tr.metadata.get("right_edge_method", "Sloped")))
            left_methods.append(str(tr.metadata.get("left_edge_method", "Sloped")))

            y_raw = rt.y_section_raw_m
            mask_r = (tr.step == step_r) & np.isfinite(y_raw)
            mask_l = (tr.step == step_l) & np.isfinite(y_raw)
            mask_m = (tr.step == main_step) & np.isfinite(y_raw)

            if np.any(mask_r):
                y_edge_r = float(np.nanmedian(y_raw[mask_r]))
            elif np.any(mask_m):
                y_edge_r = float(y_raw[mask_m][0] if actual_r_to_l else y_raw[mask_m][-1])
            else:
                y_edge_r = 0.0

            if np.any(mask_l):
                y_edge_l = float(np.nanmedian(y_raw[mask_l]))
            elif np.any(mask_m):
                y_edge_l = float(y_raw[mask_m][-1] if actual_r_to_l else y_raw[mask_m][0])
            else:
                y_edge_l = y_edge_r

            yr_i = y_edge_r - (d_r if math.isfinite(d_r) else 0.0)
            yl_i = y_edge_l + (d_l if math.isfinite(d_l) else 0.0)
            raw_bounds[tr.transect_id] = (yr_i, yl_i, y_edge_r, y_edge_l)

            is_acc = accepted_map.get(tr.transect_id, True) and (not rt.start_edge_inverted)
            if is_acc or (not acc_list):
                if (not use_common_gps_frame) or (rt.registration_method == "gps_utm"):
                    yr_ests.append(yr_i)
                    yl_ests.append(yl_i)
                width_ests.append(yl_i - yr_i)

        w_med = float(np.nanmedian(width_ests))
        w_iqr = (
            float(np.nanpercentile(width_ests, 75) - np.nanpercentile(width_ests, 25))
            if len(width_ests) >= 2
            else 0.0
        )

        if use_common_gps_frame and yr_ests and yl_ests:
            yr_hat = float(np.nanmedian(yr_ests))
            yl_hat = float(np.nanmedian(yl_ests))
            wetted_width = yl_hat - yr_hat
            reg_mode = "common_gps_utm_bank_median"
        else:
            yr_hat = 0.0
            yl_hat = w_med
            wetted_width = w_med
            reg_mode = "bottom_track_bank_midpoint_translation"

        # Translate y_river_m (strict metric translation, zero stretching!)
        meas_mins: list[float] = []
        meas_maxs: list[float] = []

        for rt in tr_list:
            tr = rt.transect
            yr_i, yl_i, y_edge_r, y_edge_l = raw_bounds[tr.transect_id]
            if use_common_gps_frame and rt.registration_method == "gps_utm":
                shift = -yr_hat
            else:
                # Translate unstretched track so its physical bank midpoint sits at wetted_width / 2
                mid_i = 0.5 * (yr_i + yl_i)
                shift = 0.5 * wetted_width - mid_i

            rt.y_river_m = rt.y_section_raw_m + shift
            is_acc = accepted_map.get(tr.transect_id, True) and (not rt.start_edge_inverted)

            m_valid = (tr.step == main_step) & np.isfinite(rt.y_river_m) & (tr.depth_m > 0.0)
            y_m_min = float(np.nanmin(rt.y_river_m[m_valid])) if np.any(m_valid) else math.nan
            y_m_max = float(np.nanmax(rt.y_river_m[m_valid])) if np.any(m_valid) else math.nan
            if is_acc and math.isfinite(y_m_min) and math.isfinite(y_m_max):
                meas_mins.append(y_m_min)
                meas_maxs.append(y_m_max)

            per_transect_rows.append(
                {
                    "section_id": sec_id,
                    "session_id": sess_id,
                    "transect_id": tr.transect_id,
                    "accepted": is_acc,
                    "registration_method": rt.registration_method,
                    "crossing_direction": rt.crossing_direction,
                    "right_edge_distance_m": float(tr.metadata["right_edge_distance_m"]),
                    "left_edge_distance_m": float(tr.metadata["left_edge_distance_m"]),
                    "y_right_bank_est_m": yr_i + shift,
                    "y_left_bank_est_m": yl_i + shift,
                    "individual_wetted_width_est_m": yl_i - yr_i,
                    "measured_y_min_m": y_m_min,
                    "measured_y_max_m": y_m_max,
                    "measured_span_m": y_m_max - y_m_min if math.isfinite(y_m_min) else math.nan,
                    "session_wetted_width_m": wetted_width,
                }
            )

        meas_y_a = max(0.0, float(np.nanmedian(meas_mins))) if meas_mins else 0.0
        meas_y_b = min(wetted_width, float(np.nanmedian(meas_maxs))) if meas_maxs else wetted_width

        r_method_mode = max(set(right_methods), key=right_methods.count) if right_methods else "Sloped"
        l_method_mode = max(set(left_methods), key=left_methods.count) if left_methods else "Sloped"

        if not acc_list:
            # Transition-ramp groups still have y_river_m shifted above, but are omitted from stationary stage geometries
            continue

        bank_geoms[(sec_id, sess_id)] = SessionBankGeometry(
            section_id=sec_id,
            session_id=sess_id,
            n_accepted_transects=len(acc_list),
            registration_mode=reg_mode,
            y_right_raw_median_m=yr_hat,
            y_left_raw_median_m=yl_hat,
            wetted_width_m=wetted_width,
            measured_y_min_m=meas_y_a,
            measured_y_max_m=meas_y_b,
            measured_width_m=max(0.0, meas_y_b - meas_y_a),
            right_unmeasured_gap_m=meas_y_a,
            left_unmeasured_gap_m=max(0.0, wetted_width - meas_y_b),
            right_edge_method=r_method_mode,
            left_edge_method=l_method_mode,
            wetted_width_iqr_m=w_iqr,
        )

    return bank_geoms, pd.DataFrame(per_transect_rows)


def reconstruct_bathymetry_and_navigable_domains(
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    bank_geoms: dict[tuple[str, str], SessionBankGeometry],
    config: Phase2Config,
    out_dir: Path | None = None,
    bank_estimates_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reconstruct equal-transect-weighted bathymetry, wetted areas, and navigable widths (Section 2.5)."""
    main_step = int(config.qc["main_transect_step"])
    bin_widths = [float(bw) for bw in config.profiles.get("sensitivity_bin_widths_m", [0.5, 1.0, 2.0])]
    primary_bw = float(config.profiles["transverse_bin_width_m"])
    if primary_bw not in bin_widths:
        bin_widths.insert(0, primary_bw)
    min_tr_req = int(config.profiles["min_contributing_transects"])
    min_cov_req = float(config.profiles["min_transect_coverage"])
    min_depths = [float(d) for d in config.near_bank["minimum_depths_m"]]

    grouped: dict[tuple[str, str], list[RegisteredTransect]] = {}
    for rt in registered_transects:
        if accepted_map.get(rt.transect.transect_id, True) and (not rt.start_edge_inverted):
            grouped.setdefault((rt.transect.section_id, rt.transect.session_id), []).append(rt)

    bathy_rows: list[dict[str, object]] = []
    geom_summary_rows: list[dict[str, object]] = []
    nav_sens_rows: list[dict[str, object]] = []

    for (sec_id, sess_id), acc_list in sorted(grouped.items()):
        bgeom = bank_geoms[(sec_id, sess_id)]
        L_riv = bgeom.wetted_width_m
        n_sess = len(acc_list)

        for bw in bin_widths:
            n_bins = max(2, int(math.ceil(L_riv / bw)))
            edges = np.linspace(0.0, L_riv, n_bins + 1, dtype=np.float64)
            centers = 0.5 * (edges[:-1] + edges[1:])

            # Per-transect medians of selected depth, VB depth, BT depth, and (VB - BT) difference
            h_mat = np.full((n_sess, n_bins), math.nan, dtype=np.float64)
            vb_mat = np.full((n_sess, n_bins), math.nan, dtype=np.float64)
            bt_mat = np.full((n_sess, n_bins), math.nan, dtype=np.float64)
            dh_mat = np.full((n_sess, n_bins), math.nan, dtype=np.float64)

            for i, rt in enumerate(acc_list):
                tr = rt.transect
                # Include valid main transect + valid stationary edge ensembles for bathymetry coverage
                m_ok = np.isin(tr.step, [2, main_step, 4]) & np.isfinite(rt.y_river_m) & (tr.depth_m > 0.0)
                y_obs = rt.y_river_m[m_ok]
                h_obs = tr.depth_m[m_ok]
                vb_obs = tr.vb_depth_m[m_ok]
                bt_obs = tr.bt_depth_m[m_ok]

                b_idx = np.searchsorted(edges, y_obs, side="right") - 1
                for b in range(n_bins):
                    in_b = b_idx == b
                    if np.any(in_b):
                        h_mat[i, b] = float(np.nanmedian(h_obs[in_b]))
                        vb_sub = vb_obs[in_b]
                        bt_sub = bt_obs[in_b]
                        if np.any(vb_sub > 0):
                            vb_mat[i, b] = float(np.nanmedian(vb_sub[vb_sub > 0]))
                        if np.any(bt_sub > 0):
                            bt_mat[i, b] = float(np.nanmedian(bt_sub[bt_sub > 0]))
                        both_pos = (vb_sub > 0) & (bt_sub > 0)
                        if np.any(both_pos):
                            dh_mat[i, b] = float(np.nanmedian(vb_sub[both_pos] - bt_sub[both_pos]))

            import warnings

            n_contrib = np.sum(np.isfinite(h_mat), axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                h_mean = np.nanmean(h_mat, axis=0)
                h_std = np.nanstd(h_mat, axis=0, ddof=1)
                h_q25 = np.nanpercentile(h_mat, 25, axis=0)
                h_q50 = np.nanpercentile(h_mat, 50, axis=0)
                h_q75 = np.nanpercentile(h_mat, 75, axis=0)
                vb_mean = np.nanmean(vb_mat, axis=0)
                bt_mean = np.nanmean(bt_mat, axis=0)
                dh_mean = np.nanmean(dh_mat, axis=0)

            well_supp = (n_contrib >= min(min_tr_req, n_sess)) & ((n_contrib / max(1, n_sess)) >= min_cov_req)

            # Reconstruct full-width bathymetry profile h_full(y) respecting sloped vs vertical bank geometry
            obs_idx = np.where(n_contrib >= 2)[0]
            if obs_idx.size == 0:
                obs_idx = np.where(n_contrib >= 1)[0]

            y_first = float(centers[obs_idx[0]])
            h_first = float(h_mean[obs_idx[0]])
            y_last = float(centers[obs_idx[-1]])
            h_last = float(h_mean[obs_idx[-1]])

            # Construct knot vectors including physical banks y=0 and y=L_riv (Section 2.5.4)
            h_bank_right = 0.0 if bgeom.right_edge_method != "Vertical" else h_first
            h_bank_left = 0.0 if bgeom.left_edge_method != "Vertical" else h_last

            y_knots = np.concatenate([[0.0], centers[obs_idx], [L_riv]])
            h_knots = np.concatenate([[h_bank_right], h_mean[obs_idx], [h_bank_left]])
            y_knots_u, u_idx = np.unique(y_knots, return_index=True)
            h_knots_u = h_knots[u_idx]

            h_reconstructed = np.interp(centers, y_knots_u, h_knots_u)
            is_extrapolated = (centers < y_first - 1e-9) | (centers > y_last + 1e-9)

            if abs(bw - primary_bw) <= 1e-9:
                for b in range(n_bins):
                    bathy_rows.append(
                        {
                            "section_id": sec_id,
                            "session_id": sess_id,
                            "bin_width_m": bw,
                            "bin_idx": b,
                            "y_center_m": float(centers[b]),
                            "y_left_edge_m": float(edges[b]),
                            "y_right_edge_m": float(edges[b + 1]),
                            "Y_normalized": float(centers[b] / L_riv),
                            "n_transects": int(n_contrib[b]),
                            "coverage_fraction": float(n_contrib[b] / max(1, n_sess)),
                            "well_supported": bool(well_supp[b]),
                            "is_extrapolated": bool(is_extrapolated[b]),
                            "depth_measured_mean_m": float(h_mean[b]),
                            "depth_reconstructed_m": float(h_reconstructed[b]),
                            "depth_std_m": float(h_std[b]) if n_contrib[b] >= 2 else math.nan,
                            "depth_q25_m": float(h_q25[b]),
                            "depth_q50_m": float(h_q50[b]),
                            "depth_q75_m": float(h_q75[b]),
                            "vb_depth_mean_m": float(vb_mean[b]),
                            "bt_depth_mean_m": float(bt_mean[b]),
                            "vb_minus_bt_depth_m": float(dh_mean[b]),
                        }
                    )

                # Wetted cross-sectional area integration on fine grid (Section 2.5.5)
                y_fine = np.linspace(0.0, L_riv, 2001, dtype=np.float64)
                h_fine = np.interp(y_fine, y_knots_u, h_knots_u)
                area_total = float(np.trapezoid(h_fine, y_fine))

                in_meas = (y_fine >= y_first) & (y_fine <= y_last)
                area_measured = float(np.trapezoid(h_fine[in_meas], y_fine[in_meas])) if np.any(in_meas) else 0.0
                area_extrap = area_total - area_measured

                rep_areas = [
                    float(rt.transect.metadata["reported_area_m2"])
                    for rt in acc_list
                    if math.isfinite(float(rt.transect.metadata.get("reported_area_m2", math.nan)))
                ]
                area_reported_med = float(np.median(rep_areas)) if rep_areas else math.nan
                eps_area = (
                    (area_total - area_reported_med) / area_reported_med
                    if (math.isfinite(area_reported_med) and area_reported_med > 0.0)
                    else math.nan
                )

                geom_summary_rows.append(
                    {
                        "section_id": sec_id,
                        "session_id": sess_id,
                        "bin_width_m": bw,
                        "n_accepted_transects": n_sess,
                        "registration_mode": bgeom.registration_mode,
                        "wetted_width_m": L_riv,
                        "wetted_width_iqr_m": bgeom.wetted_width_iqr_m,
                        "measured_y_min_m": y_first,
                        "measured_y_max_m": y_last,
                        "measured_width_m": y_last - y_first,
                        "right_unmeasured_gap_m": y_first,
                        "left_unmeasured_gap_m": L_riv - y_last,
                        "right_edge_method": bgeom.right_edge_method,
                        "left_edge_method": bgeom.left_edge_method,
                        "mean_depth_m": area_total / L_riv,
                        "max_depth_m": float(np.max(h_fine)),
                        "area_reconstructed_m2": area_total,
                        "area_measured_part_m2": area_measured,
                        "area_extrapolated_part_m2": area_extrap,
                        "area_reported_median_m2": area_reported_med,
                        "area_relative_diff_eps_A": eps_area,
                        "mean_vb_minus_bt_m": float(np.nanmean(dh_mean)),
                    }
                )

                # Minimum-depth navigable width sensitivity (Section 2.5.6)
                for h_min in min_depths:
                    accessible = h_fine >= h_min
                    if not np.any(accessible):
                        nav_sens_rows.append(
                            {
                                "section_id": sec_id,
                                "session_id": sess_id,
                                "h_min_m": h_min,
                                "has_accessible_domain": False,
                                "is_single_connected_interval": False,
                                "y_nav_min_m": math.nan,
                                "y_nav_max_m": math.nan,
                                "navigable_width_m": 0.0,
                                "navigable_fraction": 0.0,
                                "effective_right_clearance_m": math.nan,
                                "effective_left_clearance_m": math.nan,
                            }
                        )
                        continue

                    # Identify connected intervals where h(y) >= h_min
                    padded = np.concatenate([[False], accessible, [False]])
                    starts = np.where(padded[1:] & (~padded[:-1]))[0]
                    ends = np.where((~padded[1:]) & padded[:-1])[0] - 1
                    seg_lengths = y_fine[ends] - y_fine[starts]
                    best_k = int(np.argmax(seg_lengths))
                    y_n0 = float(y_fine[starts[best_k]])
                    y_n1 = float(y_fine[ends[best_k]])
                    L_nav = y_n1 - y_n0

                    nav_sens_rows.append(
                        {
                            "section_id": sec_id,
                            "session_id": sess_id,
                            "h_min_m": h_min,
                            "has_accessible_domain": L_nav > 0.0,
                            "is_single_connected_interval": bool(starts.size == 1),
                            "n_connected_components": int(starts.size),
                            "y_nav_min_m": y_n0,
                            "y_nav_max_m": y_n1,
                            "navigable_width_m": L_nav,
                            "navigable_fraction": L_nav / L_riv,
                            "effective_right_clearance_m": y_n0,
                            "effective_left_clearance_m": L_riv - y_n1,
                        }
                    )
            else:
                # Sensitivity row for alternative bin widths (0.5 m, 2.0 m)
                y_fine = np.linspace(0.0, L_riv, 2001, dtype=np.float64)
                h_fine = np.interp(y_fine, y_knots_u, h_knots_u)
                area_total = float(np.trapezoid(h_fine, y_fine))
                geom_summary_rows.append(
                    {
                        "section_id": sec_id,
                        "session_id": sess_id,
                        "bin_width_m": bw,
                        "n_accepted_transects": n_sess,
                        "registration_mode": bgeom.registration_mode,
                        "wetted_width_m": L_riv,
                        "wetted_width_iqr_m": bgeom.wetted_width_iqr_m,
                        "measured_y_min_m": y_first,
                        "measured_y_max_m": y_last,
                        "measured_width_m": y_last - y_first,
                        "right_unmeasured_gap_m": y_first,
                        "left_unmeasured_gap_m": L_riv - y_last,
                        "right_edge_method": bgeom.right_edge_method,
                        "left_edge_method": bgeom.left_edge_method,
                        "mean_depth_m": area_total / L_riv,
                        "max_depth_m": float(np.max(h_fine)),
                        "area_reconstructed_m2": area_total,
                        "area_measured_part_m2": math.nan,
                        "area_extrapolated_part_m2": math.nan,
                        "area_reported_median_m2": math.nan,
                        "area_relative_diff_eps_A": math.nan,
                        "mean_vb_minus_bt_m": float(np.nanmean(dh_mean)),
                    }
                )

    bathy_df = pd.DataFrame(bathy_rows)
    geom_df = pd.DataFrame(geom_summary_rows)
    nav_df = pd.DataFrame(nav_sens_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bathy_df.to_csv(out_dir / "bathymetry_profiles.csv", index=False)
        geom_df.to_csv(out_dir / "cross_section_geometry.csv", index=False)
        nav_df.to_csv(out_dir / "navigable_width_sensitivity.csv", index=False)
        if bank_estimates_df is not None:
            bank_estimates_df.to_csv(out_dir / "bank_position_estimates.csv", index=False)

    return bathy_df, geom_df, nav_df

