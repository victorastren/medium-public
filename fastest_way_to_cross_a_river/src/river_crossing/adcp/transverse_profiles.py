"""Equal-transect-weighted transverse velocity profiles, reciprocal diagnostics, and interpolation (Task 2.7)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.interpolate import CubicSpline

from ..flows.empirical import EmpiricalLongitudinalFlow
from .bathymetry import SessionBankGeometry
from .data_models import Phase2Config, RegisteredTransect, save_parquet
from .vertical_profiles import compute_layer_overlap_velocity


@dataclass
class TransectSampleTrack:
    """Lightweight container for binning a single transect's 1D horizontal velocity samples."""

    transect_id: str
    section_id: str
    session_id: str
    team_id: str
    instrument_serial: str
    crossing_direction: str
    time_s: NDArray[np.float64]
    y_river_m: NDArray[np.float64]
    u_x: NDArray[np.float64]
    u_y: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]


def deduplicate_ensemble_samples(
    time_s: NDArray[np.float64],
    y_m: NDArray[np.float64],
    u_x: NDArray[np.float64],
    u_y: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Remove duplicate ensemble records (identical timestamp and position) within a transect."""
    if time_s.size <= 1:
        return y_m, u_x, u_y
    rounded_key = np.column_stack([np.round(time_s, 4), np.round(y_m, 5)])
    _, uniq_idx = np.unique(rounded_key, axis=0, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    return y_m[uniq_idx], u_x[uniq_idx], u_y[uniq_idx]


def bin_and_aggregate_transect_velocities(
    tracks: Sequence[TransectSampleTrack],
    wetted_width_m: float,
    bin_width_m: float = 1.0,
    min_contributing_transects: int = 5,
    min_transect_coverage: float = 0.5,
    representation: str = "upper_025_075",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute within-transect bin medians (and means) and equal-transect-weighted session profile (Section 2.7.1-2.7.2).

    Returns (per_transect_bin_df, session_mean_profile_df).
    """
    if wetted_width_m <= 0.0 or bin_width_m <= 0.0:
        raise ValueError("wetted_width_m and bin_width_m must be positive.")

    n_bins = max(1, int(math.ceil(wetted_width_m / bin_width_m - 1e-12)))
    edges = np.linspace(0.0, wetted_width_m, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_sess = len(tracks)

    sec_id = tracks[0].section_id if tracks else "UNKNOWN"
    sess_id = tracks[0].session_id if tracks else "UNKNOWN"

    ux_med_mat = np.full((n_sess, n_bins), math.nan, dtype=np.float64)
    uy_med_mat = np.full((n_sess, n_bins), math.nan, dtype=np.float64)
    ux_mean_mat = np.full((n_sess, n_bins), math.nan, dtype=np.float64)
    uy_mean_mat = np.full((n_sess, n_bins), math.nan, dtype=np.float64)
    ens_cnt_mat = np.zeros((n_sess, n_bins), dtype=np.int32)

    tr_bin_rows: list[dict[str, object]] = []

    for i, trk in enumerate(tracks):
        ok = (
            trk.valid_mask
            & np.isfinite(trk.y_river_m)
            & np.isfinite(trk.u_x)
            & np.isfinite(trk.u_y)
        )
        if not np.any(ok):
            continue

        y_clean, ux_clean, uy_clean = deduplicate_ensemble_samples(
            trk.time_s[ok], trk.y_river_m[ok], trk.u_x[ok], trk.u_y[ok]
        )
        # Assign bins in [0, wetted_width_m]; include right endpoint y == L_river in last bin
        b_idx = np.searchsorted(edges, y_clean, side="right") - 1
        b_idx = np.where(np.isclose(y_clean, wetted_width_m, atol=1e-9), n_bins - 1, b_idx)

        tr_start_time = float(np.nanmin(trk.time_s[ok]))
        for b in range(n_bins):
            in_b = b_idx == b
            cnt = int(np.sum(in_b))
            if cnt == 0:
                continue
            ux_b = ux_clean[in_b]
            uy_b = uy_clean[in_b]
            med_x = float(np.median(ux_b))
            med_y = float(np.median(uy_b))
            mn_x = float(np.mean(ux_b))
            mn_y = float(np.mean(uy_b))

            ux_med_mat[i, b] = med_x
            uy_med_mat[i, b] = med_y
            ux_mean_mat[i, b] = mn_x
            uy_mean_mat[i, b] = mn_y
            ens_cnt_mat[i, b] = cnt

            tr_bin_rows.append(
                {
                    "section_id": trk.section_id,
                    "session_id": trk.session_id,
                    "representation": representation,
                    "bin_width_m": bin_width_m,
                    "transect_id": trk.transect_id,
                    "start_time_s": tr_start_time,
                    "team_id": trk.team_id,
                    "instrument_serial": trk.instrument_serial,
                    "crossing_direction": trk.crossing_direction,
                    "bin_idx": b,
                    "y_center_m": float(centers[b]),
                    "n_ensembles_in_bin": cnt,
                    "u_x_median_m_s": med_x,
                    "u_y_median_m_s": med_y,
                    "u_x_mean_m_s": mn_x,
                    "u_y_mean_m_s": mn_y,
                }
            )

    mean_rows: list[dict[str, object]] = []
    teams_arr = np.array([t.team_id for t in tracks], dtype=object)
    inst_arr = np.array([t.instrument_serial for t in tracks], dtype=object)

    for b in range(n_bins):
        contrib = np.isfinite(ux_med_mat[:, b]) & np.isfinite(uy_med_mat[:, b])
        n_tr_b = int(np.sum(contrib))
        n_ens_b = int(np.sum(ens_cnt_mat[contrib, b])) if n_tr_b > 0 else 0
        n_teams_b = len(set(teams_arr[contrib].tolist())) if n_tr_b > 0 else 0
        n_inst_b = len(set(inst_arr[contrib].tolist())) if n_tr_b > 0 else 0
        cov_frac = n_tr_b / max(1, n_sess)
        eff_min_tr = min(min_contributing_transects, max(3, int(math.ceil(0.8 * n_sess))))
        well_supp = (n_tr_b >= eff_min_tr) and (cov_frac >= min_transect_coverage)

        if n_tr_b > 0:
            ux_bar = float(np.mean(ux_med_mat[contrib, b]))
            uy_bar = float(np.mean(uy_med_mat[contrib, b]))
            ux_bar_of_means = float(np.mean(ux_mean_mat[contrib, b]))
            uy_bar_of_means = float(np.mean(uy_mean_mat[contrib, b]))
            ux_std = float(np.std(ux_med_mat[contrib, b], ddof=1)) if n_tr_b >= 2 else math.nan
            uy_std = float(np.std(uy_med_mat[contrib, b], ddof=1)) if n_tr_b >= 2 else math.nan
        else:
            ux_bar = math.nan
            uy_bar = math.nan
            ux_bar_of_means = math.nan
            uy_bar_of_means = math.nan
            ux_std = math.nan
            uy_std = math.nan

        mean_rows.append(
            {
                "section_id": sec_id,
                "session_id": sess_id,
                "representation": representation,
                "bin_width_m": bin_width_m,
                "bin_idx": b,
                "y_left_edge_m": float(edges[b]),
                "y_center_m": float(centers[b]),
                "y_right_edge_m": float(edges[b + 1]),
                "Y_normalized": float(centers[b] / wetted_width_m),
                "wetted_width_m": wetted_width_m,
                "n_session_transects": n_sess,
                "n_ensembles": n_ens_b,
                "n_transects": n_tr_b,
                "n_instruments": n_inst_b,
                "n_teams": n_teams_b,
                "coverage_fraction": cov_frac,
                "well_supported": bool(well_supp),
                "u_x_mean_m_s": ux_bar,
                "u_y_mean_m_s": uy_bar,
                "u_x_mean_of_means_m_s": ux_bar_of_means,
                "u_y_mean_of_means_m_s": uy_bar_of_means,
                "u_x_std_m_s": ux_std,
                "u_y_std_m_s": uy_std,
                "u_x_se_m_s": (ux_std / math.sqrt(n_tr_b)) if (n_tr_b >= 2 and math.isfinite(ux_std)) else math.nan,
                "u_y_se_m_s": (uy_std / math.sqrt(n_tr_b)) if (n_tr_b >= 2 and math.isfinite(uy_std)) else math.nan,
            }
        )

    return pd.DataFrame(tr_bin_rows), pd.DataFrame(mean_rows)


def solve_reinsch_penalized_spline(
    y_knots: NDArray[np.float64],
    u_obs: NDArray[np.float64],
    se_obs: NDArray[np.float64],
    lambda_s: float,
    se_floor: float = 0.015,
) -> CubicSpline:
    """Exact Reinsch (1967) natural cubic smoothing spline minimizing:
        sum_b ((f(y_b) - u_b) / s_b)^2 + lambda_s * int (f''(y))^2 dy  (Section 2.7.6).
    """
    y = np.asarray(y_knots, dtype=np.float64)
    u = np.asarray(u_obs, dtype=np.float64)
    M = y.size
    if M < 4 or lambda_s <= 0.0:
        return CubicSpline(y, u, bc_type="natural", extrapolate=True)

    s_eff = np.maximum(np.where(np.isfinite(se_obs) & (se_obs > 0.0), se_obs, se_floor), se_floor)
    w_inv = s_eff * s_eff  # W^{-1} = diag(s_b^2)

    h = np.diff(y)  # (M-1,)
    # Build Q (M x (M-2)) and R ((M-2) x (M-2)) for natural cubic spline roughness penalty K = Q R^{-1} Q^T
    Q = np.zeros((M, M - 2), dtype=np.float64)
    R = np.zeros((M - 2, M - 2), dtype=np.float64)
    for j in range(M - 2):
        Q[j, j] = 1.0 / h[j]
        Q[j + 1, j] = -1.0 / h[j] - 1.0 / h[j + 1]
        Q[j + 2, j] = 1.0 / h[j + 1]
        R[j, j] = (h[j] + h[j + 1]) / 3.0
        if j + 1 < M - 2:
            R[j, j + 1] = h[j + 1] / 6.0
            R[j + 1, j] = h[j + 1] / 6.0

    # Solve (R + lambda_s * Q^T W^{-1} Q) gamma = Q^T u, then f = u - lambda_s * W^{-1} Q gamma
    qw = w_inv[:, None] * Q
    lhs = R + float(lambda_s) * (Q.T @ qw)
    rhs = Q.T @ u
    gamma = np.linalg.solve(lhs, rhs)
    f_vals = u - float(lambda_s) * (qw @ gamma)
    return CubicSpline(y, f_vals, bc_type="natural", extrapolate=True)


def select_penalized_spline_by_blocked_cv(
    y_supp: NDArray[np.float64],
    tr_ux_supp: NDArray[np.float64],
    se_floor: float = 0.015,
    n_blocks: int = 5,
) -> tuple[float, float, CubicSpline]:
    """Select smoothing parameter lambda_s by chronological blocked K-fold CV across transects (Section 2.7.6).

    Completely independent of boat speed or navigation optimization.
    Returns (best_lambda_s, best_cv_rmse_m_s, fitted_full_spline).
    """
    n_tr, n_b = tr_ux_supp.shape
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        u_full = np.nanmean(tr_ux_supp, axis=0)
        n_c = np.sum(np.isfinite(tr_ux_supp), axis=0)
        se_full = np.nanstd(tr_ux_supp, axis=0, ddof=1) / np.sqrt(np.maximum(1, n_c))

    if n_tr < 6 or n_b < 5:
        return 0.0, 0.0, CubicSpline(y_supp, u_full, bc_type="natural", extrapolate=True)

    k_blocks = min(n_blocks, n_tr // 2)
    block_indices = np.array_split(np.arange(n_tr), k_blocks)

    lambda_grid = np.concatenate([[0.0], np.logspace(-2.5, 2.5, 21)])
    best_lam = 0.0
    best_mse = math.inf

    for lam in lambda_grid:
        sq_errs: list[float] = []
        for val_idx in block_indices:
            train_mask = np.ones(n_tr, dtype=bool)
            train_mask[val_idx] = False
            tr_train = tr_ux_supp[train_mask]
            tr_val = tr_ux_supp[val_idx]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                u_tr = np.nanmean(tr_train, axis=0)
                u_va = np.nanmean(tr_val, axis=0)
                nc_tr = np.sum(np.isfinite(tr_train), axis=0)
                se_tr = np.nanstd(tr_train, axis=0, ddof=1) / np.sqrt(np.maximum(1, nc_tr))

            ok_tr = np.isfinite(u_tr)
            ok_both = ok_tr & np.isfinite(u_va)
            if int(np.sum(ok_tr)) < 5 or int(np.sum(ok_both)) < 3:
                continue

            sp = solve_reinsch_penalized_spline(y_supp[ok_tr], u_tr[ok_tr], se_tr[ok_tr], float(lam), se_floor=se_floor)
            pred = sp(y_supp[ok_both])
            sq_errs.extend(((pred - u_va[ok_both]) ** 2).tolist())

        if sq_errs:
            mse = float(np.mean(sq_errs))
            if mse < best_mse - 1e-12:
                best_mse = mse
                best_lam = float(lam)

    full_spline = solve_reinsch_penalized_spline(y_supp, u_full, se_full, best_lam, se_floor=se_floor)
    return best_lam, math.sqrt(best_mse) if math.isfinite(best_mse) else math.nan, full_spline


def classify_transverse_ratio(r_perp: float) -> str:
    """Provisional descriptive classification of R_perp (Section 2.7.4)."""
    if not math.isfinite(r_perp):
        return "insufficient_data"
    if r_perp < 0.05:
        return "weak_below_0.05"
    if r_perp < 0.10:
        return "modest_0.05_to_0.10"
    if r_perp < 0.20:
        return "potentially_important_0.10_to_0.20"
    return "scrutinize_above_0.20"


def build_tracks_for_representation(
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    config: Phase2Config,
    representation: str = "upper_025_075",
) -> dict[tuple[str, str], list[TransectSampleTrack]]:
    """Construct per-transect sample tracks for either 'upper_025_075' or 'depth_averaged'."""
    main_step = int(config.qc["main_transect_step"])
    za = float(config.vertical["upper_depth_min_m"])
    zb = float(config.vertical["upper_depth_max_m"])
    min_cov = float(config.vertical["min_layer_coverage"])

    grouped: dict[tuple[str, str], list[TransectSampleTrack]] = {}
    for rt in registered_transects:
        tr = rt.transect
        if not (accepted_map.get(tr.transect_id, True) and (not rt.start_edge_inverted)):
            continue

        m_ens = tr.valid_ensemble & (tr.step == main_step) & np.isfinite(rt.y_river_m)
        if representation == "upper_025_075":
            ux, uy, _, ok_l = compute_layer_overlap_velocity(
                tr.cell_top_m,
                tr.cell_bottom_m,
                rt.u_x_cell,
                rt.u_y_cell,
                tr.valid_cell,
                z_a=za,
                z_b=zb,
                min_coverage=min_cov,
            )
            valid = m_ens & ok_l
        elif representation == "depth_averaged":
            ux = rt.u_x_depth_avg
            uy = rt.u_y_depth_avg
            valid = m_ens & np.isfinite(ux) & np.isfinite(uy)
        else:
            raise ValueError(f"Unknown velocity representation '{representation}'.")

        grouped.setdefault((tr.section_id, tr.session_id), []).append(
            TransectSampleTrack(
                transect_id=tr.transect_id,
                section_id=tr.section_id,
                session_id=tr.session_id,
                team_id=tr.team_id,
                instrument_serial=tr.instrument_serial,
                crossing_direction=rt.crossing_direction,
                time_s=tr.time_s,
                y_river_m=rt.y_river_m,
                u_x=ux,
                u_y=uy,
                valid_mask=valid,
            )
        )
    return grouped


def reconstruct_transverse_profiles(
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    bank_geoms: dict[tuple[str, str], SessionBankGeometry],
    config: Phase2Config,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute Task 2.7 across all sections, sessions, bin-width sensitivities, and interpolators."""
    primary_bw = float(config.profiles["transverse_bin_width_m"])
    bin_widths = [float(b) for b in config.profiles.get("sensitivity_bin_widths_m", [0.5, 1.0, 2.0])]
    if primary_bw not in bin_widths:
        bin_widths.insert(0, primary_bw)
    min_tr = int(config.profiles["min_contributing_transects"])
    min_cov = float(config.profiles["min_transect_coverage"])

    tr_bin_frames: list[pd.DataFrame] = []
    mean_prof_frames: list[pd.DataFrame] = []
    recip_rows: list[dict[str, object]] = []
    diag_rows: list[dict[str, object]] = []
    interp_rows: list[dict[str, object]] = []

    for rep in ("upper_025_075", "depth_averaged"):
        grouped_tracks = build_tracks_for_representation(
            registered_transects, accepted_map, config, representation=rep
        )
        bws_to_run = bin_widths if rep == "upper_025_075" else [primary_bw]

        for (sec_id, sess_id), tracks in sorted(grouped_tracks.items()):
            L_riv = bank_geoms[(sec_id, sess_id)].wetted_width_m

            for bw in bws_to_run:
                tb_df, mp_df = bin_and_aggregate_transect_velocities(
                    tracks,
                    wetted_width_m=L_riv,
                    bin_width_m=bw,
                    min_contributing_transects=min_tr,
                    min_transect_coverage=min_cov,
                    representation=rep,
                )
                if abs(bw - primary_bw) <= 1e-9:
                    tr_bin_frames.append(tb_df)
                mean_prof_frames.append(mp_df)

                if abs(bw - primary_bw) > 1e-9:
                    continue

                # Reciprocal direction comparison on primary representation & primary bin width (Section 2.7.3)
                if rep == "upper_025_075":
                    r_tracks = [t for t in tracks if t.crossing_direction == "R_to_L"]
                    l_tracks = [t for t in tracks if t.crossing_direction == "L_to_R"]
                    _, mp_r = (
                        bin_and_aggregate_transect_velocities(
                            r_tracks, L_riv, bw, min_contributing_transects=2, min_transect_coverage=0.3, representation=rep
                        )
                        if r_tracks
                        else (pd.DataFrame(), pd.DataFrame())
                    )
                    _, mp_l = (
                        bin_and_aggregate_transect_velocities(
                            l_tracks, L_riv, bw, min_contributing_transects=2, min_transect_coverage=0.3, representation=rep
                        )
                        if l_tracks
                        else (pd.DataFrame(), pd.DataFrame())
                    )

                    for b_idx in range(len(mp_df)):
                        ux_r = float(mp_r.loc[b_idx, "u_x_mean_m_s"]) if not mp_r.empty else math.nan
                        uy_r = float(mp_r.loc[b_idx, "u_y_mean_m_s"]) if not mp_r.empty else math.nan
                        ntr_r = int(mp_r.loc[b_idx, "n_transects"]) if not mp_r.empty else 0
                        ux_l = float(mp_l.loc[b_idx, "u_x_mean_m_s"]) if not mp_l.empty else math.nan
                        uy_l = float(mp_l.loc[b_idx, "u_y_mean_m_s"]) if not mp_l.empty else math.nan
                        ntr_l = int(mp_l.loc[b_idx, "n_transects"]) if not mp_l.empty else 0

                        recip_rows.append(
                            {
                                "section_id": sec_id,
                                "session_id": sess_id,
                                "bin_idx": b_idx,
                                "y_center_m": float(mp_df.loc[b_idx, "y_center_m"]),
                                "well_supported": bool(mp_df.loc[b_idx, "well_supported"]),
                                "n_transects_R_to_L": ntr_r,
                                "n_transects_L_to_R": ntr_l,
                                "u_x_R_to_L_m_s": ux_r,
                                "u_x_L_to_R_m_s": ux_l,
                                "delta_u_x_direction_m_s": ux_r - ux_l,
                                "u_y_R_to_L_m_s": uy_r,
                                "u_y_L_to_R_m_s": uy_l,
                                "delta_u_y_direction_m_s": uy_r - uy_l,
                            }
                        )

                # Longitudinal-flow approximation diagnostics R_perp and R_{perp,max} (Section 2.7.4)
                supp = mp_df[mp_df["well_supported"]].copy()
                if len(supp) >= 3:
                    y_s = supp["y_center_m"].to_numpy(dtype=np.float64)
                    ux_s = supp["u_x_mean_m_s"].to_numpy(dtype=np.float64)
                    uy_s = supp["u_y_mean_m_s"].to_numpy(dtype=np.float64)
                    norm_ux = math.sqrt(float(np.trapezoid(ux_s ** 2, y_s)))
                    norm_uy = math.sqrt(float(np.trapezoid(uy_s ** 2, y_s)))
                    r_perp = (norm_uy / norm_ux) if norm_ux > 1e-12 else math.nan
                    max_ux = float(np.max(np.abs(ux_s)))
                    max_uy = float(np.max(np.abs(uy_s)))
                    r_perp_max = (max_uy / max_ux) if max_ux > 1e-12 else math.nan
                    rms_med_vs_mean = float(
                        np.sqrt(np.mean((supp["u_x_mean_m_s"] - supp["u_x_mean_of_means_m_s"]) ** 2))
                    )
                    y_i_min, y_i_max = float(y_s[0]), float(y_s[-1])
                else:
                    r_perp = math.nan
                    r_perp_max = math.nan
                    rms_med_vs_mean = math.nan
                    y_i_min, y_i_max = math.nan, math.nan

                # Reciprocal RMS summary on supported bins
                if rep == "upper_025_075":
                    rec_sec = [
                        r for r in recip_rows
                        if r["section_id"] == sec_id and r["session_id"] == sess_id and r["well_supported"]
                    ]
                    dux_vals = [float(r["delta_u_x_direction_m_s"]) for r in rec_sec if math.isfinite(float(r["delta_u_x_direction_m_s"]))]
                    duy_vals = [float(r["delta_u_y_direction_m_s"]) for r in rec_sec if math.isfinite(float(r["delta_u_y_direction_m_s"]))]
                    rms_dux = float(np.sqrt(np.mean(np.square(dux_vals)))) if dux_vals else math.nan
                    rms_duy = float(np.sqrt(np.mean(np.square(duy_vals)))) if duy_vals else math.nan
                    mean_duy = float(np.mean(duy_vals)) if duy_vals else math.nan
                else:
                    rms_dux = math.nan
                    rms_duy = math.nan
                    mean_duy = math.nan

                diag_rows.append(
                    {
                        "section_id": sec_id,
                        "session_id": sess_id,
                        "representation": rep,
                        "bin_width_m": bw,
                        "n_well_supported_bins": len(supp),
                        "supported_y_min_m": y_i_min,
                        "supported_y_max_m": y_i_max,
                        "supported_span_m": (y_i_max - y_i_min) if math.isfinite(y_i_min) else 0.0,
                        "R_perp": r_perp,
                        "R_perp_max": r_perp_max,
                        "transverse_category": classify_transverse_ratio(r_perp),
                        "mean_abs_uy_m_s": float(np.mean(np.abs(supp["u_y_mean_m_s"]))) if len(supp) else math.nan,
                        "rms_median_vs_mean_ux_m_s": rms_med_vs_mean,
                        "reciprocal_rms_delta_ux_m_s": rms_dux,
                        "reciprocal_rms_delta_uy_m_s": rms_duy,
                        "reciprocal_mean_delta_uy_m_s": mean_duy,
                    }
                )

                # Interpolation & penalized smoothing comparison on primary upper-layer profile (Section 2.7.5-2.7.6)
                if rep == "upper_025_075" and len(supp) >= 5:
                    y_s = supp["y_center_m"].to_numpy(dtype=np.float64)
                    ux_s = supp["u_x_mean_m_s"].to_numpy(dtype=np.float64)
                    y_shift = y_s - float(y_s[0])
                    L_meas = float(y_shift[-1])

                    # Build transect x supported_bin matrix for blocked CV
                    supp_bins = supp["bin_idx"].to_numpy(dtype=np.int32)
                    tr_ids = [t.transect_id for t in tracks]
                    tr_mat = np.full((len(tr_ids), supp_bins.size), math.nan)
                    tb_lookup = {
                        (str(r["transect_id"]), int(r["bin_idx"])): float(r["u_x_median_m_s"])
                        for r in tb_df.to_dict("records")
                    }
                    for i_t, tid in enumerate(tr_ids):
                        for j_b, b_id in enumerate(supp_bins):
                            tr_mat[i_t, j_b] = tb_lookup.get((tid, int(b_id)), math.nan)

                    lam_star, cv_rmse, smooth_sp = select_penalized_spline_by_blocked_cv(y_shift, tr_mat)
                    ux_smoothed_knots = np.asarray(smooth_sp(y_shift), dtype=np.float64)

                    flow_pchip = EmpiricalLongitudinalFlow(y_shift, ux_s, interpolation="pchip")
                    flow_linear = EmpiricalLongitudinalFlow(y_shift, ux_s, interpolation="linear")
                    flow_cubic = EmpiricalLongitudinalFlow(y_shift, ux_s, interpolation="cubic")
                    flow_smooth_pchip = EmpiricalLongitudinalFlow(
                        y_shift, ux_smoothed_knots, interpolation="pchip"
                    )

                    y_eval = np.linspace(0.0, L_meas, 1001, dtype=np.float64)
                    u_ref = np.asarray(flow_pchip.velocity(y_eval), dtype=np.float64)

                    for m_name, fl_obj, lam_val, cv_val in (
                        ("pchip_unsmoothed", flow_pchip, 0.0, math.nan),
                        ("piecewise_linear", flow_linear, 0.0, math.nan),
                        ("cubic_spline_unsmoothed", flow_cubic, 0.0, math.nan),
                        ("pchip_penalized_cv_smoothed", flow_smooth_pchip, lam_star, cv_rmse),
                    ):
                        u_ev = np.asarray(fl_obj.velocity(y_eval), dtype=np.float64)
                        rms_vs_pchip = float(np.sqrt(np.mean((u_ev - u_ref) ** 2)))
                        knot_rms = float(np.sqrt(np.mean((np.asarray(fl_obj.velocity(y_shift)) - ux_s) ** 2)))
                        interp_rows.append(
                            {
                                "section_id": sec_id,
                                "session_id": sess_id,
                                "method": m_name,
                                "domain_width_m": L_meas,
                                "mean_velocity_m_s": fl_obj.mean_velocity(),
                                "max_velocity_m_s": fl_obj.max_velocity(),
                                "min_velocity_m_s": fl_obj.min_velocity(),
                                "max_abs_shear_s_inv": fl_obj.max_abs_shear(),
                                "critical_peak_classification": fl_obj.critical_peak_classification().value,
                                "rms_diff_vs_pchip_m_s": rms_vs_pchip,
                                "rms_knot_residual_m_s": knot_rms,
                                "cv_selected_lambda_s": lam_val,
                                "blocked_cv_rmse_m_s": cv_val,
                            }
                        )

    tr_binned_df = pd.concat(tr_bin_frames, ignore_index=True)
    mean_profiles_df = pd.concat(mean_prof_frames, ignore_index=True)
    recip_df = pd.DataFrame(recip_rows)
    long_diag_df = pd.DataFrame(diag_rows)
    interp_comp_df = pd.DataFrame(interp_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_parquet(tr_binned_df, out_dir / "transect_binned_profiles.parquet")
        mean_profiles_df.to_csv(out_dir / "mean_velocity_profiles.csv", index=False)
        recip_df.to_csv(out_dir / "reciprocal_direction_comparison.csv", index=False)
        long_diag_df.to_csv(out_dir / "longitudinal_flow_diagnostics.csv", index=False)
        interp_comp_df.to_csv(out_dir / "interpolation_comparison.csv", index=False)

    return tr_binned_df, mean_profiles_df, recip_df, long_diag_df, interp_comp_df
