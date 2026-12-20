"""Vertical structure of the current: depth-averaged, measured-column, upper-layer, and 2D sections (Task 2.6)."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.optimize import least_squares

from .bathymetry import SessionBankGeometry
from .data_models import (
    Phase2Config,
    RegisteredTransect,
    save_parquet,
    write_netcdf_dataset,
)


def compute_measured_column_average(
    cell_top_m: NDArray[np.float64],
    cell_bottom_m: NDArray[np.float64],
    u_x_cell: NDArray[np.float64],
    u_y_cell: NDArray[np.float64],
    valid_cell: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute discrete measured-layer average u_measured,j = sum(u_kj * dz_kj) / sum(dz_kj) (Section 2.6.2).

    Returns (u_x_measured, u_y_measured, measured_thickness_m) of shape (n_ens,).
    """
    dz = np.maximum(0.0, cell_bottom_m - cell_top_m)
    w = np.where(valid_cell & np.isfinite(u_x_cell) & np.isfinite(u_y_cell), dz, 0.0)
    w_sum = np.sum(w, axis=1)

    ux_num = np.sum(np.where(w > 0.0, w * u_x_cell, 0.0), axis=1)
    uy_num = np.sum(np.where(w > 0.0, w * u_y_cell, 0.0), axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        ux_meas = np.where(w_sum > 0.0, ux_num / w_sum, math.nan)
        uy_meas = np.where(w_sum > 0.0, uy_num / w_sum, math.nan)
    return ux_meas, uy_meas, w_sum


def compute_layer_overlap_velocity(
    cell_top_m: NDArray[np.float64],
    cell_bottom_m: NDArray[np.float64],
    u_x_cell: NDArray[np.float64],
    u_y_cell: NDArray[np.float64],
    valid_cell: NDArray[np.bool_],
    z_a: float,
    z_b: float,
    min_coverage: float = 0.7,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Compute exact overlap-weighted upper-layer velocity on [z_a, z_b] without silent extrapolation (Section 2.6.3).

    For each cell k in ensemble j:
        l_kj = max(0, min(z_kj^+, z_b) - max(z_kj^-, z_a))
        c_j  = (sum_{k in valid} l_kj) / (z_b - z_a)

    Ensembles with coverage c_j < min_coverage receive NaN velocities and valid_layer=False.
    """
    if z_b <= z_a:
        raise ValueError(f"Require z_b > z_a, got [{z_a}, {z_b}].")
    layer_thickness = float(z_b - z_a)

    overlap = np.maximum(
        0.0,
        np.minimum(cell_bottom_m, float(z_b)) - np.maximum(cell_top_m, float(z_a)),
    )
    ok = valid_cell & np.isfinite(u_x_cell) & np.isfinite(u_y_cell)
    w = np.where(ok, overlap, 0.0)
    w_sum = np.sum(w, axis=1)
    coverage = w_sum / layer_thickness

    accepted = (coverage + 1e-12 >= float(min_coverage)) & (w_sum > 0.0)
    ux_num = np.sum(np.where(w > 0.0, w * u_x_cell, 0.0), axis=1)
    uy_num = np.sum(np.where(w > 0.0, w * u_y_cell, 0.0), axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        ux_layer = np.where(accepted, ux_num / w_sum, math.nan)
        uy_layer = np.where(accepted, uy_num / w_sum, math.nan)

    return ux_layer, uy_layer, coverage, accepted


def estimate_ensemble_surface_velocities(
    cell_depth_m: NDArray[np.float64],
    depth_m: NDArray[np.float64],
    u_x_cell: NDArray[np.float64],
    valid_cell: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute optional constant-shallowest and power-law extrapolated surface u_x (Section 2.6.6).

    Model 1 (constant): u_s = u_x(z_{k_min}) at the shallowest valid cell if z_{k_min} <= 0.75 m.
    Model 2 (power law): u_x(z) = u_s * (1 - z / h)^a fitted by nonlinear least squares when >= 4
    valid cells exist across the water column (falling back to fixed exponent a = 1/6 for 2-3 cells).
    """
    n_ens = depth_m.size
    u_const = np.full(n_ens, math.nan, dtype=np.float64)
    u_power = np.full(n_ens, math.nan, dtype=np.float64)

    for j in range(n_ens):
        h_j = float(depth_m[j])
        if not math.isfinite(h_j) or h_j <= 0.2:
            continue
        ok = valid_cell[j] & np.isfinite(u_x_cell[j]) & (cell_depth_m[j] < h_j)
        idx = np.where(ok)[0]
        if idx.size == 0:
            continue

        z_v = cell_depth_m[j, idx]
        u_v = u_x_cell[j, idx]
        k0 = int(np.argmin(z_v))
        if float(z_v[k0]) <= 0.75:
            u_const[j] = float(u_v[k0])

        xi = np.clip(1.0 - z_v / h_j, 1e-3, 1.0)
        if idx.size >= 4 and float(np.mean(u_v)) > 0.05:
            u0_guess = max(0.05, float(u_v[k0]))

            def _res(params: NDArray[np.float64]) -> NDArray[np.float64]:
                return params[0] * (xi ** params[1]) - u_v

            fit = least_squares(
                _res,
                x0=np.array([u0_guess, 1.0 / 6.0], dtype=np.float64),
                bounds=([-1.0, 0.0], [5.0, 0.65]),
                max_nfev=40,
            )
            if fit.success:
                u_power[j] = float(fit.x[0])
        elif idx.size >= 2:
            basis = xi ** (1.0 / 6.0)
            denom = float(np.dot(basis, basis))
            if denom > 1e-12:
                u_power[j] = float(np.dot(basis, u_v) / denom)

    return u_const, u_power


def analyze_vertical_structure(
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    bank_geoms: dict[tuple[str, str], SessionBankGeometry],
    config: Phase2Config,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, NDArray[np.float64]]]:
    """Execute Task 2.6: layer coverage analysis, ensemble velocities, representation comparison, and 2D vertical grids."""
    main_step = int(config.qc["main_transect_step"])
    z_a_main = float(config.vertical["upper_depth_min_m"])
    z_b_main = float(config.vertical["upper_depth_max_m"])
    cov_main = float(config.vertical["min_layer_coverage"])
    cov_thresholds = [float(c) for c in config.vertical.get("sensitivity_coverages", [0.5, 0.7, 0.9])]
    cand_intervals = [
        (float(iv[0]), float(iv[1]))
        for iv in config.vertical["candidate_intervals_m"]
    ]
    bw = float(config.profiles["transverse_bin_width_m"])
    dz_grid = float(config.profiles["vertical_grid_spacing_m"])
    min_tr_req = int(config.profiles["min_contributing_transects"])

    # 1. Compute ensemble-level velocities across all transects and candidate intervals
    ens_frames: list[pd.DataFrame] = []
    cov_stat_rows: list[dict[str, object]] = []

    # Cache principal upper-layer and measured-column arrays per transect_id for fast downstream reuse
    ens_cache: dict[str, dict[str, NDArray[np.float64]]] = {}

    grouped_acc: dict[tuple[str, str], list[RegisteredTransect]] = {}
    for rt in registered_transects:
        tr = rt.transect
        is_acc = bool(accepted_map.get(tr.transect_id, True)) and (not rt.start_edge_inverted)
        if is_acc:
            grouped_acc.setdefault((tr.section_id, tr.session_id), []).append(rt)

        ux_meas, uy_meas, h_meas = compute_measured_column_average(
            tr.cell_top_m, tr.cell_bottom_m, rt.u_x_cell, rt.u_y_cell, tr.valid_cell
        )
        ux_up, uy_up, cov_up, ok_up = compute_layer_overlap_velocity(
            tr.cell_top_m,
            tr.cell_bottom_m,
            rt.u_x_cell,
            rt.u_y_cell,
            tr.valid_cell,
            z_a=z_a_main,
            z_b=z_b_main,
            min_coverage=cov_main,
        )
        ux_s_const, ux_s_pow = estimate_ensemble_surface_velocities(
            tr.cell_depth_m, tr.depth_m, rt.u_x_cell, tr.valid_cell
        )

        # Shallowest valid cell top depth per ensemble
        with np.errstate(all="ignore"):
            top_valid = np.where(tr.valid_cell, tr.cell_top_m, np.inf)
            z_min_valid = np.min(top_valid, axis=1)
            z_min_valid = np.where(np.isfinite(z_min_valid), z_min_valid, math.nan)
            bot_valid = np.where(tr.valid_cell, tr.cell_bottom_m, -np.inf)
            z_max_valid = np.max(bot_valid, axis=1)
            z_max_valid = np.where(np.isfinite(z_max_valid), z_max_valid, math.nan)

        ens_cache[tr.transect_id] = {
            "ux_upper": ux_up,
            "uy_upper": uy_up,
            "cov_upper": cov_up,
            "ux_measured": ux_meas,
            "uy_measured": uy_meas,
            "ux_surf_const": ux_s_const,
            "ux_surf_power": ux_s_pow,
        }

        ens_frames.append(
            pd.DataFrame(
                {
                    "transect_id": tr.transect_id,
                    "session_id": tr.session_id,
                    "section_id": tr.section_id,
                    "transect_accepted": is_acc,
                    "ensemble_idx": np.arange(tr.n_ensembles, dtype=np.int32),
                    "step": tr.step,
                    "valid_main_ensemble": tr.valid_ensemble,
                    "y_river_m": rt.y_river_m,
                    "x_local_m": rt.x_local_m,
                    "depth_m": tr.depth_m,
                    "z_min_valid_m": z_min_valid,
                    "z_max_valid_m": z_max_valid,
                    "measured_column_thickness_m": h_meas,
                    "upper_layer_coverage": cov_up,
                    "upper_layer_accepted": ok_up,
                    "u_x_upper_m_s": ux_up,
                    "u_y_upper_m_s": uy_up,
                    "u_x_depth_avg_m_s": rt.u_x_depth_avg,
                    "u_y_depth_avg_m_s": rt.u_y_depth_avg,
                    "u_x_measured_col_m_s": ux_meas,
                    "u_y_measured_col_m_s": uy_meas,
                    "u_x_surface_const_m_s": ux_s_const,
                    "u_x_surface_power_m_s": ux_s_pow,
                }
            )
        )

    ens_df = pd.concat(ens_frames, ignore_index=True)

    # 2. Layer coverage statistics across all 5 candidate intervals & 3 coverage thresholds (Section 2.6.3-2.6.4)
    for (sec_id, sess_id), acc_list in sorted(grouped_acc.items()):
        bgeom = bank_geoms[(sec_id, sess_id)]
        L_riv = bgeom.wetted_width_m
        n_bins_sess = max(2, int(math.ceil(L_riv / bw)))
        edges_sess = np.linspace(0.0, L_riv, n_bins_sess + 1, dtype=np.float64)
        n_sess = len(acc_list)

        for za, zb in cand_intervals:
            label = f"{za:.2f}_{zb:.2f}m"
            for c_thr in cov_thresholds:
                n_ens_valid_total = 0
                n_ens_layer_ok = 0
                bin_tr_counts = np.zeros(n_bins_sess, dtype=np.int32)
                ux_tr_means: list[float] = []

                for rt in acc_list:
                    tr = rt.transect
                    m_ens = tr.valid_ensemble & (tr.step == main_step)
                    n_m = int(np.sum(m_ens))
                    if n_m == 0:
                        continue
                    ux_l, _, _, ok_l = compute_layer_overlap_velocity(
                        tr.cell_top_m[m_ens],
                        tr.cell_bottom_m[m_ens],
                        rt.u_x_cell[m_ens],
                        rt.u_y_cell[m_ens],
                        tr.valid_cell[m_ens],
                        z_a=za,
                        z_b=zb,
                        min_coverage=c_thr,
                    )
                    n_ens_valid_total += n_m
                    n_ens_layer_ok += int(np.sum(ok_l))
                    if np.any(ok_l):
                        ux_tr_means.append(float(np.nanmean(ux_l[ok_l])))
                        y_ok = rt.y_river_m[m_ens][ok_l]
                        b_idx = np.searchsorted(edges_sess, y_ok, side="right") - 1
                        valid_bins = np.unique(b_idx[(b_idx >= 0) & (b_idx < n_bins_sess)])
                        bin_tr_counts[valid_bins] += 1

                well_supp_bins = int(
                    np.sum(
                        (bin_tr_counts >= min(min_tr_req, n_sess))
                        & ((bin_tr_counts / max(1, n_sess)) >= 0.5)
                    )
                )
                cov_stat_rows.append(
                    {
                        "section_id": sec_id,
                        "session_id": sess_id,
                        "interval_label": label,
                        "z_min_m": za,
                        "z_max_m": zb,
                        "min_coverage_threshold": c_thr,
                        "n_accepted_transects": n_sess,
                        "n_valid_main_ensembles": n_ens_valid_total,
                        "n_ensembles_meeting_coverage": n_ens_layer_ok,
                        "ensemble_acceptance_fraction": n_ens_layer_ok / max(1, n_ens_valid_total),
                        "n_well_supported_1m_bins": well_supp_bins,
                        "well_supported_span_m": well_supp_bins * bw,
                        "wetted_width_m": L_riv,
                        "mean_transect_ux_m_s": float(np.mean(ux_tr_means)) if ux_tr_means else math.nan,
                    }
                )

    cov_stats_df = pd.DataFrame(cov_stat_rows)

    # 3. Compare horizontal representations (upper vs depth-avg vs measured-col vs surface) + 2D vertical grids
    max_L = max((bg.wetted_width_m for bg in bank_geoms.values()), default=85.0)
    n_y_nc = max(2, int(math.ceil(max_L / bw)))
    y_edges_nc = np.linspace(0.0, n_y_nc * bw, n_y_nc + 1, dtype=np.float64)
    y_centers_nc = 0.5 * (y_edges_nc[:-1] + y_edges_nc[1:])

    max_h = float(np.nanmax(ens_df["depth_m"].to_numpy(dtype=np.float64)))
    max_z = max(5.5, math.ceil((max_h + 0.2) / dz_grid) * dz_grid)
    n_z_nc = int(round(max_z / dz_grid))
    z_edges_nc = np.linspace(0.0, n_z_nc * dz_grid, n_z_nc + 1, dtype=np.float64)
    z_centers_nc = 0.5 * (z_edges_nc[:-1] + z_edges_nc[1:])

    n_zeta_nc = 20
    zeta_edges_nc = np.linspace(0.0, 1.0, n_zeta_nc + 1, dtype=np.float64)
    zeta_centers_nc = 0.5 * (zeta_edges_nc[:-1] + zeta_edges_nc[1:])

    groups_sorted = sorted(grouped_acc.keys())
    n_groups = len(groups_sorted)

    ux_yz_all = np.full((n_groups, n_y_nc, n_z_nc), math.nan, dtype=np.float64)
    uy_yz_all = np.full((n_groups, n_y_nc, n_z_nc), math.nan, dtype=np.float64)
    ntr_yz_all = np.zeros((n_groups, n_y_nc, n_z_nc), dtype=np.int32)

    ux_yzeta_all = np.full((n_groups, n_y_nc, n_zeta_nc), math.nan, dtype=np.float64)
    uy_yzeta_all = np.full((n_groups, n_y_nc, n_zeta_nc), math.nan, dtype=np.float64)
    ntr_yzeta_all = np.zeros((n_groups, n_y_nc, n_zeta_nc), dtype=np.int32)
    h_mean_nc = np.full((n_groups, n_y_nc), math.nan, dtype=np.float64)
    wetted_w_nc = np.zeros(n_groups, dtype=np.float64)

    rep_comp_rows: list[dict[str, object]] = []

    for g_idx, (sec_id, sess_id) in enumerate(groups_sorted):
        acc_list = grouped_acc[(sec_id, sess_id)]
        bgeom = bank_geoms[(sec_id, sess_id)]
        L_riv = bgeom.wetted_width_m
        wetted_w_nc[g_idx] = L_riv
        n_sess = len(acc_list)
        min_tr_cell = min(max(3, min_tr_req), n_sess)

        # Per-transect 1D representations & 2D vertical sections
        n_bins_sess = max(2, int(math.ceil(L_riv / bw)))
        edges_sess = np.linspace(0.0, L_riv, n_bins_sess + 1, dtype=np.float64)
        centers_sess = 0.5 * (edges_sess[:-1] + edges_sess[1:])

        mat_ux_up = np.full((n_sess, n_bins_sess), math.nan)
        mat_uy_up = np.full((n_sess, n_bins_sess), math.nan)
        mat_ux_da = np.full((n_sess, n_bins_sess), math.nan)
        mat_uy_da = np.full((n_sess, n_bins_sess), math.nan)
        mat_ux_mc = np.full((n_sess, n_bins_sess), math.nan)
        mat_ux_sc = np.full((n_sess, n_bins_sess), math.nan)
        mat_ux_sp = np.full((n_sess, n_bins_sess), math.nan)

        tr_ux_yz = np.full((n_sess, n_y_nc, n_z_nc), math.nan)
        tr_uy_yz = np.full((n_sess, n_y_nc, n_z_nc), math.nan)
        tr_ux_yzeta = np.full((n_sess, n_y_nc, n_zeta_nc), math.nan)
        tr_uy_yzeta = np.full((n_sess, n_y_nc, n_zeta_nc), math.nan)
        tr_h_y = np.full((n_sess, n_y_nc), math.nan)

        for i, rt in enumerate(acc_list):
            tr = rt.transect
            m_ok = tr.valid_ensemble & (tr.step == main_step) & np.isfinite(rt.y_river_m)
            if not np.any(m_ok):
                continue
            c_arrs = ens_cache[tr.transect_id]
            y_m = rt.y_river_m[m_ok]

            # 1D representation comparison on session grid [0, L_riv]
            b_sess = np.searchsorted(edges_sess, y_m, side="right") - 1
            for b in range(n_bins_sess):
                in_b = b_sess == b
                if not np.any(in_b):
                    continue
                for src, dst in (
                    (c_arrs["ux_upper"][m_ok][in_b], mat_ux_up),
                    (c_arrs["uy_upper"][m_ok][in_b], mat_uy_up),
                    (rt.u_x_depth_avg[m_ok][in_b], mat_ux_da),
                    (rt.u_y_depth_avg[m_ok][in_b], mat_uy_da),
                    (c_arrs["ux_measured"][m_ok][in_b], mat_ux_mc),
                    (c_arrs["ux_surf_const"][m_ok][in_b], mat_ux_sc),
                    (c_arrs["ux_surf_power"][m_ok][in_b], mat_ux_sp),
                ):
                    fin = src[np.isfinite(src)]
                    if fin.size > 0:
                        dst[i, b] = float(np.median(fin))

            # 2D (y, z) and (y, zeta) overlap-weighted mapping on NetCDF grid (leaving unmeasured blank!)
            b_nc = np.searchsorted(y_edges_nc, y_m, side="right") - 1
            ct_m = tr.cell_top_m[m_ok]
            cb_m = tr.cell_bottom_m[m_ok]
            vc_m = tr.valid_cell[m_ok]
            ux_c_m = rt.u_x_cell[m_ok]
            uy_c_m = rt.u_y_cell[m_ok]
            h_m = tr.depth_m[m_ok]

            for b in np.unique(b_nc[(b_nc >= 0) & (b_nc < n_y_nc)]):
                in_b = b_nc == b
                tr_h_y[i, b] = float(np.nanmedian(h_m[in_b]))

                ct_sub = ct_m[in_b]          # (m_b, n_cells)
                cb_sub = cb_m[in_b]
                vc_sub = vc_m[in_b]
                ux_sub = ux_c_m[in_b]
                uy_sub = uy_c_m[in_b]
                h_sub = h_m[in_b][:, None]

                # Overlap with physical z bins: (m_b, n_cells, n_z_nc)
                ov_z = np.maximum(
                    0.0,
                    np.minimum(cb_sub[:, :, None], z_edges_nc[None, None, 1:])
                    - np.maximum(ct_sub[:, :, None], z_edges_nc[None, None, :-1]),
                )
                w_z = np.where(vc_sub[:, :, None] & (ov_z >= 0.02 * dz_grid), ov_z, 0.0)
                w_z_sum = np.sum(w_z, axis=(0, 1))
                ok_z = w_z_sum > 0.0
                if np.any(ok_z):
                    ux_num = np.sum(w_z * np.where(vc_sub, ux_sub, 0.0)[:, :, None], axis=(0, 1))
                    uy_num = np.sum(w_z * np.where(vc_sub, uy_sub, 0.0)[:, :, None], axis=(0, 1))
                    tr_ux_yz[i, b, ok_z] = ux_num[ok_z] / w_z_sum[ok_z]
                    tr_uy_yz[i, b, ok_z] = uy_num[ok_z] / w_z_sum[ok_z]

                # Overlap with relative depth zeta = z / h bins: (m_b, n_cells, n_zeta_nc)
                zeta_top = ct_sub / np.maximum(h_sub, 0.1)
                zeta_bot = cb_sub / np.maximum(h_sub, 0.1)
                ov_zeta = np.maximum(
                    0.0,
                    np.minimum(zeta_bot[:, :, None], zeta_edges_nc[None, None, 1:])
                    - np.maximum(zeta_top[:, :, None], zeta_edges_nc[None, None, :-1]),
                )
                w_ze = np.where(vc_sub[:, :, None] & (ov_zeta >= 0.005), ov_zeta, 0.0)
                w_ze_sum = np.sum(w_ze, axis=(0, 1))
                ok_ze = w_ze_sum > 0.0
                if np.any(ok_ze):
                    ux_num_ze = np.sum(w_ze * np.where(vc_sub, ux_sub, 0.0)[:, :, None], axis=(0, 1))
                    uy_num_ze = np.sum(w_ze * np.where(vc_sub, uy_sub, 0.0)[:, :, None], axis=(0, 1))
                    tr_ux_yzeta[i, b, ok_ze] = ux_num_ze[ok_ze] / w_ze_sum[ok_ze]
                    tr_uy_yzeta[i, b, ok_ze] = uy_num_ze[ok_ze] / w_ze_sum[ok_ze]

        # Equal-transect-weighted 2D means, leaving cells with < min_tr_cell blank (NaN)
        ntr_yz = np.sum(np.isfinite(tr_ux_yz), axis=0)
        ntr_yzeta = np.sum(np.isfinite(tr_ux_yzeta), axis=0)
        ntr_yz_all[g_idx] = ntr_yz
        ntr_yzeta_all[g_idx] = ntr_yzeta

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m_ux_yz = np.nanmean(tr_ux_yz, axis=0)
            m_uy_yz = np.nanmean(tr_uy_yz, axis=0)
            m_ux_yze = np.nanmean(tr_ux_yzeta, axis=0)
            m_uy_yze = np.nanmean(tr_uy_yzeta, axis=0)
            h_mean_g = np.nanmean(tr_h_y, axis=0)

        supp_yz = ntr_yz >= min_tr_cell
        supp_yze = ntr_yzeta >= min_tr_cell
        ux_yz_all[g_idx] = np.where(supp_yz, m_ux_yz, math.nan)
        uy_yz_all[g_idx] = np.where(supp_yz, m_uy_yz, math.nan)
        ux_yzeta_all[g_idx] = np.where(supp_yze, m_ux_yze, math.nan)
        uy_yzeta_all[g_idx] = np.where(supp_yze, m_uy_yze, math.nan)
        h_mean_nc[g_idx] = np.where(np.sum(np.isfinite(tr_h_y), axis=0) >= min_tr_cell, h_mean_g, math.nan)

        # Export 1D representation comparison rows
        n_tr_up = np.sum(np.isfinite(mat_ux_up), axis=0)
        n_tr_da = np.sum(np.isfinite(mat_ux_da), axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_ux_up = np.nanmean(mat_ux_up, axis=0)
            mean_uy_up = np.nanmean(mat_uy_up, axis=0)
            mean_ux_da = np.nanmean(mat_ux_da, axis=0)
            mean_uy_da = np.nanmean(mat_uy_da, axis=0)
            mean_ux_mc = np.nanmean(mat_ux_mc, axis=0)
            mean_ux_sc = np.nanmean(mat_ux_sc, axis=0)
            mean_ux_sp = np.nanmean(mat_ux_sp, axis=0)

        for b in range(n_bins_sess):
            well_s = (n_tr_up[b] >= min(min_tr_req, n_sess)) and ((n_tr_up[b] / max(1, n_sess)) >= 0.5)
            rep_comp_rows.append(
                {
                    "section_id": sec_id,
                    "session_id": sess_id,
                    "bin_idx": b,
                    "y_center_m": float(centers_sess[b]),
                    "Y_normalized": float(centers_sess[b] / L_riv),
                    "n_transects_upper": int(n_tr_up[b]),
                    "n_transects_depth_avg": int(n_tr_da[b]),
                    "well_supported_upper": bool(well_s),
                    "u_x_upper_m_s": float(mean_ux_up[b]),
                    "u_y_upper_m_s": float(mean_uy_up[b]),
                    "u_x_depth_averaged_m_s": float(mean_ux_da[b]),
                    "u_y_depth_averaged_m_s": float(mean_uy_da[b]),
                    "u_x_measured_column_m_s": float(mean_ux_mc[b]),
                    "u_x_surface_const_m_s": float(mean_ux_sc[b]),
                    "u_x_surface_power_m_s": float(mean_ux_sp[b]),
                    "upper_minus_depth_avg_ux_m_s": float(mean_ux_up[b] - mean_ux_da[b]),
                    "upper_to_depth_avg_ratio": (
                        float(mean_ux_up[b] / mean_ux_da[b])
                        if (math.isfinite(mean_ux_da[b]) and abs(mean_ux_da[b]) > 0.05)
                        else math.nan
                    ),
                }
            )

    rep_comp_df = pd.DataFrame(rep_comp_rows)

    nc_arrays: dict[str, NDArray[np.float64]] = {
        "y_centers_m": y_centers_nc,
        "z_centers_m": z_centers_nc,
        "zeta_centers": zeta_centers_nc,
        "u_x_yz": ux_yz_all,
        "u_y_yz": uy_yz_all,
        "n_transects_yz": ntr_yz_all,
        "u_x_yzeta": ux_yzeta_all,
        "u_y_yzeta": uy_yzeta_all,
        "h_mean_m": h_mean_nc,
        "group_labels": np.array([f"{sec}_{sess}" for sec, sess in groups_sorted]),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cov_stats_df.to_csv(out_dir / "layer_coverage_statistics.csv", index=False)
        rep_comp_df.to_csv(out_dir / "upper_vs_depth_averaged_profiles.csv", index=False)
        save_parquet(ens_df, out_dir / "ensemble_layer_velocities.parquet")

        write_netcdf_dataset(
            out_dir / "vertical_velocity_fields.nc",
            dimensions={
                "group": n_groups,
                "y": n_y_nc,
                "z": n_z_nc,
                "zeta": n_zeta_nc,
            },
            variables={
                "group_id": (("group",), nc_arrays["group_labels"], {"description": "Section_Session identifier"}),
                "wetted_width_m": (("group",), wetted_w_nc, {"units": "m"}),
                "y_m": (("y",), y_centers_nc, {"units": "m", "description": "Distance from Right Bank"}),
                "z_m": (("z",), z_centers_nc, {"units": "m", "description": "Depth positively downward from surface"}),
                "zeta": (("zeta",), zeta_centers_nc, {"units": "1", "description": "Normalized depth z / h(y)"}),
                "mean_depth_m": (("group", "y"), h_mean_nc, {"units": "m"}),
                "u_x_yz": (("group", "y", "z"), ux_yz_all, {"units": "m/s", "description": "Equal-transect-weighted downstream velocity (NaN where unsupported)"}),
                "u_y_yz": (("group", "y", "z"), uy_yz_all, {"units": "m/s", "description": "Equal-transect-weighted transverse velocity (NaN where unsupported)"}),
                "n_transects_yz": (("group", "y", "z"), ntr_yz_all, {"units": "1"}),
                "u_x_yzeta": (("group", "y", "zeta"), ux_yzeta_all, {"units": "m/s"}),
                "u_y_yzeta": (("group", "y", "zeta"), uy_yzeta_all, {"units": "m/s"}),
                "n_transects_yzeta": (("group", "y", "zeta"), ntr_yzeta_all, {"units": "1"}),
            },
            global_attrs={
                "title": "Pyrimont Rhone ADCP Vertical Velocity Sections (Phase 2 Task 2.6)",
                "upper_layer_interval_m": f"[{z_a_main}, {z_b_main}]",
                "note": "Unsupported cells near water surface, riverbed, and banks are left as NaN without interpolation.",
            },
        )

    return cov_stats_df, ens_df, rep_comp_df, nc_arrays

