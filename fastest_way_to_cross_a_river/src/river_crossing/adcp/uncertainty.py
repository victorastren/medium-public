"""Between-transect variability, whole-transect bootstrap confidence intervals, and spatial covariance (Task 2.8)."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .bathymetry import SessionBankGeometry
from .data_models import Phase2Config, write_netcdf_dataset


def bootstrap_transect_profiles(
    tr_ux_mat: NDArray[np.float64],
    tr_uy_mat: NDArray[np.float64] | None = None,
    *,
    n_replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    block_size: int = 1,
) -> dict[str, NDArray[np.float64]]:
    """Run reproducible nonparametric bootstrap over complete transects (or blocks) (Section 2.8.3).

    Parameters
    ----------
    tr_ux_mat : (n_transects, n_bins) array of within-transect bin velocities (NaN where unmeasured).
    tr_uy_mat : optional (n_transects, n_bins) array of transverse velocities.
    block_size : 1 for whole-transect resampling; 2 for paired reciprocal-block resampling.
    """
    ux = np.asarray(tr_ux_mat, dtype=np.float64)
    if ux.ndim != 2:
        raise ValueError("tr_ux_mat must be a 2D array of shape (n_transects, n_bins).")
    n_tr, n_bins = ux.shape
    uy = np.zeros_like(ux) if tr_uy_mat is None else np.asarray(tr_uy_mat, dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    boot_ux = np.full((n_replicates, n_bins), math.nan, dtype=np.float64)
    boot_uy = np.full((n_replicates, n_bins), math.nan, dtype=np.float64)

    if block_size <= 1 or n_tr <= block_size:
        sample_idx = rng.integers(0, n_tr, size=(n_replicates, n_tr))
    else:
        n_blocks = max(1, math.ceil(n_tr / block_size))
        blocks = [np.arange(k * block_size, min(n_tr, (k + 1) * block_size)) for k in range(n_blocks)]
        sample_idx = np.empty((n_replicates, n_tr), dtype=np.int64)
        for r in range(n_replicates):
            chosen = rng.integers(0, len(blocks), size=n_blocks)
            cat = np.concatenate([blocks[c] for c in chosen])
            while cat.size < n_tr:
                cat = np.concatenate([cat, blocks[int(rng.integers(0, len(blocks)))]])
            sample_idx[r] = cat[:n_tr]

    # Vectorized or fast loop over replicates preserving NaN handling cleanly
    ux_valid = np.isfinite(ux)
    uy_valid = np.isfinite(uy)
    ux_zero = np.where(ux_valid, ux, 0.0)
    uy_zero = np.where(uy_valid, uy, 0.0)

    for r in range(n_replicates):
        idx_r = sample_idx[r]
        cnt_x = np.sum(ux_valid[idx_r], axis=0)
        sum_x = np.sum(ux_zero[idx_r], axis=0)
        ok_x = cnt_x > 0
        boot_ux[r, ok_x] = sum_x[ok_x] / cnt_x[ok_x]

        cnt_y = np.sum(uy_valid[idx_r], axis=0)
        sum_y = np.sum(uy_zero[idx_r], axis=0)
        ok_y = cnt_y > 0
        boot_uy[r, ok_y] = sum_y[ok_y] / cnt_y[ok_y]

    alpha = 0.5 * (1.0 - float(confidence_level))
    q_lo = 100.0 * alpha
    q_hi = 100.0 * (1.0 - alpha)

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ci_ux_low = np.nanpercentile(boot_ux, q_lo, axis=0)
        ci_ux_high = np.nanpercentile(boot_ux, q_hi, axis=0)
        boot_ux_se = np.nanstd(boot_ux, axis=0, ddof=1)
        ci_uy_low = np.nanpercentile(boot_uy, q_lo, axis=0)
        ci_uy_high = np.nanpercentile(boot_uy, q_hi, axis=0)
        boot_uy_se = np.nanstd(boot_uy, axis=0, ddof=1)

    return {
        "boot_ux": boot_ux,
        "boot_uy": boot_uy,
        "ci_ux_low": ci_ux_low,
        "ci_ux_high": ci_ux_high,
        "boot_ux_se": boot_ux_se,
        "ci_uy_low": ci_uy_low,
        "ci_uy_high": ci_uy_high,
        "boot_uy_se": boot_uy_se,
    }


def compute_pairwise_covariance(
    tr_ux_mat: NDArray[np.float64],
    well_supported_mask: NDArray[np.bool_],
    min_pairs: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Estimate spatial covariance C_{bc} and correlation R_{bc} across supported bins (Section 2.8.4)."""
    n_tr, n_bins = tr_ux_mat.shape
    cov_mat = np.full((n_bins, n_bins), math.nan, dtype=np.float64)
    corr_mat = np.full((n_bins, n_bins), math.nan, dtype=np.float64)

    supp_idx = np.where(well_supported_mask)[0]
    eff_min_pairs = min(min_pairs, max(2, n_tr))

    for idx_a in range(supp_idx.size):
        b = int(supp_idx[idx_a])
        xb = tr_ux_mat[:, b]
        for idx_c in range(idx_a, supp_idx.size):
            c = int(supp_idx[idx_c])
            xc = tr_ux_mat[:, c]
            both = np.isfinite(xb) & np.isfinite(xc)
            m = int(np.sum(both))
            if m < eff_min_pairs:
                continue
            db = xb[both] - float(np.mean(xb[both]))
            dc = xc[both] - float(np.mean(xc[both]))
            cov_bc = float(np.dot(db, dc) / (m - 1))
            cov_mat[b, c] = cov_bc
            cov_mat[c, b] = cov_bc

    diag = np.diag(cov_mat)
    for idx_a in range(supp_idx.size):
        b = int(supp_idx[idx_a])
        for idx_c in range(supp_idx.size):
            c = int(supp_idx[idx_c])
            if math.isfinite(cov_mat[b, c]) and diag[b] > 1e-15 and diag[c] > 1e-15:
                corr_mat[b, c] = float(np.clip(cov_mat[b, c] / math.sqrt(diag[b] * diag[c]), -1.0, 1.0))
            elif b == c and math.isfinite(cov_mat[b, b]):
                corr_mat[b, b] = 1.0

    return cov_mat, corr_mat


def sort_transect_ids_chronologically(
    tb_group: pd.DataFrame,
    transect_start_times: dict[str, float] | None = None,
) -> tuple[list[str], bool]:
    """Return unique transect IDs ordered by measurement start timestamp (Section 7.2).

    Avoids lexicographical ordering bugs on sequential filenames (e.g. `_1, _10, _2`)
    when forming consecutive chronological blocks for block bootstrap resampling.
    """
    unique_ids = [str(tid) for tid in tb_group["transect_id"].unique().tolist()]
    if transect_start_times is not None:
        if all(tid in transect_start_times and math.isfinite(transect_start_times[tid]) for tid in unique_ids):
            ordered = sorted(unique_ids, key=lambda tid: (float(transect_start_times[tid]), tid))
            return ordered, True

    if "start_time_s" in tb_group.columns:
        t_map = (
            tb_group.groupby("transect_id")["start_time_s"]
            .min()
            .to_dict()
        )
        if all(tid in t_map and math.isfinite(float(t_map[tid])) for tid in unique_ids):
            ordered = sorted(unique_ids, key=lambda tid: (float(t_map[tid]), tid))
            return ordered, True

    return sorted(unique_ids), False


def quantify_profile_uncertainty(
    tr_binned_df: pd.DataFrame,
    mean_profiles_df: pd.DataFrame,
    bank_geoms: dict[tuple[str, str], SessionBankGeometry],
    config: Phase2Config,
    out_dir: Path | None = None,
    transect_start_times: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Task 2.8 across all (section, session) combinations and export uncertainty deliverables."""
    primary_bw = float(config.profiles["transverse_bin_width_m"])
    n_rep = int(config.uncertainty["bootstrap_replicates"])
    conf_lvl = float(config.uncertainty["confidence_level"])
    base_seed = int(config.seed)

    mp_primary = mean_profiles_df[
        (mean_profiles_df["representation"] == "upper_025_075")
        & (np.isclose(mean_profiles_df["bin_width_m"], primary_bw))
    ].copy()
    tb_primary = tr_binned_df[
        (tr_binned_df["representation"] == "upper_025_075")
        & (np.isclose(tr_binned_df["bin_width_m"], primary_bw))
    ].copy()

    groups_sorted = sorted(bank_geoms.keys())
    n_groups = len(groups_sorted)
    max_bins = int(mp_primary.groupby(["section_id", "session_id"]).size().max())

    boot_ux_nc = np.full((n_groups, n_rep, max_bins), math.nan, dtype=np.float64)
    boot_uy_nc = np.full((n_groups, n_rep, max_bins), math.nan, dtype=np.float64)
    y_grid_nc = np.full((n_groups, max_bins), math.nan, dtype=np.float64)
    supp_nc = np.zeros((n_groups, max_bins), dtype=np.bool_)

    cov_nc = np.full((n_groups, max_bins, max_bins), math.nan, dtype=np.float64)
    corr_nc = np.full((n_groups, max_bins, max_bins), math.nan, dtype=np.float64)

    stat_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    alpha = 0.5 * (1.0 - conf_lvl)
    q_lo_pct = 100.0 * alpha
    q_hi_pct = 100.0 * (1.0 - alpha)

    for g_idx, (sec_id, sess_id) in enumerate(groups_sorted):
        mp_g = (
            mp_primary[(mp_primary["section_id"] == sec_id) & (mp_primary["session_id"] == sess_id)]
            .sort_values("bin_idx")
            .reset_index(drop=True)
        )
        tb_g = tb_primary[(tb_primary["section_id"] == sec_id) & (tb_primary["session_id"] == sess_id)]
        if mp_g.empty:
            continue

        n_bins_g = len(mp_g)
        tr_ids, is_chrono = sort_transect_ids_chronologically(tb_g, transect_start_times=transect_start_times)
        n_tr = len(tr_ids)
        tr_idx_map = {tid: idx for idx, tid in enumerate(tr_ids)}

        ux_mat = np.full((n_tr, n_bins_g), math.nan, dtype=np.float64)
        uy_mat = np.full((n_tr, n_bins_g), math.nan, dtype=np.float64)
        for row in tb_g.to_dict("records"):
            i = tr_idx_map[str(row["transect_id"])]
            b = int(row["bin_idx"])
            if 0 <= b < n_bins_g:
                ux_mat[i, b] = float(row["u_x_median_m_s"])
                uy_mat[i, b] = float(row["u_y_median_m_s"])

        # Deterministic per-group seed derived from config.seed:
        # Compare individual transects (block=1), chronological pairs (block=2), and 4-transect sets (block=4).
        # Guard block=4 when n_tr < 8 (< 2 full blocks of 4) so degenerate resamples are not misinterpreted.
        low_sample_thr = int(config.section_8_4.get("low_sample_transect_threshold", 10))
        low_sample_stage = bool(n_tr < low_sample_thr)
        block4_valid = bool(n_tr >= 8)

        group_seed = base_seed + 101 * (g_idx + 1)
        boot_ind = bootstrap_transect_profiles(
            ux_mat, uy_mat, n_replicates=n_rep, confidence_level=conf_lvl, seed=group_seed, block_size=1
        )
        boot_blk2 = bootstrap_transect_profiles(
            ux_mat, uy_mat, n_replicates=n_rep, confidence_level=conf_lvl, seed=group_seed + 7, block_size=2
        )
        boot_blk4 = (
            bootstrap_transect_profiles(
                ux_mat, uy_mat, n_replicates=n_rep, confidence_level=conf_lvl, seed=group_seed + 13, block_size=4
            )
            if block4_valid
            else None
        )

        well_mask = mp_g["well_supported"].to_numpy(dtype=np.bool_)
        y_centers = mp_g["y_center_m"].to_numpy(dtype=np.float64)

        boot_ux_nc[g_idx, :, :n_bins_g] = boot_ind["boot_ux"]
        boot_uy_nc[g_idx, :, :n_bins_g] = boot_ind["boot_uy"]
        y_grid_nc[g_idx, :n_bins_g] = y_centers
        supp_nc[g_idx, :n_bins_g] = well_mask

        cov_g, corr_g = compute_pairwise_covariance(ux_mat, well_mask)
        cov_nc[g_idx, :n_bins_g, :n_bins_g] = cov_g
        corr_nc[g_idx, :n_bins_g, :n_bins_g] = corr_g

        # Per-bin descriptive & inferential statistics (Section 2.8.1)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            qx = np.nanpercentile(ux_mat, [2.5, 25.0, 50.0, 75.0, 97.5], axis=0)
            qy = np.nanpercentile(uy_mat, [2.5, 25.0, 50.0, 75.0, 97.5], axis=0)

        for b in range(n_bins_g):
            nb = int(mp_g.loc[b, "n_transects"])
            sx = float(mp_g.loc[b, "u_x_std_m_s"])
            sy = float(mp_g.loc[b, "u_y_std_m_s"])
            stat_rows.append(
                {
                    "section_id": sec_id,
                    "session_id": sess_id,
                    "bin_idx": b,
                    "y_center_m": float(y_centers[b]),
                    "Y_normalized": float(mp_g.loc[b, "Y_normalized"]),
                    "n_transects": nb,
                    "well_supported": bool(well_mask[b]),
                    "u_x_mean_m_s": float(mp_g.loc[b, "u_x_mean_m_s"]),
                    "u_x_between_transect_std_m_s": sx,
                    "u_x_se_analytic_m_s": float(mp_g.loc[b, "u_x_se_m_s"]),
                    "u_x_q025_m_s": float(qx[0, b]),
                    "u_x_q25_m_s": float(qx[1, b]),
                    "u_x_q50_m_s": float(qx[2, b]),
                    "u_x_q75_m_s": float(qx[3, b]),
                    "u_x_q975_m_s": float(qx[4, b]),
                    "u_x_iqr_m_s": float(qx[3, b] - qx[1, b]),
                    "u_x_boot_ci_low_m_s": float(boot_ind["ci_ux_low"][b]),
                    "u_x_boot_ci_high_m_s": float(boot_ind["ci_ux_high"][b]),
                    "u_x_boot_se_m_s": float(boot_ind["boot_ux_se"][b]),
                    "u_x_block2_ci_low_m_s": float(boot_blk2["ci_ux_low"][b]),
                    "u_x_block2_ci_high_m_s": float(boot_blk2["ci_ux_high"][b]),
                    "u_x_block4_ci_low_m_s": float(boot_blk4["ci_ux_low"][b]) if boot_blk4 is not None else math.nan,
                    "u_x_block4_ci_high_m_s": float(boot_blk4["ci_ux_high"][b]) if boot_blk4 is not None else math.nan,
                    "u_y_mean_m_s": float(mp_g.loc[b, "u_y_mean_m_s"]),
                    "u_y_between_transect_std_m_s": sy,
                    "u_y_q025_m_s": float(qy[0, b]),
                    "u_y_q25_m_s": float(qy[1, b]),
                    "u_y_q50_m_s": float(qy[2, b]),
                    "u_y_q75_m_s": float(qy[3, b]),
                    "u_y_q975_m_s": float(qy[4, b]),
                    "u_y_boot_ci_low_m_s": float(boot_ind["ci_uy_low"][b]),
                    "u_y_boot_ci_high_m_s": float(boot_ind["ci_uy_high"][b]),
                }
            )

        # Bootstrap uncertainty in measured-interval U, U_max, U_min + hierarchical metadata (Section 2.8.2 & 4)
        n_teams_tot = int(tb_g["team_id"].nunique())
        n_inst_tot = int(tb_g["instrument_serial"].nunique())
        bux_supp = boot_ind["boot_ux"][:, well_mask]
        if bux_supp.shape[1] >= 3:
            with np.errstate(all="ignore"):
                u_mean_reps = np.nanmean(bux_supp, axis=1)
                u_max_reps = np.nanmax(bux_supp, axis=1)
                u_min_reps = np.nanmin(bux_supp, axis=1)
            u_mean_ci = np.nanpercentile(u_mean_reps, [q_lo_pct, q_hi_pct])
            u_max_ci = np.nanpercentile(u_max_reps, [q_lo_pct, q_hi_pct])
            u_min_ci = np.nanpercentile(u_min_reps, [q_lo_pct, q_hi_pct])
            hw_ind = float(np.nanmedian(0.5 * (boot_ind["ci_ux_high"][well_mask] - boot_ind["ci_ux_low"][well_mask])))
            hw_blk2 = float(np.nanmedian(0.5 * (boot_blk2["ci_ux_high"][well_mask] - boot_blk2["ci_ux_low"][well_mask])))
            hw_blk4 = (
                float(np.nanmedian(0.5 * (boot_blk4["ci_ux_high"][well_mask] - boot_blk4["ci_ux_low"][well_mask])))
                if boot_blk4 is not None
                else math.nan
            )
            med_std_x = float(np.nanmedian(mp_g.loc[well_mask, "u_x_std_m_s"]))

            # Off-diagonal lag-1 spatial correlation
            supp_ids = np.where(well_mask)[0]
            lag1_corrs = [
                corr_g[supp_ids[k], supp_ids[k + 1]]
                for k in range(supp_ids.size - 1)
                if (supp_ids[k + 1] == supp_ids[k] + 1) and math.isfinite(corr_g[supp_ids[k], supp_ids[k + 1]])
            ]
            med_lag1_corr = float(np.median(lag1_corrs)) if lag1_corrs else math.nan
        else:
            u_mean_ci = np.array([math.nan, math.nan])
            u_max_ci = np.array([math.nan, math.nan])
            u_min_ci = np.array([math.nan, math.nan])
            hw_ind = math.nan
            hw_blk2 = math.nan
            hw_blk4 = math.nan
            med_std_x = math.nan
            med_lag1_corr = math.nan

        summary_rows.append(
            {
                "section_id": sec_id,
                "session_id": sess_id,
                "n_accepted_transects": n_tr,
                "low_sample_stage": low_sample_stage,
                "block4_bootstrap_valid": block4_valid,
                "n_teams": n_teams_tot,
                "n_instruments": n_inst_tot,
                "team_instrument_confounded": bool(n_teams_tot <= 1 or n_inst_tot <= 1),
                "uncertainty_scope_note": (
                    "repeated_transect_within_single_team_instrument"
                    if (n_teams_tot <= 1 and n_inst_tot <= 1)
                    else "multi_team_or_instrument"
                ),
                "bootstrap_replicates": n_rep,
                "confidence_level": conf_lvl,
                "random_seed": group_seed,
                "chronologically_sorted": bool(is_chrono),
                "median_between_transect_std_ux_m_s": med_std_x,
                "median_pointwise_ci_halfwidth_ux_m_s": hw_ind,
                "median_block2_ci_halfwidth_ux_m_s": hw_blk2,
                "median_block4_ci_halfwidth_ux_m_s": hw_blk4,
                "median_lag1_spatial_correlation": med_lag1_corr,
                "measured_U_mean_ci_low_m_s": float(u_mean_ci[0]),
                "measured_U_mean_ci_high_m_s": float(u_mean_ci[1]),
                "measured_U_max_ci_low_m_s": float(u_max_ci[0]),
                "measured_U_max_ci_high_m_s": float(u_max_ci[1]),
                "measured_U_min_ci_low_m_s": float(u_min_ci[0]),
                "measured_U_min_ci_high_m_s": float(u_min_ci[1]),
            }
        )

    stats_df = pd.DataFrame(stat_rows)
    boot_sum_df = pd.DataFrame(summary_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        stats_df.to_csv(out_dir / "profile_statistics.csv", index=False)
        boot_sum_df.to_csv(out_dir / "bootstrap_summary.csv", index=False)

        group_labels = np.array([f"{sec}_{sess}" for sec, sess in groups_sorted])
        write_netcdf_dataset(
            out_dir / "bootstrap_profiles.nc",
            dimensions={
                "group": n_groups,
                "replicate": n_rep,
                "bin": max_bins,
            },
            variables={
                "group_id": (("group",), group_labels, {"description": "Section_Session identifier"}),
                "y_center_m": (("group", "bin"), y_grid_nc, {"units": "m"}),
                "well_supported": (("group", "bin"), supp_nc, {"description": "1 where bin satisfies support criteria"}),
                "u_x_bootstrap": (("group", "replicate", "bin"), boot_ux_nc, {"units": "m/s"}),
                "u_y_bootstrap": (("group", "replicate", "bin"), boot_uy_nc, {"units": "m/s"}),
            },
            global_attrs={
                "title": "Pyrimont Rhone Whole-Transect Bootstrap Velocity Profiles (Task 2.8)",
                "bootstrap_replicates": n_rep,
                "confidence_level": conf_lvl,
                "base_seed": base_seed,
            },
        )

        write_netcdf_dataset(
            out_dir / "spatial_covariance.nc",
            dimensions={
                "group": n_groups,
                "bin_b": max_bins,
                "bin_c": max_bins,
            },
            variables={
                "group_id": (("group",), group_labels, {"description": "Section_Session identifier"}),
                "y_center_m": (("group", "bin_b"), y_grid_nc, {"units": "m"}),
                "well_supported": (("group", "bin_b"), supp_nc, {"units": "1"}),
                "covariance_ux": (("group", "bin_b", "bin_c"), cov_nc, {"units": "m^2/s^2"}),
                "correlation_ux": (("group", "bin_b", "bin_c"), corr_nc, {"units": "1"}),
            },
            global_attrs={
                "title": "Between-Transect Spatial Covariance and Correlation Matrices (Task 2.8.4)",
            },
        )

    return stats_df, boot_sum_df

