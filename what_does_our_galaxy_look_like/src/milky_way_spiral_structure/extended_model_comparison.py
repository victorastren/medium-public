"""Experiment B7: Quantitative comparison, regional diagnostics, DoG density maps, MC & bootstrap.

Implements Sections 7-10 of the Experiment B7 specification:
  - Exact point-to-segment distance engine with nearest-arm attribution and endpoint flagging
  - Numerical convergence check (0.008 kpc vs 0.002 kpc sampling)
  - Paired B7_S25_PAIRED vs B7_DR4_PAIRED (N=789) evaluation on model-specific, pairwise, and
    all-model common support domains
  - Distinct reporting of median(Delta r_i) vs median(r_DR4) - median(r_S25)
  - Regional breakdowns (4 quadrants + 4 radial bins <8, 8-10, 10-15, 15-20 kpc; fixed vs joint)
  - Outer-disk (10-20 kpc, Q3 emphasis) morphology discrimination diagnostics
  - Gaia-style 400x400 Difference-of-Gaussians (DoG) density field (sigma1=0.5, sigma2=3.0 kpc)
  - 10,000-realization Monte Carlo distance propagation (fixed seed)
  - 10,000-realization paired bootstrap + spatial-block bootstrap
  - Full sensitivity matrix (age, extinction, pulsation mode, B5 masers, S24/HH14 variants,
    scope fitted vs extended, coordinate harmonization, optional LIN26 secondary check)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_cartesian_to_polar,
    heliocentric_to_galactocentric,
)
from .extended_spiral_models import (
    EXTENDED_COMPARISON_MODELS,
    GAIA_COMPARISON_MODELS,
    ExtendedSpiralSegment,
    select_segments_by_scope,
)
from .spiral_model_domains import (
    compute_paired_domain_masks,
    compute_pairwise_common_support,
    evaluate_model_domain_mask,
)

MC_SEED = 20261224
BOOT_SEED = 20261225
RADIAL_BINS: list[tuple[str, float, float]] = [
    ("<8 kpc", 0.0, 8.0),
    ("8-10 kpc", 8.0, 10.0),
    ("10-15 kpc", 10.0, 15.0),
    ("15-20 kpc", 15.0, 20.0),
]


# ---------------------------------------------------------------------------
# 1. Exact point-to-arm distance engine with endpoint flagging & arm metadata
# ---------------------------------------------------------------------------

def _pack_segments_for_distance(
    segments: list[ExtendedSpiralSegment],
    frame_mode: str = "harmonized",
    target_r_sun_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> dict[str, Any]:
    """Flatten segment polylines into contiguous arrays for vectorized exact point-to-segment distance."""
    ax_l, ay_l, bx_l, by_l = [], [], [], []
    seg_idx_l, is_first_l, is_last_l = [], [], []
    valid_segs: list[ExtendedSpiralSegment] = []

    for seg in segments:
        x, y = seg.xy(frame_mode, target_r_sun_kpc=target_r_sun_kpc)
        if len(x) < 2:
            continue
        s_id = len(valid_segs)
        valid_segs.append(seg)
        n_sub = len(x) - 1
        ax_l.append(x[:-1])
        ay_l.append(y[:-1])
        bx_l.append(x[1:])
        by_l.append(y[1:])
        seg_idx_l.append(np.full(n_sub, s_id, dtype=np.int32))
        f_arr = np.zeros(n_sub, dtype=bool)
        f_arr[0] = True
        l_arr = np.zeros(n_sub, dtype=bool)
        l_arr[-1] = True
        is_first_l.append(f_arr)
        is_last_l.append(l_arr)

    if not valid_segs:
        return {"empty": True, "segments": []}

    ax = np.concatenate(ax_l)
    ay = np.concatenate(ay_l)
    bx = np.concatenate(bx_l)
    by = np.concatenate(by_l)
    abx = bx - ax
    aby = by - ay
    ab2 = abx * abx + aby * aby
    ab2_safe = np.where(ab2 > 0.0, ab2, 1.0)
    return {
        "empty": False,
        "segments": valid_segs,
        "ax": ax,
        "ay": ay,
        "abx": abx,
        "aby": aby,
        "ab2_safe": ab2_safe,
        "seg_idx": np.concatenate(seg_idx_l),
        "is_first": np.concatenate(is_first_l),
        "is_last": np.concatenate(is_last_l),
    }


def compute_point_to_model_distances(
    px: np.ndarray,
    py: np.ndarray,
    segments: list[ExtendedSpiralSegment],
    frame_mode: str = "harmonized",
    target_r_sun_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    chunk_size: int = 256,
    return_details: bool = True,
) -> dict[str, Any]:
    """Compute exact minimum planar distance from points (px, py) to eligible model segments.

    Returns dict with:
      - distance_kpc: ndarray (N,)
      - nearest_segment_id, nearest_arm_native, nearest_arm_canonical, nearest_constraint_status (if return_details)
      - at_endpoint: bool ndarray (N,) flagging nearest projection on a segment boundary endpoint
    """
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    n = len(px)
    packed = _pack_segments_for_distance(segments, frame_mode=frame_mode, target_r_sun_kpc=target_r_sun_kpc)
    if packed["empty"] or n == 0:
        out: dict[str, Any] = {"distance_kpc": np.full(n, np.nan, dtype=float)}
        if return_details:
            out.update({
                "nearest_segment_id": np.array([""] * n, dtype=object),
                "nearest_arm_native": np.array([""] * n, dtype=object),
                "nearest_arm_canonical": np.array([""] * n, dtype=object),
                "nearest_constraint_status": np.array([""] * n, dtype=object),
                "at_endpoint": np.zeros(n, dtype=bool),
            })
        return out

    ax = packed["ax"]
    ay = packed["ay"]
    abx = packed["abx"]
    aby = packed["aby"]
    ab2_safe = packed["ab2_safe"]
    seg_idx = packed["seg_idx"]
    is_first = packed["is_first"]
    is_last = packed["is_last"]
    valid_segs = packed["segments"]

    min_d2 = np.full(n, np.inf, dtype=float)
    best_sub = np.zeros(n, dtype=np.int64)
    best_t = np.zeros(n, dtype=float)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        qx = px[start:end, None]
        qy = py[start:end, None]
        t = ((qx - ax[None, :]) * abx[None, :] + (qy - ay[None, :]) * aby[None, :]) / ab2_safe[None, :]
        t_c = np.clip(t, 0.0, 1.0)
        cx = ax[None, :] + t_c * abx[None, :]
        cy = ay[None, :] + t_c * aby[None, :]
        d2 = (qx - cx) ** 2 + (qy - cy) ** 2
        idx = np.argmin(d2, axis=1)
        row_arange = np.arange(end - start)
        min_d2[start:end] = d2[row_arange, idx]
        best_sub[start:end] = idx
        best_t[start:end] = t_c[row_arange, idx]

    dist = np.sqrt(min_d2)
    out = {"distance_kpc": dist}
    if return_details:
        s_indices = seg_idx[best_sub]
        at_ep = ((is_first[best_sub]) & (best_t <= 1e-12)) | ((is_last[best_sub]) & (best_t >= 1.0 - 1e-12))
        out["nearest_segment_id"] = np.array([valid_segs[k].segment_id for k in s_indices], dtype=object)
        out["nearest_arm_native"] = np.array([valid_segs[k].arm_id_native for k in s_indices], dtype=object)
        out["nearest_arm_canonical"] = np.array([valid_segs[k].arm_id_canonical for k in s_indices], dtype=object)
        out["nearest_constraint_status"] = np.array([valid_segs[k].constraint_status for k in s_indices], dtype=object)
        out["at_endpoint"] = at_ep
    return out


def compute_fast_mc_distances(
    px_mc: np.ndarray,
    py_mc: np.ndarray,
    segments: list[ExtendedSpiralSegment],
    frame_mode: str = "harmonized",
    target_r_sun_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> np.ndarray:
    """Fast approximate nearest distance for MC point clouds (N_stars, N_draws) via cKDTree nearest sampled vertex.

    Uses sampled vertices spaced at <=0.008 kpc (rather than exact analytical projection onto line
    segments). Verified against exact point-to-segment projection on the 789 DR4 positions:
    median discrepancy <= 2.1e-6 kpc, 99th percentile <= 1.4e-4 kpc, max <= 2.4e-3 kpc.
    """
    from scipy.spatial import cKDTree

    xs_l, ys_l = [], []
    for seg in segments:
        x, y = seg.xy(frame_mode, target_r_sun_kpc=target_r_sun_kpc)
        if len(x) >= 2:
            xs_l.append(x)
            ys_l.append(y)
    if not xs_l:
        return np.full(px_mc.shape, np.nan, dtype=float)
    vx = np.concatenate(xs_l)
    vy = np.concatenate(ys_l)
    tree = cKDTree(np.column_stack([vx, vy]))
    pts = np.column_stack([px_mc.ravel(), py_mc.ravel()])
    dists, _ = tree.query(pts, k=1, workers=-1)
    return dists.reshape(px_mc.shape)


def verify_distance_sampling_convergence(
    px: np.ndarray,
    py: np.ndarray,
    coarse_segments: list[ExtendedSpiralSegment],
    fine_segments: list[ExtendedSpiralSegment],
    frame_mode: str = "harmonized",
) -> dict[str, float]:
    """Compare point-to-arm distances at nominal (0.008 kpc) vs 4x finer (0.002 kpc) sampling."""
    d_coarse = compute_point_to_model_distances(px, py, coarse_segments, frame_mode=frame_mode, return_details=False)["distance_kpc"]
    d_fine = compute_point_to_model_distances(px, py, fine_segments, frame_mode=frame_mode, return_details=False)["distance_kpc"]
    diff = np.abs(d_coarse - d_fine)
    return {
        "max_abs_diff_kpc": float(np.nanmax(diff)),
        "median_abs_diff_kpc": float(np.nanmedian(diff)),
        "p99_abs_diff_kpc": float(np.nanpercentile(diff, 99.0)),
    }


# ---------------------------------------------------------------------------
# 2. Summary statistics (Section 8.3 — distinct paired delta vs diff of medians)
# ---------------------------------------------------------------------------

def summarize_residuals_pair(
    r_s25: np.ndarray,
    r_dr4: np.ndarray,
    n_reference: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Section 8.3 summary statistics on an eligible paired subset."""
    ok = np.isfinite(r_s25) & np.isfinite(r_dr4)
    rs = r_s25[ok]
    rd = r_dr4[ok]
    n = int(len(rs))
    row: dict[str, Any] = {}
    if extra:
        row.update(extra)
    row["n_eligible"] = n
    row["frac_sample_covered"] = round(n / n_reference, 4) if n_reference else 0.0
    row["robust_ge_20"] = bool(n >= 20)
    if n == 0:
        for k in [
            "s25_median_kpc", "s25_mean_kpc", "s25_rms_kpc", "s25_p16_kpc", "s25_p84_kpc",
            "s25_frac_lt_025", "s25_frac_lt_050", "s25_frac_lt_100",
            "dr4_median_kpc", "dr4_mean_kpc", "dr4_rms_kpc", "dr4_p16_kpc", "dr4_p84_kpc",
            "dr4_frac_lt_025", "dr4_frac_lt_050", "dr4_frac_lt_100",
            "median_paired_delta_r_kpc", "diff_of_medians_dr4_minus_s25_kpc",
            "frac_residual_decreased",
        ]:
            row[k] = np.nan
        return row

    dr = rd - rs
    s25_med = float(np.median(rs))
    dr4_med = float(np.median(rd))
    row.update({
        "s25_median_kpc": s25_med,
        "s25_mean_kpc": float(np.mean(rs)),
        "s25_rms_kpc": float(np.sqrt(np.mean(rs ** 2))),
        "s25_p16_kpc": float(np.percentile(rs, 16.0)),
        "s25_p84_kpc": float(np.percentile(rs, 84.0)),
        "s25_frac_lt_025": float(np.mean(rs <= 0.25)),
        "s25_frac_lt_050": float(np.mean(rs <= 0.50)),
        "s25_frac_lt_100": float(np.mean(rs <= 1.00)),
        "dr4_median_kpc": dr4_med,
        "dr4_mean_kpc": float(np.mean(rd)),
        "dr4_rms_kpc": float(np.sqrt(np.mean(rd ** 2))),
        "dr4_p16_kpc": float(np.percentile(rd, 16.0)),
        "dr4_p84_kpc": float(np.percentile(rd, 84.0)),
        "dr4_frac_lt_025": float(np.mean(rd <= 0.25)),
        "dr4_frac_lt_050": float(np.mean(rd <= 0.50)),
        "dr4_frac_lt_100": float(np.mean(rd <= 1.00)),
        "median_paired_delta_r_kpc": float(np.median(dr)),
        "diff_of_medians_dr4_minus_s25_kpc": dr4_med - s25_med,
        "frac_residual_decreased": float(np.mean(dr < 0.0)),
    })
    return row


# ---------------------------------------------------------------------------
# 3. Gaia-style Difference-of-Gaussians (DoG) density map (Section 9.1)
# ---------------------------------------------------------------------------

def compute_dog_density_map(
    x_kpc: np.ndarray,
    y_kpc: np.ndarray,
    grid_n: int = 400,
    extent_kpc: float = 22.0,
    sigma1_kpc: float = 0.5,
    sigma2_kpc: float = 3.0,
) -> dict[str, Any]:
    """Compute D(X, Y) = G_{sigma1} * rho(X, Y) - G_{sigma2} * rho(X, Y) on a 400x400 grid over [-22, 22] kpc."""
    edges = np.linspace(-extent_kpc, extent_kpc, grid_n + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dx = (2.0 * extent_kpc) / grid_n
    ok = np.isfinite(x_kpc) & np.isfinite(y_kpc)
    hist, _, _ = np.histogram2d(x_kpc[ok], y_kpc[ok], bins=[edges, edges])
    # Convert counts to surface density (stars / kpc^2)
    rho = hist / (dx * dx)
    g1 = gaussian_filter(rho, sigma=sigma1_kpc / dx, mode="constant", cval=0.0)
    g2 = gaussian_filter(rho, sigma=sigma2_kpc / dx, mode="constant", cval=0.0)
    dog = g1 - g2
    return {
        "x_centers": centers,
        "y_centers": centers,
        "extent": (-extent_kpc, extent_kpc, -extent_kpc, extent_kpc),
        "dx_kpc": dx,
        "rho": rho,
        "dog": dog,  # shape (nx, ny) -> transpose when plotting with imshow(origin="lower")
    }


# ---------------------------------------------------------------------------
# 4. Paired bootstrap, spatial-block bootstrap, and 10,000-realization MC
# ---------------------------------------------------------------------------

def run_paired_bootstrap(
    residuals_s25: dict[str, np.ndarray],
    residuals_dr4: dict[str, np.ndarray],
    masks: dict[str, dict[str, np.ndarray]],
    x_s25: np.ndarray,
    y_s25: np.ndarray,
    model_ids: list[str] | None = None,
    n_boot: int = 10_000,
    n_block_boot: int = 2000,
    block_size_kpc: float = 2.0,
    seed: int = BOOT_SEED,
) -> dict[str, dict[str, float]]:
    """Run 10,000 paired star-ID bootstrap + 2,000 spatial-block bootstrap realizations."""
    mids = EXTENDED_COMPARISON_MODELS if model_ids is None else model_ids
    rng = np.random.default_rng(seed)
    n_tot = len(x_s25)

    # Pre-build spatial block IDs (2 kpc x 2 kpc tiles in Skowron coordinates)
    bx = np.floor(x_s25 / block_size_kpc).astype(int)
    by = np.floor(y_s25 / block_size_kpc).astype(int)
    block_keys = bx * 10000 + by
    unique_blocks = np.unique(block_keys)
    block_members = [np.where(block_keys == bk)[0] for bk in unique_blocks]
    n_blocks = len(block_members)

    results: dict[str, dict[str, float]] = {}
    for mid in mids:
        m_j = masks[mid]["joint"]
        idx_elig = np.where(m_j)[0]
        n_el = len(idx_elig)
        if n_el < 5:
            results[mid] = {}
            continue
        rs = residuals_s25[mid][idx_elig]
        rd = residuals_dr4[mid][idx_elig]
        dr = rd - rs

        # Vectorized chunked paired bootstrap (10,000 draws)
        b_s25 = np.empty(n_boot, dtype=float)
        b_dr4 = np.empty(n_boot, dtype=float)
        b_mdr = np.empty(n_boot, dtype=float)
        b_dom = np.empty(n_boot, dtype=float)
        chunk = 500
        for s0 in range(0, n_boot, chunk):
            s1 = min(s0 + chunk, n_boot)
            k = s1 - s0
            draw = rng.integers(0, n_el, size=(k, n_el))
            ms = np.median(rs[draw], axis=1)
            md = np.median(rd[draw], axis=1)
            b_s25[s0:s1] = ms
            b_dr4[s0:s1] = md
            b_mdr[s0:s1] = np.median(dr[draw], axis=1)
            b_dom[s0:s1] = md - ms

        # Spatial-block bootstrap (only blocks intersecting this model's joint eligible set)
        elig_set = set(idx_elig.tolist())
        mod_blocks = [np.array([i for i in bm if i in elig_set], dtype=int) for bm in block_members]
        mod_blocks = [mb for mb in mod_blocks if len(mb) > 0]
        nb = len(mod_blocks)
        bb_mdr = np.empty(n_block_boot, dtype=float)
        bb_dr4 = np.empty(n_block_boot, dtype=float)
        for i in range(n_block_boot):
            pick = rng.integers(0, nb, size=nb)
            samp = np.concatenate([mod_blocks[p] for p in pick])
            bb_dr4[i] = float(np.median(residuals_dr4[mid][samp]))
            bb_mdr[i] = float(np.median(residuals_dr4[mid][samp] - residuals_s25[mid][samp]))

        results[mid] = {
            "boot_n": n_boot,
            "s25_med_ci_lo": float(np.percentile(b_s25, 2.5)),
            "s25_med_ci_hi": float(np.percentile(b_s25, 97.5)),
            "dr4_med_ci_lo": float(np.percentile(b_dr4, 2.5)),
            "dr4_med_ci_hi": float(np.percentile(b_dr4, 97.5)),
            "med_delta_r_ci_lo": float(np.percentile(b_mdr, 2.5)),
            "med_delta_r_ci_hi": float(np.percentile(b_mdr, 97.5)),
            "diff_of_med_ci_lo": float(np.percentile(b_dom, 2.5)),
            "diff_of_med_ci_hi": float(np.percentile(b_dom, 97.5)),
            "block_boot_n_blocks": int(nb),
            "block_dr4_med_ci_lo": float(np.percentile(bb_dr4, 2.5)),
            "block_dr4_med_ci_hi": float(np.percentile(bb_dr4, 97.5)),
            "block_med_delta_r_ci_lo": float(np.percentile(bb_mdr, 2.5)),
            "block_med_delta_r_ci_hi": float(np.percentile(bb_mdr, 97.5)),
        }
    return results


def run_monte_carlo_distance_propagation(
    df_paired: pd.DataFrame,
    models_dict: dict[str, list[ExtendedSpiralSegment]],
    masks: dict[str, dict[str, np.ndarray]],
    scope: str = "published_full",
    n_realizations: int = 10_000,
    seed: int = MC_SEED,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> pd.DataFrame:
    """Propagate B6 asymmetric DR4 distance uncertainties and Skowron uncertainties across 10,000 MC draws.

    Preserves fixed (GLON, GLAT) for every star and evaluates identical simulated positions against
    every model simultaneously.
    """
    rng = np.random.default_rng(seed)
    n_stars = len(df_paired)
    l_deg = df_paired["GLON"].to_numpy(dtype=float)[:, None]
    b_deg = df_paired["GLAT"].to_numpy(dtype=float)[:, None]
    d_s25 = df_paired["dist_kpc"].to_numpy(dtype=float)[:, None]
    e_s25 = df_paired["e_dist_kpc"].to_numpy(dtype=float)[:, None]
    d_dr4 = df_paired["d_dr4_kpc"].to_numpy(dtype=float)[:, None]
    e_lo = df_paired["d_err_low_kpc"].to_numpy(dtype=float)[:, None]
    e_hi = df_paired["d_err_up_kpc"].to_numpy(dtype=float)[:, None]

    # Process in batches of 500 draws to keep memory < 150 MB while achieving 10,000 exact draws
    batch_size = 500
    n_batches = n_realizations // batch_size
    mids = EXTENDED_COMPARISON_MODELS

    mc_med_s25 = {m: np.empty(n_realizations, dtype=float) for m in mids}
    mc_med_dr4 = {m: np.empty(n_realizations, dtype=float) for m in mids}
    mc_med_delta = {m: np.empty(n_realizations, dtype=float) for m in mids}
    mc_frac05_dr4 = {m: np.empty(n_realizations, dtype=float) for m in mids}
    mc_cov_dr4 = {m: np.empty(n_realizations, dtype=float) for m in mids}

    # Pre-build KDTree per model once
    from scipy.spatial import cKDTree
    trees = {}
    for m in mids:
        segs = select_segments_by_scope(models_dict[m], scope=scope)
        xs_l, ys_l = [], []
        for s in segs:
            x, y = s.xy("harmonized", target_r_sun_kpc=solar_radius_kpc)
            if len(x) >= 2:
                xs_l.append(x)
                ys_l.append(y)
        trees[m] = cKDTree(np.column_stack([np.concatenate(xs_l), np.concatenate(ys_l)]))

    cos_b = np.cos(np.deg2rad(b_deg))
    sin_l = np.sin(np.deg2rad(l_deg))
    cos_l = np.cos(np.deg2rad(l_deg))

    for bi in range(n_batches):
        b0 = bi * batch_size
        b1 = b0 + batch_size
        z_s = rng.standard_normal((n_stars, batch_size))
        z_d = rng.standard_normal((n_stars, batch_size))
        ds_sim = np.clip(d_s25 + z_s * e_s25, 0.05, None)
        # Split-normal draw honoring asymmetric B6 16th/84th distance uncertainties
        sig_d = np.where(z_d >= 0.0, e_hi, e_lo)
        dd_sim = np.clip(d_dr4 + z_d * sig_d, 0.05, None)

        xs_sim = ds_sim * cos_b * sin_l
        ys_sim = solar_radius_kpc - ds_sim * cos_b * cos_l
        xd_sim = dd_sim * cos_b * sin_l
        yd_sim = solar_radius_kpc - dd_sim * cos_b * cos_l

        pts_s = np.column_stack([xs_sim.ravel(), ys_sim.ravel()])
        pts_d = np.column_stack([xd_sim.ravel(), yd_sim.ravel()])

        for m in mids:
            elig = masks[m]["joint"]
            rs_all, _ = trees[m].query(pts_s, k=1, workers=-1)
            rd_all, _ = trees[m].query(pts_d, k=1, workers=-1)
            rs_mat = rs_all.reshape(n_stars, batch_size)[elig, :]
            rd_mat = rd_all.reshape(n_stars, batch_size)[elig, :]
            mc_med_s25[m][b0:b1] = np.median(rs_mat, axis=0)
            mc_med_dr4[m][b0:b1] = np.median(rd_mat, axis=0)
            mc_med_delta[m][b0:b1] = np.median(rd_mat - rs_mat, axis=0)
            mc_frac05_dr4[m][b0:b1] = np.mean(rd_mat <= 0.5, axis=0)
            # Dynamic domain coverage under simulated DR4 positions
            m_sim = evaluate_model_domain_mask(m, xd_sim.ravel(), yd_sim.ravel(), scope=scope, solar_radius_kpc=solar_radius_kpc)
            mc_cov_dr4[m][b0:b1] = np.mean(m_sim.reshape(n_stars, batch_size), axis=0)

    rows = []
    for m in mids:
        rows.append({
            "model_id": m,
            "scope": scope,
            "n_realizations": n_realizations,
            "seed": seed,
            "n_joint_eligible": int(masks[m]["joint"].sum()),
            "mc_s25_med_p50": float(np.median(mc_med_s25[m])),
            "mc_s25_med_p16": float(np.percentile(mc_med_s25[m], 16.0)),
            "mc_s25_med_p84": float(np.percentile(mc_med_s25[m], 84.0)),
            "mc_dr4_med_p50": float(np.median(mc_med_dr4[m])),
            "mc_dr4_med_p16": float(np.percentile(mc_med_dr4[m], 16.0)),
            "mc_dr4_med_p84": float(np.percentile(mc_med_dr4[m], 84.0)),
            "mc_delta_r_p50": float(np.median(mc_med_delta[m])),
            "mc_delta_r_p025": float(np.percentile(mc_med_delta[m], 2.5)),
            "mc_delta_r_p975": float(np.percentile(mc_med_delta[m], 97.5)),
            "mc_dr4_frac_lt_05_p50": float(np.median(mc_frac05_dr4[m])),
            "mc_dr4_frac_lt_05_p16": float(np.percentile(mc_frac05_dr4[m], 16.0)),
            "mc_dr4_frac_lt_05_p84": float(np.percentile(mc_frac05_dr4[m], 84.0)),
            "mc_dr4_coverage_p50": float(np.median(mc_cov_dr4[m])),
            "mc_dr4_coverage_p16": float(np.percentile(mc_cov_dr4[m], 16.0)),
            "mc_dr4_coverage_p84": float(np.percentile(mc_cov_dr4[m], 84.0)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Full Experiment B7 comparison pipeline
# ---------------------------------------------------------------------------

def run_full_b7_comparison(
    df_paired: pd.DataFrame,
    df_s25_young_983: pd.DataFrame,
    df_masers_219: pd.DataFrame,
    models_dict: dict[str, list[ExtendedSpiralSegment]],
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    n_mc: int = 10_000,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Execute all B7 quantitative analyses and return structured tables and diagnostics."""
    n_tot = len(df_paired)
    xs = df_paired["x_s25_kpc"].to_numpy(dtype=float)
    ys = df_paired["y_s25_kpc"].to_numpy(dtype=float)
    xd = df_paired["x_dr4_kpc"].to_numpy(dtype=float)
    yd = df_paired["y_dr4_kpc"].to_numpy(dtype=float)
    r_s25_gc, beta_s25 = galactocentric_cartesian_to_polar(xs, ys)
    r_dr4_gc, beta_dr4 = galactocentric_cartesian_to_polar(xd, yd)
    quads = df_paired["quadrant"].to_numpy(dtype=int)

    # 1. Domain masks (primary published_full scope)
    masks_pub = compute_paired_domain_masks(df_paired, EXTENDED_COMPARISON_MODELS, scope="published_full", solar_radius_kpc=solar_radius_kpc)
    masks_ext = compute_paired_domain_masks(df_paired, EXTENDED_COMPARISON_MODELS, scope="published_extended", solar_radius_kpc=solar_radius_kpc)
    df_pairwise_support = compute_pairwise_common_support(masks_pub, EXTENDED_COMPARISON_MODELS, r_gc_s25_kpc=r_s25_gc)

    # Model coverage summary table (by quadrant and radial bin)
    cov_rows = []
    for mid in EXTENDED_COMPARISON_MODELS:
        segs_pub = select_segments_by_scope(models_dict[mid], "published_full")
        segs_ext = select_segments_by_scope(models_dict[mid], "published_extended")
        m_j = masks_pub[mid]["joint"]
        cov_rows.append({
            "model_id": mid,
            "in_gaia_group": mid in GAIA_COMPARISON_MODELS,
            "n_segments_published_full": len(segs_pub),
            "length_published_full_kpc": round(sum(s.arc_length_kpc("harmonized") for s in segs_pub), 2),
            "n_segments_extended": len(segs_ext),
            "length_extended_kpc": round(sum(s.arc_length_kpc("harmonized") for s in segs_ext), 2),
            "n_eligible_s25": int(masks_pub[mid]["s25"].sum()),
            "n_eligible_dr4": int(masks_pub[mid]["dr4"].sum()),
            "n_eligible_joint": int(m_j.sum()),
            "frac_joint": round(float(m_j.mean()), 4),
            "n_q1_joint": int((m_j & (quads == 1)).sum()),
            "n_q2_joint": int((m_j & (quads == 2)).sum()),
            "n_q3_joint": int((m_j & (quads == 3)).sum()),
            "n_q4_joint": int((m_j & (quads == 4)).sum()),
            "n_r_lt8_joint": int((m_j & (r_s25_gc < 8.0)).sum()),
            "n_r_8_10_joint": int((m_j & (r_s25_gc >= 8.0) & (r_s25_gc < 10.0)).sum()),
            "n_r_10_15_joint": int((m_j & (r_s25_gc >= 10.0) & (r_s25_gc < 15.0)).sum()),
            "n_r_15_20_joint": int((m_j & (r_s25_gc >= 15.0) & (r_s25_gc < 20.0)).sum()),
        })
    df_coverage = pd.DataFrame(cov_rows)

    # 2. Exact point-to-arm residuals for every star x every primary model (published_full)
    res_s25: dict[str, np.ndarray] = {}
    res_dr4: dict[str, np.ndarray] = {}
    det_s25: dict[str, dict[str, Any]] = {}
    det_dr4: dict[str, dict[str, Any]] = {}
    per_star_rows = []

    for mid in EXTENDED_COMPARISON_MODELS:
        segs = select_segments_by_scope(models_dict[mid], "published_full")
        ds = compute_point_to_model_distances(xs, ys, segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc)
        dd = compute_point_to_model_distances(xd, yd, segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc)
        res_s25[mid] = ds["distance_kpc"]
        res_dr4[mid] = dd["distance_kpc"]
        det_s25[mid] = ds
        det_dr4[mid] = dd
        m_s = masks_pub[mid]["s25"]
        m_d = masks_pub[mid]["dr4"]
        m_j = masks_pub[mid]["joint"]
        for i in range(n_tot):
            per_star_rows.append({
                "ID": df_paired["ID"].iloc[i],
                "dr4_source_id": str(df_paired["dr4_source_id"].iloc[i]),
                "model_id": mid,
                "quadrant": int(quads[i]),
                "r_gc_s25_kpc": round(float(r_s25_gc[i]), 4),
                "r_gc_dr4_kpc": round(float(r_dr4_gc[i]), 4),
                "eligible_s25": bool(m_s[i]),
                "eligible_dr4": bool(m_d[i]),
                "eligible_joint": bool(m_j[i]),
                "r_arm_s25_kpc": round(float(ds["distance_kpc"][i]), 5),
                "r_arm_dr4_kpc": round(float(dd["distance_kpc"][i]), 5),
                "delta_r_kpc": round(float(dd["distance_kpc"][i] - ds["distance_kpc"][i]), 5),
                "nearest_arm_s25": ds["nearest_arm_native"][i],
                "nearest_arm_dr4": dd["nearest_arm_native"][i],
                "nearest_status_dr4": dd["nearest_constraint_status"][i],
                "at_endpoint_s25": bool(ds["at_endpoint"][i]),
                "at_endpoint_dr4": bool(dd["at_endpoint"][i]),
            })
    df_cepheid_residuals = pd.DataFrame(per_star_rows)

    # 3. Paired bootstrap (10,000 draws + spatial block bootstrap)
    boot_stats = run_paired_bootstrap(
        res_s25, res_dr4, masks_pub, xs, ys, EXTENDED_COMPARISON_MODELS, n_boot=n_boot
    )

    # 4. Main model comparison summary (model-specific supported domain + Gaia 5-model + Extended 7-model common domains)
    gaia_common = np.ones(n_tot, dtype=bool)
    for m in GAIA_COMPARISON_MODELS:
        gaia_common &= masks_pub[m]["joint"]
    ext_common = np.ones(n_tot, dtype=bool)
    for m in EXTENDED_COMPARISON_MODELS:
        ext_common &= masks_pub[m]["joint"]

    summary_rows = []
    paired_change_rows = []
    for mid in EXTENDED_COMPARISON_MODELS:
        segs = select_segments_by_scope(models_dict[mid], "published_full")
        tot_len = round(sum(s.arc_length_kpc("harmonized") for s in segs), 2)
        m_j = masks_pub[mid]["joint"]
        ep_s25 = float(np.mean(det_s25[mid]["at_endpoint"][m_j])) if m_j.any() else np.nan
        ep_dr4 = float(np.mean(det_dr4[mid]["at_endpoint"][m_j])) if m_j.any() else np.nan
        bs = boot_stats.get(mid, {})

        # Model-specific supported domain
        row_ms = summarize_residuals_pair(
            res_s25[mid][m_j], res_dr4[mid][m_j], n_tot,
            extra={
                "domain_type": "model_specific_supported",
                "model_id": mid,
                "in_gaia_group": mid in GAIA_COMPARISON_MODELS,
                "n_segments": len(segs),
                "total_arm_length_kpc": tot_len,
                "frac_at_endpoint_s25": round(ep_s25, 4),
                "frac_at_endpoint_dr4": round(ep_dr4, 4),
                **bs,
            },
        )
        summary_rows.append(row_ms)
        paired_change_rows.append({
            "model_id": mid,
            "domain_type": "model_specific_supported",
            "n_eligible": row_ms["n_eligible"],
            "s25_median_kpc": row_ms["s25_median_kpc"],
            "dr4_median_kpc": row_ms["dr4_median_kpc"],
            "median_paired_delta_r_kpc": row_ms["median_paired_delta_r_kpc"],
            "med_delta_r_ci_lo": bs.get("med_delta_r_ci_lo", np.nan),
            "med_delta_r_ci_hi": bs.get("med_delta_r_ci_hi", np.nan),
            "diff_of_medians_dr4_minus_s25_kpc": row_ms["diff_of_medians_dr4_minus_s25_kpc"],
            "frac_residual_decreased": row_ms["frac_residual_decreased"],
            "block_med_delta_r_ci_lo": bs.get("block_med_delta_r_ci_lo", np.nan),
            "block_med_delta_r_ci_hi": bs.get("block_med_delta_r_ci_hi", np.nan),
        })

        # Gaia 5-model common domain
        if mid in GAIA_COMPARISON_MODELS:
            summary_rows.append(summarize_residuals_pair(
                res_s25[mid][gaia_common], res_dr4[mid][gaia_common], n_tot,
                extra={
                    "domain_type": "gaia_5model_common",
                    "model_id": mid,
                    "in_gaia_group": True,
                    "n_segments": len(segs),
                    "total_arm_length_kpc": tot_len,
                },
            ))
        # All-7 common domain
        summary_rows.append(summarize_residuals_pair(
            res_s25[mid][ext_common], res_dr4[mid][ext_common], n_tot,
            extra={
                "domain_type": "all_7model_common",
                "model_id": mid,
                "in_gaia_group": mid in GAIA_COMPARISON_MODELS,
                "n_segments": len(segs),
                "total_arm_length_kpc": tot_len,
            },
        ))

    df_summary = pd.DataFrame(summary_rows)
    df_paired_changes = pd.DataFrame(paired_change_rows)

    # 5. Quadrant comparison (Section 8.4)
    quad_rows = []
    for q in (1, 2, 3, 4):
        q_mask = quads == q
        n_q_tot = int(q_mask.sum())
        for mid in EXTENDED_COMPARISON_MODELS:
            elig = q_mask & masks_pub[mid]["joint"]
            quad_rows.append(summarize_residuals_pair(
                res_s25[mid][elig], res_dr4[mid][elig], n_q_tot,
                extra={"quadrant": f"Q{q}", "model_id": mid, "n_quadrant_total": n_q_tot},
            ))
    df_quad = pd.DataFrame(quad_rows)

    # 6. Radial-bin comparison (Section 8.4: fixed Skowron membership + joint membership + migration counts)
    def _bin_label(r_arr: np.ndarray) -> np.ndarray:
        out_b = np.full(len(r_arr), ">=20 kpc", dtype=object)
        for lbl, lo, hi in RADIAL_BINS:
            out_b[(r_arr >= lo) & (r_arr < hi)] = lbl
        return out_b

    bin_s25 = _bin_label(r_s25_gc)
    bin_dr4 = _bin_label(r_dr4_gc)
    n_migrated_total = int(np.sum(bin_s25 != bin_dr4))
    radial_rows = []
    for lbl, lo, hi in RADIAL_BINS:
        m_fixed = (r_s25_gc >= lo) & (r_s25_gc < hi)
        m_joint_bin = m_fixed & (r_dr4_gc >= lo) & (r_dr4_gc < hi)
        n_mig_out = int((m_fixed & ~m_joint_bin).sum())
        for membership_mode, rmask in [("fixed_skowron", m_fixed), ("joint_radial_bin", m_joint_bin)]:
            for mid in EXTENDED_COMPARISON_MODELS:
                elig = rmask & masks_pub[mid]["joint"]
                radial_rows.append(summarize_residuals_pair(
                    res_s25[mid][elig], res_dr4[mid][elig], int(rmask.sum()),
                    extra={
                        "radial_bin": lbl,
                        "membership_mode": membership_mode,
                        "model_id": mid,
                        "n_bin_total": int(rmask.sum()),
                        "n_migrated_out_of_bin": n_mig_out if membership_mode == "fixed_skowron" else 0,
                    },
                ))
    df_radial = pd.DataFrame(radial_rows)

    # 7. Outer-disk (10-20 kpc), Q3 outer-disk, & FAIR COMMON-SAMPLE comparisons (Sections 4.1-4.3 & 9.2)
    outer_rows = []
    outer_all = (r_s25_gc >= 10.0) & (r_s25_gc <= 20.0)
    outer_q3 = outer_all & (quads == 3)
    outer_q2 = outer_all & (quads == 2)
    outer_q4 = outer_all & (quads == 4)
    # Restricted common domains inside 10-20 kpc (Skowron radial selection)
    outer_gaia_common = outer_all & gaia_common
    outer_ext7_common = outer_all & ext_common
    # Fair common sample shared by D25, HH14_HII, and HH14_MULTI inside 10-20 kpc (N=53)
    d25_hh14_common = (
        outer_all
        & masks_pub["D25"]["joint"]
        & masks_pub["HH14_HII"]["joint"]
        & masks_pub["HH14_MULTI"]["joint"]
    )
    rng_od = np.random.default_rng(BOOT_SEED + 101)

    for reg_name, rmask, allowed_mids in [
        ("outer_10_20_all", outer_all, EXTENDED_COMPARISON_MODELS),
        ("outer_10_20_Q3", outer_q3, EXTENDED_COMPARISON_MODELS),
        ("outer_10_20_Q2", outer_q2, EXTENDED_COMPARISON_MODELS),
        ("outer_10_20_Q4", outer_q4, EXTENDED_COMPARISON_MODELS),
        ("outer_10_20_gaia5_common", outer_gaia_common, GAIA_COMPARISON_MODELS),
        ("outer_10_20_all7_common", outer_ext7_common, EXTENDED_COMPARISON_MODELS),
        ("outer_10_20_D25_HH14_common", d25_hh14_common, ["D25", "HH14_HII", "HH14_MULTI"]),
    ]:
        for mid in allowed_mids:
            elig = rmask & masks_pub[mid]["joint"]
            nearest_dr4 = pd.Series(det_dr4[mid]["nearest_arm_native"][elig]).value_counts() if elig.any() else pd.Series(dtype=int)
            top_arm = f"{nearest_dr4.index[0]} ({int(nearest_dr4.iloc[0])}/{int(elig.sum())})" if len(nearest_dr4) else "none"
            # Compute 10,000-draw paired bootstrap 95% CI on median(Delta r_i) for key common-sample regions
            ci_lo = np.nan
            ci_hi = np.nan
            if reg_name in {"outer_10_20_D25_HH14_common", "outer_10_20_gaia5_common", "outer_10_20_all7_common"} and int(elig.sum()) >= 5:
                dr_sub = res_dr4[mid][elig] - res_s25[mid][elig]
                idx_b = rng_od.integers(0, len(dr_sub), size=(10_000, len(dr_sub)))
                b_med = np.median(dr_sub[idx_b], axis=1)
                ci_lo = float(np.percentile(b_med, 2.5))
                ci_hi = float(np.percentile(b_med, 97.5))
            outer_rows.append(summarize_residuals_pair(
                res_s25[mid][elig], res_dr4[mid][elig], int(rmask.sum()),
                extra={
                    "region": reg_name,
                    "model_id": mid,
                    "n_region_total": int(rmask.sum()),
                    "med_delta_r_ci_lo": ci_lo,
                    "med_delta_r_ci_hi": ci_hi,
                    "dominant_nearest_arm_dr4": top_arm,
                },
            ))
    df_outer = pd.DataFrame(outer_rows)

    # 7b. Common-domain R19 ∩ X23 comparison (published_full, N=515)
    rx_common = masks_pub["R19"]["joint"] & masks_pub["X23"]["joint"]
    rx_s25_diff = res_s25["R19"][rx_common] - res_s25["X23"][rx_common]
    rx_dr4_diff = res_dr4["R19"][rx_common] - res_dr4["X23"][rx_common]
    r19_x23_common_stats = {
        "n_common": int(rx_common.sum()),
        "r19_s25_med_pc": float(1000.0 * np.median(res_s25["R19"][rx_common])),
        "r19_dr4_med_pc": float(1000.0 * np.median(res_dr4["R19"][rx_common])),
        "r19_med_delta_r_pc": float(1000.0 * np.median(res_dr4["R19"][rx_common] - res_s25["R19"][rx_common])),
        "x23_s25_med_pc": float(1000.0 * np.median(res_s25["X23"][rx_common])),
        "x23_dr4_med_pc": float(1000.0 * np.median(res_dr4["X23"][rx_common])),
        "x23_med_delta_r_pc": float(1000.0 * np.median(res_dr4["X23"][rx_common] - res_s25["X23"][rx_common])),
        "diff_of_med_r19_minus_x23_s25_pc": float(1000.0 * (np.median(res_s25["R19"][rx_common]) - np.median(res_s25["X23"][rx_common]))),
        "diff_of_med_r19_minus_x23_dr4_pc": float(1000.0 * (np.median(res_dr4["R19"][rx_common]) - np.median(res_dr4["X23"][rx_common]))),
        "med_paired_r19_minus_x23_s25_pc": float(1000.0 * np.median(rx_s25_diff)),
        "med_paired_r19_minus_x23_dr4_pc": float(1000.0 * np.median(rx_dr4_diff)),
    }

    # 8. Monte Carlo 10,000-realization distance propagation (Section 10.1)
    df_mc = run_monte_carlo_distance_propagation(
        df_paired, models_dict, masks_pub, scope="published_full", n_realizations=n_mc, solar_radius_kpc=solar_radius_kpc
    )

    # 9. Comprehensive sensitivity matrix (Sections 7.2, 8.5, 10.3)
    sens_rows = []
    age_mask = (df_paired["Age"].to_numpy(dtype=float) >= 20.0) & (df_paired["Age"].to_numpy(dtype=float) <= 60.0)
    red_mask = df_paired["color_excess_mag"].to_numpy(dtype=float) <= 2.5
    fmode_mask = df_paired["Mode"].astype(str).str.upper().str.strip().isin({"F", "DCEP_F", "FUNDAMENTAL"}).to_numpy()

    for sub_name, smask in [
        ("age_20_60_Myr", age_mask),
        ("low_reddening_E_le_2.5", red_mask),
        ("fundamental_mode_only", fmode_mask),
    ]:
        for mid in EXTENDED_COMPARISON_MODELS:
            elig = smask & masks_pub[mid]["joint"]
            sens_rows.append(summarize_residuals_pair(
                res_s25[mid][elig], res_dr4[mid][elig], int(smask.sum()),
                extra={"sensitivity_axis": "stellar_selection", "variant": sub_name, "model_id": mid},
            ))

    # Full Skowron 983 young sample (coverage / S25-only baseline)
    xs983 = df_s25_young_983["x_kpc"].to_numpy(dtype=float)
    ys983 = df_s25_young_983["y_kpc"].to_numpy(dtype=float)
    for mid in EXTENDED_COMPARISON_MODELS:
        segs = select_segments_by_scope(models_dict[mid], "published_full")
        m983 = evaluate_model_domain_mask(mid, xs983, ys983, scope="published_full", solar_radius_kpc=solar_radius_kpc)
        d983 = compute_point_to_model_distances(xs983[m983], ys983[m983], segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc, return_details=False)["distance_kpc"]
        sens_rows.append(summarize_residuals_pair(
            d983, d983, len(df_s25_young_983),
            extra={"sensitivity_axis": "secondary_catalog", "variant": "S25_young_983_baseline", "model_id": mid},
        ))

    # Expanded B5 masers (N=219) complementary tracer comparison
    xm = df_masers_219["x_kpc"].to_numpy(dtype=float)
    ym = df_masers_219["y_kpc"].to_numpy(dtype=float)
    for mid in EXTENDED_COMPARISON_MODELS:
        segs = select_segments_by_scope(models_dict[mid], "published_full")
        mm = evaluate_model_domain_mask(mid, xm, ym, scope="published_full", solar_radius_kpc=solar_radius_kpc)
        dm = compute_point_to_model_distances(xm[mm], ym[mm], segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc, return_details=False)["distance_kpc"]
        sens_rows.append(summarize_residuals_pair(
            dm, dm, len(df_masers_219),
            extra={"sensitivity_axis": "secondary_catalog", "variant": "B5_masers_219", "model_id": mid},
        ))

    # Model parameter variants (Sun M1a/M1b/M2a/M2b_CONT; HH14 R85; LIN26_NEW secondary diagnostic)
    for v_axis, v_key, base_mid in [
        ("sun_variant", "S24_M1a", "S24"),
        ("sun_variant", "S24_M1b", "S24"),
        ("sun_variant", "S24_M2a", "S24"),
        ("sun_variant", "S24_M2b_CONT", "S24"),
        ("hh14_rotation_variant", "HH14_HII_R85", "HH14_HII"),
        ("hh14_rotation_variant", "HH14_MULTI_R85", "HH14_MULTI"),
        ("secondary_diagnostic_non_independent", "LIN26_NEW", "LIN26_NEW"),
    ]:
        segs = select_segments_by_scope(models_dict[v_key], "published_extended" if v_key == "S24_M2b_CONT" else "published_full")
        m_s = evaluate_model_domain_mask(v_key, xs, ys, scope="published_full", solar_radius_kpc=solar_radius_kpc)
        m_d = evaluate_model_domain_mask(v_key, xd, yd, scope="published_full", solar_radius_kpc=solar_radius_kpc)
        elig = m_s & m_d
        ds_v = compute_point_to_model_distances(xs[elig], ys[elig], segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc, return_details=False)["distance_kpc"]
        dd_v = compute_point_to_model_distances(xd[elig], yd[elig], segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc, return_details=False)["distance_kpc"]
        sens_rows.append(summarize_residuals_pair(
            ds_v, dd_v, n_tot,
            extra={"sensitivity_axis": v_axis, "variant": v_key, "model_id": base_mid},
        ))

    # Scope sensitivity: primary_fitted vs published_extended vs with_extrapolation
    for sc in ("primary_fitted", "published_extended", "with_extrapolation"):
        for mid in EXTENDED_COMPARISON_MODELS:
            segs = select_segments_by_scope(models_dict[mid], sc)
            m_s = evaluate_model_domain_mask(mid, xs, ys, scope=sc, solar_radius_kpc=solar_radius_kpc)
            m_d = evaluate_model_domain_mask(mid, xd, yd, scope=sc, solar_radius_kpc=solar_radius_kpc)
            elig = m_s & m_d
            ds_v = compute_point_to_model_distances(xs[elig], ys[elig], segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc, return_details=False)["distance_kpc"]
            dd_v = compute_point_to_model_distances(xd[elig], yd[elig], segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc, return_details=False)["distance_kpc"]
            sens_rows.append(summarize_residuals_pair(
                ds_v, dd_v, n_tot,
                extra={"sensitivity_axis": "constraint_scope", "variant": sc, "model_id": mid},
            ))

    # Coordinate harmonization sensitivity: native vs harmonized vs radially rescaled
    for fmode in ("native", "harmonized", "rescaled"):
        for mid in EXTENDED_COMPARISON_MODELS:
            segs = select_segments_by_scope(models_dict[mid], "published_full")
            elig = masks_pub[mid]["joint"]
            ds_v = compute_point_to_model_distances(xs[elig], ys[elig], segs, frame_mode=fmode, target_r_sun_kpc=solar_radius_kpc, return_details=False)["distance_kpc"]
            dd_v = compute_point_to_model_distances(xd[elig], yd[elig], segs, frame_mode=fmode, target_r_sun_kpc=solar_radius_kpc, return_details=False)["distance_kpc"]
            sens_rows.append(summarize_residuals_pair(
                ds_v, dd_v, n_tot,
                extra={"sensitivity_axis": "coordinate_frame", "variant": fmode, "model_id": mid},
            ))

    df_sensitivity = pd.DataFrame(sens_rows)

    # 10. Exact B6 Reid-Xu Q1 reproduction check (Section 13 acceptance criterion)
    q1 = quads == 1
    r19_q1_segs = select_segments_by_scope(models_dict["R19"], "primary_fitted")
    x23_q1_segs = select_segments_by_scope(models_dict["X23"], "primary_fitted")
    b6_repro = {
        "n_q1": int(q1.sum()),
        "s25_med_r19_pc": float(1000.0 * np.median(compute_point_to_model_distances(xs[q1], ys[q1], r19_q1_segs, return_details=False)["distance_kpc"])),
        "s25_med_x23_pc": float(1000.0 * np.median(compute_point_to_model_distances(xs[q1], ys[q1], x23_q1_segs, return_details=False)["distance_kpc"])),
        "dr4_med_r19_pc": float(1000.0 * np.median(compute_point_to_model_distances(xd[q1], yd[q1], r19_q1_segs, return_details=False)["distance_kpc"])),
        "dr4_med_x23_pc": float(1000.0 * np.median(compute_point_to_model_distances(xd[q1], yd[q1], x23_q1_segs, return_details=False)["distance_kpc"])),
    }

    # 10b. Verify cKDTree nearest-vertex vs exact segment projection error on N=789 DR4 positions
    mc_vertex_err: dict[str, dict[str, float]] = {}
    for mid in EXTENDED_COMPARISON_MODELS:
        segs = select_segments_by_scope(models_dict[mid], "published_full")
        d_vert = compute_fast_mc_distances(xd[:, None], yd[:, None], segs, frame_mode="harmonized", target_r_sun_kpc=solar_radius_kpc)[:, 0]
        ad = np.abs(d_vert - res_dr4[mid])
        mc_vertex_err[mid] = {
            "median_abs_diff_kpc": float(np.median(ad)),
            "p99_abs_diff_kpc": float(np.percentile(ad, 99.0)),
            "max_abs_diff_kpc": float(np.max(ad)),
        }

    # 10c. Coordinate-frame max spread across native/harmonized/rescaled (DR4 median)
    cf = df_sensitivity[df_sensitivity["sensitivity_axis"] == "coordinate_frame"]
    frame_spread_kpc = {
        mid: float(cf[cf["model_id"] == mid]["dr4_median_kpc"].max() - cf[cf["model_id"] == mid]["dr4_median_kpc"].min())
        for mid in EXTENDED_COMPARISON_MODELS
    }

    # 11. DoG density maps (Section 9.1 — standard 0.5/3.0 kpc + sensitivity scales)
    dog_s25 = compute_dog_density_map(xs, ys, grid_n=400, extent_kpc=22.0, sigma1_kpc=0.5, sigma2_kpc=3.0)
    dog_dr4 = compute_dog_density_map(xd, yd, grid_n=400, extent_kpc=22.0, sigma1_kpc=0.5, sigma2_kpc=3.0)
    dog_sens = {
        "sigma_075_300": compute_dog_density_map(xd, yd, grid_n=400, extent_kpc=22.0, sigma1_kpc=0.75, sigma2_kpc=3.0),
        "sigma_050_200": compute_dog_density_map(xd, yd, grid_n=400, extent_kpc=22.0, sigma1_kpc=0.5, sigma2_kpc=2.0),
    }

    return {
        "tables": {
            "model_coverage": df_coverage,
            "pairwise_common_support": df_pairwise_support,
            "cepheid_model_residuals": df_cepheid_residuals,
            "paired_residual_changes": df_paired_changes,
            "model_comparison_summary": df_summary,
            "quadrant_comparison": df_quad,
            "radial_comparison": df_radial,
            "outer_disk_comparison": df_outer,
            "monte_carlo_summary": df_mc,
            "sensitivity_summary": df_sensitivity,
        },
        "masks_pub": masks_pub,
        "masks_ext": masks_ext,
        "res_s25": res_s25,
        "res_dr4": res_dr4,
        "b6_repro_q1": b6_repro,
        "r19_x23_common": r19_x23_common_stats,
        "common_domain_counts": {
            "all_gaia_5_total": int(gaia_common.sum()),
            "all_gaia_5_10_20": int((gaia_common & outer_all).sum()),
            "all_gaia_5_lt_10": int((gaia_common & (r_s25_gc < 10.0)).sum()),
            "all_ext7_total": int(ext_common.sum()),
            "all_ext7_10_20": int((ext_common & outer_all).sum()),
            "all_ext7_lt_10": int((ext_common & (r_s25_gc < 10.0)).sum()),
            "d25_hh14_10_20": int(d25_hh14_common.sum()),
        },
        "mc_vertex_vs_segment": mc_vertex_err,
        "frame_spread_kpc": frame_spread_kpc,
        "n_radial_bin_migrated": n_migrated_total,
        "dog_s25": dog_s25,
        "dog_dr4": dog_dr4,
        "dog_sens": dog_sens,
        "subsample_counts": {
            "paired_total": int(n_tot),
            "age_20_60": int(age_mask.sum()),
            "low_reddening_le_2.5": int(red_mask.sum()),
            "fundamental_mode": int(fmode_mask.sum()),
            "s25_young_983": int(len(df_s25_young_983)),
            "b5_masers_219": int(len(df_masers_219)),
        },
    }

