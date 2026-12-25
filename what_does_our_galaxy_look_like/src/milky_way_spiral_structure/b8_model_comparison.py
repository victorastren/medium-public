"""Experiment B8: Extended quantitative model comparison, dual metrics, bootstrap, and non-regression.

Compares 10 primary models (7 preserved B7 + TC93, CG21, L26_NEW), 4 Lin (2026a) age variants,
and 3 historical benchmarks (V95, D00_NIR, LEM22) on harmonized S25 vs. Gaia DR4 Cepheid positions
without modifying any existing A-B7 module or dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .b8_catalog_matching import build_model_catalog_independence_table, build_sample_reconciliation
from .b8_lin_reproduction import (
    build_published_width_map,
    compute_supported_arm_fraction,
    evaluate_lin_metrics_for_sample,
    published_lin_benchmarks,
    select_lin_major_segments,
)
from .b8_spiral_models import (
    B8_ALL_MODELS,
    B8_HISTORICAL_BENCHMARKS,
    B8_LIN_AGE_VARIANTS,
    B8_MODEL_LABELS,
    B8_PRIMARY_MODELS,
)
from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_cartesian_to_polar,
)
from .extended_model_comparison import (
    BOOT_SEED,
    compute_fast_mc_distances,
    compute_point_to_model_distances,
    summarize_residuals_pair,
)
from .extended_spiral_models import (
    EXTENDED_COMPARISON_MODELS,
    GAIA_COMPARISON_MODELS,
    ExtendedSpiralSegment,
    select_segments_by_scope,
)
from .spiral_model_domains import evaluate_model_domain_mask

B8_RADIAL_BINS: list[tuple[str, float, float]] = [
    ("<8.122 kpc", 0.0, 8.122),
    ("8.122-10 kpc", 8.122, 10.0),
    ("10-15 kpc", 10.0, 15.0),
    ("15-20 kpc", 15.0, 20.0),
    ("10-20 kpc", 10.0, 20.0),
    (">20 kpc", 20.0, 1e9),
]

B8_BOOT_DRAWS = 10_000


def evaluate_b8_domain_mask(
    model_id: str,
    x_kpc: np.ndarray,
    y_kpc: np.ndarray,
    scope: str = "published_full",
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> np.ndarray:
    """Boolean domain eligibility mask for every B8 model (delegates B7 models unmodified)."""
    if model_id in EXTENDED_COMPARISON_MODELS:
        return evaluate_model_domain_mask(
            model_id, x_kpc, y_kpc, scope=scope, solar_radius_kpc=solar_radius_kpc
        )

    x = np.asarray(x_kpc, dtype=float)
    y = np.asarray(y_kpc, dtype=float)
    r_gc, beta_deg = galactocentric_cartesian_to_polar(x, y)
    valid = np.isfinite(x) & np.isfinite(y)

    if model_id == "TC93":
        # Taylor & Cordes (1993) Table 1 cubic-spline arm anchor radial envelope (no extrapolation)
        return valid & (r_gc >= 3.2) & (r_gc <= 12.5)
    if model_id == "CG21":
        # Castro-Ginard et al. (2021) Table 1 bounding wedge across the 4 fitted arms
        return valid & (beta_deg >= -39.3) & (beta_deg <= 100.9) & (r_gc >= 4.0) & (r_gc <= 13.0)
    if model_id in {"L26_NEW", *B8_LIN_AGE_VARIANTS}:
        # Lin et al. (2026a) Cepheid comparison disk (all 4 quadrants, R_GC <= 16.5 kpc)
        return valid & (r_gc >= 3.0) & (r_gc <= 16.5)
    if model_id == "V95":
        # Vallée (1995) published radial ring: 3 <= R <= 13 kpc
        return valid & (r_gc >= 3.0) & (r_gc <= 13.0)
    if model_id == "D00_NIR":
        # Drimmel (2000) 2-arm NIR coordinate table radial span
        return valid & (r_gc >= 3.0) & (r_gc <= 13.5)
    if model_id == "LEM22":
        # Lemasle et al. (2022) Table 4 18 Cepheid (<150 Myr) segments radial envelope
        return valid & (r_gc >= 4.5) & (r_gc <= 17.5)

    raise ValueError(f"Unknown B8 model_id for domain mask: {model_id!r}")


def select_b8_segments(
    model_id: str,
    segments: list[ExtendedSpiralSegment],
    scope: str = "published_full",
) -> list[ExtendedSpiralSegment]:
    """Select active fitted segments (delegates B7 models to select_segments_by_scope)."""
    if model_id in EXTENDED_COMPARISON_MODELS:
        return select_segments_by_scope(segments, scope=scope)
    return [s for s in segments if s.constraint_status in {"primary_fit", "supplementary_fit", "weakly_constrained_fit"}]


def _paired_bootstrap_median(
    delta: np.ndarray,
    n_draws: int = B8_BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict[str, float]:
    """Fast vectorized paired bootstrap CI for median(delta) + two-sided sign/bootstrap p-value."""
    ok = np.isfinite(delta)
    d = delta[ok]
    n = len(d)
    if n == 0:
        return {
            "med_delta_kpc": np.nan,
            "ci95_lo_kpc": np.nan,
            "ci95_hi_kpc": np.nan,
            "boot_prob_gt_0": np.nan,
            "boot_p_two_sided": np.nan,
        }
    rng = np.random.default_rng(seed)
    # Chunk to bound peak memory
    meds = np.empty(n_draws, dtype=float)
    chunk = 1000
    for start in range(0, n_draws, chunk):
        m = min(chunk, n_draws - start)
        idx = rng.integers(0, n, size=(m, n))
        meds[start:start + m] = np.median(d[idx], axis=1)
    p_gt0 = float(np.mean(meds > 0.0))
    p_lt0 = float(np.mean(meds < 0.0))
    p_two = float(min(1.0, 2.0 * min(p_gt0, p_lt0)))
    return {
        "med_delta_kpc": float(np.median(d)),
        "ci95_lo_kpc": float(np.percentile(meds, 2.5)),
        "ci95_hi_kpc": float(np.percentile(meds, 97.5)),
        "boot_prob_gt_0": p_gt0,
        "boot_p_two_sided": p_two,
    }


def _quadrant_from_glon(glon_deg: np.ndarray) -> np.ndarray:
    l = np.mod(glon_deg, 360.0)
    return np.where(l < 90.0, "Q1", np.where(l < 180.0, "Q2", np.where(l < 270.0, "Q3", "Q4")))


def _model_total_length_kpc(segments: list[ExtendedSpiralSegment], frame_mode: str = "harmonized") -> float:
    tot = 0.0
    for s in segments:
        x, y = s.xy(frame_mode)
        if len(x) >= 2:
            tot += float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    return tot


def run_b8_full_comparison(
    base_dir: Path,
    models: dict[str, list[ExtendedSpiralSegment]],
    *,
    n_boot: int = B8_BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Execute the complete Experiment B8 statistical pipeline and return tables + diagnostics."""
    recon = build_sample_reconciliation(base_dir)
    s25_parent = recon["s25_parent"]
    b6 = recon["b6_paired"].copy()
    independence_df = build_model_catalog_independence_table()
    width_map = build_published_width_map(base_dir)

    xs = b6["x_s25_kpc"].to_numpy(dtype=float)
    ys = b6["y_s25_kpc"].to_numpy(dtype=float)
    xd = b6["x_dr4_kpc"].to_numpy(dtype=float)
    yd = b6["y_dr4_kpc"].to_numpy(dtype=float)
    r_gc_s25 = np.hypot(xs, ys)
    r_gc_dr4 = np.hypot(xd, yd)
    quad = _quadrant_from_glon(b6["glon_deg"].to_numpy(dtype=float))
    age = b6["Age"].to_numpy(dtype=float)
    color_exc = b6["color_excess_mag"].to_numpy(dtype=float)
    sig_s25 = b6["e_dist_kpc"].to_numpy(dtype=float)
    sig_dr4 = b6["d_err_sym_kpc"].to_numpy(dtype=float)
    n_b6 = len(b6)

    # Active segment lists (published_full)
    active_segs: dict[str, list[ExtendedSpiralSegment]] = {
        mid: select_b8_segments(mid, models[mid], scope="published_full")
        for mid in B8_ALL_MODELS
    }

    # Precompute exact distances & domain masks for ALL 17 models on B6 paired sample (S25 & DR4)
    masks: dict[str, dict[str, np.ndarray]] = {}
    dists_s25: dict[str, np.ndarray] = {}
    dists_dr4: dict[str, np.ndarray] = {}
    arm_s25: dict[str, np.ndarray] = {}
    arm_dr4: dict[str, np.ndarray] = {}
    ep_s25: dict[str, np.ndarray] = {}
    ep_dr4: dict[str, np.ndarray] = {}
    model_lengths: dict[str, float] = {}
    vertex_check_rows: list[dict[str, Any]] = []

    for i_m, mid in enumerate(B8_ALL_MODELS):
        segs = active_segs[mid]
        model_lengths[mid] = _model_total_length_kpc(segs, frame_mode="harmonized")
        m_s = evaluate_b8_domain_mask(mid, xs, ys, scope="published_full")
        m_d = evaluate_b8_domain_mask(mid, xd, yd, scope="published_full")
        masks[mid] = {"s25": m_s, "dr4": m_d, "joint": m_s & m_d}

        rs = compute_point_to_model_distances(xs, ys, segs, frame_mode="harmonized", return_details=True)
        rd = compute_point_to_model_distances(xd, yd, segs, frame_mode="harmonized", return_details=True)
        dists_s25[mid] = rs["distance_kpc"]
        dists_dr4[mid] = rd["distance_kpc"]
        arm_s25[mid] = rs["nearest_arm_native"]
        arm_dr4[mid] = rd["nearest_arm_native"]
        ep_s25[mid] = rs["at_endpoint"]
        ep_dr4[mid] = rd["at_endpoint"]

        # Exact segment vs nearest-vertex check (documents MC approximation precision)
        dv = compute_fast_mc_distances(xd[:, None], yd[:, None], segs, frame_mode="harmonized").ravel()
        adiff = np.abs(dv - rd["distance_kpc"])
        vertex_check_rows.append({
            "model_id": mid,
            "median_abs_diff_pc": float(np.nanmedian(adiff) * 1000.0),
            "p99_abs_diff_pc": float(np.nanpercentile(adiff, 99.0) * 1000.0),
            "max_abs_diff_pc": float(np.nanmax(adiff) * 1000.0),
        })

    # Per-star table (compact numeric columns for all 10 primary models)
    star_df = b6[["ID", "dr4_source_id", "glon_deg", "glat_deg", "dist_kpc", "d_dr4_kpc", "Age", "color_excess_mag", "x_s25_kpc", "y_s25_kpc", "x_dr4_kpc", "y_dr4_kpc"]].copy()
    star_df["r_gc_s25_kpc"] = r_gc_s25
    star_df["r_gc_dr4_kpc"] = r_gc_dr4
    star_df["quadrant"] = quad
    star_df["age_bin_l26"] = np.where((age >= 20.0) & (age <= 60.0), "20-60 Myr", "60-100 Myr")
    for mid in B8_PRIMARY_MODELS:
        star_df[f"mask_joint_{mid}"] = masks[mid]["joint"]
        star_df[f"d_s25_{mid}"] = dists_s25[mid]
        star_df[f"d_dr4_{mid}"] = dists_dr4[mid]
        star_df[f"delta_{mid}"] = dists_dr4[mid] - dists_s25[mid]
        star_df[f"ep_dr4_{mid}"] = ep_dr4[mid]

    # 1. Extended model comparison summary (all 17 models, model-specific joint domain + f_sup)
    summary_rows: list[dict[str, Any]] = []
    paired_change_rows: list[dict[str, Any]] = []
    for i_m, mid in enumerate(B8_ALL_MODELS):
        segs = active_segs[mid]
        mj = masks[mid]["joint"]
        group = (
            "primary_10" if mid in B8_PRIMARY_MODELS
            else ("lin_age_variant" if mid in B8_LIN_AGE_VARIANTS else "historical_benchmark")
        )
        sup_s = compute_supported_arm_fraction(xs[mj], ys[mj], segs, frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=0.5)
        sup_d = compute_supported_arm_fraction(xd[mj], yd[mj], segs, frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=0.5)
        # Also compute full-sample f_sup (R_GC <= 15 kpc) matching Lin et al. convention
        sup_s_all = compute_supported_arm_fraction(xs, ys, segs, frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=0.5)
        sup_d_all = compute_supported_arm_fraction(xd, yd, segs, frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=0.5)

        sr = summarize_residuals_pair(
            dists_s25[mid][mj], dists_dr4[mid][mj], n_b6,
            extra={
                "model_id": mid,
                "model_label": B8_MODEL_LABELS[mid],
                "model_group": group,
                "in_gaia_dr4_fig22": mid in GAIA_COMPARISON_MODELS,
                "total_length_kpc": round(model_lengths[mid], 3),
                "f_sup_s25_domain": sup_s["f_sup"],
                "f_sup_dr4_domain": sup_d["f_sup"],
                "f_sup_s25_all789": sup_s_all["f_sup"],
                "f_sup_dr4_all789": sup_d_all["f_sup"],
                "delta_f_sup_all789": sup_d_all["f_sup"] - sup_s_all["f_sup"],
                "eligible_length_r15_kpc": sup_d_all["total_length_kpc"],
                "frac_endpoint_dr4": float(np.mean(ep_dr4[mid][mj])) if mj.sum() else np.nan,
            },
        )
        summary_rows.append(sr)

        bs = _paired_bootstrap_median(dists_dr4[mid][mj] - dists_s25[mid][mj], n_draws=n_boot, seed=seed + i_m)
        paired_change_rows.append({
            "model_id": mid,
            "model_label": B8_MODEL_LABELS[mid],
            "model_group": group,
            "n_eligible": int(mj.sum()),
            "robust_ge_20": bool(mj.sum() >= 20),
            "s25_median_kpc": sr["s25_median_kpc"],
            "dr4_median_kpc": sr["dr4_median_kpc"],
            "diff_of_medians_kpc": sr["diff_of_medians_dr4_minus_s25_kpc"],
            "median_paired_delta_kpc": bs["med_delta_kpc"],
            "ci95_lo_kpc": bs["ci95_lo_kpc"],
            "ci95_hi_kpc": bs["ci95_hi_kpc"],
            "boot_prob_gt_0": bs["boot_prob_gt_0"],
            "boot_p_two_sided": bs["boot_p_two_sided"],
            "frac_residual_decreased": sr["frac_residual_decreased"],
            "stat_sig_p05": bool(bs["ci95_lo_kpc"] > 0.0 or bs["ci95_hi_kpc"] < 0.0) if np.isfinite(bs["ci95_lo_kpc"]) else False,
        })

    extended_summary_df = pd.DataFrame(summary_rows)
    paired_changes_df = pd.DataFrame(paired_change_rows)

    # 2. Pairwise common support + differential paired bootstrap for key model pairs
    pairwise_rows = []
    for m1 in B8_PRIMARY_MODELS:
        for m2 in B8_PRIMARY_MODELS:
            mc = masks[m1]["joint"] & masks[m2]["joint"]
            nj = int(mc.sum())
            pairwise_rows.append({
                "model_a": m1,
                "model_b": m2,
                "n_common_joint": nj,
                "frac_of_789": round(nj / n_b6, 4),
                "robust_ge_20": bool(nj >= 20),
                "med_s25_a_kpc": float(np.median(dists_s25[m1][mc])) if nj else np.nan,
                "med_dr4_a_kpc": float(np.median(dists_dr4[m1][mc])) if nj else np.nan,
                "med_s25_b_kpc": float(np.median(dists_s25[m2][mc])) if nj else np.nan,
                "med_dr4_b_kpc": float(np.median(dists_dr4[m2][mc])) if nj else np.nan,
            })
    # Add named multi-model intersection rows
    in_od = (r_gc_s25 >= 10.0) & (r_gc_s25 <= 20.0)
    g5 = np.logical_and.reduce([masks[m]["joint"] for m in GAIA_COMPARISON_MODELS])
    e7 = np.logical_and.reduce([masks[m]["joint"] for m in EXTENDED_COMPARISON_MODELS])
    e10 = np.logical_and.reduce([masks[m]["joint"] for m in B8_PRIMARY_MODELS])
    d_hh = masks["D25"]["joint"] & masks["HH14_HII"]["joint"] & masks["HH14_MULTI"]["joint"] & in_od
    d_hh_s24 = d_hh & masks["S24"]["joint"]
    l06_d_s24 = masks["L06"]["joint"] & masks["D25"]["joint"] & masks["S24"]["joint"] & in_od
    for label, arr in [
        ("ALL_GAIA_5", g5), ("ALL_GAIA_5_10_20", g5 & in_od),
        ("ALL_EXTENDED_7", e7), ("ALL_EXTENDED_7_10_20", e7 & in_od),
        ("ALL_PRIMARY_10", e10), ("ALL_PRIMARY_10_10_20", e10 & in_od),
        ("D25_HH14_10_20", d_hh), ("D25_HH14_S24_10_20", d_hh_s24),
        ("L06_D25_S24_10_20", l06_d_s24),
        ("R19_X23_COMMON", masks["R19"]["joint"] & masks["X23"]["joint"]),
    ]:
        nj = int(arr.sum())
        pairwise_rows.append({
            "model_a": label, "model_b": label,
            "n_common_joint": nj, "frac_of_789": round(nj / n_b6, 4), "robust_ge_20": bool(nj >= 20),
            "med_s25_a_kpc": np.nan, "med_dr4_a_kpc": np.nan, "med_s25_b_kpc": np.nan, "med_dr4_b_kpc": np.nan,
        })
    pairwise_df = pd.DataFrame(pairwise_rows)

    key_pairs = [
        ("D25", "HH14_HII", in_od),
        ("D25", "HH14_MULTI", in_od),
        ("R19", "X23", np.ones(n_b6, dtype=bool)),
        ("R19", "L26_NEW", np.ones(n_b6, dtype=bool)),
        ("X23", "L26_NEW", np.ones(n_b6, dtype=bool)),
        ("TC93", "R19", np.ones(n_b6, dtype=bool)),
        ("CG21", "D25", np.ones(n_b6, dtype=bool)),
        ("L06", "S24", in_od),
        ("D25", "S24", in_od),
    ]
    diff_boot_rows = []
    for k_idx, (ma, mb, reg) in enumerate(key_pairs):
        mc = masks[ma]["joint"] & masks[mb]["joint"] & reg
        da = dists_dr4[ma][mc] - dists_s25[ma][mc]
        db = dists_dr4[mb][mc] - dists_s25[mb][mc]
        bs = _paired_bootstrap_median(da - db, n_draws=n_boot, seed=seed + 100 + k_idx)
        scope_tag = "10-20 kpc (S25)" if not np.all(reg) else "all_common"
        diff_boot_rows.append({
            "model_a": ma, "model_b": mb, "region": scope_tag, "n_common": int(mc.sum()),
            "med_delta_a_kpc": float(np.median(da)) if mc.sum() else np.nan,
            "med_delta_b_kpc": float(np.median(db)) if mc.sum() else np.nan,
            "med_diff_delta_a_minus_b_kpc": bs["med_delta_kpc"],
            "ci95_lo_kpc": bs["ci95_lo_kpc"],
            "ci95_hi_kpc": bs["ci95_hi_kpc"],
            "boot_p_two_sided": bs["boot_p_two_sided"],
        })
    diff_boot_df = pd.DataFrame(diff_boot_rows)

    # 3. Lin et al. (2026a) Table 1 benchmark reproduction
    pub_lin = published_lin_benchmarks()
    lin_rows: list[dict[str, Any]] = []
    s25_sel = s25_parent[s25_parent["in_s25_selected_983"]].copy()
    l26_app = s25_parent[s25_parent["in_l26_approx_all_1000"]].copy()

    def _eval_sample(sample_label: str, sample_key: str, sx, sy, ssig, mid: str, seg_mode: str, fmode: str):
        if seg_mode == "lin_major":
            segs_use = select_lin_major_segments(mid, models[mid])
        elif seg_mode == "published_extended":
            segs_use = select_segments_by_scope(models[mid], scope="published_extended") if mid in EXTENDED_COMPARISON_MODELS else active_segs[mid]
        else:
            segs_use = active_segs[mid]
        m = evaluate_lin_metrics_for_sample(
            sx, sy, ssig, mid, segs_use, width_map, frame_mode=fmode, r_gc_max_kpc=15.0, r_sup_kpc=0.5, lam=1.0
        )
        m.update({"sample_label": sample_label, "sample_key": sample_key, "model_id": mid, "segment_mode": seg_mode, "frame_mode": fmode})
        lin_rows.append(m)

    for sample_label, df_s in [("S25_SELECTED_983", s25_sel), ("L26_APPROX_1000", l26_app)]:
        for skey, mask_s in [
            ("all", np.ones(len(df_s), dtype=bool)),
            ("A_20_60", (df_s["Age"] >= 20.0) & (df_s["Age"] <= 60.0)),
            ("B_60_100", (df_s["Age"] > 60.0) & (df_s["Age"] < 100.0)),
        ]:
            sub = df_s[mask_s]
            sx_n = sub["x_kpc"].to_numpy(dtype=float)
            sy_n = sub["y_kpc"].to_numpy(dtype=float)
            ss_n = sub["e_dist_kpc"].to_numpy(dtype=float)
            for mid in ("R19", "X23", "L26_NEW"):
                _eval_sample(sample_label, skey, sx_n, sy_n, ss_n, mid, "lin_major", "native")
                if skey == "all":
                    _eval_sample(sample_label, skey, sx_n, sy_n, ss_n, mid, "published_full", "harmonized")
                    if mid in ("R19", "X23"):
                        _eval_sample(sample_label, skey, sx_n, sy_n, ss_n, mid, "published_extended", "harmonized")

    for skey, mask_b in [
        ("all", np.ones(n_b6, dtype=bool)),
        ("A_20_60", (age >= 20.0) & (age <= 60.0)),
        ("B_60_100", (age > 60.0) & (age < 100.0)),
    ]:
        for mid in ("R19", "X23", "L26_NEW"):
            _eval_sample("B6_S25_789", skey, xs[mask_b], ys[mask_b], sig_s25[mask_b], mid, "lin_major", "harmonized")
            _eval_sample("B6_DR4_789", skey, xd[mask_b], yd[mask_b], sig_dr4[mask_b], mid, "lin_major", "harmonized")
            if skey == "all" and mid in ("R19", "X23"):
                _eval_sample("B6_S25_789", skey, xs[mask_b], ys[mask_b], sig_s25[mask_b], mid, "published_extended", "harmonized")
                _eval_sample("B6_DR4_789", skey, xd[mask_b], yd[mask_b], sig_dr4[mask_b], mid, "published_extended", "harmonized")

    lin_bench_df = pd.DataFrame(lin_rows)
    lin_bench_df = lin_bench_df.merge(
        pub_lin[["sample_key", "model_id", "pub_d_med_kpc", "pub_delta_med", "pub_chi2_norm", "pub_f1sigma", "pub_f2sigma", "pub_f3sigma", "pub_f_sup_table1", "pub_f_sup_prose", "pub_score_S"]],
        on=["sample_key", "model_id"], how="left",
    )

    # 4. Age-dependent comparison (20-60 vs 60-100 Myr in B6 paired sample)
    age_rows = []
    age_models = ["R19", "X23", "L26_NEW", "L26_R19_A", "L26_R19_B", "L26_X23_A", "L26_X23_B", "D25", "CG21", "LEM22"]
    for mid in age_models:
        segs = active_segs[mid]
        for alabel, amask in [
            ("20-60 Myr", (age >= 20.0) & (age <= 60.0)),
            ("60-100 Myr", (age > 60.0) & (age < 100.0)),
        ]:
            m_use = masks[mid]["joint"] & amask
            sup_s = compute_supported_arm_fraction(xs[m_use], ys[m_use], segs, frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=0.5)
            sup_d = compute_supported_arm_fraction(xd[m_use], yd[m_use], segs, frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=0.5)
            age_rows.append(summarize_residuals_pair(
                dists_s25[mid][m_use], dists_dr4[mid][m_use], int(amask.sum()),
                extra={
                    "model_id": mid, "age_bin": alabel,
                    "f_sup_s25": sup_s["f_sup"], "f_sup_dr4": sup_d["f_sup"],
                },
            ))
    age_df = pd.DataFrame(age_rows)

    # 5. Radial and Quadrant breakdowns (fixed S25 bins/quadrants)
    rad_rows = []
    for mid in B8_PRIMARY_MODELS:
        for blab, rlo, rhi in B8_RADIAL_BINS:
            rmask = (r_gc_s25 >= rlo) & (r_gc_s25 < rhi)
            m_use = masks[mid]["joint"] & rmask
            rad_rows.append(summarize_residuals_pair(
                dists_s25[mid][m_use], dists_dr4[mid][m_use], int(rmask.sum()),
                extra={"model_id": mid, "radial_bin": blab, "r_min_kpc": rlo, "r_max_kpc": rhi},
            ))
    rad_df = pd.DataFrame(rad_rows)

    quad_rows = []
    for mid in B8_PRIMARY_MODELS:
        for qlab in ("Q1", "Q2", "Q3", "Q4"):
            qmask = quad == qlab
            m_use = masks[mid]["joint"] & qmask
            quad_rows.append(summarize_residuals_pair(
                dists_s25[mid][m_use], dists_dr4[mid][m_use], int(qmask.sum()),
                extra={"model_id": mid, "quadrant": qlab},
            ))
    quad_df = pd.DataFrame(quad_rows)

    # 6. Outer-disk common-sample comparison (10-20 kpc fixed on S25)
    od_rows = []
    od_sets = [
        ("D25_HH14_10_20", d_hh, ["D25", "HH14_HII", "HH14_MULTI"]),
        ("D25_HH14_S24_10_20", d_hh_s24, ["D25", "HH14_HII", "HH14_MULTI", "S24"]),
        ("L06_D25_S24_10_20", l06_d_s24, ["L06", "D25", "S24"]),
        ("ALL_GAIA_5_10_20", g5 & in_od, list(GAIA_COMPARISON_MODELS)),
        ("ALL_PRIMARY_10_10_20", e10 & in_od, list(B8_PRIMARY_MODELS)),
    ]
    for s_name, s_mask, s_models in od_sets:
        for j_m, mid in enumerate(s_models):
            dr = dists_dr4[mid][s_mask] - dists_s25[mid][s_mask]
            bs = _paired_bootstrap_median(dr, n_draws=n_boot, seed=seed + 500 + j_m)
            sr = summarize_residuals_pair(
                dists_s25[mid][s_mask], dists_dr4[mid][s_mask], int(in_od.sum()),
                extra={
                    "common_set": s_name, "model_id": mid,
                    "ci95_lo_kpc": bs["ci95_lo_kpc"], "ci95_hi_kpc": bs["ci95_hi_kpc"],
                    "boot_p_two_sided": bs["boot_p_two_sided"],
                },
            )
            od_rows.append(sr)
    od_df = pd.DataFrame(od_rows)

    # 7. Coverage summary across all 10 primary models (full 789 + Q1-Q4 + R_GC 10-20)
    cov_rows = []
    for mid in B8_PRIMARY_MODELS:
        mj = masks[mid]["joint"]
        cov_rows.append({
            "model_id": mid,
            "model_label": B8_MODEL_LABELS[mid],
            "total_length_kpc": round(model_lengths[mid], 3),
            "n_s25": int(masks[mid]["s25"].sum()),
            "n_dr4": int(masks[mid]["dr4"].sum()),
            "n_joint": int(mj.sum()),
            "frac_joint": round(mj.sum() / n_b6, 4),
            "n_Q1": int((mj & (quad == "Q1")).sum()),
            "n_Q2": int((mj & (quad == "Q2")).sum()),
            "n_Q3": int((mj & (quad == "Q3")).sum()),
            "n_Q4": int((mj & (quad == "Q4")).sum()),
            "n_10_20_s25": int((mj & in_od).sum()),
            "n_eligible_r15_len_kpc": round(compute_supported_arm_fraction(xd, yd, active_segs[mid], frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=0.5)["total_length_kpc"], 3),
        })
    cov_df = pd.DataFrame(cov_rows)

    # 8. Sensitivity analysis (r_sup, lambda, reddening <=2.5, coordinate frame native vs harmonized)
    sens_rows = []
    low_red = np.isfinite(color_exc) & (color_exc <= 2.5)
    for mid in ("R19", "X23", "L26_NEW", "D25", "CG21", "TC93", "L06", "S24", "HH14_HII", "HH14_MULTI"):
        segs = active_segs[mid]
        mj = masks[mid]["joint"]
        # Coordinate frame check
        rs_nat = compute_point_to_model_distances(xs, ys, segs, frame_mode="native", return_details=False)["distance_kpc"]
        rd_nat = compute_point_to_model_distances(xd, yd, segs, frame_mode="native", return_details=False)["distance_kpc"]
        sens_rows.append({
            "model_id": mid, "test_type": "coord_frame", "parameter": "native_vs_harmonized",
            "n_stars": int(mj.sum()),
            "metric_value": float(np.median(rd_nat[mj]) - np.median(dists_dr4[mid][mj])),
            "s25_median_kpc": float(np.median(rs_nat[mj])) if mj.sum() else np.nan,
            "dr4_median_kpc": float(np.median(rd_nat[mj])) if mj.sum() else np.nan,
        })
        # Low reddening <= 2.5 mag
        mr = mj & low_red
        sens_rows.append({
            "model_id": mid, "test_type": "extinction", "parameter": "E_BPRP_le_2.5",
            "n_stars": int(mr.sum()),
            "metric_value": float(np.median(dists_dr4[mid][mr] - dists_s25[mid][mr])) if mr.sum() else np.nan,
            "s25_median_kpc": float(np.median(dists_s25[mid][mr])) if mr.sum() else np.nan,
            "dr4_median_kpc": float(np.median(dists_dr4[mid][mr])) if mr.sum() else np.nan,
        })
        # Support radius sweep (DR4 positions)
        for rsup in (0.25, 0.50, 0.75, 1.00):
            fs = compute_supported_arm_fraction(xd, yd, segs, frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=rsup)["f_sup"]
            sens_rows.append({
                "model_id": mid, "test_type": "r_sup_kpc", "parameter": f"r_sup={rsup:.2f}",
                "n_stars": n_b6,
                "metric_value": fs,
                "s25_median_kpc": np.nan, "dr4_median_kpc": np.nan,
            })
        # Lambda sweep for Lin-style S (models with published widths only)
        if mid in ("R19", "X23", "L26_NEW"):
            m_use_segs = select_lin_major_segments(mid, models[mid])
            base_m = evaluate_lin_metrics_for_sample(xd, yd, sig_dr4, mid, m_use_segs, width_map, frame_mode="harmonized", r_gc_max_kpc=15.0, r_sup_kpc=0.5, lam=1.0)
            for lam in (0.0, 0.5, 1.0, 2.0):
                s_val = base_m["delta_med"] + lam * (1.0 - base_m["f_sup"])
                sens_rows.append({
                    "model_id": mid, "test_type": "lambda_weight", "parameter": f"lambda={lam:.1f}",
                    "n_stars": n_b6,
                    "metric_value": float(s_val),
                    "s25_median_kpc": np.nan, "dr4_median_kpc": float(base_m["d_med_kpc"]),
                })
    sens_df = pd.DataFrame(sens_rows)

    # 9. B6 & B7 exact non-regression benchmark checks
    # Note: B6 Q1 benchmark uses X23 maser-only primary_fitted segments (6 segs), matching B6 verbatim.
    q1 = quad == "Q1"
    x23_prim = select_b8_segments("X23", models["X23"], scope="primary_fitted")
    d_s25_x23_prim_q1 = compute_point_to_model_distances(xs[q1], ys[q1], x23_prim, frame_mode="harmonized", return_details=False)["distance_kpc"]
    d_dr4_x23_prim_q1 = compute_point_to_model_distances(xd[q1], yd[q1], x23_prim, frame_mode="harmonized", return_details=False)["distance_kpc"]
    b6_checks = [
        ("B6_Q1_S25_R19_pc", 457.84, float(np.median(dists_s25["R19"][q1]) * 1000.0), 0.15, int(q1.sum())),
        ("B6_Q1_S25_X23_maser_pc", 427.22, float(np.median(d_s25_x23_prim_q1) * 1000.0), 0.15, int(q1.sum())),
        ("B6_Q1_DR4_R19_pc", 508.43, float(np.median(dists_dr4["R19"][q1]) * 1000.0), 0.15, int(q1.sum())),
        ("B6_Q1_DR4_X23_maser_pc", 481.46, float(np.median(d_dr4_x23_prim_q1) * 1000.0), 0.15, int(q1.sum())),
    ]
    rx_m = masks["R19"]["joint"] & masks["X23"]["joint"]
    b7_checks = [
        ("B7_RX_COMMON_N", 515.0, float(rx_m.sum()), 0.0, int(rx_m.sum())),
        ("B7_RX_S25_R19_pc", 562.2, float(np.median(dists_s25["R19"][rx_m]) * 1000.0), 0.2, int(rx_m.sum())),
        ("B7_RX_S25_X23_pc", 418.9, float(np.median(dists_s25["X23"][rx_m]) * 1000.0), 0.2, int(rx_m.sum())),
        ("B7_RX_DR4_R19_pc", 592.7, float(np.median(dists_dr4["R19"][rx_m]) * 1000.0), 0.2, int(rx_m.sum())),
        ("B7_RX_DR4_X23_pc", 465.5, float(np.median(dists_dr4["X23"][rx_m]) * 1000.0), 0.2, int(rx_m.sum())),
        ("B7_D25_HH14_10_20_N", 53.0, float(d_hh.sum()), 0.0, int(d_hh.sum())),
        ("B7_D25_10_20_DELTA_pc", -24.7, float(np.median(dists_dr4["D25"][d_hh] - dists_s25["D25"][d_hh]) * 1000.0), 0.2, int(d_hh.sum())),
        ("B7_HH14_HII_10_20_DELTA_pc", 122.0, float(np.median(dists_dr4["HH14_HII"][d_hh] - dists_s25["HH14_HII"][d_hh]) * 1000.0), 0.2, int(d_hh.sum())),
        ("B7_HH14_MULTI_10_20_DELTA_pc", 138.4, float(np.median(dists_dr4["HH14_MULTI"][d_hh] - dists_s25["HH14_MULTI"][d_hh]) * 1000.0), 0.2, int(d_hh.sum())),
        ("B7_ALL_GAIA_5_N", 29.0, float(g5.sum()), 0.0, int(g5.sum())),
        ("B7_ALL_GAIA_5_10_20_N", 18.0, float((g5 & in_od).sum()), 0.0, int((g5 & in_od).sum())),
        ("B7_ALL_EXTENDED_7_N", 23.0, float(e7.sum()), 0.0, int(e7.sum())),
        ("B7_ALL_EXTENDED_7_10_20_N", 14.0, float((e7 & in_od).sum()), 0.0, int((e7 & in_od).sum())),
    ]
    bench_rows = [
        {"benchmark": nm, "expected": exp, "measured": meas, "abs_diff": abs(meas - exp), "tolerance": tol, "n": n_cnt, "passed": bool(abs(meas - exp) <= tol)}
        for nm, exp, meas, tol, n_cnt in (*b6_checks, *b7_checks)
    ]
    bench_df = pd.DataFrame(bench_rows)

    return {
        "recon": recon,
        "independence": independence_df,
        "star_table": star_df,
        "extended_summary": extended_summary_df,
        "paired_changes": paired_changes_df,
        "pairwise_support": pairwise_df,
        "differential_bootstrap": diff_boot_df,
        "lin_benchmark": lin_bench_df,
        "age_comparison": age_df,
        "radial_comparison": rad_df,
        "quadrant_comparison": quad_df,
        "outer_disk_comparison": od_df,
        "coverage": cov_df,
        "sensitivity": sens_df,
        "non_regression_benchmarks": bench_df,
        "vertex_vs_segment": pd.DataFrame(vertex_check_rows),
        "masks": masks,
        "dists_s25": dists_s25,
        "dists_dr4": dists_dr4,
        "active_segs": active_segs,
        "b6": b6,
    }
