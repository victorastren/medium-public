"""Experiment B9: Scientific impact on Experiments B7 and B8, mandatory benchmarks, and bootstrap sensitivity.

Evaluates ORIGINAL_NATIVE, B7_B8_EXISTING, SPIRALMAP, and GAIA_FIG22 geometries on the EXACT
preserved 789-Cepheid paired sample (never modifying B6/B7/B8 files), reporting:
  - Fixed-domain AND revised-domain comparisons
  - Separate median(Delta s_i) vs. median(s_DR4) - median(s_S25)
  - 10,000 paired bootstrap draws with IDENTICAL star indices across variants
  - Separate propagation of Figure 22 digitization uncertainty (distinct from stellar distance uncertainty)
  - All Section 11 mandatory benchmarks (N=53 outer disk, 29/18/23/14 common domains, 515 Reid-Xu, 10 B8 models)
  - Section 12 materiality flags & Section 16 article claim verdicts
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .b8_model_comparison import evaluate_b8_domain_mask, run_b8_full_comparison
from .b8_spiral_models import B8_PRIMARY_MODELS, build_all_b8_models
from .b9_independent_models import (
    COMMON_R_SUN_KPC,
    IndependentArmSegment,
    build_independent_d25,
    build_independent_hh14,
    build_independent_s24,
)
from .extended_model_comparison import BOOT_SEED, compute_point_to_model_distances
from .extended_spiral_models import (
    EXTENDED_COMPARISON_MODELS,
    GAIA_COMPARISON_MODELS,
    ExtendedSpiralSegment,
    select_segments_by_scope,
)
from .spiral_model_domains import evaluate_model_domain_mask

B9_BOOT_DRAWS = 10_000
B9_DIG_DRAWS = 400
B9_DIG_SEED = 20261229


def _as_extended_segments(segs: list[IndependentArmSegment]) -> list[ExtendedSpiralSegment]:
    """Adapt IndependentArmSegment into ExtendedSpiralSegment strictly for exact point-to-segment distance."""
    out: list[ExtendedSpiralSegment] = []
    for s in segs:
        out.append(ExtendedSpiralSegment(
            model_id=s.model_id,
            variant_id=s.variant,
            arm_id_native=s.arm_id_native,
            arm_id_canonical=s.arm_id_canonical,
            segment_id=s.segment_id,
            geometry_origin="b9_independent",
            constraint_status="primary_fit",
            native_r_sun_kpc=s.native_r_sun_kpc,
            native_rotation_model=s.source_table,
            azimuth_min_deg=float(np.min(s.theta_fig22_deg)) if len(s.theta_fig22_deg) else 0.0,
            azimuth_max_deg=float(np.max(s.theta_fig22_deg)) if len(s.theta_fig22_deg) else 0.0,
            source_reference=s.source_table,
            gaia_variant_status=s.variant,
            x_native_kpc=s.x_art_native_kpc,
            y_native_kpc=s.y_art_native_kpc,
            x_harmonized_kpc=s.x_art_harm_kpc,
            y_harmonized_kpc=s.y_art_harm_kpc,
            notes=s.notes,
        ))
    return out


def _eval_pair_distances(
    xs: np.ndarray,
    ys: np.ndarray,
    xd: np.ndarray,
    yd: np.ndarray,
    segs: list[IndependentArmSegment] | list[ExtendedSpiralSegment],
    frame_mode: str = "harmonized",
) -> tuple[np.ndarray, np.ndarray]:
    use_segs = _as_extended_segments(segs) if (segs and isinstance(segs[0], IndependentArmSegment)) else segs
    rs = compute_point_to_model_distances(xs, ys, use_segs, frame_mode=frame_mode, return_details=False)["distance_kpc"]
    rd = compute_point_to_model_distances(xd, yd, use_segs, frame_mode=frame_mode, return_details=False)["distance_kpc"]
    return rs, rd


def _paired_bootstrap_with_indices(
    delta_var: np.ndarray,
    delta_ref: np.ndarray,
    idx_mat: np.ndarray,
) -> dict[str, float]:
    """Compute bootstrap stats using IDENTICAL resampled star indices across variants."""
    med_v = np.median(delta_var[idx_mat], axis=1)
    med_r = np.median(delta_ref[idx_mat], axis=1)
    diff = med_v - med_r
    return {
        "med_delta_kpc": float(np.median(delta_var)),
        "ci95_lo_kpc": float(np.percentile(med_v, 2.5)),
        "ci95_hi_kpc": float(np.percentile(med_v, 97.5)),
        "excludes_zero": bool(np.percentile(med_v, 2.5) > 0.0 or np.percentile(med_v, 97.5) < 0.0),
        "delta_M_vs_orig_kpc": float(np.median(delta_var) - np.median(delta_ref)),
        "delta_M_ci95_lo_kpc": float(np.percentile(diff, 2.5)),
        "delta_M_ci95_hi_kpc": float(np.percentile(diff, 97.5)),
    }


def _make_boot_indices(n: int, n_draws: int = B9_BOOT_DRAWS, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_draws, n), dtype=np.int32)


def _propagate_fig22_digitization_uncertainty(
    xs: np.ndarray,
    ys: np.ndarray,
    xd: np.ndarray,
    yd: np.ndarray,
    fig22_segs: list[IndependentArmSegment],
    unc_df: pd.DataFrame,
    model_id: str,
    n_draws: int = B9_DIG_DRAWS,
    seed: int = B9_DIG_SEED,
) -> dict[str, float]:
    """Propagate Figure 22 radial digitization uncertainty separately from stellar distance uncertainty."""
    if len(xs) == 0 or not fig22_segs:
        return {"dig_med_delta_std_kpc": np.nan, "dig_med_delta_p025_kpc": np.nan, "dig_med_delta_p975_kpc": np.nan}
    rng = np.random.default_rng(seed)
    # Build per-arm sigma lookup
    sig_map = {}
    for _, r in unc_df[unc_df["model_id"] == model_id].iterrows():
        sig_map[str(r["arm_fig22"])] = float(r["sigma_total_kpc"])

    meds = np.empty(n_draws, dtype=float)
    for k in range(n_draws):
        pert_segs: list[IndependentArmSegment] = []
        for seg in fig22_segs:
            sig = sig_map.get(seg.arm_id_native, 0.08)
            # Correlated global radial offset + smooth local radial jitter per arm
            dr_global = rng.normal(0.0, 0.7 * sig)
            dr_slope = rng.normal(0.0, 0.5 * sig)
            th_rad = np.deg2rad(seg.theta_fig22_deg)
            t_norm = np.linspace(-1.0, 1.0, len(th_rad))
            r_p = np.clip(seg.r_native_kpc + dr_global + dr_slope * t_norm, 0.5, 22.0)
            x_p = -r_p * np.sin(th_rad)
            y_p = r_p * np.cos(th_rad)
            pert_segs.append(IndependentArmSegment(
                model_id=seg.model_id, variant="GAIA_FIG22_PERT", arm_id_native=seg.arm_id_native,
                arm_id_canonical=seg.arm_id_canonical, segment_id=seg.segment_id,
                constraint_category="fig22_digitized", native_r_sun_kpc=seg.native_r_sun_kpc,
                theta_fig22_deg=seg.theta_fig22_deg, r_native_kpc=r_p,
                x_art_native_kpc=x_p, y_art_native_kpc=y_p, x_art_harm_kpc=x_p, y_art_harm_kpc=y_p,
                pitch_analytic_deg=seg.pitch_analytic_deg, source_table=seg.source_table,
            ))
        rs, rd = _eval_pair_distances(xs, ys, xd, yd, pert_segs, frame_mode="harmonized")
        meds[k] = float(np.median(rd - rs))

    return {
        "dig_med_delta_std_kpc": float(np.std(meds)),
        "dig_med_delta_p025_kpc": float(np.percentile(meds, 2.5)),
        "dig_med_delta_p975_kpc": float(np.percentile(meds, 97.5)),
    }


def run_b9_scientific_impact(
    base_dir: Path,
    ind_models: dict[str, list[IndependentArmSegment]],
    sm_models: dict[str, list[IndependentArmSegment]],
    fig22_dig: dict[str, Any],
    *,
    n_boot: int = B9_BOOT_DRAWS,
    n_dig: int = B9_DIG_DRAWS,
) -> dict[str, Any]:
    """Quantify impact of all alternative geometries on B7 & B8 benchmarks with materiality flags."""
    # Reproduce exact B8 & B7 benchmarks using unmodified existing code
    b8_models = build_all_b8_models(base_dir)
    b8_comp = run_b8_full_comparison(base_dir, b8_models, n_boot=n_boot, seed=BOOT_SEED)
    b6 = b8_comp["b6"]
    xs = b6["x_s25_kpc"].to_numpy(dtype=float)
    ys = b6["y_s25_kpc"].to_numpy(dtype=float)
    xd = b6["x_dr4_kpc"].to_numpy(dtype=float)
    yd = b6["y_dr4_kpc"].to_numpy(dtype=float)
    r_gc_s25 = np.hypot(xs, ys)
    r_gc_dr4 = np.hypot(xd, yd)
    in_od = (r_gc_s25 >= 10.0) & (r_gc_s25 <= 20.0)
    masks_b8 = b8_comp["masks"]

    # Build complete dictionary of geometry variants for the 5 Gaia models
    fig22_segs = fig22_dig["segments_by_model"]
    unc_df = fig22_dig["uncertainties_df"]

    variants_by_model: dict[str, dict[str, Any]] = {
        "L06": {
            "B7_B8_EXISTING": select_segments_by_scope(b8_models["L06"], scope="published_full"),
            "ORIGINAL_NATIVE": ind_models["L06"],
            "SPIRALMAP": sm_models["L06"],
            "GAIA_FIG22": fig22_segs["L06"],
        },
        "HH14_HII": {
            "B7_B8_EXISTING": select_segments_by_scope(b8_models["HH14_HII"], scope="published_full"),
            "ORIGINAL_NATIVE": ind_models["HH14_HII"],
            "ORIGINAL_NO_LOCAL": build_independent_hh14("HII_R83", include_local=False),
            "ORIGINAL_R85": build_independent_hh14("HII_R85", include_local=True),
            "SPIRALMAP": sm_models["HH14_HII"],
            "GAIA_FIG22": fig22_segs["HH14_HII"],
        },
        "HH14_MULTI": {
            "B7_B8_EXISTING": select_segments_by_scope(b8_models["HH14_MULTI"], scope="published_full"),
            "ORIGINAL_NATIVE": ind_models["HH14_MULTI"],
            "ORIGINAL_R85": build_independent_hh14("MULTI_R85", include_local=True),
            "SPIRALMAP": sm_models["HH14_MULTI"],
            "GAIA_FIG22": fig22_segs["HH14_MULTI"],
        },
        "S24": {
            "B7_B8_EXISTING": select_segments_by_scope(b8_models["S24"], scope="published_full"),
            "ORIGINAL_NATIVE": ind_models["S24"],
            "ORIGINAL_M1a": build_independent_s24("M1a"),
            "ORIGINAL_M1b": build_independent_s24("M1b"),
            "ORIGINAL_M2a": build_independent_s24("M2a"),
            "GAIA_FIG22": fig22_segs["S24"],
        },
        "D25": {
            "B7_B8_EXISTING": select_segments_by_scope(b8_models["D25"], scope="published_full"),
            "ORIGINAL_NATIVE": ind_models["D25"],
            "ORIGINAL_EXTRAP": build_independent_d25(extrapolate=True),
            "SPIRALMAP": sm_models["D25"],
            "SPIRALMAP_EXTRAP": sm_models["D25_EXTRAP"],
            "GAIA_FIG22": fig22_segs["D25"],
        },
    }

    # --- 1. Fixed-domain & revised-domain comparison for all 5 Gaia models ---
    b7_bench_rows: list[dict[str, Any]] = []
    boot_sens_rows: list[dict[str, Any]] = []

    for m_idx, mid in enumerate(GAIA_COMPARISON_MODELS):
        m_fixed = masks_b8[mid]["joint"]
        n_fixed = int(m_fixed.sum())
        idx_fixed = _make_boot_indices(n_fixed, n_draws=n_boot, seed=BOOT_SEED + m_idx)

        # Reference: ORIGINAL_NATIVE on fixed domain
        rs_orig, rd_orig = _eval_pair_distances(xs[m_fixed], ys[m_fixed], xd[m_fixed], yd[m_fixed], variants_by_model[mid]["ORIGINAL_NATIVE"])
        d_orig = rd_orig - rs_orig
        bs_orig = _paired_bootstrap_with_indices(d_orig, d_orig, idx_fixed)

        for vname, vsegs in variants_by_model[mid].items():
            # A. Fixed-domain evaluation
            rs_v, rd_v = _eval_pair_distances(xs[m_fixed], ys[m_fixed], xd[m_fixed], yd[m_fixed], vsegs)
            d_v = rd_v - rs_v
            bs_v = _paired_bootstrap_with_indices(d_v, d_orig, idx_fixed)

            dig_unc = (
                _propagate_fig22_digitization_uncertainty(
                    xs[m_fixed], ys[m_fixed], xd[m_fixed], yd[m_fixed], vsegs, unc_df, mid, n_draws=n_dig
                )
                if vname == "GAIA_FIG22"
                else {"dig_med_delta_std_kpc": np.nan, "dig_med_delta_p025_kpc": np.nan, "dig_med_delta_p975_kpc": np.nan}
            )

            # Materiality flags (Section 12)
            sign_rev = (np.sign(bs_v["med_delta_kpc"]) != np.sign(bs_orig["med_delta_kpc"])) and (abs(bs_v["med_delta_kpc"]) > 1e-4)
            sig_change = (bs_v["excludes_zero"] != bs_orig["excludes_zero"])
            shift_ge_50pc = abs(bs_v["delta_M_vs_orig_kpc"]) >= 0.050

            b7_bench_rows.append({
                "model_id": mid,
                "variant": vname,
                "domain_mode": "fixed_b7_domain",
                "n_eligible": n_fixed,
                "delta_n_pct": 0.0,
                "s25_median_kpc": float(np.median(rs_v)),
                "dr4_median_kpc": float(np.median(rd_v)),
                "diff_of_medians_kpc": float(np.median(rd_v) - np.median(rs_v)),
                "median_paired_delta_kpc": bs_v["med_delta_kpc"],
                "ci95_lo_kpc": bs_v["ci95_lo_kpc"],
                "ci95_hi_kpc": bs_v["ci95_hi_kpc"],
                "excludes_zero": bs_v["excludes_zero"],
                "delta_M_vs_orig_kpc": bs_v["delta_M_vs_orig_kpc"],
                "delta_M_ci95_lo_kpc": bs_v["delta_M_ci95_lo_kpc"],
                "delta_M_ci95_hi_kpc": bs_v["delta_M_ci95_hi_kpc"],
                "dig_std_kpc": dig_unc["dig_med_delta_std_kpc"],
                "flag_sign_reversal": bool(sign_rev),
                "flag_ci_zero_change": bool(sig_change),
                "flag_shift_ge_50pc": bool(shift_ge_50pc),
                "flag_n_change_ge_5pct": False,
                "material_review_flag": bool(sign_rev or sig_change or shift_ge_50pc),
            })

            boot_sens_rows.append({
                "scope": "model_fixed_domain",
                "model_id": mid,
                "variant": vname,
                "n_stars": n_fixed,
                "med_delta_pc": round(bs_v["med_delta_kpc"] * 1000.0, 2),
                "ci95_lo_pc": round(bs_v["ci95_lo_kpc"] * 1000.0, 2),
                "ci95_hi_pc": round(bs_v["ci95_hi_kpc"] * 1000.0, 2),
                "delta_M_vs_orig_pc": round(bs_v["delta_M_vs_orig_kpc"] * 1000.0, 2),
                "delta_M_ci95_lo_pc": round(bs_v["delta_M_ci95_lo_kpc"] * 1000.0, 2),
                "delta_M_ci95_hi_pc": round(bs_v["delta_M_ci95_hi_kpc"] * 1000.0, 2),
                "dig_std_pc": round(dig_unc["dig_med_delta_std_kpc"] * 1000.0, 2) if np.isfinite(dig_unc["dig_med_delta_std_kpc"]) else np.nan,
            })

            # B. Revised-domain evaluation (when variant extends domain: GAIA_FIG22 -> R<=20 kpc full disk; D25_EXTRAP -> [-120,+60])
            if vname in {"GAIA_FIG22", "ORIGINAL_EXTRAP", "SPIRALMAP_EXTRAP"}:
                if vname == "GAIA_FIG22":
                    m_rev = (r_gc_s25 <= 20.0) & (r_gc_dr4 <= 20.0)
                else:
                    m_rev = evaluate_model_domain_mask("D25", xs, ys, scope="published_extended") & evaluate_model_domain_mask("D25", xd, yd, scope="published_extended")
                n_rev = int(m_rev.sum())
                idx_rev = _make_boot_indices(n_rev, n_draws=n_boot, seed=BOOT_SEED + 200 + m_idx)
                rs_r, rd_r = _eval_pair_distances(xs[m_rev], ys[m_rev], xd[m_rev], yd[m_rev], vsegs)
                d_r = rd_r - rs_r
                bs_r = _paired_bootstrap_with_indices(d_r, d_r, idx_rev)
                dn_pct = 100.0 * (n_rev - n_fixed) / max(1, n_fixed)
                b7_bench_rows.append({
                    "model_id": mid,
                    "variant": vname,
                    "domain_mode": "revised_variant_domain",
                    "n_eligible": n_rev,
                    "delta_n_pct": round(dn_pct, 2),
                    "s25_median_kpc": float(np.median(rs_r)),
                    "dr4_median_kpc": float(np.median(rd_r)),
                    "diff_of_medians_kpc": float(np.median(rd_r) - np.median(rs_r)),
                    "median_paired_delta_kpc": bs_r["med_delta_kpc"],
                    "ci95_lo_kpc": bs_r["ci95_lo_kpc"],
                    "ci95_hi_kpc": bs_r["ci95_hi_kpc"],
                    "excludes_zero": bs_r["excludes_zero"],
                    "delta_M_vs_orig_kpc": bs_r["med_delta_kpc"] - bs_orig["med_delta_kpc"],
                    "delta_M_ci95_lo_kpc": np.nan,
                    "delta_M_ci95_hi_kpc": np.nan,
                    "dig_std_kpc": np.nan,
                    "flag_sign_reversal": bool(np.sign(bs_r["med_delta_kpc"]) != np.sign(bs_orig["med_delta_kpc"])),
                    "flag_ci_zero_change": bool(bs_r["excludes_zero"] != bs_orig["excludes_zero"]),
                    "flag_shift_ge_50pc": bool(abs(bs_r["med_delta_kpc"] - bs_orig["med_delta_kpc"]) >= 0.050),
                    "flag_n_change_ge_5pct": bool(abs(dn_pct) >= 5.0),
                    "material_review_flag": True,
                })

    # --- 2. Mandatory Section 11.1: Outer-disk common sample of N=53 Cepheids (D25, HH14_HII, HH14_MULTI) ---
    m53 = masks_b8["D25"]["joint"] & masks_b8["HH14_HII"]["joint"] & masks_b8["HH14_MULTI"]["joint"] & in_od
    n53 = int(m53.sum())
    assert n53 == 53, f"Expected N=53 outer-disk benchmark, got {n53}"
    idx53 = _make_boot_indices(n53, n_draws=n_boot, seed=BOOT_SEED + 500)

    od_rows: list[dict[str, Any]] = []
    for mid in ("D25", "HH14_HII", "HH14_MULTI"):
        rs_ref, rd_ref = _eval_pair_distances(xs[m53], ys[m53], xd[m53], yd[m53], variants_by_model[mid]["ORIGINAL_NATIVE"])
        d_ref = rd_ref - rs_ref
        bs_ref = _paired_bootstrap_with_indices(d_ref, d_ref, idx53)

        for vname, vsegs in variants_by_model[mid].items():
            rs_v, rd_v = _eval_pair_distances(xs[m53], ys[m53], xd[m53], yd[m53], vsegs)
            d_v = rd_v - rs_v
            bs_v = _paired_bootstrap_with_indices(d_v, d_ref, idx53)
            dig_u = (
                _propagate_fig22_digitization_uncertainty(xs[m53], ys[m53], xd[m53], yd[m53], vsegs, unc_df, mid, n_draws=n_dig)
                if vname == "GAIA_FIG22"
                else {"dig_med_delta_std_kpc": np.nan, "dig_med_delta_p025_kpc": np.nan, "dig_med_delta_p975_kpc": np.nan}
            )
            sign_rev = (np.sign(bs_v["med_delta_kpc"]) != np.sign(bs_ref["med_delta_kpc"])) and (abs(bs_v["med_delta_kpc"]) > 1e-4)
            sig_chg = (bs_v["excludes_zero"] != bs_ref["excludes_zero"])
            sh50 = abs(bs_v["delta_M_vs_orig_kpc"]) >= 0.050

            od_rows.append({
                "model_id": mid,
                "variant": vname,
                "n_stars": n53,
                "s25_median_kpc": float(np.median(rs_v)),
                "dr4_median_kpc": float(np.median(rd_v)),
                "diff_of_medians_kpc": float(np.median(rd_v) - np.median(rs_v)),
                "median_paired_delta_kpc": bs_v["med_delta_kpc"],
                "ci95_lo_kpc": bs_v["ci95_lo_kpc"],
                "ci95_hi_kpc": bs_v["ci95_hi_kpc"],
                "excludes_zero": bs_v["excludes_zero"],
                "delta_M_vs_orig_kpc": bs_v["delta_M_vs_orig_kpc"],
                "delta_M_ci95_lo_kpc": bs_v["delta_M_ci95_lo_kpc"],
                "delta_M_ci95_hi_kpc": bs_v["delta_M_ci95_hi_kpc"],
                "dig_std_kpc": dig_u["dig_med_delta_std_kpc"],
                "flag_sign_reversal": bool(sign_rev),
                "flag_ci_zero_change": bool(sig_chg),
                "flag_shift_ge_50pc": bool(sh50),
                "material_review_flag": bool(sign_rev or sig_chg or sh50),
            })
            boot_sens_rows.append({
                "scope": "outer_disk_n53",
                "model_id": mid,
                "variant": vname,
                "n_stars": n53,
                "med_delta_pc": round(bs_v["med_delta_kpc"] * 1000.0, 2),
                "ci95_lo_pc": round(bs_v["ci95_lo_kpc"] * 1000.0, 2),
                "ci95_hi_pc": round(bs_v["ci95_hi_kpc"] * 1000.0, 2),
                "delta_M_vs_orig_pc": round(bs_v["delta_M_vs_orig_kpc"] * 1000.0, 2),
                "delta_M_ci95_lo_pc": round(bs_v["delta_M_ci95_lo_kpc"] * 1000.0, 2),
                "delta_M_ci95_hi_pc": round(bs_v["delta_M_ci95_hi_kpc"] * 1000.0, 2),
                "dig_std_pc": round(dig_u["dig_med_delta_std_kpc"] * 1000.0, 2) if np.isfinite(dig_u["dig_med_delta_std_kpc"]) else np.nan,
            })

    # --- 3. Mandatory Section 11.2: Common-domain intersections (29/18/23/14) ---
    g5 = np.logical_and.reduce([masks_b8[m]["joint"] for m in GAIA_COMPARISON_MODELS])
    e7 = np.logical_and.reduce([masks_b8[m]["joint"] for m in EXTENDED_COMPARISON_MODELS])
    rx = masks_b8["R19"]["joint"] & masks_b8["X23"]["joint"]
    g5_fig22_dom = (r_gc_s25 <= 20.0) & (r_gc_dr4 <= 20.0)  # If all 5 models are extrapolated to 20 kpc like Fig. 22!

    cd_rows = [
        {"common_domain": "ALL_GAIA_5 (B7 validated domains)", "n_existing": 29, "n_reproduced": int(g5.sum()), "exact_match": int(g5.sum()) == 29, "notes": "Strict intersection of published fitting intervals across L06, HH14_HII, HH14_MULTI, S24, D25."},
        {"common_domain": "ALL_GAIA_5_10_20 (B7 validated domains)", "n_existing": 18, "n_reproduced": int((g5 & in_od).sum()), "exact_match": int((g5 & in_od).sum()) == 18, "notes": "Outer-disk 10-20 kpc (S25) subset of 29-star intersection."},
        {"common_domain": "ALL_EXTENDED_7 (B7 validated domains)", "n_existing": 23, "n_reproduced": int(e7.sum()), "exact_match": int(e7.sum()) == 23, "notes": "All seven B7 models (Gaia 5 + R19 + X23)."},
        {"common_domain": "ALL_EXTENDED_7_10_20 (B7 validated domains)", "n_existing": 14, "n_reproduced": int((e7 & in_od).sum()), "exact_match": int((e7 & in_od).sum()) == 14, "notes": "Outer-disk 10-20 kpc (S25) subset of 23-star intersection."},
        {"common_domain": "D25_HH14_10_20 (Article Fig. 5C)", "n_existing": 53, "n_reproduced": n53, "exact_match": n53 == 53, "notes": "Common outer-disk sample for Drimmel vs. Hou & Han."},
        {"common_domain": "R19_X23_COMMON (Article Fig. 5D)", "n_existing": 515, "n_reproduced": int(rx.sum()), "exact_match": int(rx.sum()) == 515, "notes": "Unchanged; neither model appears in Gaia Fig. 22."},
        {"common_domain": "PURELY_RADIAL_R_LE_20 (S25 & DR4)", "n_existing": 29, "n_reproduced": int(g5_fig22_dom.sum()), "exact_match": False, "notes": f"Purely radial selection (R_GC <= 20 kpc for both S25 & DR4; N={int(g5_fig22_dom.sum())}), NOT guaranteed observational coverage by all five models; contrasts with 29 stars inside all five published fitting domains."},
    ]

    # --- 4. Mandatory Section 11.3 & 11.4: Complete B8 10-model benchmark comparison ---
    es_b8 = b8_comp["extended_summary"]
    pc_b8 = b8_comp["paired_changes"]
    b8_rows: list[dict[str, Any]] = []
    for mid in B8_PRIMARY_MODELS:
        r_es = es_b8[es_b8["model_id"] == mid].iloc[0]
        r_pc = pc_b8[pc_b8["model_id"] == mid].iloc[0]
        if mid in ind_models:
            mj = masks_b8[mid]["joint"]
            rs_i, rd_i = _eval_pair_distances(xs[mj], ys[mj], xd[mj], yd[mj], ind_models[mid])
            ind_s25 = float(np.median(rs_i))
            ind_dr4 = float(np.median(rd_i))
            ind_delta = float(np.median(rd_i - rs_i))
            diff_impl_pc = (ind_delta - float(r_pc["median_paired_delta_kpc"])) * 1000.0
            rs_f, rd_f = _eval_pair_distances(xs[mj], ys[mj], xd[mj], yd[mj], fig22_segs[mid])
            f22_delta = float(np.median(rd_f - rs_f))
            diff_fig22_pc = (f22_delta - ind_delta) * 1000.0
            in_f22 = True
        else:
            ind_s25 = float(r_es["s25_median_kpc"])
            ind_dr4 = float(r_es["dr4_median_kpc"])
            ind_delta = float(r_pc["median_paired_delta_kpc"])
            diff_impl_pc = 0.0
            f22_delta = np.nan
            diff_fig22_pc = np.nan
            in_f22 = False
        caveat = "Non-independent: calibrated on Skowron (2025) Cepheids." if mid in {"D25", "L26_NEW"} else ("Not in Gaia Fig. 22; audited for provenance." if not in_f22 else "In Gaia Fig. 22.")
        b8_rows.append({
            "model_id": mid,
            "in_gaia_fig22": in_f22,
            "n_eligible": int(r_es["n_eligible"]),
            "b8_s25_med_kpc": float(r_es["s25_median_kpc"]),
            "b8_dr4_med_kpc": float(r_es["dr4_median_kpc"]),
            "b8_med_paired_delta_kpc": float(r_pc["median_paired_delta_kpc"]),
            "b8_ci95_lo_kpc": float(r_pc["ci95_lo_kpc"]),
            "b8_ci95_hi_kpc": float(r_pc["ci95_hi_kpc"]),
            "ind_s25_med_kpc": ind_s25,
            "ind_dr4_med_kpc": ind_dr4,
            "ind_med_paired_delta_kpc": ind_delta,
            "diff_ind_minus_b8_pc": round(diff_impl_pc, 2),
            "fig22_med_paired_delta_kpc": f22_delta,
            "diff_fig22_minus_ind_pc": round(diff_fig22_pc, 2) if np.isfinite(diff_fig22_pc) else np.nan,
            "notes": caveat,
        })

    # Verify Reid-Xu 515 exact benchmark
    rx_s25_r19 = float(np.median(b8_comp["dists_s25"]["R19"][rx]) * 1000.0)
    rx_dr4_r19 = float(np.median(b8_comp["dists_dr4"]["R19"][rx]) * 1000.0)
    rx_s25_x23 = float(np.median(b8_comp["dists_s25"]["X23"][rx]) * 1000.0)
    rx_dr4_x23 = float(np.median(b8_comp["dists_dr4"]["X23"][rx]) * 1000.0)

    return {
        "b7_benchmark_comparison": pd.DataFrame(b7_bench_rows),
        "b8_benchmark_comparison": pd.DataFrame(b8_rows),
        "outer_disk_sensitivity": pd.DataFrame(od_rows),
        "common_domain_sensitivity": pd.DataFrame(cd_rows),
        "bootstrap_sensitivity": pd.DataFrame(boot_sens_rows),
        "b8_non_regression_benchmarks": b8_comp["non_regression_benchmarks"],
        "reid_xu_515": {
            "n": int(rx.sum()),
            "R19_s25_pc": rx_s25_r19, "R19_dr4_pc": rx_dr4_r19,
            "X23_s25_pc": rx_s25_x23, "X23_dr4_pc": rx_dr4_x23,
        },
        "b6": b6,
    }

