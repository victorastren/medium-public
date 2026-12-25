#!/usr/bin/env python3
"""Run Experiment B6: Reconstructing Classical Cepheid Distances from Gaia DR4.

Reuses cached raw archive downloads from scripts/fetch_gaia_dr4_b6.py, executes:
  - DR3 -> DR4 neighbourhood cross-matching (no distance-based tie-breaking)
  - External validation against the 5 Table D.2 benchmark stars (arXiv:2612.03531)
  - Full MC distance reconstruction (1,000 ref + 10,000 convergence check)
  - Astrometric parallax validation (with tentative_parallax_bias + epsilon)
  - Paired Skowron (2025) vs. DR4 comparison, spatial displacements, density maps,
    selection sensitivity, and Experiment B3 Q1 nearest-arm check.
  - All 7 diagnostic PNG figures and summary.md report.

Does NOT modify Experiments A1-A7, B1-B5, article.md, or Figure 3.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.catalogs import load_skowron2025_cepheids
from milky_way_spiral_structure.cepheid_distance_comparison import (
    compute_parallax_validation,
    compute_q1_model_distance_check,
    compute_spatial_displacements,
    summarize_paired_distances,
)
from milky_way_spiral_structure.cepheid_pwz_distances import (
    PWZ_SEED,
    compute_catalog_dr4_distances,
    load_pwz_calibration,
)
from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from milky_way_spiral_structure.gaia_dr4_catalogs import (
    crossmatch_skowron_to_dr4,
    load_dr3_neighbourhood,
    load_dr4_vari_cepheid,
)
from milky_way_spiral_structure.gaia_dr4_plotting import (
    generate_fig_b6_01_crossmatch_coverage,
    generate_fig_b6_02_distance_comparison,
    generate_fig_b6_03_distance_systematics,
    generate_fig_b6_04_parallax_validation,
    generate_fig_b6_05_spatial_displacements,
    generate_fig_b6_06_density_comparison,
    generate_fig_b6_07_selection_sensitivity,
)
from milky_way_spiral_structure.models import load_all_models


def main() -> None:
    data_dir = ROOT / "data" / "gaia_dr4"
    raw_dir = data_dir / "raw"
    cal_dir = data_dir / "calibration"
    out_dir = ROOT / "outputs" / "experiment_b6"
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    for d in (fig_dir, tbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    cal = load_pwz_calibration(cal_dir / "gaia_dr4_pwz_calibration.yaml")
    df_s25 = load_skowron2025_cepheids(ROOT / "data" / "catalogs" / "skowron2025_cepheids.tsv")
    df_s25["GaiaDR3"] = df_s25["GaiaDR3"].astype(str).str.strip()
    df_dr4 = load_dr4_vari_cepheid(raw_dir / "vari_cepheid_joined.csv")
    df_nb = load_dr3_neighbourhood(raw_dir / "dr3_neighbourhood.csv")
    df_d2_ref = pd.read_csv(cal_dir / "table_d2_reference.csv", dtype={"dr4_source_id": str})

    # 1. Cross-match ALL 3,424 Skowron Cepheids to DR4
    print("[stage 1] Cross-matching Skowron (3,424) -> Gaia DR4 via dr3_neighbourhood...", flush=True)
    df_cand, df_val = crossmatch_skowron_to_dr4(df_s25, df_nb, df_dr4)
    df_cand.to_csv(data_dir / "crossmatch_candidates.csv", index=False)
    df_val.to_csv(data_dir / "crossmatch_validated.csv", index=False)
    df_val.to_csv(tbl_dir / "catalog_crossmatch.csv", index=False)

    # 2. External validation against the 5 Table D.2 benchmark stars (comparing SOS error modes!)
    print("[stage 2] Validating against the 5 published Table D.2 reference stars...", flush=True)
    d2_join = df_d2_ref.merge(df_dr4, on="dr4_source_id", how="left", suffixes=("_pub", ""))
    d2_comb = compute_catalog_dr4_distances(d2_join, cal, n_draws=10_000, seed=PWZ_SEED, sos_error_mode="combined")
    d2_scat = compute_catalog_dr4_distances(d2_join, cal, n_draws=10_000, seed=PWZ_SEED, sos_error_mode="cal_scatter_only")
    d2_rows = []
    for i, r in d2_join.iterrows():
        c = d2_comb.iloc[i]
        sc = d2_scat.iloc[i]
        d_pub = float(r["d_kpc"])
        d_rec = float(c["d_dr4_kpc"]) if c.get("ok") else np.nan
        d2_rows.append({
            "dr4_source_id": r["dr4_source_id"],
            "p_f_pub": float(r["p_f_days"]),
            "p_f_dr4": float(c["p_f_dr4_days"]),
            "g_mag_pub": float(r["g_mag"]),
            "g_mag_dr4": float(r["int_average_g"]),
            "feh_pub": float(r["feh_dex"]),
            "feh_rec": float(c.get("feh_med_dex", np.nan)),
            "feh_err_pub": float(r["feh_err_dex"]),
            "feh_err_combined": float(c.get("feh_err_dex", np.nan)),
            "feh_err_cal_only": float(sc.get("feh_err_dex", np.nan)),
            "d_pub_kpc": d_pub,
            "d_rec_kpc": d_rec,
            "d_rel_err_pct": 100.0 * (d_rec - d_pub) / d_pub if np.isfinite(d_rec) else np.nan,
            "d_err_lo_pub": float(r["d_err_low_kpc"]),
            "d_err_up_pub": float(r["d_err_up_kpc"]),
            "d_err_lo_combined": float(c.get("d_err_low_kpc", np.nan)),
            "d_err_up_combined": float(c.get("d_err_up_kpc", np.nan)),
            "d_err_lo_cal_only": float(sc.get("d_err_low_kpc", np.nan)),
            "d_err_up_cal_only": float(sc.get("d_err_up_kpc", np.nan)),
        })
    df_d2_val = pd.DataFrame(d2_rows)
    df_d2_val.to_csv(tbl_dir / "validation_table_d2.csv", index=False)
    print(df_d2_val[["dr4_source_id", "d_pub_kpc", "d_rec_kpc", "d_rel_err_pct", "feh_err_pub", "feh_err_combined", "feh_err_cal_only"]].to_string(index=False))

    # 3. Full matched catalog distance reconstruction (1,000 draws ref on ALL matched Skowron Cepheids)
    valid_statuses = {"unique_probable_match", "unique_validated_match"}
    df_m_full = df_s25.merge(
        df_val[df_val["match_status"].isin(valid_statuses)][["ID", "dr4_source_id", "match_status", "angular_distance_mas", "period_rel_diff"]],
        on="ID", how="inner",
    ).merge(df_dr4, on="dr4_source_id", how="left")

    print(f"[stage 3] Running MC (1,000 draws) on {len(df_m_full)} unambiguously matched Skowron Cepheids...", flush=True)
    df_dist_1k = compute_catalog_dr4_distances(df_m_full, cal, n_draws=1000, seed=PWZ_SEED, sos_error_mode="combined")
    df_full_rec = pd.concat([df_m_full.reset_index(drop=True), df_dist_1k.drop(columns=["dr4_source_id", "dr3_source_id"], errors="ignore").reset_index(drop=True)], axis=1)
    df_full_rec.to_csv(tbl_dir / "cepheids_dr4_recalculated.csv", index=False)

    # 4. Define B6 analysis samples (NO new 25 kpc cut applied to DR4 distances!)
    s25_young = df_s25[df_s25["is_disk_valid"] & df_s25["is_age_lt100"] & df_s25["is_quality_q5"]].copy()
    young_ids = set(s25_young["ID"])
    df_val_young = df_val[df_val["ID"].isin(young_ids)]
    b6_matched = df_full_rec[df_full_rec["ID"].isin(young_ids)].copy()
    b6_valid = b6_matched[b6_matched["ok"] == True].copy()  # noqa: E712
    # Primary reliability: valid calculation, converged, BP<=21, R_GC<=30 kpc
    # (no new 25 kpc cut, and no [Fe/H] or high-reddening exclusion applied here).
    b6_primary = b6_valid[
        (~b6_valid["flag_non_converged"].fillna(False))
        & (~b6_valid["flag_faint_bp"].fillna(False))
        & (~b6_valid["flag_rgc_gt_30"].fillna(False))
    ].copy()
    b6_age20_60 = b6_primary[(b6_primary["Age"] >= 20.0) & (b6_primary["Age"] <= 60.0)].copy()

    # MC convergence check (1,000 vs 10,000 draws) on the primary young sample
    print(f"[stage 4] MC convergence check (10,000 draws) on B6_primary (N={len(b6_primary)})...", flush=True)
    b6_prim_in = df_m_full[df_m_full["ID"].isin(set(b6_primary["ID"]))].reset_index(drop=True)
    df_dist_10k = compute_catalog_dr4_distances(b6_prim_in, cal, n_draws=10_000, seed=PWZ_SEED, sos_error_mode="combined")
    conv_merge = b6_primary[["ID", "dr4_source_id", "d_dr4_kpc", "d_err_sym_kpc"]].merge(
        df_dist_10k[["dr4_source_id", "d_dr4_kpc", "d_err_sym_kpc"]],
        on="dr4_source_id", suffixes=("_1k", "_10k"),
    )
    conv_diff_pct = 100.0 * (conv_merge["d_dr4_kpc_10k"] - conv_merge["d_dr4_kpc_1k"]) / conv_merge["d_dr4_kpc_1k"]
    conv_stats = {
        "n_compared": int(len(conv_merge)),
        "median_abs_delta_pct": float(np.median(np.abs(conv_diff_pct))),
        "max_abs_delta_pct": float(np.max(np.abs(conv_diff_pct))),
        "median_abs_err_diff_kpc": float(np.median(np.abs(conv_merge["d_err_sym_kpc_10k"] - conv_merge["d_err_sym_kpc_1k"]))),
    }

    # Sample selection audit table
    sel_rows = [
        {"stage": "S25_full", "n": int(len(df_s25)), "notes": "All Skowron et al. (2025) Cepheids"},
        {"stage": "S25_young", "n": int(len(s25_young)), "notes": "Age<100 Myr, Q<5, Skowron d<=25 kpc"},
    ]
    for st, cnt in df_val_young["match_status"].value_counts().items():
        sel_rows.append({"stage": f"young_match:{st}", "n": int(cnt), "notes": "DR3->DR4 dr3_neighbourhood status"})
    sel_rows.extend([
        {"stage": "B6_matched", "n": int(len(b6_matched)), "notes": "unique_probable_match + unique_validated_match"},
        {"stage": "B6_valid", "n": int(len(b6_valid)), "notes": "Valid period & G/BP/RP int_average photometry"},
        {"stage": "B6_primary", "n": int(len(b6_primary)), "notes": "Converged, BP<=21, R_GC<=30 kpc (no new 25 kpc cut)"},
        {"stage": "B6_age20_60", "n": int(len(b6_age20_60)), "notes": "Primary restricted to 20<=Age<=60 Myr"},
    ])
    df_sel = pd.DataFrame(sel_rows)
    df_sel.to_csv(tbl_dir / "sample_selection.csv", index=False)

    # 5. Parallax validation, paired comparison, quadrant summary, sensitivity, spatial displacements
    df_plx = compute_parallax_validation(b6_primary, epsilon_mas=cal["pwz_table_a1"]["epsilon_mas"])
    df_plx.to_csv(tbl_dir / "parallax_validation.csv", index=False)

    df_disp = compute_spatial_displacements(b6_primary, solar_radius_kpc=DEFAULT_COMPARISON_SOLAR_RADIUS_KPC)
    df_disp.to_csv(tbl_dir / "spatial_displacements.csv", index=False)

    keep_cols = [
        "ID", "dr4_source_id", "GLON", "GLAT", "quadrant", "Age", "Mode", "Q",
        "dist_kpc", "e_dist_kpc", "frac_err_dist",
        "d_dr4_kpc", "d_err_low_kpc", "d_err_up_kpc", "frac_d_err",
        "feh_flag", "feh_med_dex", "color_excess_mag", "delta_r_plane_kpc", "dr4_moved_beyond_25kpc",
    ]
    df_disp[keep_cols].to_csv(tbl_dir / "distance_comparison_by_source.csv", index=False)

    # Also compute cal_scatter_only SOS-uncertainty sensitivity on B6_primary (matches Table D.2 sigma_FeH!)
    df_dist_cal_only = compute_catalog_dr4_distances(b6_prim_in, cal, n_draws=1000, seed=PWZ_SEED, sos_error_mode="cal_scatter_only")
    b6_prim_cal_only = b6_primary.drop(columns=["d_dr4_kpc", "frac_d_err"], errors="ignore").merge(
        df_dist_cal_only[["dr4_source_id", "d_dr4_kpc", "frac_d_err"]],
        on="dr4_source_id", how="left",
    )
    cal_only_summary = summarize_paired_distances(b6_prim_cal_only, "B6_primary (SOS cal-scatter-only)")

    # Spearman correlations with Gaia E(BP-RP) and Skowron Aw1
    from scipy.stats import spearmanr
    pct_diff_prim = 100.0 * (b6_primary["d_dr4_kpc"] - b6_primary["dist_kpc"]) / b6_primary["dist_kpc"]
    e_ok = np.isfinite(b6_primary["color_excess_mag"]) & np.isfinite(pct_diff_prim)
    aw1_vals = pd.to_numeric(b6_primary.get("Aw1"), errors="coerce")
    a_ok = np.isfinite(aw1_vals) & np.isfinite(pct_diff_prim)
    rho_e = float(spearmanr(b6_primary.loc[e_ok, "color_excess_mag"], pct_diff_prim.loc[e_ok]).statistic)
    rho_aw1 = float(spearmanr(aw1_vals.loc[a_ok], pct_diff_prim.loc[a_ok]).statistic) if a_ok.sum() > 10 else float("nan")

    sens_rows = [
        summarize_paired_distances(b6_primary, "B6_primary (all)"),
        cal_only_summary,
        summarize_paired_distances(b6_primary[b6_primary["feh_flag"] == "sos"], "SOS metallicity"),
        summarize_paired_distances(b6_primary[b6_primary["feh_flag"] == "grad"], "Gradient metallicity"),
        summarize_paired_distances(b6_primary[~b6_primary["flag_warn_excess"].fillna(False)], "E(BP-RP) <= 2.5"),
        summarize_paired_distances(b6_primary[b6_primary["frac_d_err"] < 0.20], "DR4 err < 20%"),
        summarize_paired_distances(b6_primary[b6_primary["frac_d_err"] < 0.15], "DR4 err < 15%"),
        summarize_paired_distances(b6_primary[b6_primary["frac_d_err"] < 0.10], "DR4 err < 10%"),
        summarize_paired_distances(b6_age20_60, "Age 20–60 Myr"),
        summarize_paired_distances(df_full_rec[df_full_rec["ok"] == True], "All matched S25_full"),  # noqa: E712
    ]
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(tbl_dir / "selection_sensitivity.csv", index=False)
    df_sens.iloc[[0]].to_csv(tbl_dir / "distance_comparison_summary.csv", index=False)

    q_rows = [summarize_paired_distances(df_disp[df_disp["quadrant"] == q], f"Q{q}") for q in (1, 2, 3, 4)]
    df_q = pd.DataFrame(q_rows)
    df_q.to_csv(tbl_dir / "distance_comparison_by_quadrant.csv", index=False)

    # Spatial displacement summary & optional B3 Q1 nearest-arm comparison
    models = load_all_models(ROOT / "data" / "models")
    q1_comp = compute_q1_model_distance_check(df_disp, models, DEFAULT_COMPARISON_SOLAR_RADIUS_KPC)
    drp = df_disp["delta_r_plane_kpc"].to_numpy(dtype=float)
    disp_summary = {
        "median_delta_r_plane_kpc": float(np.median(drp)),
        "frac_gt_0_25kpc": float(np.mean(drp > 0.25)),
        "frac_gt_0_50kpc": float(np.mean(drp > 0.50)),
        "frac_gt_1_00kpc": float(np.mean(drp > 1.00)),
        "n_moved_beyond_25kpc": int(df_disp["dr4_moved_beyond_25kpc"].sum()),
    }

    # 6. Generate all 7 diagnostic PNG figures
    print("[stage 5] Generating all 7 diagnostic PNG figures...", flush=True)
    generate_fig_b6_01_crossmatch_coverage(s25_young, b6_primary, df_sel, fig_dir / "fig_b6_01_crossmatch_coverage.png")
    generate_fig_b6_02_distance_comparison(b6_primary, sens_rows[0], fig_dir / "fig_b6_02_distance_comparison.png")
    generate_fig_b6_03_distance_systematics(b6_primary, fig_dir / "fig_b6_03_distance_systematics.png")
    generate_fig_b6_04_parallax_validation(b6_primary, df_plx, cal["pwz_table_a1"]["epsilon_mas"], fig_dir / "fig_b6_04_parallax_validation.png")
    generate_fig_b6_05_spatial_displacements(df_disp, fig_dir / "fig_b6_05_spatial_displacements.png")
    generate_fig_b6_06_density_comparison(df_disp, fig_dir / "fig_b6_06_density_comparison.png")
    generate_fig_b6_07_selection_sensitivity(df_sens, fig_dir / "fig_b6_07_selection_sensitivity.png")

    # 7. Save provenance.json & summary.md
    with open(data_dir / "provenance.yaml", "r", encoding="utf-8") as f:
        ret_prov = yaml.safe_load(f)
    prov_out = {
        "experiment": "B6_gaia_dr4_cepheid_distances",
        "retrieval": ret_prov,
        "mc_convergence_1k_vs_10k": conv_stats,
        "primary_comparison": sens_rows[0],
        "cal_scatter_only_sensitivity": cal_only_summary,
        "extinction_correlations_spearman": {
            "gaia_color_excess_e_bp_rp": rho_e,
            "skowron_aw1": rho_aw1,
        },
        "spatial_displacements": disp_summary,
        "q1_model_distance_check_b3": q1_comp,
    }
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(prov_out, f, indent=2)

    p0 = sens_rows[0]
    lines = [
        "# Experiment B6 — Reconstructing Classical Cepheid Distances from Gaia DR4",
        "",
        "## 1. Data Retrieval & Supplementary Availability",
        f"- **Archive**: Live ESA Gaia DR4 TAP (`gaiadr4.vari_cepheid` = `{ret_prov['vari_cepheid_rows']}` rows, `gaiadr4.dr3_neighbourhood` = `{ret_prov['dr3_neighbourhood_candidates']}` candidates for `{ret_prov['dr3_ids_queried']}` unique Skowron DR3 IDs).",
        f"- **Retrieved**: `{ret_prov['retrieved_utc']}`.",
        "- **Supplementary tables**: Full machine-readable Gaia Collaboration Table D.2 / D.5 and Ripepi Table 5 were **not** available in arXiv e-prints (`2612.03531`, `2612.03559`) or VizieR at retrieval time. Five published sample rows in Table D.2 (`gisella.tex`) were used for external validation. Because Ripepi Table 5 (`OK`/`UNCERTAIN`) is unavailable, `B6_primary` is **not** claimed equivalent to Gaia's 3,588 high-reliability sample.",
        "",
        "## 2. Sample Selection & Cross-Match Reconciliation",
        "| Stage / Status | N | Notes |",
        "|---|---:|---|",
    ]
    for _, r in df_sel.iterrows():
        lines.append(f"| `{r['stage']}` | {int(r['n'])} | {r['notes']} |")

    lines.extend([
        "",
        "## 3. Table D.2 External Benchmark Validation",
        "| DR4 source ID | `d_pub` (kpc) | `d_rec` (kpc) | Rel. err (%) | `σ_FeH` pub / comb / cal-only |",
        "|---|---:|---:|---:|---|",
    ])
    for _, r in df_d2_val.iterrows():
        lines.append(
            f"| `{r['dr4_source_id']}` | {r['d_pub_kpc']:.2f} | {r['d_rec_kpc']:.2f} | {r['d_rel_err_pct']:+.2f}% | "
            f"{r['feh_err_pub']:.2f} / {r['feh_err_combined']:.2f} / {r['feh_err_cal_only']:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Primary Paired Comparison: DR4 Recalculated vs. Skowron (2025)",
        f"- **`B6_primary` (`N = {p0['n']}`)**:",
        f"  - Median `Δd` = **`{p0['median_delta_d_kpc']:+.3f} kpc`** (95% CI `[{p0['median_delta_d_ci_lo']:+.3f}, {p0['median_delta_d_ci_hi']:+.3f}]`)",
        f"  - Median `|Δd|` = **`{p0['median_abs_delta_d_kpc']:.3f} kpc`**",
        f"  - Median `δ_d` = **`{p0['median_pct_diff']:+.2f}%`** (16–84%: `[{p0['pct_diff_p16']:+.1f}%, {p0['pct_diff_p84']:+.1f}%]`, NMAD = `{p0['robust_sigma_pct']:.1f}%`)",
        f"  - Median `Δμ` = **`{p0['median_delta_mu_mag']:+.3f} mag`**",
        f"  - Agreement: **`{100*p0['frac_within_5pct']:.1f}%`** within 5%, **`{100*p0['frac_within_10pct']:.1f}%`** within 10%, **`{100*p0['frac_within_20pct']:.1f}%`** within 20%",
        f"  - Reported median fractional uncertainty: DR4 **`{p0['median_frac_err_dr4_pct']:.2f}%`** (combined SOS err) vs. **`{cal_only_summary['median_frac_err_dr4_pct']:.2f}%`** (cal-scatter-only, matching Table D.2 `σ_FeH`) vs. Skowron **`{p0['median_frac_err_s25_pct']:.2f}%`** (statistical only).",
        f"  - Cal-scatter-only sensitivity median `δ_d` = **`{cal_only_summary['median_pct_diff']:+.2f}%`**.",
        f"  - Spearman correlation of `δ_d`: `E(G_BP − G_RP)` → **`{rho_e:.3f}`**, Skowron `A_W1` → **`{rho_aw1:.3f}`** (association only, not causal attribution).",
        f"  - MC convergence (`1k` vs `10k`): median `|δd|` = `{conv_stats['median_abs_delta_pct']:.3f}%`, max = `{conv_stats['max_abs_delta_pct']:.3f}%`.",
        "",
        "## 5. Spatial Displacements & Optional Q1 Model Comparison (B3)",
        f"- Median `ΔR_plane` = **`{disp_summary['median_delta_r_plane_kpc']:.3f} kpc`**; `>0.25 kpc`: `{100*disp_summary['frac_gt_0_25kpc']:.1f}%`; `>0.50 kpc`: `{100*disp_summary['frac_gt_0_50kpc']:.1f}%`; `>1.00 kpc`: `{100*disp_summary['frac_gt_1_00kpc']:.1f}%`; moved beyond `25 kpc`: **`{disp_summary['n_moved_beyond_25kpc']}`**.",
        f"- **Matched Q1 Cepheids (`N = {q1_comp['n_q1_matched']}`)**:",
        f"  - Skowron distances: `R19` med `{q1_comp['s25_med_r19_pc']:.1f} pc` vs `X23` `{q1_comp['s25_med_x23_pc']:.1f} pc` (`Δ = {q1_comp['s25_diff_r19_minus_x23_pc']:+.1f} pc`).",
        f"  - DR4 distances: `R19` med `{q1_comp['dr4_med_r19_pc']:.1f} pc` vs `X23` `{q1_comp['dr4_med_x23_pc']:.1f} pc` (`Δ = {q1_comp['dr4_diff_r19_minus_x23_pc']:+.1f} pc`).",
    ])
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[OK] Experiment B6 complete.")


if __name__ == "__main__":
    main()

