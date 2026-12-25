"""Experiment B8: Cepheid sample reconciliation and model-catalog independence matrix.

Important provenance note:
  Lin et al. (2026a) Table 2 (985 Cepheids) is not embedded in the arXiv e-print source tarball
  (arXiv:2609.34208) and CDS/VizieR J/ApJL/1009/L33 returns 404 as of 2026-12-24 (IOPscience web
  page is gated by JS). Therefore, strict source-by-source reproduction of Lin's 985-star Table 2
  is marked `unavailable_pending_mrt`. We construct a clearly flagged approximation directly from
  Skowron et al. (2025) (`Age < 100 Myr` & `d <= 25 kpc`, N=1000; plus `Q < 5`, N=983) to run
  transparent benchmark comparisons without claiming exact identity with Lin's 985 rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .catalogs import load_skowron2025_cepheids
from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC


def build_sample_reconciliation(base_dir: Path) -> dict[str, Any]:
    """Reconcile S25_PARENT (3424), S25_SELECTED (983), B6_PAIRED (789), and Lin-like approximations."""
    s25 = load_skowron2025_cepheids(
        base_dir / "data" / "catalogs" / "skowron2025_cepheids.tsv",
        solar_radius_kpc=DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    )
    b6 = pd.read_csv(base_dir / "outputs" / "experiment_b6" / "tables" / "spatial_displacements.csv")
    b6_ids = set(b6["ID"].astype(str))

    s25 = s25.copy()
    s25["in_s25_parent"] = True
    s25["in_s25_selected_983"] = (s25["is_disk_valid"] & s25["is_age_lt100"] & s25["is_quality_q5"]).fillna(False)
    s25["in_b6_paired_789"] = s25["ID"].astype(str).isin(b6_ids)
    # Closest Skowron-based approximations to Lin et al. (2026a) Age < 100 Myr (60 Myr in A)
    age_ok = s25["Age"].notna()
    s25["in_l26_approx_all_1000"] = (s25["is_disk_valid"] & age_ok & (s25["Age"] < 100.0)).fillna(False)
    s25["in_l26_approx_lt100_1005"] = (age_ok & (s25["Age"] < 100.0)).fillna(False)
    s25["in_l26_approx_A_20_60"] = (s25["in_s25_selected_983"] & (s25["Age"] >= 20.0) & (s25["Age"] <= 60.0)).fillna(False)
    s25["in_l26_approx_B_60_100"] = (s25["in_s25_selected_983"] & (s25["Age"] > 60.0) & (s25["Age"] < 100.0)).fillna(False)
    s25["l26_age_bin_approx"] = np.where(
        ~age_ok | (s25["Age"] >= 100.0), "outside_lt100",
        np.where((s25["Age"] >= 20.0) & (s25["Age"] <= 60.0), "A_20_60_Myr",
                 np.where(s25["Age"] > 60.0, "B_60_100_Myr", "lt_20_Myr"))
    )

    # Exact reason for differences between S25_SELECTED (983) and Age < 100 Myr (1005)
    diff_rows = s25[s25["in_l26_approx_lt100_1005"] & (~s25["in_s25_selected_983"])].copy()
    reasons = []
    for _, r in diff_rows.iterrows():
        parts = []
        if not bool(r["is_disk_valid"]):
            parts.append(f"d={r['dist_kpc']:.1f}>25kpc")
        if not bool(r["is_quality_q5"]):
            qval = r["Q"]
            parts.append("Q=NaN" if pd.isna(qval) else f"Q={qval:.2f}>=5")
        reasons.append("; ".join(parts) if parts else "unknown")
    diff_rows["exclusion_reason_from_s25_983"] = reasons

    # Summary counts table
    summary_rows = [
        {"sample_id": "S25_PARENT", "n_sources": int(len(s25)), "source_status": "retrieved_exact", "notes": "Full Skowron et al. (2025) catalog"},
        {"sample_id": "S25_SELECTED", "n_sources": int(s25["in_s25_selected_983"].sum()), "source_status": "retrieved_exact", "notes": "Age<100 Myr, Q<5, d<=25 kpc"},
        {"sample_id": "B6_PAIRED", "n_sources": int(s25["in_b6_paired_789"].sum()), "source_status": "retrieved_exact", "notes": "Gaia DR4 matched Cepheids (recalculated PWZ distances)"},
        {"sample_id": "L26_PARENT_PUBLISHED", "n_sources": 985, "source_status": "unavailable_pending_mrt", "notes": "Lin et al. (2026a) Table 2 MRT not on VizieR/arXiv; 301 A + 684 B"},
        {"sample_id": "L26_APPROX_LT100_NO_Q", "n_sources": int(s25["in_l26_approx_lt100_1005"].sum()), "source_status": "approx_reconstructed_from_skowron", "notes": "All Skowron Age<100 Myr (no Q/d cut)"},
        {"sample_id": "L26_APPROX_LT100_D25", "n_sources": int(s25["in_l26_approx_all_1000"].sum()), "source_status": "approx_reconstructed_from_skowron", "notes": "Skowron Age<100 Myr & d<=25 kpc (no Q cut)"},
        {"sample_id": "S25_983_SUBSAMPLE_A_20_60", "n_sources": int(s25["in_l26_approx_A_20_60"].sum()), "source_status": "approx_reconstructed_from_skowron", "notes": "S25_SELECTED with 20<=Age<=60 Myr (Lin A published: 301)"},
        {"sample_id": "S25_983_SUBSAMPLE_B_60_100", "n_sources": int(s25["in_l26_approx_B_60_100"].sum()), "source_status": "approx_reconstructed_from_skowron", "notes": "S25_SELECTED with 60<Age<100 Myr (Lin B published: 684)"},
        {"sample_id": "L26_A_INTERSECT_B6", "n_sources": int((s25["in_l26_approx_A_20_60"] & s25["in_b6_paired_789"]).sum()), "source_status": "exact_within_b6", "notes": "B6 paired stars in 20<=Age<=60 Myr"},
        {"sample_id": "L26_B_INTERSECT_B6", "n_sources": int((s25["in_l26_approx_B_60_100"] & s25["in_b6_paired_789"]).sum()), "source_status": "exact_within_b6", "notes": "B6 paired stars in 60<Age<100 Myr"},
        {"sample_id": "MASERS_219", "n_sources": 219, "source_status": "retrieved_exact", "notes": "Deduplicated B5 compilation (Xu 2023 + Lin 2026b)"},
    ]

    membership_cols = [
        "ID", "GaiaDR3", "glon_deg", "glat_deg", "dist_kpc", "e_dist_kpc", "Age", "Q",
        "in_s25_parent", "in_s25_selected_983", "in_b6_paired_789",
        "in_l26_approx_all_1000", "in_l26_approx_lt100_1005",
        "in_l26_approx_A_20_60", "in_l26_approx_B_60_100", "l26_age_bin_approx",
    ]
    membership_df = s25[membership_cols].copy()

    # Cross-match tables linking S25_SELECTED and B6_PAIRED
    lin_s25_cm = membership_df[membership_df["in_l26_approx_lt100_1005"]].copy()
    lin_dr4_cm = b6[["ID", "dr4_source_id", "glon_deg", "glat_deg", "dist_kpc", "d_dr4_kpc", "d_err_sym_kpc", "Age", "color_excess_mag", "x_s25_kpc", "y_s25_kpc", "x_dr4_kpc", "y_dr4_kpc"]].copy()
    lin_dr4_cm["l26_age_bin_approx"] = np.where(
        (lin_dr4_cm["Age"] >= 20.0) & (lin_dr4_cm["Age"] <= 60.0), "A_20_60_Myr", "B_60_100_Myr"
    )

    return {
        "s25_parent": s25,
        "b6_paired": b6,
        "membership": membership_df,
        "differences": diff_rows[["ID", "Age", "Q", "dist_kpc", "is_disk_valid", "is_quality_q5", "exclusion_reason_from_s25_983"]].copy(),
        "summary": pd.DataFrame(summary_rows),
        "lin_skowron_crossmatch": lin_s25_cm,
        "lin_dr4_crossmatch": lin_dr4_cm,
    }


def build_model_catalog_independence_table() -> pd.DataFrame:
    """Document calibration catalogs and sample overlap / independence status for every B8 model."""
    rows = [
        ("L06", "Levine et al. (2006)", "21-cm H I LAB survey", "None", "None", "None", "None", "independent_tracer_test"),
        ("HH14_HII", "Hou & Han (2014)", "H II regions (kinematic + spectrophotometric)", "None", "None", "None", "Partial (overlap literature HMSFRs)", "independent_cepheid_test"),
        ("HH14_MULTI", "Hou & Han (2014)", "H II regions, GMCs, 6.7-GHz methanol masers", "None", "None", "None", "Moderate (shared pre-2014 masers)", "independent_cepheid_test"),
        ("R19", "Reid et al. (2019)", "~200 VLBI HMSFR maser parallaxes", "None", "None", "None", "High (199/204 shared w/ X23; subset of 219)", "independent_cepheid_test_not_maser"),
        ("X23", "Xu et al. (2023)", "204 HMSFR masers + O-B2 stars + young OCs", "None", "None", "None", "Very high (204/219 baseline)", "independent_cepheid_test_not_maser"),
        ("S24", "Sun et al. (2024)", "32,162 MWISP 12CO molecular clouds", "None", "None", "None", "None", "independent_cepheid_test"),
        ("D25", "Drimmel et al. (2025)", "2,857 dynamically young Skowron (2025) Cepheids", "Very high (same parent catalog)", "High (overlap <100 Myr subset)", "High (same parent stars; DR4 recalculates d)", "None", "non_independent_parent_catalog_dr4_retest"),
        ("TC93", "Taylor & Cordes (1993)", "H II regions (Georgelin & Georgelin 1976) + pulsar DMs", "None", "None", "None", "None", "independent_cepheid_test"),
        ("CG21", "Castro-Ginard et al. (2021)", "264 Gaia EDR3 young OCs (<30 Myr) + 84 HMSFRs (Reid 2014)", "None", "None", "None", "Moderate (84 Reid 2014 HMSFRs)", "independent_cepheid_test"),
        ("L26_NEW", "Lin et al. (2026a)", "250 assigned young Cepheids (20–60 Myr) from Skowron (2025)", "100% (same parent catalog)", "100% (subsample A of 985)", "High (subset of 789 DR4-matched)", "None", "in_sample_calibration_NOT_independent"),
        ("L26_R19_A", "Lin et al. (2026a)", "Skowron (2025) Cepheids 20–60 Myr (R19 prior)", "100%", "100% (subsample A)", "High", "None", "in_sample_refit_NOT_independent"),
        ("L26_R19_B", "Lin et al. (2026a)", "Skowron (2025) Cepheids 60–100 Myr (R19 prior)", "100%", "100% (subsample B)", "High", "None", "in_sample_refit_NOT_independent"),
        ("L26_X23_A", "Lin et al. (2026a)", "Skowron (2025) Cepheids 20–60 Myr (X23 prior)", "100%", "100% (subsample A)", "High", "None", "in_sample_refit_NOT_independent"),
        ("L26_X23_B", "Lin et al. (2026a)", "Skowron (2025) Cepheids 60–100 Myr (X23 prior)", "100%", "100% (subsample B)", "High", "None", "in_sample_refit_NOT_independent"),
        ("V95", "Vallée (1995)", "Multi-tracer literature synthesis (magnetic, dust, gas, stars)", "None", "None", "None", "None", "independent_historical_benchmark"),
        ("D00_NIR", "Drimmel (2000)", "COBE/DIRBE near-infrared stellar emission", "None", "None", "None", "None", "independent_historical_old_star_tracer"),
        ("LEM22", "Lemasle et al. (2022)", "WISE/unWISE classical Cepheids (<150 Myr)", "High (shared WISE Cepheid population)", "High (shared Cepheids)", "High (shared Cepheids)", "None", "overlapping_cepheid_population"),
    ]
    cols = [
        "model_id", "publication", "original_calibration_catalog",
        "overlap_skowron_2025", "overlap_lin_2026a_985", "overlap_b6_dr4_789",
        "overlap_masers_219", "independence_status",
    ]
    return pd.DataFrame(rows, columns=cols)

