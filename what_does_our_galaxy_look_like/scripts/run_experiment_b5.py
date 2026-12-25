#!/usr/bin/env python3
"""Run Experiment B5: Far-Side Maser Constraints on Spiral-Arm Connectivity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.far_side_masers import run_b5_pipeline
from milky_way_spiral_structure.far_side_plotting import (
    generate_fig_b5_01_coverage,
    generate_fig_b5_02_model_comparison,
    generate_fig_b5_03_uncertainty,
)


def main() -> None:
    res = run_b5_pipeline(ROOT)

    data_dir = ROOT / "data" / "far_side_masers"
    out_dir = ROOT / "outputs" / "experiment_b5"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Catalog & provenance outputs under data/far_side_masers/
    res["df_new"].to_csv(data_dir / "lin_2026_new_masers.csv", index=False)
    res["df_b1"].to_csv(data_dir / "lin_2026_far_side_compilation.csv", index=False)
    with open(data_dir / "lin_2026_provenance.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(res["provenance"], f, sort_keys=False, allow_unicode=True)

    # Analytical outputs under outputs/experiment_b5/
    res["df_crossmatch"].to_csv(out_dir / "catalog_crossmatch.csv", index=False)
    res["samples"]["expanded"].to_csv(out_dir / "lin_2026_masers_galactocentric.csv", index=False)
    res["df_coverage"].to_csv(out_dir / "junction_coverage_comparison.csv", index=False)
    res["df_src_junction"].to_csv(out_dir / "junction_distance_by_source.csv", index=False)
    res["df_mc"].to_csv(out_dir / "junction_coverage_monte_carlo.csv", index=False)
    res["df_residuals"].to_csv(out_dir / "lin_2026_model_residuals.csv", index=False)
    res["df_assoc"].to_csv(out_dir / "arm_association_sensitivity.csv", index=False)

    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(res["provenance"], f, indent=2)

    # Diagnostic PNG figures
    generate_fig_b5_01_coverage(res, out_dir / "fig_b5_01_observational_coverage.png")
    generate_fig_b5_02_model_comparison(res, out_dir / "fig_b5_02_model_comparison.png")
    generate_fig_b5_03_uncertainty(res, out_dir / "fig_b5_03_uncertainty.png")

    # Build concise, quantitative summary.md
    prov = res["provenance"]
    cnt = prov["counts"]
    junc = prov["xu2023_nominal_junction"]
    cov = res["df_coverage"]
    src_j = res["df_src_junction"].sort_values("s1_sep_nominal_kpc")
    t3 = prov["table_3_secondary_diagnostic"]
    cm = res["df_crossmatch"]
    ambig_cm = cm[cm["match_method"].str.startswith("ambiguous_")]

    lines = [
        "# Experiment B5 — Far-Side Maser Constraints on Spiral-Arm Connectivity",
        "",
        "## 1. Data Acquisition & Cross-Matching",
        f"- **Primary source**: {prov['primary_reference']['citation']} (`arXiv:{prov['primary_reference']['arxiv_id']}`, DOI `{prov['primary_reference']['doi']}`). Tables 1, 2, 3, A2, and B1 extracted verbatim from the arXiv e-print LaTeX source (`draft_en_vr2.tex`).",
        f"- **Table 1 / A2 / 2**: `{cnt['table_1_new_total']}` newly measured masers (`{cnt['table_1_far_side']}` far-side + foreground `G025.65+01.05`, retained in catalog and excluded from junction statistics).",
        f"- **Table B1**: `{cnt['table_b1_total']}` records (`{cnt['table_b1_sagittarius']}` Sagittarius + `{cnt['table_b1_perseus']}` Perseus; `7` newly reported in Lin et al. 2026).",
        f"- **Deduplicated analytical samples** (harmonized `R☉ = {prov['harmonized_solar_radius_kpc']:.3f} kpc`):",
        f"  - `baseline`: **`{cnt['baseline_xu2023']}`** Xu et al. (2023) masers",
        f"  - `updated`: **`{cnt['updated_xu_plus_lin']}`** Xu + Lin (2026) Table 1",
        f"  - `expanded`: **`{cnt['expanded_plus_b1']}`** Updated + Table B1 compilation",
        f"- **Cross-match flags**: `{len(ambig_cm)}` nearby pairs in `(0.05°, 0.20°]` flagged for manual review.",
        "",
        "## 2. Updated Coverage of the Nominal Xu Perseus–Sagittarius Junction",
        f"Nominal junction (from Experiment A7): `β = {junc['beta_deg']:.2f}°`, `R_native = {junc['radius_native_kpc']:.2f} kpc`, `X = {junc['x_harmonized_kpc']:.2f} kpc`, `Y = {junc['y_harmonized_kpc']:.2f} kpc`, `d = {junc['heliocentric_distance_kpc']:.2f} kpc`, `l = {junc['galactic_longitude_deg']:.2f}°`.",
        "",
        "| Sample | N | ≤0.5 kpc | ≤1.0 kpc | ≤1.5 kpc | ≤2.0 kpc | ≤3.0 kpc |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in cov.iterrows():
        lines.append(
            f"| `{r['sample']}` | {int(r['n_total'])} | {int(r['r_0.5_kpc'])} | {int(r['r_1.0_kpc'])} | {int(r['r_1.5_kpc'])} | {int(r['r_2.0_kpc'])} | {int(r['r_3.0_kpc'])} |"
        )

    lines.extend([
        "",
        "## 3. New Far-Side Masers: Separations & Distance Scenarios (`S1` / `S2` / `S3`)",
        f"Monte Carlo propagation: **`{prov['mc_n_draws']:,}`** positive-truncated Gaussian draws (seed `{prov['mc_seed']}`).",
        "",
        "| Source | `S1` nom (kpc) | `S1` med [16–84%] | `S2` 3DKD med | `S3` plx-only EDSD(2 kpc) | `P(≤1.5 kpc)` (`S1`) | `P(≤2.0 kpc)` (`S1`) | Pref / Alt arm (prob) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _, r in src_j.iterrows():
        lines.append(
            f"| `{r['source_id']}` | {r['s1_sep_nominal_kpc']:.2f} | "
            f"{r['s1_sep_median_kpc']:.2f} [{r['s1_sep_p16_kpc']:.2f}–{r['s1_sep_p84_kpc']:.2f}] | "
            f"{r['s2_sep_median_kpc']:.2f} | {r['s3_edsd2_sep_med_kpc']:.2f} | "
            f"{r['s1_prob_le_1.5kpc']:.2f} | {r['s1_prob_le_2.0kpc']:.2f} | "
            f"{r['preferred_arm']} ({r['preferred_arm_prob']:.2f}) / {r['alternative_arm']} ({r['alternative_arm_prob']:.2f}) |"
        )

    lines.extend([
        "",
        "## 4. Secondary Diagnostic: Table 3 Updated Local Fits (Lin et al. 2026)",
        f"- Radial separation (Perseus − Sagittarius): `β=22°` → **`{t3['radial_sep_at_22deg_kpc']:.2f} kpc`**, `β=40°` → **`{t3['radial_sep_at_40deg_kpc']:.2f} kpc`**, `β=70°` → **`{t3['radial_sep_at_70deg_kpc']:.2f} kpc`**.",
        f"- Extrapolated nominal intersection (single constant pitch): `β = {t3['extrapolated_intersection_nominal']['beta_deg']:.1f}°`, `R_native = {t3['extrapolated_intersection_nominal']['radius_native_kpc']:.2f} kpc`, `d = {t3['extrapolated_intersection_nominal']['heliocentric_distance_kpc']:.2f} kpc`, `l = {t3['extrapolated_intersection_nominal']['galactic_longitude_deg']:.2f}°`.",
        f"- *Illustrative MC sensitivity (independent params; covariance unavailable)*: `{t3['mc_sensitivity_illustrative_independent_params']['n_plausible_60_270deg']}` / `{t3['mc_sensitivity_illustrative_independent_params']['n_draws_total']}` draws in `[60°, 270°]`, median `β = {t3['mc_sensitivity_illustrative_independent_params']['beta_median_deg']:.1f}°`.",
        "",
        "## 5. Methodological Precautions",
    ])
    for m in prov["methodological_precautions"]:
        lines.append(f"- {m}")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("[OK] Experiment B5 complete.")
    print("  Counts:", cnt)
    print("  Coverage (nominal):")
    print(cov.to_string(index=False))
    print("\n  Lin 7 far-side separations (S1 nominal & MC median):")
    print(src_j[["source_id", "s1_sep_nominal_kpc", "s1_sep_median_kpc", "s1_prob_le_1.5kpc", "s1_prob_le_2.0kpc", "s3_edsd2_sep_med_kpc", "preferred_arm_prob", "alternative_arm_prob"]].to_string(index=False))
    if len(ambig_cm):
        print("\n  Flagged ambiguous nearby pairs (0.05-0.20 deg):")
        print(ambig_cm[["catalog", "source_id", "match_method", "angular_sep_deg"]].to_string(index=False))


if __name__ == "__main__":
    main()

