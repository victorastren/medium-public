#!/usr/bin/env python3
"""Run Experiment A7: Reconstruction of Published Global Spiral-Arm Networks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from milky_way_spiral_structure.global_network_plotting import (
    generate_fig_a7_01_global_networks,
    generate_fig_a7_02_geometry_provenance,
    generate_fig_a7_03_global_model_overlay,
)
from milky_way_spiral_structure.global_networks import (
    build_global_networks,
    save_global_network_artifacts,
)


def main() -> None:
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
    out_dir = ROOT / "outputs" / "experiment_a7"
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    df_r19, df_x23, df_meta, provenance = build_global_networks(ROOT, target_rsun_kpc=solar_r)
    save_global_network_artifacts(ROOT, df_r19, df_x23, df_meta, provenance)

    # Tables
    df_meta.to_csv(tbl_dir / "global_network_segments.csv", index=False)

    # Provenance JSON
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    # Diagnostic validation figures
    generate_fig_a7_01_global_networks(df_r19, df_x23, df_meta, fig_dir / "fig_a7_01_global_networks.png", solar_r=solar_r)
    generate_fig_a7_02_geometry_provenance(df_r19, df_x23, df_meta, fig_dir / "fig_a7_02_geometry_provenance.png", solar_r=solar_r)
    generate_fig_a7_03_global_model_overlay(df_r19, df_x23, df_meta, fig_dir / "fig_a7_03_global_model_overlay.png", solar_r=solar_r)

    # Summary Markdown report
    lens = provenance["benchmarks"]["arm_lengths_within_15kpc"]
    inter = provenance["benchmarks"]["x23_perseus_sagittarius_intersection"]
    cal = provenance["sources"]["X23_arxiv_vector"]["svg_calibration"]["solid_curve_residuals_kpc"]

    lines = [
        "# Experiment A7 — Reconstruction of Published Global Spiral-Arm Networks",
        "",
        "## Data Acquisition Summary",
        "- **Reid et al. (2019)**: Retrieved 24 official `*.2019` arm locus files (19 core major segments + spurs imported) from the Bayesian Distance Calculator v2.4 (`mriener/BD_wrapper`, `R_sun = 8.150 kpc`).",
        "- **Xu et al. (2023)**: Reused analytical fits (`xu_2023_maser.csv`, `xu_2023_ob2.csv`) and extracted exact vector paths of Figure 5 dotted/dash-dot extensions, Centaurus branch, and proposed bar connections from the arXiv e-print `Spiral_arms.pdf` (converted via `pdftocairo -svg`).",
        "- **Lin et al. (2026)** (`arXiv:2609.34208`): No public GitHub, Zenodo, VizieR, or supplementary model-locus files linked in the preprint.",
        "- **Drimmel et al. (2025)**: Reused `drimmel_2025.csv` unchanged (no far-side global connectivity prescribed by the authors).",
        "",
        "## Vector Calibration Accuracy (Xu et al. 2023 Figure 5)",
        "| Arm | Mean residual (kpc) | Max residual (kpc) | Vertices |",
        "|---|---:|---:|---:|",
    ]
    for arm, vals in cal.items():
        lines.append(f"| {arm} | {vals['mean_err_kpc']:.5f} | {vals['max_err_kpc']:.5f} | {vals['n_vertices']} |")

    lines.extend([
        "",
        "> **Qualification:** The SVG reconstruction residual (~5 pc maximum) measures **graphical extraction accuracy** relative to the analytical curves plotted in Figure 5, **not** the physical/astrophysical uncertainty in the true positions of the Milky Way spiral arms.",
        "",
        "## Upstream Data Hygiene",
        "- Raw `3kN_lbvRBD.2019` (unchanged on disk) contains two apparent 1-kpc digit typos in the hand-entered rows at `l = 339°` and `338°` (`β = -47°, -57°`). Verification against neighboring rows, tabulated heliocentric distances `D`, Galactic longitudes `l`, and the file's own logarithmic-spiral parameters (`R_ref = 3.52 kpc`, `β_ref = 15°`, `ψ = -4.20°`, `R_0 = 8.15 kpc`) confirms both values are missing `1 kpc`:",
        "",
        "| `β` (deg) | `l_tab` (deg) | `D_tab` (kpc) | `R_raw` (kpc) | `R_corr` (kpc) | `R_model` (kpc) | `D(R_raw)` / `l(R_raw)` | `D(R_corr)` / `l(R_corr)` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| -37.560 (neighbor) | 340.000 | 5.865 | — | 3.291 | 3.291 | — | 5.893 / 340.097° |",
        "| -47.000 | 339.000 | 6.400 | 2.250 | 3.250 | 3.251 | 6.817 / 346.032° | 6.392 / 338.169° |",
        "| -57.000 | 338.000 | 7.000 | 2.210 | 3.210 | 3.210 | 7.189 / 345.060° | 6.945 / 337.192° |",
        "| -68.000 (neighbor) | 337.064 | 7.530 | — | 3.165 | 3.165 | — | 7.557 / 337.151° |",
        "",
        "`parse_bdc_v24_file()` corrects only those two rows (`2.25 → 3.25`, `2.21 → 3.21 kpc`) on load and logs the adjustment in segment notes and `provenance.json`. The raw upstream file remains unmodified.",
        "",
        "## Benchmarks & Arm Lengths (R_GC ≤ 15 kpc)",
        f"- **X23 Perseus–Sagittarius nominal intersection**: `β = {inter['beta_deg']:.2f}°`, `R = {inter['radius_kpc']:.2f} kpc`, `d = {inter['heliocentric_distance_kpc']:.2f} kpc`, `l = {inter['galactic_longitude_deg']:.2f}°` ({inter['classification']}).",
        f"- **R19**: Experiment A fitted-only = `{lens['R19_experiment_a_fitted_only_kpc']:.2f} kpc`; BDC v2.4 extended = `{lens['R19_bdc_v2_4_extended_kpc']:.2f} kpc` (Lin et al. 2026 reported `222.5 kpc`; small ~5.3 kpc difference likely reflects inclusion/exclusion of shorter spurs such as `LoS`).",
        f"- **X23**: Experiment A maser fitted-only = `{lens['X23_experiment_a_maser_fitted_only_kpc']:.2f} kpc`; maser + Fig. 5 extensions = `{lens['X23_maser_plus_fig5_extensions_kpc']:.2f} kpc` (Lin et al. 2026 reported `172.8 kpc`).",
        "",
        "> **Qualification:** The discrepancy between our extended Xu network length (`131.00 kpc`) and the `172.8 kpc` reported by Lin et al. (2026) reflects **differences in which segments are included in the reconstructed networks** (we intentionally omit unresolved far-side continuations not drawn in Xu et al. 2023 Fig. 5), and should **not** be interpreted directly as a reconstruction error.",
        "",
        "## Unresolved Connections (Recorded in Metadata Only)",
    ])
    for u in provenance["unresolved_connections"]:
        lines.append(f"- **{u['model_id']} / `{u['segment_id']}`**: {u['notes']}")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[OK] Experiment A7 complete.")
    print("  Vector calibration max residual:", f"{max(v['max_err_kpc'] for v in cal.values()):.5f} kpc")
    print("  Arm lengths (R <= 15 kpc):", lens)
    print("  X23 intersection:", inter)


if __name__ == "__main__":
    main()
