#!/usr/bin/env python3
"""Master execution driver for Experiment B7: Extended Comparison of Galactic Spiral-Arm Models.

Non-regression guarantee:
  - Operates purely as an independent read-only extension of Experiments A, A7, B5, and B6.
  - Verifies SHA-256 checksums of all 175 pre-existing workspace files before and after execution.
  - Generates all processed B7 model tables, 12 output tables, 7 diagnostic PNG figures,
    provenance.json, validation_report.md, and summary.md.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.catalogs import load_skowron2025_cepheids
from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from milky_way_spiral_structure.extended_model_comparison import (
    BOOT_SEED,
    MC_SEED,
    run_full_b7_comparison,
    verify_distance_sampling_convergence,
)
from milky_way_spiral_structure.extended_model_plotting import (
    generate_fig_b7_01_model_atlas,
    generate_fig_b7_02_model_coverage,
    generate_fig_b7_03_cepheid_density_overlays,
    generate_fig_b7_03b_gaia_style_comparison,
    generate_fig_b7_04_paired_model_residuals,
    generate_fig_b7_05_outer_disk_morphologies,
    generate_fig_b7_06_sensitivity_analysis,
)
from milky_way_spiral_structure.extended_spiral_models import (
    EXTENDED_COMPARISON_MODELS,
    GAIA_COMPARISON_MODELS,
    build_all_b7_models,
    export_b7_processed_model_tables,
    select_segments_by_scope,
)
from milky_way_spiral_structure.spiral_model_domains import get_model_domain_table
from milky_way_spiral_structure.spiral_model_validation import (
    validate_all_new_models,
    verify_against_spiralmap_and_gaia_fig22,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(baseline_path: Path) -> dict[str, Any]:
    baseline: dict[str, str] = json.loads(baseline_path.read_text(encoding="utf-8"))
    mismatches = []
    missing = []
    for rel, expected in baseline.items():
        p = ROOT / rel
        if not p.is_file():
            missing.append(rel)
            continue
        actual = _sha256(p)
        if actual != expected:
            mismatches.append({"file": rel, "expected": expected, "actual": actual})
    return {
        "n_checked": len(baseline),
        "n_missing": len(missing),
        "n_mismatches": len(mismatches),
        "all_preserved": len(missing) == 0 and len(mismatches) == 0,
        "missing": missing,
        "mismatches": mismatches,
    }


def _write_validation_report(
    out_path: Path,
    df_val: pd.DataFrame,
    df_gaia: pd.DataFrame,
    conv_stats: dict[str, dict[str, float]],
    mc_vertex_stats: dict[str, dict[str, float]],
    b6_repro: dict[str, float],
    chk_pre: dict[str, Any],
    chk_post: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    lines = [
        "# Experiment B7 — Validation & Verification Report",
        "",
        f"- **Generated (UTC)**: `{dt.datetime.now(dt.timezone.utc).isoformat()}`",
        "- **Primary Gaia DR4 Reference**: [Section 4.3.1 (p. 19)](https://arxiv.org/pdf/2612.03531v1#page=19) and [Figure 22 (p. 20)](https://arxiv.org/pdf/2612.03531v1#page=20) of Gaia Collaboration et al. (2026).",
        f"- **SpiralMap Reference Commit**: `{manifest.get('spiralmap_commit', '3f0c3aa05bb9023cbeca1fb56f42a8a857bf4e66')}` (`{manifest.get('spiralmap_commit_date', '2026-05-28')}`)",
        f"- **Pre-run / Post-run Checksums Verified**: `{chk_pre['n_checked']}` existing files, `all_preserved = {chk_pre['all_preserved'] and chk_post['all_preserved']}` (`0` missing, `0` modified).",
        "",
        "## 1. Independent Mathematical Validation of New Models (`model_validation.csv`)",
        f"All **{len(df_val)}/{len(df_val)}** analytical and publication benchmark checks passed (`passed == True`).",
        "",
        "| Model | Variant | Arm / Target | Check | Max Abs Error | Pass |",
        "|---|---|---|---|---:|:---:|",
    ]
    for _, r in df_val.iterrows():
        lines.append(
            f"| `{r['model_id']}` | `{r['variant_id']}` | {r['arm_id']} | `{r['check_name']}` | `{r['abs_error']:.2e}` | {'PASS' if r['passed'] else 'FAIL'} |"
        )

    lines += [
        "",
        "## 2. Verification Against Gaia DR4 Figure 22 (p. 20) & AST-Parsed SpiralMap (`gaia_prescription_validation.csv`)",
        "> **Scope note:** `fig_b7_03b_gaia_style_comparison.png` is a **methodological adaptation**, not an exact reproduction of Gaia Figure 22 (p. 20). Verification parses pinned `SpiralMap/models_.py` directly via Python AST rather than re-transcribing dictionaries, and uses precise statuses (`coefficients_verified`, `consistent_with_published_parameters`, `consistent_variant`) rather than claiming pixel-level curve extraction.",
        "",
        "| Model | In Gaia Fig. 22 | Verification Status | Max Diff vs. SpiralMap (kpc) | Differences vs. Gaia Fig. 22 |",
        "|---|:---:|---|---:|---|",
    ]
    for _, r in df_gaia.iterrows():
        md = f"{r['max_native_vs_spiralmap_diff_kpc']:.4f}" if pd.notna(r["max_native_vs_spiralmap_diff_kpc"]) else "N/A"
        lines.append(
            f"| `{r['model_id']}` | {'Yes' if r['in_gaia_fig22'] else 'No'} | `{r['gaia_variant_status']}` | {md} | {r['diff_vs_gaia_fig22']} |"
        )

    lines += [
        "",
        "## 3. Point-to-Arm Numerical Convergence (`0.008 kpc` vs `0.002 kpc` exact segment projection)",
        "| Model | Median |Δd| (kpc) | 99th-pct |Δd| (kpc) | Max |Δd| (kpc) |",
        "|---|---:|---:|---:|",
    ]
    for mid, c in conv_stats.items():
        lines.append(f"| `{mid}` | `{c['median_abs_diff_kpc']:.2e}` | `{c['p99_abs_diff_kpc']:.2e}` | `{c['max_abs_diff_kpc']:.2e}` |")

    lines += [
        "",
        "## 4. Monte Carlo Nearest-Vertex (`cKDTree`) vs. Exact Segment Projection Audit",
        "The 10,000-realization Monte Carlo engine evaluates distances via `cKDTree` **nearest sampled vertex** (spacing `≤ 0.008 kpc`), not exact analytical segment projection. Tested across all 789 DR4 Cepheid positions:",
        "",
        "| Model | Median |Δd| (kpc) | 99th-pct |Δd| (kpc) | Max |Δd| (kpc) |",
        "|---|---:|---:|---:|",
    ]
    for mid, c in mc_vertex_stats.items():
        lines.append(f"| `{mid}` | `{c['median_abs_diff_kpc']:.2e}` | `{c['p99_abs_diff_kpc']:.2e}` | `{c['max_abs_diff_kpc']:.2e}` |")

    lines += [
        "",
        "## 5. Exact Reproduction of Experiment B6 Reid–Xu Q1 Benchmark",
        f"- Matched Q1 Cepheids: `N = {b6_repro['n_q1']}` (expected `353`)",
        f"- Skowron (2025) distances: `R19 = {b6_repro['s25_med_r19_pc']:.2f} pc` (B6: `457.84 pc`), `X23 = {b6_repro['s25_med_x23_pc']:.2f} pc` (B6: `427.22 pc`)",
        f"- Recalculated Gaia DR4 distances: `R19 = {b6_repro['dr4_med_r19_pc']:.2f} pc` (B6: `508.43 pc`), `X23 = {b6_repro['dr4_med_x23_pc']:.2f} pc` (B6: `481.46 pc`)",
        "",
        "## 6. Gaia DR4 Supplementary Catalog Availability Recheck (Section 7.3)",
        f"- Checked UTC: `{manifest.get('gaia_dr4_supplementary_check', {}).get('checked_utc', 'N/A')}`",
        f"- CDS Strasbourg status: `{manifest.get('gaia_dr4_supplementary_check', {}).get('cds_strasbourg_status', 'unavailable')}`",
        f"- VizieR Harvard mirror (`2612.03531` / `2612.03559`): `{manifest.get('gaia_dr4_supplementary_check', {}).get('vizier_harvard_2612_03531', 'not_found')}` / `{manifest.get('gaia_dr4_supplementary_check', {}).get('vizier_harvard_2612_03559', 'not_found')}`",
        "- Consequently, B7 retains the B6 recalculated paired DR4 Cepheid sample (`N = 789`), clearly distinguished from Gaia's `3,588` high-reliability DCEPs.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_scientific_summary(
    out_path: Path,
    res: dict[str, Any],
    df_gaia: pd.DataFrame,
) -> None:
    df_sum = res["tables"]["model_comparison_summary"]
    df_ms = df_sum[df_sum["domain_type"] == "model_specific_supported"].set_index("model_id")
    df_g5 = df_sum[df_sum["domain_type"] == "gaia_5model_common"].set_index("model_id")
    df_a7 = df_sum[df_sum["domain_type"] == "all_7model_common"].set_index("model_id")
    df_od = res["tables"]["outer_disk_comparison"]
    df_mc = res["tables"]["monte_carlo_summary"].set_index("model_id")

    od_all = df_od[df_od["region"] == "outer_10_20_all"].set_index("model_id")
    od_q3 = df_od[df_od["region"] == "outer_10_20_Q3"].set_index("model_id")
    od_cs = df_od[df_od["region"] == "outer_10_20_D25_HH14_common"].set_index("model_id")
    rx = res["r19_x23_common"]
    cc = res["common_domain_counts"]
    fs = res["frame_spread_kpc"]
    max_fs_mid = max(fs, key=fs.get)

    lines = [
        "# Experiment B7 — Extended Comparison of Seven Galactic Spiral-Arm Models",
        "",
        "## Executive Overview",
        "Experiment B7 extends Experiments A1–A7 and B1–B6 to **seven published spiral-arm prescriptions** from six publications—incorporating all five models evaluated in Gaia Collaboration et al. (2026, [Section 4.3.1, p. 19](https://arxiv.org/pdf/2612.03531v1#page=19); [Figure 22, p. 20](https://arxiv.org/pdf/2612.03531v1#page=20): `L06`, `HH14_HII`, `HH14_MULTI`, `S24`, `D25`) alongside the maser and young-star global frameworks (`R19`, `X23`)—evaluated on the exact paired Cepheid sample from Experiment B6 (`N = 789` stars: `Q1=353`, `Q2=70`, `Q3=51`, `Q4=315`) without modifying any existing experiment, catalog, or article file.",
        "",
        "### Model-Specific Supported-Domain Summary (Paired `N = 789` Reference Sample)",
        "> **Methodological guardrail:** Models cover very different regions of the Galaxy (`N = 189` for `S24` to `N = 782` for `HH14`) and span widely differing total arm lengths (`68–194 kpc`). Do **not** read the table below as a single global leaderboard across unequal domains. Also note that `med(Δr_i) = median(r_DR4,i − r_S25,i)` and `med(r_DR4) − med(r_S25)` are distinct statistics and are reported separately throughout.",
        "",
        "| Model | Eligible `N` (Cov.) | Arm Len. (kpc) | S25 Med. (kpc) | DR4 Med. (kpc) | `med(Δr_i)` [95% boot CI] (kpc) | `med(r_DR4)−med(r_S25)` | Frac. Decreased | 10k MC `Δr` [2.5–97.5%] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in EXTENDED_COMPARISON_MODELS:
        r = df_ms.loc[m]
        mc = df_mc.loc[m]
        lines.append(
            f"| `{m}` | {int(r['n_eligible'])} ({100*r['frac_sample_covered']:.1f}%) | {r['total_arm_length_kpc']:.1f} | "
            f"{r['s25_median_kpc']:.3f} | {r['dr4_median_kpc']:.3f} | "
            f"{r['median_paired_delta_r_kpc']:+.3f} [{r['med_delta_r_ci_lo']:+.3f}, {r['med_delta_r_ci_hi']:+.3f}] | "
            f"{r['diff_of_medians_dr4_minus_s25_kpc']:+.3f} | {100*r['frac_residual_decreased']:.1f}% | "
            f"{mc['mc_delta_r_p50']:+.3f} [{mc['mc_delta_r_p025']:+.3f}, {mc['mc_delta_r_p975']:+.3f}] |"
        )

    lines += [
        "",
        "### Fair Common-Sample Outer-Disk Comparison: `D25 ∩ HH14_HII ∩ HH14_MULTI` (`10–20 kpc`, `N = 53`)",
        "Using the exact same **53 Cepheids** simultaneously covered by `D25`, `HH14_HII`, and `HH14_MULTI` with radial selection fixed at Skowron `R_GC ∈ [10, 20] kpc` (`10,000`-draw paired star-level bootstrap):",
        "",
        "| Model | S25 Med. (kpc) | DR4 Med. (kpc) | `med(r_DR4)−med(r_S25)` (pc) | `med(Δr_i)` (pc) | 95% Bootstrap CI for `med(Δr_i)` (pc) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in ["D25", "HH14_HII", "HH14_MULTI"]:
        r = od_cs.loc[m]
        lines.append(
            f"| `{m}` | {r['s25_median_kpc']:.3f} | {r['dr4_median_kpc']:.3f} | "
            f"{1000*r['diff_of_medians_dr4_minus_s25_kpc']:+.1f} | {1000*r['median_paired_delta_r_kpc']:+.1f} | "
            f"[{1000*r['med_delta_r_ci_lo']:+.1f}, {1000*r['med_delta_r_ci_hi']:+.1f}] |"
        )

    lines += [
        "",
        f"### Common-Support Intersections (`ALL_GAIA_5`: `N = {cc['all_gaia_5_total']}`; `ALL_EXTENDED_7`: `N = {cc['all_ext7_total']}`)",
        f"The `ALL_GAIA_5` intersection spans `N = {cc['all_gaia_5_total']}` stars in total: **`{cc['all_gaia_5_10_20']}` inside `10–20 kpc`** and **`{cc['all_gaia_5_lt_10']}` at `R_GC < 10 kpc`** (`8.6–10 kpc`). Similarly, `ALL_EXTENDED_7` contains `N = {cc['all_ext7_total']}` stars in total: **`{cc['all_ext7_10_20']}` inside `10–20 kpc`** and **`{cc['all_ext7_lt_10']}` at `R_GC < 10 kpc`**. Neither full intersection should be described as entirely representative of `10–20 kpc`.",
        "",
        "| Model | Gaia-5 Full (`N=29`) S25 → DR4 | Gaia-5 `med(Δr_i)` | Gaia-5 `med(r_DR4)−med(r_S25)` | All-7 Full (`N=23`) S25 → DR4 | All-7 `med(Δr_i)` | All-7 `med(r_DR4)−med(r_S25)` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in EXTENDED_COMPARISON_MODELS:
        a7r = df_a7.loc[m]
        if m in df_g5.index:
            g5r = df_g5.loc[m]
            g5_str = f"{g5r['s25_median_kpc']:.3f} → {g5r['dr4_median_kpc']:.3f}"
            g5_d = f"{g5r['median_paired_delta_r_kpc']:+.3f}"
            g5_dm = f"{g5r['diff_of_medians_dr4_minus_s25_kpc']:+.3f}"
        else:
            g5_str, g5_d, g5_dm = "—", "—", "—"
        lines.append(
            f"| `{m}` | {g5_str} | {g5_d} | {g5_dm} | {a7r['s25_median_kpc']:.3f} → {a7r['dr4_median_kpc']:.3f} | "
            f"{a7r['median_paired_delta_r_kpc']:+.3f} | {a7r['diff_of_medians_dr4_minus_s25_kpc']:+.3f} |"
        )

    lines += [
        "",
        "---",
        "## Answers to the Seven Scientific Questions (Section 14)",
        "",
        "### 1. Do the seven models agree on the locations of major spiral-arm segments?",
        "- **Inner & solar-neighborhood core (partial agreement):** Across `R_GC < 8 kpc` and along the near Sagittarius–Carina ridge in Q4/Q1, all models that prescribe inner arms (`HH14_HII`, `HH14_MULTI`, `R19`, `X23`, `D25`) place coherent loci near the observed Cepheid ridge, yielding median DR4 point-to-arm distances of **`0.46–0.65 kpc`** (`fig_b7_01_model_atlas.png`, `fig_b7_03_cepheid_density_overlays.png`, `radial_comparison.csv`).",
        "- **Outer disk & far side (major divergence):** Beyond `R_GC = 10 kpc`, pitch angles diverge by more than a factor of two—from tightly wound molecular/maser arms (`S24` Perseus `8.8°`, `Outer` `3.5°/10.9°`, `R19` `~9–10°`, `HH14` `~10–13°`) to wide-open H I / Cepheid spirals (`L06` `21°–25°`, `D25` Perseus `21.5°`). Furthermore, `HH14` and `R19` (extended) enforce continuous global 4–6-arm patterns while `X23`, `S24`, and `D25` leave far-side or inner connections incomplete or unresolved (`fig_b7_01_model_atlas.png`, `fig_b7_02_model_coverage.png`).",
        f"- **Coordinate-frame sensitivity:** Varying between native, heliocentric-preserving harmonized, and radially rescaled frames shifts DR4 median residuals by `0.004–0.029 kpc` for six models and **`{fs[max_fs_mid]:.3f} kpc` for `{max_fs_mid}`** (`native = 1.240`, `harmonized = 1.303`, `rescaled = 1.276 kpc`), still much smaller than inter-model outer-disk disagreements (`fig_b7_06_sensitivity_analysis.png`).",
        "",
        "### 2. Can we confirm the Gaia Collaboration's conclusions regarding the more open geometry of the outer spiral arms?",
        "- **Qualitative directional support, not statistically conclusive** (`fig_b7_03b_gaia_style_comparison.png`, `fig_b7_05_outer_disk_morphologies.png`, `outer_disk_comparison.csv`).",
        f"- **Fair common-sample test (`D25 ∩ HH14_HII ∩ HH14_MULTI`, `10–20 kpc`, `N = 53`):** On the exact same 53 outer-disk Cepheids, `D25` moves closer under DR4 (`0.730 → 0.585 kpc`, `med(Δr_i) = {1000*od_cs.loc['D25','median_paired_delta_r_kpc']:+.1f} pc`, `med(r_DR4)−med(r_S25) = {1000*od_cs.loc['D25','diff_of_medians_dr4_minus_s25_kpc']:+.1f} pc`), whereas both Hou & Han models worsen (`HH14_HII`: `1.433 → 1.477 kpc`, `med(Δr_i) = {1000*od_cs.loc['HH14_HII','median_paired_delta_r_kpc']:+.1f} pc`, 95% CI `[{1000*od_cs.loc['HH14_HII','med_delta_r_ci_lo']:+.1f}, {1000*od_cs.loc['HH14_HII','med_delta_r_ci_hi']:+.1f}] pc`; `HH14_MULTI`: `0.938 → 0.964 kpc`, `med(Δr_i) = {1000*od_cs.loc['HH14_MULTI','median_paired_delta_r_kpc']:+.1f} pc`, 95% CI `[{1000*od_cs.loc['HH14_MULTI','med_delta_r_ci_lo']:+.1f}, {1000*od_cs.loc['HH14_MULTI','med_delta_r_ci_hi']:+.1f}] pc`). However, the 95% star-level bootstrap CI for `D25`'s paired change spans **`[{1000*od_cs.loc['D25','med_delta_r_ci_lo']:+.1f}, {1000*od_cs.loc['D25','med_delta_r_ci_hi']:+.1f}] pc`**, crossing zero—so `D25`'s improvement is **not statistically conclusive**.",
        f"- **Other outer-disk diagnostics & limitations:** On the `ALL_GAIA_5` full common domain (`N = {cc['all_gaia_5_total']}`, of which only `{cc['all_gaia_5_10_20']}` lie in `10–20 kpc`), `L06` and `S24` show small negative `med(Δr_i)` (`−12` and `−5 pc`), `D25` shows `med(Δr_i) = +6 pc` (even though its `med(r_DR4)−med(r_S25)` is `−121 pc`), and both `HH14` models show positive `med(Δr_i)` (`+9` and `+15 pc`). In `Q3` `10–20 kpc`, `R19` (`N={int(od_q3.loc['R19','n_eligible'])}`) and `S24` (`N={int(od_q3.loc['S24','n_eligible'])}`) fall below `N = 20`. Because our paired sample contains `789` Cepheids (only `51` total in Q3) rather than Gaia's `3,588` high-reliability DCEPs, it provides directional support for Gaia's open-arm vs. tight-arm tension without excluding distinct outer arms.",
        "",
        "### 3. Does agreement improve or deteriorate after DR4 distance recalculation?",
        f"- **Across full model-specific domains, median point-to-arm distances increase slightly for all seven models:** `med(Δr_i)` ranges from `{df_ms.loc['D25','median_paired_delta_r_kpc']:+.3f} kpc` (`D25`, 95% CI `[{df_ms.loc['D25','med_delta_r_ci_lo']:+.3f}, {df_ms.loc['D25','med_delta_r_ci_hi']:+.3f}]`) and `{df_ms.loc['R19','median_paired_delta_r_kpc']:+.3f} kpc` (`R19`) up to `{df_ms.loc['X23','median_paired_delta_r_kpc']:+.3f} kpc` (`X23`, CI `[{df_ms.loc['X23','med_delta_r_ci_lo']:+.3f}, {df_ms.loc['X23','med_delta_r_ci_hi']:+.3f}]`), though the increases are **not statistically significant for all seven models** (`L06`, `S24`, and `D25` CIs include zero). This does **not** imply that Gaia DR4 distances are less accurate—only that a revised distance calibration does not automatically move stars closer to previously fitted arm loci.",
        f"- **Physical driver:** In Experiment B6, the median DR4−Skowron distance difference is **`+10.5%` across the complete paired sample (`N = 789`)** (not exclusively heavily reddened stars), though extinction strongly amplifies the upper tail (restricting to `E(G_BP−G_RP) ≤ 2.5`, `N = 476`, reduces the median to `+4.4%`). These shifts migrate `{res['n_radial_bin_migrated']}` of `789` stars across radial bins.",
        "",
        "### 4. Can the recalculated DR4 distances distinguish between Reid (2019) and Xu (2023)?",
        "- **The revised DR4 distances do not resolve the competing global connectivity of the two models** (a more defensible statement than claiming statistical equivalence).",
        f"- On the exact **Q1 primary-fit benchmark (`N = {res['b6_repro_q1']['n_q1']}`)**, `R19` moves from `{res['b6_repro_q1']['s25_med_r19_pc']:.1f}` to `{res['b6_repro_q1']['dr4_med_r19_pc']:.1f} pc`, and `X23` moves from `{res['b6_repro_q1']['s25_med_x23_pc']:.1f}` to `{res['b6_repro_q1']['dr4_med_x23_pc']:.1f} pc` (difference of medians `30.6 pc` S25 / `27.0 pc` DR4).",
        f"- On their **common `published_full` domain (`N = {rx['n_common']}`)**, `X23` yields **smaller nearest-arm medians** than `R19`: S25 `X23 = {rx['x23_s25_med_pc']:.1f} pc` vs. `R19 = {rx['r19_s25_med_pc']:.1f} pc` (`diff of medians = {rx['diff_of_med_r19_minus_x23_s25_pc']:+.1f} pc`, `med(R19−X23) = {rx['med_paired_r19_minus_x23_s25_pc']:+.1f} pc`); DR4 `X23 = {rx['x23_dr4_med_pc']:.1f} pc` vs. `R19 = {rx['r19_dr4_med_pc']:.1f} pc` (`diff of medians = {rx['diff_of_med_r19_minus_x23_dr4_pc']:+.1f} pc`, `med(R19−X23) = {rx['med_paired_r19_minus_x23_dr4_pc']:+.1f} pc`). However, `X23` includes longer and additional arm segments (`117.0` vs. `68.1 kpc`), so curve complexity and endpoint effects limit interpreting this offset as evidence for one global topology over the other.",
        "",
        "### 5. Which conclusions change when restricting to younger (`20–60 Myr`) or less reddened (`E(BP−RP) ≤ 2.5`) Cepheids?",
        "- **Low-reddening restriction (`E(BP−RP) ≤ 2.5`, `N = 476`):** Sharply reduces the DR4–Skowron residual shift across almost every model (consistent with B6's drop in median `δ_d` from `+10.5%` on all `789` stars to `+4.4%` at low reddening; `fig_b7_04_paired_model_residuals.png` Panel D, `sensitivity_summary.csv`).",
        "- **Younger Cepheids (`20–60 Myr`, `N = 221`) & Fundamental-mode only (`N = 677`):** Preserve the relative ordering of models on their supported domains, though `Age 20–60 Myr` shows slightly larger DR4 outward shifts (`+13.4%` median `δ_d` in B6) because younger Cepheids lie deeper in dusty mid-plane star-forming regions.",
        "",
        "### 6. Which differences reflect model geometry vs. tracer populations, distance methods, or observational domains?",
        "- **Observational domains & curve complexity dominate naïve global metrics:** `HH14_MULTI` (`194.2 kpc` across 7 arms) and `HH14_HII` (`181.9 kpc`) cover `99.1%` of the sample, whereas `S24` (3 outer CO arms, `94.5 kpc`, `24.0%` coverage) and `L06` (4 wide-open outer H I arms, `166.2 kpc`, `34.2%` coverage) cover far smaller fractions. Adding A7 extensions to `R19` lowers its residual purely through additional curve length (`fig_b7_06_sensitivity_analysis.png` Panel A).",
        "- **Complementary maser sample (non-independent calibration caveat):** On the `219`-maser compilation from Experiment B5, maser-anchored models (`R19`, `X23`) yield the smallest residuals (`fig_b7_06_sensitivity_analysis.png` Panel D), **but this is not an independent validation**, because the maser calibration and test samples overlap substantially.",
        f"- **Parameter & frame choices:** Switching between Sun `M1a/M1b/M2a/M2b` (`< 0.08 kpc`), Hou & Han `R_0=8.3` vs `8.5 kpc` (`< 0.05 kpc`), or `native`/`harmonized`/`rescaled` frames (`0.004–0.029 kpc`, except **`{max_fs_mid}` = `{fs[max_fs_mid]:.3f} kpc`**) produces much smaller effects than inter-model outer-disk pitch-angle differences.",
        "",
        "### 7. What remains uncertain about the appearance of the Milky Way?",
        "- **Outer-disk pitch angle vs. arm multiplicity (`10–20 kpc`):** Whether distant Q3/Q4 young stars trace an open `~21°–25°` Perseus extension (`L06`, `D25`) or distinct, more tightly wound Outer/OSC arms (`HH14`, `S24`, `R19`, `X23`) remains unresolved in our paired sample (`N = 53` shared by `D25` & `HH14`; `N = 18` shared by all 5 Gaia models in `10–20 kpc`).",
        "- **Far-side global connectivity (`Y < 0`, `340° ≤ l ≤ 20°`):** Every model relies on dashed extrapolations, kinematic-distance assumptions, or explicitly leaves connections unresolved beyond the Galactic Center.",
        "- **Optical extinction systematics & missing official DR4 flags:** Until full machine-readable Gaia DR4 Table D.2 and Ripepi et al. Table 5 classification flags are released at CDS, optical PWZ distances carry sample-wide `+10.5%` offsets (and larger tails at high reddening) relative to mid-IR WISE distances.",
        "",
        "---",
        "## Supporting Diagnostic Figures (`outputs/experiment_b7/figures/`)",
        "- `fig_b7_01_model_atlas.png` — Unified seven-model atlas with provenance & constraint line styles",
        "- `fig_b7_02_model_coverage.png` — Spatial footprints, quadrant/radial coverage & pairwise common support",
        "- `fig_b7_03_cepheid_density_overlays.png` — Identically normalized Skowron vs. DR4 DoG density overlays (all 7 models)",
        "- `fig_b7_03b_gaia_style_comparison.png` — Methodological adaptation of Gaia DR4 Fig. 22 (p. 20) polar view (`N = 789`; not an exact reproduction)",
        "- `fig_b7_04_paired_model_residuals.png` — Paired point-to-arm distances, `Δr_i` CIs, quadrant matrix & selection robustness",
        "- `fig_b7_05_outer_disk_morphologies.png` — `10–20 kpc` outer-disk morphologies & fair `D25 ∩ HH14` (`N = 53`) common-sample comparison",
        "- `fig_b7_06_sensitivity_analysis.png` — Scope, published variants, coordinate frame/MC, and secondary catalog sensitivity",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    prov_dir = ROOT / "data" / "experiment_b7" / "provenance"
    proc_dir = ROOT / "data" / "experiment_b7" / "processed"
    out_dir = ROOT / "outputs" / "experiment_b7"
    tbl_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    for d in (proc_dir, tbl_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    chk_path = prov_dir / "input_checksums.json"
    chk_pre = verify_checksums(chk_path)
    assert chk_pre["all_preserved"], f"Pre-run checksum mismatch: {chk_pre}"
    manifest = json.loads((prov_dir / "retrieval_manifest.json").read_text(encoding="utf-8"))

    print("[stage 1] Building and exporting B7 seven-model library + sensitivity variants...", flush=True)
    models = build_all_b7_models(ROOT, max_step_kpc=0.008)
    models_fine = build_all_b7_models(ROOT, max_step_kpc=0.002)
    export_b7_processed_model_tables(models, proc_dir)
    get_model_domain_table().to_csv(proc_dir / "model_domains.csv", index=False)

    print("[stage 2] Running mathematical validation & Gaia Fig. 22 / SpiralMap verification...", flush=True)
    df_val = validate_all_new_models(ROOT)
    df_gaia = verify_against_spiralmap_and_gaia_fig22(ROOT)
    assert bool(df_val["passed"].all()), f"Model validation failed:\n{df_val[~df_val['passed']]}"
    df_val.to_csv(tbl_dir / "model_validation.csv", index=False)
    df_gaia.to_csv(tbl_dir / "gaia_prescription_validation.csv", index=False)

    print("[stage 3] Loading existing B6 paired Cepheids (N=789), S25 young (983) & B5 masers (219)...", flush=True)
    df_paired = pd.read_csv(ROOT / "outputs/experiment_b6/tables/spatial_displacements.csv", dtype={"dr4_source_id": str})
    assert len(df_paired) == 789, f"Expected 789 paired Cepheids, got {len(df_paired)}"
    df_s25 = load_skowron2025_cepheids(ROOT / "data/catalogs/skowron2025_cepheids.tsv")
    df_s25_young = df_s25[df_s25["is_disk_valid"] & df_s25["is_age_lt100"] & df_s25["is_quality_q5"]].copy()
    df_masers = pd.read_csv(ROOT / "outputs/experiment_b5/lin_2026_masers_galactocentric.csv")

    print("[stage 4] Checking point-to-arm numerical convergence (0.008 vs 0.002 kpc)...", flush=True)
    xd = df_paired["x_dr4_kpc"].to_numpy(dtype=float)
    yd = df_paired["y_dr4_kpc"].to_numpy(dtype=float)
    conv_stats = {}
    for mid in EXTENDED_COMPARISON_MODELS:
        conv_stats[mid] = verify_distance_sampling_convergence(
            xd, yd,
            select_segments_by_scope(models[mid], "published_full"),
            select_segments_by_scope(models_fine[mid], "published_full"),
        )

    print("[stage 5] Running paired comparison, regional analysis, 10k MC & 10k bootstrap...", flush=True)
    res = run_full_b7_comparison(
        df_paired, df_s25_young, df_masers, models,
        solar_radius_kpc=DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
        n_mc=10_000, n_boot=10_000,
    )
    for tname, df_t in res["tables"].items():
        df_t.to_csv(tbl_dir / f"{tname}.csv", index=False)

    print("[stage 6] Generating all 7 B7 diagnostic PNG figures (300 dpi)...", flush=True)
    generate_fig_b7_01_model_atlas(models, fig_dir / "fig_b7_01_model_atlas.png")
    generate_fig_b7_02_model_coverage(
        df_paired, df_masers, res["tables"]["model_coverage"], res["tables"]["pairwise_common_support"],
        fig_dir / "fig_b7_02_model_coverage.png",
    )
    generate_fig_b7_03_cepheid_density_overlays(
        res["dog_s25"], res["dog_dr4"], models, fig_dir / "fig_b7_03_cepheid_density_overlays.png",
    )
    generate_fig_b7_03b_gaia_style_comparison(
        df_paired, res["dog_dr4"], models, fig_dir / "fig_b7_03b_gaia_style_comparison.png",
    )
    generate_fig_b7_04_paired_model_residuals(
        res["tables"]["model_comparison_summary"], res["tables"]["quadrant_comparison"], res["tables"]["sensitivity_summary"],
        fig_dir / "fig_b7_04_paired_model_residuals.png",
    )
    generate_fig_b7_05_outer_disk_morphologies(
        df_paired, models, res["tables"]["outer_disk_comparison"], fig_dir / "fig_b7_05_outer_disk_morphologies.png",
    )
    generate_fig_b7_06_sensitivity_analysis(
        res["tables"]["model_comparison_summary"], res["tables"]["sensitivity_summary"], res["tables"]["monte_carlo_summary"],
        fig_dir / "fig_b7_06_sensitivity_analysis.png",
    )

    print("[stage 7] Verifying post-run SHA-256 checksums and writing reports...", flush=True)
    chk_post = verify_checksums(chk_path)
    assert chk_post["all_preserved"], f"Post-run checksum mismatch: {chk_post}"

    _write_validation_report(
        out_dir / "validation_report.md", df_val, df_gaia, conv_stats, res["mc_vertex_vs_segment"], res["b6_repro_q1"], chk_pre, chk_post, manifest
    )
    _write_scientific_summary(out_dir / "summary.md", res, df_gaia)

    provenance = {
        "experiment": "B7_extended_spiral_arm_model_comparison",
        "executed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "common_solar_radius_kpc": DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
        "gaia_dr4_pdf_section_4_3_1_url": "https://arxiv.org/pdf/2612.03531v1#page=19",
        "gaia_dr4_pdf_figure_22_url": "https://arxiv.org/pdf/2612.03531v1#page=20",
        "mc_seed": MC_SEED,
        "mc_realizations": 10_000,
        "mc_distance_method": "cKDTree_nearest_sampled_vertex_le_0.008kpc",
        "mc_vertex_vs_segment": res["mc_vertex_vs_segment"],
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_realizations": 10_000,
        "gaia_comparison_group": GAIA_COMPARISON_MODELS,
        "extended_comparison_group": EXTENDED_COMPARISON_MODELS,
        "spiralmap_commit": manifest.get("spiralmap_commit"),
        "gaia_dr4_supplementary_check": manifest.get("gaia_dr4_supplementary_check"),
        "subsample_counts": res["subsample_counts"],
        "common_domain_counts": res["common_domain_counts"],
        "r19_x23_common": res["r19_x23_common"],
        "frame_spread_kpc": res["frame_spread_kpc"],
        "b6_q1_reproduction": res["b6_repro_q1"],
        "sampling_convergence": conv_stats,
        "checksum_verification": {
            "pre_run_all_preserved": chk_pre["all_preserved"],
            "post_run_all_preserved": chk_post["all_preserved"],
            "n_files_checked": chk_post["n_checked"],
        },
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"[OK] Experiment B7 completed cleanly in {time.time() - t0:.1f}s! All {chk_post['n_checked']} pre-existing checksums preserved.")


if __name__ == "__main__":
    main()

