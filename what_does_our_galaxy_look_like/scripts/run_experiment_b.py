#!/usr/bin/env python3
"""Run Experiment B (B1-B3): catalog validation, Q<5 filtering, paired statistics, and figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.catalogs import load_skowron2025_cepheids, load_xu2023_masers
from milky_way_spiral_structure.coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    heliocentric_to_galactocentric,
)
from milky_way_spiral_structure.geometry import (
    analytical_arc_length,
    distance_points_to_polylines,
    sample_segment_curve,
)
from milky_way_spiral_structure.models import load_all_models
from milky_way_spiral_structure.plotting_b import (
    generate_fig_b1_spatial_coverage,
    generate_fig_b2_uncertainties_and_vertical,
    generate_fig_b3_nearest_arm_comparison,
    generate_fig_b4_discrimination_map,
    generate_fig_b5_smoothing_sensitivity,
)


def _model_polylines(segments, solar_r: float) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        (c["x_kpc"], c["y_kpc"])
        for c in (
            sample_segment_curve(
                s,
                step_deg=0.1,
                max_spacing_kpc=0.05,
                frame_mode="harmonized",
                target_solar_radius_kpc=solar_r,
            )
            for s in segments
        )
    ]


def _summarize_sample(name: str, df: pd.DataFrame, d_r19, d_x23, d_d25) -> dict:
    # Use native D25 azimuth (R_sun = 8.277 kpc) for exact D25 fit-domain selection
    if "in_d25_native_domain" in df.columns:
        in_d25 = df["in_d25_native_domain"].to_numpy()
    else:
        x_d, y_d = heliocentric_to_galactocentric(
            df["dist_kpc"].to_numpy(),
            df["glon_deg"].to_numpy(),
            df["glat_deg"].to_numpy(),
            solar_radius_kpc=8.277,
        )
        beta_d = np.rad2deg(np.arctan2(x_d, y_d))
        in_d25 = (beta_d >= -90.0) & (beta_d <= 0.0)
    d_d25_sub = d_d25[in_d25]
    return {
        "sample": name,
        "n_stars": int(len(df)),
        "median_d_R19_kpc": float(np.median(d_r19)),
        "p90_d_R19_kpc": float(np.percentile(d_r19, 90)),
        "frac_lt_0p3_R19": float(np.mean(d_r19 < 0.3)),
        "frac_lt_0p5_R19": float(np.mean(d_r19 < 0.5)),
        "frac_lt_1p0_R19": float(np.mean(d_r19 < 1.0)),
        "median_d_X23_kpc": float(np.median(d_x23)),
        "p90_d_X23_kpc": float(np.percentile(d_x23, 90)),
        "frac_lt_0p3_X23": float(np.mean(d_x23 < 0.3)),
        "frac_lt_0p5_X23": float(np.mean(d_x23 < 0.5)),
        "frac_lt_1p0_X23": float(np.mean(d_x23 < 1.0)),
        "n_in_d25_native_domain": int(in_d25.sum()),
        "median_d_D25_in_domain_kpc": float(np.median(d_d25_sub)) if d_d25_sub.size else np.nan,
        "frac_lt_0p5_D25_in_domain": float(np.mean(d_d25_sub < 0.5)) if d_d25_sub.size else np.nan,
    }


def _paired_bootstrap_median_diff(
    d_r19: np.ndarray,
    d_x23: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = d_r19.size
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(np.median(d_r19[idx]) - np.median(d_x23[idx]))
    return {
        "n_stars": int(n),
        "n_boot": int(n_boot),
        "observed_diff_kpc": float(np.median(d_r19) - np.median(d_x23)),
        "ci95_low_kpc": float(np.percentile(diffs, 2.5)),
        "ci95_high_kpc": float(np.percentile(diffs, 97.5)),
    }


def _mc_paired_distance_sensitivity(
    df: pd.DataFrame,
    polys_r19: list[tuple[np.ndarray, np.ndarray]],
    polys_x23: list[tuple[np.ndarray, np.ndarray]],
    frac_err: float,
    solar_r: float,
    n_draws: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    d0 = df["dist_kpc"].to_numpy()
    l0 = df["glon_deg"].to_numpy()
    b0 = df["glat_deg"].to_numpy()
    med_r19, med_x23, med_diff = [], [], []
    for _ in range(n_draws):
        d_draw = np.clip(d0 * rng.normal(1.0, frac_err, size=d0.size), 0.05, None)
        x, y = heliocentric_to_galactocentric(d_draw, l0, b0, solar_radius_kpc=solar_r)
        mr = float(np.median(distance_points_to_polylines(x, y, polys_r19)))
        mx = float(np.median(distance_points_to_polylines(x, y, polys_x23)))
        med_r19.append(mr)
        med_x23.append(mx)
        med_diff.append(mr - mx)
    return {
        "frac_err": frac_err,
        "n_draws": n_draws,
        "med_R19_mean_kpc": float(np.mean(med_r19)),
        "med_R19_std_kpc": float(np.std(med_r19)),
        "med_X23_mean_kpc": float(np.mean(med_x23)),
        "med_X23_std_kpc": float(np.std(med_x23)),
        "paired_diff_mean_kpc": float(np.mean(med_diff)),
        "paired_diff_std_kpc": float(np.std(med_diff)),
        "paired_diff_p2p5_kpc": float(np.percentile(med_diff, 2.5)),
        "paired_diff_p97p5_kpc": float(np.percentile(med_diff, 97.5)),
    }


def main() -> None:
    solar_r = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
    out_dir = ROOT / "outputs" / "experiment_b"
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    masers = load_xu2023_masers(solar_radius_kpc=solar_r)
    cepheids = load_skowron2025_cepheids(solar_radius_kpc=solar_r, max_disk_dist_kpc=25.0)
    models = load_all_models()

    # B1: Save sources beyond the adopted 25 kpc distance limit
    beyond = cepheids[~cepheids["is_disk_valid"]][
        ["Cat", "ID", "GLON", "GLAT", "dist_kpc", "e_dist_kpc", "Age", "Q"]
    ].sort_values("dist_kpc", ascending=False)
    beyond.to_csv(tbl_dir / "cepheids_beyond_25kpc_limit.csv", index=False)

    # Samples: Q<5 primary + unfiltered sensitivity
    c_disk = cepheids[cepheids["is_disk_valid"]]
    samples = {
        "masers_all": masers,
        "masers_f_lt_20pct": masers[masers["is_high_precision"]],
        "cepheids_disk_le25kpc": c_disk,
        "cepheids_age_lt100_q5": c_disk[c_disk["is_age_lt100"] & c_disk["is_quality_q5"]],
        "cepheids_age_lt100_all": c_disk[c_disk["is_age_lt100"]],
        "cepheids_age_20_60_q5": c_disk[c_disk["is_age_20_60"] & c_disk["is_quality_q5"]],
        "cepheids_age_20_60_all": c_disk[c_disk["is_age_20_60"]],
    }

    cov_rows = []
    for sname, sdf in samples.items():
        for q in (1, 2, 3, 4):
            qdf = sdf[sdf["quadrant"] == q]
            cov_rows.append(
                {
                    "sample": sname,
                    "quadrant": q,
                    "n_stars": int(len(qdf)),
                    "median_dist_kpc": float(qdf["dist_kpc"].median()) if len(qdf) else np.nan,
                    "p95_dist_kpc": float(np.percentile(qdf["dist_kpc"], 95)) if len(qdf) else np.nan,
                    "max_dist_kpc": float(qdf["dist_kpc"].max()) if len(qdf) else np.nan,
                    "median_abs_z_kpc": float(np.median(np.abs(qdf["z_kpc"]))) if len(qdf) else np.nan,
                }
            )
    pd.DataFrame(cov_rows).to_csv(tbl_dir / "quadrant_coverage_b1_b2.csv", index=False)

    # B3: Nearest-arm distances (harmonized R_sun = 8.122 kpc)
    polys_r19 = _model_polylines(models["R19_fitted"], solar_r)
    polys_x23 = _model_polylines(models["X23_maser"], solar_r)
    polys_d25 = _model_polylines(models["D25_fitted"], solar_r)

    summary_rows, all_dists_parts, quad_dist_rows = [], [], []
    for sname, sdf in samples.items():
        x, y = sdf["x_kpc"].to_numpy(), sdf["y_kpc"].to_numpy()
        d_r19 = distance_points_to_polylines(x, y, polys_r19)
        d_x23 = distance_points_to_polylines(x, y, polys_x23)
        d_d25 = distance_points_to_polylines(x, y, polys_d25)
        summary_rows.append(_summarize_sample(sname, sdf, d_r19, d_x23, d_d25))
        part = pd.DataFrame(
            {
                "sample": sname,
                "quadrant": sdf["quadrant"].to_numpy(),
                "beta_deg": sdf["beta_deg"].to_numpy(),
                "dist_kpc": sdf["dist_kpc"].to_numpy(),
                "d_R19_kpc": d_r19,
                "d_X23_kpc": d_x23,
                "d_D25_kpc": d_d25,
            }
        )
        all_dists_parts.append(part)
        for q in (1, 2, 3, 4):
            qp = part[part["quadrant"] == q]
            quad_dist_rows.append(
                {
                    "sample": sname,
                    "quadrant": q,
                    "n_stars": int(len(qp)),
                    "median_d_R19_kpc": float(qp["d_R19_kpc"].median()) if len(qp) else np.nan,
                    "median_d_X23_kpc": float(qp["d_X23_kpc"].median()) if len(qp) else np.nan,
                    "frac_lt_0p5_R19": float(np.mean(qp["d_R19_kpc"] < 0.5)) if len(qp) else np.nan,
                    "frac_lt_0p5_X23": float(np.mean(qp["d_X23_kpc"] < 0.5)) if len(qp) else np.nan,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(tbl_dir / "nearest_arm_summary_b3.csv", index=False)
    quad_dist_df = pd.DataFrame(quad_dist_rows)
    quad_dist_df.to_csv(tbl_dir / "nearest_arm_by_quadrant_b3.csv", index=False)
    all_dists_df = pd.concat(all_dists_parts, ignore_index=True)

    # Paired Q1 (Q<5) overlap breakdown & bootstrap
    q1_part = all_dists_df[(all_dists_df["sample"] == "cepheids_age_lt100_q5") & (all_dists_df["quadrant"] == 1)]
    r19_hit = q1_part["d_R19_kpc"].to_numpy() < 0.5
    x23_hit = q1_part["d_X23_kpc"].to_numpy() < 0.5
    q1_overlap = {
        "n_stars": int(len(q1_part)),
        "both_lt_500pc": int(np.sum(r19_hit & x23_hit)),
        "r19_only_lt_500pc": int(np.sum(r19_hit & ~x23_hit)),
        "x23_only_lt_500pc": int(np.sum(~r19_hit & x23_hit)),
        "neither_lt_500pc": int(np.sum(~r19_hit & ~x23_hit)),
        "paired_bootstrap": _paired_bootstrap_median_diff(
            q1_part["d_R19_kpc"].to_numpy(), q1_part["d_X23_kpc"].to_numpy(), n_boot=2000, seed=42
        ),
    }

    # Paired MC distance-uncertainty sensitivity on Q1 young Cepheids (Q<5)
    c_yng_q1 = samples["cepheids_age_lt100_q5"]
    c_yng_q1 = c_yng_q1[c_yng_q1["quadrant"] == 1]
    mc_4_q1 = _mc_paired_distance_sensitivity(c_yng_q1, polys_r19, polys_x23, 0.04, solar_r, n_draws=200, seed=42)
    mc_6_q1 = _mc_paired_distance_sensitivity(c_yng_q1, polys_r19, polys_x23, 0.06, solar_r, n_draws=200, seed=43)

    # Multi-radius X23 Perseus-Sagittarius bifurcation audit
    inter_x, inter_y = 2.243478, -5.487655 + (solar_r - 8.15)
    c_yng_all = samples["cepheids_age_lt100_all"]
    c_yng_q5 = samples["cepheids_age_lt100_q5"]
    ps_rows = []
    for rad in (0.5, 1.0, 1.5, 2.0, 3.0):
        dm = np.hypot(masers["x_kpc"] - inter_x, masers["y_kpc"] - inter_y)
        da = np.hypot(c_yng_all["x_kpc"] - inter_x, c_yng_all["y_kpc"] - inter_y)
        dq = np.hypot(c_yng_q5["x_kpc"] - inter_x, c_yng_q5["y_kpc"] - inter_y)
        ps_rows.append(
            {
                "radius_kpc": rad,
                "masers": int((dm <= rad).sum()),
                "young_cepheids_all": int((da <= rad).sum()),
                "young_cepheids_q5": int((dq <= rad).sum()),
            }
        )
    ps_df = pd.DataFrame(ps_rows)
    ps_df.to_csv(tbl_dir / "x23_ps_bifurcation_radius_audit.csv", index=False)

    # Record D19-1169 / stars within 1.5 kpc explicitly
    near_ps = c_yng_all[np.hypot(c_yng_all["x_kpc"] - inter_x, c_yng_all["y_kpc"] - inter_y) <= 1.5][
        ["ID", "GLON", "GLAT", "dist_kpc", "Age", "Q"]
    ].to_dict(orient="records")

    # Total fitted arm lengths (for explicit comparison with Lin et al. 2026)
    total_len_r19 = float(sum(analytical_arc_length(s) for s in models["R19_fitted"]))
    total_len_x23 = float(sum(analytical_arc_length(s) for s in models["X23_maser"]))

    meta = {
        "solar_radius_harmonized_kpc": solar_r,
        "total_fitted_arm_length_kpc": {"R19_fitted": total_len_r19, "X23_maser": total_len_x23},
        "lin2026_extended_arm_length_kpc_reference": {"R19": 222.5, "X23": 172.8},
        "skowron2025_beyond_25kpc_count": int(len(beyond)),
        "q1_young_cepheids_q5_comparison": q1_overlap,
        "mc_paired_q1_q5_4pct": mc_4_q1,
        "mc_paired_q1_q5_6pct": mc_6_q1,
        "x23_ps_within_1p5kpc_stars": near_ps,
    }
    with open(tbl_dir / "experiment_b_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Generate B1-B5 figures
    generate_fig_b1_spatial_coverage(masers, cepheids, fig_dir / "fig_b1_spatial_coverage.png", solar_r=solar_r)
    generate_fig_b2_uncertainties_and_vertical(masers, cepheids, fig_dir / "fig_b2_uncertainties_and_vertical.png")
    generate_fig_b3_nearest_arm_comparison(all_dists_df, quad_dist_df, fig_dir / "fig_b3_nearest_arm_comparison.png")
    generate_fig_b4_discrimination_map(models, cepheids, fig_dir / "fig_b4_discrimination_map.png", solar_r=solar_r)
    generate_fig_b5_smoothing_sensitivity(models, cepheids, fig_dir / "fig_b5_smoothing_sensitivity.png", solar_r=solar_r)

    print("=== Revised Experiment B Complete ===")
    print(json.dumps(meta, indent=2))
    print("\n--- Nearest-Arm Summary ---")
    print(summary_df[["sample", "n_stars", "median_d_R19_kpc", "frac_lt_0p5_R19", "median_d_X23_kpc", "frac_lt_0p5_X23", "n_in_d25_native_domain", "median_d_D25_in_domain_kpc"]].to_string(index=False))
    print("\n--- X23 P-S Radius Audit ---")
    print(ps_df.to_string(index=False))


if __name__ == "__main__":
    main()
