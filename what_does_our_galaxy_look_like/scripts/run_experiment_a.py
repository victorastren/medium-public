#!/usr/bin/env python3
"""Run Experiment A: reconstruct, validate, compare, and plot R19, X23, and D25."""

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

from milky_way_spiral_structure.comparisons import (
    compare_named_arm_radial_differences,
    compare_nearest_curve_distances,
    compute_radii_at_azimuth,
    summarize_model_coverage,
)
from milky_way_spiral_structure.coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from milky_way_spiral_structure.geometry import find_log_spiral_intersection, find_tangencies
from milky_way_spiral_structure.models import load_all_models, load_connections
from milky_way_spiral_structure.plotting import (
    generate_fig_a1_independent_models,
    generate_fig_a2_overlaid_models,
    generate_fig_a3_ln_radius_vs_azimuth,
    generate_fig_a4_quantitative_differences,
    generate_fig_a5_constrained_vs_unconstrained,
    generate_fig_a6_parameter_sensitivity,
)
from milky_way_spiral_structure.uncertainties import first_order_radius_sigma


def main() -> None:
    out_dir = ROOT / "outputs" / "experiment_a"
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    models = load_all_models()
    connections = load_connections()

    # 1. Coverage & arc-length validation
    coverage_df = summarize_model_coverage(models)
    coverage_df.to_csv(tbl_dir / "model_coverage_and_arclength.csv", index=False)

    # 2. Radii at beta = 0 deg (both native and harmonized heliocentric-preserving)
    beta0_native_df = compute_radii_at_azimuth(models, azimuth_deg=0.0, frame_mode="native")
    beta0_harm_df = compute_radii_at_azimuth(
        models,
        azimuth_deg=0.0,
        frame_mode="harmonized",
        target_solar_radius_kpc=DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    )
    beta0_df = pd.concat([beta0_native_df, beta0_harm_df], ignore_index=True)
    beta0_df.to_csv(tbl_dir / "radii_at_beta_0deg.csv", index=False)

    # 3. Radial differences over overlapping azimuth intervals
    r19_x23_pairs = [
        ("Norma", "R19_Norma", "X23_maser_Norma"),
        ("Scutum-Centaurus vs Norma", "R19_Scutum_Centaurus", "X23_maser_Norma"),
        ("Sagittarius-Carina vs Sagittarius", "R19_Sagittarius_Carina", "X23_maser_Sagittarius"),
        ("Sagittarius-Carina vs Carina", "R19_Sagittarius_Carina", "X23_maser_Carina"),
        ("Local", "R19_Local", "X23_maser_Local"),
        ("Perseus", "R19_Perseus", "X23_maser_Perseus"),
        ("Outer", "R19_Outer", "X23_maser_Outer"),
    ]
    dr_r19_x23_df, profiles_r19_x23 = compare_named_arm_radial_differences(
        models["R19_fitted"], models["X23_maser"], step_deg=0.1, pairs=r19_x23_pairs
    )
    dr_r19_x23_df["pair_group"] = "R19_vs_X23_maser"

    dr_r19_d25_df, _ = compare_named_arm_radial_differences(
        models["R19_fitted"], models["D25_fitted"], step_deg=0.1
    )
    dr_r19_d25_df["pair_group"] = "R19_vs_D25"

    dr_x23_d25_df, _ = compare_named_arm_radial_differences(
        models["X23_maser"], models["D25_fitted"], step_deg=0.1
    )
    dr_x23_d25_df["pair_group"] = "X23_maser_vs_D25"

    dr_all_df = pd.concat([dr_r19_x23_df, dr_r19_d25_df, dr_x23_d25_df], ignore_index=True)
    dr_all_df.to_csv(tbl_dir / "radial_differences_summary.csv", index=False)

    # 4. Bidirectional nearest-curve distances: native and harmonized modes
    nearest_native_dfs = [
        compare_nearest_curve_distances("R19", models["R19_fitted"], "X23", models["X23_maser"], 0.05, frame_mode="native"),
        compare_nearest_curve_distances("R19", models["R19_fitted"], "D25", models["D25_fitted"], 0.05, frame_mode="native"),
        compare_nearest_curve_distances("X23", models["X23_maser"], "D25", models["D25_fitted"], 0.05, frame_mode="native"),
    ]
    nearest_harm_dfs = [
        compare_nearest_curve_distances("R19", models["R19_fitted"], "X23", models["X23_maser"], 0.05, frame_mode="harmonized"),
        compare_nearest_curve_distances("R19", models["R19_fitted"], "D25", models["D25_fitted"], 0.05, frame_mode="harmonized"),
        compare_nearest_curve_distances("X23", models["X23_maser"], "D25", models["D25_fitted"], 0.05, frame_mode="harmonized"),
    ]
    nearest_all_df = pd.concat(nearest_native_dfs, ignore_index=True)
    nearest_harm_df = pd.concat(nearest_harm_dfs, ignore_index=True)
    nearest_all_df.to_csv(tbl_dir / "nearest_curve_distances.csv", index=False)
    nearest_harm_df.to_csv(tbl_dir / "nearest_curve_distances_harmonized.csv", index=False)

    # Sensitivity table comparing native vs. harmonized (geometry-only)
    ng = nearest_all_df[nearest_all_df["mode"] == "geometry_only"][["direction", "median_dist_kpc", "rms_dist_kpc", "max_dist_kpc"]].reset_index(drop=True)
    hg = nearest_harm_df[nearest_harm_df["mode"] == "geometry_only"][["direction", "median_dist_kpc", "rms_dist_kpc", "max_dist_kpc"]].reset_index(drop=True)
    sens_df = ng.merge(hg, on="direction", suffixes=("_native", "_harmonized"))
    sens_df["delta_median_kpc"] = sens_df["median_dist_kpc_harmonized"] - sens_df["median_dist_kpc_native"]
    sens_df["delta_rms_kpc"] = sens_df["rms_dist_kpc_harmonized"] - sens_df["rms_dist_kpc_native"]
    sens_df["delta_max_kpc"] = sens_df["max_dist_kpc_harmonized"] - sens_df["max_dist_kpc_native"]
    sens_df.to_csv(tbl_dir / "harmonization_sensitivity.csv", index=False)

    # 5. Tangencies (native R_sun)
    tan_rows = []
    for key in ("R19_fitted", "X23_maser", "D25_fitted"):
        for seg in models[key]:
            tan_rows.extend(find_tangencies(seg, solar_radius_kpc=seg.native_solar_radius_kpc))
    tangencies_df = pd.DataFrame(tan_rows)
    tangencies_df.to_csv(tbl_dir / "spiral_arm_tangencies.csv", index=False)

    # 6. X23 Perseus-Sagittarius bifurcation benchmark
    x23_map = {s.segment_id: s for s in models["X23_maser"]}
    inter = find_log_spiral_intersection(x23_map["X23_maser_Perseus"], x23_map["X23_maser_Sagittarius"])
    # Sensitivity at intersection
    _, sig_p, _ = first_order_radius_sigma(inter["beta_deg"], x23_map["X23_maser_Perseus"])
    _, sig_s, _ = first_order_radius_sigma(inter["beta_deg"], x23_map["X23_maser_Sagittarius"])
    inter["sigma_r_perseus_kpc"] = float(sig_p)
    inter["sigma_r_sagittarius_kpc"] = float(sig_s)

    metadata = {
        "comparison_solar_radius_kpc": DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
        "x23_perseus_sagittarius_intersection": inter,
        "max_arc_length_rel_err": float(coverage_df["arc_length_rel_err"].max()),
        "models_loaded": {k: len(v) for k, v in models.items()},
        "connections_documented": {k: len(v["connections"]) for k, v in connections["models"].items()},
    }
    with open(tbl_dir / "experiment_a_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 7. Generate exploratory figures A1-A6 (A1 & A2 explicitly in harmonized R_sun = 8.122 kpc frame)
    generate_fig_a1_independent_models(models, fig_dir / "fig_a1_independent_models.png", frame_mode="harmonized")
    generate_fig_a2_overlaid_models(models, fig_dir / "fig_a2_overlaid_models.png", frame_mode="harmonized")
    generate_fig_a3_ln_radius_vs_azimuth(models, fig_dir / "fig_a3_ln_radius_vs_azimuth.png")
    generate_fig_a4_quantitative_differences(profiles_r19_x23, nearest_all_df, dr_all_df, fig_dir / "fig_a4_quantitative_differences.png")
    generate_fig_a5_constrained_vs_unconstrained(
        models,
        fig_dir / "fig_a5_constrained_vs_unconstrained.png",
        q4_tangency_priors=connections["models"]["R19"].get("q4_tangency_priors", []),
    )
    generate_fig_a6_parameter_sensitivity(models, fig_dir / "fig_a6_parameter_sensitivity.png")

    print("=== Experiment A Complete ===")
    print(f"Tables written to:  {tbl_dir}")
    print(f"Figures written to: {fig_dir}")
    print(f"Max arc-length rel error: {metadata['max_arc_length_rel_err']:.2e}")
    print(f"X23 P-S intersection: {json.dumps(inter, indent=2)}")
    print("\n--- Geometry-only nearest-curve distances (native vs harmonized) ---")
    print(sens_df.to_string(index=False))
    print("\n--- Radial differences (R19 vs X23 masers) ---")
    print(dr_r19_x23_df[["comparison", "overlap_span_deg", "mean_signed_dr_kpc", "median_abs_dr_kpc", "rms_dr_kpc", "max_abs_dr_kpc"]].to_string(index=False))


if __name__ == "__main__":
    main()

