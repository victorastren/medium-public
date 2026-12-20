#!/usr/bin/env python3
"""Phase 2 Task 2.11.7 & Section 4: Solver integration validation, velocity-regime figure, and --run-all driver."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP_DIR.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(SRC_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments._phase2_plot_style import (  # noqa: E402
    BLUE_MAIN,
    GREEN_ACCENT,
    MUTED_SLATE,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    PanelSpec,
    RED_ACCENT,
    TEAL_MAIN,
    add_shared_bottom_legend,
    create_two_panel_card_figure,
    style_data_axes,
)
from experiments.phase2_bathymetry import run_phase2_bathymetry  # noqa: E402
from experiments.phase2_comparisons import run_phase2_comparisons  # noqa: E402
from experiments.phase2_inventory import run_phase2_inventory  # noqa: E402
from experiments.phase2_quality_control import run_phase2_quality_control  # noqa: E402
from experiments.phase2_reconstruction import run_phase2_reconstruction  # noqa: E402
from experiments.phase2_registration import run_phase2_registration  # noqa: E402
from experiments.phase2_uncertainty import run_phase2_uncertainty  # noqa: E402
from experiments.phase2_velocity_profiles import run_phase2_velocity_profiles  # noqa: E402
from river_crossing.adcp import (  # noqa: E402
    Phase2Config,
    ReconstructedScenario,
    StageAPreparedDataset,
    prepare_stage_a_dataset,
    quantify_profile_uncertainty,
    reconstruct_bathymetry_and_navigable_domains,
    reconstruct_near_bank_scenarios,
    reconstruct_transverse_profiles,
    run_phase1_solver_integration_validation,
)
from river_crossing.solvers import solve_optimal_longitudinal  # noqa: E402


def generate_navigation_regimes_figure(
    all_scenarios: dict[tuple[str, str], dict[str, ReconstructedScenario]],
    boot_sum_df: pd.DataFrame,
    out_png: Path,
) -> Path:
    """Render Section 4 velocity-scale regime diagram + Phase 1 empirical trajectory demonstration."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = create_two_panel_card_figure(
        "Empirical Velocity Thresholds and Optimal Crossing Validation",
        "Critical speed regimes across sessions and Phase 1 solver integration",
        (
            PanelSpec("A", "Critical velocity scales at PY13", "Minimum, mean, and peak currents", "teal"),
            PanelSpec("B", "Validated empirical crossings", "PY13 S2Bis paths (V = 1.5 m/s)", "orange"),
        ),
        has_bottom_legend=True,
    )

    # Panel A: Velocity ranges [U_min, U_max] and mean U across PY13 stable hydraulic stages ordered by Q
    ax_a = axes[0]
    ordered_sessions = ["S3", "S1", "S4", "S2", "S4Bis", "S2Bis"]
    q_labels = ["S3", "S1", "S4", "S2", "S4Bis", "S2Bis"]
    x_pos = np.arange(len(ordered_sessions), dtype=np.float64)
    boot_p = boot_sum_df.set_index(["section_id", "session_id"])

    for idx, sess_id in enumerate(ordered_sessions):
        sc_e1 = all_scenarios[("PY13", sess_id)]["E1_linear_bank_zero"]
        sc_e0 = all_scenarios[("PY13", sess_id)]["E0_measured_only"]

        u_max = sc_e1.flow.max_velocity()
        u_mean_e1 = sc_e1.flow.mean_velocity()
        u_min_e0 = sc_e0.flow.min_velocity()

        # Full-width [0, U_max] bar (light) and observed-core [U_min^E0, U_max] bar (solid)
        ax_a.plot([idx, idx], [0.0, u_max], color="#cbd5e1", linewidth=9.0, solid_capstyle="round", zorder=2)
        ax_a.plot([idx, idx], [u_min_e0, u_max], color=TEAL_MAIN, linewidth=9.0, solid_capstyle="round", zorder=3)

        # Peak U_max with 95% bootstrap CI cap, mean U_E1, and observed minimum U_min^E0
        ci_hi = float(boot_p.loc[("PY13", sess_id), "measured_U_max_ci_high_m_s"])
        ci_lo = float(boot_p.loc[("PY13", sess_id), "measured_U_max_ci_low_m_s"])
        ax_a.errorbar(
            [idx],
            [u_max],
            yerr=[[max(0.0, u_max - ci_lo)], [max(0.0, ci_hi - u_max)]],
            fmt="o",
            color=RED_ACCENT,
            markersize=9,
            capsize=5,
            elinewidth=1.8,
            zorder=6,
        )
        ax_a.scatter([idx], [u_mean_e1], color=NAVY, s=95, marker="D", zorder=7)
        ax_a.scatter([idx], [u_min_e0], color=BLUE_MAIN, s=75, marker="s", zorder=6)

    # Example candidate boat speed lines placed in open space on the left
    for v_ref, ls_v in ((1.0, ":"), (1.5, "--"), (2.0, ":")):
        col_v = ORANGE_MAIN if v_ref == 1.5 else MUTED_SLATE
        ax_a.axhline(v_ref, color=col_v, linestyle=ls_v, linewidth=2.0, zorder=4)
        ax_a.text(
            -0.54,
            v_ref + 0.04,
            f"V = {v_ref:.1f} m/s",
            fontsize=13.8,
            fontweight="bold",
            color=col_v,
            ha="left",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.90},
            zorder=5,
        )

    style_data_axes(ax_a, r"PY13 stable stage (118 to 433 $\mathrm{m^3/s}$)", "Current velocity scale (m/s)")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(q_labels)
    ax_a.set_xlim(-0.62, 5.48)
    ax_a.set_ylim(-0.05, 2.55)

    # Panel B: Validated Phase 1 trajectories in PY13 S2Bis at V = 1.5 m/s (where U_max > V!)
    ax_b = axes[1]
    V_demo = 1.5
    scen_s2 = all_scenarios[("PY13", "S2Bis")]
    demo_specs = [
        ("E3_smooth_hermite", NAVY, "-", 3.0),
        ("E4_clearance_2.0m", BLUE_MAIN, "--", 2.7),
        ("E0_measured_only", GREEN_ACCENT, "-.", 2.7),
    ]
    for sc_id, col, ls, lw in demo_specs:
        sc = scen_s2[sc_id]
        res = solve_optimal_longitudinal(sc.flow, river_width=sc.flow.river_width, boat_speed=V_demo, n_samples=501)
        if res.success:
            y_phys = sc.navigable_y_min_m + res.y
            ax_b.plot(res.x, y_phys, color=col, linestyle=ls, linewidth=lw, zorder=5)
            ax_b.scatter([res.x[0], res.x[-1]], [y_phys[0], y_phys[-1]], color=col, s=55, zorder=6)

    ax_b.axvline(0.0, color=MUTED_SLATE, linestyle=":", linewidth=1.7, zorder=2)
    style_data_axes(ax_b, "Downstream displacement x (m)", "Transverse position y (m)")
    ax_b.set_ylim(0.0, scen_s2["E3_smooth_hermite"].wetted_width_m)

    handles = [
        Line2D([0], [0], color=TEAL_MAIN, lw=6.0),
        Line2D([0], [0], color=RED_ACCENT, marker="o", lw=0, markersize=8),
        Line2D([0], [0], color=NAVY, marker="D", lw=0, markersize=8),
        Line2D([0], [0], color=NAVY, lw=3.0, ls="-"),
        Line2D([0], [0], color=BLUE_MAIN, lw=2.7, ls="--"),
        Line2D([0], [0], color=GREEN_ACCENT, lw=2.7, ls="-."),
    ]
    labels = [
        "Observed velocity span",
        r"Peak current $U_{\max}$",
        "Mean current U",
        "Optimal path (E3 full)",
        "Optimal path (2 m clearance)",
        "Optimal path (E0 core)",
    ]
    add_shared_bottom_legend(fig, handles, labels, ncol=3, bbox_y=0.005, fontsize=18.0)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def run_phase2_navigation_validation(
    stage_a: StageAPreparedDataset | None = None,
    all_scenarios: dict[tuple[str, str], dict[str, ReconstructedScenario]] | None = None,
    boot_sum_df: pd.DataFrame | None = None,
    nav_val_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Execute Task 2.11.7 solver integration checks and render Section 4 velocity-regime figure."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    if all_scenarios is None or boot_sum_df is None:
        _, _, nav_df = reconstruct_bathymetry_and_navigable_domains(
            sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config
        )
        tb_df, mp_df, _, _, _ = reconstruct_transverse_profiles(
            sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config
        )
        _, boot_sum_df = quantify_profile_uncertainty(tb_df, mp_df, sa.bank_geometries, sa.config)
        all_scenarios, _, _, _ = reconstruct_near_bank_scenarios(mp_df, nav_df, sa.bank_geometries, sa.config)

    if nav_val_df is None:
        nav_val_df = run_phase1_solver_integration_validation(all_scenarios, sa.config)
    out_csv = ROOT_DIR / "outputs" / "phase2" / "comparisons" / "navigation_integration_validation.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    nav_val_df.to_csv(out_csv, index=False)

    f8 = generate_navigation_regimes_figure(
        all_scenarios,
        boot_sum_df,
        ROOT_DIR / "outputs" / "figures" / "fig_phase2_p8_navigation_regimes.png",
    )

    n_unsupp = int(nav_val_df["requires_unsupported_interior_hold"].sum())
    max_opt_gap = float(nav_val_df["optimality_gap_dimless"].dropna().abs().max())
    max_end_err = float(nav_val_df["optimal_endpoint_error_m"].dropna().max())
    max_zerm_diff = float(nav_val_df["zermelo_vs_longitudinal_abs_diff_s"].dropna().max())

    print(f"[OK] Saved Phase 1 solver integration validation ({len(nav_val_df)} runs) -> {out_csv}")
    print(f"     Unsupported interior holding-arc cases triggered: {n_unsupp}")
    print(f"     Max |optimality_gap|: {max_opt_gap:.3e} | Max endpoint error: {max_end_err:.3e} m")
    print(f"     Max |T_zermelo - T_longitudinal| on smooth regular runs: {max_zerm_diff:.3e} s")
    print(f"[OK] Rendered Figure P2-8 -> {f8}")
    return nav_val_df


def run_complete_phase2_pipeline() -> None:
    """Execute all 9 Phase 2 tasks in one coherent in-memory pass."""
    print("=== Preparing Stage A dataset from 2010_Genissiat_data.zip ===")
    sa = prepare_stage_a_dataset(Phase2Config.from_toml())
    run_phase2_inventory(sa)
    run_phase2_registration(sa)
    run_phase2_quality_control(sa)
    bathy_df, geom_df, nav_df = run_phase2_bathymetry(sa)
    tb_df, mp_df, _, diag_df, _ = run_phase2_velocity_profiles(sa, bathy_df=bathy_df)
    _, boot_sum_df = run_phase2_uncertainty(sa, tr_binned_df=tb_df, mean_profiles_df=mp_df)
    all_scenarios, _, _, _ = run_phase2_reconstruction(
        sa, mean_profiles_df=mp_df, nav_sensitivity_df=nav_df
    )
    _, _, _, _, nav_val_df = run_phase2_comparisons(
        sa,
        bathy_df=bathy_df,
        geom_df=geom_df,
        nav_df=nav_df,
        tb_df=tb_df,
        mp_df=mp_df,
        diag_df=diag_df,
        boot_sum_df=boot_sum_df,
        all_scenarios=all_scenarios,
    )
    run_phase2_navigation_validation(
        sa, all_scenarios=all_scenarios, boot_sum_df=boot_sum_df, nav_val_df=nav_val_df
    )
    print("=== Complete Phase 2 empirical pipeline finished successfully! ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 solver integration validation and full pipeline runner.")
    parser.add_argument("--run-all", action="store_true", help="Run all Phase 2 tasks and generate all figures.")
    args = parser.parse_args()
    if args.run_all:
        run_complete_phase2_pipeline()
    else:
        run_phase2_navigation_validation()

