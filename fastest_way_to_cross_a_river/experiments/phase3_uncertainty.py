"""Task P3-6: Bootstrap propagation of empirical velocity-profile uncertainty and Figure P3-5."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments._phase2_plot_style import (
    BLUE_MAIN,
    GREEN_ACCENT,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    RED_ACCENT,
    SESSION_COLORS,
    TEAL_MAIN,
    PanelSpec,
    add_shared_bottom_legend,
    create_four_panel_card_figure,
    style_data_axes,
)
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata
from river_crossing.phase3.uncertainty_propagation import (
    run_uncertainty_propagation_experiments,
    save_uncertainty_outputs,
)


def render_figure_p3_5(
    config: Phase3Config,
    tables: dict[str, pd.DataFrame],
) -> Path:
    """Render Figure P3-5: Uncertainty in Optimal Navigation (Section 16)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p5_uncertainty.png"

    sec_id = str(config.reference["section"])
    blk = int(config.uncertainty["primary_block_size"])
    V_ref = float(config.reference["boat_speed_m_s"])

    fig, axes = create_four_panel_card_figure(
        "Epistemic Mean-Current Uncertainty in Optimal Navigation (PY13)",
        "Block-2 bootstrap propagation of stationary stage-mean ADCP profiles (not turbulence)",
        (
            PanelSpec("A", "Conditional Crossing Times (S1)", "Finite times (34/1000 N2 unreachable)", "blue"),
            PanelSpec("B", "Feasibility Fractions vs Boat Speed", "Bootstrap reachability on S1 and S2 (E3)", "teal"),
            PanelSpec("C", "Curved-Route Spatial Quantiles", "95% pointwise bands across four stages", "purple"),
            PanelSpec("D", "Fixed-Policy Arrival Errors", "Open-loop run of mean-profile heading", "orange"),
        ),
        has_bottom_legend=True,
    )
    ax_a, ax_b, ax_c, ax_d = axes

    rep_df = tables["bootstrap_navigation_replicates"]

    # Panel A: PY13 S1 E3 at V=1.5 m/s comparing Straight, Constant-Heading, and Optimal distributions
    sub_s1 = rep_df[
        (rep_df["section_id"] == sec_id)
        & (rep_df["hydraulic_stage"] == "S1")
        & (rep_df["reconstruction_id"] == "E3_smooth_hermite")
        & (rep_df["block_size"] == blk)
        & np.isclose(rep_df["boat_speed_m_s"], V_ref)
    ]
    t_opt_s1 = sub_s1["optimal_time_s"].dropna().to_numpy(dtype=np.float64)
    t_cst_s1 = sub_s1["constant_heading_time_s"].dropna().to_numpy(dtype=np.float64)
    t_str_s1 = sub_s1["straight_time_s"].dropna().to_numpy(dtype=np.float64)
    n_str_unr = int((sub_s1["straight_status"] == "unreachable").sum())

    bins_a = np.linspace(65.0, 120.0, 38)
    if t_opt_s1.size > 0:
        ax_a.hist(t_opt_s1, bins=bins_a, color=PURPLE_MAIN, alpha=0.72, edgecolor="#ffffff", label="Optimal (N4)", zorder=5)
    if t_cst_s1.size > 0:
        ax_a.hist(t_cst_s1, bins=bins_a, color=TEAL_MAIN, alpha=0.62, edgecolor="#ffffff", label="Const heading (N3)", zorder=4)
    if t_str_s1.size > 0:
        ax_a.hist(
            np.clip(t_str_s1, 65.0, 119.5),
            bins=bins_a,
            color=ORANGE_MAIN,
            alpha=0.58,
            edgecolor="#ffffff",
            label=f"Straight N2 ({t_str_s1.size} fin; {n_str_unr} unreach.)",
            zorder=3,
        )
    style_data_axes(ax_a, "Conditional finite time T [s] (PY13 S1)", "Finite replicate count")
    ax_a.set_xlim(65.0, 120.0)
    ax_a.legend(loc="upper right", fontsize=12.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Straight and constant-heading feasibility fractions vs boat speed for S1 and S2 (E3)
    rch_df = tables["bootstrap_reachability_statistics"]
    for stg, col in [("S1", BLUE_MAIN), ("S2", ORANGE_MAIN)]:
        g = rch_df[
            (rch_df["section_id"] == sec_id)
            & (rch_df["hydraulic_stage"] == stg)
            & (rch_df["reconstruction_id"] == "E3_smooth_hermite")
            & (rch_df["block_size"] == blk)
        ].sort_values("boat_speed_m_s")
        if not g.empty:
            ax_b.plot(
                g["boat_speed_m_s"],
                100.0 * g["P_hat_straight"],
                color=col,
                linestyle=":",
                marker="o",
                linewidth=2.7,
                label=f"{stg} straight",
                zorder=4,
            )
            ax_b.plot(
                g["boat_speed_m_s"],
                100.0 * g["P_hat_constant_heading"],
                color=col,
                linestyle="--",
                marker="s",
                linewidth=2.7,
                label=f"{stg} const heading",
                zorder=5,
            )

    ax_b.axvline(V_ref, color=NAVY, linestyle=":", linewidth=1.5, zorder=2)
    style_data_axes(ax_b, "Boat propulsion speed V [m/s]", "Feasible fraction [%]")
    ax_b.set_ylim(-4.0, 105.0)
    ax_b.legend(loc="lower right", fontsize=12.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel C: Pointwise 95% curved-segment trajectory quantiles across S3, S1, S2, S2Bis (E3)
    tq_df = tables["bootstrap_trajectory_quantiles"]
    ax_c.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.4, zorder=2)
    for stg in ["S3", "S1", "S2", "S2Bis"]:
        gq = tq_df[
            (tq_df["section_id"] == sec_id)
            & (tq_df["hydraulic_stage"] == stg)
            & (tq_df["reconstruction_id"] == "E3_smooth_hermite")
            & (tq_df["block_size"] == blk)
            & (tq_df["regime_subset"] == "all_reconstructed")
        ].sort_values("y_river_m")
        if not gq.empty:
            col = SESSION_COLORS[stg]
            ax_c.fill_betweenx(
                gq["y_river_m"],
                gq["x_q025_m"],
                gq["x_q975_m"],
                color=col,
                alpha=0.22,
                zorder=3,
            )
            ax_c.plot(gq["x_q50_m"], gq["y_river_m"], color=col, linewidth=2.8, zorder=5)

    style_data_axes(ax_c, "Curved-segment longitudinal x [m]", "Transverse y [m]")

    # Panel D: Fixed-policy arrival-error distributions across S3, S1, S2, S2Bis (E3, V=1.5 m/s)
    stages = ["S3", "S1", "S2", "S2Bis"]
    err_data: list[np.ndarray] = []
    for stg in stages:
        sub_e = rep_df[
            (rep_df["section_id"] == sec_id)
            & (rep_df["hydraulic_stage"] == stg)
            & (rep_df["reconstruction_id"] == "E3_smooth_hermite")
            & (rep_df["block_size"] == blk)
            & np.isclose(rep_df["boat_speed_m_s"], V_ref)
        ]
        err_data.append(sub_e["fixed_policy_arrival_error_m"].dropna().to_numpy(dtype=np.float64))

    ax_d.axhline(0.0, color=NAVY, linewidth=1.6, zorder=2)
    ax_d.axhspan(-2.0, 2.0, facecolor=GREEN_ACCENT, alpha=0.12, zorder=1)
    parts = ax_d.violinplot(err_data, positions=[1, 2, 3, 4], showmedians=True, showextrema=False, widths=0.62)
    for body, stg in zip(parts["bodies"], stages):  # type: ignore[arg-type]
        body.set_facecolor(SESSION_COLORS[stg])
        body.set_edgecolor(NAVY)
        body.set_alpha(0.68)
    parts["cmedians"].set_color(NAVY)  # type: ignore[union-attr]
    parts["cmedians"].set_linewidth(2.4)  # type: ignore[union-attr]

    # Overlay 2.5th-97.5th whiskers
    for pos, arr, stg in zip([1, 2, 3, 4], err_data, stages):
        if arr.size >= 3:
            q025, q975 = np.percentile(arr, [2.5, 97.5])
            ax_d.plot([pos, pos], [q025, q975], color=SESSION_COLORS[stg], linewidth=2.8, zorder=5)
            ax_d.scatter([pos, pos], [q025, q975], color=SESSION_COLORS[stg], s=40, zorder=6)

    ax_d.set_xticks([1, 2, 3, 4])
    ax_d.set_xticklabels(stages)
    style_data_axes(ax_d, "Hydraulic stage at PY13 (E3, V = 1.50 m/s)", "Arrival error dx [m]")

    handles = [
        mlines.Line2D([], [], color=SESSION_COLORS["S3"], linewidth=3.0, label="S3 (114.4 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S1"], linewidth=3.0, label="S1 (214.5 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S2"], linewidth=3.0, label="S2 (313.0 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S2Bis"], linewidth=3.0, label="S2Bis (416.1 m3/s)"),
        mpatches.Patch(facecolor=GREEN_ACCENT, alpha=0.20, edgecolor=GREEN_ACCENT, label="+/-2 m arrival band"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=5, fontsize=15.8)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3_6(
    config: Phase3Config,
    repo: Phase2BRepository | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Execute Task P3-6 bootstrap uncertainty propagation and render Figure P3-5."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "uncertainty"
    tables, unc_meta = run_uncertainty_propagation_experiments(config, repo)
    save_uncertainty_outputs(out_dir, tables, unc_meta)
    render_figure_p3_5(config, tables)
    write_phase3_execution_metadata(
        config,
        executed_tasks=["P3-6_uncertainty_propagation"],
        extra_diagnostics={
            "bootstrap_pilot_quad_max_diff_s": unc_meta["fast_panel_vs_adaptive_quad_pilot_max_diff_s"],
            "bootstrap_invalid_replicates": unc_meta["n_invalid_replicates_total"],
        },
    )
    return tables, unc_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Task P3-6 uncertainty propagation.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    tables, meta = run_p3_6(cfg)
    print(
        f"[P3-6] Evaluated {len(tables['bootstrap_navigation_replicates'])} bootstrap replicates "
        f"(pilot quad max diff = {meta['fast_panel_vs_adaptive_quad_pilot_max_diff_s']:.3e} s) and Figure P3-5."
    )


if __name__ == "__main__":
    main()
