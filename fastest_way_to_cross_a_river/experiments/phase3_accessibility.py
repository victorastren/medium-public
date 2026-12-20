"""Task P3-5: Near-bank accessibility, clearance and depth sweeps, and Figure P3-4."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments._phase2_plot_style import (
    AMBER_ACCENT,
    BLUE_MAIN,
    GREEN_ACCENT,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    RED_ACCENT,
    SESSION_COLORS,
    SLATE,
    TEAL_MAIN,
    PanelSpec,
    add_shared_bottom_legend,
    create_four_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp.data_models import save_parquet
from river_crossing.phase3.accessibility import run_accessibility_experiments
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata


def render_figure_p3_4(
    config: Phase3Config,
    repo: Phase2BRepository,
    tables: dict[str, pd.DataFrame],
) -> Path:
    """Render Figure P3-4: Near-Bank Accessibility and Navigable Domain Constraints (Section 16)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p4_accessibility.png"

    sec_id = str(config.reference["section"])
    V_ref = float(config.reference["boat_speed_m_s"])

    fig, axes = create_four_panel_card_figure(
        "Near-Bank Accessibility and High-Discharge Reachability (PY13)",
        "Sensitivity to near-bank continuations and clearance d (endpoints shift to y = d, L - d)",
        (
            PanelSpec("A", "Near-Bank Continuations (S2Bis)", "Right-bank observed vs extrapolated zone", "blue"),
            PanelSpec("B", "Minimum Accessible Current vs d", "Reachability threshold u_min,d < V", "teal"),
            PanelSpec("C", "Crossing Time vs Clearance d", "Endpoints shift inward to (0, d), (0, L - d)", "orange"),
            PanelSpec("D", "High-Discharge Routes (PY13 S2Bis)", "Shifted endpoints (0, d) to (0, L - d)", "purple"),
        ),
        has_bottom_legend=True,
    )
    ax_a, ax_b, ax_c, ax_d = axes

    # Panel A: Near-bank velocity continuations E0, E1, E2(p=0.25, 0.5, 2.0), E3 near right bank (0..18 m) at S2Bis
    scen_e0 = repo.get_scenario(sec_id, "S2Bis", "E0_measured_only")
    y_a_obs = scen_e0.observed_y_min_m
    y_zoom = np.linspace(0.0, 18.0, 301, dtype=np.float64)
    ax_a.axvspan(0.0, y_a_obs, facecolor="#fef3c7", alpha=0.45, zorder=1)
    ax_a.axvline(y_a_obs, color="#94a3b8", linestyle="--", linewidth=1.4, zorder=2)
    ax_a.text(0.55 * y_a_obs, 1.52, "Unmeasured", fontsize=12.2, fontweight="bold", color=AMBER_ACCENT, ha="center", va="center", rotation=90)

    for cid, lbl, col, ls, lw in [
        ("E1_linear_bank_zero", "E1 Linear", BLUE_MAIN, "--", 2.5),
        ("E2_power_p0.25", "E2 Power (p=0.25)", RED_ACCENT, ":", 2.6),
        ("E2_power_p0.50", "E2 Power (p=0.50)", ORANGE_MAIN, "-.", 2.4),
        ("E2_power_p2.00", "E2 Power (p=2.00)", GREEN_ACCENT, ":", 2.4),
        ("E3_smooth_hermite", "E3 Smooth Hermite", PURPLE_MAIN, "-", 3.2),
    ]:
        sc = repo.get_scenario(sec_id, "S2Bis", cid)
        ax_a.plot(y_zoom, sc.flow.velocity(y_zoom), color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)

    y_obs_k, u_obs_k = repo.get_observed_knots(sec_id, "S2Bis")
    obs_mask = y_obs_k <= 18.0
    ax_a.scatter(y_obs_k[obs_mask], u_obs_k[obs_mask], color=NAVY, s=45, zorder=6, label="Observed bins")
    ax_a.axhline(V_ref, color=SLATE, linestyle=":", linewidth=1.6, zorder=3)
    style_data_axes(ax_a, "Distance from right bank y [m]", "Velocity u_x(y) [m/s]")
    ax_a.set_xlim(0.0, 18.0)
    ax_a.set_ylim(0.0, 2.15)
    ax_a.legend(loc="lower right", fontsize=12.4, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Minimum accessible current u_{min,d} vs bank clearance d for S3, S1, S2, S2Bis
    cl_df = tables["bank_clearance_sweep"]
    sub_cl = cl_df[cl_df["section_id"] == sec_id]
    ax_b.axhline(V_ref, color=RED_ACCENT, linestyle="--", linewidth=2.0, zorder=3)
    ax_b.text(0.25, V_ref + 0.04, "Reachability ceiling V = 1.50 m/s", fontsize=13.2, fontweight="bold", color=RED_ACCENT)

    for stg in ["S3", "S1", "S2", "S2Bis"]:
        g = sub_cl[sub_cl["hydraulic_stage"] == stg].sort_values("clearance_m")
        col = SESSION_COLORS[stg]
        ax_b.plot(
            g["clearance_m"],
            g["min_accessible_current_m_s"],
            color=col,
            marker="o",
            markersize=6.5,
            linewidth=2.7,
            zorder=4,
        )

    style_data_axes(ax_b, "Minimum bank clearance d [m]", "Min current u_min,d [m/s]")
    ax_b.set_xlim(-0.2, 8.3)
    ax_b.set_ylim(0.0, 1.95)

    # Panel C: Crossing time T* vs bank clearance d (unreachable marked explicitly with 'x', never fake finite numbers!)
    for stg in ["S3", "S1", "S2", "S2Bis"]:
        g = sub_cl[sub_cl["hydraulic_stage"] == stg].sort_values("clearance_m")
        col = SESSION_COLORS[stg]
        feas = g[g["optimal_reachable"] == True]  # noqa: E712
        unr = g[g["optimal_reachable"] == False]  # noqa: E712
        if not feas.empty:
            ax_c.plot(
                feas["clearance_m"],
                feas["optimal_time_s"],
                color=col,
                marker="o",
                markersize=6.5,
                linewidth=2.7,
                zorder=4,
            )
        if not unr.empty:
            # Place explicit unreachable 'x' symbols along top diagnostic band without connecting lines
            y_band = 296.0
            ax_c.scatter(
                unr["clearance_m"],
                np.full(len(unr), y_band),
                color=col,
                marker="x",
                s=115,
                linewidths=2.8,
                zorder=6,
            )

    ax_c.axhspan(282.0, 312.0, facecolor="#fee2e2", alpha=0.50, zorder=2)
    ax_c.text(
        4.0,
        296.0,
        "Unreachable band (x)",
        fontsize=12.6,
        fontweight="bold",
        color=RED_ACCENT,
        ha="center",
        va="center",
    )
    style_data_axes(ax_c, "Minimum bank clearance d [m]", "Crossing time T* [s]")
    ax_c.set_xlim(-0.2, 8.3)
    ax_c.set_ylim(34.0, 312.0)

    # Panel D: High-discharge S2Bis trajectories in physical river coordinates under different clearances
    tr_df = tables["accessibility_trajectories"]
    L_s2bis = repo.get_scenario(sec_id, "S2Bis", "E3_smooth_hermite").wetted_width_m
    ax_d.axhline(0.0, color=NAVY, linewidth=2.0, zorder=3)
    ax_d.axhline(L_s2bis, color=NAVY, linewidth=2.0, zorder=3)
    ax_d.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.5, zorder=2)

    demo_clearances = [
        (0.0, PURPLE_MAIN, "-", "d = 0.0 m (92.7 s)"),
        (1.0, BLUE_MAIN, "--", "d = 1.0 m (107.6 s)"),
        (2.0, ORANGE_MAIN, "-.", "d = 2.0 m (133.6 s)"),
        (4.0, RED_ACCENT, ":", "d = 4.0 m"),
    ]
    for dv, col, ls, lbl in demo_clearances:
        sid = f"accessibility_{sec_id}_S2Bis_clearance_{dv:.2f}m"
        sub_t = tr_df[tr_df["scenario_id"] == sid]
        if not sub_t.empty:
            t_end = float(sub_t["time_s"].iloc[-1])
            lbl_full = f"d = {dv:.1f} m ({t_end:.1f} s)"
            ax_d.plot(sub_t["x_m"], sub_t["y_m"], color=col, linestyle=ls, linewidth=2.9, label=lbl_full, zorder=5)
            ax_d.scatter(
                [float(sub_t["x_m"].iloc[0]), float(sub_t["x_m"].iloc[-1])],
                [float(sub_t["y_m"].iloc[0]), float(sub_t["y_m"].iloc[-1])],
                color=col,
                edgecolor="#ffffff",
                s=70,
                zorder=6,
            )

    style_data_axes(ax_d, "Longitudinal coordinate x [m]", "Transverse position y [m]")
    ax_d.set_ylim(-2.5, L_s2bis + 3.5)
    ax_d.legend(loc="lower right", fontsize=13.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    handles = [
        mlines.Line2D([], [], color=SESSION_COLORS["S3"], marker="o", linewidth=2.7, label="S3 (114.4 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S1"], marker="o", linewidth=2.7, label="S1 (214.5 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S2"], marker="o", linewidth=2.7, label="S2 (313.0 m3/s)"),
        mlines.Line2D([], [], color=SESSION_COLORS["S2Bis"], marker="o", linewidth=2.7, label="S2Bis (416.1 m3/s)"),
        mlines.Line2D([], [], color=RED_ACCENT, marker="x", linestyle="None", markersize=10, markeredgewidth=2.6, label="Unreachable"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=5, fontsize=14.8)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3_5(config: Phase3Config, repo: Phase2BRepository | None = None) -> dict[str, pd.DataFrame]:
    """Execute all Task P3-5 accessibility sweeps and render Figure P3-4."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "accessibility"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = run_accessibility_experiments(config, repo)
    for name, df in tables.items():
        if name == "accessibility_trajectories":
            save_parquet(df, out_dir / f"{name}.parquet")
        else:
            df.to_csv(out_dir / f"{name}.csv", index=False)

    render_figure_p3_4(config, repo, tables)
    write_phase3_execution_metadata(config, executed_tasks=["P3-5_near_bank_accessibility"])
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Task P3-5 near-bank accessibility experiments.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    tables = run_p3_5(cfg)
    print(f"[P3-5] Wrote {len(tables['bank_clearance_sweep'])} clearance rows and Figure P3-4.")


if __name__ == "__main__":
    main()
