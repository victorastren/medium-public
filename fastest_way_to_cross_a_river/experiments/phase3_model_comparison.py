"""Task P3-4: Analytical versus empirical navigation comparisons, open-loop mismatch, and Figure P3-3."""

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
    SLATE,
    TEAL_MAIN,
    PanelSpec,
    add_shared_bottom_legend,
    create_four_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp.data_models import save_parquet
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.model_comparison import (
    build_domain_consistent_analytical_models,
    run_analytical_vs_empirical_comparisons,
)
from river_crossing.phase3.provenance import write_phase3_execution_metadata


def render_figure_p3_3(
    config: Phase3Config,
    repo: Phase2BRepository,
    tables: dict[str, pd.DataFrame],
) -> Path:
    """Render Figure P3-3: Consequences of Using an Inaccurate Flow Model (Section 16)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p3_model_mismatch.png"

    sec_id = str(config.reference["section"])
    rec_id = "E3_smooth_hermite"
    stages = ["S3", "S1", "S2", "S2Bis"]

    fig, axes = create_four_panel_card_figure(
        "Navigation Consequences of Approximate Flow Models (PY13)",
        "Matched-mean analytical models vs reconstructed empirical E3 current at V = 1.50 m/s",
        (
            PanelSpec("A", "Analytical vs Empirical Profiles (S2)", "Equal mean U = 1.44 m/s across models", "blue"),
            PanelSpec("B", "Predicted Optimal Crossing Times", "Predicted T* across four PY13 stages", "teal"),
            PanelSpec("C", "Planned vs Executed Routes (S1)", "Planned on model, run in empirical flow", "purple"),
            PanelSpec("D", "Open-Loop Longitudinal Arrival Error", "Arrival miss in reconstructed empirical flow", "orange"),
        ),
        has_bottom_legend=True,
    )
    ax_a, ax_b, ax_c, ax_d = axes

    model_colors = {
        "M1_uniform": SLATE,
        "M2_parabolic": BLUE_MAIN,
        "M3_generalized": TEAL_MAIN,
        "M3b_stage_beta": PURPLE_MAIN,
        "M3c_shared_beta": AMBER_ACCENT,
        "M6_empirical": RED_ACCENT,
    }

    # Panel A: Velocity profiles at PY13 S2 (E3)
    scen_s2 = repo.get_scenario(sec_id, "S2", rec_id)
    fits_s2 = repo.get_stage_analytical_fits(sec_id, "S2")
    y_s2 = np.linspace(0.0, scen_s2.navigable_width_m, 401, dtype=np.float64)
    models_s2 = dict(
        [(mid, fl) for mid, fl, _, _ in build_domain_consistent_analytical_models(scen_s2, fits_s2, "matched_mean")]
    )
    ax_a.plot(y_s2, scen_s2.flow.velocity(y_s2), color=RED_ACCENT, linewidth=3.3, zorder=6)
    for mid, ls, lw in [
        ("M1_uniform", ":", 2.2),
        ("M2_parabolic", "-.", 2.6),
        ("M3_generalized", "--", 2.6),
        ("M3b_stage_beta", "-", 2.9),
    ]:
        ax_a.plot(y_s2, models_s2[mid].velocity(y_s2), color=model_colors[mid], linestyle=ls, linewidth=lw, zorder=4)
    ax_a.axhline(1.5, color=ORANGE_MAIN, linestyle=":", linewidth=1.6, alpha=0.85, zorder=2)
    ax_a.text(2.0, 1.56, "V = 1.50 m/s", fontsize=13.2, fontweight="bold", color=ORANGE_MAIN)
    style_data_axes(ax_a, "Transverse coordinate y [m]", "Velocity u_x(y) [m/s]")
    ax_a.set_xlim(0.0, scen_s2.navigable_width_m)
    ax_a.set_ylim(0.0, 2.30)

    # Panel B: Predicted optimal crossing times across S3, S1, S2, S2Bis
    mm_df = tables["matched_mean_model_comparison"]
    sub_mm = mm_df[(mm_df["section_id"] == sec_id) & (mm_df["reconstruction_id"] == rec_id)]

    x_idx = np.arange(len(stages), dtype=np.float64)
    bar_models = ["M1_uniform", "M2_parabolic", "M3_generalized", "M3b_stage_beta", "M3c_shared_beta"]
    width = 0.14
    offsets = np.linspace(-2.0 * width, 2.0 * width, len(bar_models))

    # Empirical reference markers
    emp_times: list[float] = []
    for stg in stages:
        r_stg = sub_mm[sub_mm["hydraulic_stage"] == stg]
        emp_times.append(float(r_stg["empirical_optimal_time_s"].iloc[0]))

    for off, mid in zip(offsets, bar_models):
        vals: list[float] = []
        unreach_x: list[float] = []
        for k, stg in enumerate(stages):
            row = sub_mm[(sub_mm["hydraulic_stage"] == stg) & (sub_mm["model_id"] == mid)].iloc[0]
            tv = float(row["model_optimal_time_s"])
            if np.isfinite(tv):
                vals.append(min(tv, 185.0))
            else:
                vals.append(0.0)
                unreach_x.append(float(x_idx[k] + off))
        ax_b.bar(x_idx + off, vals, width=width * 0.92, color=model_colors[mid], alpha=0.88, zorder=3)
        for ux in unreach_x:
            ax_b.scatter([ux], [12.0], marker="x", s=110, color=model_colors[mid], linewidths=2.6, zorder=6)

    ax_b.scatter(x_idx, emp_times, color=RED_ACCENT, edgecolor="#ffffff", s=130, marker="D", zorder=7)
    ax_b.plot(x_idx, emp_times, color=RED_ACCENT, linestyle="--", linewidth=1.8, alpha=0.8, zorder=6)
    style_data_axes(ax_b, "Hydraulic stage at PY13", "Predicted time T* [s]")
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(stages)
    ax_b.set_ylim(0.0, 195.0)
    ax_b.text(
        0.03,
        0.93,
        "x marker: model predicts destination unreachable",
        transform=ax_b.transAxes,
        fontsize=12.8,
        fontweight="bold",
        color=NAVY,
        va="top",
    )

    # Panel C: Planned vs executed trajectories in empirical current for PY13 S1 (E3)
    tr_df = tables["analytical_empirical_trajectories"]
    emp_s1 = tr_df[tr_df["scenario_id"] == f"P3_4_{sec_id}_S1_{rec_id}_M6_empirical"]
    if not emp_s1.empty:
        ax_c.plot(emp_s1["x_m"], emp_s1["y_m"], color=RED_ACCENT, linewidth=3.3, zorder=6)

    for mid, ls in [("M2_parabolic", "-."), ("M3_generalized", "--"), ("M3b_stage_beta", "-")]:
        ex_s1 = tr_df[tr_df["scenario_id"] == f"P3_4_{sec_id}_S1_{rec_id}_{mid}_executed_in_empirical"]
        if not ex_s1.empty:
            ax_c.plot(ex_s1["x_m"], ex_s1["y_m"], color=model_colors[mid], linestyle=ls, linewidth=2.8, zorder=5)
            ax_c.scatter(
                [float(ex_s1["x_m"].iloc[-1])],
                [float(ex_s1["y_m"].iloc[-1])],
                color=model_colors[mid],
                edgecolor="#ffffff",
                s=95,
                zorder=7,
            )

    L_s1 = repo.get_scenario(sec_id, "S1", rec_id).navigable_width_m
    ax_c.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.5, zorder=2)
    ax_c.scatter([0.0, 0.0], [0.0, L_s1], color=NAVY, s=90, zorder=8)
    ax_c.annotate("Target B", xy=(0.0, L_s1), xytext=(-76, -4), textcoords="offset points", fontsize=13.2, fontweight="bold", color=NAVY)
    style_data_axes(ax_c, "Executed longitudinal coordinate x [m]", "Transverse y [m]")
    ax_c.set_xlim(-22.0, 26.0)
    ax_c.set_ylim(-2.0, L_s1 + 5.5)

    # Panel D: Open-loop longitudinal arrival errors across S3, S1, S2, S2Bis
    err_df = tables["model_mismatch_arrival_errors"]
    sub_err = err_df[
        (err_df["comparison_mode"] == "matched_mean")
        & (err_df["section_id"] == sec_id)
        & (err_df["reconstruction_id"] == rec_id)
    ]
    ax_d.axhline(0.0, color=NAVY, linewidth=1.6, zorder=2)
    ax_d.axhspan(-1.0, 1.0, facecolor=GREEN_ACCENT, alpha=0.12, zorder=1)

    err_models = ["M1_uniform", "M2_parabolic", "M3_generalized", "M3b_stage_beta", "M3c_shared_beta"]
    for off, mid in zip(offsets, err_models):
        evals: list[float] = []
        ux_miss: list[float] = []
        for k, stg in enumerate(stages):
            row = sub_err[(sub_err["hydraulic_stage"] == stg) & (sub_err["model_id"] == mid)].iloc[0]
            ev = float(row["longitudinal_arrival_error_m"])
            if np.isfinite(ev):
                evals.append(ev)
            else:
                evals.append(0.0)
                ux_miss.append(float(x_idx[k] + off))
        ax_d.bar(x_idx + off, evals, width=width * 0.92, color=model_colors[mid], alpha=0.88, zorder=4)
        for ux in ux_miss:
            ax_d.scatter([ux], [0.0], marker="x", s=100, color=model_colors[mid], linewidths=2.5, zorder=6)

    style_data_axes(ax_d, "Hydraulic stage at PY13", "Arrival error dx [m]")
    ax_d.set_xticks(x_idx)
    ax_d.set_xticklabels(stages)

    handles = [
        mlines.Line2D([], [], color=RED_ACCENT, linewidth=3.3, label="M6 Empirical"),
        mlines.Line2D([], [], color=SLATE, linewidth=2.4, linestyle=":", label="M1 Uniform"),
        mlines.Line2D([], [], color=BLUE_MAIN, linewidth=2.6, linestyle="-.", label="M2 Parabolic"),
        mlines.Line2D([], [], color=TEAL_MAIN, linewidth=2.6, linestyle="--", label="M3 Generalized"),
        mlines.Line2D([], [], color=PURPLE_MAIN, linewidth=2.9, linestyle="-", label="M3b Stage Beta"),
        mlines.Line2D([], [], color=AMBER_ACCENT, linewidth=2.9, linestyle="-", label="M3c Shared Beta"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=6, fontsize=13.4)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3_4(config: Phase3Config, repo: Phase2BRepository | None = None) -> dict[str, pd.DataFrame]:
    """Execute Task P3-4 analytical vs empirical comparisons and render Figure P3-3."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "empirical"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = run_analytical_vs_empirical_comparisons(config, repo)
    for name, df in tables.items():
        if name == "analytical_empirical_trajectories":
            save_parquet(df, out_dir / f"{name}.parquet")
        else:
            df.to_csv(out_dir / f"{name}.csv", index=False)

    render_figure_p3_3(config, repo, tables)
    write_phase3_execution_metadata(config, executed_tasks=["P3-4_analytical_vs_empirical"])
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Task P3-4 analytical vs empirical navigation.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    tables = run_p3_4(cfg)
    mm = tables["model_mismatch_arrival_errors"]
    print(f"[P3-4] Wrote {len(mm)} arrival-error rows and Figure P3-3.")


if __name__ == "__main__":
    main()
