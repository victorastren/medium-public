"""Task P3-3: Empirical navigation regimes, boat-speed sweeps, and Figure P3-2."""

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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments._phase2_plot_style import (
    BLUE_MAIN,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    RED_ACCENT,
    TEAL_MAIN,
    PanelSpec,
    add_shared_bottom_legend,
    create_four_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp.data_models import save_parquet
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata
from river_crossing.phase3.scenarios import (
    evaluate_four_strategies_on_scenario,
    run_empirical_navigation_experiments,
)
from river_crossing.results import NavigationStatus


def render_figure_p3_2(config: Phase3Config, repo: Phase2BRepository) -> Path:
    """Render Figure P3-2: One Boat Under Four Discharge Conditions at PY13 (Section 16)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p2_four_discharges.png"

    sec_id = str(config.reference["section"])
    V_ref = float(config.reference["boat_speed_m_s"])

    stage_specs = [
        ("S3", "A", "S3: Low Discharge (114.4 m3/s)", "Subcritical flow: regular optimal route", "teal"),
        ("S1", "B", "S1: Moderate Discharge (214.5 m3/s)", "Straight feasible, bank-assisted optimal", "blue"),
        ("S2", "C", "S2: Strong Discharge (313.0 m3/s)", "Straight impossible, constant heading valid", "orange"),
        ("S2Bis", "D", "S2Bis: High Discharge (416.1 m3/s)", "Mean U > V: bank compensation mandatory", "purple"),
    ]

    fig, axes = create_four_panel_card_figure(
        "One Boat Under Four Rhone Discharge Conditions (PY13)",
        "Reference speed V = 1.50 m/s on smooth full-width E3 empirical velocity profiles",
        tuple(PanelSpec(let, ttl, sub, thm) for _, let, ttl, sub, thm in stage_specs),  # type: ignore[arg-type]
        has_bottom_legend=True,
    )

    x_min_common, x_max_common = -72.0, 48.0
    y_max_common = 78.0

    for ax, (stg_id, _, _, _, _) in zip(axes, stage_specs):
        scen = repo.get_scenario(sec_id, stg_id, "E3_smooth_hermite")
        L_nav = scen.navigable_width_m
        fl = scen.flow

        # Background downstream current intensity shading u_x(y)
        x_bg = np.linspace(x_min_common, x_max_common, 120, dtype=np.float64)
        y_bg = np.linspace(0.0, L_nav, 160, dtype=np.float64)
        u_bg = np.asarray(fl.velocity(y_bg), dtype=np.float64)
        U_grid = np.tile(u_bg[:, None], (1, x_bg.size))

        ax.pcolormesh(
            x_bg,
            y_bg,
            U_grid,
            cmap="Blues",
            vmin=0.0,
            vmax=2.35,
            alpha=0.28,
            shading="auto",
            zorder=1,
        )

        # Draw physical banks y = 0 and y = L_wet
        ax.axhline(0.0, color=NAVY, linewidth=2.0, zorder=3)
        ax.axhline(L_nav, color=NAVY, linewidth=2.0, zorder=3)
        if L_nav < y_max_common:
            ax.axhspan(L_nav, y_max_common, facecolor="#e2e8f0", alpha=0.55, zorder=2)

        # Overlay subtle downstream velocity profile glyph near left margin
        prof_origin_x = -69.5
        prof_scale = 5.5  # m per (m/s)
        ax.plot(
            prof_origin_x + prof_scale * u_bg,
            y_bg,
            color="#64748b",
            linewidth=1.5,
            linestyle="-",
            alpha=0.85,
            zorder=3,
        )
        ax.axvline(prof_origin_x + prof_scale * V_ref, color="#94a3b8", linestyle=":", linewidth=1.1, alpha=0.8, zorder=2)

        results = evaluate_four_strategies_on_scenario(scen, V_ref, n_samples=601, include_junction_samples=True)
        r_str = results["N2_straight"]
        r_cst = results["N3_constant_heading"]
        r_opt = results["N4_optimal"]

        if r_str.success:
            ax.plot(r_str.x, r_str.y, color=ORANGE_MAIN, linestyle=":", linewidth=2.8, zorder=4)
        if r_cst.success:
            ax.plot(r_cst.x, r_cst.y, color=TEAL_MAIN, linestyle="--", linewidth=2.7, zorder=5)
        if r_opt.success:
            segs = r_opt.metadata.get("segment_types", ["regular_crossing"] * r_opt.x.size)
            up_mask = np.array([s in ("upstream_compensation", "boundary_junction") for s in segs], dtype=bool)
            crv_mask = np.array([s in ("regular_crossing", "boundary_junction") for s in segs], dtype=bool)
            if np.any(up_mask):
                ax.plot(
                    r_opt.x[up_mask],
                    r_opt.y[up_mask],
                    color=RED_ACCENT,
                    linestyle="-",
                    linewidth=4.6,
                    zorder=6,
                )
            ax.plot(
                r_opt.x[crv_mask],
                r_opt.y[crv_mask],
                color=PURPLE_MAIN,
                linestyle="-",
                linewidth=3.3,
                zorder=6,
            )

        ax.scatter([0.0, 0.0], [0.0, L_nav], color=NAVY, s=80, zorder=8)

        # Compact summary box keeping complete trajectories unobstructed
        t_str_txt = f"{r_str.crossing_time:.1f} s" if r_str.success else "Impossible"
        t_cst_txt = f"{r_cst.crossing_time:.1f} s" if r_cst.success else "Impossible"
        t_opt_txt = f"{r_opt.crossing_time:.1f} s" if r_opt.success else "Unreachable"
        summary_box = (
            f"N4: {t_opt_txt} | N3: {t_cst_txt}\n"
            f"N2: {t_str_txt} (U = {fl.mean_velocity():.2f} m/s)"
        )
        ax.text(
            0.98,
            0.48,
            summary_box,
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=11.6,
            fontweight="bold",
            color=NAVY,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.92},
            zorder=9,
        )

        style_data_axes(ax, "Longitudinal coordinate x [m]", "Transverse y [m]")
        ax.set_xlim(x_min_common, x_max_common)
        ax.set_ylim(-2.5, y_max_common)

    handles = [
        mlines.Line2D([], [], color=PURPLE_MAIN, linewidth=3.3, linestyle="-", label="Optimal route (N4)"),
        mlines.Line2D([], [], color=RED_ACCENT, linewidth=4.6, linestyle="-", label="Upstream bank arc"),
        mlines.Line2D([], [], color=TEAL_MAIN, linewidth=2.7, linestyle="--", label="Constant heading (N3)"),
        mlines.Line2D([], [], color=ORANGE_MAIN, linewidth=2.8, linestyle=":", label="Straight route (N2)"),
        mpatches.Patch(facecolor="#93c5fd", edgecolor="#64748b", alpha=0.5, label="Current u_x(y)"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=5, fontsize=14.4)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3_3(config: Phase3Config, repo: Phase2BRepository | None = None) -> dict[str, pd.DataFrame]:
    """Execute all Task P3-3 empirical navigation experiments and render Figure P3-2."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "empirical"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = run_empirical_navigation_experiments(config, repo)
    for name, df in tables.items():
        if name == "empirical_reference_trajectories":
            save_parquet(df, out_dir / f"{name}.parquet")
        else:
            df.to_csv(out_dir / f"{name}.csv", index=False)

    render_figure_p3_2(config, repo)
    write_phase3_execution_metadata(config, executed_tasks=["P3-3_empirical_navigation_regimes"])
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Task P3-3 empirical navigation regimes.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    tables = run_p3_3(cfg)
    val = tables["empirical_navigation_validation"]
    n_pass = int(val["passes_1e5_regression_target"].sum())
    print(
        f"[P3-3] Wrote {len(tables['empirical_navigation_summary'])} summary rows; "
        f"Phase 2B regression passed {n_pass}/{len(val)}."
    )


if __name__ == "__main__":
    main()
