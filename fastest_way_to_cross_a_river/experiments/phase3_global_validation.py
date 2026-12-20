"""Tasks P3-9 and P3-10: Independent 2D solver validation (Shooting, Direct Control, HJB) and Figure P3-8."""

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
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from experiments._phase2_plot_style import (
    BLUE_MAIN,
    GREEN_ACCENT,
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
from river_crossing.adcp.data_models import write_netcdf_dataset
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata
from river_crossing.phase3.validation import run_global_validation_benchmarks
from river_crossing.solvers.hjb import HJBSolution


def export_hjb_value_functions_nc(
    out_path: Path,
    hjb_solutions: dict[str, HJBSolution],
) -> None:
    """Export computed HJB travel-time value functions T(X, Y) onto a common visualization grid in NetCDF-3."""
    if not hjb_solutions:
        return
    from scipy.interpolate import RegularGridInterpolator

    xg = np.linspace(-1.5, 1.5, 301, dtype=np.float64)
    yg = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    XX, YY = np.meshgrid(xg, yg, indexing="xy")
    pts = np.column_stack([YY.ravel(), XX.ravel()])

    bids = sorted(hjb_solutions.keys())
    val_arr = np.full((len(bids), yg.size, xg.size), np.nan, dtype=np.float64)
    h_arr = np.empty(len(bids), dtype=np.float64)
    tau_arr = np.empty(len(bids), dtype=np.float64)

    for k, bid in enumerate(bids):
        sol = hjb_solutions[bid]
        h_arr[k] = sol.grid_spacing_h
        tau_arr[k] = sol.value_at_start_tau
        interp = RegularGridInterpolator(
            (sol.Y_grid, sol.X_grid),
            sol.value_function,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        val_arr[k] = interp(pts).reshape((yg.size, xg.size))

    write_netcdf_dataset(
        out_path,
        dimensions={"benchmark": len(bids), "Y": yg.size, "X": xg.size},
        variables={
            "benchmark_id": (("benchmark",), np.array(bids), {"description": "Validation benchmark ID"}),
            "finest_grid_h": (("benchmark",), h_arr, {"units": "1"}),
            "value_at_start_tau": (("benchmark",), tau_arr, {"units": "1"}),
            "X": (("X",), xg, {"units": "1"}),
            "Y": (("Y",), yg, {"units": "1"}),
            "travel_time_value_function": (("benchmark", "Y", "X"), val_arr, {"units": "1"}),
        },
        global_attrs={"title": "Phase 3 Monotone State-Constrained HJB Value Functions (Task P3-9)"},
    )


def render_figure_p3_8(
    config: Phase3Config,
    tables: dict[str, pd.DataFrame],
    hjb_solutions: dict[str, HJBSolution],
    aux: dict[str, Any],
) -> Path:
    """Render Figure P3-8: Independent Numerical Validation (Section 16)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p8_global_validation.png"

    L = float(config.reference["synthetic_river_width_m"])
    fig, axes = create_four_panel_card_figure(
        "Independent Three-Method Validation of Optimal Navigation",
        "Pontryagin shooting, direct collocation, and state-constrained HJB benchmarks",
        (
            PanelSpec("A", "Shooting Residual vs Heading", "Three roots in two-circulation D1 flow", "blue"),
            PanelSpec("B", "Corroborated Minimum Times", "Benchmarks B1 to B13 (excl. B3 unreach.)", "teal"),
            PanelSpec("C", "HJB Value Level Sets (B9)", "Contours of T(X, Y) and extracted route", "purple"),
            PanelSpec("D", "HJB Spatial Grid Convergence", "Relative error vs h from 0.04 to 0.005", "orange"),
        ),
        has_bottom_legend=True,
    )
    ax_a, ax_b, ax_c, ax_d = axes

    # Panel A: Shooting endpoint residual X_hit(theta_0) - X_B vs theta_0 [deg] on D1 (3 roots!)
    from river_crossing.flows.streamfunctions import MultiVortexFlow, VortexSpec
    from river_crossing.solvers.zermelo import solve_zermelo_cross_river
    fl_d1 = MultiVortexFlow(0.50, (VortexSpec(0.08, -0.25, 0.35, 0.15), VortexSpec(0.08, 0.25, 0.65, 0.15)))
    rz_d1 = solve_zermelo_cross_river(fl_d1, L, float(config.reference["boat_speed_m_s"]), n_scan=721, record_scan=True)
    b11_scan = dict(rz_d1.metadata.get("scan_diagnostics", {}))
    b11_scan["candidates"] = rz_d1.metadata.get("candidates", [])
    ax_a.axhline(0.0, color=NAVY, linestyle="--", linewidth=1.6, zorder=2)
    if b11_scan and "theta0_rad" in b11_scan:
        th_deg = np.degrees(np.asarray(b11_scan["theta0_rad"], dtype=np.float64))
        val_m = np.asarray(b11_scan["valid"], dtype=bool)
        res_x = np.asarray(b11_scan["residual_X"], dtype=np.float64)
        # Mask large branch discontinuities so curves don't draw vertical jump artifacts
        res_plot = np.where(val_m, res_x, np.nan)
        jumps = np.abs(np.diff(res_plot)) > 1.5
        res_plot[:-1][jumps] = np.nan
        ax_a.plot(th_deg, res_plot, color=BLUE_MAIN, linewidth=2.6, zorder=4)
        for idx_c, cr in enumerate(b11_scan.get("candidates", [])):
            col_c = PURPLE_MAIN if idx_c == 0 else ORANGE_MAIN
            ax_a.scatter(
                [np.degrees(float(cr.heading[0]))],
                [0.0],
                color=col_c,
                edgecolor="#ffffff",
                s=115,
                zorder=6,
            )
    style_data_axes(ax_a, "Initial heading angle theta_0 [deg]", "Residual X_hit - X_B")
    ax_a.set_xlim(45.0, 180.0)
    ax_a.set_ylim(-1.6, 1.6)

    # Panel B: Three-method comparison across reachable benchmarks
    comp_df = tables["independent_solver_comparison"]
    sub_c = comp_df[comp_df["benchmark_id"] != "B3"].copy()
    x_pos = np.arange(len(sub_c), dtype=np.float64)
    bids = sub_c["benchmark_id"].tolist()

    # Reference tau: certified_1d where finite, else shooting_tau
    ax_b.scatter(
        x_pos - 0.18,
        sub_c["certified_1d_tau"],
        color=GREEN_ACCENT,
        marker="D",
        s=75,
        zorder=6,
    )
    ax_b.scatter(
        x_pos - 0.06,
        sub_c["shooting_tau"],
        color=PURPLE_MAIN,
        marker="o",
        s=75,
        zorder=5,
    )
    ax_b.scatter(
        x_pos + 0.06,
        sub_c["direct_control_tau"],
        color=TEAL_MAIN,
        marker="s",
        s=70,
        zorder=5,
    )
    ax_b.scatter(
        x_pos + 0.18,
        sub_c["hjb_value_tau"],
        color=ORANGE_MAIN,
        marker="^",
        s=80,
        zorder=5,
    )
    ax_b.axhline(1.0, color=RED_ACCENT, linestyle=":", linewidth=1.5, zorder=2)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(bids, fontsize=14.0)
    style_data_axes(ax_b, "Validation benchmark case", "Minimum time tau*")

    # Panel C: HJB value-function contours T(X, Y) and extracted optimal route on B9 (Av = +0.10)
    sol_b9 = hjb_solutions.get("B9")
    if sol_b9 is not None and sol_b9.reachable:
        mask_x = (sol_b9.X_grid >= -0.85) & (sol_b9.X_grid <= 0.85)
        Xg = sol_b9.X_grid[mask_x]
        Yg = sol_b9.Y_grid
        Vg = sol_b9.value_function[:, mask_x]
        XX, YY = np.meshgrid(Xg, Yg, indexing="xy")
        levels = np.linspace(0.0, 1.60, 17)
        cf = ax_c.contourf(XX, YY, Vg, levels=levels, cmap="viridis_r", extend="max", alpha=0.82, zorder=2)
        ax_c.contour(XX, YY, Vg, levels=levels, colors="#ffffff", linewidths=0.8, alpha=0.7, zorder=3)
        cbar = fig.colorbar(cf, ax=ax_c, fraction=0.046, pad=0.025)
        cbar.ax.set_title("T(X, Y)", fontsize=13.2, fontweight="bold", color=NAVY, pad=6)
        cbar.ax.tick_params(labelsize=12.8)

        ext = sol_b9.extracted_result
        if ext.success:
            ax_c.plot(ext.x / L, ext.y / L, color="#ffffff", linewidth=4.8, zorder=5)
            ax_c.plot(ext.x / L, ext.y / L, color=RED_ACCENT, linewidth=2.9, zorder=6)
        ax_c.scatter([0.0, 0.0], [0.0, 1.0], color=NAVY, edgecolor="#ffffff", s=95, zorder=7)
    style_data_axes(ax_c, "Longitudinal X = x / L", "Transverse Y = y / L")
    ax_c.set_xlim(-0.82, 0.82)
    ax_c.set_ylim(0.0, 1.0)

    # Panel D: HJB spatial grid convergence |tau_HJB(h) - tau_ref| / tau_ref [%] vs h
    hjb_df = tables["hjb_grid_convergence"]
    for bid, lbl, col, mk in [
        ("B5", "B5 Parabolic bank-assisted", GREEN_ACCENT, "D"),
        ("B9", "B9 Single circulation (+0.10)", PURPLE_MAIN, "o"),
        ("B11", "B11 Strong circulation (+0.20)", BLUE_MAIN, "s"),
        ("B13", "B13 Offset +u_y flow (tau < 1)", ORANGE_MAIN, "^"),
    ]:
        row_c = comp_df[comp_df["benchmark_id"] == bid]
        if row_c.empty:
            continue
        rc = row_c.iloc[0]
        t_ref = float(rc["certified_1d_tau"]) if np.isfinite(rc["certified_1d_tau"]) else float(rc["shooting_tau"])
        gh = hjb_df[hjb_df["benchmark_id"] == bid].sort_values("grid_spacing_h")
        if not gh.empty and np.isfinite(t_ref):
            rel_err = 100.0 * np.abs(gh["hjb_value_tau"].to_numpy(dtype=np.float64) - t_ref) / t_ref
            ax_d.plot(
                gh["grid_spacing_h"],
                np.maximum(rel_err, 1e-4),
                color=col,
                marker=mk,
                markersize=7.5,
                linewidth=2.7,
                label=lbl,
                zorder=5,
            )

    ax_d.axhline(1.0, color=RED_ACCENT, linestyle="--", linewidth=1.8, zorder=3)
    ax_d.text(0.038, 1.15, "1% target", fontsize=12.8, fontweight="bold", color=RED_ACCENT, ha="right")
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xticks([0.005, 0.01, 0.02, 0.04])
    ax_d.set_xticklabels(["0.005", "0.01", "0.02", "0.04"])
    ax_d.xaxis.set_minor_formatter(mticker.NullFormatter())
    style_data_axes(ax_d, "HJB spatial grid spacing h", "Relative error [%]")
    ax_d.legend(loc="lower right", fontsize=12.2, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    handles = [
        mlines.Line2D([], [], color=GREEN_ACCENT, marker="D", linestyle="None", markersize=8.5, label="Certified 1D bound"),
        mlines.Line2D([], [], color=PURPLE_MAIN, marker="o", linestyle="None", markersize=8.5, label="Zermelo shooting"),
        mlines.Line2D([], [], color=TEAL_MAIN, marker="s", linestyle="None", markersize=8.5, label="Direct collocation"),
        mlines.Line2D([], [], color=ORANGE_MAIN, marker="^", linestyle="None", markersize=9.0, label="Global HJB value"),
        mlines.Line2D([], [], color=RED_ACCENT, linewidth=2.9, label="HJB extracted route"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=5, fontsize=14.0)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3_9(config: Phase3Config, repo: Phase2BRepository | None = None) -> dict[str, pd.DataFrame]:
    """Execute Tasks P3-9 and P3-10 global validation benchmarks and render Figure P3-8."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables, hjb_sols, aux = run_global_validation_benchmarks(config, repo)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)

    export_hjb_value_functions_nc(out_dir / "hjb_value_functions.nc", hjb_sols)
    render_figure_p3_8(config, tables, hjb_sols, aux)
    write_phase3_execution_metadata(config, executed_tasks=["P3-9_P3-10_global_validation"])
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Tasks P3-9 and P3-10 independent validation.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    tables = run_p3_9(cfg)
    comp = tables["independent_solver_comparison"]
    print(f"[P3-9/10] Evaluated {len(comp)} benchmarks (B1..B13) and wrote Figure P3-8.")


if __name__ == "__main__":
    main()

