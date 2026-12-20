"""Task P3-2: Critical navigation thresholds, regime boundary, and Figure P3-1."""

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
    BLUE_MAIN,
    DARK_SLATE,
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
from river_crossing.flows.asymmetric import AsymmetricBetaLongitudinalFlow
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.critical_thresholds import (
    compute_beta_critical_thresholds,
    evaluate_empirical_fitted_thresholds,
    sweep_ab_parameter_space,
    sweep_current_strength_for_representative_profiles,
    sweep_shape_and_asymmetry,
    trace_critical_regime_boundary,
)
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata
from river_crossing.solvers.longitudinal import solve_optimal_longitudinal


def render_figure_p3_1(
    config: Phase3Config,
    repo: Phase2BRepository,
    ab_df: pd.DataFrame,
    boundary_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
) -> Path:
    """Render Figure P3-1: From Parabolic to Asymmetric River Currents (Section 16)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p1_asymmetric_regimes.png"

    fig, axes = create_four_panel_card_figure(
        "From Parabolic to Asymmetric River Currents",
        "Nested Beta velocity profiles, critical transition ordering, and optimal regimes",
        (
            PanelSpec("A", "Nested Analytical Profile Family", "Normalized velocity u(Y)/U at equal mean", "blue"),
            PanelSpec("B", "Critical-Regime Diagram in (a, b)", "Difference beta_2 - beta_1 and zero contour", "purple"),
            PanelSpec("C", "Crossing Time vs Current Ratio", "Straight, constant-heading, and optimal", "teal"),
            PanelSpec("D", "Optimal Trajectories (PY13 Shape)", "Regular vs bank-assisted routes across beta", "orange"),
        ),
        has_bottom_legend=True,
        right_pad=0.032,
    )
    ax_a, ax_b, ax_c, ax_d = axes

    # Panel A: Nested analytical profiles M1, M2, M3 (p=0.4), M3b (PY13 shared)
    py13_a, py13_b = repo.get_shared_shape_parameters("PY13")
    py17_a, py17_b = repo.get_shared_shape_parameters("PY17")
    Y_grid = np.linspace(0.0, 1.0, 501, dtype=np.float64)
    for label, a_v, b_v, col, ls, lw in [
        ("M1 Uniform (a=0, b=0)", 0.0, 0.0, SLATE, "--", 2.2),
        ("M2 Parabolic (a=1, b=1)", 1.0, 1.0, BLUE_MAIN, "-", 2.8),
        ("M3 Generalized (p=0.4)", 0.4, 0.4, TEAL_MAIN, "-", 2.8),
        (f"M3b PY13 ({py13_a:.2f}, {py13_b:.2f})", py13_a, py13_b, PURPLE_MAIN, "-", 3.2),
    ]:
        p = AsymmetricBetaLongitudinalFlow(1.0, 1.0, a_v, b_v)
        ax_a.plot(Y_grid, p.velocity(Y_grid), color=col, linestyle=ls, linewidth=lw, label=label, zorder=4)

    style_data_axes(ax_a, "Normalized transverse coordinate Y", "Normalized velocity u / U")
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.72)
    ax_a.legend(loc="lower center", fontsize=14.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Heatmap of delta_beta = beta_2 - beta_1 over interior (a, b) grid
    grid_sub = ab_df[ab_df["grid_category"] == "interior_grid"].copy()
    piv = grid_sub.pivot(index="exponent_b", columns="exponent_a", values="delta_beta")
    a_axis = piv.columns.to_numpy(dtype=np.float64)
    b_axis = piv.index.to_numpy(dtype=np.float64)
    Z = piv.to_numpy(dtype=np.float64)

    im = ax_b.contourf(
        a_axis,
        b_axis,
        Z,
        levels=np.linspace(-0.35, 0.35, 15),
        cmap="RdBu_r",
        extend="both",
        zorder=2,
    )
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.025)
    cbar.ax.tick_params(labelsize=13.5, colors=DARK_SLATE)
    cbar.ax.set_title(r"$\beta_2 - \beta_1$", fontsize=14.0, fontweight="bold", color=SLATE, pad=6)

    # Sort critical boundary strictly along asymmetry_eta so the curved locus never zig-zags across double-valued a
    if not boundary_df.empty:
        b_sort = boundary_df.sort_values("asymmetry_eta")
        ax_b.plot(
            b_sort["exponent_a"],
            b_sort["exponent_b"],
            color=NAVY,
            linewidth=2.8,
            linestyle="-",
            zorder=5,
        )

    # Mark Parabolic, p=0.4, PY13, PY17 in (a, b) plane with non-overlapping offsets
    markers = [
        (1.0, 1.0, "M2 (1, 1)", BLUE_MAIN, "s", (10, 8)),
        (0.4, 0.4, "M3 (0.4)", TEAL_MAIN, "^", (-68, 14)),
        (py13_a, py13_b, "PY13", PURPLE_MAIN, "o", (12, -6)),
        (py17_a, py17_b, "PY17", ORANGE_MAIN, "D", (12, 8)),
    ]
    for ax_x, ax_y, lbl, col, mk, offset_pt in markers:
        ax_b.scatter([ax_x], [ax_y], s=110, color=col, edgecolor="#ffffff", linewidth=1.6, marker=mk, zorder=6)
        ax_b.annotate(
            lbl,
            xy=(ax_x, ax_y),
            xytext=offset_pt,
            textcoords="offset points",
            fontsize=13.6,
            fontweight="bold",
            color=NAVY,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "edgecolor": col, "alpha": 0.92},
            zorder=7,
        )

    ax_b.text(
        0.15,
        0.74,
        r"$\beta_2 < \beta_1$: bank first",
        fontsize=13.0,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#ffffff", "edgecolor": "#94a3b8", "alpha": 0.90},
        zorder=7,
    )
    ax_b.text(
        0.82,
        1.72,
        r"$\beta_1 < \beta_2$: straight fails first",
        fontsize=13.2,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#ffffff", "edgecolor": "#94a3b8", "alpha": 0.90},
        zorder=7,
    )
    style_data_axes(ax_b, "Right-bank exponent a", "Left-bank exponent b")
    ax_b.set_xlim(float(a_axis[0]), float(a_axis[-1]))
    ax_b.set_ylim(float(b_axis[0]), float(b_axis[-1]))

    # Panel C: Crossing time T / T0 vs beta for PY13 common shape vs Parabolic
    sub_py13 = sweep_df[sweep_df["profile_id"] == "py13_common"].sort_values("beta")
    sub_para = sweep_df[sweep_df["profile_id"] == "parabolic"].sort_values("beta")
    crit_py13 = compute_beta_critical_thresholds(py13_a, py13_b)

    ax_c.plot(
        sub_py13["beta"],
        sub_py13["tau_straight"],
        color=ORANGE_MAIN,
        linestyle=":",
        linewidth=2.6,
        zorder=4,
    )
    ax_c.plot(
        sub_py13["beta"],
        sub_py13["tau_constant"],
        color=TEAL_MAIN,
        linestyle="--",
        linewidth=2.5,
        zorder=4,
    )
    ax_c.plot(
        sub_py13["beta"],
        sub_py13["tau_optimal"],
        color=PURPLE_MAIN,
        linestyle="-",
        linewidth=3.2,
        zorder=5,
    )
    ax_c.plot(
        sub_para["beta"],
        sub_para["tau_optimal"],
        color=BLUE_MAIN,
        linestyle="-.",
        linewidth=2.4,
        zorder=3,
    )

    ax_c.axvline(crit_py13.beta_2, color=PURPLE_MAIN, linestyle="--", linewidth=1.4, alpha=0.75, zorder=2)
    ax_c.axvline(crit_py13.beta_1, color=ORANGE_MAIN, linestyle=":", linewidth=1.6, alpha=0.85, zorder=2)
    ax_c.text(
        crit_py13.beta_2 - 0.03,
        3.02,
        rf"$\beta_2={crit_py13.beta_2:.2f}$",
        fontsize=13.5,
        fontweight="bold",
        color=PURPLE_MAIN,
        ha="right",
    )
    ax_c.text(
        crit_py13.beta_1 + 0.03,
        3.02,
        rf"$\beta_1={crit_py13.beta_1:.2f}$",
        fontsize=13.5,
        fontweight="bold",
        color=ORANGE_MAIN,
        ha="left",
    )
    style_data_axes(ax_c, r"Dimensionless mean current $\beta = U / V$", r"Normalized time $T / T_0$")
    ax_c.set_xlim(0.0, 1.50)
    ax_c.set_ylim(0.95, 3.30)

    # Panel D: Sample optimal trajectories for PY13 common shape across beta
    L = 1.0
    V = 1.0
    beta_demos = [
        (0.45, GREEN_ACCENT, r"$\beta = 0.45$ (regular)"),
        (0.72, BLUE_MAIN, r"$\beta = 0.72$ (bank onset)"),
        (0.95, ORANGE_MAIN, r"$\beta = 0.95$ (bank-assisted)"),
        (1.20, RED_ACCENT, r"$\beta = 1.20$ (supercritical U)"),
    ]
    ax_d.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.5, zorder=2)
    all_x_vals: list[float] = [0.0]
    for bv, col, lbl in beta_demos:
        pf = AsymmetricBetaLongitudinalFlow(L, bv * V, py13_a, py13_b)
        res = solve_optimal_longitudinal(pf, L, V, n_samples=501, include_junction_samples=True)
        if res.success:
            ax_d.plot(res.x, res.y, color=col, linewidth=2.9, label=lbl, zorder=4)
            all_x_vals.append(float(np.min(res.x)))
            all_x_vals.append(float(np.max(res.x)))
            segs = res.metadata.get("segment_types", [])
            if "boundary_junction" in segs:
                ji = segs.index("boundary_junction")
                ax_d.scatter([res.x[ji]], [res.y[ji]], color=col, edgecolor="#ffffff", s=70, zorder=6)

    ax_d.scatter([0.0, 0.0], [0.0, 1.0], color=NAVY, s=90, zorder=7)
    ax_d.annotate("A (0, 0)", xy=(0.0, 0.0), xytext=(8, 8), textcoords="offset points", fontsize=13.2, fontweight="bold", color=NAVY)
    ax_d.annotate("B (0, 1)", xy=(0.0, 1.0), xytext=(8, -18), textcoords="offset points", fontsize=13.2, fontweight="bold", color=NAVY)
    style_data_axes(ax_d, "Longitudinal position X = x / L", "Transverse Y = y / L")
    x_lo_d = min(-0.92, min(all_x_vals) - 0.06)
    x_hi_d = max(0.24, max(all_x_vals) + 0.16)
    ax_d.set_xlim(x_lo_d, x_hi_d)
    ax_d.set_ylim(-0.04, 1.06)
    ax_d.legend(loc="upper left", fontsize=12.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    handles = [
        mlines.Line2D([], [], color=PURPLE_MAIN, linewidth=3.2, linestyle="-", label="PY13 optimal (N4)"),
        mlines.Line2D([], [], color=TEAL_MAIN, linewidth=2.5, linestyle="--", label="Constant heading (N3)"),
        mlines.Line2D([], [], color=ORANGE_MAIN, linewidth=2.6, linestyle=":", label="PY13 straight (N2)"),
        mlines.Line2D([], [], color=BLUE_MAIN, linewidth=2.4, linestyle="-.", label="Parabolic optimal (M2)"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=4, fontsize=17.6)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3_2(config: Phase3Config, repo: Phase2BRepository | None = None) -> dict[str, pd.DataFrame]:
    """Execute all Task P3-2 critical-threshold sweeps and render Figure P3-1."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "analytical"
    out_dir.mkdir(parents=True, exist_ok=True)

    ab_df = sweep_ab_parameter_space(config)
    sa_df = sweep_shape_and_asymmetry(config)
    emp_df = evaluate_empirical_fitted_thresholds(repo)
    bnd_df = trace_critical_regime_boundary(n_eta=81 if config.mode != "quick" else 31)
    swp_df = sweep_current_strength_for_representative_profiles(config, repo)

    ab_df.to_csv(out_dir / "critical_thresholds_ab.csv", index=False)
    sa_df.to_csv(out_dir / "critical_thresholds_shape_asymmetry.csv", index=False)
    emp_df.to_csv(out_dir / "critical_thresholds_empirical_shapes.csv", index=False)
    bnd_df.to_csv(out_dir / "critical_regime_boundary.csv", index=False)
    swp_df.to_csv(out_dir / "current_strength_sweep_asymmetric.csv", index=False)

    render_figure_p3_1(config, repo, ab_df, bnd_df, swp_df)
    write_phase3_execution_metadata(config, executed_tasks=["P3-2_critical_thresholds"])
    return {
        "critical_thresholds_ab": ab_df,
        "critical_thresholds_shape_asymmetry": sa_df,
        "critical_thresholds_empirical_shapes": emp_df,
        "critical_regime_boundary": bnd_df,
        "current_strength_sweep_asymmetric": swp_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Task P3-2 critical thresholds and Figure P3-1.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    res = run_p3_2(cfg)
    print(f"[P3-2] Completed (a,b) grid ({len(res['critical_thresholds_ab'])} rows) and Figure P3-1.")


if __name__ == "__main__":
    main()
