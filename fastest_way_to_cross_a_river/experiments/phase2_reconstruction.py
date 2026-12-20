#!/usr/bin/env python3
"""Phase 2 Task 2.9: Near-bank velocity continuations, navigable domains, and Figure P2-7."""

from __future__ import annotations

from pathlib import Path
import sys
from matplotlib.lines import Line2D
import matplotlib.patches as patches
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
    AMBER_ACCENT,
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
from river_crossing.adcp import (  # noqa: E402
    Phase2Config,
    ReconstructedScenario,
    StageAPreparedDataset,
    prepare_stage_a_dataset,
    reconstruct_bathymetry_and_navigable_domains,
    reconstruct_near_bank_scenarios,
    reconstruct_transverse_profiles,
)


def generate_near_bank_sensitivity_figure(
    scen_map_s2: dict[str, ReconstructedScenario],
    out_png: Path,
) -> Path:
    """Render Figure P2-7: Near-bank continuations (Panel A) and restricted navigable domains (Panel B)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = create_two_panel_card_figure(
        "Sensitivity to Near-Bank Continuation and Clearance",
        "Observed core interval vs boundary extrapolations and clearance limits",
        (
            PanelSpec("A", "Near-bank continuations (PY13 S2)", "Power-law, linear, and Hermite", "orange"),
            PanelSpec("B", "Restricted navigable domains", "Clearance and minimum-depth limits", "purple"),
        ),
        has_bottom_legend=True,
    )

    sc_e1 = scen_map_s2["E1_linear_bank_zero"]
    L_riv = sc_e1.wetted_width_m
    y_a = sc_e1.observed_y_min_m
    y_b = sc_e1.observed_y_max_m
    y_grid = np.linspace(0.0, L_riv, 601)

    # Panel A: Continuation models E1, E2 (p=0.25, 0.50, 2.00), E3
    ax_a = axes[0]
    ax_a.axvspan(0.0, y_a, color="#fef3c7", alpha=0.55, zorder=1)
    ax_a.axvspan(y_b, L_riv, color="#fef3c7", alpha=0.55, zorder=1)
    ax_a.axvline(y_a, color=MUTED_SLATE, linestyle=":", linewidth=1.6, zorder=2)
    ax_a.axvline(y_b, color=MUTED_SLATE, linestyle=":", linewidth=1.6, zorder=2)

    cont_specs = [
        ("E2_power_p0.25", RED_ACCENT, "--", 2.3),
        ("E2_power_p0.50", ORANGE_MAIN, "-.", 2.4),
        ("E1_linear_bank_zero", BLUE_MAIN, "-", 2.6),
        ("E3_smooth_hermite", NAVY, "-", 2.9),
        ("E2_power_p2.00", TEAL_MAIN, ":", 2.5),
    ]
    for sc_id, col, ls, lw in cont_specs:
        fl = scen_map_s2[sc_id].flow
        ax_a.plot(y_grid, fl.velocity(y_grid), color=col, linestyle=ls, linewidth=lw, zorder=5)

    style_data_axes(ax_a, "Transverse position y (m)", r"Velocity $u_x$ (m/s)")
    ax_a.set_xlim(0.0, L_riv)
    ax_a.set_ylim(-0.05, 2.35)

    # Magnified inset of the right-bank unmeasured boundary layer y in [0, y_a + 2.0 m]
    ax_in = ax_a.inset_axes([0.35, 0.12, 0.47, 0.41])
    ax_in.set_facecolor("#ffffff")
    ax_in.axvspan(0.0, y_a, color="#fef3c7", alpha=0.55, zorder=1)
    ax_in.axvline(y_a, color=MUTED_SLATE, linestyle=":", linewidth=1.4, zorder=2)
    y_zoom_max = min(L_riv, y_a + 2.2)
    y_zoom = np.linspace(0.0, y_zoom_max, 251)
    for sc_id, col, ls, lw in cont_specs:
        fl = scen_map_s2[sc_id].flow
        ax_in.plot(y_zoom, fl.velocity(y_zoom), color=col, linestyle=ls, linewidth=lw, zorder=5)
    ax_in.set_xlim(0.0, y_zoom_max)
    ax_in.set_ylim(0.0, float(scen_map_s2["E1_linear_bank_zero"].flow.velocity(y_zoom_max)) * 1.15)
    ax_in.grid(True, color="#e2e8f0", linewidth=0.8)
    ax_in.tick_params(axis="both", labelsize=14.0, colors="#1e293b")
    ax_in.set_title(f"Right-bank detail (0 to {y_zoom_max:.1f} m)", fontsize=14.6, fontweight="bold", color=NAVY, pad=4)

    # Panel B: Restricted navigable domains E4 & E0 on full-width E3 profile
    ax_b = axes[1]
    ax_b.axvspan(0.0, y_a, color="#fef3c7", alpha=0.45, zorder=1)
    ax_b.axvspan(y_b, L_riv, color="#fef3c7", alpha=0.45, zorder=1)

    fl_e3 = scen_map_s2["E3_smooth_hermite"].flow
    ax_b.plot(y_grid, fl_e3.velocity(y_grid), color="#94a3b8", linewidth=2.2, linestyle="--", zorder=3)

    dom_specs = [
        ("E4_clearance_2.0m", BLUE_MAIN, 2.8, 0.14),
        ("E4_min_depth_0.75m", PURPLE_MAIN, 2.6, 0.28),
        ("E0_measured_only", GREEN_ACCENT, 3.0, 0.42),
    ]
    for sc_id, col, lw, y_tag_frac in dom_specs:
        if sc_id not in scen_map_s2:
            continue
        sc = scen_map_s2[sc_id]
        y_sub = np.linspace(0.0, sc.flow.river_width, 401)
        ax_b.plot(sc.navigable_y_min_m + y_sub, sc.flow.velocity(y_sub), color=col, linewidth=lw, zorder=5)
        ax_b.axvline(sc.navigable_y_min_m, color=col, linestyle="-.", linewidth=1.8, alpha=0.85, zorder=4)
        ax_b.axvline(sc.navigable_y_max_m, color=col, linestyle="-.", linewidth=1.8, alpha=0.85, zorder=4)
        ax_b.scatter(
            [sc.navigable_y_min_m, sc.navigable_y_max_m],
            [float(sc.flow.velocity(0.0)), float(sc.flow.velocity(sc.flow.river_width))],
            color=col,
            s=60,
            zorder=6,
        )
        del y_tag_frac

    style_data_axes(ax_b, "Transverse position y (m)", r"Velocity $u_x$ (m/s)")
    ax_b.set_xlim(0.0, L_riv)
    ax_b.set_ylim(-0.05, 2.35)

    handles = [
        patches.Patch(facecolor="#fef3c7", edgecolor="#cbd5e1"),
        Line2D([0], [0], color=RED_ACCENT, lw=2.3, ls="--"),
        Line2D([0], [0], color=BLUE_MAIN, lw=2.6, ls="-"),
        Line2D([0], [0], color=NAVY, lw=2.9, ls="-"),
        Line2D([0], [0], color=TEAL_MAIN, lw=2.5, ls=":"),
        Line2D([0], [0], color=GREEN_ACCENT, lw=3.0, ls="-"),
    ]
    labels = [
        "Unmeasured bank zone",
        "Power law (p = 0.25)",
        "Linear (E1) / 2 m clearance",
        "Smooth Hermite (E3)",
        "Power law (p = 2.0)",
        "Observed core (E0)",
    ]
    add_shared_bottom_legend(fig, handles, labels, ncol=3, bbox_y=0.005, fontsize=18.0)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def run_phase2_reconstruction(
    stage_a: StageAPreparedDataset | None = None,
    mean_profiles_df: pd.DataFrame | None = None,
    nav_sensitivity_df: pd.DataFrame | None = None,
) -> tuple[dict[tuple[str, str], dict[str, ReconstructedScenario]], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute Task 2.9 and render Figure P2-7."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    if nav_sensitivity_df is None:
        _, _, nav_sensitivity_df = reconstruct_bathymetry_and_navigable_domains(
            sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config
        )
    if mean_profiles_df is None:
        _, mean_profiles_df, _, _, _ = reconstruct_transverse_profiles(
            sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config
        )

    out_dir = ROOT_DIR / "outputs" / "phase2" / "reconstruction"
    all_scenarios, scen_df, curves_df, nav_dom_df = reconstruct_near_bank_scenarios(
        mean_profiles_df, nav_sensitivity_df, sa.bank_geometries, sa.config, out_dir=out_dir
    )
    f7 = generate_near_bank_sensitivity_figure(
        all_scenarios[("PY13", "S2")],
        ROOT_DIR / "outputs" / "figures" / "fig_phase2_p7_near_bank_sensitivity.png",
    )
    print(f"[OK] Saved near-bank reconstruction deliverables -> {out_dir}")
    print(f"[OK] Rendered Figure P2-7 -> {f7}")
    return all_scenarios, scen_df, curves_df, nav_dom_df


if __name__ == "__main__":
    run_phase2_reconstruction()

