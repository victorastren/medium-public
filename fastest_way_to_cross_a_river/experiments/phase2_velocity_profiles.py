#!/usr/bin/env python3
"""Phase 2 Tasks 2.6 & 2.7: Vertical structure (Figure P2-3) and transverse profiles (Figure P2-4)."""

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
    BLUE_MAIN,
    DARK_SLATE,
    GREEN_ACCENT,
    MUTED_SLATE,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    PanelSpec,
    SESSION_COLORS,
    TEAL_MAIN,
    add_shared_bottom_legend,
    create_four_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp import (  # noqa: E402
    Phase2Config,
    StageAPreparedDataset,
    analyze_vertical_structure,
    prepare_stage_a_dataset,
    reconstruct_bathymetry_and_navigable_domains,
    reconstruct_transverse_profiles,
)


def generate_vertical_structure_figure(
    nc_arrays: dict[str, np.ndarray],
    bathy_df: pd.DataFrame,
    rep_comp_df: pd.DataFrame,
    out_png: Path,
) -> Path:
    """Render Figure P2-3: 2D vertical velocity sections (unmeasured cells blank) + layer comparison."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = create_four_panel_card_figure(
        "Vertical Velocity Structure of the Rhone at Pyrimont",
        "Observed depth cells (unmeasured zones blank) and upper-layer comparison",
        (
            PanelSpec("A", "Low discharge: PY13 S3", r"Observed cells (118 $\mathrm{m^3/s}$)", "teal"),
            PanelSpec("B", "Medium discharge: PY13 S1", r"Observed cells (221 $\mathrm{m^3/s}$)", "blue"),
            PanelSpec("C", "High discharge: PY13 S2Bis", r"Observed cells (433 $\mathrm{m^3/s}$)", "orange"),
            PanelSpec("D", "Layer velocity representations", "Upper layer vs depth average (S2)", "purple"),
        ),
        has_bottom_legend=True,
        left_pad=0.074,
        top_pad=0.110,
    )

    y_c = nc_arrays["y_centers_m"]
    z_c = nc_arrays["z_centers_m"]
    dy = float(y_c[1] - y_c[0])
    dz = float(z_c[1] - z_c[0])
    y_edges = np.concatenate([[y_c[0] - 0.5 * dy], 0.5 * (y_c[:-1] + y_c[1:]), [y_c[-1] + 0.5 * dy]])
    z_edges = np.concatenate([[z_c[0] - 0.5 * dz], 0.5 * (z_c[:-1] + z_c[1:]), [z_c[-1] + 0.5 * dz]])

    group_list = [str(x) for x in nc_arrays["group_labels"].tolist()]
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#f8fafc", alpha=0.0)  # Leave unsupported cells completely blank!

    mesh_obj = None
    for ax, sess_id in zip(axes[:3], ("S3", "S1", "S2Bis")):
        g_key = f"PY13_{sess_id}"
        g_idx = group_list.index(g_key)
        ux_grid = np.ma.masked_invalid(nc_arrays["u_x_yz"][g_idx].T)  # (n_z, n_y)

        mesh_obj = ax.pcolormesh(
            y_edges,
            z_edges,
            ux_grid,
            cmap=cmap,
            vmin=0.0,
            vmax=2.6,
            shading="flat",
            zorder=3,
        )

        b_sub = bathy_df[(bathy_df["section_id"] == "PY13") & (bathy_df["session_id"] == sess_id)].sort_values("y_center_m")
        L_s = float(b_sub["y_right_edge_m"].max())
        yb_plot = np.concatenate([[0.0], b_sub["y_center_m"].to_numpy(), [L_s]])
        hb_plot = np.concatenate([[0.0], b_sub["depth_reconstructed_m"].to_numpy(), [0.0]])
        ax.plot(yb_plot, hb_plot, color=NAVY, linewidth=2.5, zorder=6)

        # Highlight principal upper layer [0.25, 0.75 m]
        ax.axhline(0.25, color=ORANGE_MAIN, linestyle="--", linewidth=1.7, zorder=7)
        ax.axhline(0.75, color=ORANGE_MAIN, linestyle="--", linewidth=1.7, zorder=7)

        style_data_axes(ax, "Transverse position y (m)", "Depth z (m)")
        ax.set_xlim(0.0, 80.0)
        ax.set_ylim(5.2, 0.0)

    # Compact horizontal colorbar inside Panel C open bedrock zone (bottom-left below sloped bed)
    if mesh_obj is not None:
        cax = axes[2].inset_axes([0.06, 0.16, 0.36, 0.055])
        cb = fig.colorbar(mesh_obj, cax=cax, orientation="horizontal")
        cb.set_label(r"$u_x$ (m/s)", fontsize=15.6, fontweight="bold", color=NAVY)
        cb.ax.tick_params(labelsize=14.4, colors=DARK_SLATE)

    # Panel D: Upper-layer vs depth-averaged vs surface extrapolation on PY13 S2
    ax_d = axes[3]
    rc = rep_comp_df[(rep_comp_df["section_id"] == "PY13") & (rep_comp_df["session_id"] == "S2")].sort_values("y_center_m")
    rc_s = rc[rc["well_supported_upper"]]
    ax_d.plot(rc_s["y_center_m"], rc_s["u_x_upper_m_s"], color=ORANGE_MAIN, linewidth=3.0, zorder=6)
    ax_d.plot(rc_s["y_center_m"], rc_s["u_x_depth_averaged_m_s"], color=BLUE_MAIN, linewidth=2.6, linestyle="--", zorder=5)
    ax_d.plot(rc_s["y_center_m"], rc_s["u_x_measured_column_m_s"], color=TEAL_MAIN, linewidth=2.2, linestyle="-.", zorder=4)
    ax_d.plot(rc_s["y_center_m"], rc_s["u_x_surface_power_m_s"], color=PURPLE_MAIN, linewidth=2.0, linestyle=":", zorder=4)
    style_data_axes(ax_d, "Transverse position y (m)", r"Velocity $u_x$ (m/s)")
    ax_d.set_xlim(0.0, 80.0)
    ax_d.set_ylim(0.0, 2.45)

    handles = [
        Line2D([0], [0], color=ORANGE_MAIN, lw=3.0),
        Line2D([0], [0], color=BLUE_MAIN, lw=2.6, ls="--"),
        Line2D([0], [0], color=TEAL_MAIN, lw=2.2, ls="-."),
        Line2D([0], [0], color=PURPLE_MAIN, lw=2.0, ls=":"),
        Line2D([0], [0], color=NAVY, lw=2.5),
    ]
    labels = [
        "Upper layer (0.25-0.75 m)",
        "Instrument depth average",
        "Measured column average",
        "Power-law surface estimate",
        "Reconstructed riverbed",
    ]
    add_shared_bottom_legend(fig, handles, labels, ncol=3, bbox_y=0.006, fontsize=18.2)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def generate_discharge_profiles_figure(mean_profiles_df: pd.DataFrame, out_png: Path) -> Path:
    """Render Figure P2-4: Transverse profiles across discharge sessions at PY13 and PY17."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = create_four_panel_card_figure(
        "Empirical Current Profiles Across Six Stable Hydraulic Stages",
        "Upper-layer (0.25 to 0.75 m) longitudinal and transverse flows",
        (
            PanelSpec("A", "Longitudinal profiles at PY13", "Six stable stages (S3 to S2Bis)", "blue"),
            PanelSpec("B", "Longitudinal profiles at PY17", "Six stable stages (S3 to S2Bis)", "teal"),
            PanelSpec("C", "Normalized shape collapse at PY13", r"Scaled velocity $u_x / U$ across $Q$", "orange"),
            PanelSpec("D", r"Transverse current $u_y$ at PY13", "Secondary cross-river components", "purple"),
        ),
        has_bottom_legend=True,
        left_pad=0.076,
        top_pad=0.110,
    )

    mp = mean_profiles_df[
        (mean_profiles_df["representation"] == "upper_025_075")
        & (np.isclose(mean_profiles_df["bin_width_m"], 1.0))
    ].copy()

    for ax_idx, sec_id in ((0, "PY13"), (1, "PY17")):
        ax = axes[ax_idx]
        s_list = ["S3", "S1", "S4", "S2", "S4Bis", "S2Bis"]
        for sess_id in s_list:
            grp = mp[(mp["section_id"] == sec_id) & (mp["session_id"] == sess_id)].sort_values("y_center_m")
            y_all = grp["y_center_m"].to_numpy(dtype=np.float64)
            u_supp_line = np.where(grp["well_supported"].to_numpy(dtype=bool), grp["u_x_mean_m_s"].to_numpy(dtype=np.float64), np.nan)
            col = SESSION_COLORS[sess_id]
            ax.plot(y_all, u_supp_line, color=col, linewidth=2.7, zorder=5)
            sparse = grp[(~grp["well_supported"]) & (grp["n_transects"] >= 2)]
            if not sparse.empty:
                ax.scatter(sparse["y_center_m"], sparse["u_x_mean_m_s"], color=col, s=26, alpha=0.55, zorder=4)
        style_data_axes(ax, "Transverse position y (m)", r"Velocity $u_x$ (m/s)")
        ax.set_xlim(0.0, 84.0)
        ax.set_ylim(-0.05, 2.55)

    # Panel C: Normalized u_x / U_measured vs Y = y / L_river at PY13
    ax_c = axes[2]
    for sess_id in ("S3", "S1", "S4", "S2", "S4Bis", "S2Bis"):
        grp = mp[(mp["section_id"] == "PY13") & (mp["session_id"] == sess_id)].sort_values("y_center_m")
        supp = grp[grp["well_supported"]]
        u_mean_supp = float(np.trapezoid(supp["u_x_mean_m_s"], supp["y_center_m"]) / (supp["y_center_m"].iloc[-1] - supp["y_center_m"].iloc[0]))
        ax_c.plot(supp["Y_normalized"], supp["u_x_mean_m_s"] / u_mean_supp, color=SESSION_COLORS[sess_id], linewidth=2.5, zorder=5)
    ax_c.axhline(1.0, color=MUTED_SLATE, linestyle=":", linewidth=1.8, zorder=3)
    style_data_axes(ax_c, "Normalized position Y = y / L", r"Scaled speed $u_x / U$")
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.55)

    # Panel D: Transverse velocity u_y(y) at PY13
    ax_d = axes[3]
    ax_d.axhline(0.0, color=DARK_SLATE, linestyle="--", linewidth=1.6, zorder=3)
    for sess_id in ("S3", "S1", "S4", "S2", "S4Bis", "S2Bis"):
        grp = mp[(mp["section_id"] == "PY13") & (mp["session_id"] == sess_id)].sort_values("y_center_m")
        supp = grp[grp["well_supported"]]
        ax_d.plot(supp["y_center_m"], supp["u_y_mean_m_s"], color=SESSION_COLORS[sess_id], linewidth=2.4, zorder=5)
    style_data_axes(ax_d, "Transverse position y (m)", r"Transverse $u_y$ (m/s)")
    ax_d.set_xlim(0.0, 84.0)
    ax_d.set_ylim(-0.35, 0.35)

    handles = [
        Line2D([0], [0], color=SESSION_COLORS["S3"], lw=2.8),
        Line2D([0], [0], color=SESSION_COLORS["S1"], lw=2.8),
        Line2D([0], [0], color=SESSION_COLORS["S4"], lw=2.8),
        Line2D([0], [0], color=SESSION_COLORS["S2"], lw=2.8),
        Line2D([0], [0], color=SESSION_COLORS["S4Bis"], lw=2.8),
        Line2D([0], [0], color=SESSION_COLORS["S2Bis"], lw=2.8),
    ]
    labels = [
        r"S3 (118 $\mathrm{m^3/s}$)",
        r"S1 (221 $\mathrm{m^3/s}$)",
        r"S4 (228 $\mathrm{m^3/s}$)",
        r"S2 (332 $\mathrm{m^3/s}$)",
        r"S4Bis (332 $\mathrm{m^3/s}$)",
        r"S2Bis (433 $\mathrm{m^3/s}$)",
    ]
    add_shared_bottom_legend(fig, handles, labels, ncol=3, bbox_y=0.005, fontsize=18.4)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def run_phase2_velocity_profiles(
    stage_a: StageAPreparedDataset | None = None,
    bathy_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Tasks 2.6 and 2.7 and generate Figures P2-3 and P2-4."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    if bathy_df is None:
        bathy_df, _, _ = reconstruct_bathymetry_and_navigable_domains(
            sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config
        )

    vert_dir = ROOT_DIR / "outputs" / "phase2" / "vertical"
    cov_df, _, rep_comp_df, nc_arrays = analyze_vertical_structure(
        sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config, out_dir=vert_dir
    )

    prof_dir = ROOT_DIR / "outputs" / "phase2" / "profiles"
    tb_df, mp_df, recip_df, diag_df, interp_df = reconstruct_transverse_profiles(
        sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config, out_dir=prof_dir
    )

    f3 = generate_vertical_structure_figure(
        nc_arrays, bathy_df, rep_comp_df, ROOT_DIR / "outputs" / "figures" / "fig_phase2_p3_vertical_structure.png"
    )
    f4 = generate_discharge_profiles_figure(
        mp_df, ROOT_DIR / "outputs" / "figures" / "fig_phase2_p4_discharge_profiles.png"
    )

    print(f"[OK] Saved vertical structure deliverables -> {vert_dir}")
    print(f"[OK] Saved transverse profile deliverables -> {prof_dir}")
    print(f"[OK] Rendered Figure P2-3 -> {f3}")
    print(f"[OK] Rendered Figure P2-4 -> {f4}")
    print(
        diag_df[diag_df["representation"] == "upper_025_075"][
            ["section_id", "session_id", "n_well_supported_bins", "supported_span_m", "R_perp", "transverse_category"]
        ].to_string(index=False)
    )
    return tb_df, mp_df, recip_df, diag_df, interp_df


if __name__ == "__main__":
    run_phase2_velocity_profiles()

