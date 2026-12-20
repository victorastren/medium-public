#!/usr/bin/env python3
"""Phase 2 Task 2.5: Riverbed bathymetry, bank positions, navigable widths, and Figure P2-2."""

from __future__ import annotations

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
    MUTED_SLATE,
    NAVY,
    PanelSpec,
    SESSION_COLORS,
    add_shared_bottom_legend,
    create_two_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp import (  # noqa: E402
    Phase2Config,
    StageAPreparedDataset,
    prepare_stage_a_dataset,
    reconstruct_bathymetry_and_navigable_domains,
)


def generate_bathymetry_figure(bathy_df: pd.DataFrame, out_png: Path) -> Path:
    """Render Figure P2-2: Mean cross-sectional bathymetry, IQR band, and draft limits."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = create_two_panel_card_figure(
        "Reconstructed Riverbed Bathymetry and Navigable Widths",
        "Equal-transect-weighted water depth, interquartile variability, and draft limits",
        (
            PanelSpec("A", "Primary section PY13", "Six stable stages and banks", "blue"),
            PanelSpec("B", "Downstream section PY17", "Six stable stages and banks", "teal"),
        ),
        has_bottom_legend=True,
    )

    sess_orders = {
        "PY13": ["S3", "S1", "S4", "S2", "S4Bis", "S2Bis"],
        "PY17": ["S3", "S1", "S4", "S2", "S4Bis", "S2Bis"],
    }

    for ax, sec_id in zip(axes, ("PY13", "PY17")):
        sub_sec = bathy_df.loc[bathy_df["section_id"] == sec_id]
        max_L = float(np.nanmax(sub_sec["y_right_edge_m"].to_numpy(dtype=np.float64)))

        for sess_id in sess_orders[sec_id]:
            df_s = sub_sec.loc[sub_sec["session_id"] == sess_id].sort_values(by="y_center_m")
            if df_s.empty:
                continue
            col = SESSION_COLORS[sess_id]
            L_s = float(np.nanmax(df_s["y_right_edge_m"].to_numpy(dtype=np.float64)))

            obs = df_s[~df_s["is_extrapolated"]]
            yc = df_s["y_center_m"].to_numpy()
            hc = df_s["depth_reconstructed_m"].to_numpy()
            # Respect sloped vs vertical bank boundary depth from bathymetry reconstruction
            h_r_bank = 0.0 if hc[0] < 0.8 * float(obs["depth_measured_mean_m"].iloc[0]) else float(hc[0])
            h_l_bank = 0.0 if hc[-1] < 0.8 * float(obs["depth_measured_mean_m"].iloc[-1]) else float(hc[-1])
            y_full = np.concatenate([[0.0, 0.0], yc, [L_s, L_s]])
            h_full = np.concatenate([[0.0, h_r_bank], hc, [h_l_bank, 0.0]])

            # Dashed extrapolated near-bank extensions, solid observed interior
            ax.plot(y_full, h_full, color=col, linestyle="--", linewidth=1.8, alpha=0.80, zorder=3)
            ax.plot(
                obs["y_center_m"],
                obs["depth_measured_mean_m"],
                color=col,
                linestyle="-",
                linewidth=2.6,
                zorder=5,
            )

            # Show between-transect IQR band on representative S2 session
            if sess_id == "S2":
                ax.fill_between(
                    obs["y_center_m"],
                    obs["depth_q25_m"],
                    obs["depth_q75_m"],
                    color=col,
                    alpha=0.18,
                    zorder=2,
                )

        # Reference minimum navigable depth h_min = 0.75 m placed in open mid-channel water
        ax.axhline(0.75, color=MUTED_SLATE, linestyle=":", linewidth=2.0, zorder=4)
        ax.text(
            0.50 * max_L,
            0.62,
            r"$h_{\min} = 0.75$ m",
            fontsize=15.8,
            fontweight="bold",
            color=MUTED_SLATE,
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.88},
        )

        style_data_axes(ax, "Transverse distance from right bank y (m)", "Water depth h (m)")
        ax.set_xlim(0.0, max_L + 1.5)
        ax.set_ylim(5.6, -0.15)  # Depth increases downward from water surface h = 0

    handles = [
        Line2D([0], [0], color=SESSION_COLORS["S3"], lw=2.6),
        Line2D([0], [0], color=SESSION_COLORS["S1"], lw=2.6),
        Line2D([0], [0], color=SESSION_COLORS["S4"], lw=2.6),
        Line2D([0], [0], color=SESSION_COLORS["S2"], lw=2.6),
        Line2D([0], [0], color=SESSION_COLORS["S4Bis"], lw=2.6),
        Line2D([0], [0], color=SESSION_COLORS["S2Bis"], lw=2.6),
    ]
    labels = [
        r"S3 (118 $\mathrm{m^3/s}$)",
        r"S1 (221 $\mathrm{m^3/s}$)",
        r"S4 (228 $\mathrm{m^3/s}$)",
        r"S2 (332 $\mathrm{m^3/s}$)",
        r"S4Bis (332 $\mathrm{m^3/s}$)",
        r"S2Bis (433 $\mathrm{m^3/s}$)",
    ]
    add_shared_bottom_legend(fig, handles, labels, ncol=3, bbox_y=0.005, fontsize=18.2)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def run_phase2_bathymetry(
    stage_a: StageAPreparedDataset | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reconstruct bathymetry, compare wetted areas, and render Figure P2-2."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    out_dir = ROOT_DIR / "outputs" / "phase2" / "bathymetry"
    bathy_df, geom_df, nav_df = reconstruct_bathymetry_and_navigable_domains(
        sa.registered_transects,
        sa.accepted_map,
        sa.bank_geometries,
        sa.config,
        out_dir=out_dir,
        bank_estimates_df=sa.bank_estimates_df,
    )
    fig_p = generate_bathymetry_figure(
        bathy_df, ROOT_DIR / "outputs" / "figures" / "fig_phase2_p2_bathymetry.png"
    )
    p_geom = geom_df[np.isclose(geom_df["bin_width_m"], 1.0)]
    print(f"[OK] Saved bathymetry deliverables -> {out_dir}")
    print(f"[OK] Rendered Figure P2-2 -> {fig_p}")
    print(
        p_geom[
            [
                "section_id",
                "session_id",
                "wetted_width_m",
                "measured_width_m",
                "area_reconstructed_m2",
                "area_reported_median_m2",
                "area_relative_diff_eps_A",
            ]
        ].to_string(index=False)
    )
    return bathy_df, geom_df, nav_df


if __name__ == "__main__":
    run_phase2_bathymetry()

