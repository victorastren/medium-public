#!/usr/bin/env python3
"""Phase 2 Task 2.8: Between-transect variability, bootstrap CIs, spatial covariance, and Figure P2-5."""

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
    MUTED_SLATE,
    NAVY,
    ORANGE_MAIN,
    PanelSpec,
    TEAL_MAIN,
    add_shared_bottom_legend,
    create_two_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp import (  # noqa: E402
    Phase2Config,
    StageAPreparedDataset,
    prepare_stage_a_dataset,
    quantify_profile_uncertainty,
    reconstruct_transverse_profiles,
)


def generate_uncertainty_figure(
    tr_binned_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    out_png: Path,
) -> Path:
    """Render Figure P2-5: Individual transects, IQR spread, mean profile, and 95% pointwise bootstrap CI."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = create_two_panel_card_figure(
        "Between-Transect Variability and Bootstrap Uncertainty",
        "Individual ADCP crossings vs 95% pointwise bootstrap CI of the mean",
        (
            PanelSpec("A", "Moderate flow: PY13 S1", "23 accepted crossings, pointwise CI", "blue"),
            PanelSpec("B", "High flow: PY13 S2Bis", "30 accepted crossings, pointwise CI", "orange"),
        ),
        has_bottom_legend=True,
    )

    tb = tr_binned_df[
        (tr_binned_df["representation"] == "upper_025_075")
        & (np.isclose(tr_binned_df["bin_width_m"], 1.0))
    ].copy()

    for ax, sess_id, main_col in zip(axes, ("S1", "S2Bis"), (BLUE_MAIN, ORANGE_MAIN)):
        tb_s = tb[(tb["section_id"] == "PY13") & (tb["session_id"] == sess_id)]
        st_s = stats_df[(stats_df["section_id"] == "PY13") & (stats_df["session_id"] == sess_id)].sort_values("y_center_m")
        supp = st_s[st_s["well_supported"]]

        for _, grp_tr in tb_s.groupby("transect_id"):
            g_sorted = grp_tr.sort_values("y_center_m")
            ax.plot(
                g_sorted["y_center_m"],
                g_sorted["u_x_median_m_s"],
                color="#94a3b8",
                linewidth=1.05,
                alpha=0.38,
                zorder=2,
            )

        # Between-transect interquartile range [Q25, Q75]
        ax.fill_between(
            supp["y_center_m"],
            supp["u_x_q25_m_s"],
            supp["u_x_q75_m_s"],
            color=TEAL_MAIN,
            alpha=0.18,
            zorder=3,
        )
        # 95% whole-transect bootstrap CI of the mean profile
        ax.fill_between(
            supp["y_center_m"],
            supp["u_x_boot_ci_low_m_s"],
            supp["u_x_boot_ci_high_m_s"],
            color=main_col,
            alpha=0.38,
            zorder=4,
        )
        ax.plot(
            supp["y_center_m"],
            supp["u_x_mean_m_s"],
            color=NAVY,
            linewidth=2.8,
            zorder=6,
        )

        style_data_axes(ax, "Transverse position y (m)", r"Velocity $u_x$ (m/s)")
        ax.set_xlim(0.0, 80.0)
        ax.set_ylim(-0.05, 2.70)

    handles = [
        Line2D([0], [0], color="#94a3b8", lw=1.6),
        patches.Patch(facecolor=TEAL_MAIN, alpha=0.25, edgecolor="none"),
        patches.Patch(facecolor=BLUE_MAIN, alpha=0.42, edgecolor="none"),
        Line2D([0], [0], color=NAVY, lw=2.8),
    ]
    labels = [
        "Individual transects",
        "Between-transect IQR",
        "95% pointwise bootstrap CI",
        "Session mean profile",
    ]
    add_shared_bottom_legend(fig, handles, labels, ncol=2, bbox_y=0.005, fontsize=18.4)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def run_phase2_uncertainty(
    stage_a: StageAPreparedDataset | None = None,
    tr_binned_df: pd.DataFrame | None = None,
    mean_profiles_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Task 2.8 and generate Figure P2-5."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    if tr_binned_df is None or mean_profiles_df is None:
        tr_binned_df, mean_profiles_df, _, _, _ = reconstruct_transverse_profiles(
            sa.registered_transects, sa.accepted_map, sa.bank_geometries, sa.config
        )

    out_dir = ROOT_DIR / "outputs" / "phase2" / "uncertainty"
    start_times = {
        tr.transect_id: float(tr.time_s[0])
        for tr in sa.transects
        if tr.time_s.size > 0
    }
    stats_df, boot_sum_df = quantify_profile_uncertainty(
        tr_binned_df,
        mean_profiles_df,
        sa.bank_geometries,
        sa.config,
        out_dir=out_dir,
        transect_start_times=start_times,
    )
    f5 = generate_uncertainty_figure(
        tr_binned_df, stats_df, ROOT_DIR / "outputs" / "figures" / "fig_phase2_p5_statistical_uncertainty.png"
    )
    print(f"[OK] Saved uncertainty deliverables -> {out_dir}")
    print(f"[OK] Rendered Figure P2-5 -> {f5}")
    print(
        boot_sum_df[
            [
                "section_id",
                "session_id",
                "n_accepted_transects",
                "chronologically_sorted",
                "median_between_transect_std_ux_m_s",
                "median_pointwise_ci_halfwidth_ux_m_s",
                "median_block2_ci_halfwidth_ux_m_s",
                "median_block4_ci_halfwidth_ux_m_s",
                "median_lag1_spatial_correlation",
            ]
        ].to_string(index=False)
    )
    return stats_df, boot_sum_df


if __name__ == "__main__":
    run_phase2_uncertainty()

