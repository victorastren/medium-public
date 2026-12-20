#!/usr/bin/env python3
"""Phase 2 Task 2.3: Common geographical registration and Figure P2-1 (Survey geometry)."""

from __future__ import annotations

from pathlib import Path
import sys
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP_DIR.parent
SRC_DIR = ROOT_DIR / "src"
for _p in (str(SRC_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments._phase2_plot_style import (  # noqa: E402
    BLUE_MAIN,
    DARK_SLATE,
    NAVY,
    ORANGE_MAIN,
    PanelSpec,
    RED_ACCENT,
    SESSION_COLORS,
    TEAL_MAIN,
    add_shared_bottom_legend,
    create_two_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp import (  # noqa: E402
    Phase2Config,
    StageAPreparedDataset,
    export_geometry_deliverables,
    prepare_stage_a_dataset,
)


def generate_survey_geometry_figure(sa: StageAPreparedDataset, out_png: Path) -> Path:
    """Render Figure P2-1: Geographical GPS trajectories, reference axes, and estimated riverbanks."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = create_two_panel_card_figure(
        "Geographical Survey Geometry of the Rhone at Pyrimont",
        "GPS trajectories, reference axes, and estimated riverbanks (UTM Zone 31N)",
        (
            PanelSpec("A", "Cross section PY13 (S1 GPS)", "Reference axes and bank anchors", "blue"),
            PanelSpec("B", "Cross section PY17 (all 6 stages)", "Repeated Torrentboard transects", "teal"),
        ),
        has_bottom_legend=True,
        left_pad=0.074,
    )

    for ax, sec_id in zip(axes, ("PY13", "PY17")):
        geom = sa.section_geometries[sec_id]
        r0 = geom.r0
        e_x = geom.e_x
        e_y = geom.e_y

        # Representative wetted width at S1
        L_s1 = sa.bank_geometries[(sec_id, "S1")].wetted_width_m

        for rt in sa.registered_transects:
            tr = rt.transect
            if tr.section_id != sec_id:
                continue
            ok = (tr.step == 3) & np.isfinite(tr.easting_m) & np.isfinite(tr.northing_m) & (tr.gps_quality > 0)
            if int(np.sum(ok)) < 5:
                continue

            de = tr.easting_m[ok] - r0[0]
            dn = tr.northing_m[ok] - r0[1]
            is_acc = sa.accepted_map.get(tr.transect_id, True) and (rt.registration_method == "gps_utm")
            if is_acc:
                col = SESSION_COLORS.get(tr.session_id, BLUE_MAIN)
                ax.plot(de, dn, color=col, linewidth=1.35, alpha=0.58, zorder=3)
            else:
                ax.plot(de, dn, color=RED_ACCENT, linestyle="--", linewidth=1.6, alpha=0.82, zorder=4)

        # Reference cross-section chord from Right Bank (0, 0) to Left Bank L_s1 * e_y
        p_left = L_s1 * e_y
        ax.plot([0.0, p_left[0]], [0.0, p_left[1]], color=NAVY, linewidth=3.0, zorder=6)

        # Parallel bank segments (+/- 28 m along downstream e_x)
        s_bank = np.array([-28.0, 28.0])
        rb_pts = s_bank[:, None] * e_x[None, :]
        lb_pts = p_left[None, :] + s_bank[:, None] * e_x[None, :]
        ax.plot(rb_pts[:, 0], rb_pts[:, 1], color=DARK_SLATE, linewidth=2.4, linestyle=":", zorder=5)
        ax.plot(lb_pts[:, 0], lb_pts[:, 1], color=DARK_SLATE, linewidth=2.4, linestyle=":", zorder=5)

        ax.scatter([0.0], [0.0], s=85, color=ORANGE_MAIN, edgecolor=NAVY, linewidth=1.4, zorder=8)
        ax.scatter([p_left[0]], [p_left[1]], s=85, color=TEAL_MAIN, edgecolor=NAVY, linewidth=1.4, zorder=8)

        # Downstream flow direction arrow in clear upstream space
        p_mid = 0.45 * p_left - 24.0 * e_x
        ax.annotate(
            "",
            xy=(p_mid[0] + 16.0 * e_x[0], p_mid[1] + 16.0 * e_x[1]),
            xytext=(p_mid[0], p_mid[1]),
            arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": NAVY, "mutation_scale": 18},
            zorder=7,
        )
        ax.text(
            p_mid[0] - 4.0 * e_x[0],
            p_mid[1] - 4.0 * e_x[1],
            r"$e_x$ (flow)",
            fontsize=15.8,
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.94},
            zorder=8,
        )

        style_data_axes(ax, r"Relative UTM Easting $\Delta E$ (m)", r"Relative UTM Northing $\Delta N$ (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.14)

    handles = [
        Line2D([0], [0], color=SESSION_COLORS["S3"], lw=2.4),
        Line2D([0], [0], color=SESSION_COLORS["S1"], lw=2.4),
        Line2D([0], [0], color=SESSION_COLORS["S4"], lw=2.4),
        Line2D([0], [0], color=SESSION_COLORS["S2"], lw=2.4),
        Line2D([0], [0], color=SESSION_COLORS["S4Bis"], lw=2.4),
        Line2D([0], [0], color=SESSION_COLORS["S2Bis"], lw=2.4),
        Line2D([0], [0], color=NAVY, lw=3.0),
        Line2D([0], [0], color=RED_ACCENT, lw=2.0, ls="--"),
    ]
    labels = [
        "Stage S3",
        "Stage S1",
        "Stage S4",
        "Stage S2",
        "Stage S4Bis",
        "Stage S2Bis",
        "Reference section",
        "Flagged / ramp",
    ]
    add_shared_bottom_legend(fig, handles, labels, ncol=4, bbox_y=0.006, fontsize=17.4)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def run_phase2_registration(stage_a: StageAPreparedDataset | None = None) -> StageAPreparedDataset:
    """Export geometry deliverables and render Figure P2-1."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    out_dir = ROOT_DIR / "outputs" / "phase2" / "geometry"
    sec_p, reg_p, diag_p = export_geometry_deliverables(
        sa.section_geometries, sa.registered_transects, sa.accepted_map, out_dir
    )
    fig_p = generate_survey_geometry_figure(
        sa, ROOT_DIR / "outputs" / "figures" / "fig_phase2_p1_survey_geometry.png"
    )
    print(f"[OK] Saved section geometry -> {sec_p}")
    print(f"[OK] Saved registered transects Parquet -> {reg_p}")
    print(f"[OK] Saved registration diagnostics -> {diag_p}")
    print(f"[OK] Rendered Figure P2-1 -> {fig_p}")
    return sa


if __name__ == "__main__":
    run_phase2_registration()

