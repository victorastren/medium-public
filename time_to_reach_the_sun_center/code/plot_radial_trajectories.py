#!/usr/bin/env python3
"""
plot_radial_trajectories.py

Generates Figure 2 ("Free-Fall Trajectories Inside the Sun") for the subsection
"Comparison of fall times":
  - Single-panel comparison of the normalized radial trajectories x(t) = r(t)/R_sun
    as a function of elapsed physical time (in minutes) for all four gravitational
    models:
      1. BS2005-OP standard solar model (numerical solution)
      2. Point-mass approximation (exact cycloidal parametric solution)
      3. Constant gravity (parabolic analytical solution)
      4. Homogeneous sphere (harmonic analytical solution)
  - Reads trajectory coordinates programmatically from outputs/trajectories.csv
    and fall-time annotations from outputs/model_comparison.csv.

Matches the visual identity, color palette, and font-size hierarchy of Figure 1
(images/fig01_solar_mass_distribution.png).

Output:
  - images/fig02_radial_trajectories.png (300 dpi)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as patches
from matplotlib.ticker import FixedFormatter, FixedLocator

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
TRAJECTORIES_CSV = PROJECT_DIR / "outputs" / "trajectories.csv"
COMPARISON_CSV = PROJECT_DIR / "outputs" / "model_comparison.csv"
OUTPUT_PNG = PROJECT_DIR / "images" / "fig02_radial_trajectories.png"


def load_and_validate_data(
    trajectories_path: Path = TRAJECTORIES_CSV,
    comparison_path: Path = COMPARISON_CSV,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, float | str]]]:
    """Load trajectories and fall-time summary tables and verify boundary invariants."""
    if not trajectories_path.exists():
        raise FileNotFoundError(
            f"Trajectories file not found at {trajectories_path}. Run `python3 main.py` first."
        )
    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Model comparison file not found at {comparison_path}. Run `python3 main.py` first."
        )

    df_traj = pd.read_csv(trajectories_path)
    df_comp = pd.read_csv(comparison_path)

    required_models = ("constant", "point_mass", "homogeneous", "solar_bs2005")
    summary: dict[str, dict[str, float | str]] = {}
    for _, row in df_comp.iterrows():
        key = str(row["model_key"])
        summary[key] = {
            "label": str(row["model_label"]),
            "fall_time_min": float(row["fall_time_min"]),
        }

    trajectories: dict[str, pd.DataFrame] = {}
    for key in required_models:
        if key not in summary:
            raise ValueError(f"Missing model '{key}' in {comparison_path}.")
        sub = df_traj[df_traj["model_key"] == key].copy()
        if sub.empty:
            raise ValueError(f"Missing trajectory rows for '{key}' in {trajectories_path}.")

        t_arr = sub["t_min"].to_numpy(dtype=float)
        x_arr = sub["x"].to_numpy(dtype=float)
        t_fall = float(summary[key]["fall_time_min"])

        if not (np.isclose(t_arr[0], 0.0, atol=1e-12) and np.isclose(x_arr[0], 1.0, atol=1e-12)):
            raise ValueError(
                f"Trajectory '{key}' must start at (t=0, x=1); got ({t_arr[0]}, {x_arr[0]})."
            )
        if not (np.isclose(t_arr[-1], t_fall, rtol=1e-10, atol=1e-10) and np.isclose(x_arr[-1], 0.0, atol=1e-12)):
            raise ValueError(
                f"Trajectory '{key}' must end at (t={t_fall}, x=0); got ({t_arr[-1]}, {x_arr[-1]})."
            )
        if np.any(np.diff(t_arr) < 0.0):
            raise ValueError(f"Trajectory '{key}' time coordinates must be monotonically increasing.")

        trajectories[key] = sub

    return trajectories, summary


def create_figure(png_path: Path = OUTPUT_PNG) -> None:
    """Render Figure 2 to PNG (300 dpi)."""
    trajectories, summary = load_and_validate_data()

    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94a3b8",
            "axes.linewidth": 1.25,
        }
    )

    # Editorial light surface & typography ink hierarchy (identical to Figure 1)
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GRID_COLOR = "#e2e8f0"

    # Model color palette (orange & blue-gray match Figure 1 verbatim)
    SOLAR_AMBER = "#d97706"
    SOLAR_AMBER_DARK = "#b45309"
    SOLAR_AMBER_BG = "#fffbeb"
    SOLAR_AMBER_BORDER = "#f59e0b"

    HOM_SLATE = "#475569"

    POINT_BLUE = "#2563eb"
    POINT_BLUE_DARK = "#1d4ed8"

    CONST_GREEN = "#059669"
    CONST_GREEN_DARK = "#047857"

    # Standard 15.6 x 9.6 in canvas at 300 dpi (4680 x 2880 px, matching Figure 1)
    fig_w, fig_h = 15.6, 9.6
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    # 1. Global Figure Title (29.5 pt bold) & Subtitle (24.0 pt italic) — exact match to Figure 1
    fig.text(
        0.50,
        0.955,
        "Free-Fall Trajectories Inside the Sun",
        fontsize=29.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.898,
        "Comparison of three analytical approximations and a realistic solar model",
        fontsize=24.0,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )

    # Full-canvas background axes for the rounded card container
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    card_x, card_w = 0.014, 0.972
    card_y, card_h = 0.140, 0.716
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (card_x, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.4,
            zorder=1,
        )
    )

    # Single large plot area inside the rounded card
    plot_x = card_x + 0.076
    plot_w = card_w - 0.104
    plot_y = card_y + 0.108
    plot_h = card_h - 0.142

    ax = fig.add_axes([plot_x, plot_y, plot_w, plot_h], zorder=2)
    ax.set_facecolor(BG_WHITE)

    ax.grid(True, which="major", linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax.set_axisbelow(True)

    # Subtle physical boundary line at x = 1 (solar surface) matching the x = 0 spine
    ax.axhline(1.0, color="#cbd5e1", linestyle="-", linewidth=1.25, zorder=2)

    # Explicit physical boundary labels (19.2 pt bold MUTED_SLATE, matching Figure 1 hierarchy)
    ax.text(
        1.05,
        1.022,
        "Solar surface (release from rest)",
        fontsize=19.2,
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="bottom",
        zorder=4,
    )
    ax.text(
        1.05,
        0.024,
        "Solar center",
        fontsize=19.2,
        fontweight="bold",
        color=MUTED_SLATE,
        ha="left",
        va="bottom",
        zorder=4,
    )

    # Trajectory style definitions (matching Figure 1 stroke widths: 3.5 pt solid vs 2.8 pt analytical)
    style_map = {
        "homogeneous": {
            "color": HOM_SLATE,
            "linestyle": (0, (5.2, 2.6)),
            "linewidth": 2.8,
            "zorder": 3,
            "legend_label": str(summary["homogeneous"]["label"]),
        },
        "constant": {
            "color": CONST_GREEN,
            "linestyle": (0, (1.2, 2.2)),
            "linewidth": 2.9,
            "zorder": 4,
            "legend_label": str(summary["constant"]["label"]),
        },
        "point_mass": {
            "color": POINT_BLUE,
            "linestyle": (0, (5.2, 2.2, 1.2, 2.2)),
            "linewidth": 2.8,
            "zorder": 5,
            "legend_label": str(summary["point_mass"]["label"]),
        },
        "solar_bs2005": {
            "color": SOLAR_AMBER,
            "linestyle": "-",
            "linewidth": 3.5,
            "zorder": 6,
            "legend_label": f"{summary['solar_bs2005']['label']} solar model",
        },
    }

    # Plot all four trajectories strictly over [0, t_fall] without smoothing or extrapolation
    for key in ("homogeneous", "constant", "point_mass", "solar_bs2005"):
        sub = trajectories[key]
        st = style_map[key]
        t_vals = sub["t_min"].to_numpy(dtype=float)
        x_vals = sub["x"].to_numpy(dtype=float)

        line_kwargs = dict(
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            zorder=st["zorder"],
        )
        if st["linestyle"] == "-":
            line_kwargs["solid_capstyle"] = "round"
        else:
            line_kwargs["dash_capstyle"] = "round"

        ax.plot(t_vals, x_vals, **line_kwargs)

    # Common initial-condition marker at (t = 0, x = 1)
    ax.scatter(
        [0.0],
        [1.0],
        s=115,
        facecolor=BG_WHITE,
        edgecolor=DARK_SLATE,
        linewidth=2.2,
        clip_on=False,
        zorder=7,
    )

    # Colored terminal markers at (t_fall, 0)
    for key, marker_size, z_ord in (
        ("homogeneous", 140, 7),
        ("constant", 140, 7),
        ("point_mass", 140, 8),
        ("solar_bs2005", 165, 9),
    ):
        t_fall = float(summary[key]["fall_time_min"])
        ax.scatter(
            [t_fall],
            [0.0],
            s=marker_size,
            facecolor=style_map[key]["color"],
            edgecolor=BG_WHITE,
            linewidth=2.2,
            clip_on=False,
            zorder=z_ord,
        )

    # Programmatic arrival-time labels (18.6 pt matching Figure 1 Panel B; 20.0 pt emphasized BS2005-OP)
    t_pm = float(summary["point_mass"]["fall_time_min"])
    t_bs = float(summary["solar_bs2005"]["fall_time_min"])
    t_cg = float(summary["constant"]["fall_time_min"])
    t_hs = float(summary["homogeneous"]["fall_time_min"])

    # 1. Point mass (29.49 min) - lower-left open region
    ax.annotate(
        f"{t_pm:.2f} min",
        xy=(t_pm - 0.20, 0.012),
        xytext=(26.4, 0.086),
        fontsize=18.6,
        fontweight="bold",
        color=POINT_BLUE_DARK,
        ha="right",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=POINT_BLUE_DARK,
            lw=1.55,
            connectionstyle="arc3,rad=0.06",
        ),
        zorder=8,
    )

    # 2. BS2005-OP solar model (30.65 min) - emphasized warm amber box, staggered upper-left
    ax.annotate(
        f"{t_bs:.2f} min",
        xy=(t_bs - 0.08, 0.018),
        xytext=(25.8, 0.234),
        fontsize=20.0,
        fontweight="bold",
        color=SOLAR_AMBER_DARK,
        ha="right",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.34",
            facecolor=SOLAR_AMBER_BG,
            edgecolor=SOLAR_AMBER_BORDER,
            linewidth=1.45,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.32,head_length=0.45",
            color=SOLAR_AMBER_DARK,
            lw=1.75,
            connectionstyle="arc3,rad=-0.15",
        ),
        zorder=9,
    )

    # 3. Constant gravity (37.54 min) - upper-right open region
    ax.annotate(
        f"{t_cg:.2f} min",
        xy=(t_cg + 0.05, 0.018),
        xytext=(38.2, 0.318),
        fontsize=18.6,
        fontweight="bold",
        color=CONST_GREEN_DARK,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=CONST_GREEN_DARK,
            lw=1.55,
            connectionstyle="arc3,rad=0.10",
        ),
        zorder=8,
    )

    # 4. Homogeneous sphere (41.70 min) - lower-right open region
    ax.annotate(
        f"{t_hs:.2f} min",
        xy=(t_hs + 0.04, 0.018),
        xytext=(41.9, 0.160),
        fontsize=18.6,
        fontweight="bold",
        color=HOM_SLATE,
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=1.15,
        ),
        arrowprops=dict(
            arrowstyle="->,head_width=0.30,head_length=0.42",
            color=HOM_SLATE,
            lw=1.55,
            connectionstyle="arc3,rad=-0.08",
        ),
        zorder=8,
    )

    # Axes ranges, ticks (17.4 pt DARK_SLATE), and axis labels (20.0 pt xlabel, 19.4 pt ylabel)
    x_ticks = list(range(0, 46, 5))
    y_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    y_tick_labels = ["0", "0.2", "0.4", "0.6", "0.8", "1"]

    ax.set_xlim(0.0, 45.8)
    ax.set_ylim(0.0, 1.115)
    ax.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in x_ticks]))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(y_tick_labels))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=17.4,
        labelcolor=DARK_SLATE,
        length=6,
        width=1.25,
        color="#94a3b8",
        pad=6,
    )

    ax.set_xlabel(
        "Elapsed time (min)",
        fontsize=20.0,
        fontweight="bold",
        color=SLATE,
        labelpad=10,
    )
    ax.set_ylabel(
        r"Normalized radial distance, $\mathbf{r / R_\odot}$",
        fontsize=19.4,
        fontweight="bold",
        color=SLATE,
        labelpad=8,
    )

    # Shared Bottom Legend (19.2 pt bold NAVY, matching Figure 1 verbatim)
    legend_order = ("solar_bs2005", "constant", "point_mass", "homogeneous")
    legend_handles = []
    for key in legend_order:
        st = style_map[key]
        kw = dict(
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=3.6 if key == "solar_bs2005" else 3.0,
            label=st["legend_label"],
        )
        if st["linestyle"] == "-":
            kw["solid_capstyle"] = "round"
        else:
            kw["dash_capstyle"] = "round"
        legend_handles.append(Line2D([0], [0], **kw))

    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.012),
        ncol=2,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.98,
        fontsize=19.2,
        columnspacing=3.2,
        handlelength=2.8,
        handletextpad=0.65,
        labelspacing=0.42,
        borderpad=0.50,
    )
    leg.get_frame().set_linewidth(1.3)
    for text in leg.get_texts():
        text.set_color(NAVY)
        text.set_fontweight("bold")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)

    print(
        f"[OK] Saved {png_path} | "
        f"Fall times: Point mass = {t_pm:.2f} min, BS2005-OP = {t_bs:.2f} min, "
        f"Constant = {t_cg:.2f} min, Homogeneous = {t_hs:.2f} min"
    )


if __name__ == "__main__":
    create_figure()
