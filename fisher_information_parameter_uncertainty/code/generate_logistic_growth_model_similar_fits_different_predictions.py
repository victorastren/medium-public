#!/usr/bin/env python3
"""
generate_logistic_growth_model_similar_fits_different_predictions.py

Generates Figure 4 ("Similar Fits, Different Predictions") for subsection
"Similar fits, different predictions" of the article:
"Fisher information and parameter uncertainty in nonlinear models"

Fits three two-parameter logistic growth curves with prescribed fixed saturation
levels K in {4, 10, 50} million subscribers (estimating r > 0 and t0 via SciPy
nonlinear least squares with method='trf', jac='2-point', ftol=xtol=gtol=1e-12),
and generates a two-panel publication figure:
  - Panel A: Agreement with the observations over Q1 2020 to Q4 2021 (t in [0, 7])
  - Panel B: Divergence of the predictions through Q4 2025 (t in [0, 23])

Outputs:
  - images/logistic_growth_model_similar_fits_different_predictions.png (300 dpi)
  - data/logistic_growth_model_fixed_saturation_fits.csv
"""

import csv
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker
from matplotlib.ticker import FixedLocator, FixedFormatter

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_DIR / "images" / "logistic_growth_model_similar_fits_different_predictions.png"
OUTPUT_CSV = PROJECT_DIR / "data" / "logistic_growth_model_fixed_saturation_fits.csv"

QUARTERS_SHORT = ["Q1", "Q2", "Q3", "Q4", "Q1", "Q2", "Q3", "Q4"]
T_OBS = np.arange(8, dtype=float)
Y_OBS = np.array([1.1, 1.3, 1.5, 1.6, 1.8, 1.9, 2.2, 2.5], dtype=float)
SST = float(np.sum((Y_OBS - np.mean(Y_OBS)) ** 2))
T_FORECAST_END = 23.0  # Q4 2025

# Consistent blue / orange / green palette with distinct line styles for accessibility
CURVE_SPECS = [
    (4.0,  "Fixed K = 4 M",  "#2563eb", "-"),                      # Blue, solid
    (10.0, "Fixed K = 10 M", "#ea580c", (0, (6.0, 2.5))),          # Orange, dashed
    (50.0, "Fixed K = 50 M", "#059669", (0, (4.5, 1.8, 1.3, 1.8))), # Green, dash-dot
]


def logistic_model(t, K, r, t0):
    return K * expit(r * (t - t0))


def run_fixed_saturation_fits():
    """Fit (r, t0) for each fixed K in {4, 10, 50} M using SciPy 1.18.1 and export CSV."""
    results = []
    r_init = 0.15

    for K_fixed, label, color, linestyle in CURVE_SPECS:
        t0_init = float(np.log(K_fixed / Y_OBS[0] - 1.0) / r_init)

        def residuals(params):
            r, t0 = params
            return Y_OBS - logistic_model(T_OBS, K_fixed, r, t0)

        res = least_squares(
            residuals,
            x0=np.array([r_init, t0_init], dtype=float),
            bounds=([0.0, -np.inf], [np.inf, np.inf]),
            method="trf",
            jac="2-point",
            loss="linear",
            x_scale=1.0,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=10000,
        )
        assert res.success, f"Optimization failed for K={K_fixed}: {res.message}"

        r_hat, t0_hat = float(res.x[0]), float(res.x[1])
        resid = Y_OBS - logistic_model(T_OBS, K_fixed, r_hat, t0_hat)
        ssr = float(np.sum(resid ** 2))
        rmse = float(np.sqrt(ssr / len(Y_OBS)))
        r2 = float(1.0 - ssr / SST)
        pred_2025_q4 = float(logistic_model(T_FORECAST_END, K_fixed, r_hat, t0_hat))

        assert r2 > 0.98, f"Expected R^2 > 0.98 for K={K_fixed}, got {r2}"

        results.append({
            "k_fixed": K_fixed,
            "label": label,
            "color": color,
            "linestyle": linestyle,
            "r_hat": r_hat,
            "t0_hat": t0_hat,
            "ssr": ssr,
            "rmse": rmse,
            "r2": r2,
            "prediction_2025_q4": pred_2025_q4,
            "nfev": int(res.nfev),
        })

    # Export reproducible CSV
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "k_fixed", "r_hat", "t0_hat", "ssr", "rmse", "r2", "prediction_2025_q4"
    ]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: f"{row[k]:.10f}" if k != "k_fixed" else f"{row[k]:.1f}" for k in fieldnames})

    print(f"[Verified SciPy {scipy.__version__}] Fixed-saturation logistic fits:")
    for row in results:
        print(
            f"  K={row['k_fixed']:4.0f} M | r_hat={row['r_hat']:.8f} | t0_hat={row['t0_hat']:.6f} "
            f"| SSR={row['ssr']:.9f} | RMSE={row['rmse']:.8f} | R2={row['r2']:.8f} "
            f"| Q4 2025={row['prediction_2025_q4']:.6f} M | nfev={row['nfev']}"
        )
    print(f"[OK] Saved {OUTPUT_CSV} ({len(results)} rows)")
    return results


def create_figure(output_path=None):
    if output_path is None:
        output_path = OUTPUT_PNG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = run_fixed_saturation_fits()

    matplotlib.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 1.25,
    })

    # Palette matching Figures 1, 2, and 3
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    OBS_SHADE = "#f1f5f9"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    GUIDE_GREY = "#64748b"
    GRID_COLOR = "#e2e8f0"

    BLUE_MAIN = "#2563eb"
    BLUE_BG = "#eff6ff"
    BLUE_BORDER = "#93c5fd"

    ORANGE_MAIN = "#ea580c"
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    # 15.6 x 9.75 in canvas (exact 1.6:1 aspect ratio, 4680 x 2925 px at 300 dpi)
    # Identical 15.6 in width to Figures 2 & 3 so every pt size matches identically at 680px Medium width.
    fig_w, fig_h = 15.6, 9.75
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    # Global Title & Subtitle (matching Figures 2 & 3 hierarchy)
    fig.text(
        0.50, 0.958,
        "Similar Fits, Different Predictions",
        fontsize=29.5, fontweight="bold", color=NAVY,
        ha="center", va="center",
    )
    fig.text(
        0.50, 0.903,
        "Logistic growth trajectories for three prescribed saturation levels",
        fontsize=23.2, style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )

    # Full-canvas background axes for rounded panel cards and headers
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    y_card = 0.102
    h_card = 0.760
    x1, w1 = 0.014, 0.478
    x2, w2 = 0.508, 0.478
    hbar_h = 0.124
    badge_y = y_card + h_card - hbar_h / 2.0

    panels_spec = [
        (
            x1, w1, "A", "Agreement with the Observations",
            "Comparable goodness of fit",
            BLUE_MAIN, BLUE_BG, BLUE_BORDER,
        ),
        (
            x2, w2, "B", "Divergence of the Forecasts",
            "Different forecasts beyond 2021",
            ORANGE_MAIN, ORANGE_BG, ORANGE_BORDER,
        ),
    ]

    for px, pw, letter, title, subtitle, acc_col, bg_tint, bdr_col in panels_spec:
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, y_card), pw, h_card,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
        ))
        ax_bg.add_patch(patches.FancyBboxPatch(
            (px, y_card + h_card - hbar_h), pw, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=bg_tint, edgecolor=bdr_col, linewidth=1.25, zorder=2,
        ))

        badge_x = px + 0.023
        title_y = badge_y + 0.025
        r_x = 0.0142
        r_y = r_x * (fig_w / fig_h)
        ax_bg.add_patch(patches.Ellipse(
            (badge_x, title_y), width=2.0 * r_x, height=2.0 * r_y,
            facecolor=acc_col, edgecolor="none", zorder=3,
        ))
        ax_bg.text(
            badge_x, title_y - 0.001, letter,
            fontsize=19.8, fontweight="bold", color=BG_WHITE,
            ha="center", va="center", zorder=4,
        )

        ax_bg.text(
            badge_x + 0.0265, title_y, title,
            fontsize=22.0, fontweight="bold", color=NAVY,
            ha="left", va="center", zorder=4,
        )
        ax_bg.text(
            px + 0.014, badge_y - 0.027, subtitle,
            fontsize=21.2, style="italic", color=SLATE,
            ha="left", va="center", zorder=4,
        )

    # Plot axes geometry inside both panel cards
    plot_y = y_card + 0.112
    plot_h = h_card - hbar_h - 0.152
    plot_left_pad = 0.112
    plot_right_pad = 0.020
    plot_w = w1 - plot_left_pad - plot_right_pad

    # =========================================================================
    # PANEL A: Agreement with the Observations (t in [0, 7])
    # =========================================================================
    ax1 = fig.add_axes([x1 + plot_left_pad, plot_y, plot_w, plot_h], zorder=2)
    ax1.set_facecolor(BG_WHITE)

    ax1.yaxis.grid(True, linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax1.set_axisbelow(True)

    # Subtle year separator & labels consistent with Figure 3 Panel A
    ax1.axvline(3.5, color="#cbd5e1", linestyle=":", linewidth=1.35, zorder=1)
    ax1.text(
        1.5, 2.66, "2020",
        fontsize=19.5, fontweight="bold", color=GUIDE_GREY,
        ha="center", va="center", zorder=2,
    )
    ax1.text(
        5.5, 2.66, "2021",
        fontsize=19.5, fontweight="bold", color=GUIDE_GREY,
        ha="center", va="center", zorder=2,
    )

    # Three fitted logistic curves over observation interval [0, 7]
    t_fit = np.linspace(0.0, 7.0, 300)
    for row in results:
        y_fit = logistic_model(t_fit, row["k_fixed"], row["r_hat"], row["t0_hat"])
        ax1.plot(
            t_fit, y_fit,
            color=row["color"], linestyle=row["linestyle"],
            linewidth=3.2, solid_capstyle="round", dash_capstyle="round",
            zorder=3,
        )

    # Eight observed subscriber counts plotted ABOVE the fitted curves
    ax1.scatter(
        T_OBS, Y_OBS,
        s=155, facecolor=DARK_SLATE, edgecolor=BG_WHITE, linewidth=2.2,
        zorder=5,
    )

    # Clean upper-left callout box with dedicated vertical gap before R^2 > 0.98
    box_a_top = TextArea(
        "All three fits",
        textprops=dict(fontsize=21.0, color=NAVY),
    )
    box_a_bot = TextArea(
        r"$\mathbf{R^2 > 0.98}$",
        textprops=dict(fontsize=21.4, color=NAVY),
    )
    box_a_packed = VPacker(children=[box_a_top, box_a_bot], align="left", pad=3, sep=13)
    ann_box_a = AnnotationBbox(
        box_a_packed,
        xy=(0.042, 0.848),
        xycoords=ax1.transAxes,
        box_alignment=(0.0, 1.0),
        frameon=True,
        pad=0.40,
        bboxprops=dict(
            boxstyle="round,pad=0.40,rounding_size=0.18",
            facecolor=BLUE_BG, edgecolor=BLUE_BORDER, linewidth=1.3, alpha=0.97,
        ),
        zorder=6,
    )
    ax1.add_artist(ann_box_a)

    ax1.set_xlim(-0.55, 7.55)
    ax1.set_ylim(0.75, 2.78)
    ax1.set_xticks(T_OBS)
    ax1.set_xticklabels(QUARTERS_SHORT, fontsize=19.0, color=DARK_SLATE)
    y_ticks_a = [1.0, 1.5, 2.0, 2.5]
    ax1.yaxis.set_major_locator(FixedLocator(y_ticks_a))
    ax1.yaxis.set_major_formatter(FixedFormatter([f"{v:.1f}" for v in y_ticks_a]))
    ax1.tick_params(axis="y", which="major", labelsize=19.5, labelcolor=DARK_SLATE)
    ax1.set_xlabel("Time", fontsize=22.0, fontweight="bold", color=SLATE, labelpad=10)
    ax1.set_ylabel("Paid subscribers (millions)", fontsize=22.0, fontweight="bold", color=SLATE, labelpad=10)

    # =========================================================================
    # PANEL B: Divergence of the Predictions (t in [0, 23])
    # =========================================================================
    plot_left_pad_b = 0.098
    plot_right_pad_b = 0.016
    plot_w_b = w2 - plot_left_pad_b - plot_right_pad_b

    ax2 = fig.add_axes([x2 + plot_left_pad_b, plot_y, plot_w_b, plot_h], zorder=2)
    ax2.set_facecolor(BG_WHITE)

    ax2.yaxis.grid(True, linestyle="--", linewidth=0.95, color=GRID_COLOR, zorder=1)
    ax2.set_axisbelow(True)

    # Shaded observation period + vertical dashed boundary at t = 7 (Q4 2021)
    ax2.axvspan(-1.2, 7.0, facecolor=OBS_SHADE, edgecolor="none", alpha=0.95, zorder=0)
    ax2.axvline(7.0, color=GUIDE_GREY, linestyle="--", linewidth=1.8, zorder=2)

    # Period labels at top of Panel B — identical font size for Observed period and Forecast period
    ax2.text(
        2.90, 13.10, "Observed\nperiod",
        fontsize=17.6, fontweight="bold", color=MUTED_SLATE,
        ha="center", va="top", linespacing=1.14, zorder=4,
    )
    ax2.text(
        15.0, 13.10, "Forecast period",
        fontsize=17.6, fontweight="bold", color=MUTED_SLATE,
        ha="center", va="top", zorder=4,
    )

    # Same three fitted logistic curves extended through Q4 2025 (t in [0, 23])
    t_forecast = np.linspace(0.0, T_FORECAST_END, 600)
    for row in results:
        y_fc = logistic_model(t_forecast, row["k_fixed"], row["r_hat"], row["t0_hat"])
        ax2.plot(
            t_forecast, y_fc,
            color=row["color"], linestyle=row["linestyle"],
            linewidth=3.2, solid_capstyle="round", dash_capstyle="round",
            zorder=3,
        )
        # Endpoint circular marker at Q4 2025 (t = 23)
        y_end = row["prediction_2025_q4"]
        ax2.scatter(
            [T_FORECAST_END], [y_end],
            s=145, facecolor=row["color"], edgecolor=BG_WHITE, linewidth=2.2,
            zorder=6,
        )
        # Compact two-line forecast annotation right beside the Q4 2025 marker
        # (frees horizontal width so 2020-2025 ticks and Observed/Forecast labels stay large)
        ax2.text(
            T_FORECAST_END + 0.65, y_end,
            f"{y_end:.1f}\nmillion",
            fontsize=18.4, fontweight="bold", color=row["color"],
            ha="left", va="center", linespacing=0.98, zorder=6,
        )

    # Eight observed subscriber counts (slightly smaller markers than Panel A)
    ax2.scatter(
        T_OBS, Y_OBS,
        s=66, facecolor=DARK_SLATE, edgecolor=BG_WHITE, linewidth=1.35,
        zorder=5,
    )

    ax2.set_xlim(-1.2, 28.6)
    ax2.set_ylim(0.0, 13.6)
    x_ticks_b = [3, 7, 11, 15, 19, 23]
    x_labels_b = ["2020", "2021", "2022", "2023", "2024", "2025"]
    ax2.set_xticks(x_ticks_b)
    ax2.set_xticklabels(x_labels_b, fontsize=18.6, color=DARK_SLATE)
    y_ticks_b = [0, 2, 4, 6, 8, 10, 12]
    ax2.yaxis.set_major_locator(FixedLocator(y_ticks_b))
    ax2.yaxis.set_major_formatter(FixedFormatter([str(v) for v in y_ticks_b]))
    ax2.tick_params(axis="y", which="major", labelsize=19.5, labelcolor=DARK_SLATE)
    ax2.set_xlabel("Time (year-end)", fontsize=22.0, fontweight="bold", color=SLATE, labelpad=10)
    ax2.set_ylabel("Paid subscribers (millions)", fontsize=22.0, fontweight="bold", color=SLATE, labelpad=10)

    # Shared clean spine & tick styling
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94a3b8")
        ax.spines["bottom"].set_color("#94a3b8")
        ax.tick_params(axis="both", which="major", length=6, width=1.25, color="#94a3b8", pad=6)

    # Shared horizontal legend centered below both panels
    legend_handles = [
        Line2D(
            [0], [0], color="none", marker="o", markersize=11.0,
            markerfacecolor=DARK_SLATE, markeredgecolor=BG_WHITE, markeredgewidth=1.8,
            label="Observations",
        ),
    ]
    for row in results:
        legend_handles.append(
            Line2D(
                [0], [0], color=row["color"], linestyle=row["linestyle"],
                linewidth=3.6, solid_capstyle="round", dash_capstyle="round",
                label=row["label"],
            )
        )

    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.016),
        ncol=4,
        frameon=True,
        facecolor=CARD_BG,
        edgecolor=CARD_BORDER,
        framealpha=0.98,
        fontsize=20.0,
        columnspacing=1.9,
        handlelength=2.4,
        handletextpad=0.55,
        borderpad=0.52,
    )
    for text in leg.get_texts():
        text.set_color(NAVY)
        text.set_fontweight("bold")

    fig.savefig(output_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


if __name__ == "__main__":
    create_figure()
