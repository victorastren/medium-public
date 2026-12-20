#!/usr/bin/env python3
"""Generate Figure P3: Analytical and Empirical Current Velocity Profiles at Pyrimont.

Produces the landscape PNG (2400 x 1632 px, 300 dpi) comparing the
four analytical longitudinal velocity profiles from Section 3 (Eq. 13: uniform,
parabolic, generalized symmetric, and asymmetric) against near-surface ADCP
measurements (0.25-0.75 m depth, Session S1, Q_ref = 220.7 m^3/s) at sections:
  A — Section PY13 (L = 75.2 m, U = 1.107 m/s, beta = 0.738)
  B — Section PY17 (L = 82.2 m, U = 1.068 m/s, beta = 0.712)

Includes E1 linear near-bank extrapolation to zero velocity at both banks, light gray
extrapolated-zone shading, asymmetric peak-position markers (Y_max = 0.743 vs 0.573),
compact lower-center parameter & RMSE insets computed strictly over observation-supported
bins, and a shared bottom legend.

Reuses the exact typography, font-size hierarchy (18.2 / 15.6 / 14.8 / 14.5 / 13.2 /
13.0), rounded card language, circular badges, and velocity-profile color palette of
Figures 6-12 (FIG_W = 8.0 in, LOG_W = 10.0, FS = 0.80).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib import patheffects as pe
import numpy as np
import pandas as pd
from scipy.special import beta as beta_fn

# Paths & Phase 2 experimental datasets
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "rhone_pyrimont_analytical_empirical_profiles.png"

MEAN_PROFILES_CSV = BASE_DIR / "outputs" / "phase2" / "profiles" / "mean_velocity_profiles.csv"
RECON_PROFILES_CSV = BASE_DIR / "outputs" / "phase2" / "reconstruction" / "reconstructed_profiles.csv"
FITS_CSV = BASE_DIR / "outputs" / "phase2" / "comparisons" / "analytical_profile_fits.csv"

SESSION_ID = "S1"
REPRESENTATION = "upper_025_075"
BIN_WIDTH_M = 1.0
BOAT_SPEED_REF = 1.5  # m/s

# Canvas & Figures 6-12 exact scaling parity (8.0 x 5.44 in @ 300 dpi = 2400 x 1632 px; LOG_W = 10.0 -> FS = 0.80)
FIG_W = 8.0
LOG_W = 10.0
LOG_H = 6.80
FS = FIG_W / LOG_W  # 0.80
FIG_H = LOG_H * FS  # 5.44 in


def fs(pt: float) -> float:
    """Scale Figures 6-12 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 6-12 linewidth to physical canvas."""
    return width * FS


# Unified Figures 6-12 palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#343A40"
EXTRAP_SHADE = "#CBD5E1"

# Persistent velocity-profile colors from Figures 6-11
COLOR_UNIFORM = "#64748B"     # Slate gray, dotted
COLOR_PARABOLIC = "#438DCB"   # Blue, dashed
COLOR_GEN_SYM = "#22978B"     # Teal, dash-dot
COLOR_ASYMMETRIC = "#9060B4"  # Purple, solid

CARD_HALO = [pe.withStroke(linewidth=lw(3.0), foreground=CARD_BG)]


def eval_beta_profile(y_norm: np.ndarray, u_mean: float, a: float, b: float) -> np.ndarray:
    """Evaluate Eq. (13): u_x(Y) = U * Y^a * (1 - Y)^b / B(a + 1, b + 1)."""
    if a == 0.0 and b == 0.0:
        return np.full_like(y_norm, u_mean, dtype=float)
    norm = float(beta_fn(a + 1.0, b + 1.0))
    return u_mean * (y_norm**a) * ((1.0 - y_norm) ** b) / norm


def load_and_validate_section(section_id: str) -> dict:
    """Load and validate Session S1 measurements, E1 extrapolation, and all 4 analytical fits."""
    df_m = pd.read_csv(MEAN_PROFILES_CSV)
    df_r = pd.read_csv(RECON_PROFILES_CSV)
    df_f = pd.read_csv(FITS_CSV)

    obs = df_m[
        (df_m["section_id"] == section_id)
        & (df_m["session_id"] == SESSION_ID)
        & (df_m["representation"] == REPRESENTATION)
        & np.isclose(df_m["bin_width_m"], BIN_WIDTH_M)
        & (df_m["well_supported"] == True)  # noqa: E712
    ].sort_values("Y_normalized").reset_index(drop=True)

    rec = df_r[
        (df_r["section_id"] == section_id)
        & (df_r["session_id"] == SESSION_ID)
        & (df_r["scenario_id"] == "E1_linear_bank_zero")
    ].sort_values("Y_river_normalized").reset_index(drop=True)

    fits = df_f[
        (df_f["section_id"] == section_id)
        & (df_f["session_id"] == SESSION_ID)
        & (df_f["comparison_mode"] == "shape_only_matched_U")
        & (df_f["weighting"] == "equal_bin_weights")
    ].copy()

    # Validate session, depth interval, width, bank zeros, and support counts
    assert len(obs) == (68 if section_id == "PY13" else 78), f"Unexpected bin count for {section_id}: {len(obs)}"
    width_m = float(obs["wetted_width_m"].iloc[0])
    expected_w = 75.1717 if section_id == "PY13" else 82.1876
    assert abs(width_m - expected_w) < 1e-3, f"Width mismatch for {section_id}: {width_m}"

    y_obs = obs["Y_normalized"].to_numpy(dtype=float)
    u_obs = obs["u_x_mean_m_s"].to_numpy(dtype=float)
    # Check normalized coordinate matches actual reconstructed width
    assert np.allclose(obs["y_center_m"].to_numpy(dtype=float) / width_m, y_obs, atol=1e-6)

    y_rec = rec["Y_river_normalized"].to_numpy(dtype=float)
    u_rec = rec["u_x_m_s"].to_numpy(dtype=float)
    assert abs(float(y_rec[0]) - 0.0) < 1e-12 and abs(float(y_rec[-1]) - 1.0) < 1e-12
    assert abs(float(u_rec[0])) < 1e-12 and abs(float(u_rec[-1])) < 1e-12, "Extrapolation must hit 0 at both banks"

    # Extract and validate all 4 models
    model_order = [
        ("M1_uniform", "Uniform"),
        ("M2_parabolic", "Parabolic"),
        ("M3_generalized", "Gen. sym."),
        ("M3b_asymmetric_beta", "Asymmetric"),
    ]
    models: dict[str, dict] = {}
    y_fine = np.linspace(0.0, 1.0, 1001)
    u_mean_ref = float(fits["reference_empirical_U_m_s"].iloc[0])

    for mid, short_lbl in model_order:
        row = fits[fits["model_id"] == mid].iloc[0]
        u_ref = float(row["reference_empirical_U_m_s"])
        u_mod_mean = float(row["model_mean_U_m_s"])
        assert abs(u_ref - u_mean_ref) < 1e-12
        assert abs(u_mod_mean - u_ref) < 1e-12, f"Mean U mismatch for {section_id} {mid}"

        if mid == "M1_uniform":
            a, b = 0.0, 0.0
        elif mid == "M2_parabolic":
            a, b = 1.0, 1.0
        elif mid == "M3_generalized":
            a = b = float(row["exponent_p"])
        else:
            a = float(row["exponent_a"])
            b = float(row["exponent_b"])

        # Independent RMSE strictly over observation-supported bins
        u_pred_obs = eval_beta_profile(y_obs, u_ref, a, b)
        rmse_calc = float(np.sqrt(np.mean((u_pred_obs - u_obs) ** 2)))
        rmse_csv = float(row["rmse_m_s"])
        assert abs(rmse_calc - rmse_csv) < 1e-12, f"RMSE mismatch for {section_id} {mid}: {rmse_calc} vs {rmse_csv}"

        # Analytical curve across full [0, 1] and verify mean velocity via quadrature
        u_fine = eval_beta_profile(y_fine, u_ref, a, b)
        u_quad = float(np.trapezoid(u_fine, y_fine))
        assert abs(u_quad - u_ref) < 5e-4, f"Analytical mean check failed for {section_id} {mid}: {u_quad} vs {u_ref}"

        y_max = a / (a + b) if (a + b) > 0.0 else 0.5
        if mid == "M3b_asymmetric_beta":
            exp_ymax = 0.743 if section_id == "PY13" else 0.573
            assert abs(round(y_max, 3) - exp_ymax) < 1e-9, f"Y_max mismatch for {section_id}: {y_max:.4f}"

        models[mid] = {
            "short_label": short_lbl,
            "a": a,
            "b": b,
            "U": u_ref,
            "rmse": rmse_calc,
            "y_max": y_max,
            "u_fine": u_fine,
        }

    beta_val = u_mean_ref / BOAT_SPEED_REF
    print(
        f"[VALIDATED] {section_id} (S1) | L={width_m:.2f} m | U={u_mean_ref:.3f} m/s (beta={beta_val:.4f}) | "
        f"Y_supp=[{y_obs[0]:.5f}, {y_obs[-1]:.5f}] | RMSEs="
        + ", ".join(f"{models[m]['short_label']}:{models[m]['rmse']:.3f}" for m, _ in model_order)
    )

    return {
        "section_id": section_id,
        "L": width_m,
        "U": u_mean_ref,
        "beta": beta_val,
        "y_obs": y_obs,
        "u_obs": u_obs,
        "y_first": float(y_obs[0]),
        "y_last": float(y_obs[-1]),
        "y_rec": y_rec,
        "u_rec": u_rec,
        "y_fine": y_fine,
        "models": models,
    }


def draw_panel_card(
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    badge_r: float,
    letter: str,
    title: str,
    subtitle: str,
    accent: str,
    tint: str,
    border: str,
) -> tuple[plt.Text, plt.Text]:
    """Draw rounded panel card + tinted header strip + circular letter badge."""
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py),
            pw,
            ph,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.15),
            zorder=1,
        )
    )
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py + ph - hbar_h),
            pw,
            hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=tint,
            edgecolor=border,
            linewidth=lw(1.05),
            zorder=2,
        )
    )

    title_y = py + ph - 0.245
    sub_y = py + ph - 0.545
    badge_cx = px + 0.205
    ax_bg.add_patch(
        patches.Circle((badge_cx, title_y), badge_r, facecolor=accent, edgecolor="none", zorder=3)
    )
    ax_bg.text(
        badge_cx,
        title_y - 0.005,
        letter,
        fontsize=fs(12.8),
        fontweight="bold",
        color=BG_WHITE,
        ha="center",
        va="center",
        zorder=4,
    )
    t_title = ax_bg.text(
        badge_cx + badge_r + 0.08,
        title_y,
        title,
        fontsize=fs(14.8),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )
    t_sub = ax_bg.text(
        px + 0.11,
        sub_y,
        subtitle,
        fontsize=fs(14.5),
        style="italic",
        color=SLATE,
        ha="left",
        va="center",
        zorder=4,
    )
    return t_title, t_sub


def style_axes(ax: plt.Axes) -> None:
    """Apply clean Figures 6-12 scientific axes frame and grid."""
    ax.set_facecolor(CARD_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(lw(1.15))
    ax.spines["bottom"].set_linewidth(lw(1.15))
    ax.tick_params(
        axis="both",
        colors=SLATE,
        labelsize=fs(13.0),
        length=4.0 * FS,
        width=lw(1.05),
        pad=4.0 * FS,
    )
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=lw(0.95), zorder=0)
    ax.set_axisbelow(True)


def draw_rmse_inset(ax: plt.Axes, sec: dict) -> list[tuple[str, plt.Text]]:
    """Draw a clean, high-legibility parameter + RMSE summary table in the open lower-center area."""
    m = sec["models"]
    # Strictly inside curve-free region: Y in [0.125, 0.875], u_x in [0.040, 0.785]
    bx0, by0, bw, bh = 0.125, 0.040, 0.750, 0.745
    ax.add_patch(
        patches.FancyBboxPatch(
            (bx0, by0),
            bw,
            bh,
            boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.05),
            alpha=1.0,
            zorder=7.0,
        )
    )

    col_model = bx0 + 0.022
    col_param = bx0 + 0.318
    col_rmse = bx0 + bw - 0.022

    texts: list[tuple[str, plt.Text]] = []
    hdr_y = by0 + bh - 0.102
    texts.append(("H_m", ax.text(col_model, hdr_y, "Model", fontsize=fs(11.2), fontweight="bold", color=MUTED_SLATE, ha="left", va="center", zorder=7.5)))
    texts.append(("H_p", ax.text(col_param, hdr_y, "Shape", fontsize=fs(11.2), fontweight="bold", color=MUTED_SLATE, ha="left", va="center", zorder=7.5)))
    texts.append(("H_r", ax.text(col_rmse, hdr_y, "RMSE\n(m/s)", fontsize=fs(10.6), fontweight="bold", color=MUTED_SLATE, ha="right", va="center", linespacing=1.02, zorder=7.5)))

    # Subtle header divider
    sep_y = hdr_y - 0.088
    ax.plot([bx0 + 0.020, bx0 + bw - 0.020], [sep_y, sep_y], color=GRID_COLOR, linewidth=lw(0.95), zorder=7.4)

    rows = [
        ("Uniform", "—", f"{m['M1_uniform']['rmse']:.3f}", COLOR_UNIFORM, False, sep_y - 0.085),
        ("Parabolic", "—", f"{m['M2_parabolic']['rmse']:.3f}", COLOR_PARABOLIC, False, sep_y - 0.195),
        ("Gen. sym.", f"p = {m['M3_generalized']['a']:.3f}", f"{m['M3_generalized']['rmse']:.3f}", COLOR_GEN_SYM, False, sep_y - 0.305),
        (
            "Asymmetric",
            f"a = {m['M3b_asymmetric_beta']['a']:.3f}\nb = {m['M3b_asymmetric_beta']['b']:.3f}",
            f"{m['M3b_asymmetric_beta']['rmse']:.3f}",
            COLOR_ASYMMETRIC,
            True,
            sep_y - 0.450,
        ),
    ]

    for name, param_str, rmse_str, col, is_best, ry in rows:
        wt = "bold" if is_best else "normal"
        txt_col = COLOR_ASYMMETRIC if is_best else NAVY
        texts.append((f"{name}_m", ax.text(col_model, ry, name, fontsize=fs(11.2), fontweight="bold" if is_best else "normal", color=col if is_best else SLATE, ha="left", va="center", zorder=7.5)))
        texts.append((f"{name}_p", ax.text(col_param, ry, param_str, fontsize=fs(10.8), fontweight=wt, color=SLATE, ha="left", va="center", linespacing=1.12, zorder=7.5)))
        texts.append((f"{name}_r", ax.text(col_rmse, ry, rmse_str, fontsize=fs(11.4), fontweight="bold" if is_best else "normal", color=txt_col, ha="right", va="center", zorder=7.5)))
    return texts


def plot_section_panel(ax: plt.Axes, sec: dict) -> list[tuple[str, plt.Text]]:
    """Plot empirical profile, near-bank extrapolation, and all 4 analytical models."""
    style_axes(ax)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.8)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8])

    # Very light gray vertical shading for extrapolated near-bank regions
    y_first, y_last = sec["y_first"], sec["y_last"]
    ax.axvspan(0.0, y_first, facecolor=EXTRAP_SHADE, alpha=0.28, zorder=0.8)
    ax.axvspan(y_last, 1.0, facecolor=EXTRAP_SHADE, alpha=0.28, zorder=0.8)

    # Near-bank linear extrapolation (dashed navy to 0 at both banks, no bank markers)
    y_rec, u_rec = sec["y_rec"], sec["u_rec"]
    left_ext = y_rec <= y_first + 1e-9
    right_ext = y_rec >= y_last - 1e-9
    ax.plot(y_rec[left_ext], u_rec[left_ext], color=NAVY, linestyle=(0, (3.5, 2.5)), linewidth=lw(1.8), zorder=3.4)
    ax.plot(y_rec[right_ext], u_rec[right_ext], color=NAVY, linestyle=(0, (3.5, 2.5)), linewidth=lw(1.8), zorder=3.4)

    # Observation-supported empirical profile (solid navy line + small circular markers)
    ax.plot(sec["y_obs"], sec["u_obs"], color=NAVY, linewidth=lw(1.9), zorder=3.6)
    ax.scatter(
        sec["y_obs"],
        sec["u_obs"],
        s=15.0 * (FS**1.4),
        color=NAVY,
        edgecolor=BG_WHITE,
        linewidth=lw(0.45),
        zorder=4.2,
    )

    # Four analytical velocity profiles across full [0, 1]
    yf = sec["y_fine"]
    m = sec["models"]
    ax.plot(yf, m["M1_uniform"]["u_fine"], color=COLOR_UNIFORM, linestyle=(0, (1.5, 2.2)), linewidth=lw(2.0), zorder=4.5)
    ax.plot(yf, m["M2_parabolic"]["u_fine"], color=COLOR_PARABOLIC, linestyle=(0, (5.5, 3.0)), linewidth=lw(2.1), zorder=4.6)
    ax.plot(yf, m["M3_generalized"]["u_fine"], color=COLOR_GEN_SYM, linestyle=(0, (6.0, 2.2, 1.4, 2.2)), linewidth=lw(2.2), zorder=4.8)
    ax.plot(yf, m["M3b_asymmetric_beta"]["u_fine"], color=COLOR_ASYMMETRIC, linestyle="-", linewidth=lw(2.6), zorder=5.2)

    # Mark fitted asymmetric velocity maximum Y_max to highlight spatial asymmetry
    asym = m["M3b_asymmetric_beta"]
    ymax = asym["y_max"]
    umax = float(eval_beta_profile(np.array([ymax]), asym["U"], asym["a"], asym["b"])[0])
    ax.scatter([ymax], [umax], s=42.0 * (FS**1.4), color=COLOR_ASYMMETRIC, edgecolor=BG_WHITE, linewidth=lw(1.0), zorder=6.0)
    lbl_x = 0.805 if sec["section_id"] == "PY13" else 0.790
    lbl_y = 1.605 if sec["section_id"] == "PY13" else 1.575
    t_ym = ax.annotate(
        f"$\\mathbf{{Y}}_{{\\mathbf{{max}}}}$ = {ymax:.3f}",
        xy=(ymax, umax + 0.03),
        xytext=(lbl_x, lbl_y),
        fontsize=fs(12.8),
        fontweight="bold",
        color=COLOR_ASYMMETRIC,
        ha="center",
        va="bottom",
        path_effects=CARD_HALO,
        arrowprops=dict(arrowstyle="->", color=COLOR_ASYMMETRIC, lw=lw(1.3), shrinkA=1.0, shrinkB=2.0),
        zorder=6.5,
    )

    # Compact RMSE & parameters inset in lower center
    inset_texts = draw_rmse_inset(ax, sec)

    xl = ax.set_xlabel(r"Normalized transverse coordinate $Y = y/L$", fontsize=fs(12.4), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    yl = ax.set_ylabel(r"Longitudinal velocity $u_x$ (m/s)", fontsize=fs(12.8), fontweight="bold", color=NAVY, labelpad=4.5 * FS)
    return inset_texts + [("ymax", t_ym), ("xlabel", xl), ("ylabel", yl)]


def create_figure(png_path: Path = OUTPUT_PNG, dpi: int = 300) -> None:
    """Compose and render Figure P3 (PNG only)."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )

    py13 = load_and_validate_section("PY13")
    py17 = load_and_validate_section("PY17")

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list[tuple[str, plt.Text, float, float, float, float]] = []

    # 1. Global Header (exact Figures 6-12 hierarchy)
    t_main = ax_bg.text(
        5.0,
        6.56,
        "Analytical and Empirical Current Velocity Profiles",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_sub = ax_bg.text(
        5.0,
        6.22,
        "Comparison at PY13 and PY17 for a river discharge of approximately 221 m³/s",
        fontsize=fs(15.6),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05, 5.98, LOG_H))
    checked_texts.append(("Main subtitle", t_sub, 0.05, LOG_W - 0.05, 5.98, LOG_H))

    # 2. Side-by-side Panel Cards A & B + Shared Bottom Legend Card
    margin_x = 0.14
    gap_x = 0.14
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.79
    cx_l = margin_x                      # 0.14
    cx_r = margin_x + card_w + gap_x     # 5.07

    hbar_h = 0.74
    badge_r = 0.132

    leg_y, leg_h = 0.10, 0.96    # 0.10 .. 1.06
    card_y, card_h = 1.18, 4.80  # 1.18 .. 5.98

    ta_t, ta_s = draw_panel_card(
        ax_bg, cx_l, card_y, card_w, card_h, hbar_h, badge_r,
        "A", "Section PY13", f"L = {py13['L']:.1f} m, U = {py13['U']:.3f} m/s",
        COLOR_PARABOLIC, "#EDF5FC", "#A8CEEE",
    )
    tb_t, tb_s = draw_panel_card(
        ax_bg, cx_r, card_y, card_w, card_h, hbar_h, badge_r,
        "B", "Section PY17", f"L = {py17['L']:.1f} m, U = {py17['U']:.3f} m/s",
        COLOR_GEN_SYM, "#EDF7F6", "#A3D9D3",
    )
    checked_texts.append(("A title", ta_t, cx_l, cx_l + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("A sub", ta_s, cx_l, cx_l + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B title", tb_t, cx_r, cx_r + card_w, card_y + card_h - hbar_h, card_y + card_h))
    checked_texts.append(("B sub", tb_s, cx_r, cx_r + card_w, card_y + card_h - hbar_h, card_y + card_h))

    # Plot Panels A & B (taller axes so y-label fits comfortably inside)
    ax_w = 3.74
    ax_h = 3.24
    ax_y = card_y + 0.62  # 1.80 .. 5.04 (0.20 below header strip at 5.24)

    ax_a = fig.add_axes([(cx_l + 0.88) / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H], zorder=3)
    for t_name, t_obj in plot_section_panel(ax_a, py13):
        checked_texts.append((f"A_{t_name}", t_obj, cx_l + 0.04, cx_l + card_w - 0.04, card_y + 0.04, card_y + card_h - hbar_h))

    ax_b = fig.add_axes([(cx_r + 0.88) / LOG_W, ax_y / LOG_H, ax_w / LOG_W, ax_h / LOG_H], zorder=3)
    for t_name, t_obj in plot_section_panel(ax_b, py17):
        checked_texts.append((f"B_{t_name}", t_obj, cx_r + 0.04, cx_r + card_w - 0.04, card_y + 0.04, card_y + card_h - hbar_h))

    # 3. Shared Bottom Legend Card (2 rows x 3 balanced columns)
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, leg_y),
            LOG_W - 2.0 * margin_x,
            leg_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=BG_WHITE,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.10),
            zorder=2,
        )
    )

    col_xs = [margin_x + 0.24, margin_x + 3.68, margin_x + 6.92]
    row_ys = [leg_y + 0.67, leg_y + 0.28]
    line_w = 0.42

    # Row 1, Col 1: ADCP measurements / empirical profile
    x0, y0 = col_xs[0], row_ys[0]
    ax_bg.plot([x0, x0 + line_w], [y0, y0], color=NAVY, linewidth=lw(2.0), zorder=4)
    ax_bg.scatter([x0 + 0.5 * line_w], [y0], s=26.0 * (FS**1.4), color=NAVY, edgecolor=BG_WHITE, linewidth=lw(0.6), zorder=4.5)
    t_l1 = ax_bg.text(x0 + line_w + 0.11, y0, "ADCP empirical profile", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    # Row 1, Col 2: Near-bank extrapolation
    x0, y0 = col_xs[1], row_ys[0]
    ax_bg.add_patch(patches.Rectangle((x0, y0 - 0.08), line_w, 0.16, facecolor=EXTRAP_SHADE, alpha=0.45, edgecolor="none", zorder=3.5))
    ax_bg.plot([x0, x0 + line_w], [y0, y0], color=NAVY, linestyle=(0, (3.5, 2.5)), linewidth=lw(1.9), zorder=4)
    t_l2 = ax_bg.text(x0 + line_w + 0.11, y0, "Near-bank extrapolation", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    # Row 1, Col 3: Uniform profile
    x0, y0 = col_xs[2], row_ys[0]
    ax_bg.plot([x0, x0 + line_w], [y0, y0], color=COLOR_UNIFORM, linestyle=(0, (1.5, 2.2)), linewidth=lw(2.2), zorder=4)
    t_l3 = ax_bg.text(x0 + line_w + 0.11, y0, "Uniform profile", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    # Row 2, Col 1: Parabolic profile
    x0, y0 = col_xs[0], row_ys[1]
    ax_bg.plot([x0, x0 + line_w], [y0, y0], color=COLOR_PARABOLIC, linestyle=(0, (5.5, 3.0)), linewidth=lw(2.2), zorder=4)
    t_l4 = ax_bg.text(x0 + line_w + 0.11, y0, "Parabolic profile", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    # Row 2, Col 2: Generalized symmetric profile
    x0, y0 = col_xs[1], row_ys[1]
    ax_bg.plot([x0, x0 + line_w], [y0, y0], color=COLOR_GEN_SYM, linestyle=(0, (6.0, 2.2, 1.4, 2.2)), linewidth=lw(2.3), zorder=4)
    t_l5 = ax_bg.text(x0 + line_w + 0.11, y0, "Generalized symmetric", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    # Row 2, Col 3: Asymmetric profile
    x0, y0 = col_xs[2], row_ys[1]
    ax_bg.plot([x0, x0 + line_w], [y0, y0], color=COLOR_ASYMMETRIC, linestyle="-", linewidth=lw(2.7), zorder=4)
    t_l6 = ax_bg.text(x0 + line_w + 0.11, y0, "Asymmetric profile", fontsize=fs(12.2), fontweight="bold", color=NAVY, ha="left", va="center", zorder=4)

    for nm, tobj in [
        ("Leg 1", t_l1),
        ("Leg 2", t_l2),
        ("Leg 3", t_l3),
        ("Leg 4", t_l4),
        ("Leg 5", t_l5),
        ("Leg 6", t_l6),
    ]:
        checked_texts.append((nm, tobj, margin_x, LOG_W - margin_x, leg_y, leg_y + leg_h))

    # 4. Automated Bounding-Box & Overlap Audit
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax_bg.transData.inverted()

    overlaps = 0
    out_of_bounds = 0
    boxes: list[tuple[str, float, float, float, float]] = []
    for name, txt_obj, xmin, xmax, ymin, ymax in checked_texts:
        bb = txt_obj.get_window_extent(renderer=renderer)
        (x0_b, y0_b), (x1_b, y1_b) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        boxes.append((name, x0_b, y0_b, x1_b, y1_b))
        if x0_b < xmin - 0.02 or x1_b > xmax + 0.02 or y0_b < ymin - 0.02 or y1_b > ymax + 0.02:
            print(f"[BOUNDS WARN] {name}: ({x0_b:.2f},{y0_b:.2f})-({x1_b:.2f},{y1_b:.2f}) vs [{xmin:.2f},{xmax:.2f}]x[{ymin:.2f},{ymax:.2f}]")
            out_of_bounds += 1

    for i in range(len(boxes)):
        n1, a0, b0, a1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            n2, c0, d0, c1, d1 = boxes[j]
            if a0 < c1 - 0.01 and a1 > c0 + 0.01 and b0 < d1 - 0.01 and b1 > d0 + 0.01:
                print(f"[OVERLAP WARN] {n1} overlaps {n2}")
                overlaps += 1

    print(f"[AUDIT] Checked {len(boxes)} layout text elements: {overlaps} overlaps, {out_of_bounds} out-of-bounds.")

    # 5. Export PNG only
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[SAVED] {png_path} ({round(FIG_W * dpi)}x{round(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
