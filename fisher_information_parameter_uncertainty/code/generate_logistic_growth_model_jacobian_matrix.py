#!/usr/bin/env python3
"""
generate_logistic_growth_model_jacobian_matrix.py

Generates Figure 7 ("Scaled Jacobian Matrix of the Logistic Growth Model") for
Section 2.4 ("Application to the logistic growth model") of the article:
"Fisher information and parameter uncertainty in nonlinear models"

Typography scale aligned directly with Figures 3, 6, and 8 on the
15.6 x 8.775 in (16:9, 300 dpi) canvas (every text element in [18.4, 29.5] pt):
  1. Figure Title:         29.5 pt bold NAVY (#0f172a)
  2. Figure Subtitle:      24.0 pt italic MUTED_SLATE (#475569)
  3. Area Header Title:    21.6 pt bold NAVY (#0f172a)
     Area Header Subtitle: 20.2 pt italic SLATE (#334155)
  4. Section / Axis / Key Math Headings:
     - Parameter headers K, r, t_0 & focal value -0.9987: 24.0 pt bold
     - Matrix notation J_tilde(theta_*) =:                22.2 pt bold NAVY
     - Right sub-card headings:                           20.6 pt bold NAVY
     - Row-axis header "Time (quarters)":                 19.4 pt bold SLATE
  5. Matrix Entries & Primary Card Copy / Ticks:
     - Matrix elements:                                   19.2 pt bold colored
     - Sub-card descriptions & cosine similarity label:   19.0 pt regular DARK_SLATE / SLATE
     - Degeneracy body & left explanation below matrix:   18.8 pt regular DARK_SLATE
     - Row observation times (t = 0 .. t = 7):            18.4 pt regular DARK_SLATE
  6. Figure Footer Note:                                  18.5 pt italic MUTED_SLATE (#475569)

Output:
  - images/logistic_growth_model_jacobian_matrix.png (16:9, 300 dpi)
"""

from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PNG = PROJECT_DIR / "images" / "logistic_growth_model_jacobian_matrix.png"

T_OBS = np.arange(8, dtype=float)
Y_OBS = np.array([1.1, 1.3, 1.5, 1.6, 1.8, 1.9, 2.2, 2.5], dtype=float)
T_SPAN = float(T_OBS[-1] - T_OBS[0])  # 7.0 quarters
REFERENCE_K = 10.0  # Reference saturation level (million subscribers)


def logistic_model(t, K, r, t0):
    return K * expit(r * (t - t0))


def analytical_jacobian(t, K, r, t0):
    """Exact 8x3 analytical Jacobian J_ij = dN(t_i; theta) / d theta_j."""
    z = r * (t - t0)
    s = expit(z)
    one_minus_s = expit(-z)
    N = K * s
    dN_dK = s
    dN_dr = (t - t0) * N * one_minus_s
    dN_dt0 = -r * N * one_minus_s
    return np.column_stack([dN_dK, dN_dr, dN_dt0])


def compute_reference_scaled_jacobian():
    """Fit (r, t0) at K_* = 10 M and compute exact scaled Jacobian & diagnostics."""
    t0_init = float(np.log(REFERENCE_K / Y_OBS[0] - 1.0) / 0.15)
    res_k = least_squares(
        lambda p: Y_OBS - logistic_model(T_OBS, REFERENCE_K, p[0], p[1]),
        x0=np.array([0.15, t0_init], dtype=float),
        bounds=([0.0, -np.inf], [np.inf, np.inf]),
        method="trf",
        jac="2-point",
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
        max_nfev=10000,
    )
    assert res_k.success, "Reference K=10M nonlinear least-squares fit failed"
    r_star, t0_star = float(res_k.x[0]), float(res_k.x[1])

    J = analytical_jacobian(T_OBS, REFERENCE_K, r_star, t0_star)

    # Central finite-difference verification
    eps = 1e-7
    params = np.array([REFERENCE_K, r_star, t0_star], dtype=float)
    J_fd = np.zeros_like(J)
    for j in range(3):
        h = eps * max(1.0, abs(params[j]))
        p_p, p_m = params.copy(), params.copy()
        p_p[j] += h
        p_m[j] -= h
        J_fd[:, j] = (logistic_model(T_OBS, *p_p) - logistic_model(T_OBS, *p_m)) / (2.0 * h)
    rel_err = float(np.max(np.abs(J - J_fd)) / np.max(np.abs(J)))
    assert rel_err < 1e-8, f"Analytical vs finite-difference Jacobian mismatch: {rel_err}"

    D = np.diag([REFERENCE_K, r_star, T_SPAN])
    J_tilde = J @ D

    j_K = J_tilde[:, 0]
    j_t0 = J_tilde[:, 2]
    cos_K_t0 = float(np.dot(j_K, j_t0) / (np.linalg.norm(j_K) * np.linalg.norm(j_t0)))

    print(
        f"[Verified K_* = {REFERENCE_K:.1f} M] r_* = {r_star:.8f}, t0_* = {t0_star:.6f}, "
        f"cos(j_K, j_t0) = {cos_K_t0:.6f} (FD rel err = {rel_err:.2e})"
    )
    return J_tilde, cos_K_t0, (REFERENCE_K, r_star, t0_star)


def format_entry(val):
    """Format matrix element to three decimal places using a true Unicode minus sign."""
    rounded = round(float(val), 3)
    if abs(rounded) < 0.0005:
        return "0.000"
    if rounded < 0:
        return f"\u2212{abs(rounded):.3f}"
    return f"{rounded:.3f}"


def create_figure(output_path=None):
    if output_path is None:
        output_path = OUTPUT_PNG
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    J_tilde, cos_K_t0, _ = compute_reference_scaled_jacobian()

    matplotlib.rcParams.update({
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    })

    # Article-wide color palette (matching Figures 1-8)
    BG_WHITE = "#ffffff"
    CARD_BG = "#f8fafc"
    CARD_BORDER = "#cbd5e1"
    HEADER_BG = "#f1f5f9"
    NAVY = "#0f172a"
    DARK_SLATE = "#1e293b"
    SLATE = "#334155"
    MUTED_SLATE = "#475569"
    ROW_DIVIDER = "#e2e8f0"

    # Parameter colors (identical to Figure 8: Fisher information)
    COL_K = "#2563eb"       # Blue: Saturation level K
    COL_K_TEXT = "#1d4ed8"
    BLUE_BG = "#eff6ff"
    BLUE_BORDER = "#93c5fd"

    COL_R = "#ea580c"       # Orange: Intrinsic growth rate r
    COL_R_TEXT = "#c2410c"
    ORANGE_BG = "#fff7ed"
    ORANGE_BORDER = "#fdba74"

    COL_T0 = "#059669"      # Green: Inflection time t0
    COL_T0_TEXT = "#047857"
    GREEN_BG = "#ecfdf5"
    GREEN_BORDER = "#6ee7b7"

    # 15.6 x 9.60 in canvas (same 15.6 in width as Figures 2-11 so pt sizes match identically at 680px)
    fig_w, fig_h = 15.6, 9.60
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    bounded_checks = []  # (label, text_obj, x_min, x_max, y_min, y_max)

    # =========================================================================
    # TIER 1 & 2: GLOBAL TITLE (29.5 pt) & SUBTITLE (24.0 pt)
    # =========================================================================
    ax.text(
        0.50, 0.960,
        "Scaled Jacobian Matrix of the Logistic Growth Model",
        fontsize=29.5, fontweight="bold", color=NAVY,
        ha="center", va="center",
    )
    ax.text(
        0.50, 0.905,
        "Model sensitivity and compensating parameter variations",
        fontsize=24.0, style="italic", color=MUTED_SLATE,
        ha="center", va="center",
    )

    # =========================================================================
    # TIER 3: TWO MAIN AREA CARDS & HEADERS (22.0 pt bold / 21.2 pt italic + A/B icons)
    # =========================================================================
    y_card = 0.052
    h_card = 0.812          # [0.052, 0.864]
    hbar_h = 0.114          # header [0.750, 0.864]

    x_left, w_left = 0.008, 0.490     # [0.008, 0.498]
    x_right, w_right = 0.508, 0.484   # [0.508, 0.992]

    area_specs = [
        (
            x_left, w_left, "A",
            "Numerical Scaled Jacobian",
            "Scaled sensitivities (millions of subscribers)",
            COL_K, BLUE_BG, BLUE_BORDER,
        ),
        (
            x_right, w_right, "B",
            "Interpretation of the Matrix",
            "Column sensitivities and parameter degeneracy",
            COL_R, ORANGE_BG, ORANGE_BORDER,
        ),
    ]

    for px, pw, letter, h_title, h_sub, acc_col, bg_tint, bdr_col in area_specs:
        ax.add_patch(patches.FancyBboxPatch(
            (px, y_card), pw, h_card,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.4, zorder=1,
        ))
        ax.add_patch(patches.FancyBboxPatch(
            (px, y_card + h_card - hbar_h), pw, hbar_h,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor=bg_tint, edgecolor=bdr_col, linewidth=1.25, zorder=2,
        ))
        badge_x = px + 0.023
        title_y = y_card + h_card - 0.034
        r_x = 0.0142
        r_y = r_x * (fig_w / fig_h)
        ax.add_patch(patches.Ellipse(
            (badge_x, title_y), width=2.0 * r_x, height=2.0 * r_y,
            facecolor=acc_col, edgecolor="none", zorder=3,
        ))
        ax.text(
            badge_x, title_y - 0.001, letter,
            fontsize=19.8, fontweight="bold", color=BG_WHITE,
            ha="center", va="center", zorder=4,
        )
        t_ht = ax.text(
            badge_x + 0.0265, title_y, h_title,
            fontsize=22.0, fontweight="bold", color=NAVY,
            ha="left", va="center", zorder=4,
        )
        t_hs = ax.text(
            px + 0.014, y_card + h_card - 0.084, h_sub,
            fontsize=21.2, style="italic", color=SLATE,
            ha="left", va="center", zorder=4,
        )
        bounded_checks.append((f"hdr_title:{h_title}", t_ht, px, px + pw, y_card + h_card - hbar_h, y_card + h_card))
        bounded_checks.append((f"hdr_sub:{h_sub}", t_hs, px, px + pw, y_card + h_card - hbar_h, y_card + h_card))

    # =========================================================================
    # LEFT AREA: SCALED 8 x 3 JACOBIAN MATRIX J_tilde(theta_*)
    # =========================================================================
    in_pad_x = 0.011
    x_in_L = x_left + in_pad_x        # 0.019
    w_in_L = w_left - 2.0 * in_pad_x  # 0.468 -> right edge at 0.487

    # Explanation box below the matrix (20.4 pt regular DARK_SLATE)
    y_note = 0.064
    h_note = 0.130                    # [0.064, 0.194]
    ax.add_patch(patches.FancyBboxPatch(
        (x_in_L, y_note), w_in_L, h_note,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=BG_WHITE, edgecolor=CARD_BORDER, linewidth=1.15, zorder=2,
    ))
    t_note = ax.text(
        x_in_L + 0.5 * w_in_L, y_note + 0.48 * h_note,
        "Each row corresponds to an observation time,\n"
        "and each column describes the sensitivity to\n"
        "dimensionless variations in one model parameter.",
        fontsize=20.4, color=DARK_SLATE,
        ha="center", va="center", linespacing=1.18, zorder=4,
    )
    bounded_checks.append(("left_note", t_note, x_in_L, x_in_L + w_in_L, y_note, y_note + h_note))

    # White inner panel behind matrix (top aligned with Right Card top sub-card at 0.738)
    y_in_B = 0.204
    y_in_T = 0.738
    ax.add_patch(patches.FancyBboxPatch(
        (x_in_L, y_in_B), w_in_L, y_in_T - y_in_B,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=BG_WHITE, edgecolor="#e2e8f0", linewidth=1.1, zorder=2,
    ))

    # Matrix bracket vertical span
    y_mat_B = 0.220
    y_mat_T = 0.642
    y_mat_mid = 0.5 * (y_mat_B + y_mat_T)

    # Column strips: 3 shaded rounded vertical rectangles
    col_w = 0.077
    col_gap = 0.008
    x_col0 = 0.118
    col_xs = [
        x_col0,
        x_col0 + col_w + col_gap,
        x_col0 + 2.0 * (col_w + col_gap),
    ]  # right of Col 2 = 0.365

    col_styles = [
        (r"$\boldsymbol{K}$",             COL_K,  COL_K_TEXT,  BLUE_BG,   BLUE_BORDER),
        (r"$\boldsymbol{r}$",             COL_R,  COL_R_TEXT,  ORANGE_BG, ORANGE_BORDER),
        (r"$\boldsymbol{t}_{\mathbf{0}}$", COL_T0, COL_T0_TEXT, GREEN_BG,  GREEN_BORDER),
    ]

    row_pad_y = 0.026
    row_ys = np.linspace(y_mat_T - row_pad_y, y_mat_B + row_pad_y, 8)

    x_brk_L = col_xs[0] - 0.009          # 0.109
    x_brk_R = col_xs[2] + col_w + 0.009  # 0.374
    # Center of Time column in [0.374, 0.487] -> 0.4305
    x_time_col = 0.4305

    for idx_r in range(7):
        y_mid_div = 0.5 * (row_ys[idx_r] + row_ys[idx_r + 1])
        ax.plot(
            [col_xs[0] + 0.004, x_brk_R - 0.004],
            [y_mid_div, y_mid_div],
            color=ROW_DIVIDER, linewidth=0.85, linestyle="-", alpha=0.80, zorder=3,
        )

    # Shaded parameter column backgrounds + column headers (24.0 pt) + values (19.2 pt)
    for c_idx, (cx, (p_sym, p_col, p_txt_col, p_bg, p_bdr)) in enumerate(zip(col_xs, col_styles)):
        ax.add_patch(patches.FancyBboxPatch(
            (cx, y_mat_B + 0.006), col_w, (y_mat_T - y_mat_B) - 0.012,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=p_bg, edgecolor=p_bdr, linewidth=1.15, zorder=3,
        ))
        ax.text(
            cx + 0.5 * col_w, y_mat_T + 0.048, p_sym,
            fontsize=24.0, fontweight="bold", color=p_col,
            ha="center", va="center", zorder=5,
        )
        ax.plot(
            [cx + 0.014, cx + col_w - 0.014],
            [y_mat_T + 0.016, y_mat_T + 0.016],
            color=p_col, linewidth=2.5, solid_capstyle="round", zorder=5,
        )

        for r_idx, ry in enumerate(row_ys):
            val_str = format_entry(J_tilde[r_idx, c_idx])
            t_val = ax.text(
                cx + 0.5 * col_w, ry, val_str,
                fontsize=19.2, fontweight="bold", color=p_txt_col,
                ha="center", va="center", zorder=5,
            )
            bounded_checks.append((f"cell_{r_idx}_{c_idx}", t_val, cx, cx + col_w, y_mat_B, y_mat_T))

    # Crisp square matrix brackets [ ... ]
    serif_w = 0.0095
    brk_lw = 2.5
    ax.plot(
        [x_brk_L + serif_w, x_brk_L, x_brk_L, x_brk_L + serif_w],
        [y_mat_T, y_mat_T, y_mat_B, y_mat_B],
        color=NAVY, linewidth=brk_lw, solid_capstyle="projecting",
        solid_joinstyle="miter", zorder=6,
    )
    ax.plot(
        [x_brk_R - serif_w, x_brk_R, x_brk_R, x_brk_R - serif_w],
        [y_mat_T, y_mat_T, y_mat_B, y_mat_B],
        color=NAVY, linewidth=brk_lw, solid_capstyle="projecting",
        solid_joinstyle="miter", zorder=6,
    )

    # Mathematical notation J_tilde(theta_*) ~= on left of opening bracket
    t_j = ax.text(
        x_brk_L - 0.008, y_mat_mid,
        r"$\widetilde{J}(\boldsymbol{\theta}_{\!*}) \simeq$",
        fontsize=22.2, fontweight="bold", color=NAVY,
        ha="right", va="center", zorder=6,
    )
    bounded_checks.append(("J_tilde_lhs", t_j, x_in_L, x_brk_L, y_in_B, y_in_T))

    # Row-time header (19.4 pt bold SLATE) > row ticks (18.4 pt DARK_SLATE)
    t_th = ax.text(
        x_time_col, y_mat_T + 0.046,
        "Time\n(quarters)",
        fontsize=19.4, fontweight="bold", color=SLATE,
        ha="center", va="center", linespacing=1.12, zorder=5,
    )
    bounded_checks.append(("time_hdr", t_th, x_brk_R, x_in_L + w_in_L, y_mat_T, y_in_T))

    for r_idx, ry in enumerate(row_ys):
        t_tr = ax.text(
            x_time_col, ry, rf"$t = {r_idx}$",
            fontsize=18.4, color=DARK_SLATE,
            ha="center", va="center", zorder=5,
        )
        bounded_checks.append((f"time_row_{r_idx}", t_tr, x_brk_R, x_in_L + w_in_L, y_in_B, y_in_T))

    # =========================================================================
    # RIGHT AREA: INTERPRETATION OF COLUMNS & PARAMETER DEGENERACY
    # =========================================================================
    rx_in = x_right + 0.011           # 0.519
    rw_in = w_right - 0.022           # 0.462 -> right edge at 0.981

    # Three column-interpretation sub-cards (21.6 pt bold heading / 20.4 pt regular body)
    interp_cards = [
        (
            0.618, 0.120,
            "Saturation level", r"$\boldsymbol{K}$",
            "Positive sensitivity increasing over the\nobservation period.",
            COL_K, BLUE_BG, BLUE_BORDER,
        ),
        (
            0.489, 0.120,
            "Intrinsic growth rate", r"$\boldsymbol{r}$",
            "Negative sensitivity with limited variation\nover the observation period.",
            COL_R, ORANGE_BG, ORANGE_BORDER,
        ),
        (
            0.360, 0.120,
            "Inflection time", r"$\boldsymbol{t}_{\mathbf{0}}$",
            "Negative sensitivity increasing in absolute\nmagnitude over the observation period.",
            COL_T0, GREEN_BG, GREEN_BORDER,
        ),
    ]

    accent_bar_w = 0.0075
    for cy, ch, p_name, p_math, desc_txt, acc_c, bg_c, bdr_c in interp_cards:
        ax.add_patch(patches.FancyBboxPatch(
            (rx_in, cy), rw_in, ch,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor=bg_c, edgecolor=bdr_c, linewidth=1.25, zorder=2,
        ))
        ax.add_patch(patches.FancyBboxPatch(
            (rx_in, cy), accent_bar_w, ch,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=acc_c, edgecolor="none", zorder=3,
        ))
        t_obj = ax.text(
            rx_in + 0.017, cy + ch - 0.032,
            p_name,
            fontsize=21.6, fontweight="bold", color=NAVY,
            ha="left", va="center", zorder=4,
        )
        fig.canvas.draw()
        bbox_name = t_obj.get_window_extent(renderer=fig.canvas.get_renderer())
        name_w_fig = bbox_name.width / (fig_w * fig.dpi)
        ax.text(
            rx_in + 0.017 + name_w_fig + 0.010, cy + ch - 0.032,
            p_math,
            fontsize=22.6, fontweight="bold", color=acc_c,
            ha="left", va="center", zorder=4,
        )
        t_desc = ax.text(
            rx_in + 0.017, cy + 0.039,
            desc_txt,
            fontsize=20.4, color=DARK_SLATE,
            ha="left", va="center", linespacing=1.18, zorder=4,
        )
        bounded_checks.append((f"subcard:{p_name}", t_desc, rx_in, rx_in + rw_in, cy, cy + ch))

    # Parameter degeneracy callout card at bottom of Right Area ([0.064, 0.351])
    deg_y = 0.064
    deg_h = 0.287
    ax.add_patch(patches.FancyBboxPatch(
        (rx_in, deg_y), rw_in, deg_h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=BG_WHITE, edgecolor="#94a3b8", linewidth=1.4, zorder=2,
    ))

    # Heading (21.6 pt bold NAVY)
    ax.text(
        rx_in + 0.017, deg_y + deg_h - 0.032,
        "Parameter degeneracy",
        fontsize=21.6, fontweight="bold", color=NAVY,
        ha="left", va="center", zorder=4,
    )

    # Prominent cosine similarity value (24.0 pt bold NAVY) + descriptor (20.4 pt regular SLATE)
    cos_str = f"\u2212{abs(cos_K_t0):.4f}"
    pill_x = rx_in + 0.017
    pill_y = deg_y + 0.166
    pill_w = 0.136
    pill_h = 0.058
    ax.add_patch(patches.FancyBboxPatch(
        (pill_x, pill_y), pill_w, pill_h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=HEADER_BG, edgecolor="#94a3b8", linewidth=1.2, zorder=3,
    ))
    t_cos_val = ax.text(
        pill_x + 0.5 * pill_w, pill_y + 0.5 * pill_h,
        cos_str,
        fontsize=24.0, fontweight="bold", color=NAVY,
        ha="center", va="center", zorder=4,
    )
    bounded_checks.append(("cos_pill", t_cos_val, pill_x, pill_x + pill_w, pill_y, pill_y + pill_h))

    t_cos_lbl = ax.text(
        pill_x + pill_w + 0.013, pill_y + 0.5 * pill_h,
        "Cosine similarity between\nthe first and third columns",
        fontsize=20.4, color=SLATE,
        ha="left", va="center", linespacing=1.16, zorder=4,
    )
    bounded_checks.append(("cos_lbl", t_cos_lbl, pill_x + pill_w, rx_in + rw_in, deg_y, deg_y + deg_h))

    # Degeneracy explanation (20.2 pt regular DARK_SLATE)
    t_deg_body = ax.text(
        rx_in + 0.017, deg_y + 0.080,
        "Nearly antiparallel sensitivity vectors indicate\n"
        "that an increase in the saturation level can be\n"
        "partially compensated by a shift of the\n"
        "inflection time toward later dates.",
        fontsize=20.2, color=DARK_SLATE,
        ha="left", va="center", linespacing=1.18, zorder=4,
    )
    bounded_checks.append(("deg_body", t_deg_body, rx_in, rx_in + rw_in, deg_y, pill_y))

    # =========================================================================
    # FOOTER (18.5 pt italic MUTED_SLATE — matches 18.2-19.2 pt bottom bars of Figs. 6 & 8)
    # =========================================================================
    t_footer = ax.text(
        0.50, 0.027,
        "Reference saturation level: 10 million subscribers. "
        "Matrix elements rounded to three decimal places for presentation.",
        fontsize=18.5, style="italic", color=MUTED_SLATE,
        ha="center", va="center", zorder=4,
    )
    bounded_checks.append(("footer", t_footer, 0.010, 0.990, 0.004, y_card))

    # Programmatic bounding-box verification across all containers
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_w = fig_w * fig.dpi
    px_h = fig_h * fig.dpi
    for label, tobj, xmin, xmax, ymin, ymax in bounded_checks:
        bb = tobj.get_window_extent(renderer=renderer)
        bx0, bx1 = bb.x0 / px_w, bb.x1 / px_w
        by0, by1 = bb.y0 / px_h, bb.y1 / px_h
        assert bx0 >= xmin + 0.002 and bx1 <= xmax - 0.002, (
            f"Horizontal overflow in {label}: [{bx0:.4f}, {bx1:.4f}] vs [{xmin:.4f}, {xmax:.4f}]"
        )
        assert by0 >= ymin + 0.002 and by1 <= ymax - 0.002, (
            f"Vertical overflow in {label}: [{by0:.4f}, {by1:.4f}] vs [{ymin:.4f}, {ymax:.4f}]"
        )

    fig.savefig(output_path, dpi=300, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[Verified] All {len(bounded_checks)} text bounding boxes clear container margins.")
    print(f"[OK] Saved {output_path}")


if __name__ == "__main__":
    create_figure()
