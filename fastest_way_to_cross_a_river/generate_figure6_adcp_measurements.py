#!/usr/bin/env python3
"""Generate Figure 6: ADCP Velocity Measurements at Pyrimont (2x2 multi-discharge layout).

Produces both the master vector SVG and PNG (3000 x 2400 px, 300 dpi)
from the Phase 2 aggregated SonTek RiverSurveyor M9 ADCP velocity fields at Pyrimont
(section PY13, October 2010; outputs/phase2/vertical/vertical_velocity_fields.nc):
  A — Low discharge            (PY13_S3,    mean Q = 114.4 m^3/s, 23 transects)
  B — Intermediate discharge   (PY13_S1,    mean Q = 214.5 m^3/s, 23 transects)
  C — High discharge           (PY13_S2Bis, mean Q = 416.1 m^3/s, 30 transects)
  D — Selected upper water layer (enlarged view of Panel B, depth 0–1.25 m)

Uses the exact card chrome, tinted header strips, circular badges, color palette, and
font-size hierarchy of Figures 3–5 (10.0 x 8.0 in canvas, LOG_W = 10.0, FS = 1.00), while
using the perceptually uniform cividis colormap (0–2.3 m/s) for the ADCP velocity field.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patches
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.io import netcdf_file

# Paths
BASE_DIR = Path(__file__).resolve().parent
NC_PATH = BASE_DIR / "outputs/phase2/vertical/vertical_velocity_fields.nc"
INV_PATH = BASE_DIR / "outputs/phase2/inventory/transect_inventory.csv"
QC_PATH = BASE_DIR / "outputs/phase2/qc/transect_qc_summary.csv"

IMAGES_DIR = BASE_DIR / "images"
OUTPUT_PNG = IMAGES_DIR / "rhone_pyrimont_adcp_measurements.png"
OUTPUT_SVG = IMAGES_DIR / "rhone_pyrimont_adcp_measurements.svg"

# Canvas & Figures 3–5 exact 1:1 scaling parity (10.0 x 8.0 in @ 300 dpi = 3000 x 2400 px)
FIG_W, FIG_H = 10.0, 8.0
LOG_W, LOG_H = 10.0, 8.0
FS = FIG_W / LOG_W  # 1.00


def fs(pt: float) -> float:
    """Scale Figures 3–5 font size (pt) to physical canvas."""
    return pt * FS


def lw(width: float) -> float:
    """Scale Figures 3–5 linewidth to physical canvas."""
    return width * FS


# Exact Figures 3–5 color palette
BG_WHITE = "#FFFFFF"
CARD_BG = "#F8FAFC"
CARD_BORDER = "#CBD5E1"
NAVY = "#0F172A"
SLATE = "#334155"
MUTED_SLATE = "#475569"
SPINE_COLOR = "#343A40"

COLOR_BLUE = "#438DCB"    # Subcritical / current blue & water surface (Figs. 3–5)
COLOR_AMBER = "#D78B37"   # Intermediate current amber (Fig. 5)
COLOR_RED = "#C93B2B"     # High-contrast red (Figs. 3–5)
COLOR_TEAL = "#22978B"    # Optimal navigation teal (Figs. 3–5)

COLOR_UNSUPPORTED = "#E8F2F8"    # Exact Figures 3–4 river water background shading
COLOR_RIVERBED_FILL = "#DDD7CE"  # Muted neutral stone-earth for riverbed and banks
COLOR_RIVERBED_LINE = "#64748B"  # Slate outline harmonizing with Figures 3–5 ink
COLOR_SURFACE = COLOR_BLUE       # Exact Figures 3–5 blue for water surface
COLOR_LAYER_LINE = COLOR_RED     # Exact Figures 3–5 high-contrast red for selected layer

# Common physical plotting scales
X_MAX = 80.0
Z_MAX_FULL = 5.52  # Ticks 0..5 m + generous riverbed cushion below 4.67 m thalweg for bank labels
Z_MAX_DETAIL = 1.25
VMIN, VMAX = 0.0, 2.3


def load_stage_fields() -> dict[str, dict]:
    """Load aggregated velocity fields, bathymetry, and discharge metadata for PY13 S3/S1/S2Bis."""
    inv = pd.read_csv(INV_PATH)
    qc = pd.read_csv(QC_PATH)
    merged = inv.merge(qc[["transect_id", "accepted"]], on="transect_id")

    stages = [
        ("S3", "PY13_S3"),
        ("S1", "PY13_S1"),
        ("S2Bis", "PY13_S2Bis"),
    ]

    out: dict[str, dict] = {}
    with netcdf_file(NC_PATH, "r", mmap=False) as nc:
        gids = [
            b"".join(row).decode("utf-8").strip("\x00").strip()
            for row in nc.variables["group_id"][:]
        ]
        y_m = np.array(nc.variables["y_m"][:], dtype=float)
        z_m = np.array(nc.variables["z_m"][:], dtype=float)
        ux_all = np.array(nc.variables["u_x_yz"][:], dtype=float)
        nt_all = np.array(nc.variables["n_transects_yz"][:], dtype=int)
        md_all = np.array(nc.variables["mean_depth_m"][:], dtype=float)
        ww_all = np.array(nc.variables["wetted_width_m"][:], dtype=float)

        for sess, gid in stages:
            idx = gids.index(gid)
            sub = merged[
                (merged["section_id"] == "PY13")
                & (merged["session_id"] == sess)
                & (merged["accepted"] == True)  # noqa: E712
            ]
            out[sess] = {
                "group_id": gid,
                "session_id": sess,
                "n_transects": int(len(sub)),
                "mean_discharge": float(sub["reported_discharge_m3_s"].mean()),
                "wetted_width": float(ww_all[idx]),
                "y_m": y_m,
                "z_m": z_m,
                "u_x": ux_all[idx],
                "n_transects_yz": nt_all[idx],
                "mean_depth": md_all[idx],
            }
    return out


def build_grid_polygons(
    y_m: np.ndarray,
    z_m: np.ndarray,
    u_x: np.ndarray,
    wetted_width: float,
    z_limit: float,
) -> tuple[list[np.ndarray], np.ndarray, list[list[tuple[float, float]]]]:
    """Construct faithful 1 m x 0.1 m rectangular cell polygons clipped strictly inside [0, wetted_width]."""
    dy = 1.0
    dz = 0.1
    verts: list[np.ndarray] = []
    vals: list[float] = []
    seams: list[list[tuple[float, float]]] = []

    yi_arr, zi_arr = np.where(np.isfinite(u_x))
    for yi, zi in zip(yi_arr, zi_arr):
        zc = z_m[zi]
        zt = zc - 0.5 * dz
        zb = zc + 0.5 * dz
        if zt >= z_limit:
            continue
        yc = y_m[yi]
        yl = max(0.0, yc - 0.5 * dy)
        yr = min(wetted_width, yc + 0.5 * dy)
        if yr <= yl:
            continue
        verts.append(np.array([[yl, zt], [yr, zt], [yr, zb], [yl, zb]]))
        vals.append(float(u_x[yi, zi]))
        # Subtle grid seams for Panel D
        seams.append([(yl, zt), (yr, zt)])
        if zb <= z_limit:
            seams.append([(yl, zb), (yr, zb)])
        seams.append([(yl, zt), (yl, min(zb, z_limit))])

    return verts, np.asarray(vals, dtype=float), seams


def draw_panel_card(
    ax_bg: plt.Axes,
    px: float,
    py: float,
    pw: float,
    ph: float,
    hbar_h: float,
    spec: dict,
    checked_texts: list,
) -> None:
    """Draw Figures 3–5 rounded #F8FAFC card with tinted header strip, colored badge, and 14.8 pt subtitle."""
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (px, py),
            pw,
            ph,
            boxstyle="round,pad=0.0,rounding_size=0.09",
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
            boxstyle="round,pad=0.0,rounding_size=0.09",
            facecolor=spec["tint"],
            edgecolor=spec["border"],
            linewidth=lw(1.05),
            zorder=2,
        )
    )

    y_top = py + ph
    badge_r = 0.140
    badge_cx = px + 0.23
    title_y = y_top - 0.230
    sub_y = y_top - 0.550

    ax_bg.add_patch(
        patches.Circle(
            (badge_cx, title_y),
            radius=badge_r,
            facecolor=spec["accent"],
            edgecolor="none",
            zorder=3,
        )
    )
    ax_bg.text(
        badge_cx,
        title_y - 0.006,
        spec["letter"],
        fontsize=fs(12.8),
        fontweight="bold",
        color=BG_WHITE,
        ha="center",
        va="center",
        zorder=4,
    )
    t_title = ax_bg.text(
        badge_cx + badge_r + 0.085,
        title_y,
        spec["title"],
        fontsize=fs(14.2),
        fontweight="bold",
        color=NAVY,
        ha="left",
        va="center",
        zorder=4,
    )
    t_sub = ax_bg.text(
        px + 0.11,
        sub_y,
        spec["subtitle"],
        fontsize=fs(14.8),
        style="italic",
        color=SLATE,
        ha="left",
        va="center",
        zorder=4,
    )
    checked_texts.append((f"{spec['letter']} title", t_title, px, px + pw))
    checked_texts.append((f"{spec['letter']} subtitle", t_sub, px, px + pw))


def style_axes(ax: plt.Axes) -> None:
    """Apply clean scientific axes styling for ADCP cross-section panels."""
    ax.set_facecolor(COLOR_UNSUPPORTED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["left"].set_linewidth(lw(1.20))
    ax.spines["bottom"].set_linewidth(lw(1.20))
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=fs(12.4),
        colors=SLATE,
        width=lw(1.05),
        length=4.0 * FS,
        pad=3.8 * FS,
    )


def plot_cross_section(
    ax: plt.Axes,
    stage: dict,
    cmap,
    norm,
    z_max: float,
    is_detail: bool = False,
) -> None:
    """Render aggregated velocity cells, supported bathymetry, dashed bank closures, and selected layer."""
    y_m = stage["y_m"]
    z_m = stage["z_m"]
    u_x = stage["u_x"]
    md = stage["mean_depth"]
    w = stage["wetted_width"]

    verts, vals, seams = build_grid_polygons(y_m, z_m, u_x, w, z_max)

    pc = PolyCollection(
        verts,
        array=vals,
        cmap=cmap,
        norm=norm,
        edgecolors="none",
        antialiased=False,
        zorder=3,
    )
    ax.add_collection(pc)

    if is_detail:
        lc = LineCollection(
            seams,
            colors=(1.0, 1.0, 1.0, 0.11),
            linewidths=lw(0.28),
            zorder=3.3,
        )
        ax.add_collection(lc)

    # Supported mean bathymetry curve clipped strictly inside [0, w]
    valid_bed = np.isfinite(md) & (y_m < w - 0.05)
    y_sup = y_m[valid_bed]
    d_sup = md[valid_bed]

    # Full bed + right/left bank closure + dry bank beyond left bank up to X_MAX
    y_bed_full = np.concatenate([[0.0], y_sup, [w, X_MAX]])
    z_bed_full = np.concatenate([[0.0], d_sup, [0.0, 0.0]])

    ax.fill_between(
        y_bed_full,
        z_bed_full,
        z_max,
        facecolor=COLOR_RIVERBED_FILL,
        edgecolor="none",
        zorder=4,
    )
    # Solid supported bathymetry
    ax.plot(y_sup, d_sup, color=COLOR_RIVERBED_LINE, linewidth=lw(1.6), zorder=5)
    # Dashed reconstructed near-bank segments
    ax.plot(
        [0.0, y_sup[0]],
        [0.0, d_sup[0]],
        color=COLOR_RIVERBED_LINE,
        linewidth=lw(1.3),
        linestyle="--",
        zorder=5,
    )
    ax.plot(
        [y_sup[-1], w],
        [d_sup[-1], 0.0],
        color=COLOR_RIVERBED_LINE,
        linewidth=lw(1.3),
        linestyle="--",
        zorder=5,
    )

    # Water surface line at z = 0 strictly across the wetted river width [0, w]
    ax.plot([0.0, w], [0.0, 0.0], color=COLOR_SURFACE, linewidth=lw(2.3), clip_on=False, zorder=6)

    # Selected depth interval dashed lines (0.25 and 0.75 m) across wetted width
    for z_line in (0.25, 0.75):
        ax.plot(
            [0.0, w],
            [z_line, z_line],
            color="#FFFFFF",
            linewidth=lw(2.5 if is_detail else 2.2),
            linestyle="--",
            alpha=0.82,
            zorder=6.5,
        )
        ax.plot(
            [0.0, w],
            [z_line, z_line],
            color=COLOR_LAYER_LINE,
            linewidth=lw(1.75 if is_detail else 1.55),
            linestyle="--",
            zorder=7,
        )


def create_figure(
    png_path: Path = OUTPUT_PNG,
    svg_path: Path = OUTPUT_SVG,
    dpi: int = 300,
) -> None:
    """Compose and render revised 2x2 Figure 6 to SVG and PNG."""
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "svg.fonttype": "none",
        }
    )

    fields = load_stage_fields()
    for sess in ("S3", "S1", "S2Bis"):
        st = fields[sess]
        u = st["u_x"]
        d = st["mean_depth"]
        print(
            f"PY13 {sess:5s}: n={st['n_transects']:2d}, mean_Q={st['mean_discharge']:.2f} m^3/s, "
            f"width={st['wetted_width']:.2f} m, max_depth={np.nanmax(d):.2f} m, "
            f"max_ux={np.nanmax(u):.3f} m/s"
        )

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor=BG_WHITE)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, LOG_W)
    ax_bg.set_ylim(0.0, LOG_H)
    ax_bg.axis("off")

    checked_texts: list = []

    # 1. Global Header (exact Figures 3–5 hierarchy)
    t_main = ax_bg.text(
        5.0,
        7.76,
        "ADCP Velocity Measurements at Pyrimont",
        fontsize=fs(18.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )
    t_sub_glob = ax_bg.text(
        5.0,
        7.44,
        "Section PY13  ·  October 2010  ·  Mean velocity fields under three discharge conditions",
        fontsize=fs(14.4),
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
        zorder=5,
    )
    checked_texts.append(("Main title", t_main, 0.05, LOG_W - 0.05))
    checked_texts.append(("Main subtitle", t_sub_glob, 0.05, LOG_W - 0.05))

    # 2. 2 x 2 Card Layout (exact Figures 3–5 card margins and 0.78 header height)
    margin_x = 0.14
    gap_x = 0.16
    card_w = (LOG_W - 2.0 * margin_x - gap_x) / 2.0  # 4.78
    hbar_h = 0.78

    bar_y = 0.08
    bar_h = 0.86  # top = 0.94

    card_h = 2.99
    gap_y = 0.14
    row2_y = 1.08                     # C, D: 1.08..4.07
    row1_y = row2_y + card_h + gap_y  # A, B: 4.21..7.20

    # Identical full-width axes dimensions across ALL FOUR panels A–D (exact vertical alignment
    # of both left and right plot edges between top and bottom rows)
    ax_x_off = 0.99
    ax_w = 3.45
    ax_y_off = 0.56
    ax_h = 1.50

    ve_full = (X_MAX / ax_w) / (Z_MAX_FULL / ax_h)
    ve_detail = (X_MAX / ax_w) / (Z_MAX_DETAIL / ax_h)
    print(f"  Vertical exaggeration: Panels A–C = {ve_full:.1f}x, Panel D = {ve_detail:.1f}x")

    cmap = plt.get_cmap("cividis")
    norm = colors.Normalize(vmin=VMIN, vmax=VMAX)

    # Tinted header strips and badge colors taken directly from Figures 3–5 palette
    panel_specs = [
        {
            "letter": "A",
            "title": "Low discharge",
            "subtitle": rf"$\overline{{Q}}$ = {fields['S3']['mean_discharge']:.1f} m³/s  ·  {fields['S3']['n_transects']} transects",
            "accent": COLOR_BLUE,
            "tint": "#EDF5FC",
            "border": "#A8CEEE",
            "px": margin_x,
            "py": row1_y,
            "stage": fields["S3"],
            "is_detail": False,
        },
        {
            "letter": "B",
            "title": "Intermediate discharge",
            "subtitle": rf"$\overline{{Q}}$ = {fields['S1']['mean_discharge']:.1f} m³/s  ·  {fields['S1']['n_transects']} transects",
            "accent": COLOR_AMBER,
            "tint": "#FDF6ED",
            "border": "#EAC090",
            "px": margin_x + card_w + gap_x,
            "py": row1_y,
            "stage": fields["S1"],
            "is_detail": False,
        },
        {
            "letter": "C",
            "title": "High discharge",
            "subtitle": rf"$\overline{{Q}}$ = {fields['S2Bis']['mean_discharge']:.1f} m³/s  ·  {fields['S2Bis']['n_transects']} transects",
            "accent": COLOR_RED,
            "tint": "#FDF3F2",
            "border": "#F0B9B3",
            "px": margin_x,
            "py": row2_y,
            "stage": fields["S2Bis"],
            "is_detail": False,
        },
        {
            "letter": "D",
            "title": "Selected upper water layer",
            "subtitle": "Detail of panel B  ·  0–1.25 m",
            "accent": COLOR_TEAL,
            "tint": "#EDF7F6",
            "border": "#A3D9D3",
            "px": margin_x + card_w + gap_x,
            "py": row2_y,
            "stage": fields["S1"],
            "is_detail": True,
        },
    ]

    for spec in panel_specs:
        px, py = spec["px"], spec["py"]
        is_detail = spec["is_detail"]
        draw_panel_card(
            ax_bg,
            px,
            py,
            card_w,
            card_h,
            hbar_h,
            spec,
            checked_texts,
        )

        ax = fig.add_axes(
            [(px + ax_x_off) / LOG_W, (py + ax_y_off) / LOG_H, ax_w / LOG_W, ax_h / LOG_H],
            zorder=3,
        )
        style_axes(ax)
        ax.set_xlim(0.0, X_MAX)
        ax.set_xticks([0, 20, 40, 60, 80])

        z_max = Z_MAX_DETAIL if is_detail else Z_MAX_FULL
        ax.set_ylim(z_max, 0.0)
        if is_detail:
            ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25])
            ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00", "1.25"])
        else:
            ax.set_yticks([0, 1, 2, 3, 4, 5])

        ylab = ax.set_ylabel(
            "Depth below\nwater surface (m)",
            fontsize=fs(12.2),
            fontweight="bold",
            color=NAVY,
            labelpad=5.5 * FS,
            linespacing=1.12,
        )
        checked_texts.append((f"{spec['letter']} ylabel", ylab, px, px + ax_x_off))
        ax.set_xlabel(
            r"Transverse position, $\mathbfit{y}$ (m)",
            fontsize=fs(12.8),
            fontweight="bold",
            color=NAVY,
            labelpad=4.8 * FS,
        )

        plot_cross_section(ax, spec["stage"], cmap, norm, z_max, is_detail=is_detail)

        if not is_detail:
            # Enlarged Right bank and Left bank labels cleanly inside riverbed corners
            ax.text(
                1.2,
                5.38,
                "Right bank",
                fontsize=fs(12.4),
                style="italic",
                color=SLATE,
                ha="left",
                va="bottom",
                zorder=6,
            )
            ax.text(
                X_MAX - 1.0,
                5.38,
                "Left bank",
                fontsize=fs(12.4),
                style="italic",
                color=SLATE,
                ha="right",
                va="bottom",
                zorder=6,
            )
        else:
            # Crisp red bracket + vertical 'Selected layer' callout on right margin of Panel D
            brk_x = px + ax_x_off + ax_w + 0.08
            z_to_bg_y = lambda z: (py + ax_y_off) + ax_h * (1.0 - z / Z_MAX_DETAIL)
            y_025 = z_to_bg_y(0.25)
            y_075 = z_to_bg_y(0.75)
            ax_bg.plot(
                [brk_x - 0.05, brk_x, brk_x, brk_x - 0.05],
                [y_025, y_025, y_075, y_075],
                color=COLOR_LAYER_LINE,
                lw=lw(2.1),
                zorder=8,
            )
            t_sel = ax_bg.text(
                brk_x + 0.12,
                0.5 * (y_025 + y_075),
                "Selected layer",
                fontsize=fs(11.4),
                fontweight="bold",
                color=COLOR_LAYER_LINE,
                rotation=90,
                ha="center",
                va="center",
                zorder=8,
            )
            checked_texts.append(("D Selected layer", t_sel, brk_x, px + card_w))

    # 3. Shared Bottom Colorbar & Visual Key Bar (exact Figures 3–4 bottom legend card style)
    full_w = LOG_W - 2.0 * margin_x  # 9.72
    ax_bg.add_patch(
        patches.FancyBboxPatch(
            (margin_x, bar_y),
            full_w,
            bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor=CARD_BG,
            edgecolor=CARD_BORDER,
            linewidth=lw(1.10),
            zorder=1,
        )
    )

    # Horizontal shared cividis colorbar (left side of bottom bar)
    cb_x = margin_x + 0.34
    cb_w = 4.60
    cb_y = bar_y + 0.37
    cb_h = 0.18
    cax = fig.add_axes([cb_x / LOG_W, cb_y / LOG_H, cb_w / LOG_W, cb_h / LOG_H], zorder=4)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[0.0, 0.5, 1.0, 1.5, 2.0, 2.3],
    )
    cb.outline.set_edgecolor(SPINE_COLOR)
    cb.outline.set_linewidth(lw(0.95))
    cb.ax.tick_params(labelsize=fs(12.2), colors=SLATE, width=lw(0.95), length=3.2 * FS, pad=2.8 * FS)
    ax_bg.text(
        cb_x + cb_w / 2.0,
        bar_y + 0.71,
        r"Longitudinal current velocity, $\mathbfit{u}_{\mathbfit{x}}$ (m/s)",
        fontsize=fs(13.2),
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
        zorder=5,
    )

    # Visual key swatches on right side of bottom bar
    key_x = cb_x + cb_w + 0.42
    key_rows = [
        ("patch", COLOR_UNSUPPORTED, "#94A3B8", "Insufficient measurement coverage", bar_y + 0.65),
        ("patch", COLOR_RIVERBED_FILL, COLOR_RIVERBED_LINE, "Riverbed and banks", bar_y + 0.42),
        ("dashed", COLOR_LAYER_LINE, COLOR_LAYER_LINE, "Selected layer (0.25–0.75 m)", bar_y + 0.19),
    ]
    for kind, fc, ec, label, ky in key_rows:
        if kind == "patch":
            ax_bg.add_patch(
                patches.Rectangle(
                    (key_x, ky - 0.055),
                    0.34,
                    0.11,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=lw(1.05),
                    zorder=4,
                )
            )
        else:
            ax_bg.add_line(
                Line2D(
                    [key_x, key_x + 0.34],
                    [ky, ky],
                    color=fc,
                    lw=lw(2.3),
                    ls="--",
                    zorder=4,
                )
            )
        t_key = ax_bg.text(
            key_x + 0.44,
            ky - 0.004,
            label,
            fontsize=fs(12.4),
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        checked_texts.append((f"Key '{label}'", t_key, key_x, margin_x + full_w - 0.06))

    # Programmatic bounding-box margin verification
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_t = ax_bg.transData.inverted()
    for name, txt, xmin, xmax in checked_texts:
        bb = txt.get_window_extent(renderer=renderer).transformed(inv_t)
        pad_l = bb.x0 - xmin
        pad_r = xmax - bb.x1
        if pad_l < 0.04 or pad_r < 0.04:
            print(f"  [WARN] Tight fit for {name}: pad_l={pad_l:.3f}, pad_r={pad_r:.3f}")
        else:
            print(f"  [FIT] {name:28s}: left_pad={pad_l:.3f}, right_pad={pad_r:.3f}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE, format="png")
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(FIG_W * dpi)} x {int(FIG_H * dpi)} px @ {dpi} dpi)")


if __name__ == "__main__":
    create_figure()
