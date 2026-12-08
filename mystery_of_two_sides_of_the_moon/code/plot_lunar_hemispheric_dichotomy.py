#!/usr/bin/env python3
"""
plot_lunar_hemispheric_dichotomy.py

Generates the two landscape companion figures illustrating the lunar
hemispheric dichotomy from authoritative public planetary datasets
(figsize = 15.6 x 11.2 in, W/H = 1.39 for Medium lightbox zoom compatibility):

  1. Figure 1 (images/fig01_lunar_surface_and_topography.png):
     - Panel A: Surface appearance from the LROC Wide Angle Camera (WAC)
       photometrically normalized global mosaic (NASA SVS CGI Moon Kit),
       with published mare coverage statistics (~32% vs. ~1.6%).
     - Panel B: Surface elevation relative to a 1,737.4 km reference sphere
       from the Lunar Orbiter Laser Altimeter (LOLA, ldem_16.tif).

  2. Figure 2 (images/fig02_lunar_crust_and_thorium.png):
     - Panel A: GRAIL gravity-derived crustal thickness model of Broquet et al.
       (2025), mean thickness 40 km, highland/mare/mantle densities
       2,550 / 2,850 / 3,220 kg m^-3.
     - Panel B: Surface thorium mass concentration (ppm) from the Lunar
       Prospector Gamma-Ray Spectrometer (LP-GRS 0.5 deg special product).

All eight lunar hemispheres across Figures 1 and 2 use an identical
orthographic projection (Near side centered at 0 deg lat, 0 deg lon;
Far side centered at 0 deg lat, 180 deg lon; lunar north upward;
east-positive longitude) and identical disk diameter and horizontal positions.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.colorbar import ColorbarBase
from matplotlib.ticker import FixedFormatter, FixedLocator

Image.MAX_IMAGE_PIXELS = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("code", "scripts") else SCRIPT_DIR
DATA_DIR = PROJECT_DIR / "data"
IMAGES_DIR = PROJECT_DIR / "images"

OUTPUT_FIG01_PNG = IMAGES_DIR / "fig01_lunar_surface_and_topography.png"
OUTPUT_FIG02_PNG = IMAGES_DIR / "fig02_lunar_crust_and_thorium.png"

LROC_TIF = DATA_DIR / "lroc_color_poles_4k.tif"
LDEM_TIF = DATA_DIR / "ldem_16.tif"
BROQUET_SH = DATA_DIR / "Moon_CrustThickness_c40_rhoc2550-2850.sh"
BROQUET_NPZ = DATA_DIR / "moon_crustal_thickness_broquet2025.npz"
THORIUM_DAT = DATA_DIR / "thoriumhd.dat"

# Editorial color tokens matching time_to_reach_the_sun_center
BG_WHITE = "#ffffff"
CARD_BG = "#f8fafc"
CARD_BORDER = "#cbd5e1"
NAVY = "#0f172a"
DARK_SLATE = "#1e293b"
SLATE = "#334155"
MUTED_SLATE = "#475569"
LIMB_COLOR = "#475569"


# =============================================================================
# Data Loaders & Spherical Harmonic Synthesis
# =============================================================================


def evaluate_4pi_spherical_harmonics(
    clm: np.ndarray,
    slm: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> np.ndarray:
    """
    Evaluate real 4-pi geodesy-normalized spherical harmonic coefficients
    (csphase = +1, no Condon-Shortley phase) on a (lats x lons) degree grid:
      P_bar_{0,0}(t) = 1
      P_bar_{1,1}(t) = sqrt(3) * sqrt(1 - t^2)
      P_bar_{m,m}(t) = sqrt((2m + 1) / (2m)) * sqrt(1 - t^2) * P_bar_{m-1,m-1}(t)  (m >= 2)
    """
    lmax = clm.shape[0] - 1
    theta = np.radians(90.0 - lats)
    t = np.cos(theta)
    u = np.sin(theta)
    lon_rad = np.radians(lons)

    n_lat = lats.size
    a_m = np.zeros((lmax + 1, n_lat), dtype=np.float64)
    b_m = np.zeros((lmax + 1, n_lat), dtype=np.float64)

    p_mm = np.ones(n_lat, dtype=np.float64)
    for m in range(lmax + 1):
        if m > 0:
            factor = np.sqrt((2.0 * m + 1.0) / (1.0 if m == 1 else 2.0 * m))
            p_mm = p_mm * u * factor

        p_lm2 = np.zeros_like(p_mm)
        p_lm1 = p_mm.copy()
        a_m[m] += clm[m, m] * p_mm
        if m > 0:
            b_m[m] += slm[m, m] * p_mm

        if m < lmax:
            l = m + 1
            a_lm = np.sqrt(float((2 * l - 1) * (2 * l + 1)) / float((l - m) * (l + m)))
            p_l = a_lm * t * p_lm1
            a_m[m] += clm[l, m] * p_l
            if m > 0:
                b_m[m] += slm[l, m] * p_l
            p_lm2 = p_lm1
            p_lm1 = p_l

            for l in range(m + 2, lmax + 1):
                a_lm = np.sqrt(
                    float((2 * l - 1) * (2 * l + 1)) / float((l - m) * (l + m))
                )
                b_lm = np.sqrt(
                    float((2 * l + 1) * (l + m - 1) * (l - m - 1))
                    / float((2 * l - 3) * (l - m) * (l + m))
                )
                p_l = a_lm * t * p_lm1 - b_lm * p_lm2
                a_m[m] += clm[l, m] * p_l
                if m > 0:
                    b_m[m] += slm[l, m] * p_l
                p_lm2 = p_lm1
                p_lm1 = p_l

    m_idx = np.arange(lmax + 1, dtype=np.float64)[:, None]
    cos_mlon = np.cos(m_idx * lon_rad[None, :])
    sin_mlon = np.sin(m_idx * lon_rad[None, :])
    return a_m.T @ cos_mlon + b_m.T @ sin_mlon


SH_NORMALIZATION_TAG = "4pi_geodesy_csphase1"


def synthesize_broquet_crustal_thickness(
    sh_path: Path = BROQUET_SH,
    cache_npz: Path = BROQUET_NPZ,
    lmax: int = 600,
    step_deg: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load provenance-verified cached 0.25 deg global crustal thickness grid (km)
    or synthesize it directly from Broquet et al. (2025) 4-pi geodesy-normalized
    spherical harmonic coefficients (csphase = +1, minimum-amplitude filter
    with half-degree 90 so degree RMS power is < 1e-13 km by l = 600).
    """
    if not sh_path.exists():
        raise FileNotFoundError(
            f"Missing Broquet et al. (2025) spherical harmonic model: {sh_path}"
        )

    src_sha256 = hashlib.sha256(sh_path.read_bytes()).hexdigest()

    if cache_npz.exists():
        data = np.load(cache_npz)
        if (
            "source_sha256" in data
            and str(data["source_sha256"]) == src_sha256
            and int(data["lmax"]) == lmax
            and np.isclose(float(data["step_deg"]), step_deg)
            and str(data["normalization"]) == SH_NORMALIZATION_TAG
        ):
            return (
                data["lats"].astype(np.float64),
                data["lons"].astype(np.float64),
                data["crust_km"].astype(np.float64),
            )

    clm = np.zeros((lmax + 1, lmax + 1), dtype=np.float64)
    slm = np.zeros((lmax + 1, lmax + 1), dtype=np.float64)
    with sh_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            deg = int(parts[0])
            if deg > lmax:
                break
            order = int(parts[1])
            clm[deg, order] = float(parts[2])
            slm[deg, order] = float(parts[3])

    if not np.isclose(clm[0, 0], 40.0, atol=1.0e-5):
        raise ValueError(f"Unexpected degree-0 crustal thickness C_00={clm[0, 0]} (expected 40.0 km)")

    lats = np.arange(-90.0, 90.0 + 0.5 * step_deg, step_deg, dtype=np.float64)
    lons = np.arange(-180.0, 180.0, step_deg, dtype=np.float64)
    crust_km = evaluate_4pi_spherical_harmonics(clm, slm, lats, lons)

    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz,
        lats=lats.astype(np.float32),
        lons=lons.astype(np.float32),
        crust_km=crust_km.astype(np.float32),
        source_sha256=np.array(src_sha256),
        lmax=np.array(lmax, dtype=np.int32),
        step_deg=np.array(step_deg, dtype=np.float64),
        normalization=np.array(SH_NORMALIZATION_TAG),
    )
    return lats, lons, crust_km


def load_all_datasets(verbose: bool = False) -> dict[str, np.ndarray]:
    """Load and numerically validate the four global lunar datasets."""
    if not LROC_TIF.exists():
        raise FileNotFoundError(f"Missing LROC WAC mosaic: {LROC_TIF}")
    if not LDEM_TIF.exists():
        raise FileNotFoundError(f"Missing LOLA elevation dataset: {LDEM_TIF}")
    if not THORIUM_DAT.exists():
        raise FileNotFoundError(f"Missing Lunar Prospector thorium dataset: {THORIUM_DAT}")

    lroc_rgb = np.asarray(Image.open(LROC_TIF), dtype=np.float32) / 255.0
    ldem_km = np.asarray(Image.open(LDEM_TIF), dtype=np.float32)
    ct_lats, ct_lons, crust_km = synthesize_broquet_crustal_thickness()
    thorium_ppm = (
        np.fromfile(THORIUM_DAT, dtype=">i2").reshape(360, 720).astype(np.float32) / 10.0
    )

    datasets = {
        "lroc_rgb": lroc_rgb,
        "ldem_km": ldem_km,
        "ct_lats": ct_lats,
        "ct_lons": ct_lons,
        "crust_km": crust_km,
        "thorium_ppm": thorium_ppm,
    }

    # Numerical integrity checks across all four primary grids
    for name in ("lroc_rgb", "ldem_km", "crust_km", "thorium_ppm"):
        arr = datasets[name]
        non_finite = int(np.count_nonzero(~np.isfinite(arr)))
        if non_finite != 0:
            raise ValueError(f"Dataset {name} contains {non_finite} non-finite values")
        if verbose:
            print(
                f"[DATA] {name:12s}: shape={arr.shape}, "
                f"min={np.min(arr):.4f}, max={np.max(arr):.4f}, "
                f"mean={np.mean(arr):.4f}, non-finite={non_finite}"
            )

    w_lat = np.cos(np.radians(ct_lats)).copy()
    w_lat[0] *= 0.5
    w_lat[-1] *= 0.5
    area_mean_crust = float(np.sum(crust_km * w_lat[:, None]) / (np.sum(w_lat) * ct_lons.size))
    if not np.isclose(area_mean_crust, 40.0, atol=0.05):
        raise ValueError(f"Area-weighted mean crustal thickness {area_mean_crust:.4f} km != 40.0 km")
    if verbose:
        print(f"[DATA] crust_km area-weighted global mean = {area_mean_crust:.6f} km")

    return datasets


# =============================================================================
# Orthographic Projection & Grid Sampling
# =============================================================================


def orthographic_latlon_grid(
    lon0_deg: float,
    n_px: int = 900,
    extent_lim: float = 1.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute (lat_deg, lon_deg, inside_mask, alpha_limb) on an (n_px x n_px)
    image grid spanning [-extent_lim, +extent_lim] for an orthographic view
    centered at (lat_0 = 0 deg, lon_0 = lon0_deg), lunar north upward,
    east-positive longitude.
    """
    xs = np.linspace(-extent_lim, extent_lim, n_px, dtype=np.float64)
    ys = np.linspace(extent_lim, -extent_lim, n_px, dtype=np.float64)
    x_grid, y_grid = np.meshgrid(xs, ys)
    r2 = x_grid * x_grid + y_grid * y_grid
    r = np.sqrt(r2)

    dx = 2.0 * extent_lim / float(n_px - 1)
    alpha = np.clip((1.0 - r) / dx + 0.5, 0.0, 1.0)
    inside = alpha > 0.0

    z_grid = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    lat_deg = np.degrees(np.arcsin(np.clip(y_grid, -1.0, 1.0)))
    lon_deg = ((lon0_deg + np.degrees(np.arctan2(x_grid, z_grid)) + 180.0) % 360.0) - 180.0
    return lat_deg, lon_deg, inside, alpha


def project_feature_xy(lat_deg: float, lon_deg: float, lon0_deg: float) -> tuple[float, float]:
    """Project (lat_deg, lon_deg) onto unit orthographic disk coordinates (X, Y)."""
    lat_r = np.radians(lat_deg)
    dlon_r = np.radians(lon_deg - lon0_deg)
    if np.cos(lat_r) * np.cos(dlon_r) < 0.0:
        raise ValueError(
            f"Feature ({lat_deg}, {lon_deg}) is on the hidden hemisphere for lon0={lon0_deg}"
        )
    x = float(np.cos(lat_r) * np.sin(dlon_r))
    y = float(np.sin(lat_r))
    return x, y


def sample_cylindrical_bilinear(
    grid: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    north_to_south: bool,
    pixel_registered: bool = True,
) -> np.ndarray:
    """
    Vectorized bilinear sampler on a global cylindrical grid spanning
    latitudes [-90, +90] and longitudes [-180, +180) with periodic longitude wrap.
    """
    n_lat, n_lon = grid.shape[0], grid.shape[1]

    if pixel_registered:
        dlat = 180.0 / float(n_lat)
        dlon = 360.0 / float(n_lon)
        if north_to_south:
            u_lat = (90.0 - 0.5 * dlat - lat_deg) / dlat
        else:
            u_lat = (lat_deg + 90.0 - 0.5 * dlat) / dlat
        u_lon = (lon_deg + 180.0 - 0.5 * dlon) / dlon
    else:
        dlat = 180.0 / float(n_lat - 1)
        dlon = 360.0 / float(n_lon)
        if north_to_south:
            u_lat = (90.0 - lat_deg) / dlat
        else:
            u_lat = (lat_deg + 90.0) / dlat
        u_lon = (lon_deg + 180.0) / dlon

    u_lat = np.clip(u_lat, 0.0, float(n_lat - 1) - 1.0e-7)
    i0 = np.floor(u_lat).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_lat - 1)
    wy = (u_lat - i0).astype(np.float32)

    j0_f = np.floor(u_lon)
    wx = (u_lon - j0_f).astype(np.float32)
    j0 = np.mod(j0_f.astype(np.int64), n_lon)
    j1 = np.mod(j0 + 1, n_lon)

    v00 = grid[i0, j0]
    v01 = grid[i0, j1]
    v10 = grid[i1, j0]
    v11 = grid[i1, j1]

    if grid.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]

    top = (1.0 - wx) * v00 + wx * v01
    bot = (1.0 - wx) * v10 + wx * v11
    return (1.0 - wy) * top + wy * bot


def sample_thorium_nearest(
    thorium_ppm: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> np.ndarray:
    """Preserve native 0.5 deg x 0.5 deg LP-GRS binning without sub-pixel sharpening."""
    n_lat, n_lon = thorium_ppm.shape
    row = np.clip(np.floor((lat_deg + 90.0) / 0.5).astype(np.int64), 0, n_lat - 1)
    col = np.mod(np.floor((lon_deg + 180.0) / 0.5).astype(np.int64), n_lon)
    return thorium_ppm[row, col]


def render_rgba_disk(
    rgb_or_scalar: np.ndarray,
    alpha_limb: np.ndarray,
    cmap: mcolors.Colormap | None = None,
    norm: mcolors.Normalize | None = None,
) -> np.ndarray:
    """Convert sampled disk array into an anti-aliased RGBA image."""
    if cmap is None:
        rgba = np.zeros((*alpha_limb.shape, 4), dtype=np.float32)
        rgba[..., :3] = np.clip(rgb_or_scalar, 0.0, 1.0)
        rgba[..., 3] = alpha_limb.astype(np.float32)
        return rgba

    assert norm is not None
    rgba = cmap(norm(rgb_or_scalar)).astype(np.float32)
    rgba[..., 3] = alpha_limb.astype(np.float32)
    return rgba


# =============================================================================
# Annotation & Shared 2x2 Landscape Canvas Builder
# =============================================================================


def add_leader_label(
    ax: plt.Axes,
    lat_deg: float,
    lon_deg: float,
    lon0_deg: float,
    text: str,
    xytext: tuple[float, float],
    ha: str,
    va: str = "center",
    elbow: tuple[float, float] | None = None,
) -> None:
    """
    Draw a delicate two-tone leader line (no arrowhead) from a lunar feature
    to an outside-limb label so underlying data remain unobscured.
    """
    x0, y0 = project_feature_xy(lat_deg, lon_deg, lon0_deg)
    xt, yt = xytext

    ax.plot(
        [x0],
        [y0],
        marker="o",
        markersize=3.6,
        markerfacecolor=NAVY,
        markeredgecolor=BG_WHITE,
        markeredgewidth=0.9,
        clip_on=False,
        zorder=7,
    )

    if elbow is not None:
        xs = [x0, elbow[0], xt]
        ys = [y0, elbow[1], yt]
    else:
        xs = [x0, xt]
        ys = [y0, yt]

    line = ax.plot(
        xs,
        ys,
        color=DARK_SLATE,
        linewidth=1.2,
        solid_capstyle="round",
        clip_on=False,
        zorder=6,
    )[0]
    line.set_path_effects(
        [pe.withStroke(linewidth=2.6, foreground=BG_WHITE, alpha=0.84)]
    )

    pad_x = 0.044 if ha == "left" else -0.044
    ax.text(
        xt + pad_x,
        yt,
        text,
        fontsize=18.6,
        fontweight="bold",
        color=DARK_SLATE,
        ha=ha,
        va=va,
        linespacing=1.16,
        clip_on=False,
        zorder=8,
    )


def _render_two_panel_landscape_figure(
    global_title: str,
    global_subtitle: str,
    panels: list[dict],
    png_path: Path,
    extent_lim: float = 1.02,
    dpi: int = 250,
) -> None:
    """
    Render a standardized 15.6 x 11.2 in (W/H = 1.393) 2-row x 2-column
    landscape figure with identical disk diameters and right-hand sidebars.
    """
    matplotlib.rcParams.update(
        {
            "text.usetex": False,
            "mathtext.fontset": "dejavusans",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#64748b",
            "axes.linewidth": 1.15,
        }
    )

    fig_w, fig_h = 15.6, 11.55
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=BG_WHITE)

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    # 1. Global Figure Title (29.5 pt bold) & Subtitle (24.0 pt italic)
    fig.text(
        0.50,
        0.966,
        global_title,
        fontsize=29.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        va="center",
    )
    fig.text(
        0.50,
        0.923,
        global_subtitle,
        fontsize=24.0,
        style="italic",
        color=MUTED_SLATE,
        ha="center",
        va="center",
    )

    # Identical horizontal column positions across both figures
    px, pw = 0.016, 0.968
    cx_near = 0.248
    cx_far = 0.584
    sidebar_div_x = 0.838

    # Exact circular disk geometry: ax_half_h in fig-height units, ax_half_w in fig-width units
    ax_half_h = 0.123
    ax_half_w = ax_half_h * (fig_h / fig_w)  # 0.0911 -> 2.79 in diameter

    # 2. Prominent Column Header Pills aligned over Near side & Far side
    col_hdr_y = 0.818
    col_hdr_h = 0.076
    col_pill_w = 0.312
    for cx, col_title, col_sub in [
        (cx_near, "Near side", "Centered at 0° lat, 0° lon"),
        (cx_far, "Far side", "Centered at 0° lat, 180° lon"),
    ]:
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (cx - col_pill_w / 2.0, col_hdr_y),
                col_pill_w,
                col_hdr_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor="#f1f5f9",
                edgecolor="#cbd5e1",
                linewidth=1.3,
                zorder=1,
            )
        )
        ax_bg.text(
            cx,
            col_hdr_y + col_hdr_h * 0.72,
            col_title,
            fontsize=23.2,
            fontweight="bold",
            color=NAVY,
            ha="center",
            va="center",
            zorder=2,
        )
        ax_bg.text(
            cx,
            col_hdr_y + col_hdr_h * 0.24,
            col_sub,
            fontsize=20.2,
            style="italic",
            color=SLATE,
            ha="center",
            va="center",
            zorder=2,
        )

    # 3. Two Panel Cards (A on top, B on bottom)
    top_first_card = 0.798
    h_card = 0.381
    gap_y = 0.020
    hbar_h = 0.095

    # Canonical badge geometry: title_x = badge_x + r_x + 0.0123
    r_x = 0.0142
    r_y = r_x * (fig_w / fig_h)

    for row_idx, pinfo in enumerate(panels):
        y_top = top_first_card - row_idx * (h_card + gap_y)
        y_card = y_top - h_card
        badge_mid_y = y_top - hbar_h / 2.0

        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, y_card),
                pw,
                h_card,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=1.4,
                zorder=1,
            )
        )
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, y_top - hbar_h),
                pw,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor=pinfo["bg_tint"],
                edgecolor=pinfo["bdr_col"],
                linewidth=1.25,
                zorder=2,
            )
        )

        badge_x = px + 0.024
        title_y = badge_mid_y + 0.020
        ax_bg.add_patch(
            patches.Ellipse(
                (badge_x, title_y),
                width=2.0 * r_x,
                height=2.0 * r_y,
                facecolor=pinfo["acc_col"],
                edgecolor="none",
                zorder=3,
            )
        )
        ax_bg.text(
            badge_x,
            title_y - 0.0006,
            pinfo["letter"],
            fontsize=19.8,
            fontweight="bold",
            color=BG_WHITE,
            ha="center",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            badge_x + r_x + 0.0123,
            title_y,
            pinfo["title"],
            fontsize=23.4,
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            px + 0.015,
            badge_mid_y - 0.023,
            pinfo["subtitle"],
            fontsize=21.6,
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )

        # Subtle vertical divider separating map pair from right quantitative sidebar
        body_h = h_card - hbar_h
        cy_disk = y_card + body_h / 2.0
        ax_bg.plot(
            [sidebar_div_x, sidebar_div_x],
            [y_card + 0.024, y_top - hbar_h - 0.024],
            color="#e2e8f0",
            linewidth=1.25,
            zorder=2,
        )

        ax_near = fig.add_axes(
            [cx_near - ax_half_w, cy_disk - ax_half_h, 2.0 * ax_half_w, 2.0 * ax_half_h],
            zorder=3,
        )
        ax_far = fig.add_axes(
            [cx_far - ax_half_w, cy_disk - ax_half_h, 2.0 * ax_half_w, 2.0 * ax_half_h],
            zorder=3,
        )

        for ax_d, rgba_img in [(ax_near, pinfo["rgba_near"]), (ax_far, pinfo["rgba_far"])]:
            ax_d.imshow(
                rgba_img,
                extent=[-extent_lim, extent_lim, -extent_lim, extent_lim],
                origin="upper",
                interpolation="bilinear",
                zorder=2,
            )
            ax_d.add_patch(
                patches.Circle(
                    (0.0, 0.0),
                    radius=1.0,
                    fill=False,
                    edgecolor=LIMB_COLOR,
                    linewidth=1.35,
                    zorder=5,
                )
            )
            ax_d.set_xlim(-extent_lim, extent_lim)
            ax_d.set_ylim(-extent_lim, extent_lim)
            ax_d.set_aspect("equal")
            ax_d.axis("off")

        # Apply feature annotations for this panel
        pinfo["annotate_fn"](ax_near, ax_far)

        # Right-hand sidebar: upright header + Mare coverage pills OR vertical colorbar
        sb_cx = 0.5 * (sidebar_div_x + px + pw)
        if pinfo["cbar"] is None:
            ax_bg.text(
                sb_cx,
                y_card + body_h * 0.84,
                "Mare basalt\ncoverage",
                fontsize=18.6,
                fontweight="bold",
                color=SLATE,
                ha="center",
                va="center",
                linespacing=1.15,
                zorder=3,
            )
            pill_w, pill_h = 0.118, 0.082
            for py_frac, side_lbl, pct_lbl, val_col in [
                (0.44, "Near side", "~32%", NAVY),
                (0.10, "Far side", "~1.6%", MUTED_SLATE),
            ]:
                py = y_card + body_h * py_frac
                ax_bg.add_patch(
                    patches.FancyBboxPatch(
                        (sb_cx - pill_w / 2.0, py),
                        pill_w,
                        pill_h,
                        boxstyle="round,pad=0.0,rounding_size=0.010",
                        facecolor=BG_WHITE,
                        edgecolor="#cbd5e1",
                        linewidth=1.2,
                        zorder=3,
                    )
                )
                ax_bg.text(
                    sb_cx,
                    py + pill_h * 0.68,
                    side_lbl,
                    fontsize=17.0,
                    fontweight="bold",
                    color=MUTED_SLATE,
                    ha="center",
                    va="center",
                    zorder=4,
                )
                ax_bg.text(
                    sb_cx,
                    py + pill_h * 0.28,
                    pct_lbl,
                    fontsize=20.2,
                    fontweight="bold",
                    color=val_col,
                    ha="center",
                    va="center",
                    zorder=4,
                )
        else:
            cb_cfg = pinfo["cbar"]
            ax_bg.text(
                sb_cx,
                y_card + body_h * 0.85,
                cb_cfg["header"],
                fontsize=18.6,
                fontweight="bold",
                color=SLATE,
                ha="center",
                va="center",
                linespacing=1.15,
                zorder=3,
            )
            cbar_w = 0.017
            cbar_x = sb_cx - 0.025
            cbar_y = y_card + body_h * 0.08
            cbar_h = body_h * 0.63
            cax = fig.add_axes([cbar_x, cbar_y, cbar_w, cbar_h], zorder=4)

            cb_kwargs = {
                "cmap": cb_cfg["cmap"],
                "norm": cb_cfg["norm"],
                "orientation": "vertical",
            }
            if cb_cfg.get("extend"):
                cb_kwargs["extend"] = cb_cfg["extend"]
                cb_kwargs["extendfrac"] = 0.06

            cb = ColorbarBase(cax, **cb_kwargs)
            cb.outline.set_edgecolor("#64748b")
            cb.outline.set_linewidth(1.15)
            cax.yaxis.set_major_locator(FixedLocator(cb_cfg["ticks"]))
            cax.yaxis.set_major_formatter(FixedFormatter(cb_cfg["tick_labels"]))
            cax.tick_params(
                axis="y",
                which="major",
                labelsize=17.8,
                labelcolor=DARK_SLATE,
                length=5.0,
                width=1.15,
                color="#64748b",
                pad=5.0,
            )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    print(f"[OK] Saved {png_path} ({int(fig_w * dpi)} x {int(fig_h * dpi)} px, W/H = {fig_w/fig_h:.2f})")


# =============================================================================
# Public Entry Points
# =============================================================================


def create_figures(
    fig01_path: Path = OUTPUT_FIG01_PNG,
    fig02_path: Path = OUTPUT_FIG02_PNG,
    n_disk_px: int = 900,
    dpi: int = 250,
) -> None:
    """Render both landscape figures (Figure 1 and Figure 2) to PNG."""
    datasets = load_all_datasets(verbose=True)

    extent_lim = 1.02
    near_lat, near_lon, _, near_alpha = orthographic_latlon_grid(
        lon0_deg=0.0, n_px=n_disk_px, extent_lim=extent_lim
    )
    far_lat, far_lon, _, far_alpha = orthographic_latlon_grid(
        lon0_deg=180.0, n_px=n_disk_px, extent_lim=extent_lim
    )

    cmap_topo = matplotlib.colormaps["RdBu_r"]
    norm_topo = mcolors.Normalize(vmin=-10.0, vmax=10.0)

    cmap_crust = matplotlib.colormaps["viridis"]
    norm_crust = mcolors.Normalize(vmin=0.0, vmax=80.0)

    cmap_th = matplotlib.colormaps["inferno"]
    norm_th = mcolors.Normalize(vmin=0.0, vmax=12.0)

    # ---- Figure 1 annotation callbacks ----
    def annotate_surface(ax_near: plt.Axes, ax_far: plt.Axes) -> None:
        add_leader_label(
            ax_near, 33.0, -16.0, 0.0, "Mare Imbrium", (-1.04, 0.82), "right", elbow=(-0.60, 0.82)
        )
        add_leader_label(
            ax_near, 18.0, -57.0, 0.0, "Oceanus\nProcellarum", (-1.11, 0.24), "right"
        )
        add_leader_label(
            ax_near, 17.0, 59.0, 0.0, "Mare\nCrisium", (1.11, 0.22), "left"
        )
        add_leader_label(
            ax_far, 27.0, 148.0, 180.0, "Mare\nMoscoviense", (-0.82, 0.82), "right", elbow=(-0.56, 0.82)
        )
        add_leader_label(
            ax_far, -53.0, -169.0, 180.0, "South Pole–Aitken\nbasin", (0.84, -0.81), "left"
        )

    def annotate_topo(ax_near: plt.Axes, ax_far: plt.Axes) -> None:
        add_leader_label(
            ax_near, 33.0, -16.0, 0.0, "Mare Imbrium", (-1.04, 0.80), "right", elbow=(-0.60, 0.80)
        )
        add_leader_label(
            ax_far, -53.0, -169.0, 180.0, "South Pole–Aitken\nbasin", (0.84, -0.81), "left"
        )

    # ---- Figure 2 annotation callbacks ----
    def annotate_crust(ax_near: plt.Axes, ax_far: plt.Axes) -> None:
        add_leader_label(
            ax_near, 18.0, -57.0, 0.0, "Oceanus\nProcellarum", (-1.11, 0.24), "right"
        )
        add_leader_label(
            ax_far, 5.0, -135.0, 180.0, "Far-side\nhighlands", (1.11, 0.22), "left"
        )
        add_leader_label(
            ax_far, -53.0, -169.0, 180.0, "South Pole–Aitken\nbasin", (0.84, -0.81), "left"
        )

    def annotate_thorium(ax_near: plt.Axes, ax_far: plt.Axes) -> None:
        add_leader_label(
            ax_near, 33.0, -16.0, 0.0, "Mare Imbrium", (-1.04, 0.82), "right", elbow=(-0.60, 0.82)
        )
        add_leader_label(
            ax_near, 18.0, -57.0, 0.0, "Oceanus\nProcellarum", (-1.11, 0.24), "right"
        )
        add_leader_label(
            ax_near, 17.0, 59.0, 0.0, "Mare\nCrisium", (1.11, 0.22), "left"
        )
        add_leader_label(
            ax_far, -53.0, -169.0, 180.0, "South Pole–Aitken\nbasin", (0.84, -0.81), "left"
        )

    fig01_panels = [
        {
            "letter": "A",
            "title": "Surface appearance",
            "subtitle": "LROC WAC mosaic (NASA SVS, 2019)",
            "acc_col": "#334155",
            "bg_tint": "#f1f5f9",
            "bdr_col": "#cbd5e1",
            "rgba_near": render_rgba_disk(
                sample_cylindrical_bilinear(
                    datasets["lroc_rgb"], near_lat, near_lon, north_to_south=True, pixel_registered=True
                ),
                near_alpha,
            ),
            "rgba_far": render_rgba_disk(
                sample_cylindrical_bilinear(
                    datasets["lroc_rgb"], far_lat, far_lon, north_to_south=True, pixel_registered=True
                ),
                far_alpha,
            ),
            "annotate_fn": annotate_surface,
            "cbar": None,
        },
        {
            "letter": "B",
            "title": "Topography",
            "subtitle": "LOLA surface elevation relative to a 1,737.4 km reference sphere (NASA SVS, 2019)",
            "acc_col": "#0369a1",
            "bg_tint": "#f0f9ff",
            "bdr_col": "#bae6fd",
            "rgba_near": render_rgba_disk(
                sample_cylindrical_bilinear(
                    datasets["ldem_km"], near_lat, near_lon, north_to_south=True, pixel_registered=True
                ),
                near_alpha,
                cmap=cmap_topo,
                norm=norm_topo,
            ),
            "rgba_far": render_rgba_disk(
                sample_cylindrical_bilinear(
                    datasets["ldem_km"], far_lat, far_lon, north_to_south=True, pixel_registered=True
                ),
                far_alpha,
                cmap=cmap_topo,
                norm=norm_topo,
            ),
            "annotate_fn": annotate_topo,
            "cbar": {
                "cmap": cmap_topo,
                "norm": norm_topo,
                "ticks": [-10, -5, 0, 5, 10],
                "tick_labels": ["−10", "−5", "0", "+5", "+10"],
                "header": "Elevation\n(km)",
                "extend": "max",
            },
        },
    ]

    fig02_panels = [
        {
            "letter": "A",
            "title": "Crustal thickness",
            "subtitle": "GRAIL-derived crustal thickness model (Broquet et al., 2025)",
            "acc_col": "#0f766e",
            "bg_tint": "#f0fdfa",
            "bdr_col": "#99f6e4",
            "rgba_near": render_rgba_disk(
                sample_cylindrical_bilinear(
                    datasets["crust_km"], near_lat, near_lon, north_to_south=False, pixel_registered=False
                ),
                near_alpha,
                cmap=cmap_crust,
                norm=norm_crust,
            ),
            "rgba_far": render_rgba_disk(
                sample_cylindrical_bilinear(
                    datasets["crust_km"], far_lat, far_lon, north_to_south=False, pixel_registered=False
                ),
                far_alpha,
                cmap=cmap_crust,
                norm=norm_crust,
            ),
            "annotate_fn": annotate_crust,
            "cbar": {
                "cmap": cmap_crust,
                "norm": norm_crust,
                "ticks": [0, 20, 40, 60, 80],
                "tick_labels": ["0", "20", "40", "60", "80"],
                "header": "Crustal\nthickness (km)",
            },
        },
        {
            "letter": "B",
            "title": "Surface thorium abundance",
            "subtitle": "Lunar Prospector gamma-ray spectroscopy data (Lawrence et al., 2003)",
            "acc_col": "#c2410c",
            "bg_tint": "#fffbeb",
            "bdr_col": "#fde68a",
            "rgba_near": render_rgba_disk(
                sample_thorium_nearest(datasets["thorium_ppm"], near_lat, near_lon),
                near_alpha,
                cmap=cmap_th,
                norm=norm_th,
            ),
            "rgba_far": render_rgba_disk(
                sample_thorium_nearest(datasets["thorium_ppm"], far_lat, far_lon),
                far_alpha,
                cmap=cmap_th,
                norm=norm_th,
            ),
            "annotate_fn": annotate_thorium,
            "cbar": {
                "cmap": cmap_th,
                "norm": norm_th,
                "ticks": [0, 2, 4, 6, 8, 10, 12],
                "tick_labels": ["0", "2", "4", "6", "8", "10", "12"],
                "header": "Thorium\n(ppm)",
                "extend": "max",
            },
        },
    ]

    _render_two_panel_landscape_figure(
        global_title="Lunar Surface Appearance and Topography",
        global_subtitle="Near-side and far-side comparison of volcanic plains and surface elevation",
        panels=fig01_panels,
        png_path=fig01_path,
        extent_lim=extent_lim,
        dpi=dpi,
    )

    _render_two_panel_landscape_figure(
        global_title="Lunar Crustal Thickness and Thorium Abundance",
        global_subtitle="Near-side and far-side comparison of crustal structure and thorium enrichment",
        panels=fig02_panels,
        png_path=fig02_path,
        extent_lim=extent_lim,
        dpi=dpi,
    )


if __name__ == "__main__":
    create_figures()
