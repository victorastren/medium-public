"""Shared publication card layout and canonical typography helper for Phase 2 figures."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import matplotlib
from matplotlib.artist import Artist
import matplotlib.axes
import matplotlib.figure
import matplotlib.patches as patches
import matplotlib.pyplot as plt

# Palette matching Phase 1 & workspace publication standard
BG_WHITE = "#ffffff"
CARD_BG = "#f8fafc"
CARD_BORDER = "#cbd5e1"
NAVY = "#0f172a"
DARK_SLATE = "#1e293b"
SLATE = "#334155"
MUTED_SLATE = "#475569"
GRID_COLOR = "#e2e8f0"

BLUE_MAIN = "#2563eb"
BLUE_BG = "#eff6ff"
BLUE_BORDER = "#93c5fd"

TEAL_MAIN = "#0d9488"
TEAL_BG = "#f0fdfa"
TEAL_BORDER = "#5eead4"

ORANGE_MAIN = "#ea580c"
ORANGE_BG = "#fff7ed"
ORANGE_BORDER = "#fdba74"

PURPLE_MAIN = "#7c3aed"
PURPLE_BG = "#f5f3ff"
PURPLE_BORDER = "#c4b5fd"

RED_ACCENT = "#dc2626"
AMBER_ACCENT = "#d97706"
GREEN_ACCENT = "#059669"

ACCENT_THEMES: dict[str, tuple[str, str, str]] = {
    "blue": (BLUE_MAIN, BLUE_BG, BLUE_BORDER),
    "teal": (TEAL_MAIN, TEAL_BG, TEAL_BORDER),
    "orange": (ORANGE_MAIN, ORANGE_BG, ORANGE_BORDER),
    "purple": (PURPLE_MAIN, PURPLE_BG, PURPLE_BORDER),
}

SESSION_COLORS: dict[str, str] = {
    "S3": "#0d9488",     # 117.9 m3/s (teal)
    "S1": "#2563eb",     # 220.7 m3/s (royal blue)
    "S4": "#7c3aed",     # 227.8 m3/s (purple)
    "S2": "#ea580c",     # 331.7 m3/s (orange)
    "S4Bis": "#d97706",  # 332.3 m3/s (amber)
    "S2Bis": "#dc2626",  # 432.8 m3/s (crimson)
}


@dataclass(frozen=True)
class PanelSpec:
    """Specification for one publication card panel."""

    letter: str
    title: str
    subtitle: str
    theme: str = "blue"


def apply_publication_rcparams() -> None:
    """Configure DejaVu Sans typography and clean axis defaults."""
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


def style_data_axes(
    ax: matplotlib.axes.Axes,
    xlabel: str,
    ylabel: str,
    *,
    xlabel_pt: float = 19.8,
    ylabel_pt: float = 19.0,
    tick_pt: float = 17.2,
) -> None:
    """Apply canonical axis label, tick, spine, and grid styling."""
    ax.set_facecolor(BG_WHITE)
    ax.grid(True, color=GRID_COLOR, linewidth=1.0, zorder=1)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=xlabel_pt, fontweight="bold", color=SLATE, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=ylabel_pt, fontweight="bold", color=SLATE, labelpad=8)
    ax.tick_params(axis="both", labelsize=tick_pt, colors=DARK_SLATE, length=5, width=1.2)
    for spine in ax.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(1.25)


def create_two_panel_card_figure(
    global_title: str,
    global_subtitle: str,
    panels: tuple[PanelSpec, PanelSpec],
    *,
    has_bottom_legend: bool = True,
    left_pad: float = 0.068,
    right_pad: float = 0.022,
    bottom_pad: float = 0.108,
    top_pad: float = 0.175,
) -> tuple[matplotlib.figure.Figure, list[matplotlib.axes.Axes]]:
    """Create a 16:9 (15.6 x 8.775 in, 300 dpi) two-panel publication card figure."""
    apply_publication_rcparams()
    fig_w, fig_h = 15.6, 8.775
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    fig.text(0.50, 0.952, global_title, fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.50, 0.892, global_subtitle, fontsize=24.0, style="italic", color=MUTED_SLATE, ha="center", va="center")

    ax_bg = fig.add_axes((0.0, 0.0, 1.0, 1.0), zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    x_positions = (0.014, 0.508)
    card_w = 0.478
    y_card = 0.095 if has_bottom_legend else 0.030
    card_h = 0.838 - y_card
    hbar_h = 0.140

    r_x = 0.0135
    r_y = r_x * (fig_w / fig_h)
    axes_list: list[matplotlib.axes.Axes] = []

    for px, pspec in zip(x_positions, panels):
        acc_col, bg_tint, bdr_col = ACCENT_THEMES.get(pspec.theme, ACCENT_THEMES["blue"])
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, y_card),
                card_w,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=1.4,
                zorder=1,
            )
        )
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, y_card + card_h - hbar_h),
                card_w,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor=bg_tint,
                edgecolor=bdr_col,
                linewidth=1.25,
                zorder=2,
            )
        )

        hbar_mid_y = y_card + card_h - 0.5 * hbar_h
        badge_x = px + 0.024
        title_y = hbar_mid_y + 0.028
        sub_y = hbar_mid_y - 0.030
        title_x = badge_x + r_x + 0.0123  # Exact 0.0123 figure-width icon-to-title gap!

        ax_bg.add_patch(
            patches.Ellipse(
                (badge_x, title_y),
                width=2.0 * r_x,
                height=2.0 * r_y,
                facecolor=acc_col,
                edgecolor="none",
                zorder=3,
            )
        )
        ax_bg.text(
            badge_x,
            title_y - 0.001,
            pspec.letter,
            fontsize=19.6,
            fontweight="bold",
            color=BG_WHITE,
            ha="center",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            title_x,
            title_y,
            pspec.title,
            fontsize=22.0,
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            title_x,
            sub_y,
            pspec.subtitle,
            fontsize=21.2,
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )

        ax = fig.add_axes(
            (
                px + left_pad,
                y_card + bottom_pad,
                card_w - left_pad - right_pad,
                card_h - bottom_pad - top_pad,
            ),
            zorder=5,
        )
        axes_list.append(ax)

    return fig, axes_list


def create_four_panel_card_figure(
    global_title: str,
    global_subtitle: str,
    panels: tuple[PanelSpec, PanelSpec, PanelSpec, PanelSpec],
    *,
    has_bottom_legend: bool = True,
    left_pad: float = 0.068,
    right_pad: float = 0.022,
    bottom_pad: float = 0.064,
    top_pad: float = 0.104,
) -> tuple[matplotlib.figure.Figure, list[matplotlib.axes.Axes]]:
    """Create a 2x2 (15.6 x 15.0 in, 300 dpi) four-panel publication card figure."""
    apply_publication_rcparams()
    fig_w, fig_h = 15.6, 15.0
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor=BG_WHITE)

    fig.text(0.50, 0.966, global_title, fontsize=29.5, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.50, 0.928, global_subtitle, fontsize=24.0, style="italic", color=MUTED_SLATE, ha="center", va="center")

    ax_bg = fig.add_axes((0.0, 0.0, 1.0, 1.0), zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    x_left, x_right, card_w = 0.014, 0.508, 0.478
    if has_bottom_legend:
        y_bot = 0.068
        card_h = 0.398
        y_top = 0.486
    else:
        y_bot = 0.022
        card_h = 0.418
        y_top = 0.478
    hbar_h = 0.084

    coords = [(x_left, y_top), (x_right, y_top), (x_left, y_bot), (x_right, y_bot)]
    r_x = 0.0135
    r_y = r_x * (fig_w / fig_h)
    axes_list: list[matplotlib.axes.Axes] = []

    for (px, py), pspec in zip(coords, panels):
        acc_col, bg_tint, bdr_col = ACCENT_THEMES.get(pspec.theme, ACCENT_THEMES["blue"])
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, py),
                card_w,
                card_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor=CARD_BG,
                edgecolor=CARD_BORDER,
                linewidth=1.4,
                zorder=1,
            )
        )
        ax_bg.add_patch(
            patches.FancyBboxPatch(
                (px, py + card_h - hbar_h),
                card_w,
                hbar_h,
                boxstyle="round,pad=0.0,rounding_size=0.014",
                facecolor=bg_tint,
                edgecolor=bdr_col,
                linewidth=1.25,
                zorder=2,
            )
        )

        hbar_mid_y = py + card_h - 0.5 * hbar_h
        badge_x = px + 0.024
        title_y = hbar_mid_y + 0.0165
        sub_y = hbar_mid_y - 0.0185
        title_x = badge_x + r_x + 0.0123  # Exact 0.0123 figure-width icon-to-title gap!

        ax_bg.add_patch(
            patches.Ellipse(
                (badge_x, title_y),
                width=2.0 * r_x,
                height=2.0 * r_y,
                facecolor=acc_col,
                edgecolor="none",
                zorder=3,
            )
        )
        ax_bg.text(
            badge_x,
            title_y - 0.0006,
            pspec.letter,
            fontsize=19.6,
            fontweight="bold",
            color=BG_WHITE,
            ha="center",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            title_x,
            title_y,
            pspec.title,
            fontsize=22.0,
            fontweight="bold",
            color=NAVY,
            ha="left",
            va="center",
            zorder=4,
        )
        ax_bg.text(
            title_x,
            sub_y,
            pspec.subtitle,
            fontsize=21.2,
            style="italic",
            color=SLATE,
            ha="left",
            va="center",
            zorder=4,
        )

        ax = fig.add_axes(
            (
                px + left_pad,
                py + bottom_pad,
                card_w - left_pad - right_pad,
                card_h - bottom_pad - top_pad,
            ),
            zorder=5,
        )
        axes_list.append(ax)

    return fig, axes_list


def add_shared_bottom_legend(
    fig: matplotlib.figure.Figure,
    handles: Sequence[Artist],
    labels: Sequence[str],
    *,
    ncol: int = 4,
    bbox_y: float = 0.008,
    fontsize: float = 19.2,
) -> None:
    """Place canonical bold NAVY bottom legend."""
    leg = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.50, bbox_y),
        ncol=ncol,
        frameon=False,
        prop={"size": fontsize, "weight": "bold"},
        handlelength=2.2,
        columnspacing=1.8,
        handletextpad=0.6,
    )
    for txt in leg.get_texts():
        txt.set_color(NAVY)

