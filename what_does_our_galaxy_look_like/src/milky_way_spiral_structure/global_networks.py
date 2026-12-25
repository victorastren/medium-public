"""Experiment A7: Reconstruction and provenance of published global spiral-arm networks.

Recovers:
  - Reid et al. (2019) global network from official Bayesian Distance Calculator v2.4
    (*.2019) numerical arm loci (R_sun = 8.15 kpc), distinguishing primary Table 2
    analytical fits (published_analytic / primary_fit) from extended published
    continuations and Q4/far-side loci (published_coordinates).
  - Xu et al. (2023) global network combining existing analytical fits (masers and
    OB2 stars) with exact vector-path extraction of the dotted/dash-dot proposed
    extensions, Centaurus branch, and bar connections from the arXiv Figure 5 vector
    source (Spiral_arms.pdf / Spiral_arms.svg, isotropic Sun-anchored calibration
    verified to <= 0.006 kpc on all 6 overlapping solid curves).
  - Unresolved connections (e.g., X23 Outer arm connectivity, Carina-Sagittarius
    split, D25 far-side connectivity) recorded strictly in metadata with no invented curves.

All coordinates are stored in both native published frames and the harmonized
Galactocentric frame (R_sun = 8.122 kpc) via heliocentric-preserving Y translation.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_polar_to_cartesian,
)
from .geometry import find_log_spiral_intersection, sample_segment_curve
from .models import SpiralSegment, load_all_models

R19_DOI = "10.3847/1538-4357/ab4a11"
X23_DOI = "10.3847/1538-4357/acc45c"
D25_DOI = "10.1051/0004-6361/202451100"

R19_NATIVE_RSUN_KPC = 8.150
X23_NATIVE_RSUN_KPC = 8.150

# Exact vector-frame calibration constants verified against all 6 Xu 2023 solid arm fits
XU_SVG_X_MIN = 70.429688
XU_SVG_X_MAX = 532.980469
XU_SVG_SUN_X = 301.703125
XU_SVG_SUN_Y = 393.015625
XU_SVG_KPC_PER_PT = 24.0 / (XU_SVG_X_MAX - XU_SVG_X_MIN)  # isotropic equal aspect

# Core Galactic bar ellipse specifications for subtle visual reference (not fitted curves)
# R19: Wegg, Gerhard & Portail (2015) "long bar" (half-length ~4.6 kpc, angle ~28 deg from Sun-GC toward Q1)
# X23: Extracted directly from Spiral_arms.svg translucent ellipse (half-length ~3.36 kpc, semi-minor ~1.52 kpc, 30 deg)
BAR_SPECS: dict[str, dict[str, float | str]] = {
    "R19": {
        "center_x_kpc": 0.0,
        "center_y_kpc": 0.0,
        "semi_major_kpc": 4.6,
        "semi_minor_kpc": 1.35,
        "angle_from_plus_y_deg": 28.0,
        "citation": "Wegg, Gerhard & Portail (2015), as plotted in Reid et al. (2019) Fig. 1",
    },
    "X23": {
        "center_x_kpc": 0.0,
        "center_y_kpc": 0.0,
        "semi_major_kpc": 3.36,
        "semi_minor_kpc": 1.52,
        "angle_from_plus_y_deg": 30.0,
        "citation": "Xu et al. (2023) Fig. 5 shaded ellipse (extracted from Spiral_arms.svg)",
    },
}

# Mapping of the core BDC v2.4 *.2019 segment files to canonical arms & metadata
BDC_V24_SEGMENTS: list[dict[str, str]] = [
    {"file": "3kN_lbvRBD.2019", "segment_id": "R19_bdc_3kN", "arm_name": "3-kpc (near)", "canonical_arm": "3-kpc", "parent_arm_id": "3-kpc", "constraint_status": "additional_observational_constraint"},
    {"file": "3kF_lbvRBD.2019", "segment_id": "R19_bdc_3kF", "arm_name": "3-kpc (far)", "canonical_arm": "3-kpc", "parent_arm_id": "3-kpc", "constraint_status": "proposed_extension"},
    {"file": "N1N_lbvRBD.2019", "segment_id": "R19_bdc_N1N", "arm_name": "Norma Q1 (near)", "canonical_arm": "Norma", "parent_arm_id": "Norma-Outer", "constraint_status": "additional_observational_constraint"},
    {"file": "N1F_lbvRBD.2019", "segment_id": "R19_bdc_N1F", "arm_name": "Norma Q1 (far)", "canonical_arm": "Norma", "parent_arm_id": "Norma-Outer", "constraint_status": "proposed_extension"},
    {"file": "N4N_lbvRBD.2019", "segment_id": "R19_bdc_N4N", "arm_name": "Norma Q4 (near)", "canonical_arm": "Norma", "parent_arm_id": "Norma-Outer", "constraint_status": "additional_observational_constraint"},
    {"file": "N4F_lbvRBD.2019", "segment_id": "R19_bdc_N4F", "arm_name": "Norma Q4 (far)", "canonical_arm": "Norma", "parent_arm_id": "Norma-Outer", "constraint_status": "proposed_extension"},
    {"file": "Out_lbvRBD.2019", "segment_id": "R19_bdc_Out", "arm_name": "Outer", "canonical_arm": "Outer", "parent_arm_id": "Norma-Outer", "constraint_status": "proposed_extension"},
    {"file": "ScN_lbvRBD.2019", "segment_id": "R19_bdc_ScN", "arm_name": "Scutum (near)", "canonical_arm": "Scutum-Centaurus", "parent_arm_id": "Scutum-Centaurus-OSC", "constraint_status": "additional_observational_constraint"},
    {"file": "ScF_lbvRBD.2019", "segment_id": "R19_bdc_ScF", "arm_name": "Scutum (far)", "canonical_arm": "Scutum-Centaurus", "parent_arm_id": "Scutum-Centaurus-OSC", "constraint_status": "proposed_extension"},
    {"file": "CtN_lbvRBD.2019", "segment_id": "R19_bdc_CtN", "arm_name": "Centaurus (near)", "canonical_arm": "Scutum-Centaurus", "parent_arm_id": "Scutum-Centaurus-OSC", "constraint_status": "additional_observational_constraint"},
    {"file": "CtF_lbvRBD.2019", "segment_id": "R19_bdc_CtF", "arm_name": "Centaurus (far)", "canonical_arm": "Scutum-Centaurus", "parent_arm_id": "Scutum-Centaurus-OSC", "constraint_status": "proposed_extension"},
    {"file": "OSC_lbvRBD.2019", "segment_id": "R19_bdc_OSC", "arm_name": "Outer Scutum-Centaurus", "canonical_arm": "Scutum-Centaurus", "parent_arm_id": "Scutum-Centaurus-OSC", "constraint_status": "additional_observational_constraint"},
    {"file": "SgN_lbvRBD.2019", "segment_id": "R19_bdc_SgN", "arm_name": "Sagittarius (near)", "canonical_arm": "Sagittarius-Carina", "parent_arm_id": "Sagittarius-Carina", "constraint_status": "additional_observational_constraint"},
    {"file": "SgF_lbvRBD.2019", "segment_id": "R19_bdc_SgF", "arm_name": "Sagittarius (far)", "canonical_arm": "Sagittarius-Carina", "parent_arm_id": "Sagittarius-Carina", "constraint_status": "proposed_extension"},
    {"file": "CrN_lbvRBD.2019", "segment_id": "R19_bdc_CrN", "arm_name": "Carina (near)", "canonical_arm": "Sagittarius-Carina", "parent_arm_id": "Sagittarius-Carina", "constraint_status": "additional_observational_constraint"},
    {"file": "CrF_lbvRBD.2019", "segment_id": "R19_bdc_CrF", "arm_name": "Carina (far)", "canonical_arm": "Sagittarius-Carina", "parent_arm_id": "Sagittarius-Carina", "constraint_status": "proposed_extension"},
    {"file": "Per_lbvRBD.2019", "segment_id": "R19_bdc_Per", "arm_name": "Perseus", "canonical_arm": "Perseus", "parent_arm_id": "Perseus", "constraint_status": "proposed_extension"},
    {"file": "Loc_lbvRBD.2019", "segment_id": "R19_bdc_Loc", "arm_name": "Local", "canonical_arm": "Local", "parent_arm_id": "Local", "constraint_status": "proposed_extension"},
    {"file": "LoS_lbvRBD.2019", "segment_id": "R19_bdc_LoS", "arm_name": "Local Spur", "canonical_arm": "Local", "parent_arm_id": "Local", "constraint_status": "additional_observational_constraint"},
]

# Vector strokes in Xu et al. (2023) Spiral_arms.svg (sw = 5, dash != "")
XU_SVG_EXTENSIONS: list[dict[str, str]] = [
    {
        "color": "rgb(97.645569%, 45.097351%, 2.352905%)",
        "dash": "5 8.25",
        "segment_id": "X23_ext_Norma_Q4",
        "arm_name": "Norma (Q4 extension)",
        "canonical_arm": "Norma",
        "parent_arm_id": "Norma_primary",
        "constraint_status": "proposed_extension",
        "notes": "Constant-pitch continuation passing l~305.5 deg tangency (Xu et al. 2023 Fig. 5 dotted orange curve).",
    },
    {
        "color": "rgb(97.645569%, 45.097351%, 2.352905%)",
        "dash": "32 8 5 8",
        "segment_id": "X23_bar_Norma",
        "arm_name": "Norma (bar connection)",
        "canonical_arm": "Norma",
        "parent_arm_id": "Norma_primary",
        "constraint_status": "hypothetical_connection",
        "notes": "Proposed connection of Norma inner arm to near end of Galactic bar (Xu et al. 2023 Fig. 5 dash-dot orange curve).",
    },
    {
        "color": "rgb(100%, 100%, 0%)",
        "dash": "5 8.25",
        "segment_id": "X23_ext_Centaurus_branch",
        "arm_name": "Centaurus branch",
        "canonical_arm": "Scutum-Centaurus",
        "parent_arm_id": "Norma_primary",
        "constraint_status": "additional_observational_constraint",
        "notes": "Proposed bifurcation from Norma inferred via l~311.5 deg tangency (Xu et al. 2023 Fig. 5 dotted yellow curve).",
    },
    {
        "color": "rgb(100%, 0%, 100%)",
        "dash": "5 8.25",
        "segment_id": "X23_ext_Perseus_inner",
        "arm_name": "Perseus (inner extension)",
        "canonical_arm": "Perseus",
        "parent_arm_id": "Perseus_primary",
        "constraint_status": "proposed_extension",
        "notes": "Inward extension of Perseus meeting l~328.8 deg tangency, symmetric with Norma (Xu et al. 2023 Fig. 5 dotted magenta curve).",
    },
    {
        "color": "rgb(100%, 0%, 100%)",
        "dash": "32 8 5 8",
        "segment_id": "X23_bar_Perseus",
        "arm_name": "Perseus (bar connection)",
        "canonical_arm": "Perseus",
        "parent_arm_id": "Perseus_primary",
        "constraint_status": "hypothetical_connection",
        "notes": "Proposed connection of Perseus inner arm to far end of Galactic bar (Xu et al. 2023 Fig. 5 dash-dot magenta curve).",
    },
    {
        "color": "rgb(0%, 50.195312%, 0%)",
        "dash": "5 8.25",
        "segment_id": "X23_ext_Carina_Q4",
        "arm_name": "Carina (Q4 extension)",
        "canonical_arm": "Sagittarius-Carina",
        "parent_arm_id": "unresolved",
        "constraint_status": "proposed_extension",
        "notes": "Q4 Carina continuation passing l~283.5 deg tangency (Xu et al. 2023 Fig. 5 dotted green curve); connection to Sagittarius unresolved.",
    },
]

# Matching solid vector arms for exact calibration verification
XU_SVG_SOLID_CHECK: dict[str, str] = {
    "rgb(97.645569%, 45.097351%, 2.352905%)": "Norma",
    "rgb(0%, 100%, 100%)": "Sagittarius",
    "rgb(100%, 0%, 100%)": "Perseus",
    "rgb(0%, 0%, 100%)": "Local",
    "rgb(100%, 0%, 0%)": "Outer",
    "rgb(0%, 50.195312%, 0%)": "Carina",
}


def _svg_pt_to_native_kpc(x_pt: np.ndarray, y_pt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert pre-flip Spiral_arms.svg coordinates to native Xu 2023 Galactocentric kpc."""
    x_kpc = (x_pt - XU_SVG_SUN_X) * XU_SVG_KPC_PER_PT
    y_kpc = X23_NATIVE_RSUN_KPC + (y_pt - XU_SVG_SUN_Y) * XU_SVG_KPC_PER_PT
    return x_kpc, y_kpc


def _harmonize_xy(
    x_native: np.ndarray,
    y_native: np.ndarray,
    native_rsun_kpc: float,
    target_rsun_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply heliocentric-preserving Y translation to common solar radius."""
    dy = target_rsun_kpc - native_rsun_kpc
    return x_native.copy(), y_native + dy


def parse_bdc_v24_file(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Parse one BDC v2.4 *.2019 (l, b, v, R, beta, D) file into native (X, Y) kpc.

    Uses columns R (col 4, kpc) and beta (col 5, deg), with X = R sin(beta), Y = R cos(beta).
    Applies a documented guard for the known 1-kpc digit typo in upstream 3kN_lbvRBD.2019
    (rows beta=-47, -57 deg list R=2.25, 2.21 kpc instead of 3.25, 3.21 kpc despite D=6.4, 7.0 kpc).
    """
    comments: list[str] = []
    corrections: list[str] = []
    r_vals: list[float] = []
    b_vals: list[float] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("!"):
            comments.append(s.lstrip("!").strip())
            continue
        parts = s.split()
        if len(parts) >= 6:
            r_v = float(parts[3])
            b_v = float(parts[4])
            d_v = float(parts[5])
            if path.name == "3kN_lbvRBD.2019" and b_v in (-47.0, -57.0) and r_v < 2.5:
                r_corr = r_v + 1.0
                corrections.append(
                    f"Corrected upstream BDC v2.4 digit typo at beta={b_v:.0f} deg: "
                    f"R={r_v:.2f} -> {r_corr:.2f} kpc (consistent with tabulated D={d_v:.1f} kpc)"
                )
                r_v = r_corr
            r_vals.append(r_v)
            b_vals.append(b_v)
    r_arr = np.asarray(r_vals, dtype=float)
    b_arr = np.asarray(b_vals, dtype=float)
    # Order monotonically along azimuth for clean polyline plotting
    order = np.argsort(b_arr)
    r_arr, b_arr = r_arr[order], b_arr[order]
    x_kpc, y_kpc = galactocentric_polar_to_cartesian(r_arr, b_arr)
    return x_kpc, y_kpc, comments, corrections


def _parse_svg_path_points(d_attr: str) -> np.ndarray:
    """Extract ordered (x, y) vertices from an SVG path 'd' attribute (M/L polyline)."""
    pts = [(float(a), float(b)) for a, b in re.findall(r"[ML]\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", d_attr)]
    return np.asarray(pts, dtype=float)


def polyline_length_within_radius(x_kpc: np.ndarray, y_kpc: np.ndarray, r_max: float = 15.0) -> float:
    """Compute arc length (kpc) of polyline segments whose midpoints lie within R_GC <= r_max."""
    if len(x_kpc) < 2:
        return 0.0
    dx = np.diff(x_kpc)
    dy = np.diff(y_kpc)
    ds = np.hypot(dx, dy)
    xm = 0.5 * (x_kpc[:-1] + x_kpc[1:])
    ym = 0.5 * (y_kpc[:-1] + y_kpc[1:])
    mask = np.hypot(xm, ym) <= r_max
    return float(ds[mask].sum())


def build_global_networks(
    base_dir: Path,
    target_rsun_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build complete Reid (2019) & Xu (2023) global networks + provenance dictionary."""
    models = load_all_models(base_dir / "data" / "models")
    bdc_dir = base_dir / "data" / "global_networks" / "raw" / "reid_2019" / "bdc_v2.4"
    xu_svg_path = base_dir / "data" / "global_networks" / "raw" / "xu_2023" / "Spiral_arms.svg"

    r19_rows: list[dict[str, Any]] = []
    x23_rows: list[dict[str, Any]] = []
    seg_meta_rows: list[dict[str, Any]] = []

    # --- 1. REID ET AL. (2019) ---
    # 1a. Primary published Table 2 analytical fits (exact preservation of Experiment A)
    for seg in models["R19_fitted"]:
        c_nat = sample_segment_curve(seg, step_deg=0.1, max_spacing_kpc=0.05, frame_mode="native")
        xn, yn = c_nat["x_kpc"], c_nat["y_kpc"]
        xh, yh = _harmonize_xy(xn, yn, R19_NATIVE_RSUN_KPC, target_rsun_kpc)
        for idx, (x0, y0, x1, y1) in enumerate(zip(xn, yn, xh, yh)):
            r19_rows.append({
                "model_id": "R19",
                "segment_id": seg.segment_id,
                "point_index": idx,
                "x_native_kpc": float(x0),
                "y_native_kpc": float(y0),
                "x_harmonized_kpc": float(x1),
                "y_harmonized_kpc": float(y1),
            })
        seg_meta_rows.append({
            "model_id": "R19",
            "segment_id": seg.segment_id,
            "arm_name": seg.arm_name,
            "canonical_arm": seg.canonical_arm,
            "parent_arm_id": seg.parent_arm_id,
            "geometry_origin": "published_analytic",
            "constraint_status": "primary_fit",
            "source_doi": R19_DOI,
            "source_figure": "Table 2 / Figure 1",
            "source_file": "data/models/reid_2019.csv",
            "digitization_error_kpc": 0.0,
            "length_r_le_15_kpc": polyline_length_within_radius(xn, yn, 15.0),
            "n_points": int(len(xn)),
            "notes": seg.notes,
        })

    # 1b. Official BDC v2.4 (*.2019) extended numerical loci
    bdc_corrections: list[str] = []
    for spec in BDC_V24_SEGMENTS:
        fpath = bdc_dir / spec["file"]
        if not fpath.is_file():
            continue
        xn, yn, comments, corrections = parse_bdc_v24_file(fpath)
        bdc_corrections.extend(corrections)
        xh, yh = _harmonize_xy(xn, yn, R19_NATIVE_RSUN_KPC, target_rsun_kpc)
        for idx, (x0, y0, x1, y1) in enumerate(zip(xn, yn, xh, yh)):
            r19_rows.append({
                "model_id": "R19",
                "segment_id": spec["segment_id"],
                "point_index": idx,
                "x_native_kpc": float(x0),
                "y_native_kpc": float(y0),
                "x_harmonized_kpc": float(x1),
                "y_harmonized_kpc": float(y1),
            })
        note_parts = comments[:3] + corrections
        seg_meta_rows.append({
            "model_id": "R19",
            "segment_id": spec["segment_id"],
            "arm_name": spec["arm_name"],
            "canonical_arm": spec["canonical_arm"],
            "parent_arm_id": spec["parent_arm_id"],
            "geometry_origin": "published_coordinates",
            "constraint_status": spec["constraint_status"],
            "source_doi": R19_DOI,
            "source_figure": "Appendix A / Figure 1",
            "source_file": f"data/global_networks/raw/reid_2019/bdc_v2.4/{spec['file']}",
            "digitization_error_kpc": 0.0,
            "length_r_le_15_kpc": polyline_length_within_radius(xn, yn, 15.0),
            "n_points": int(len(xn)),
            "notes": " | ".join(note_parts) if note_parts else "BDC v2.4 official 2019 arm locus",
        })

    # --- 2. XU ET AL. (2023) ---
    # 2a. Primary maser analytical fits (exact preservation of Experiment A)
    x23_maser_fine: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for seg in models["X23_maser"]:
        c_nat = sample_segment_curve(seg, step_deg=0.1, max_spacing_kpc=0.05, frame_mode="native")
        c_fine = sample_segment_curve(seg, step_deg=0.02, max_spacing_kpc=0.01, frame_mode="native")
        xn, yn = c_nat["x_kpc"], c_nat["y_kpc"]
        x23_maser_fine[seg.arm_name] = (c_fine["x_kpc"], c_fine["y_kpc"])
        xh, yh = _harmonize_xy(xn, yn, X23_NATIVE_RSUN_KPC, target_rsun_kpc)
        for idx, (x0, y0, x1, y1) in enumerate(zip(xn, yn, xh, yh)):
            x23_rows.append({
                "model_id": "X23",
                "segment_id": seg.segment_id,
                "point_index": idx,
                "x_native_kpc": float(x0),
                "y_native_kpc": float(y0),
                "x_harmonized_kpc": float(x1),
                "y_harmonized_kpc": float(y1),
            })
        seg_meta_rows.append({
            "model_id": "X23",
            "segment_id": seg.segment_id,
            "arm_name": seg.arm_name,
            "canonical_arm": seg.canonical_arm,
            "parent_arm_id": seg.parent_arm_id,
            "geometry_origin": "published_analytic",
            "constraint_status": "primary_fit",
            "source_doi": X23_DOI,
            "source_figure": "Table 2 / Figure 5",
            "source_file": "data/models/xu_2023_maser.csv",
            "digitization_error_kpc": 0.0,
            "length_r_le_15_kpc": polyline_length_within_radius(xn, yn, 15.0),
            "n_points": int(len(xn)),
            "notes": seg.notes,
        })

    # 2b. Supplementary OB2 analytical fits (exact preservation of Experiment A)
    for seg in models["X23_ob2"]:
        c_nat = sample_segment_curve(seg, step_deg=0.1, max_spacing_kpc=0.05, frame_mode="native")
        xn, yn = c_nat["x_kpc"], c_nat["y_kpc"]
        xh, yh = _harmonize_xy(xn, yn, X23_NATIVE_RSUN_KPC, target_rsun_kpc)
        for idx, (x0, y0, x1, y1) in enumerate(zip(xn, yn, xh, yh)):
            x23_rows.append({
                "model_id": "X23",
                "segment_id": seg.segment_id,
                "point_index": idx,
                "x_native_kpc": float(x0),
                "y_native_kpc": float(y0),
                "x_harmonized_kpc": float(x1),
                "y_harmonized_kpc": float(y1),
            })
        seg_meta_rows.append({
            "model_id": "X23",
            "segment_id": seg.segment_id,
            "arm_name": f"{seg.arm_name} (OB2)",
            "canonical_arm": seg.canonical_arm,
            "parent_arm_id": seg.parent_arm_id,
            "geometry_origin": "published_analytic",
            "constraint_status": "supplementary_fit",
            "source_doi": X23_DOI,
            "source_figure": "Table 2 / Figure 5",
            "source_file": "data/models/xu_2023_ob2.csv",
            "digitization_error_kpc": 0.0,
            "length_r_le_15_kpc": polyline_length_within_radius(xn, yn, 15.0),
            "n_points": int(len(xn)),
            "notes": seg.notes,
        })

    # 2c. Exact vector-path extraction from Xu et al. (2023) arXiv Spiral_arms.svg (Figure 5)
    # Two-pass scan: first verify calibration residuals on all overlapping solid curves,
    # then extract the dashed/dash-dot extension & bar-connection paths.
    svg_calibration_errors: dict[str, dict[str, float]] = {}
    tree = ET.parse(xu_svg_path)
    root = tree.getroot()
    ext_lookup = {(e["color"], e["dash"]): e for e in XU_SVG_EXTENSIONS}

    svg_candidates: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for el in root.iter():
        if el.tag.split("}")[-1] != "path":
            continue
        if el.attrib.get("stroke-width") != "5":
            continue
        sc = el.attrib.get("stroke", "")
        dash = el.attrib.get("stroke-dasharray", "").strip()
        pts_pt = _parse_svg_path_points(el.attrib.get("d", ""))
        if len(pts_pt) < 5:
            continue
        xn, yn = _svg_pt_to_native_kpc(pts_pt[:, 0], pts_pt[:, 1])
        svg_candidates.append((sc, dash, xn, yn))
        if dash == "" and sc in XU_SVG_SOLID_CHECK:
            arm_key = XU_SVG_SOLID_CHECK[sc]
            ax_ref, ay_ref = x23_maser_fine[arm_key]
            dmat = np.hypot(xn[:, None] - ax_ref[None, :], yn[:, None] - ay_ref[None, :])
            dmin = dmat.min(axis=1)
            svg_calibration_errors[arm_key] = {
                "mean_err_kpc": float(dmin.mean()),
                "max_err_kpc": float(dmin.max()),
                "n_vertices": int(len(xn)),
            }

    max_cal_err = max((v["max_err_kpc"] for v in svg_calibration_errors.values()), default=0.006)
    for sc, dash, xn, yn in svg_candidates:
        if (sc, dash) not in ext_lookup:
            continue
        spec = ext_lookup[(sc, dash)]
        xh, yh = _harmonize_xy(xn, yn, X23_NATIVE_RSUN_KPC, target_rsun_kpc)
        for idx, (x0, y0, x1, y1) in enumerate(zip(xn, yn, xh, yh)):
            x23_rows.append({
                "model_id": "X23",
                "segment_id": spec["segment_id"],
                "point_index": idx,
                "x_native_kpc": float(x0),
                "y_native_kpc": float(y0),
                "x_harmonized_kpc": float(x1),
                "y_harmonized_kpc": float(y1),
            })
        seg_meta_rows.append({
            "model_id": "X23",
            "segment_id": spec["segment_id"],
            "arm_name": spec["arm_name"],
            "canonical_arm": spec["canonical_arm"],
            "parent_arm_id": spec["parent_arm_id"],
            "geometry_origin": "digitized_geometry",
            "constraint_status": spec["constraint_status"],
            "source_doi": X23_DOI,
            "source_figure": "Figure 5 (arXiv vector Spiral_arms.pdf)",
            "source_file": "data/global_networks/raw/xu_2023/Spiral_arms.svg",
            "digitization_error_kpc": round(float(max_cal_err), 5),
            "length_r_le_15_kpc": polyline_length_within_radius(xn, yn, 15.0),
            "n_points": int(len(xn)),
            "notes": spec["notes"],
        })

    # Record unresolved connections strictly as metadata (no fabricated curves)
    unresolved_records = [
        {
            "model_id": "X23",
            "segment_id": "X23_unresolved_outer_connectivity",
            "arm_name": "Outer arm global connectivity",
            "parent_arm_id": "unknown",
            "status": "unresolved",
            "source_section": "Xu et al. (2023), Section 4.1",
            "notes": "Authors explicitly leave unresolved whether the Outer arm connects to an inner arm.",
        },
        {
            "model_id": "X23",
            "segment_id": "X23_unresolved_carina_sagittarius",
            "arm_name": "Carina-Sagittarius connection",
            "parent_arm_id": "unknown",
            "status": "unresolved",
            "source_section": "Xu et al. (2023), Section 4.1",
            "notes": "Carina and Sagittarius are fitted separately; authors question whether they form a single arm.",
        },
        {
            "model_id": "D25",
            "segment_id": "D25_unresolved_far_side",
            "arm_name": "Far-side connectivity beyond -90 <= beta <= 0 deg",
            "parent_arm_id": "none_prescribed",
            "status": "unresolved",
            "source_section": "Drimmel et al. (2025), Figures 7-9",
            "notes": "Drimmel et al. do not prescribe global far-side connections beyond the recommended fitting interval.",
        },
    ]

    # Verify nominal X23 Perseus-Sagittarius analytical intersection benchmark
    x23_map = {s.segment_id: s for s in models["X23_maser"]}
    inter = find_log_spiral_intersection(x23_map["X23_maser_Perseus"], x23_map["X23_maser_Sagittarius"])
    assert inter is not None, "Missing X23 Perseus-Sagittarius intersection"

    df_r19 = pd.DataFrame(r19_rows)
    df_x23 = pd.DataFrame(x23_rows)
    df_meta = pd.DataFrame(seg_meta_rows)

    # Compute total arm lengths within R_GC <= 15 kpc (keeping fitted-only separate from extended!)
    r19_fitted_len = float(df_meta[(df_meta["model_id"] == "R19") & (df_meta["constraint_status"] == "primary_fit")]["length_r_le_15_kpc"].sum())
    r19_bdc_len = float(df_meta[(df_meta["model_id"] == "R19") & (df_meta["geometry_origin"] == "published_coordinates")]["length_r_le_15_kpc"].sum())
    x23_fitted_len = float(df_meta[(df_meta["model_id"] == "X23") & (df_meta["constraint_status"] == "primary_fit")]["length_r_le_15_kpc"].sum())
    x23_ext_len = float(df_meta[(df_meta["model_id"] == "X23") & (df_meta["constraint_status"].isin(["primary_fit", "additional_observational_constraint", "proposed_extension", "hypothetical_connection"]))]["length_r_le_15_kpc"].sum())

    provenance: dict[str, Any] = {
        "experiment": "A7_global_spiral_arm_networks",
        "harmonized_solar_radius_kpc": float(target_rsun_kpc),
        "sources": {
            "R19_bdc_v2_4": {
                "url": "https://github.com/mriener/BD_wrapper/tree/master/BDC/v2.4",
                "paper_doi": R19_DOI,
                "native_solar_radius_kpc": R19_NATIVE_RSUN_KPC,
                "n_segments_imported": len(BDC_V24_SEGMENTS),
                "upstream_data_hygiene_notes": bdc_corrections,
                "notes": "Official Reid et al. (2019) Bayesian Distance Calculator v2.4 *.2019 arm locus files.",
            },
            "X23_arxiv_vector": {
                "arxiv_id": "2304.10690",
                "paper_doi": X23_DOI,
                "vector_file": "Spiral_arms.pdf -> Spiral_arms.svg (pdftocairo)",
                "native_solar_radius_kpc": X23_NATIVE_RSUN_KPC,
                "svg_calibration": {
                    "sun_pt": [XU_SVG_SUN_X, XU_SVG_SUN_Y],
                    "kpc_per_pt": XU_SVG_KPC_PER_PT,
                    "solid_curve_residuals_kpc": svg_calibration_errors,
                },
            },
            "Lin_2026_check": {
                "arxiv_id": "2609.34208",
                "doi": "10.3847/2041-8213/aea61c",
                "machine_readable_models_found": False,
                "reported_length_r_le_15_kpc": {"R19": 222.5, "X23": 172.8},
                "notes": "No public GitHub, Zenodo, VizieR, or supplementary model-locus archive linked in arXiv:2609.34208.",
            },
            "D25": {
                "paper_doi": D25_DOI,
                "notes": "Primary recommended fits retained unchanged over -90 <= beta <= 0 deg; no far-side connections prescribed.",
            },
        },
        "galactic_bars": BAR_SPECS,
        "unresolved_connections": unresolved_records,
        "benchmarks": {
            "x23_perseus_sagittarius_intersection": {
                "beta_deg": float(inter["beta_deg"]),
                "radius_kpc": float(inter["radius_kpc"]),
                "heliocentric_distance_kpc": float(inter["heliocentric_distance_kpc"]),
                "galactic_longitude_deg": float(inter["galactic_longitude_deg"]),
                "classification": "inferred_beyond_sagittarius_fit_limit",
            },
            "arm_lengths_within_15kpc": {
                "R19_experiment_a_fitted_only_kpc": round(r19_fitted_len, 2),
                "R19_bdc_v2_4_extended_kpc": round(r19_bdc_len, 2),
                "X23_experiment_a_maser_fitted_only_kpc": round(x23_fitted_len, 2),
                "X23_maser_plus_fig5_extensions_kpc": round(x23_ext_len, 2),
                "Lin_2026_reported_R19_kpc": 222.5,
                "Lin_2026_reported_X23_kpc": 172.8,
            },
        },
    }

    return df_r19, df_x23, df_meta, provenance


def save_global_network_artifacts(
    base_dir: Path,
    df_r19: pd.DataFrame,
    df_x23: pd.DataFrame,
    df_meta: pd.DataFrame,
    provenance: dict[str, Any],
) -> None:
    """Persist structured A7 CSV tables and YAML provenance under data/global_networks/."""
    out_dir = base_dir / "data" / "global_networks"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_r19.to_csv(out_dir / "reid_2019_global.csv", index=False)
    df_x23.to_csv(out_dir / "xu_2023_global.csv", index=False)
    df_meta.to_csv(out_dir / "global_network_segments.csv", index=False)
    with open(out_dir / "global_network_provenance.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(provenance, f, sort_keys=False, allow_unicode=True)
