"""Experiment B5: Far-Side Maser Constraints on Spiral-Arm Connectivity.

Self-contained analysis module evaluating Lin et al. (2026, arXiv:2609.34219;
ApJS 287, 31) against Experiments A7 and B1-B4 without modifying any existing
experiment scripts, catalogs, or outputs.

All numerical tables are transcribed verbatim from the arXiv e-print LaTeX
source (draft_en_vr2.tex):
  - Table 1 (astrometry, V_LSR, D_3DKD, adopted D for 8 masers)
  - Table A2 (precise J2000 RA/Dec for all 8 masers)
  - Table 2 (spiral-arm association probabilities for the 7 far-side masers)
  - Table B1 (20 Sagittarius + 21 Perseus = 41 far-side maser records)
  - Table 3 (updated local log-periodic spiral fits for Sagittarius & Perseus)
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .catalogs import (
    equatorial_j2000_to_galactic,
    load_skowron2025_cepheids,
    load_xu2023_masers,
    parse_sexagesimal_dms,
    parse_sexagesimal_hms,
)
from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactic_quadrant,
    galactocentric_cartesian_to_polar,
    galactocentric_polar_to_cartesian,
    galactocentric_to_heliocentric_plane,
    heliocentric_to_galactocentric,
)
from .geometry import distance_points_to_polylines, find_log_spiral_intersection
from .models import SpiralSegment, load_all_models

LIN_2026_DOI = "10.3847/1538-4365/aead92"
LIN_2026_ARXIV = "2609.34219"
LIN_2026_NATIVE_RSUN_KPC = 8.150
SEARCH_RADII_KPC = (0.5, 1.0, 1.5, 2.0, 3.0)
MC_SEED = 20260929
MC_N_DRAWS = 10_000

# Verbatim Table 1 + Table A2 (J2000) + Table 2 from arXiv:2609.34219 (draft_en_vr2.tex)
_LIN_TABLE_1_A2_2: list[dict[str, Any]] = [
    {
        "source_id": "G018.74-00.23",
        "maser_species": "H2O",
        "ra_j2000": "18 25 56.4697",
        "dec_j2000": "-12 42 49.035",
        "v_lsr_kms": 38.0,
        "v_lsr_error_kms": 5.0,
        "pm_ra_masyr": -3.38,
        "pm_ra_error_masyr": 0.03,
        "pm_dec_masyr": -6.46,
        "pm_dec_error_masyr": 0.15,
        "parallax_mas": 0.081,
        "parallax_error_mas": 0.010,
        "distance_3dkd_kpc": 12.80,
        "distance_3dkd_error_kpc": 0.76,
        "distance_adopted_kpc": 12.74,
        "distance_adopted_error_kpc": 0.68,
        "preferred_arm": "Sagittarius",
        "preferred_arm_probability": 0.59,
        "alternative_arm": "Perseus",
        "alternative_arm_probability": 0.39,
        "is_far_side": True,
        "v_lsr_ref": "Titmarsh et al. (2014)",
    },
    {
        "source_id": "G019.27+00.35",
        "maser_species": "H2O",
        "ra_j2000": "18 24 52.3769",
        "dec_j2000": "-11 58 28.033",
        "v_lsr_kms": 16.0,
        "v_lsr_error_kms": 5.0,
        "pm_ra_masyr": -3.05,
        "pm_ra_error_masyr": 0.04,
        "pm_dec_masyr": -6.59,
        "pm_dec_error_masyr": 0.20,
        "parallax_mas": 0.072,
        "parallax_error_mas": 0.013,
        "distance_3dkd_kpc": 13.06,
        "distance_3dkd_error_kpc": 0.90,
        "distance_adopted_kpc": 13.18,
        "distance_adopted_error_kpc": 0.82,
        "preferred_arm": "Perseus",
        "preferred_arm_probability": 0.54,
        "alternative_arm": "Outer",
        "alternative_arm_probability": 0.28,
        "is_far_side": True,
        "v_lsr_ref": "Titmarsh et al. (2014)",
    },
    {
        "source_id": "G027.87-00.24",
        "maser_species": "H2O",
        "ra_j2000": "18 43 01.5583",
        "dec_j2000": "-04 36 42.588",
        "v_lsr_kms": 20.0,
        "v_lsr_error_kms": 5.0,
        "pm_ra_masyr": -2.97,
        "pm_ra_error_masyr": 0.04,
        "pm_dec_masyr": -5.84,
        "pm_dec_error_masyr": 0.16,
        "parallax_mas": 0.096,
        "parallax_error_mas": 0.012,
        "distance_3dkd_kpc": 13.34,
        "distance_3dkd_error_kpc": 0.86,
        "distance_adopted_kpc": 12.66,
        "distance_adopted_error_kpc": 0.99,
        "preferred_arm": "Perseus",
        "preferred_arm_probability": 0.80,
        "alternative_arm": "Sagittarius",
        "alternative_arm_probability": 0.12,
        "is_far_side": True,
        "v_lsr_ref": "Breen et al. (2015)",
    },
    {
        "source_id": "G030.32+00.07",
        "maser_species": "H2O",
        "ra_j2000": "18 46 24.9635",
        "dec_j2000": "-02 17 40.546",
        "v_lsr_kms": 45.0,
        "v_lsr_error_kms": 5.0,
        "pm_ra_masyr": -3.10,
        "pm_ra_error_masyr": 0.03,
        "pm_dec_masyr": -6.19,
        "pm_dec_error_masyr": 0.23,
        "parallax_mas": 0.086,
        "parallax_error_mas": 0.011,
        "distance_3dkd_kpc": 11.64,
        "distance_3dkd_error_kpc": 1.09,
        "distance_adopted_kpc": 11.69,
        "distance_adopted_error_kpc": 0.84,
        "preferred_arm": "Sagittarius",
        "preferred_arm_probability": 0.73,
        "alternative_arm": "Perseus",
        "alternative_arm_probability": 0.27,
        "is_far_side": True,
        "v_lsr_ref": "Bartkiewicz et al. (2011)",
    },
    {
        "source_id": "G011.90-00.10",
        "maser_species": "CH3OH",
        "ra_j2000": "18 12 02.6822",
        "dec_j2000": "-18 40 25.002",
        "v_lsr_kms": 34.0,
        "v_lsr_error_kms": 5.0,
        "pm_ra_masyr": -3.75,
        "pm_ra_error_masyr": 0.09,
        "pm_dec_masyr": -6.15,
        "pm_dec_error_masyr": 0.47,
        "parallax_mas": 0.133,
        "parallax_error_mas": 0.030,
        "distance_3dkd_kpc": 13.44,
        "distance_3dkd_error_kpc": 1.13,
        "distance_adopted_kpc": 12.88,
        "distance_adopted_error_kpc": 1.10,
        "preferred_arm": "Sagittarius",
        "preferred_arm_probability": 0.58,
        "alternative_arm": "Perseus",
        "alternative_arm_probability": 0.41,
        "is_far_side": True,
        "v_lsr_ref": "Lin et al. (2026)",
    },
    {
        "source_id": "G015.09+00.19",
        "maser_species": "CH3OH",
        "ra_j2000": "18 17 20.8185",
        "dec_j2000": "-15 43 46.570",
        "v_lsr_kms": 26.0,
        "v_lsr_error_kms": 5.0,
        "pm_ra_masyr": -3.05,
        "pm_ra_error_masyr": 0.16,
        "pm_dec_masyr": -5.46,
        "pm_dec_error_masyr": 0.34,
        "parallax_mas": 0.034,
        "parallax_error_mas": 0.055,
        "distance_3dkd_kpc": 14.97,
        "distance_3dkd_error_kpc": 1.43,
        "distance_adopted_kpc": 15.09,
        "distance_adopted_error_kpc": 1.43,
        "preferred_arm": "Perseus",
        "preferred_arm_probability": 0.56,
        "alternative_arm": "Sagittarius",
        "alternative_arm_probability": 0.41,
        "is_far_side": True,
        "v_lsr_ref": "Lin et al. (2026)",
    },
    {
        "source_id": "G019.61-00.13",
        "maser_species": "CH3OH",
        "ra_j2000": "18 27 16.5225",
        "dec_j2000": "-11 53 38.156",
        "v_lsr_kms": 55.0,
        "v_lsr_error_kms": 5.0,
        "pm_ra_masyr": -3.72,
        "pm_ra_error_masyr": 0.19,
        "pm_dec_masyr": -6.77,
        "pm_dec_error_masyr": 0.53,
        "parallax_mas": 0.038,
        "parallax_error_mas": 0.066,
        "distance_3dkd_kpc": 11.84,
        "distance_3dkd_error_kpc": 0.99,
        "distance_adopted_kpc": 11.97,
        "distance_adopted_error_kpc": 0.99,
        "preferred_arm": "Sagittarius",
        "preferred_arm_probability": 0.84,
        "alternative_arm": "Perseus",
        "alternative_arm_probability": 0.12,
        "is_far_side": True,
        "v_lsr_ref": "Lin et al. (2026)",
    },
    {
        "source_id": "G025.65+01.05",
        "maser_species": "CH3OH",
        "ra_j2000": "18 34 20.9023",
        "dec_j2000": "-05 59 42.196",
        "v_lsr_kms": 42.0,
        "v_lsr_error_kms": 5.0,
        "pm_ra_masyr": 0.55,
        "pm_ra_error_masyr": 0.04,
        "pm_dec_masyr": -2.46,
        "pm_dec_error_masyr": 0.12,
        "parallax_mas": 0.359,
        "parallax_error_mas": 0.016,
        "distance_3dkd_kpc": 2.64,
        "distance_3dkd_error_kpc": 0.75,
        "distance_adopted_kpc": 2.79,
        "distance_adopted_error_kpc": 0.12,
        "preferred_arm": "Foreground",
        "preferred_arm_probability": np.nan,
        "alternative_arm": "",
        "alternative_arm_probability": np.nan,
        "is_far_side": False,
        "v_lsr_ref": "Lin et al. (2026)",
    },
]

# Verbatim Table B1 (20 Sagittarius + 21 Perseus = 41 records) from arXiv:2609.34219
_LIN_TABLE_B1: list[tuple[str, str, float, float, float, float, bool, str]] = [
    # (source_id, arm, v_lsr, e_v_lsr, dist_kpc, e_dist_kpc, is_new_lin_2026, compilation_ref)
    # --- Sagittarius Arm (20) ---
    ("G011.90-00.10", "Sagittarius", 34.0, 5.0, 12.9, 1.1, True, "Lin et al. (2026)"),
    ("G018.74-00.23", "Sagittarius", 38.0, 5.0, 12.8, 0.7, True, "Lin et al. (2026)"),
    ("G019.60-00.23", "Sagittarius", 41.0, 3.0, 12.6, 0.7, False, "Bian et al. (2024)"),
    ("G019.61-00.13", "Sagittarius", 55.0, 5.0, 12.0, 1.0, True, "Lin et al. (2026)"),
    ("G020.08-00.13", "Sagittarius", 41.0, 3.0, 12.7, 0.6, False, "Bian et al. (2024)"),
    ("G030.32+00.07", "Sagittarius", 45.0, 5.0, 11.7, 0.8, True, "Lin et al. (2026)"),
    ("G032.74-00.07", "Sagittarius", 37.0, 10.0, 10.6, 0.8, False, "Bian et al. (2024)"),
    ("G033.64-00.22", "Sagittarius", 61.0, 3.0, 9.9, 0.5, False, "Bian et al. (2024)"),
    ("G035.57-00.03", "Sagittarius", 53.0, 3.0, 10.2, 0.6, False, "Bian et al. (2024)"),
    ("G035.79-00.17", "Sagittarius", 61.0, 5.0, 9.4, 0.6, False, "Bian et al. (2024)"),
    ("G037.47-00.10", "Sagittarius", 58.0, 3.0, 9.6, 0.9, False, "Bian et al. (2024)"),
    ("G038.03-00.30", "Sagittarius", 60.0, 3.0, 9.3, 0.6, False, "Bian et al. (2024)"),
    ("G041.15-00.20", "Sagittarius", 60.0, 3.0, 7.6, 0.5, False, "Bian et al. (2024)"),
    ("G041.22-00.19", "Sagittarius", 59.0, 5.0, 8.7, 1.1, False, "Bian et al. (2024)"),
    ("G043.03-00.45", "Sagittarius", 56.0, 5.0, 8.2, 0.6, False, "Bian et al. (2024)"),
    ("G043.89-00.78", "Sagittarius", 54.0, 3.0, 7.5, 0.3, False, "Bian et al. (2024)"),
    ("G045.07+00.13", "Sagittarius", 59.0, 5.0, 7.7, 0.4, False, "Bian et al. (2024)"),
    ("G045.45+00.06", "Sagittarius", 55.0, 7.0, 8.1, 0.9, False, "Bian et al. (2024)"),
    ("G045.49+00.12", "Sagittarius", 58.0, 3.0, 6.9, 0.9, False, "Bian et al. (2024)"),
    ("G045.80-00.35", "Sagittarius", 64.0, 5.0, 7.0, 1.0, False, "Bian et al. (2024)"),
    # --- Perseus Arm (21) ---
    ("G001.00-00.23", "Perseus", 2.0, 5.0, 13.9, 3.4, False, "Hyland et al. (2026)"),
    ("G015.09+00.19", "Perseus", 26.0, 5.0, 15.1, 1.4, True, "Lin et al. (2026)"),
    ("G019.27+00.35", "Perseus", 16.0, 5.0, 13.2, 0.8, True, "Lin et al. (2026)"),
    ("G021.87+00.01", "Perseus", 19.0, 10.0, 13.5, 1.2, False, "Hyland et al. (2026)"),
    ("G027.87-00.24", "Perseus", 20.0, 5.0, 12.7, 1.0, True, "Lin et al. (2026)"),
    ("G031.24-00.11", "Perseus", 24.0, 10.0, 13.1, 0.8, False, "Hyland et al. (2026)"),
    ("G032.79+00.19", "Perseus", 16.0, 10.0, 12.5, 1.2, False, "Hyland et al. (2026)"),
    ("G037.49+00.52", "Perseus", 11.0, 10.0, 12.5, 0.7, False, "Hyland et al. (2026)"),
    ("G037.82+00.41", "Perseus", 16.0, 10.0, 12.1, 0.6, False, "Hyland et al. (2026)"),
    ("G040.42+00.70", "Perseus", 10.0, 5.0, 12.1, 0.4, False, "Hyland et al. (2026)"),
    ("G040.62-00.13", "Perseus", 31.0, 5.0, 10.8, 0.9, False, "Hyland et al. (2026)"),
    ("G042.03+00.19", "Perseus", 12.0, 5.0, 11.9, 0.5, False, "Hyland et al. (2026)"),
    ("G043.16+00.01", "Perseus", 11.0, 5.0, 11.6, 0.5, False, "Hyland et al. (2026)"),
    ("G048.60+00.02", "Perseus", 18.0, 5.0, 10.3, 0.4, False, "Hyland et al. (2026)"),
    ("G049.26+00.31", "Perseus", 0.0, 5.0, 10.5, 1.0, False, "Hyland et al. (2026)"),
    ("G049.41+00.32", "Perseus", -12.0, 5.0, 11.6, 0.9, False, "Hyland et al. (2026)"),
    ("G050.28-00.39", "Perseus", 17.0, 5.0, 9.4, 0.8, False, "Hyland et al. (2026)"),
    ("G060.57-00.18", "Perseus", 3.0, 5.0, 7.7, 0.4, False, "Hyland et al. (2026)"),
    ("G070.18+01.74", "Perseus", -23.0, 5.0, 7.5, 0.5, False, "Hyland et al. (2026)"),
    ("G070.29+01.60", "Perseus", -27.0, 10.0, 9.1, 0.5, False, "Hyland et al. (2026)"),
    ("G070.32+01.58", "Perseus", -23.0, 5.0, 8.1, 1.2, False, "Hyland et al. (2026)"),
]

# Table 3: Updated local log-periodic spiral fits (Lin et al. 2026, native R_0 = 8.15 kpc)
LIN_TABLE_3_FITS: dict[str, dict[str, float]] = {
    "Sagittarius": {
        "beta_ref_deg": 22.0,
        "r_ref_kpc": 5.93,
        "e_r_ref_kpc": 0.10,
        "pitch_deg": 1.3,
        "e_pitch_deg": 2.0,
    },
    "Perseus": {
        "beta_ref_deg": 40.0,
        "r_ref_kpc": 9.26,
        "e_r_ref_kpc": 0.12,
        "pitch_deg": 10.3,
        "e_pitch_deg": 1.7,
    },
}


def normalize_source_id(name: str) -> str:
    """Normalize Galactic maser source IDs like 'G011.90-00.10(M)' -> 'G011.90-00.10'."""
    s = str(name).strip().replace("−", "-").replace(" ", "")
    s = re.sub(r"\([WM]\)$", "", s)
    m = re.match(r"^G?(\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", s, flags=re.I)
    if m:
        l_val = float(m.group(1))
        b_val = float(m.group(2))
        return f"G{l_val:06.2f}{b_val:+06.2f}"
    return s.upper()


def parse_lb_from_designation(source_id: str) -> tuple[float, float]:
    """Parse Galactic (l, b) degrees from source designation (rounding precision ~0.01 deg)."""
    s = str(source_id).strip().replace("−", "-")
    m = re.match(r"^G?(\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", s, flags=re.I)
    if not m:
        raise ValueError(f"Cannot parse Galactic coordinates from source_id: {source_id}")
    return float(m.group(1)), float(m.group(2))


def angular_separation_deg(l1: float, b1: float, l2: float, b2: float) -> float:
    """Great-circle angular separation (deg) on the celestial sphere."""
    l1r, b1r, l2r, b2r = map(math.radians, (l1, b1, l2, b2))
    cos_sep = math.sin(b1r) * math.sin(b2r) + math.cos(b1r) * math.cos(b2r) * math.cos(l1r - l2r)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_sep))))


def build_lin_new_masers_df() -> pd.DataFrame:
    """Build Table 1 + Table A2 + Table 2 catalog (8 sources; 7 far-side, 1 foreground)."""
    rows = []
    for r in _LIN_TABLE_1_A2_2:
        ra_deg = parse_sexagesimal_hms(r["ra_j2000"])
        dec_deg = parse_sexagesimal_dms(r["dec_j2000"])
        l_deg, b_deg = equatorial_j2000_to_galactic(ra_deg, dec_deg)
        rows.append({
            "source_id": r["source_id"],
            "norm_id": normalize_source_id(r["source_id"]),
            "ra_j2000": r["ra_j2000"],
            "dec_j2000": r["dec_j2000"],
            "ra_deg": float(ra_deg),
            "dec_deg": float(dec_deg),
            "l_deg": float(l_deg),
            "b_deg": float(b_deg),
            "coord_origin": "Table_A2_J2000",
            "coord_precision_deg": 0.0001,
            "maser_species": r["maser_species"],
            "v_lsr_kms": r["v_lsr_kms"],
            "v_lsr_error_kms": r["v_lsr_error_kms"],
            "pm_ra_masyr": r["pm_ra_masyr"],
            "pm_ra_error_masyr": r["pm_ra_error_masyr"],
            "pm_dec_masyr": r["pm_dec_masyr"],
            "pm_dec_error_masyr": r["pm_dec_error_masyr"],
            "parallax_mas": r["parallax_mas"],
            "parallax_error_mas": r["parallax_error_mas"],
            "distance_3dkd_kpc": r["distance_3dkd_kpc"],
            "distance_3dkd_error_kpc": r["distance_3dkd_error_kpc"],
            "distance_adopted_kpc": r["distance_adopted_kpc"],
            "distance_adopted_error_kpc": r["distance_adopted_error_kpc"],
            "preferred_arm": r["preferred_arm"],
            "preferred_arm_probability": r["preferred_arm_probability"],
            "alternative_arm": r["alternative_arm"],
            "alternative_arm_probability": r["alternative_arm_probability"],
            "is_far_side": bool(r["is_far_side"]),
            "reference": f"Lin et al. (2026); V_LSR: {r['v_lsr_ref']}",
            "source_table": "Tables 1, 2, A2 (arXiv:2609.34219)",
        })
    return pd.DataFrame(rows)


def build_lin_far_side_compilation_df(df_new: pd.DataFrame) -> pd.DataFrame:
    """Build Table B1 expanded far-side catalog (20 Sagittarius + 21 Perseus = 41 records)."""
    new_map = {r["norm_id"]: r for _, r in df_new.iterrows()}
    rows = []
    for sid, arm, vlsr, evlsr, dist, edist, is_new, ref in _LIN_TABLE_B1:
        nid = normalize_source_id(sid)
        if is_new and nid in new_map:
            l_deg = float(new_map[nid]["l_deg"])
            b_deg = float(new_map[nid]["b_deg"])
            coord_origin = "Table_A2_J2000"
            coord_prec = 0.0001
        else:
            l_deg, b_deg = parse_lb_from_designation(sid)
            coord_origin = "source_designation"
            coord_prec = 0.01
        rows.append({
            "source_id": sid,
            "norm_id": nid,
            "l_deg": l_deg,
            "b_deg": b_deg,
            "coord_origin": coord_origin,
            "coord_precision_deg": coord_prec,
            "assigned_arm_b1": arm,
            "v_lsr_kms": vlsr,
            "v_lsr_error_kms": evlsr,
            "distance_b1_kpc": dist,
            "distance_b1_error_kpc": edist,
            "is_new_lin_2026": bool(is_new),
            "original_reference": ref,
            "source_table": "Table B1 (arXiv:2609.34219)",
        })
    return pd.DataFrame(rows)


def project_masers_galactocentric(
    df: pd.DataFrame,
    dist_col: str,
    err_col: str | None = None,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> pd.DataFrame:
    """Add harmonized (X, Y, R, beta, quadrant) columns using existing coordinate helpers."""
    out = df.copy()
    d = out[dist_col].to_numpy(dtype=float)
    l = out["l_deg"].to_numpy(dtype=float)
    b = out["b_deg"].to_numpy(dtype=float)
    x, y = heliocentric_to_galactocentric(d, l, b, solar_radius_kpc=solar_radius_kpc)
    r_gal, beta_deg = galactocentric_cartesian_to_polar(x, y)
    out["x_kpc"] = x
    out["y_kpc"] = y
    out["r_gal_kpc"] = r_gal
    out["beta_deg"] = beta_deg
    out["quadrant"] = galactic_quadrant(l)
    if err_col is not None and err_col in out.columns:
        out["dist_error_used_kpc"] = out[err_col].to_numpy(dtype=float)
    return out


def compute_parallax_likelihood_stats(
    plx_mas: float,
    e_plx_mas: float,
    prior: str = "edsd_2kpc",
    d_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate S3 geometric parallax likelihood L(d) ∝ exp(-(ϖ - 1/d)² / (2 σ_ϖ²)).

    Supported priors:
      - 'uniform': p(d) ∝ 1 on d ∈ [0.1, 30.0] kpc
      - 'edsd_2kpc': Bailer-Jones (2015) EDSD p(d) ∝ d² exp(-d / 2.0 kpc)
      - 'edsd_4kpc': EDSD p(d) ∝ d² exp(-d / 4.0 kpc)
    """
    if d_grid is None:
        d_grid = np.linspace(0.1, 30.0, 2991)
    inv_d = 1.0 / d_grid
    log_lik = -0.5 * ((plx_mas - inv_d) / e_plx_mas) ** 2
    if prior == "uniform":
        log_prior = np.zeros_like(d_grid)
    elif prior == "edsd_2kpc":
        log_prior = 2.0 * np.log(d_grid) - d_grid / 2.0
    elif prior == "edsd_4kpc":
        log_prior = 2.0 * np.log(d_grid) - d_grid / 4.0
    else:
        raise ValueError(f"Unknown distance prior: {prior}")

    log_post = log_lik + log_prior
    log_post -= log_post.max()
    pdf = np.exp(log_post)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]

    def q(p: float) -> float:
        return float(np.interp(p, cdf, d_grid))

    return {
        "prior": prior,
        "d_mode_kpc": float(d_grid[np.argmax(pdf)]),
        "d_median_kpc": q(0.50),
        "d_p16_kpc": q(0.16),
        "d_p84_kpc": q(0.84),
        "d_p025_kpc": q(0.025),
        "d_p975_kpc": q(0.975),
        "d_grid_kpc": d_grid,
        "pdf": pdf / np.trapezoid(pdf, d_grid),
    }


def crossmatch_catalogs(
    df_xu: pd.DataFrame,
    df_new: pd.DataFrame,
    df_b1: pd.DataFrame,
    match_radius_deg: float = 0.05,
    flag_radius_deg: float = 0.20,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Cross-match Lin (2026) Tables 1 & B1 against Xu (2023) baseline (204 sources).

    Deduplicates physical regions using normalized source ID first, then angular separation
    <= match_radius_deg (3 arcmin). Separations in (match_radius_deg, flag_radius_deg] are
    flagged for manual inspection and NOT merged automatically.
    """
    xu = df_xu.copy()
    xu["norm_id"] = xu["GName"].apply(normalize_source_id) if "GName" in xu.columns else xu.iloc[:, 0].apply(normalize_source_id)
    xu["source_id_clean"] = xu["norm_id"]

    # Build lookup arrays for Xu 2023
    xu_l = xu["glon_deg"].to_numpy(dtype=float)
    xu_b = xu["glat_deg"].to_numpy(dtype=float)
    xu_nids = xu["norm_id"].to_numpy(dtype=str)

    cm_rows: list[dict[str, Any]] = []
    # Keep track of Xu indices superseded/updated in each sample
    new_by_nid = {r["norm_id"]: r for _, r in df_new.iterrows()}

    def _find_xu_match(nid: str, l_deg: float, b_deg: float) -> tuple[int | None, float, str]:
        # 1. Exact normalized ID match
        hits = np.where(xu_nids == nid)[0]
        if len(hits) > 0:
            i = int(hits[0])
            sep = angular_separation_deg(l_deg, b_deg, float(xu_l[i]), float(xu_b[i]))
            return i, sep, "normalized_id"
        # 2. Angular coordinate match
        seps = np.array([angular_separation_deg(l_deg, b_deg, float(xl), float(xb)) for xl, xb in zip(xu_l, xu_b)])
        j = int(np.argmin(seps))
        min_sep = float(seps[j])
        if min_sep <= match_radius_deg:
            return j, min_sep, "angular_match"
        if min_sep <= flag_radius_deg:
            return None, min_sep, f"ambiguous_nearby_flag:{xu_nids[j]}"
        return None, min_sep, "new_source"

    # Cross-match Table 1 (8 sources)
    updated_xu_indices: set[int] = set()
    new_only_lin_rows: list[dict[str, Any]] = []
    for _, r in df_new.iterrows():
        idx, sep, method = _find_xu_match(r["norm_id"], r["l_deg"], r["b_deg"])
        if idx is not None:
            xu_match_id = str(xu_nids[idx])
            if r["is_far_side"]:
                action = "replace_with_lin2026_far_side_adopted"
                updated_xu_indices.add(idx)
            else:
                action = "retain_foreground_lin2026_measurement"
                updated_xu_indices.add(idx)
        else:
            xu_match_id = ""
            action = "add_new_lin2026_source"
        cm_rows.append({
            "catalog": "Lin2026_Table1",
            "source_id": r["source_id"],
            "norm_id": r["norm_id"],
            "l_deg": float(r["l_deg"]),
            "b_deg": float(r["b_deg"]),
            "is_far_side": bool(r["is_far_side"]),
            "matched_xu_id": xu_match_id,
            "angular_sep_deg": round(sep, 5),
            "match_method": method,
            "selection_action": action,
            "reference": r["reference"],
        })
        new_only_lin_rows.append({
            "source_id": r["source_id"],
            "norm_id": r["norm_id"],
            "l_deg": float(r["l_deg"]),
            "b_deg": float(r["b_deg"]),
            "dist_kpc": float(r["distance_adopted_kpc"]),
            "e_dist_kpc": float(r["distance_adopted_error_kpc"]),
            "dist_3dkd_kpc": float(r["distance_3dkd_kpc"]),
            "e_dist_3dkd_kpc": float(r["distance_3dkd_error_kpc"]),
            "parallax_mas": float(r["parallax_mas"]),
            "parallax_error_mas": float(r["parallax_error_mas"]),
            "assigned_arm": r["preferred_arm"],
            "is_far_side": bool(r["is_far_side"]),
            "origin": "Lin2026_Table1",
            "reference": "Lin et al. (2026)",
        })

    # Cross-match Table B1 (41 records; skip 7 already handled via Table 1 precision)
    expanded_extra_rows: list[dict[str, Any]] = []
    expanded_replaced_xu_indices = set(updated_xu_indices)
    seen_expanded_nids: set[str] = {r["norm_id"] for r in new_only_lin_rows}

    for _, r in df_b1.iterrows():
        if r["is_new_lin_2026"] and r["norm_id"] in new_by_nid:
            cm_rows.append({
                "catalog": "Lin2026_TableB1",
                "source_id": r["source_id"],
                "norm_id": r["norm_id"],
                "l_deg": float(r["l_deg"]),
                "b_deg": float(r["b_deg"]),
                "is_far_side": True,
                "matched_xu_id": r["norm_id"],
                "angular_sep_deg": 0.0,
                "match_method": "dedup_with_table1",
                "selection_action": "prefer_higher_precision_table1",
                "reference": r["original_reference"],
            })
            continue
        idx, sep, method = _find_xu_match(r["norm_id"], r["l_deg"], r["b_deg"])
        if idx is not None:
            xu_match_id = str(xu_nids[idx])
            action = "prefer_b1_far_side_adopted_over_xu_inv_plx"
            expanded_replaced_xu_indices.add(idx)
        else:
            xu_match_id = ""
            action = "add_new_b1_compilation_source"
        cm_rows.append({
            "catalog": "Lin2026_TableB1",
            "source_id": r["source_id"],
            "norm_id": r["norm_id"],
            "l_deg": float(r["l_deg"]),
            "b_deg": float(r["b_deg"]),
            "is_far_side": True,
            "matched_xu_id": xu_match_id,
            "angular_sep_deg": round(sep, 5),
            "match_method": method,
            "selection_action": action,
            "reference": r["original_reference"],
        })
        if r["norm_id"] not in seen_expanded_nids:
            seen_expanded_nids.add(r["norm_id"])
            expanded_extra_rows.append({
                "source_id": r["source_id"],
                "norm_id": r["norm_id"],
                "l_deg": float(r["l_deg"]),
                "b_deg": float(r["b_deg"]),
                "dist_kpc": float(r["distance_b1_kpc"]),
                "e_dist_kpc": float(r["distance_b1_error_kpc"]),
                "dist_3dkd_kpc": np.nan,
                "e_dist_3dkd_kpc": np.nan,
                "parallax_mas": np.nan,
                "parallax_error_mas": np.nan,
                "assigned_arm": r["assigned_arm_b1"],
                "is_far_side": True,
                "origin": "Lin2026_TableB1",
                "reference": r["original_reference"],
            })

    # Convert Xu baseline to uniform schema
    def _xu_subset(exclude_idx: set[int]) -> pd.DataFrame:
        sub = xu.drop(index=sorted(exclude_idx)).copy()
        return pd.DataFrame({
            "source_id": sub["norm_id"].astype(str),
            "norm_id": sub["norm_id"].astype(str),
            "l_deg": sub["glon_deg"].astype(float),
            "b_deg": sub["glat_deg"].astype(float),
            "dist_kpc": sub["dist_kpc"].astype(float),
            "e_dist_kpc": sub["e_dist_kpc"].astype(float),
            "dist_3dkd_kpc": np.nan,
            "e_dist_3dkd_kpc": np.nan,
            "parallax_mas": sub["plx"].astype(float),
            "parallax_error_mas": sub["e_plx"].astype(float),
            "assigned_arm": sub["Arm"].astype(str),
            "is_far_side": False,
            "origin": "Xu2023_baseline",
            "reference": "Xu et al. (2023)",
        })

    # Deduplicate baseline physical source check (preserve exact 204 rows per Experiment B!)
    baseline = project_masers_galactocentric(_xu_subset(set()), "dist_kpc", "e_dist_kpc", solar_radius_kpc)
    df_new_schema = pd.DataFrame(new_only_lin_rows)
    updated_raw = pd.concat([_xu_subset(updated_xu_indices), df_new_schema], ignore_index=True)
    updated = project_masers_galactocentric(updated_raw, "dist_kpc", "e_dist_kpc", solar_radius_kpc)
    expanded_raw = pd.concat(
        [_xu_subset(expanded_replaced_xu_indices), df_new_schema, pd.DataFrame(expanded_extra_rows)],
        ignore_index=True,
    )
    expanded = project_masers_galactocentric(expanded_raw, "dist_kpc", "e_dist_kpc", solar_radius_kpc)

    # Also expose Lin 7 far-side only for direct benchmarks
    lin7_raw = df_new_schema[df_new_schema["is_far_side"]].copy().reset_index(drop=True)
    lin7 = project_masers_galactocentric(lin7_raw, "dist_kpc", "e_dist_kpc", solar_radius_kpc)

    samples = {
        "baseline": baseline,
        "updated": updated,
        "expanded": expanded,
        "lin_7_far_side": lin7,
        "b1_only_41": project_masers_galactocentric(
            df_b1.assign(dist_kpc=df_b1["distance_b1_kpc"], e_dist_kpc=df_b1["distance_b1_error_kpc"]),
            "dist_kpc", "e_dist_kpc", solar_radius_kpc,
        ),
    }
    return pd.DataFrame(cm_rows), samples


def _sample_truncated_normal(
    rng: np.random.Generator,
    mu: np.ndarray,
    sigma: np.ndarray,
    n_draws: int,
    low: float = 0.05,
) -> np.ndarray:
    """Vectorized positive-truncated Gaussian sampler returning shape (n_sources, n_draws)."""
    n_src = len(mu)
    out = np.empty((n_src, n_draws), dtype=float)
    for i in range(n_src):
        m, s = float(mu[i]), float(sigma[i])
        if not np.isfinite(s) or s <= 0:
            out[i] = max(m, low)
            continue
        vals = rng.normal(m, s, size=n_draws)
        bad = vals <= low
        while np.any(bad):
            vals[bad] = rng.normal(m, s, size=int(bad.sum()))
            bad = vals <= low
        out[i] = vals
    return out


def compute_junction_analysis(
    samples: dict[str, pd.DataFrame],
    df_new: pd.DataFrame,
    df_cepheids: pd.DataFrame,
    junction_xy: tuple[float, float],
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    seed: int = MC_SEED,
    n_draws: int = MC_N_DRAWS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute exact separations, coverage counts, and 10,000-draw MC uncertainties."""
    xj, yj = float(junction_xy[0]), float(junction_xy[1])
    rng = np.random.default_rng(seed)

    # Cepheid reference (Experiment B: <100 Myr, Q < 5, d <= 25 kpc, N = 983)
    ceph_q5 = df_cepheids[df_cepheids["is_disk_valid"] & df_cepheids["is_age_lt100"] & df_cepheids["is_quality_q5"]]
    ceph_all = df_cepheids[df_cepheids["is_disk_valid"] & df_cepheids["is_age_lt100"]]

    def _counts_for_xy(x: np.ndarray, y: np.ndarray) -> dict[str, int]:
        sep = np.hypot(x - xj, y - yj)
        return {f"r_{r:.1f}_kpc": int(np.sum(sep <= r)) for r in SEARCH_RADII_KPC}

    cov_rows: list[dict[str, Any]] = []
    for label, sdf in [
        ("Xu2023_baseline_204", samples["baseline"]),
        ("Lin2026_new_7_far_side", samples["lin_7_far_side"]),
        ("Updated_Xu_plus_Lin", samples["updated"]),
        ("Expanded_plus_TableB1", samples["expanded"]),
        ("Cepheids_lt100Myr_Qlt5_983", ceph_q5),
        ("Cepheids_lt100Myr_all_1000", ceph_all),
    ]:
        row: dict[str, Any] = {"sample": label, "n_total": int(len(sdf))}
        row.update(_counts_for_xy(sdf["x_kpc"].to_numpy(dtype=float), sdf["y_kpc"].to_numpy(dtype=float)))
        cov_rows.append(row)

    # Per-source separations & MC intervals for the 7 new Lin far-side masers across S1, S2, S3
    lin7 = df_new[df_new["is_far_side"]].copy().reset_index(drop=True)
    src_rows: list[dict[str, Any]] = []
    for _, r in lin7.iterrows():
        l_deg = float(r["l_deg"])
        b_deg = float(r["b_deg"])
        l_rad, b_rad = math.radians(l_deg), math.radians(b_deg)

        def _sep_arr(d_arr: np.ndarray) -> np.ndarray:
            dp = d_arr * math.cos(b_rad)
            x = dp * math.sin(l_rad)
            y = solar_radius_kpc - dp * math.cos(l_rad)
            return np.hypot(x - xj, y - yj)

        # S1: Adopted distance (primary)
        d_s1 = float(r["distance_adopted_kpc"])
        ed_s1 = float(r["distance_adopted_error_kpc"])
        s1_nom = float(_sep_arr(np.array([d_s1]))[0])
        s1_mc_d = _sample_truncated_normal(rng, np.array([d_s1]), np.array([ed_s1]), n_draws)[0]
        s1_mc = _sep_arr(s1_mc_d)

        # S2: 3DKD distance (sensitivity)
        d_s2 = float(r["distance_3dkd_kpc"])
        ed_s2 = float(r["distance_3dkd_error_kpc"])
        s2_nom = float(_sep_arr(np.array([d_s2]))[0])
        s2_mc_d = _sample_truncated_normal(rng, np.array([d_s2]), np.array([ed_s2]), n_draws)[0]
        s2_mc = _sep_arr(s2_mc_d)

        # S3: Parallax likelihood alone (EDSD L=2 kpc, plus uniform prior sensitivity)
        s3_edsd = compute_parallax_likelihood_stats(float(r["parallax_mas"]), float(r["parallax_error_mas"]), prior="edsd_2kpc")
        s3_unif = compute_parallax_likelihood_stats(float(r["parallax_mas"]), float(r["parallax_error_mas"]), prior="uniform")
        cdf_e = np.cumsum(s3_edsd["pdf"])
        cdf_e /= cdf_e[-1]
        s3_mc_d = np.interp(rng.random(n_draws), cdf_e, s3_edsd["d_grid_kpc"])
        s3_mc = _sep_arr(s3_mc_d)

        rec: dict[str, Any] = {
            "source_id": r["source_id"],
            "l_deg": l_deg,
            "b_deg": b_deg,
            "parallax_mas": float(r["parallax_mas"]),
            "parallax_error_mas": float(r["parallax_error_mas"]),
            "frac_plx_err": float(r["parallax_error_mas"] / r["parallax_mas"]),
            "s1_d_kpc": d_s1,
            "s1_e_d_kpc": ed_s1,
            "s1_sep_nominal_kpc": s1_nom,
            "s1_sep_median_kpc": float(np.median(s1_mc)),
            "s1_sep_p16_kpc": float(np.percentile(s1_mc, 16.0)),
            "s1_sep_p84_kpc": float(np.percentile(s1_mc, 84.0)),
            "s1_sep_p025_kpc": float(np.percentile(s1_mc, 2.5)),
            "s1_sep_p975_kpc": float(np.percentile(s1_mc, 97.5)),
            "s2_d_3dkd_kpc": d_s2,
            "s2_e_d_3dkd_kpc": ed_s2,
            "s2_sep_nominal_kpc": s2_nom,
            "s2_sep_median_kpc": float(np.median(s2_mc)),
            "s2_sep_p16_kpc": float(np.percentile(s2_mc, 16.0)),
            "s2_sep_p84_kpc": float(np.percentile(s2_mc, 84.0)),
            "s3_edsd2_d_med_kpc": s3_edsd["d_median_kpc"],
            "s3_edsd2_d_p16_kpc": s3_edsd["d_p16_kpc"],
            "s3_edsd2_d_p84_kpc": s3_edsd["d_p84_kpc"],
            "s3_unif_d_med_kpc": s3_unif["d_median_kpc"],
            "s3_edsd2_sep_med_kpc": float(np.median(s3_mc)),
            "s3_edsd2_sep_p16_kpc": float(np.percentile(s3_mc, 16.0)),
            "s3_edsd2_sep_p84_kpc": float(np.percentile(s3_mc, 84.0)),
            "preferred_arm": r["preferred_arm"],
            "preferred_arm_prob": float(r["preferred_arm_probability"]),
            "alternative_arm": r["alternative_arm"],
            "alternative_arm_prob": float(r["alternative_arm_probability"]),
        }
        for rad in SEARCH_RADII_KPC:
            rec[f"s1_prob_le_{rad:.1f}kpc"] = float(np.mean(s1_mc <= rad))
            rec[f"s2_prob_le_{rad:.1f}kpc"] = float(np.mean(s2_mc <= rad))
            rec[f"s3_edsd2_prob_le_{rad:.1f}kpc"] = float(np.mean(s3_mc <= rad))
        src_rows.append(rec)

    # Full-sample 10,000-draw MC expected count distributions (S1 adopted / Xu baseline errors)
    mc_rows: list[dict[str, Any]] = []
    for sample_name in ("baseline", "lin_7_far_side", "updated", "expanded"):
        sdf = samples[sample_name]
        mu = sdf["dist_kpc"].to_numpy(dtype=float)
        sig = sdf["e_dist_kpc"].to_numpy(dtype=float)
        # Keep only sources with finite positive distances/errors (cap noisy Xu inv-plx σ for stability)
        sig_clean = np.where(np.isfinite(sig) & (sig > 0), sig, 0.0)
        d_draws = _sample_truncated_normal(rng, mu, sig_clean, n_draws)
        l_rad = np.deg2rad(sdf["l_deg"].to_numpy(dtype=float))[:, None]
        b_rad = np.deg2rad(sdf["b_deg"].to_numpy(dtype=float))[:, None]
        dp = d_draws * np.cos(b_rad)
        xs = dp * np.sin(l_rad)
        ys = solar_radius_kpc - dp * np.cos(l_rad)
        seps = np.hypot(xs - xj, ys - yj)
        for rad in SEARCH_RADII_KPC:
            cnts = np.sum(seps <= rad, axis=0)
            mc_rows.append({
                "sample": sample_name,
                "radius_kpc": rad,
                "n_draws": n_draws,
                "mean_count": float(np.mean(cnts)),
                "median_count": float(np.median(cnts)),
                "p16_count": float(np.percentile(cnts, 16.0)),
                "p84_count": float(np.percentile(cnts, 84.0)),
                "p025_count": float(np.percentile(cnts, 2.5)),
                "p975_count": float(np.percentile(cnts, 97.5)),
                "prob_ge_1": float(np.mean(cnts >= 1)),
                "prob_ge_2": float(np.mean(cnts >= 2)),
            })

    return pd.DataFrame(cov_rows), pd.DataFrame(src_rows), pd.DataFrame(mc_rows)


def _polylines_from_global_df(
    df_pts: pd.DataFrame,
    df_meta: pd.DataFrame,
    model_id: str,
    constraint_statuses: set[str] | None = None,
    canonical_arm: str | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, str]]]:
    sub_meta = df_meta[df_meta["model_id"] == model_id]
    if constraint_statuses is not None:
        sub_meta = sub_meta[sub_meta["constraint_status"].isin(constraint_statuses)]
    if canonical_arm is not None:
        sub_meta = sub_meta[sub_meta["canonical_arm"] == canonical_arm]
    polys: list[tuple[np.ndarray, np.ndarray]] = []
    infos: list[dict[str, str]] = []
    for _, mrow in sub_meta.iterrows():
        g = df_pts[df_pts["segment_id"] == mrow["segment_id"]].sort_values("point_index")
        if len(g) < 2:
            continue
        polys.append((
            g["x_harmonized_kpc"].to_numpy(dtype=float),
            g["y_harmonized_kpc"].to_numpy(dtype=float),
        ))
        infos.append({
            "segment_id": str(mrow["segment_id"]),
            "canonical_arm": str(mrow["canonical_arm"]),
            "constraint_status": str(mrow["constraint_status"]),
            "geometry_origin": str(mrow["geometry_origin"]),
        })
    return polys, infos


def _nearest_polyline(
    px: np.ndarray,
    py: np.ndarray,
    polys: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact minimum distance and winning polyline index using geometry.distance_points_to_polylines."""
    if not polys:
        return np.full(px.shape, np.inf), np.full(px.shape, -1, dtype=int)
    dmat = np.vstack([distance_points_to_polylines(px, py, [poly]) for poly in polys])
    best_idx = np.argmin(dmat, axis=0)
    best_d = dmat[best_idx, np.arange(len(px))]
    return best_d, best_idx


def compute_model_residuals(
    df_new: pd.DataFrame,
    df_r19: pd.DataFrame,
    df_x23: pd.DataFrame,
    df_meta: pd.DataFrame,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> pd.DataFrame:
    """Compare the 7 Lin far-side sources against A7 fitted & extended R19/X23 networks."""
    lin7 = project_masers_galactocentric(
        df_new[df_new["is_far_side"]].copy().reset_index(drop=True),
        "distance_adopted_kpc", "distance_adopted_error_kpc", solar_radius_kpc,
    )
    px = lin7["x_kpc"].to_numpy(dtype=float)
    py = lin7["y_kpc"].to_numpy(dtype=float)

    configs = [
        ("R19_fitted_only", df_r19, "R19", {"primary_fit"}),
        ("R19_extended_bdc_v24", df_r19, "R19", {"primary_fit", "additional_observational_constraint", "proposed_extension", "hypothetical_connection"}),
        ("X23_fitted_maser_only", df_x23, "X23", {"primary_fit"}),
        ("X23_extended_fig5", df_x23, "X23", {"primary_fit", "additional_observational_constraint", "proposed_extension", "hypothetical_connection"}),
    ]
    rows: list[dict[str, Any]] = []
    for label, df_pts, mid, statuses in configs:
        polys, infos = _polylines_from_global_df(df_pts, df_meta, mid, statuses)
        dists, seg_idx = _nearest_polyline(px, py, polys)
        polys_sgr, _ = _polylines_from_global_df(df_pts, df_meta, mid, statuses, canonical_arm="Sagittarius-Carina")
        polys_per, _ = _polylines_from_global_df(df_pts, df_meta, mid, statuses, canonical_arm="Perseus")
        d_sgr = distance_points_to_polylines(px, py, polys_sgr) if polys_sgr else np.full(len(px), np.nan)
        d_per = distance_points_to_polylines(px, py, polys_per) if polys_per else np.full(len(px), np.nan)
        for i, r in lin7.iterrows():
            info = infos[int(seg_idx[i])]
            rows.append({
                "source_id": r["source_id"],
                "preferred_arm_lin": r["preferred_arm"],
                "model_domain": label,
                "nearest_dist_kpc": float(dists[i]),
                "nearest_segment_id": info["segment_id"],
                "nearest_canonical_arm": info["canonical_arm"],
                "nearest_constraint_status": info["constraint_status"],
                "nearest_geometry_origin": info["geometry_origin"],
                "dist_to_sgr_carina_kpc": float(d_sgr[i]),
                "dist_to_perseus_kpc": float(d_per[i]),
            })
    return pd.DataFrame(rows)


def compute_arm_association_sensitivity(
    df_new: pd.DataFrame,
    df_r19: pd.DataFrame,
    df_x23: pd.DataFrame,
    df_meta: pd.DataFrame,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> pd.DataFrame:
    """Compare scenarios A (proximity only), B (preferred), and C (alternative for ambiguous)."""
    lin7 = project_masers_galactocentric(
        df_new[df_new["is_far_side"]].copy().reset_index(drop=True),
        "distance_adopted_kpc", "distance_adopted_error_kpc", solar_radius_kpc,
    )
    px = lin7["x_kpc"].to_numpy(dtype=float)
    py = lin7["y_kpc"].to_numpy(dtype=float)
    ext_stat = {"primary_fit", "additional_observational_constraint", "proposed_extension", "hypothetical_connection"}

    out_rows: list[dict[str, Any]] = []
    for mid, df_pts in [("R19", df_r19), ("X23", df_x23)]:
        polys_sgr, _ = _polylines_from_global_df(df_pts, df_meta, mid, ext_stat, canonical_arm="Sagittarius-Carina")
        polys_per, _ = _polylines_from_global_df(df_pts, df_meta, mid, ext_stat, canonical_arm="Perseus")
        d_sgr = distance_points_to_polylines(px, py, polys_sgr)
        d_per = distance_points_to_polylines(px, py, polys_per)

        for i, r in lin7.iterrows():
            pref = str(r["preferred_arm"])
            alt = str(r["alternative_arm"])
            is_ambig = str(r["source_id"]) in {"G011.90-00.10", "G015.09+00.19"}
            prox_arm = "Sagittarius" if d_sgr[i] <= d_per[i] else "Perseus"
            alt_use = alt if (is_ambig and alt in {"Sagittarius", "Perseus"}) else pref
            for scen, chosen in [
                ("A_proximity_only", prox_arm),
                ("B_preferred_lin_table2", pref),
                ("C_alternative_for_ambiguous", alt_use),
            ]:
                d_chosen = float(d_sgr[i]) if chosen == "Sagittarius" else float(d_per[i])
                out_rows.append({
                    "model_extended": mid,
                    "scenario": scen,
                    "source_id": r["source_id"],
                    "is_ambiguous_junction_source": is_ambig,
                    "assigned_arm": chosen,
                    "pref_prob": float(r["preferred_arm_probability"]),
                    "alt_prob": float(r["alternative_arm_probability"]),
                    "dist_sgr_kpc": float(d_sgr[i]),
                    "dist_per_kpc": float(d_per[i]),
                    "dist_assigned_arm_kpc": d_chosen,
                })
    return pd.DataFrame(out_rows)


def compute_lin_table3_diagnostic(
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    seed: int = MC_SEED,
    n_draws: int = MC_N_DRAWS,
) -> dict[str, Any]:
    """Secondary diagnostic: reconstruct Lin Table 3 local fits and illustrative MC sensitivity."""
    sgr_p = LIN_TABLE_3_FITS["Sagittarius"]
    per_p = LIN_TABLE_3_FITS["Perseus"]

    def _r_curve(p: dict[str, float], beta_deg: np.ndarray) -> np.ndarray:
        return p["r_ref_kpc"] * np.exp(-np.deg2rad(beta_deg - p["beta_ref_deg"]) * math.tan(math.radians(p["pitch_deg"])))

    # Common observed azimuth range (~22 to 70 deg in Q1)
    beta_common = np.linspace(22.0, 70.0, 241)
    sep_common = _r_curve(per_p, beta_common) - _r_curve(sgr_p, beta_common)

    # Analytical extrapolated intersection (assuming single constant pitch angles)
    def _intersect(r1: float, b1: float, psi1: float, r2: float, b2: float, psi2: float) -> float | None:
        t1 = math.tan(math.radians(psi1))
        t2 = math.tan(math.radians(psi2))
        if abs(t2 - t1) < 1e-9:
            return None
        rhs = math.log(r2 / r1) + math.radians(b2) * t2 - math.radians(b1) * t1
        return math.degrees(rhs / (t2 - t1))

    b_int = _intersect(
        sgr_p["r_ref_kpc"], sgr_p["beta_ref_deg"], sgr_p["pitch_deg"],
        per_p["r_ref_kpc"], per_p["beta_ref_deg"], per_p["pitch_deg"],
    )
    r_int = float(_r_curve(sgr_p, np.array([b_int]))[0]) if b_int is not None else float("nan")
    x_nat, y_nat = galactocentric_polar_to_cartesian(r_int, b_int) if b_int is not None else (np.nan, np.nan)
    y_harm = float(y_nat) + (solar_radius_kpc - LIN_2026_NATIVE_RSUN_KPC) if np.isfinite(y_nat) else float("nan")
    d_hel, l_hel = galactocentric_to_heliocentric_plane(float(x_nat), y_harm, solar_radius_kpc)

    # Illustrative MC sensitivity assuming independent parameters (covariance matrix unavailable)
    rng = np.random.default_rng(seed + 1)
    r1_s = rng.normal(sgr_p["r_ref_kpc"], sgr_p["e_r_ref_kpc"], n_draws)
    p1_s = rng.normal(sgr_p["pitch_deg"], sgr_p["e_pitch_deg"], n_draws)
    r2_s = rng.normal(per_p["r_ref_kpc"], per_p["e_r_ref_kpc"], n_draws)
    p2_s = rng.normal(per_p["pitch_deg"], per_p["e_pitch_deg"], n_draws)
    t1_s = np.tan(np.deg2rad(p1_s))
    t2_s = np.tan(np.deg2rad(p2_s))
    valid = (t2_s - t1_s) > 0.02
    b_mc = np.rad2deg((np.log(r2_s[valid] / r1_s[valid]) + np.deg2rad(40.0) * t2_s[valid] - np.deg2rad(22.0) * t1_s[valid]) / (t2_s[valid] - t1_s[valid]))
    # Keep physically plausible inner-disk extrapolated intersections (beta in [60, 270] deg)
    plaus = b_mc[(b_mc >= 60.0) & (b_mc <= 270.0)]

    return {
        "common_azimuth_deg": [22.0, 70.0],
        "radial_sep_at_22deg_kpc": float(sep_common[0]),
        "radial_sep_at_40deg_kpc": float(_r_curve(per_p, np.array([40.0]))[0] - _r_curve(sgr_p, np.array([40.0]))[0]),
        "radial_sep_at_70deg_kpc": float(sep_common[-1]),
        "extrapolated_intersection_nominal": {
            "beta_deg": float(b_int) if b_int is not None else None,
            "radius_native_kpc": r_int,
            "x_harmonized_kpc": float(x_nat),
            "y_harmonized_kpc": y_harm,
            "heliocentric_distance_kpc": float(d_hel),
            "galactic_longitude_deg": float(l_hel),
        },
        "mc_sensitivity_illustrative_independent_params": {
            "n_draws_total": n_draws,
            "n_plausible_60_270deg": int(len(plaus)),
            "beta_median_deg": float(np.median(plaus)) if len(plaus) else None,
            "beta_p16_deg": float(np.percentile(plaus, 16.0)) if len(plaus) else None,
            "beta_p84_deg": float(np.percentile(plaus, 84.0)) if len(plaus) else None,
            "caveat": "Illustrative only: published Table 3 parameter covariance matrix is unavailable.",
        },
    }


def run_b5_pipeline(
    base_dir: Path,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    seed: int = MC_SEED,
    n_draws: int = MC_N_DRAWS,
) -> dict[str, Any]:
    """Execute full Experiment B5 numerical pipeline without modifying A1-A7 or B1-B4."""
    # Load existing validated catalogs & A7 global network tables
    df_xu = load_xu2023_masers(base_dir / "data" / "catalogs" / "xu2023_masers.tsv", solar_radius_kpc=solar_radius_kpc)
    df_ceph = load_skowron2025_cepheids(base_dir / "data" / "catalogs" / "skowron2025_cepheids.tsv", solar_radius_kpc=solar_radius_kpc)
    df_r19 = pd.read_csv(base_dir / "data" / "global_networks" / "reid_2019_global.csv")
    df_x23 = pd.read_csv(base_dir / "data" / "global_networks" / "xu_2023_global.csv")
    df_meta = pd.read_csv(base_dir / "data" / "global_networks" / "global_network_segments.csv")

    # Exact Xu (2023) Perseus-Sagittarius nominal intersection from Experiment A7
    models = load_all_models(base_dir / "data" / "models")
    x23_map = {s.segment_id: s for s in models["X23_maser"]}
    inter = find_log_spiral_intersection(x23_map["X23_maser_Perseus"], x23_map["X23_maser_Sagittarius"])
    assert inter is not None
    x_j, y_j_nat = galactocentric_polar_to_cartesian(float(inter["radius_kpc"]), float(inter["beta_deg"]))
    y_j_harm = float(y_j_nat) + (solar_radius_kpc - LIN_2026_NATIVE_RSUN_KPC)
    junction_xy = (float(x_j), y_j_harm)

    # 1. Build Lin catalogs
    df_new = build_lin_new_masers_df()
    df_b1 = build_lin_far_side_compilation_df(df_new)

    # 2. Cross-match & build 3 samples
    df_cm, samples = crossmatch_catalogs(df_xu, df_new, df_b1, solar_radius_kpc=solar_radius_kpc)

    # 3. Junction coverage + 10,000-draw MC across S1, S2, S3
    df_cov, df_src_junc, df_mc = compute_junction_analysis(
        samples, df_new, df_ceph, junction_xy,
        solar_radius_kpc=solar_radius_kpc, seed=seed, n_draws=n_draws,
    )

    # 4. Model residuals vs A7 fitted & extended R19/X23
    df_res = compute_model_residuals(df_new, df_r19, df_x23, df_meta, solar_radius_kpc=solar_radius_kpc)

    # 5. Arm-association sensitivity (A/B/C)
    df_assoc = compute_arm_association_sensitivity(df_new, df_r19, df_x23, df_meta, solar_radius_kpc=solar_radius_kpc)

    # 6. Secondary diagnostic: Table 3 local fits
    table3_diag = compute_lin_table3_diagnostic(solar_radius_kpc=solar_radius_kpc, seed=seed, n_draws=n_draws)

    provenance = {
        "experiment": "B5_far_side_maser_constraints",
        "primary_reference": {
            "citation": "Lin, Z. H., Xu, Y., Reid, M., Li, J. J., & Bian, S. B. (2026). ApJS, 287, 31.",
            "doi": LIN_2026_DOI,
            "arxiv_id": LIN_2026_ARXIV,
            "source_file": "data/far_side_masers/raw/lin_2026/lin_2026_2609.34219.pdf (tables extracted verbatim from arXiv e-print draft_en_vr2.tex)",
            "native_solar_radius_kpc": LIN_2026_NATIVE_RSUN_KPC,
        },
        "harmonized_solar_radius_kpc": float(solar_radius_kpc),
        "mc_seed": seed,
        "mc_n_draws": n_draws,
        "xu2023_nominal_junction": {
            "beta_deg": float(inter["beta_deg"]),
            "radius_native_kpc": float(inter["radius_kpc"]),
            "x_harmonized_kpc": float(x_j),
            "y_harmonized_kpc": y_j_harm,
            "heliocentric_distance_kpc": float(inter["heliocentric_distance_kpc"]),
            "galactic_longitude_deg": float(inter["galactic_longitude_deg"]),
        },
        "counts": {
            "table_1_new_total": int(len(df_new)),
            "table_1_far_side": int(df_new["is_far_side"].sum()),
            "table_b1_total": int(len(df_b1)),
            "table_b1_sagittarius": int((df_b1["assigned_arm_b1"] == "Sagittarius").sum()),
            "table_b1_perseus": int((df_b1["assigned_arm_b1"] == "Perseus").sum()),
            "baseline_xu2023": int(len(samples["baseline"])),
            "updated_xu_plus_lin": int(len(samples["updated"])),
            "expanded_plus_b1": int(len(samples["expanded"])),
        },
        "methodological_precautions": [
            "Adopted distances (S1) combine VLBI parallax with 3DKD kinematic constraints (V_LSR, mu_l*, mu_b, w_kin=0.85, sigma_disp=10 km/s); they are not purely geometric.",
            "S3 parallax-only analysis evaluates the exact measurement likelihood L(d) without inverting noisy parallaxes, reporting sensitivity to both EDSD (L=2 kpc) and uniform distance priors.",
            "Lin Table 2 association probabilities use Reid et al. (2019) arm prescriptions as priors and cannot serve as independent Bayesian evidence comparing Reid vs. Xu.",
            "Shorter distances to extended spiral arms naturally occur for longer/denser networks; Table 2 fitting domains and extended networks are reported separately.",
        ],
        "table_3_secondary_diagnostic": table3_diag,
    }

    return {
        "df_new": df_new,
        "df_b1": df_b1,
        "df_crossmatch": df_cm,
        "samples": samples,
        "df_cepheids": df_ceph,
        "df_r19": df_r19,
        "df_x23": df_x23,
        "df_meta": df_meta,
        "df_coverage": df_cov,
        "df_src_junction": df_src_junc,
        "df_mc": df_mc,
        "df_residuals": df_res,
        "df_assoc": df_assoc,
        "junction_xy": junction_xy,
        "provenance": provenance,
    }
