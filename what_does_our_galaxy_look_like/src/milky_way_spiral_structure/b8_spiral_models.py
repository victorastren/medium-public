"""Experiment B8: Extended spiral-arm model library (10 primary + 4 Lin age variants + 3 historical benchmarks).

Strictly imports and preserves all 7 B7 models (extended_spiral_models.py unmodified).
New models:
  Mandatory primary additions (bringing primary set to 10 models):
    - TC93       : Taylor & Cordes (1993) ApJ 411, 674 — Table 1 cubic spline (4 arms, R_0 = 8.5 kpc)
    - CG21       : Castro-Ginard et al. (2021) A&A 652, A162 — Table 1 log spirals (4 arms, R_0 = 8.178 kpc)
    - L26_NEW    : Lin et al. (2026a) ApJL 1009, L33 — Table 3 "New" morphology (7 arms, R_0 = 8.15 kpc)

  Age-dependent Lin (2026a) Table 3 refits (NOT independent observational models):
    - L26_R19_A  : Reid-based refit, 20–60 Myr (5 arms)
    - L26_R19_B  : Reid-based refit, 60–100 Myr (5 arms)
    - L26_X23_A  : Xu-based refit, 20–60 Myr (7 arms)
    - L26_X23_B  : Xu-based refit, 60–100 Myr (7 arms)

  Supplementary historical / alternative benchmarks (separate from primary 10):
    - V95        : Vallée (1995) ApJ 454, 119 (doi:10.1086/176470) — 4-arm 12.5 deg log spiral (R_0 = 8.0 kpc)
    - D00_NIR    : Drimmel (2000) A&A 358, L13 (astro-ph/0005241) — 2 main NIR stellar arms ONLY (no interarms)
    - LEM22      : Lemasle et al. (2022) A&A 668, A40 — Table 4 Cepheid (<150 Myr) segments (18 segments)

  Earlier Gaia observational overdensity maps (NOT analytical spiral-arm models):
    - P21_MAP    : Poggio et al. (2021) Gaia EDR3 UMS overdensity grid (121x121, [-6, +6] kpc)
    - G23_MAP    : Gaia Collaboration et al. (2023) Gaia DR3 OB-star overdensity grid (121x121, [-6, +6] kpc)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_cartesian_to_polar,
    galactocentric_to_heliocentric_plane,
    harmonize_galactocentric_cartesian,
)
from .extended_spiral_models import (
    B7_MODEL_COLORS,
    B7_MODEL_LABELS,
    B7_MODEL_TRACERS,
    EXTENDED_COMPARISON_MODELS,
    GAIA_COMPARISON_MODELS,
    ExtendedSpiralSegment,
    build_all_b7_models,
)


def _resample_polyline(
    x: np.ndarray,
    y: np.ndarray,
    max_step_kpc: float = 0.008,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a 2D polyline uniformly by arc length so step size <= max_step_kpc."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[ok], ya[ok]
    if len(xa) < 2:
        return xa, ya
    ds = np.hypot(np.diff(xa), np.diff(ya))
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    total = float(cum[-1])
    if total <= 0.0:
        return xa, ya
    n_pts = max(2, int(np.ceil(total / max_step_kpc)) + 1)
    s_new = np.linspace(0.0, total, n_pts)
    return np.interp(s_new, cum, xa), np.interp(s_new, cum, ya)

# ---------------------------------------------------------------------------
# Model groups & metadata
# ---------------------------------------------------------------------------

B8_NEW_PRIMARY_MODELS = ["TC93", "CG21", "L26_NEW"]
B8_PRIMARY_MODELS = [*EXTENDED_COMPARISON_MODELS, *B8_NEW_PRIMARY_MODELS]  # 10 models
B8_LIN_AGE_VARIANTS = ["L26_R19_A", "L26_R19_B", "L26_X23_A", "L26_X23_B"]
B8_HISTORICAL_BENCHMARKS = ["V95", "D00_NIR", "LEM22"]
B8_ALL_MODELS = [*B8_PRIMARY_MODELS, *B8_LIN_AGE_VARIANTS, *B8_HISTORICAL_BENCHMARKS]

B8_COMPARISON_GROUPS = {
    "GAIA_DR3_MODELS": ["TC93", "L06", "R19"],
    "GAIA_DR4_MODELS": list(GAIA_COMPARISON_MODELS),
    "GLOBAL_MORPHOLOGIES": ["R19", "X23", "L26_NEW", "TC93"],
    "GAIA_STELLAR_SEGMENTS": ["CG21", "D25", "L26_NEW", "LEM22"],
    "R19_X23_COMMON": ["R19", "X23"],
    "ALL_B8_PRIMARY": list(B8_PRIMARY_MODELS),
}

B8_MODEL_LABELS = {
    **B7_MODEL_LABELS,
    "TC93": "Taylor & Cordes (1993)",
    "CG21": "Castro-Ginard (2021)",
    "L26_NEW": "Lin (2026a, updated)",
    "L26_R19_A": "Lin (2026a, R19 20–60 Myr)",
    "L26_R19_B": "Lin (2026a, R19 60–100 Myr)",
    "L26_X23_A": "Lin (2026a, X23 20–60 Myr)",
    "L26_X23_B": "Lin (2026a, X23 60–100 Myr)",
    "V95": "Vallée (1995)",
    "D00_NIR": "Drimmel (2000, NIR 2-arm)",
    "LEM22": "Lemasle (2022, <150 Myr)",
}

B8_MODEL_TRACERS = {
    **B7_MODEL_TRACERS,
    "TC93": "H II regions & electron density",
    "CG21": "Gaia EDR3 OCs & HMSFRs",
    "L26_NEW": "Young classical Cepheids (20–60 Myr)",
    "L26_R19_A": "Young Cepheids (20–60 Myr)",
    "L26_R19_B": "Young Cepheids (60–100 Myr)",
    "L26_X23_A": "Young Cepheids (20–60 Myr)",
    "L26_X23_B": "Young Cepheids (60–100 Myr)",
    "V95": "Multi-tracer synthesis",
    "D00_NIR": "COBE/DIRBE NIR stars",
    "LEM22": "Classical Cepheids (<150 Myr)",
}

B8_MODEL_COLORS = {
    **B7_MODEL_COLORS,
    "TC93": "#475569",       # Slate gray (historical)
    "CG21": "#0284C7",       # Cerulean blue (Gaia EDR3 OCs)
    "L26_NEW": "#BE123C",    # Crimson (Lin 2026a updated)
    "L26_R19_A": "#3B82F6",
    "L26_R19_B": "#1E40AF",
    "L26_X23_A": "#DB2777",
    "L26_X23_B": "#831843",
    "V95": "#6D28D9",        # Purple (historical)
    "D00_NIR": "#0D9488",    # Teal-green (NIR 2-arm)
    "LEM22": "#CA8A04",      # Ochre gold (Cepheid segments)
}

# ---------------------------------------------------------------------------
# 1. Verbatim published parameter tables
# ---------------------------------------------------------------------------

# Taylor & Cordes (1993), ApJ 411, 674, Table 1 (anchor points: theta_deg, r_kpc)
# Verified against pinned SpiralMap TaylorCordesSpiral (native R_0 = 8.5 kpc).
# Native arm names preserved until mapped to modern counterparts.
TC93_TABLE1: dict[str, dict[str, Any]] = {
    "Arm1": {
        "canonical": "Norma",
        "theta_deg": [164.0, 200.0, 240.0, 280.0, 290.0, 315.0, 330.0],
        "r_kpc": [3.53, 3.76, 4.44, 5.24, 5.36, 5.81, 5.81],
    },
    "Arm2": {
        "canonical": "Scutum-Centaurus",
        "theta_deg": [63.0, 120.0, 160.0, 200.0, 220.0, 250.0, 288.0],
        "r_kpc": [3.76, 4.56, 4.79, 5.70, 6.49, 7.29, 8.20],
    },
    "Arm3": {
        "canonical": "Sagittarius-Carina",
        "theta_deg": [52.0, 120.0, 170.0, 180.0, 200.0, 220.0, 252.0],
        "r_kpc": [4.90, 6.27, 6.49, 6.95, 8.20, 8.89, 9.57],
    },
    "Arm4": {
        "canonical": "Perseus",
        "theta_deg": [20.0, 70.0, 100.0, 160.0, 180.0, 200.0, 223.0],
        "r_kpc": [5.92, 7.06, 7.86, 9.68, 10.37, 11.39, 12.08],
    },
}

# Castro-Ginard et al. (2021), A&A 652, A162 (arXiv:2105.04590), Table 1
# Native R_0 = 8.178 kpc (GRAVITY Collaboration 2019, Section 3 of CG21).
# Azimuth theta_G = 0 along Sun-GC line (anticenter=+Y), positive toward Galactic rotation (+X / Q1).
CG21_TABLE1: list[dict[str, Any]] = [
    {"arm": "Perseus", "canonical": "Perseus", "n_oc": 56, "n_hmsfr": 24, "beta_ref_deg": -13.0, "beta_min_deg": -20.9, "beta_max_deg": 88.2, "r_ref_kpc": 10.88, "e_r_ref_kpc": 0.04, "pitch_deg": 9.8, "e_pitch_deg": 0.9},
    {"arm": "Local", "canonical": "Local", "n_oc": 121, "n_hmsfr": 25, "beta_ref_deg": -2.3, "beta_min_deg": -26.9, "beta_max_deg": 26.6, "r_ref_kpc": 8.69, "e_r_ref_kpc": 0.01, "pitch_deg": 8.9, "e_pitch_deg": 1.3},
    {"arm": "Sagittarius", "canonical": "Sagittarius-Carina", "n_oc": 61, "n_hmsfr": 18, "beta_ref_deg": 3.5, "beta_min_deg": -39.3, "beta_max_deg": 67.7, "r_ref_kpc": 7.10, "e_r_ref_kpc": 0.01, "pitch_deg": 10.6, "e_pitch_deg": 0.8},
    {"arm": "Scutum", "canonical": "Scutum-Centaurus", "n_oc": 26, "n_hmsfr": 17, "beta_ref_deg": -4.8, "beta_min_deg": -32.7, "beta_max_deg": 100.9, "r_ref_kpc": 6.02, "e_r_ref_kpc": 0.02, "pitch_deg": 14.9, "e_pitch_deg": 1.6},
]

# Lin et al. (2026a), ApJL 1009, L33 (arXiv:2609.34208 draft_en_v10.tex), Table 3 — VERBATIM
# Native R_0 = 8.15 kpc (Reid et al. 2019). ln(R/R_ref) = -(beta - beta_ref) * tan(psi).
L26_TABLE3: list[dict[str, Any]] = [
    # --- R19 refits, subsample A (20-60 Myr) ---
    {"model_id": "L26_R19_A", "arm_name": "Norma-Outer", "canonical": "Norma", "age_subsample": "20-60 Myr", "n_tracers": 47, "beta_min_deg": 4.0, "beta_max_deg": 409.0, "r_ref_kpc": 6.23, "e_r_ref_kpc": 0.09, "beta_ref_deg": 241.0, "pitch_deg": 9.75, "e_pitch_deg": 0.29, "width_kpc": 0.58},
    {"model_id": "L26_R19_A", "arm_name": "Scutum-Centaurus-OSC", "canonical": "Scutum-Centaurus", "age_subsample": "20-60 Myr", "n_tracers": 81, "beta_min_deg": -280.0, "beta_max_deg": 98.0, "r_ref_kpc": 6.08, "e_r_ref_kpc": 0.06, "beta_ref_deg": 241.0, "pitch_deg": 10.51, "e_pitch_deg": 0.30, "width_kpc": 0.64},
    {"model_id": "L26_R19_A", "arm_name": "Sagittarius-Carina", "canonical": "Sagittarius-Carina", "age_subsample": "20-60 Myr", "n_tracers": 62, "beta_min_deg": -118.0, "beta_max_deg": 76.0, "r_ref_kpc": 7.50, "e_r_ref_kpc": 0.07, "beta_ref_deg": -16.3, "pitch_deg": 11.15, "e_pitch_deg": 0.58, "width_kpc": 0.57},
    {"model_id": "L26_R19_A", "arm_name": "Perseus", "canonical": "Perseus", "age_subsample": "20-60 Myr", "n_tracers": 26, "beta_min_deg": -24.0, "beta_max_deg": 219.0, "r_ref_kpc": 8.50, "e_r_ref_kpc": 0.12, "beta_ref_deg": 44.5, "pitch_deg": 11.10, "e_pitch_deg": 1.11, "width_kpc": 0.57},
    {"model_id": "L26_R19_A", "arm_name": "Local", "canonical": "Local", "age_subsample": "20-60 Myr", "n_tracers": 17, "beta_min_deg": -18.0, "beta_max_deg": 35.0, "r_ref_kpc": 8.09, "e_r_ref_kpc": 0.11, "beta_ref_deg": 12.3, "pitch_deg": 14.17, "e_pitch_deg": 2.32, "width_kpc": 0.41},
    # --- R19 refits, subsample B (60-100 Myr) ---
    {"model_id": "L26_R19_B", "arm_name": "Norma-Outer", "canonical": "Norma", "age_subsample": "60-100 Myr", "n_tracers": 76, "beta_min_deg": -38.0, "beta_max_deg": 387.0, "r_ref_kpc": 6.27, "e_r_ref_kpc": 0.09, "beta_ref_deg": 241.0, "pitch_deg": 9.22, "e_pitch_deg": 0.23, "width_kpc": 0.53},
    {"model_id": "L26_R19_B", "arm_name": "Scutum-Centaurus-OSC", "canonical": "Scutum-Centaurus", "age_subsample": "60-100 Myr", "n_tracers": 113, "beta_min_deg": -290.0, "beta_max_deg": 66.0, "r_ref_kpc": 6.14, "e_r_ref_kpc": 0.05, "beta_ref_deg": 241.0, "pitch_deg": 10.24, "e_pitch_deg": 0.25, "width_kpc": 0.59},
    {"model_id": "L26_R19_B", "arm_name": "Sagittarius-Carina", "canonical": "Sagittarius-Carina", "age_subsample": "60-100 Myr", "n_tracers": 198, "beta_min_deg": -155.0, "beta_max_deg": 61.0, "r_ref_kpc": 7.46, "e_r_ref_kpc": 0.03, "beta_ref_deg": -16.3, "pitch_deg": 13.04, "e_pitch_deg": 0.38, "width_kpc": 0.51},
    {"model_id": "L26_R19_B", "arm_name": "Perseus", "canonical": "Perseus", "age_subsample": "60-100 Myr", "n_tracers": 85, "beta_min_deg": -23.0, "beta_max_deg": 263.0, "r_ref_kpc": 8.66, "e_r_ref_kpc": 0.07, "beta_ref_deg": 44.5, "pitch_deg": 11.10, "e_pitch_deg": 0.69, "width_kpc": 0.60},
    {"model_id": "L26_R19_B", "arm_name": "Local", "canonical": "Local", "age_subsample": "60-100 Myr", "n_tracers": 64, "beta_min_deg": -30.0, "beta_max_deg": 36.0, "r_ref_kpc": 8.28, "e_r_ref_kpc": 0.06, "beta_ref_deg": 12.3, "pitch_deg": 7.93, "e_pitch_deg": 1.07, "width_kpc": 0.43},
    # --- X23 refits, subsample A (20-60 Myr) ---
    {"model_id": "L26_X23_A", "arm_name": "Norma", "canonical": "Norma", "age_subsample": "20-60 Myr", "n_tracers": 79, "beta_min_deg": -118.0, "beta_max_deg": 146.0, "r_ref_kpc": 5.55, "e_r_ref_kpc": 0.05, "beta_ref_deg": -7.7, "pitch_deg": 14.67, "e_pitch_deg": 0.66, "width_kpc": 0.50},
    {"model_id": "L26_X23_A", "arm_name": "Perseus", "canonical": "Perseus", "age_subsample": "20-60 Myr", "n_tracers": 48, "beta_min_deg": -35.0, "beta_max_deg": 371.0, "r_ref_kpc": 6.73, "e_r_ref_kpc": 0.09, "beta_ref_deg": 131.6, "pitch_deg": 9.59, "e_pitch_deg": 0.60, "width_kpc": 0.60},
    {"model_id": "L26_X23_A", "arm_name": "Centaurus", "canonical": "Scutum-Centaurus", "age_subsample": "20-60 Myr", "n_tracers": 17, "beta_min_deg": 267.0, "beta_max_deg": 344.0, "r_ref_kpc": 5.72, "e_r_ref_kpc": 0.11, "beta_ref_deg": 315.5, "pitch_deg": 7.77, "e_pitch_deg": 2.18, "width_kpc": 0.40},
    {"model_id": "L26_X23_A", "arm_name": "Sagittarius", "canonical": "Sagittarius-Carina", "age_subsample": "20-60 Myr", "n_tracers": 23, "beta_min_deg": 20.0, "beta_max_deg": 89.0, "r_ref_kpc": 6.21, "e_r_ref_kpc": 0.10, "beta_ref_deg": 46.5, "pitch_deg": 2.89, "e_pitch_deg": 3.08, "width_kpc": 0.45},
    {"model_id": "L26_X23_A", "arm_name": "Carina", "canonical": "Sagittarius-Carina", "age_subsample": "20-60 Myr", "n_tracers": 40, "beta_min_deg": -95.0, "beta_max_deg": 22.0, "r_ref_kpc": 8.11, "e_r_ref_kpc": 0.06, "beta_ref_deg": -29.4, "pitch_deg": 18.11, "e_pitch_deg": 0.68, "width_kpc": 0.44},
    {"model_id": "L26_X23_A", "arm_name": "Local", "canonical": "Local", "age_subsample": "20-60 Myr", "n_tracers": 25, "beta_min_deg": -38.0, "beta_max_deg": 57.0, "r_ref_kpc": 7.89, "e_r_ref_kpc": 0.08, "beta_ref_deg": 20.8, "pitch_deg": 13.53, "e_pitch_deg": 1.27, "width_kpc": 0.38},
    {"model_id": "L26_X23_A", "arm_name": "Outer", "canonical": "Outer", "age_subsample": "20-60 Myr", "n_tracers": 14, "beta_min_deg": 4.0, "beta_max_deg": 105.0, "r_ref_kpc": 11.65, "e_r_ref_kpc": 0.20, "beta_ref_deg": 57.0, "pitch_deg": 3.57, "e_pitch_deg": 1.89, "width_kpc": 0.62},
    # --- X23 refits, subsample B (60-100 Myr) ---
    {"model_id": "L26_X23_B", "arm_name": "Norma", "canonical": "Norma", "age_subsample": "60-100 Myr", "n_tracers": 88, "beta_min_deg": -100.0, "beta_max_deg": 143.0, "r_ref_kpc": 5.57, "e_r_ref_kpc": 0.06, "beta_ref_deg": -7.7, "pitch_deg": 16.00, "e_pitch_deg": 0.99, "width_kpc": 0.56},
    {"model_id": "L26_X23_B", "arm_name": "Perseus", "canonical": "Perseus", "age_subsample": "60-100 Myr", "n_tracers": 93, "beta_min_deg": -43.0, "beta_max_deg": 376.0, "r_ref_kpc": 6.69, "e_r_ref_kpc": 0.10, "beta_ref_deg": 131.6, "pitch_deg": 10.11, "e_pitch_deg": 0.40, "width_kpc": 0.58},
    {"model_id": "L26_X23_B", "arm_name": "Centaurus", "canonical": "Scutum-Centaurus", "age_subsample": "60-100 Myr", "n_tracers": 25, "beta_min_deg": 243.0, "beta_max_deg": 344.0, "r_ref_kpc": 5.52, "e_r_ref_kpc": 0.07, "beta_ref_deg": 315.5, "pitch_deg": 5.88, "e_pitch_deg": 1.63, "width_kpc": 0.41},
    {"model_id": "L26_X23_B", "arm_name": "Sagittarius", "canonical": "Sagittarius-Carina", "age_subsample": "60-100 Myr", "n_tracers": 36, "beta_min_deg": 17.0, "beta_max_deg": 119.0, "r_ref_kpc": 6.18, "e_r_ref_kpc": 0.08, "beta_ref_deg": 46.5, "pitch_deg": 3.83, "e_pitch_deg": 2.34, "width_kpc": 0.33},
    {"model_id": "L26_X23_B", "arm_name": "Carina", "canonical": "Sagittarius-Carina", "age_subsample": "60-100 Myr", "n_tracers": 135, "beta_min_deg": -124.0, "beta_max_deg": 25.0, "r_ref_kpc": 7.95, "e_r_ref_kpc": 0.04, "beta_ref_deg": -29.4, "pitch_deg": 18.32, "e_pitch_deg": 0.42, "width_kpc": 0.50},
    {"model_id": "L26_X23_B", "arm_name": "Local", "canonical": "Local", "age_subsample": "60-100 Myr", "n_tracers": 64, "beta_min_deg": -42.0, "beta_max_deg": 55.0, "r_ref_kpc": 7.97, "e_r_ref_kpc": 0.05, "beta_ref_deg": 20.8, "pitch_deg": 11.33, "e_pitch_deg": 0.70, "width_kpc": 0.37},
    {"model_id": "L26_X23_B", "arm_name": "Outer", "canonical": "Outer", "age_subsample": "60-100 Myr", "n_tracers": 45, "beta_min_deg": -41.0, "beta_max_deg": 116.0, "r_ref_kpc": 11.49, "e_r_ref_kpc": 0.12, "beta_ref_deg": 57.0, "pitch_deg": 3.60, "e_pitch_deg": 0.66, "width_kpc": 0.77},
    # --- Final updated model ("New", subsample A: 20-60 Myr) ---
    {"model_id": "L26_NEW", "arm_name": "Norma", "canonical": "Norma", "age_subsample": "20-60 Myr", "n_tracers": 77, "beta_min_deg": -118.0, "beta_max_deg": 146.0, "r_ref_kpc": 5.56, "e_r_ref_kpc": 0.04, "beta_ref_deg": -2.4, "pitch_deg": 14.86, "e_pitch_deg": 0.53, "width_kpc": 0.36},
    {"model_id": "L26_NEW", "arm_name": "Perseus", "canonical": "Perseus", "age_subsample": "20-60 Myr", "n_tracers": 53, "beta_min_deg": -35.0, "beta_max_deg": 374.0, "r_ref_kpc": 6.06, "e_r_ref_kpc": 0.10, "beta_ref_deg": 165.8, "pitch_deg": 9.48, "e_pitch_deg": 0.50, "width_kpc": 0.63},
    {"model_id": "L26_NEW", "arm_name": "Centaurus", "canonical": "Scutum-Centaurus", "age_subsample": "20-60 Myr", "n_tracers": 24, "beta_min_deg": -93.0, "beta_max_deg": 1.0, "r_ref_kpc": 5.31, "e_r_ref_kpc": 0.04, "beta_ref_deg": -41.4, "pitch_deg": 12.52, "e_pitch_deg": 0.17, "width_kpc": 0.17},
    {"model_id": "L26_NEW", "arm_name": "Sagittarius", "canonical": "Sagittarius-Carina", "age_subsample": "20-60 Myr", "n_tracers": 20, "beta_min_deg": 20.0, "beta_max_deg": 89.0, "r_ref_kpc": 6.17, "e_r_ref_kpc": 0.10, "beta_ref_deg": 49.3, "pitch_deg": 2.00, "e_pitch_deg": 3.09, "width_kpc": 0.44},
    {"model_id": "L26_NEW", "arm_name": "Carina", "canonical": "Sagittarius-Carina", "age_subsample": "20-60 Myr", "n_tracers": 40, "beta_min_deg": -95.0, "beta_max_deg": 22.0, "r_ref_kpc": 8.10, "e_r_ref_kpc": 0.06, "beta_ref_deg": -29.1, "pitch_deg": 18.09, "e_pitch_deg": 0.68, "width_kpc": 0.44},
    {"model_id": "L26_NEW", "arm_name": "Local", "canonical": "Local", "age_subsample": "20-60 Myr", "n_tracers": 24, "beta_min_deg": -38.0, "beta_max_deg": 57.0, "r_ref_kpc": 7.77, "e_r_ref_kpc": 0.08, "beta_ref_deg": 24.5, "pitch_deg": 13.56, "e_pitch_deg": 1.24, "width_kpc": 0.38},
    {"model_id": "L26_NEW", "arm_name": "Outer", "canonical": "Outer", "age_subsample": "20-60 Myr", "n_tracers": 12, "beta_min_deg": 4.0, "beta_max_deg": 101.0, "r_ref_kpc": 11.27, "e_r_ref_kpc": 0.25, "beta_ref_deg": 63.2, "pitch_deg": 5.33, "e_pitch_deg": 2.65, "width_kpc": 0.69},
]

# Vallée (1995), ApJ 454, 119 (doi:10.1086/176470 — NOT the unrelated Markarian 1066 citation in SpiralMap docs!)
# Verified parameters from pinned SpiralMap spiral_vallee: R_0 = 8.0 kpc, r0 = 2.5 kpc, pitch = 12.5 deg, 3 <= R <= 13 kpc.
V95_PARAMS: list[dict[str, Any]] = [
    {"arm": "Scutum", "canonical": "Scutum-Centaurus", "phi0_deg": 0.0, "r0_kpc": 2.5, "pitch_deg": 12.5},
    {"arm": "3-kpc", "canonical": "3-kpc", "phi0_deg": 90.0, "r0_kpc": 2.5, "pitch_deg": 12.5},
    {"arm": "Perseus", "canonical": "Perseus", "phi0_deg": 180.0, "r0_kpc": 2.5, "pitch_deg": 12.5},
    {"arm": "Sagittarius", "canonical": "Sagittarius-Carina", "phi0_deg": 270.0, "r0_kpc": 2.5, "pitch_deg": 12.5},
]

# Lemasle et al. (2022), A&A 668, A40 (arXiv:2209.02731), Table 4 (Cepheids < 150 Myr) — VERBATIM
# ln(r) = slope * theta + intercept (theta in radians, shifted by pi relative to article azimuth beta).
LEM22_TABLE4: list[dict[str, Any]] = [
    {"group": 4, "slope": -0.090, "e_slope": 0.050, "intercept": 1.705, "e_intercept": 0.060, "theta_ref": 1.068, "r_ref": 4.997, "theta_min": 0.154, "theta_max": 1.982},
    {"group": 21, "slope": -0.082, "e_slope": 0.087, "intercept": 1.922, "e_intercept": 0.304, "theta_ref": 3.502, "r_ref": 5.129, "theta_min": 3.177, "theta_max": 3.827},
    {"group": 22, "slope": 0.575, "e_slope": 0.042, "intercept": 0.087, "e_intercept": 0.124, "theta_ref": 2.835, "r_ref": 5.568, "theta_min": 2.436, "theta_max": 3.233},
    {"group": 16, "slope": 0.187, "e_slope": 0.047, "intercept": 1.399, "e_intercept": 0.121, "theta_ref": 2.379, "r_ref": 6.321, "theta_min": 1.950, "theta_max": 2.807},
    {"group": 9, "slope": 0.052, "e_slope": 0.032, "intercept": 1.707, "e_intercept": 0.120, "theta_ref": 3.776, "r_ref": 6.708, "theta_min": 3.375, "theta_max": 4.177},
    {"group": 0, "slope": -0.255, "e_slope": 0.073, "intercept": 3.304, "e_intercept": 0.407, "theta_ref": 5.424, "r_ref": 6.827, "theta_min": 4.566, "theta_max": 6.282},
    {"group": 18, "slope": 0.163, "e_slope": 0.019, "intercept": 1.512, "e_intercept": 0.061, "theta_ref": 3.253, "r_ref": 7.708, "theta_min": 2.980, "theta_max": 3.526},
    {"group": 23, "slope": 0.145, "e_slope": 0.038, "intercept": 1.711, "e_intercept": 0.107, "theta_ref": 2.759, "r_ref": 8.257, "theta_min": 2.511, "theta_max": 3.007},
    {"group": 17, "slope": -0.212, "e_slope": 0.026, "intercept": 2.882, "e_intercept": 0.093, "theta_ref": 3.527, "r_ref": 8.451, "theta_min": 3.317, "theta_max": 3.736},
    {"group": 7, "slope": 0.039, "e_slope": 0.025, "intercept": 2.031, "e_intercept": 0.101, "theta_ref": 4.044, "r_ref": 8.924, "theta_min": 3.639, "theta_max": 4.450},
    {"group": 12, "slope": -0.023, "e_slope": 0.062, "intercept": 2.381, "e_intercept": 0.181, "theta_ref": 2.945, "r_ref": 10.107, "theta_min": 2.691, "theta_max": 3.198},
    {"group": 6, "slope": 0.048, "e_slope": 0.020, "intercept": 2.176, "e_intercept": 0.072, "theta_ref": 3.602, "r_ref": 10.474, "theta_min": 3.220, "theta_max": 3.984},
    {"group": 5, "slope": 0.357, "e_slope": 0.124, "intercept": 0.900, "e_intercept": 0.511, "theta_ref": 4.120, "r_ref": 10.705, "theta_min": 4.031, "theta_max": 4.208},
    {"group": 8, "slope": 0.289, "e_slope": 0.072, "intercept": 1.520, "e_intercept": 0.235, "theta_ref": 3.274, "r_ref": 11.777, "theta_min": 3.141, "theta_max": 3.406},
    {"group": 13, "slope": -0.006, "e_slope": 0.029, "intercept": 2.554, "e_intercept": 0.082, "theta_ref": 2.889, "r_ref": 12.637, "theta_min": 2.684, "theta_max": 3.094},
    {"group": 10, "slope": 0.041, "e_slope": 0.020, "intercept": 2.460, "e_intercept": 0.069, "theta_ref": 3.516, "r_ref": 13.520, "theta_min": 3.207, "theta_max": 3.826},
    {"group": 14, "slope": 0.290, "e_slope": 0.121, "intercept": 1.814, "e_intercept": 0.355, "theta_ref": 2.919, "r_ref": 14.302, "theta_min": 2.806, "theta_max": 3.031},
    {"group": 11, "slope": 0.212, "e_slope": 0.033, "intercept": 1.962, "e_intercept": 0.125, "theta_ref": 3.868, "r_ref": 16.150, "theta_min": 3.480, "theta_max": 4.256},
]

# Reference widths for models that publish them (used in Lin normalized score only; never fabricated!)
L26_ARM_WIDTHS_KPC: dict[tuple[str, str], float] = {
    (r["model_id"], r["arm_name"]): float(r["width_kpc"]) for r in L26_TABLE3
}


# ---------------------------------------------------------------------------
# 2. Builders for each new B8 model
# ---------------------------------------------------------------------------

def _make_segment(
    *,
    model_id: str,
    variant_id: str,
    arm_id_native: str,
    arm_id_canonical: str,
    segment_id: str,
    geometry_origin: str,
    constraint_status: str,
    native_r_sun_kpc: float,
    native_rotation_model: str,
    azimuth_min_deg: float,
    azimuth_max_deg: float,
    source_reference: str,
    validation_status: str,
    x_native: np.ndarray,
    y_native: np.ndarray,
    max_step_kpc: float = 0.008,
    notes: str = "",
) -> ExtendedSpiralSegment:
    xn, yn = _resample_polyline(x_native, y_native, max_step_kpc=max_step_kpc)
    xh, yh, _ = harmonize_galactocentric_cartesian(
        xn, yn,
        native_solar_radius_kpc=native_r_sun_kpc,
        target_solar_radius_kpc=DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    )
    return ExtendedSpiralSegment(
        model_id=model_id,
        variant_id=variant_id,
        arm_id_native=arm_id_native,
        arm_id_canonical=arm_id_canonical,
        segment_id=segment_id,
        geometry_origin=geometry_origin,
        constraint_status=constraint_status,
        native_r_sun_kpc=native_r_sun_kpc,
        native_rotation_model=native_rotation_model,
        azimuth_min_deg=azimuth_min_deg,
        azimuth_max_deg=azimuth_max_deg,
        source_reference=source_reference,
        gaia_variant_status=validation_status,
        x_native_kpc=xn,
        y_native_kpc=yn,
        x_harmonized_kpc=xh,
        y_harmonized_kpc=yh,
        notes=notes,
    )


def build_tc93(max_step_kpc: float = 0.008) -> list[ExtendedSpiralSegment]:
    """Taylor & Cordes (1993) ApJ 411, 674 Table 1 cubic-spline four-arm model (R_0 = 8.5 kpc).

    SpiralMap frame: x_gc_SM = r*cos(theta), y_gc_SM = r*sin(theta), Sun at (-R_0, 0).
    Article frame  : X_ART = +y_gc_SM = r*sin(theta), Y_ART = -x_gc_SM = -r*cos(theta), Sun at (0, +R_0).
    """
    segs: list[ExtendedSpiralSegment] = []
    native_r0 = 8.5
    for arm_name, info in TC93_TABLE1.items():
        th_deg = np.asarray(info["theta_deg"], dtype=float)
        r_kpc = np.asarray(info["r_kpc"], dtype=float)
        cs = CubicSpline(np.deg2rad(th_deg), r_kpc)
        th_fine = np.linspace(th_deg.min(), th_deg.max(), 2000)
        r_fine = cs(np.deg2rad(th_fine))
        xn = r_fine * np.sin(np.deg2rad(th_fine))
        yn = -r_fine * np.cos(np.deg2rad(th_fine))
        segs.append(_make_segment(
            model_id="TC93",
            variant_id="table1_spline",
            arm_id_native=arm_name,
            arm_id_canonical=info["canonical"],
            segment_id=f"TC93_{arm_name}",
            geometry_origin="cubic_spline_table1",
            constraint_status="primary_fit",
            native_r_sun_kpc=native_r0,
            native_rotation_model="Taylor & Cordes (1993) electron-density arm loci",
            azimuth_min_deg=float(th_deg.min()),
            azimuth_max_deg=float(th_deg.max()),
            source_reference="Taylor & Cordes (1993), ApJ 411, 674, Table 1",
            validation_status="geometry_verified",
            x_native=xn,
            y_native=yn,
            max_step_kpc=max_step_kpc,
            notes="Original electron-density model arm loci; not extrapolated beyond published anchor endpoints.",
        ))
    return segs


def build_cg21(max_step_kpc: float = 0.008) -> list[ExtendedSpiralSegment]:
    """Castro-Ginard et al. (2021) A&A 652, A162 Table 1 (R_0 = 8.178 kpc)."""
    segs: list[ExtendedSpiralSegment] = []
    native_r0 = 8.178
    for row in CG21_TABLE1:
        b = np.linspace(row["beta_min_deg"], row["beta_max_deg"], 2000)
        r = row["r_ref_kpc"] * np.exp(-np.deg2rad(b - row["beta_ref_deg"]) * np.tan(np.deg2rad(row["pitch_deg"])))
        xn = r * np.sin(np.deg2rad(b))
        yn = r * np.cos(np.deg2rad(b))
        segs.append(_make_segment(
            model_id="CG21",
            variant_id="table1_oc_hmsfr",
            arm_id_native=row["arm"],
            arm_id_canonical=row["canonical"],
            segment_id=f"CG21_{row['arm']}",
            geometry_origin="analytical_log_spiral",
            constraint_status="primary_fit",
            native_r_sun_kpc=native_r0,
            native_rotation_model="Gaia EDR3 astrometry + Reid et al. (2014) HMSFRs (R_0=8.178 kpc)",
            azimuth_min_deg=row["beta_min_deg"],
            azimuth_max_deg=row["beta_max_deg"],
            source_reference="Castro-Ginard et al. (2021), A&A 652, A162, Table 1",
            validation_status="parameters_verified",
            x_native=xn,
            y_native=yn,
            max_step_kpc=max_step_kpc,
            notes=f"Fitted to {row['n_oc']} young OCs (<30 Myr) + {row['n_hmsfr']} HMSFRs; R_ref={row['r_ref_kpc']}±{row['e_r_ref_kpc']} kpc, psi={row['pitch_deg']}±{row['e_pitch_deg']} deg.",
        ))
    return segs


def build_l26_model(model_id: str, max_step_kpc: float = 0.008) -> list[ExtendedSpiralSegment]:
    """Build any Lin et al. (2026a) Table 3 prescription (L26_NEW, L26_R19_A/B, L26_X23_A/B)."""
    rows = [r for r in L26_TABLE3 if r["model_id"] == model_id]
    if not rows:
        raise ValueError(f"Unknown L26 model_id: {model_id}")
    segs: list[ExtendedSpiralSegment] = []
    native_r0 = 8.15
    for row in rows:
        b = np.linspace(row["beta_min_deg"], row["beta_max_deg"], 4000)
        r = row["r_ref_kpc"] * np.exp(-np.deg2rad(b - row["beta_ref_deg"]) * np.tan(np.deg2rad(row["pitch_deg"])))
        xn = r * np.sin(np.deg2rad(b))
        yn = r * np.cos(np.deg2rad(b))
        segs.append(_make_segment(
            model_id=model_id,
            variant_id=f"table3_{row['age_subsample'].replace(' ', '_')}",
            arm_id_native=row["arm_name"],
            arm_id_canonical=row["canonical"],
            segment_id=f"{model_id}_{row['arm_name'].replace('-', '_')}",
            geometry_origin="analytical_log_spiral",
            constraint_status="primary_fit",
            native_r_sun_kpc=native_r0,
            native_rotation_model="Reid et al. (2019) A5 (R_0=8.15 kpc); Skowron (2025) Cepheid distances",
            azimuth_min_deg=row["beta_min_deg"],
            azimuth_max_deg=row["beta_max_deg"],
            source_reference="Lin et al. (2026a), ApJL 1009, L33, Table 3",
            validation_status="parameters_verified" if model_id == "L26_NEW" else "published_variant",
            x_native=xn,
            y_native=yn,
            max_step_kpc=max_step_kpc,
            notes=f"Calibration overlaps Skowron (2025) parent catalog ({row['n_tracers']} Cepheids, {row['age_subsample']}); width={row['width_kpc']} kpc.",
        ))
    return segs


def build_v95(max_step_kpc: float = 0.008) -> list[ExtendedSpiralSegment]:
    """Vallée (1995) ApJ 454, 119 (doi:10.1086/176470) 4-arm 12.5 deg model (3 <= R <= 13 kpc, R_0 = 8.0 kpc)."""
    segs: list[ExtendedSpiralSegment] = []
    native_r0 = 8.0
    r_max = 13.0
    for info in V95_PARAMS:
        pitch_rad = np.deg2rad(info["pitch_deg"])
        phi0_rad = np.deg2rad(info["phi0_deg"])
        phi_max = phi0_rad + np.log(r_max / info["r0_kpc"]) / np.tan(pitch_rad)
        phi = np.linspace(phi0_rad, phi_max, 2500)
        r = info["r0_kpc"] * np.exp((phi - phi0_rad) * np.tan(pitch_rad))
        m = r >= 3.0
        r, phi = r[m], phi[m]
        # SpiralMap frame: x_gc = R cos phi, y_gc = R sin phi, Sun at (-R_0, 0)
        # Article frame: X_ART = y_gc, Y_ART = -x_gc
        xn = r * np.sin(phi)
        yn = -r * np.cos(phi)
        segs.append(_make_segment(
            model_id="V95",
            variant_id="vallee1995_4arm_12p5deg",
            arm_id_native=info["arm"],
            arm_id_canonical=info["canonical"],
            segment_id=f"V95_{info['arm'].replace('-', '_')}",
            geometry_origin="analytical_log_spiral",
            constraint_status="primary_fit",
            native_r_sun_kpc=native_r0,
            native_rotation_model="Symmetric 4-arm synthesis (R_0=8.0 kpc, 3<=R<=13 kpc)",
            azimuth_min_deg=float(np.rad2deg(phi.min())),
            azimuth_max_deg=float(np.rad2deg(phi.max())),
            source_reference="Vallée (1995), ApJ 454, 119 (doi:10.1086/176470)",
            validation_status="consistent_with_published_geometry",
            x_native=xn,
            y_native=yn,
            max_step_kpc=max_step_kpc,
            notes="Historical benchmark; corrected citation from erroneous Markarian 1066 entry in SpiralMap docs.",
        ))
    return segs


def build_d00_nir(base_dir: Path, max_step_kpc: float = 0.008) -> list[ExtendedSpiralSegment]:
    """Drimmel (2000) A&A 358, L13 (astro-ph/0005241) — 2 main NIR stellar arms ONLY (interarms excluded)."""
    dat = base_dir / "data" / "experiment_b8" / "raw" / "spiralmap_maps" / "Drimmel_NIR" / "spiral_m2_147.dat"
    arr = np.loadtxt(dat)
    native_r0 = 8.0  # Original Drimmel (2000) expressed in units of R_sun = 1 (adopt 8.0 kpc reference)
    segs: list[ExtendedSpiralSegment] = []
    for arm_idx, col_off, canonical in ((1, 0, "Scutum-Centaurus"), (2, 4, "Perseus")):
        r_norm = arr[:, col_off]
        phi_rad = arr[:, col_off + 1]
        x_hel_norm = arr[:, col_off + 2]
        y_hel_norm = arr[:, col_off + 3]
        # Readme: X_hel, Y_hel heliocentric in units of R_sun=1; in SpiralMap: x_gc = x_hel - 1, y_gc = y_hel
        # Article frame: X_ART = y_gc * R_0, Y_ART = -x_gc * R_0
        xgc_norm = x_hel_norm - 1.0
        ygc_norm = y_hel_norm
        xn = ygc_norm * native_r0
        yn = -xgc_norm * native_r0
        segs.append(_make_segment(
            model_id="D00_NIR",
            variant_id="cobe_nir_2arm_only",
            arm_id_native=f"NIR_Arm_{arm_idx}",
            arm_id_canonical=canonical,
            segment_id=f"D00_NIR_arm{arm_idx}",
            geometry_origin="published_coordinate_table",
            constraint_status="primary_fit",
            native_r_sun_kpc=native_r0,
            native_rotation_model="COBE/DIRBE NIR 2-arm stellar density pattern (pitch=14.7 deg)",
            azimuth_min_deg=float(np.rad2deg(phi_rad.min())),
            azimuth_max_deg=float(np.rad2deg(phi_rad.max())),
            source_reference="Drimmel (2000), A&A 358, L13 (astro-ph/0005241), spiral_m2_147.dat",
            validation_status="consistent_with_published_geometry",
            x_native=xn,
            y_native=yn,
            max_step_kpc=max_step_kpc,
            notes="2 main stellar arms ONLY; phase-shifted dust interarms (3 & 4) strictly excluded per spec.",
        ))
    return segs


def build_lem22(max_step_kpc: float = 0.008) -> list[ExtendedSpiralSegment]:
    """Lemasle et al. (2022) A&A 668, A40 Table 4 — 18 Cepheid (<150 Myr) segments.

    Paper convention: ln(r) = slope * theta + intercept, theta shifted by pi from article azimuth beta
    (i.e., beta_ART = theta_deg - 180 deg). Native R_0 = 8.2 kpc (used in Lemasle's Cepheid mapping).
    """
    segs: list[ExtendedSpiralSegment] = []
    native_r0 = 8.2
    for row in LEM22_TABLE4:
        th = np.linspace(row["theta_min"], row["theta_max"], 600)
        r = np.exp(row["slope"] * th + row["intercept"])
        beta_rad = th - np.pi
        xn = r * np.sin(beta_rad)
        yn = r * np.cos(beta_rad)
        gid = row["group"]
        # Do NOT force major-arm names onto ambiguous clusters; preserve native Group IDs.
        canonical_hint = "Unassigned (Cepheid)"
        if gid in (12,):
            canonical_hint = "Perseus"
        elif gid in (17, 23):
            canonical_hint = "Local"
        elif gid in (0, 9, 16, 18):
            canonical_hint = "Sagittarius-Carina"
        elif gid in (21, 22):
            canonical_hint = "Scutum-Centaurus"
        segs.append(_make_segment(
            model_id="LEM22",
            variant_id="table4_lt150Myr",
            arm_id_native=f"Group_{gid}",
            arm_id_canonical=canonical_hint,
            segment_id=f"LEM22_g{gid}",
            geometry_origin="analytical_log_spiral",
            constraint_status="primary_fit",
            native_r_sun_kpc=native_r0,
            native_rotation_model="Lemasle et al. (2022) unwarped WISE Cepheid distances (<150 Myr)",
            azimuth_min_deg=float(np.rad2deg(row["theta_min"] - np.pi)),
            azimuth_max_deg=float(np.rad2deg(row["theta_max"] - np.pi)),
            source_reference="Lemasle et al. (2022), A&A 668, A40, Table 4",
            validation_status="consistent_with_published_geometry",
            x_native=xn,
            y_native=yn,
            max_step_kpc=max_step_kpc,
            notes="t-SNE+HDBSCAN Cepheid cluster segment; native Group ID preserved. Overlaps parent WISE Cepheid population.",
        ))
    return segs


def load_gaia_overdensity_map(base_dir: Path, map_id: str, solar_r_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC) -> dict[str, Any]:
    """Load Poggio (2021) EDR3 or Gaia DR3 (2023) OB-star overdensity grid into article frame.

    SpiralMap grid: x_SM toward GC, y_SM toward l=90 deg, grid shape (121, 121), heliocentric [-6, +6] kpc.
    Article frame : X_ART = y_SM, Y_ART = R_sun - x_SM.
    """
    mroot = base_dir / "data" / "experiment_b8" / "raw" / "spiralmap_maps"
    if map_id == "P21_MAP":
        d = mroot / "Poggio_cont_2021"
        g = np.load(d / "overdens_grid_locscale03.npy")
        x_sm = np.load(d / "xvalues.npy")
        y_sm = np.load(d / "yvalues.npy")
        ref = "Poggio et al. (2021), A&A 651, A104 (Gaia EDR3 UMS stars)"
    elif map_id == "G23_MAP":
        d = mroot / "GaiaPVP_cont_2022"
        g = np.load(d / "over_dens_grid_threshold_0_003_dens.npy")
        x_sm = np.load(d / "xvalues_dens.npy")
        y_sm = np.load(d / "yvalues_dens.npy")
        ref = "Gaia Collaboration et al. (2023), A&A 674, A37 (Gaia DR3 OB stars)"
    else:
        raise ValueError(f"Unknown map_id: {map_id}")

    # Convert 1D grid axes (x_SM, y_SM) -> mesh in article frame (X_ART = y_SM, Y_ART = solar_r - x_SM)
    X_art = y_sm.copy()
    Y_art = solar_r_kpc - x_sm.copy()
    # g has shape (len(x_sm), len(y_sm)) with g[ix, iy] matching SpiralMap contour(x, y, g.T)
    # In contour(X_art, Y_art, Z), Z[row=Y_index, col=X_index] = g[ix, iy] directly!
    return {
        "map_id": map_id,
        "reference": ref,
        "x_art": X_art,
        "y_art": Y_art,
        "grid_yx": g,
        "x_sm": x_sm,
        "y_sm": y_sm,
    }


def build_all_b8_models(base_dir: Path, max_step_kpc: float = 0.008) -> dict[str, list[ExtendedSpiralSegment]]:
    """Return all 7 preserved B7 models plus all new B8 primary, variant, and historical models."""
    b7 = build_all_b7_models(base_dir, max_step_kpc=max_step_kpc)
    models: dict[str, list[ExtendedSpiralSegment]] = {k: b7[k] for k in EXTENDED_COMPARISON_MODELS}
    models["TC93"] = build_tc93(max_step_kpc=max_step_kpc)
    models["CG21"] = build_cg21(max_step_kpc=max_step_kpc)
    models["L26_NEW"] = build_l26_model("L26_NEW", max_step_kpc=max_step_kpc)
    for vid in B8_LIN_AGE_VARIANTS:
        models[vid] = build_l26_model(vid, max_step_kpc=max_step_kpc)
    models["V95"] = build_v95(max_step_kpc=max_step_kpc)
    models["D00_NIR"] = build_d00_nir(base_dir, max_step_kpc=max_step_kpc)
    models["LEM22"] = build_lem22(max_step_kpc=max_step_kpc)
    return models
