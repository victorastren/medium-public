"""Experiment B7: Extended library of seven Galactic spiral-arm models (+ sensitivity variants).

Primary models:
  - L06        : Levine, Blitz & Heiles (2006) — H I outer disk (R_0 = 8.5 kpc)
  - HH14_HII   : Hou & Han (2014) Table 4 PL + Local Arm, H II regions (R_0 = 8.3 kpc, Theta_0 = 239 km/s)
  - HH14_MULTI : Hou & Han (2014) Table 4 PL + Local Arm, 3 tracers (R_0 = 8.3 kpc, Theta_0 = 239 km/s)
  - R19        : Reid et al. (2019) — maser parallaxes (+ Experiment A7 BDC v2.4 global network)
  - X23        : Xu et al. (2023) — masers & OB2 stars (+ Experiment A7 Fig. 5 proposed branches)
  - S24        : Sun et al. (2024) Table 1 CO clouds (primary: Model 2, sample b; R_0 = 8.15 kpc)
  - D25        : Drimmel et al. (2025) — young Classical Cepheids (R_0 = 8.277 kpc)

Sensitivity & optional secondary diagnostics (kept separate from the 7 primary models):
  - HH14_HII_R85, HH14_MULTI_R85 : Hou & Han (2014) Table 4 R_0 = 8.5 kpc, Theta_0 = 220 km/s solutions
  - S24_M1a, S24_M1b, S24_M2a    : Sun et al. (2024) Table 1 alternative Model 1/2 x sample a/b fits
  - L06_INWARD_EXTRAP            : Explicit inward extrapolation of L06 below R=8.5 kpc (diagnostic only)
  - D25_EXTRAP                   : Drimmel et al. (2025) extended to [-120, +60] deg (matching SpiralMap/Gaia Fig. 22)
  - LIN26_NEW                    : Lin et al. (2026) Table 3 "New" Cepheid fits (secondary geometric diagnostic only)

Common article coordinate convention:
  - GC at (0, 0), Sun at (0, +R_sun) with R_sun = 8.122 kpc in harmonized frame.
  - +X toward l = 90 deg (Q1 right-below Sun), +Y toward Sun (l = 180 deg above Sun).
  - Clockwise Galactocentric azimuth beta = 0 deg toward Sun, +90 deg toward +X:
      X = R sin(beta), Y = R cos(beta).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_cartesian_to_polar,
    galactocentric_polar_to_cartesian,
    galactocentric_to_heliocentric_plane,
    harmonize_galactocentric_cartesian,
)
from .geometry import evaluate_kinked_log_spiral, evaluate_log_spiral, sample_segment_curve
from .models import load_all_models

GAIA_COMPARISON_MODELS = ["L06", "HH14_HII", "HH14_MULTI", "S24", "D25"]
EXTENDED_COMPARISON_MODELS = ["L06", "HH14_HII", "HH14_MULTI", "R19", "X23", "S24", "D25"]

B7_MODEL_LABELS = {
    "L06": "Levine (2006)",
    "HH14_HII": "Hou & Han (2014, H II)",
    "HH14_MULTI": "Hou & Han (2014, 3 tracers)",
    "R19": "Reid (2019)",
    "X23": "Xu (2023)",
    "S24": "Sun (2024)",
    "D25": "Drimmel (2025)",
}

B7_MODEL_TRACERS = {
    "L06": "Atomic hydrogen (H I)",
    "HH14_HII": "H II regions",
    "HH14_MULTI": "H II, GMCs & masers",
    "R19": "Maser parallaxes",
    "X23": "Masers & OB2 stars",
    "S24": "CO molecular clouds",
    "D25": "Classical Cepheids",
}

B7_MODEL_COLORS = {
    "L06": "#0F766E",       # Deep teal
    "HH14_HII": "#7C3AED",  # Vivid violet
    "HH14_MULTI": "#4338CA",# Indigo
    "R19": "#1F6FB2",       # Project R19 blue
    "X23": "#B8298E",       # Project X23 magenta
    "S24": "#B45309",       # Ochre/amber-brown
    "D25": "#E07A1D",       # Project D25 orange
}

# Canonical arm colors aligned with project palette + Gaia Fig. 22 readability
B7_ARM_COLORS = {
    "3-kpc": "#8C6D31",
    "Norma": "#9333EA",
    "Scutum-Centaurus": "#EA580C",
    "Sagittarius-Carina": "#16A34A",
    "Local": "#64748B",
    "Perseus": "#2563EB",
    "Outer": "#DC2626",
    "Outer+1 / OSC": "#78350F",
    "Unassigned (H I)": "#0F766E",
}

# ---------------------------------------------------------------------------
# 1. Published parameter tables (verbatim from primary publications)
# ---------------------------------------------------------------------------

# Levine, Blitz & Heiles (2006), Table 1 (arXiv:astro-ph/0605728)
# Native R_0 = 8.5 kpc; phi=0 deg at -Y (far side of GC), increasing CCW:
#   X_native = R sin(phi), Y_native = -R cos(phi)
#   beta_common = 180 - phi
# Published H I grid: R in [8.6, 40] kpc (spiral coherence to ~25 kpc);
# excluded wedges: within +/-15 deg of Sun-GC line (|l|<=15 deg or |l-180|<=15 deg).
LEVINE_2006_TABLE1: list[dict[str, Any]] = [
    {"arm_id_native": "Arm 1", "pitch_deg": 24.0, "phi0_deg": 56.0, "gaia_fig22_label": "Outer"},
    {"arm_id_native": "Arm 2", "pitch_deg": 24.0, "phi0_deg": 135.0, "gaia_fig22_label": "Perseus"},
    {"arm_id_native": "Arm 3", "pitch_deg": 25.0, "phi0_deg": 189.0, "gaia_fig22_label": "Sagittarius-Carina"},
    {"arm_id_native": "Arm 4", "pitch_deg": 21.0, "phi0_deg": 234.0, "gaia_fig22_label": "Scutum-Centaurus"},
]

# Hou & Han (2014), Table 4 (arXiv:1407.7331 / A&A 569, A125)
# Native theta starts at +X (l=90 deg) and increases CCW:
#   X_native = R cos(theta), Y_native = R sin(theta)
#   beta_common = 90 - theta
# Equation: R(theta) = exp(a + b*theta + c*theta^2 + d*theta^3), theta in radians.
# Local arm: R(theta) = R_i * exp((theta - theta_i) * tan(psi_i)), bounded to X in [-4.0, +7.5] kpc
#   starting at theta_i (matching Fig. 11/14 and SpiralMap ymin=-4.0, ymax=7.5).
# Uncertain far-side dashed region (Fig. 11 & 14 captions): far side of GC (Y < 0) in 340 <= l <= 20 deg.
HH14_ARM_MAPPING = {
    "arm-1": ("Norma", "Norma"),
    "arm-2": ("Scutum-Centaurus", "Scutum-Centaurus"),
    "arm-3": ("Sagittarius-Carina", "Sagittarius-Carina"),
    "arm-4": ("Perseus", "Perseus"),
    "arm-5": ("Outer", "Outer"),
    "arm-6": ("Outer+1", "Outer+1 / OSC"),
    "Local Arm": ("Local", "Local"),
}

HH14_TABLE4: dict[str, dict[str, Any]] = {
    "HH14_HII_R83": {
        "model_id": "HH14_HII",
        "variant_id": "R83_Theta239",
        "native_r_sun_kpc": 8.3,
        "native_theta0_kms": 239.0,
        "z_fit": 0.16,
        "pl_arms": [
            {"arm": "arm-1", "a": 1.1668, "b": 0.1198, "c": 0.002557, "d": 0.0, "theta_start": 40.0, "theta_end": 250.0},
            {"arm": "arm-2", "a": 5.8002, "b": -1.8188, "c": 0.2352, "d": -0.008999, "theta_start": 275.0, "theta_end": 620.0},
            {"arm": "arm-3", "a": 4.2300, "b": -1.1505, "c": 0.1561, "d": -0.005898, "theta_start": 275.0, "theta_end": 570.0},
            {"arm": "arm-4", "a": 0.9744, "b": 0.1405, "c": 0.003995, "d": 0.0, "theta_start": 280.0, "theta_end": 500.0},
            {"arm": "arm-5", "a": 0.9887, "b": 0.1714, "c": 0.004358, "d": 0.0, "theta_start": 280.0, "theta_end": 475.0},
            {"arm": "arm-6", "a": 3.3846, "b": -0.6554, "c": 0.08170, "d": 0.0, "theta_start": 280.0, "theta_end": 355.0},
        ],
        "local_arm": {"r_i": 8.10, "theta_i": 52.2, "psi_deg": 2.36, "x_min_kpc": -4.0, "x_max_kpc": 7.5},
    },
    "HH14_MULTI_R83": {
        "model_id": "HH14_MULTI",
        "variant_id": "R83_Theta239",
        "native_r_sun_kpc": 8.3,
        "native_theta0_kms": 239.0,
        "z_fit": 0.17,
        "pl_arms": [
            {"arm": "arm-1", "a": 1.1320, "b": 0.1233, "c": 0.003488, "d": 0.0, "theta_start": 40.0, "theta_end": 250.0},
            {"arm": "arm-2", "a": 5.8243, "b": -1.8196, "c": 0.2350, "d": -0.009011, "theta_start": 275.0, "theta_end": 620.0},
            {"arm": "arm-3", "a": 4.2767, "b": -1.1507, "c": 0.1570, "d": -0.006078, "theta_start": 275.0, "theta_end": 575.0},
            {"arm": "arm-4", "a": 1.1280, "b": 0.1282, "c": 0.002617, "d": 0.0, "theta_start": 280.0, "theta_end": 500.0},
            {"arm": "arm-5", "a": 1.7978, "b": -0.04738, "c": 0.01684, "d": 0.0, "theta_start": 280.0, "theta_end": 500.0},
            {"arm": "arm-6", "a": 2.4225, "b": -0.1636, "c": 0.02494, "d": 0.0, "theta_start": 280.0, "theta_end": 405.0},
        ],
        "local_arm": {"r_i": 8.17, "theta_i": 57.8, "psi_deg": 2.84, "x_min_kpc": -4.0, "x_max_kpc": 7.5},
    },
    "HH14_HII_R85": {
        "model_id": "HH14_HII",
        "variant_id": "R85_Theta220",
        "native_r_sun_kpc": 8.5,
        "native_theta0_kms": 220.0,
        "z_fit": 0.16,
        "pl_arms": [
            {"arm": "arm-1", "a": 1.1923, "b": 0.1499, "c": -0.007056, "d": 0.0, "theta_start": 40.0, "theta_end": 250.0},
            {"arm": "arm-2", "a": 7.4144, "b": -2.4119, "c": 0.3105, "d": -0.01223, "theta_start": 275.0, "theta_end": 620.0},
            {"arm": "arm-3", "a": 6.8191, "b": -2.1630, "c": 0.2888, "d": -0.01163, "theta_start": 275.0, "theta_end": 570.0},
            {"arm": "arm-4", "a": 2.6019, "b": -0.3315, "c": 0.03829, "d": 0.0, "theta_start": 275.0, "theta_end": 500.0},
            {"arm": "arm-5", "a": 1.7840, "b": -0.04095, "c": 0.01956, "d": 0.0, "theta_start": 280.0, "theta_end": 475.0},
            {"arm": "arm-6", "a": 3.1816, "b": -0.5408, "c": 0.07024, "d": 0.0, "theta_start": 280.0, "theta_end": 355.0},
        ],
        "local_arm": {"r_i": 8.64, "theta_i": 52.0, "psi_deg": 1.00, "x_min_kpc": -4.0, "x_max_kpc": 7.5},
    },
    "HH14_MULTI_R85": {
        "model_id": "HH14_MULTI",
        "variant_id": "R85_Theta220",
        "native_r_sun_kpc": 8.5,
        "native_theta0_kms": 220.0,
        "z_fit": 0.18,
        "pl_arms": [
            {"arm": "arm-1", "a": 1.2170, "b": 0.1442, "c": -0.007552, "d": 0.0, "theta_start": 40.0, "theta_end": 250.0},
            {"arm": "arm-2", "a": 7.4413, "b": -2.4138, "c": 0.3103, "d": -0.01222, "theta_start": 275.0, "theta_end": 620.0},
            {"arm": "arm-3", "a": 6.8185, "b": -2.1632, "c": 0.2887, "d": -0.01162, "theta_start": 280.0, "theta_end": 625.0},
            {"arm": "arm-4", "a": 1.8419, "b": -0.09367, "c": 0.02001, "d": 0.0, "theta_start": 280.0, "theta_end": 500.0},
            {"arm": "arm-5", "a": 1.7020, "b": -0.01485, "c": 0.01522, "d": 0.0, "theta_start": 280.0, "theta_end": 500.0},
            {"arm": "arm-6", "a": 2.0497, "b": -0.05168, "c": 0.01807, "d": 0.0, "theta_start": 280.0, "theta_end": 405.0},
        ],
        "local_arm": {"r_i": 8.60, "theta_i": 51.9, "psi_deg": 0.76, "x_min_kpc": -4.0, "x_max_kpc": 7.5},
    },
}

# Sun et al. (2024), Table 1 (arXiv:2411.11220 / ApJL 977, L35)
# Native R_0 = 8.15 kpc (Reid et al. 2019 Fit A5); phi matches common beta exactly!
# Cloud distribution intervals have explicit anti-center gap around phi ~ 0 deg.
# For Perseus sample b, fitting additionally excludes Q2 (l in [90, 180], ~0 < phi <= 30 deg) and phi > 72 deg.
SUN_2024_INTERVALS: dict[str, dict[str, Any]] = {
    "Perseus": {
        "canonical_arm": "Perseus",
        "cloud_intervals_deg": [(-19.7, -3.8), (1.5, 77.4)],
        # Q2 corresponds to Y > 8.15 & X > 0 -> for Perseus R(phi) crosses Y=8.15 around phi~33.5 deg;
        # Sun et al. note "Perseus arm clouds in the second Galactic quadrant are further excluded...
        # Additionally, MCs of the Perseus arm in phi > 72 deg are also excluded".
        "fit_intervals_sample_b_deg": [(-19.7, -3.8), (33.5, 72.0)],
        "published_length_kpc": 16.2,
    },
    "Outer": {
        "canonical_arm": "Outer",
        "cloud_intervals_deg": [(-26.8, -4.7), (6.2, 150.4)],
        "fit_intervals_sample_b_deg": [(-26.8, -4.7), (6.2, 150.4)],
        "published_length_kpc": 32.9,
    },
    "OSC": {
        "canonical_arm": "Outer+1 / OSC",
        "cloud_intervals_deg": [(-27.3, -8.3), (9.6, 155.8)],
        "fit_intervals_sample_b_deg": [(-27.3, -8.3), (9.6, 155.8)],
        "published_length_kpc": 43.4,
    },
}

SUN_2024_TABLE1_VARIANTS: dict[str, list[dict[str, Any]]] = {
    "M2b": [  # Primary candidate (Model 2, restricted sample b)
        {"arm": "Perseus", "phi_kink": 30.0, "r_kink": 9.8, "psi_low": 8.8, "psi_high": 8.8, "n_clouds": 499},
        {"arm": "Outer",   "phi_kink": 17.8, "r_kink": 13.4, "psi_low": 3.5, "psi_high": 10.9, "n_clouds": 1795},
        {"arm": "OSC",     "phi_kink": 47.0, "r_kink": 16.4, "psi_low": 12.3, "psi_high": 12.3, "n_clouds": 367},
    ],
    "M2a": [  # Model 2, full sample a
        {"arm": "Perseus", "phi_kink": 30.0, "r_kink": 10.1, "psi_low": 9.7, "psi_high": 9.7, "n_clouds": 21420},
        {"arm": "Outer",   "phi_kink": 17.1, "r_kink": 13.5, "psi_low": 3.2, "psi_high": 11.1, "n_clouds": 9436},
        {"arm": "OSC",     "phi_kink": 47.0, "r_kink": 16.3, "psi_low": 12.2, "psi_high": 12.2, "n_clouds": 1306},
    ],
    "M1b": [  # Model 1 (constant X_CO), restricted sample b
        {"arm": "Perseus", "phi_kink": 30.0, "r_kink": 9.7, "psi_low": 9.0, "psi_high": 9.0, "n_clouds": 601},
        {"arm": "Outer",   "phi_kink": 20.6, "r_kink": 13.2, "psi_low": 3.6, "psi_high": 11.0, "n_clouds": 1826},
        {"arm": "OSC",     "phi_kink": 47.0, "r_kink": 16.2, "psi_low": 12.5, "psi_high": 12.5, "n_clouds": 291},
    ],
    "M1a": [  # Model 1 (constant X_CO), full sample a
        {"arm": "Perseus", "phi_kink": 30.0, "r_kink": 10.1, "psi_low": 9.8, "psi_high": 9.8, "n_clouds": 21420},
        {"arm": "Outer",   "phi_kink": 20.3, "r_kink": 13.3, "psi_low": 3.5, "psi_high": 11.1, "n_clouds": 9436},
        {"arm": "OSC",     "phi_kink": 47.0, "r_kink": 16.2, "psi_low": 12.3, "psi_high": 12.3, "n_clouds": 1306},
    ],
}

# Lin et al. (2026) Table 3 "New" Cepheid fits (secondary geometric diagnostic ONLY, outside 7 primary models)
LIN_2026_NEW_TABLE3: list[dict[str, Any]] = [
    {"arm": "Norma",       "canonical_arm": "Norma",              "n": 77, "beta_min": -118.0, "beta_max": 146.0, "r_ref": 5.56,  "beta_ref": -2.4,  "psi": 14.86},
    {"arm": "Perseus",     "canonical_arm": "Perseus",            "n": 53, "beta_min": -35.0,  "beta_max": 374.0, "r_ref": 6.06,  "beta_ref": 165.8, "psi": 9.48},
    {"arm": "Centaurus",   "canonical_arm": "Scutum-Centaurus",   "n": 24, "beta_min": -93.0,  "beta_max": 1.0,   "r_ref": 5.31,  "beta_ref": -41.4, "psi": 12.52},
    {"arm": "Sagittarius", "canonical_arm": "Sagittarius-Carina", "n": 20, "beta_min": 20.0,   "beta_max": 89.0,  "r_ref": 6.17,  "beta_ref": 49.3,  "psi": 2.00},
    {"arm": "Carina",      "canonical_arm": "Sagittarius-Carina", "n": 40, "beta_min": -95.0,  "beta_max": 22.0,  "r_ref": 8.10,  "beta_ref": -29.1, "psi": 18.09},
    {"arm": "Local",       "canonical_arm": "Local",              "n": 24, "beta_min": -38.0,  "beta_max": 57.0,  "r_ref": 7.77,  "beta_ref": 24.5,  "psi": 13.56},
    {"arm": "Outer",       "canonical_arm": "Outer",              "n": 12, "beta_min": 4.0,    "beta_max": 101.0, "r_ref": 11.27, "beta_ref": 63.2,  "psi": 5.33},
]


# ---------------------------------------------------------------------------
# 2. Analytical evaluators
# ---------------------------------------------------------------------------

def evaluate_levine_radius(phi_deg: np.ndarray | float, phi0_deg: float, pitch_deg: float, r0_kpc: float = 8.5) -> np.ndarray:
    """Evaluate Levine et al. (2006) Eq. 2: R(phi) = R_0 * exp[(phi - phi_0) * tan(psi)]."""
    phi_rad = np.deg2rad(np.asarray(phi_deg, dtype=float))
    phi0_rad = np.deg2rad(phi0_deg)
    psi_rad = np.deg2rad(pitch_deg)
    return r0_kpc * np.exp((phi_rad - phi0_rad) * np.tan(psi_rad))


def levine_polar_to_common_native(r_kpc: np.ndarray | float, phi_deg: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Convert Levine (R, phi) [phi=0 at -Y, increasing CCW] to common native (X, Y) [Sun at (0, +R_0)]."""
    r = np.asarray(r_kpc, dtype=float)
    phi_rad = np.deg2rad(np.asarray(phi_deg, dtype=float))
    x = r * np.sin(phi_rad)
    y = -r * np.cos(phi_rad)
    return x, y


def evaluate_hh14_pl_radius(theta_deg: np.ndarray | float, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Evaluate Hou & Han (2014) Eq. 5: R(theta) = exp(a + b*theta + c*theta^2 + d*theta^3) with theta in rad."""
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    return np.exp(a + b * th + c * (th ** 2) + d * (th ** 3))


def evaluate_hh14_pl_pitch_deg(theta_deg: np.ndarray | float, b: float, c: float, d: float) -> np.ndarray:
    """Evaluate Hou & Han (2014) local pitch angle psi(theta) = atan(b + 2*c*theta + 3*d*theta^2) in deg."""
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    tan_psi = b + 2.0 * c * th + 3.0 * d * (th ** 2)
    return np.rad2deg(np.arctan(tan_psi))


def evaluate_hh14_local_radius(theta_deg: np.ndarray | float, r_i: float, theta_i_deg: float, psi_deg: float) -> np.ndarray:
    """Evaluate Hou & Han (2014) Eq. 3 Local Arm: R(theta) = R_i * exp((theta - theta_i) * tan(psi_i))."""
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    th_i = np.deg2rad(theta_i_deg)
    return r_i * np.exp((th - th_i) * np.tan(np.deg2rad(psi_deg)))


def hh14_polar_to_common_native(r_kpc: np.ndarray | float, theta_deg: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Convert Hou & Han (R, theta) [theta=0 at +X, increasing CCW] to common native (X, Y) [Sun at (0, +R_0)]."""
    r = np.asarray(r_kpc, dtype=float)
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    return r * np.cos(th), r * np.sin(th)


def evaluate_sun24_radius(
    phi_deg: np.ndarray | float,
    r_kink: float,
    phi_kink_deg: float,
    psi_low_deg: float,
    psi_high_deg: float,
) -> np.ndarray:
    """Evaluate Sun et al. (2024) piecewise logarithmic spiral R(phi) = R_kink * exp[-(phi - phi_kink) * tan(psi)]."""
    return evaluate_kinked_log_spiral(phi_deg, r_kink, phi_kink_deg, psi_low_deg, psi_high_deg)


# ---------------------------------------------------------------------------
# 3. Uniform polyline sampling (<= 0.01 kpc arc-length step) & segment dataclass
# ---------------------------------------------------------------------------

@dataclass
class ExtendedSpiralSegment:
    """Unified spiral-arm segment record with Section 6.3 provenance metadata and sampled loci."""

    model_id: str
    variant_id: str
    arm_id_native: str
    arm_id_canonical: str
    segment_id: str
    geometry_origin: str
    constraint_status: str  # primary_fit | supplementary_fit | weakly_constrained_fit | published_extension | explicit_extrapolation
    native_r_sun_kpc: float
    native_rotation_model: str
    azimuth_min_deg: float
    azimuth_max_deg: float
    source_reference: str
    gaia_variant_status: str
    x_native_kpc: np.ndarray
    y_native_kpc: np.ndarray
    x_harmonized_kpc: np.ndarray
    y_harmonized_kpc: np.ndarray
    notes: str = ""

    def xy(self, frame_mode: str = "harmonized", target_r_sun_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC) -> tuple[np.ndarray, np.ndarray]:
        if frame_mode == "native":
            return self.x_native_kpc, self.y_native_kpc
        if frame_mode == "harmonized":
            if abs(target_r_sun_kpc - DEFAULT_COMPARISON_SOLAR_RADIUS_KPC) < 1e-12:
                return self.x_harmonized_kpc, self.y_harmonized_kpc
            xh, yh, _ = harmonize_galactocentric_cartesian(
                self.x_native_kpc, self.y_native_kpc, self.native_r_sun_kpc, target_r_sun_kpc
            )
            return xh, yh
        if frame_mode == "rescaled":
            scale = target_r_sun_kpc / self.native_r_sun_kpc
            return self.x_native_kpc * scale, self.y_native_kpc * scale
        raise ValueError(f"Unsupported frame_mode: {frame_mode!r}")

    def arc_length_kpc(self, frame_mode: str = "harmonized", r_max_kpc: float | None = None) -> float:
        x, y = self.xy(frame_mode)
        if len(x) < 2:
            return 0.0
        ds = np.hypot(np.diff(x), np.diff(y))
        if r_max_kpc is None:
            return float(ds.sum())
        xm = 0.5 * (x[:-1] + x[1:])
        ym = 0.5 * (y[:-1] + y[1:])
        return float(ds[np.hypot(xm, ym) <= r_max_kpc].sum())


def _adaptive_sample_parametric(
    param_min: float,
    param_max: float,
    eval_xy,
    max_step_kpc: float = 0.008,
    must_include: tuple[float, ...] = (),
    init_step: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adaptively sample a parametric curve so every chord length <= max_step_kpc."""
    n0 = max(4, int(np.ceil(abs(param_max - param_min) / init_step)) + 1)
    t = np.linspace(param_min, param_max, n0)
    extras = [v for v in must_include if param_min <= v <= param_max]
    if extras:
        t = np.unique(np.concatenate([t, np.asarray(extras, dtype=float)]))
    for _ in range(10):
        x, y = eval_xy(t)
        ds = np.hypot(np.diff(x), np.diff(y))
        wide = np.where(ds > max_step_kpc)[0]
        if wide.size == 0:
            break
        mids = []
        for idx in wide:
            n_sub = int(np.ceil(ds[idx] / max_step_kpc))
            mids.append(np.linspace(t[idx], t[idx + 1], n_sub + 1)[1:-1])
        t = np.unique(np.concatenate([t, *mids]))
    x, y = eval_xy(t)
    return t, x, y


def _split_by_mask(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> list[tuple[bool, np.ndarray, np.ndarray, np.ndarray]]:
    """Split a contiguous sampled curve into runs of constant boolean mask."""
    if len(t) == 0:
        return []
    runs: list[tuple[bool, np.ndarray, np.ndarray, np.ndarray]] = []
    start = 0
    for i in range(1, len(t)):
        if bool(mask[i]) != bool(mask[start]):
            # Include boundary point on both sides for visual continuity
            runs.append((bool(mask[start]), t[start:i + 1], x[start:i + 1], y[start:i + 1]))
            start = i
    runs.append((bool(mask[start]), t[start:], x[start:], y[start:]))
    return [r for r in runs if len(r[1]) >= 2]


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
    gaia_variant_status: str,
    x_native: np.ndarray,
    y_native: np.ndarray,
    notes: str = "",
) -> ExtendedSpiralSegment:
    xh, yh, _ = harmonize_galactocentric_cartesian(
        x_native, y_native, native_r_sun_kpc, DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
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
        azimuth_min_deg=float(azimuth_min_deg),
        azimuth_max_deg=float(azimuth_max_deg),
        source_reference=source_reference,
        gaia_variant_status=gaia_variant_status,
        x_native_kpc=np.asarray(x_native, dtype=float),
        y_native_kpc=np.asarray(y_native, dtype=float),
        x_harmonized_kpc=np.asarray(xh, dtype=float),
        y_harmonized_kpc=np.asarray(yh, dtype=float),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 4. Individual model builders
# ---------------------------------------------------------------------------

def build_levine_2006_segments(
    r_max_kpc: float = 25.0,
    max_step_kpc: float = 0.008,
    include_inward_extrap: bool = False,
) -> list[ExtendedSpiralSegment]:
    """Build Levine et al. (2006) outer-disk H I arms, flagging excluded +/-15 deg Sun-GC wedges."""
    r0 = 8.5
    segs: list[ExtendedSpiralSegment] = []
    for rec in LEVINE_2006_TABLE1:
        arm = rec["arm_id_native"]
        arm_slug = arm.replace(" ", "_")
        psi = rec["pitch_deg"]
        phi0 = rec["phi0_deg"]
        tan_psi = np.tan(np.deg2rad(psi))
        # Published H I grid starts at R = 8.6 kpc (solar circle R_0 = 8.5 kpc) out to 25 kpc spiral cutoff
        phi_start = phi0  # R = 8.5 kpc (exact solar-circle anchor)
        phi_end = phi0 + np.rad2deg(np.log(r_max_kpc / r0) / tan_psi)

        def eval_xy(phi_arr):
            r = evaluate_levine_radius(phi_arr, phi0, psi, r0)
            return levine_polar_to_common_native(r, phi_arr)

        phi_s, xn, yn = _adaptive_sample_parametric(phi_start, phi_end, eval_xy, max_step_kpc=max_step_kpc)
        _, l_deg = galactocentric_to_heliocentric_plane(xn, yn, solar_radius_kpc=r0)
        # Excluded wedges in Levine (2006): within +/-15 deg of Sun-GC line (|l|<=15 or |l-180|<=15)
        dist_from_0 = np.minimum(l_deg, 360.0 - l_deg)
        dist_from_180 = np.abs(l_deg - 180.0)
        in_excluded_wedge = (dist_from_0 <= 15.0) | (dist_from_180 <= 15.0)
        runs = _split_by_mask(phi_s, xn, yn, in_excluded_wedge)
        for idx, (is_excl, p_run, x_run, y_run) in enumerate(runs, 1):
            status = "weakly_constrained_fit" if is_excl else "primary_fit"
            segs.append(
                _make_segment(
                    model_id="L06",
                    variant_id="Table1_R85",
                    arm_id_native=arm,
                    arm_id_canonical="Unassigned (H I)",
                    segment_id=f"L06_{arm_slug}_s{idx}",
                    geometry_origin="analytical_model",
                    constraint_status=status,
                    native_r_sun_kpc=r0,
                    native_rotation_model="Flat Vc=220 km/s + m=1 epicyclic correction",
                    azimuth_min_deg=float(p_run[0]),
                    azimuth_max_deg=float(p_run[-1]),
                    source_reference="Levine et al. (2006), Table 1 & Fig. 4A",
                    gaia_variant_status="consistent_with_published_parameters",
                    x_native=x_run,
                    y_native=y_run,
                    notes=(
                        f"Excluded +/-15 deg Sun-GC wedge (interpolated across gap); Gaia Fig. 22 labels as {rec['gaia_fig22_label']}."
                        if is_excl
                        else f"Outer-disk H I fit R in [8.5, {r_max_kpc}] kpc; Gaia Fig. 22 labels as {rec['gaia_fig22_label']}."
                    ),
                )
            )
        if include_inward_extrap:
            phi_in_min = phi0 + np.rad2deg(np.log(3.5 / r0) / tan_psi)
            p_in, xi, yi = _adaptive_sample_parametric(phi_in_min, phi0, eval_xy, max_step_kpc=max_step_kpc)
            segs.append(
                _make_segment(
                    model_id="L06",
                    variant_id="Table1_R85_inward_extrap",
                    arm_id_native=arm,
                    arm_id_canonical="Unassigned (H I)",
                    segment_id=f"L06_{arm_slug}_inward_extrap",
                    geometry_origin="analytical_model",
                    constraint_status="explicit_extrapolation",
                    native_r_sun_kpc=r0,
                    native_rotation_model="Flat Vc=220 km/s + m=1 epicyclic correction",
                    azimuth_min_deg=float(p_in[0]),
                    azimuth_max_deg=float(p_in[-1]),
                    source_reference="Levine et al. (2006), Table 1 (explicit inward extrapolation R<8.5 kpc)",
                    gaia_variant_status="consistent_with_published_parameters",
                    x_native=xi,
                    y_native=yi,
                    notes="Explicit inward extrapolation below R_0=8.5 kpc (not constrained by Levine H I map); sensitivity only.",
                )
            )
    return segs


def build_hou_han_2014_segments(
    table_key: str = "HH14_HII_R83",
    max_step_kpc: float = 0.008,
    include_local_arm: bool = True,
) -> list[ExtendedSpiralSegment]:
    """Build Hou & Han (2014) PL arms + Local Arm, splitting dashed far-side segments (340<=l<=20 deg)."""
    cfg = HH14_TABLE4[table_key]
    model_id = cfg["model_id"]
    variant_id = cfg["variant_id"]
    r0 = cfg["native_r_sun_kpc"]
    rot_str = f"Flat R_0={r0} kpc, Theta_0={cfg['native_theta0_kms']:.0f} km/s"
    gaia_status = "coefficients_verified" if variant_id == "R83_Theta239" else "consistent_variant"

    segs: list[ExtendedSpiralSegment] = []
    for rec in cfg["pl_arms"]:
        arm = rec["arm"]
        native_name, canon_name = HH14_ARM_MAPPING[arm]
        a, b, c, d = rec["a"], rec["b"], rec["c"], rec["d"]

        def eval_xy(th_arr, _a=a, _b=b, _c=c, _d=d):
            r = evaluate_hh14_pl_radius(th_arr, _a, _b, _c, _d)
            return hh14_polar_to_common_native(r, th_arr)

        th_s, xn, yn = _adaptive_sample_parametric(
            rec["theta_start"], rec["theta_end"], eval_xy, max_step_kpc=max_step_kpc
        )
        # Identify uncertain far-side dashed portions (Figs. 11 & 14 captions: far side of GC, 340 <= l <= 20 deg)
        _, l_deg = galactocentric_to_heliocentric_plane(xn, yn, solar_radius_kpc=r0)
        is_farside_dashed = (yn < 0.0) & ((l_deg >= 340.0) | (l_deg <= 20.0))
        runs = _split_by_mask(th_s, xn, yn, is_farside_dashed)
        for idx, (is_dash, t_run, x_run, y_run) in enumerate(runs, 1):
            status = "weakly_constrained_fit" if is_dash else "primary_fit"
            segs.append(
                _make_segment(
                    model_id=model_id,
                    variant_id=variant_id,
                    arm_id_native=f"{arm} ({native_name})",
                    arm_id_canonical=canon_name,
                    segment_id=f"{model_id}_{variant_id}_{arm.replace('-', '')}_s{idx}",
                    geometry_origin="analytical_model",
                    constraint_status=status,
                    native_r_sun_kpc=r0,
                    native_rotation_model=rot_str,
                    azimuth_min_deg=float(t_run[0]),
                    azimuth_max_deg=float(t_run[-1]),
                    source_reference="Hou & Han (2014), Table 4 & Figs. 11/14",
                    gaia_variant_status=gaia_status,
                    x_native=x_run,
                    y_native=y_run,
                    notes=(
                        "Dashed uncertain far-side portion (Y<0, 340<=l<=20 deg per Figs. 11 & 14 captions)."
                        if is_dash
                        else f"Solid PL fit (Z={cfg['z_fit']}), theta preserved beyond 360 deg."
                    ),
                )
            )

    if include_local_arm:
        loc = cfg["local_arm"]

        def eval_local(th_arr):
            r = evaluate_hh14_local_radius(th_arr, loc["r_i"], loc["theta_i"], loc["psi_deg"])
            return hh14_polar_to_common_native(r, th_arr)

        # Sample from theta_i up to 150 deg and clip to published/SpiralMap X in [-4.0, +7.5] kpc
        th_s, xn, yn = _adaptive_sample_parametric(loc["theta_i"], 145.0, eval_local, max_step_kpc=max_step_kpc)
        keep = (xn >= loc["x_min_kpc"]) & (xn <= loc["x_max_kpc"])
        th_k, xk, yk = th_s[keep], xn[keep], yn[keep]
        if len(th_k) >= 2:
            segs.append(
                _make_segment(
                    model_id=model_id,
                    variant_id=variant_id,
                    arm_id_native="Local Arm",
                    arm_id_canonical="Local",
                    segment_id=f"{model_id}_{variant_id}_Local",
                    geometry_origin="analytical_model",
                    constraint_status="primary_fit",
                    native_r_sun_kpc=r0,
                    native_rotation_model=rot_str,
                    azimuth_min_deg=float(th_k[0]),
                    azimuth_max_deg=float(th_k[-1]),
                    source_reference="Hou & Han (2014), Table 4 (Local Arm logarithmic fit)",
                    gaia_variant_status="consistent_with_published_parameters",
                    x_native=xk,
                    y_native=yk,
                    notes="Separately parameterized logarithmic Local Arm; omitted in Gaia Fig. 22 (pre-Feb 2026 SpiralMap).",
                )
            )
    return segs


def build_sun_2024_segments(
    variant_key: str = "M2b",
    max_step_kpc: float = 0.008,
    include_gap_bridge: bool = False,
) -> list[ExtendedSpiralSegment]:
    """Build Sun et al. (2024) piecewise CO spiral arms preserving azimuthal gaps & fit vs cloud bounds."""
    r0 = 8.15
    segs: list[ExtendedSpiralSegment] = []
    for rec in SUN_2024_TABLE1_VARIANTS[variant_key]:
        arm = rec["arm"]
        info = SUN_2024_INTERVALS[arm]
        canon = info["canonical_arm"]
        phi_kink = rec["phi_kink"]
        r_kink = rec["r_kink"]
        psi_lo = rec["psi_low"]
        psi_hi = rec["psi_high"]

        def eval_xy(phi_arr, _rk=r_kink, _pk=phi_kink, _pl=psi_lo, _ph=psi_hi):
            r = evaluate_sun24_radius(phi_arr, _rk, _pk, _pl, _ph)
            return galactocentric_polar_to_cartesian(r, phi_arr)

        if include_gap_bridge:
            # Continuous span matching Gaia Fig. 22 visual overlay
            p_min = info["cloud_intervals_deg"][0][0]
            p_max = info["cloud_intervals_deg"][-1][1]
            p_s, xn, yn = _adaptive_sample_parametric(
                p_min, p_max, eval_xy, max_step_kpc=max_step_kpc, must_include=(phi_kink,)
            )
            segs.append(
                _make_segment(
                    model_id="S24",
                    variant_id=f"{variant_key}_continuous",
                    arm_id_native=arm,
                    arm_id_canonical=canon,
                    segment_id=f"S24_{variant_key}_{arm}_cont",
                    geometry_origin="analytical_model",
                    constraint_status="published_extension",
                    native_r_sun_kpc=r0,
                    native_rotation_model="Reid et al. (2019) Fit A5 (R_0=8.15 kpc)",
                    azimuth_min_deg=p_min,
                    azimuth_max_deg=p_max,
                    source_reference=f"Sun et al. (2024), Table 1 ({variant_key}) continuous across gap",
                    gaia_variant_status="consistent_variant",
                    x_native=xn,
                    y_native=yn,
                    notes="Continuous evaluation across anti-center gap (matches Gaia Fig. 22 plotting).",
                )
            )
            continue

        # Preserve exact Table 1 cloud intervals and mark Perseus Q2 / phi>72 deg exclusions for sample b
        for idx, (lo, hi) in enumerate(info["cloud_intervals_deg"], 1):
            if arm == "Perseus" and variant_key.endswith("b") and idx == 2:
                # Split (1.5, 77.4) into Q2 excluded (1.5, 33.5), fitted (33.5, 72.0), incomplete (72.0, 77.4)
                sub_ranges = [
                    (1.5, 33.5, "weakly_constrained_fit", "Q2 clouds excluded from sample-b fit due to kinematic distance uncertainty"),
                    (33.5, 72.0, "primary_fit", "Sample-b fitted Q1 Perseus interval"),
                    (72.0, 77.4, "weakly_constrained_fit", "phi > 72 deg excluded from sample-b fit for potential incompleteness"),
                ]
                for s_i, (a0, a1, status, note) in enumerate(sub_ranges, 1):
                    p_s, xn, yn = _adaptive_sample_parametric(
                        a0, a1, eval_xy, max_step_kpc=max_step_kpc, must_include=(phi_kink,)
                    )
                    segs.append(
                        _make_segment(
                            model_id="S24",
                            variant_id=variant_key,
                            arm_id_native=arm,
                            arm_id_canonical=canon,
                            segment_id=f"S24_{variant_key}_{arm}_b{idx}_{s_i}",
                            geometry_origin="analytical_model",
                            constraint_status=status,
                            native_r_sun_kpc=r0,
                            native_rotation_model="Reid et al. (2019) Fit A5 (R_0=8.15 kpc)",
                            azimuth_min_deg=a0,
                            azimuth_max_deg=a1,
                            source_reference=f"Sun et al. (2024), Table 1 ({variant_key}) & Fig. 3",
                            gaia_variant_status="consistent_variant",
                            x_native=xn,
                            y_native=yn,
                            notes=note,
                        )
                    )
            else:
                p_s, xn, yn = _adaptive_sample_parametric(
                    lo, hi, eval_xy, max_step_kpc=max_step_kpc, must_include=(phi_kink,)
                )
                segs.append(
                    _make_segment(
                        model_id="S24",
                        variant_id=variant_key,
                        arm_id_native=arm,
                        arm_id_canonical=canon,
                        segment_id=f"S24_{variant_key}_{arm}_b{idx}",
                        geometry_origin="analytical_model",
                        constraint_status="primary_fit",
                        native_r_sun_kpc=r0,
                        native_rotation_model="Reid et al. (2019) Fit A5 (R_0=8.15 kpc)",
                        azimuth_min_deg=lo,
                        azimuth_max_deg=hi,
                        source_reference=f"Sun et al. (2024), Table 1 ({variant_key}) & Fig. 3",
                        gaia_variant_status="consistent_variant",
                        x_native=xn,
                        y_native=yn,
                        notes=f"Preserved observed CO interval {idx} (anti-center gap excluded).",
                    )
                )
    return segs


def import_existing_r19_x23_d25_segments(
    base_dir: Path,
    max_step_kpc: float = 0.008,
    include_a7_extensions: bool = True,
    include_d25_extrap: bool = False,
) -> dict[str, list[ExtendedSpiralSegment]]:
    """Import validated R19, X23, and D25 segments directly from Experiments A and A7 without modification."""
    models = load_all_models(base_dir / "data" / "models")
    out: dict[str, list[ExtendedSpiralSegment]] = {"R19": [], "X23": [], "D25": []}

    # Primary fitted analytical segments from Experiment A
    for m_key, mid, rot_model, gaia_st in [
        ("R19_fitted", "R19", "Reid et al. (2019) Fit A5 (R_0=8.15 kpc)", "not_in_gaia_fig22"),
        ("X23_maser", "X23", "Reid et al. (2019) Fit A5 (R_0=8.15 kpc)", "not_in_gaia_fig22"),
        ("X23_ob2", "X23", "Reid et al. (2019) Fit A5 (R_0=8.15 kpc)", "not_in_gaia_fig22"),
        ("D25_fitted", "D25", "GRAVITY R_0=8.277 kpc", "consistent_with_published_parameters"),
    ]:
        for seg in models[m_key]:
            c_nat = sample_segment_curve(seg, step_deg=0.05, max_spacing_kpc=max_step_kpc, frame_mode="native")
            status = "supplementary_fit" if m_key == "X23_ob2" else "primary_fit"
            out[mid].append(
                _make_segment(
                    model_id=mid,
                    variant_id=seg.variant,
                    arm_id_native=seg.arm_name,
                    arm_id_canonical=seg.canonical_arm,
                    segment_id=seg.segment_id,
                    geometry_origin="analytical_model",
                    constraint_status=status,
                    native_r_sun_kpc=seg.native_solar_radius_kpc,
                    native_rotation_model=rot_model,
                    azimuth_min_deg=seg.azimuth_min_deg,
                    azimuth_max_deg=seg.azimuth_max_deg,
                    source_reference=f"{mid} {seg.source_table} / {seg.source_figure}",
                    gaia_variant_status=gaia_st,
                    x_native=c_nat["x_kpc"],
                    y_native=c_nat["y_kpc"],
                    notes=seg.notes,
                )
            )

    # Optional D25 extrapolation matching SpiralMap / Gaia Fig. 22 ([-120, +60] deg outside [-90, 0] deg)
    if include_d25_extrap:
        for seg in models["D25_fitted"]:
            for suffix, lo, hi in [("ext_q3", -120.0, -90.0), ("ext_q1", 0.0, 60.0)]:
                c_nat = sample_segment_curve(
                    seg, beta_min_deg=lo, beta_max_deg=hi, step_deg=0.05, max_spacing_kpc=max_step_kpc, frame_mode="native"
                )
                out["D25"].append(
                    _make_segment(
                        model_id="D25",
                        variant_id="SpiralMap_extrap",
                        arm_id_native=f"{seg.arm_name} (extrap)",
                        arm_id_canonical=seg.canonical_arm,
                        segment_id=f"{seg.segment_id}_{suffix}",
                        geometry_origin="analytical_model",
                        constraint_status="published_extension",
                        native_r_sun_kpc=seg.native_solar_radius_kpc,
                        native_rotation_model="GRAVITY R_0=8.277 kpc",
                        azimuth_min_deg=lo,
                        azimuth_max_deg=hi,
                        source_reference="Drimmel et al. (2025) / SpiralMap maxphi_range [-120, 60] deg",
                        gaia_variant_status="consistent_with_published_parameters",
                        x_native=c_nat["x_kpc"],
                        y_native=c_nat["y_kpc"],
                        notes="Published/SpiralMap extrapolation beyond [-90, 0] deg recommended fit interval.",
                    )
                )

    # Experiment A7 published global extensions (read-only import from data/global_networks/)
    if include_a7_extensions:
        a7_dir = base_dir / "data" / "global_networks"
        meta_df = pd.read_csv(a7_dir / "global_network_segments.csv")
        r19_df = pd.read_csv(a7_dir / "reid_2019_global.csv")
        x23_df = pd.read_csv(a7_dir / "xu_2023_global.csv")

        for mid, df_pts, r_sun in [("R19", r19_df, 8.15), ("X23", x23_df, 8.15)]:
            sub_meta = meta_df[(meta_df["model_id"] == mid) & (meta_df["constraint_status"].isin([
                "additional_observational_constraint", "proposed_extension", "hypothetical_connection"
            ]))]
            for _, row in sub_meta.iterrows():
                sid = str(row["segment_id"])
                pts = df_pts[df_pts["segment_id"] == sid].sort_values("point_index")
                if len(pts) < 2:
                    continue
                xn = pts["x_native_kpc"].to_numpy(dtype=float)
                yn = pts["y_native_kpc"].to_numpy(dtype=float)
                # Densify polyline so segment spacing <= max_step_kpc
                ds = np.hypot(np.diff(xn), np.diff(yn))
                s = np.concatenate([[0.0], np.cumsum(ds)])
                if s[-1] > 0:
                    n_pts = max(len(xn), int(np.ceil(s[-1] / max_step_kpc)) + 1)
                    s_new = np.linspace(0.0, s[-1], n_pts)
                    xn = np.interp(s_new, s, xn)
                    yn = np.interp(s_new, s, yn)
                _, beta = galactocentric_cartesian_to_polar(xn, yn)
                origin_map = {
                    "published_coordinates": "published_coordinates",
                    "digitized_geometry": "vector_extraction",
                }
                status_map = {
                    "additional_observational_constraint": "published_extension",
                    "proposed_extension": "published_extension",
                    "hypothetical_connection": "published_extension",
                }
                out[mid].append(
                    _make_segment(
                        model_id=mid,
                        variant_id="A7_global_network",
                        arm_id_native=str(row["arm_name"]),
                        arm_id_canonical=str(row["canonical_arm"]),
                        segment_id=sid,
                        geometry_origin=origin_map.get(str(row["geometry_origin"]), str(row["geometry_origin"])),
                        constraint_status=status_map.get(str(row["constraint_status"]), "published_extension"),
                        native_r_sun_kpc=r_sun,
                        native_rotation_model="Reid et al. (2019) Fit A5 (R_0=8.15 kpc)",
                        azimuth_min_deg=float(np.min(beta)),
                        azimuth_max_deg=float(np.max(beta)),
                        source_reference=f"{mid} {row['source_figure']} (Experiment A7)",
                        gaia_variant_status="not_in_gaia_fig22",
                        x_native=xn,
                        y_native=yn,
                        notes=str(row.get("notes", "")),
                    )
                )
    return out


def build_lin_2026_secondary_segments(max_step_kpc: float = 0.008) -> list[ExtendedSpiralSegment]:
    """Optional secondary diagnostic: Lin et al. (2026) Table 3 'New' Cepheid arm fits (R_0 = 8.15 kpc)."""
    r0 = 8.15
    segs: list[ExtendedSpiralSegment] = []
    for rec in LIN_2026_NEW_TABLE3:
        def eval_xy(b_arr, _r=rec["r_ref"], _b0=rec["beta_ref"], _p=rec["psi"]):
            r = evaluate_log_spiral(b_arr, _r, _b0, _p)
            return galactocentric_polar_to_cartesian(r, b_arr)

        b_s, xn, yn = _adaptive_sample_parametric(rec["beta_min"], rec["beta_max"], eval_xy, max_step_kpc=max_step_kpc)
        segs.append(
            _make_segment(
                model_id="LIN26_NEW",
                variant_id="Table3_New_SubsampleA",
                arm_id_native=rec["arm"],
                arm_id_canonical=rec["canonical_arm"],
                segment_id=f"LIN26_New_{rec['arm']}",
                geometry_origin="analytical_model",
                constraint_status="supplementary_fit",
                native_r_sun_kpc=r0,
                native_rotation_model="Fiducial R_0=8.15 kpc (Lin et al. 2026)",
                azimuth_min_deg=rec["beta_min"],
                azimuth_max_deg=rec["beta_max"],
                source_reference="Lin et al. (2026), Table 3 (New, subsample A)",
                gaia_variant_status="not_in_gaia_fig22",
                x_native=xn,
                y_native=yn,
                notes="Optional secondary diagnostic ONLY; overlaps Skowron Cepheids, excluded from primary 7-model set.",
            )
        )
    return segs


def build_all_b7_models(
    base_dir: Path,
    max_step_kpc: float = 0.008,
) -> dict[str, list[ExtendedSpiralSegment]]:
    """Build all 7 primary models plus documented sensitivity variants."""
    existing = import_existing_r19_x23_d25_segments(
        base_dir, max_step_kpc=max_step_kpc, include_a7_extensions=True, include_d25_extrap=True
    )
    return {
        "L06": build_levine_2006_segments(r_max_kpc=25.0, max_step_kpc=max_step_kpc, include_inward_extrap=True),
        "HH14_HII": build_hou_han_2014_segments("HH14_HII_R83", max_step_kpc=max_step_kpc, include_local_arm=True),
        "HH14_MULTI": build_hou_han_2014_segments("HH14_MULTI_R83", max_step_kpc=max_step_kpc, include_local_arm=True),
        "R19": existing["R19"],
        "X23": existing["X23"],
        "S24": build_sun_2024_segments("M2b", max_step_kpc=max_step_kpc, include_gap_bridge=False),
        "D25": existing["D25"],
        # Sensitivity variants (kept separate)
        "HH14_HII_R85": build_hou_han_2014_segments("HH14_HII_R85", max_step_kpc=max_step_kpc, include_local_arm=True),
        "HH14_MULTI_R85": build_hou_han_2014_segments("HH14_MULTI_R85", max_step_kpc=max_step_kpc, include_local_arm=True),
        "S24_M1a": build_sun_2024_segments("M1a", max_step_kpc=max_step_kpc, include_gap_bridge=False),
        "S24_M1b": build_sun_2024_segments("M1b", max_step_kpc=max_step_kpc, include_gap_bridge=False),
        "S24_M2a": build_sun_2024_segments("M2a", max_step_kpc=max_step_kpc, include_gap_bridge=False),
        "S24_M2b_CONT": build_sun_2024_segments("M2b", max_step_kpc=max_step_kpc, include_gap_bridge=True),
        "LIN26_NEW": build_lin_2026_secondary_segments(max_step_kpc=max_step_kpc),
    }


def select_segments_by_scope(
    segments: list[ExtendedSpiralSegment],
    scope: str = "published_full",
) -> list[ExtendedSpiralSegment]:
    """Filter segments by constraint scope:
      - 'primary_fitted': only strictly primary_fit segments (excludes dashed/weakly constrained, extensions, extrapolations)
      - 'published_full': primary_fit + supplementary_fit + weakly_constrained_fit (published fitted prescriptions without global extensions/extrapolations)
      - 'published_extended': published_full + published_extension (includes A7 global networks & D25 SpiralMap extension, excludes new L06 inward extrap)
      - 'with_extrapolation': everything including explicit_extrapolation
    """
    allowed = {
        "primary_fitted": {"primary_fit"},
        "published_full": {"primary_fit", "supplementary_fit", "weakly_constrained_fit"},
        "published_extended": {"primary_fit", "supplementary_fit", "weakly_constrained_fit", "published_extension"},
        "with_extrapolation": {"primary_fit", "supplementary_fit", "weakly_constrained_fit", "published_extension", "explicit_extrapolation"},
    }
    if scope not in allowed:
        raise ValueError(f"Unknown scope: {scope!r}")
    return [s for s in segments if s.constraint_status in allowed[scope]]


def export_b7_processed_model_tables(
    models_dict: dict[str, list[ExtendedSpiralSegment]],
    out_dir: Path,
) -> None:
    """Persist structured B7 processed model parameter, variant, and sampled locus CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. model_parameters.csv (metadata for every primary segment)
    meta_rows = []
    for mid in EXTENDED_COMPARISON_MODELS:
        for s in models_dict[mid]:
            meta_rows.append({
                "model_id": s.model_id,
                "variant_id": s.variant_id,
                "arm_id_native": s.arm_id_native,
                "arm_id_canonical": s.arm_id_canonical,
                "segment_id": s.segment_id,
                "geometry_origin": s.geometry_origin,
                "constraint_status": s.constraint_status,
                "native_r_sun_kpc": s.native_r_sun_kpc,
                "native_rotation_model": s.native_rotation_model,
                "azimuth_min_deg": round(s.azimuth_min_deg, 4),
                "azimuth_max_deg": round(s.azimuth_max_deg, 4),
                "arc_length_kpc": round(s.arc_length_kpc("native"), 4),
                "n_points": len(s.x_native_kpc),
                "source_reference": s.source_reference,
                "gaia_variant_status": s.gaia_variant_status,
                "notes": s.notes,
            })
    pd.DataFrame(meta_rows).to_csv(out_dir / "model_parameters.csv", index=False)

    # 2. model_variants.csv (summary of all primary + sensitivity variants)
    var_rows = []
    for key, segs in models_dict.items():
        prim = [s for s in segs if s.constraint_status == "primary_fit"]
        pub = [s for s in segs if s.constraint_status in {"primary_fit", "supplementary_fit", "weakly_constrained_fit"}]
        ext = [s for s in segs if s.constraint_status == "published_extension"]
        var_rows.append({
            "registry_key": key,
            "model_id": segs[0].model_id if segs else key,
            "is_primary_seven": key in EXTENDED_COMPARISON_MODELS,
            "in_gaia_group": key in GAIA_COMPARISON_MODELS,
            "native_r_sun_kpc": segs[0].native_r_sun_kpc if segs else np.nan,
            "n_segments_primary_fit": len(prim),
            "n_segments_published_full": len(pub),
            "n_segments_extensions": len(ext),
            "length_published_full_kpc": round(sum(s.arc_length_kpc("harmonized") for s in pub), 3),
            "length_with_extensions_kpc": round(sum(s.arc_length_kpc("harmonized") for s in pub + ext), 3),
        })
    pd.DataFrame(var_rows).to_csv(out_dir / "model_variants.csv", index=False)

    # 3. model_segments_native.csv and model_segments_harmonized.csv (decimated to ~0.05 kpc for compact CSV storage)
    nat_rows, harm_rows = [], []
    for mid in EXTENDED_COMPARISON_MODELS:
        for s in models_dict[mid]:
            # Thin by stride ~6 (~0.048 kpc) so CSV stays readable while full in-memory sampling is <=0.008 kpc
            step = max(1, int(round(0.05 / 0.008)))
            idx = np.unique(np.concatenate([np.arange(0, len(s.x_native_kpc), step), [len(s.x_native_kpc) - 1]]))
            for k, i in enumerate(idx):
                nat_rows.append({
                    "model_id": s.model_id,
                    "segment_id": s.segment_id,
                    "constraint_status": s.constraint_status,
                    "point_index": k,
                    "x_kpc": round(float(s.x_native_kpc[i]), 5),
                    "y_kpc": round(float(s.y_native_kpc[i]), 5),
                })
                harm_rows.append({
                    "model_id": s.model_id,
                    "segment_id": s.segment_id,
                    "constraint_status": s.constraint_status,
                    "point_index": k,
                    "x_kpc": round(float(s.x_harmonized_kpc[i]), 5),
                    "y_kpc": round(float(s.y_harmonized_kpc[i]), 5),
                })
    pd.DataFrame(nat_rows).to_csv(out_dir / "model_segments_native.csv", index=False)
    pd.DataFrame(harm_rows).to_csv(out_dir / "model_segments_harmonized.csv", index=False)

