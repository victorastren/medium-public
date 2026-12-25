"""Experiment B7: Spatial eligibility masks (coverage domains) for all seven spiral-arm models.

Crucial methodological principle (Section 8.2):
  A model must NEVER be penalized with a large point-to-arm residual for a star lying
  outside the Galactic region where that model provides published constraints.

Each model's spatial domain is defined explicitly from its published observational footprint,
fitting intervals, radial limits, and excluded regions (evaluated in the harmonized common
Galactocentric frame R_sun = 8.122 kpc using heliocentric (l, d) and Galactocentric (R_GC, beta)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    galactocentric_cartesian_to_polar,
    galactocentric_to_heliocentric_plane,
)
from .extended_spiral_models import EXTENDED_COMPARISON_MODELS, GAIA_COMPARISON_MODELS


@dataclass(frozen=True)
class ModelDomainSpec:
    model_id: str
    scope: str
    domain_description: str
    radial_min_kpc: float
    radial_max_kpc: float
    azimuth_or_longitude_rule: str
    excluded_regions: str
    is_geometrical_approximation: bool
    source_reference: str


def _l_dist(l_deg: np.ndarray, target_deg: float) -> np.ndarray:
    diff = ((l_deg - target_deg + 180.0) % 360.0) - 180.0
    return np.abs(diff)


def evaluate_model_domain_mask(
    model_id: str,
    x_kpc: np.ndarray,
    y_kpc: np.ndarray,
    scope: str = "published_full",
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> np.ndarray:
    """Return boolean eligibility mask for stars at common-frame (x_kpc, y_kpc).

    scope:
      - 'primary_fitted'    : strictly constrained fitted domain (excludes dashed far-side, Q2 Perseus, extensions)
      - 'published_full'    : published fitted prescription domain (default fair model-specific domain)
      - 'published_extended': includes published A7 global networks (R19, X23) and D25 SpiralMap extension
    """
    x = np.asarray(x_kpc, dtype=float)
    y = np.asarray(y_kpc, dtype=float)
    r_gc, beta_deg = galactocentric_cartesian_to_polar(x, y)
    d_helio, l_deg = galactocentric_to_heliocentric_plane(x, y, solar_radius_kpc=solar_radius_kpc)
    valid_xy = np.isfinite(x) & np.isfinite(y)

    if model_id == "L06":
        # Levine et al. (2006): outer H I disk R >= 8.6 kpc (R <= 25 kpc spiral coherence),
        # excluding +/-15 deg around Sun-GC line (|l| <= 15 deg or |l - 180| <= 15 deg).
        # Shift radial threshold minimally from 8.6 to 8.6 + (R_sun_common - 8.5) ~ 8.22 kpc?
        # Keep published physical outer-disk threshold R_GC >= 8.6 kpc (evaluated in native-equivalent R_GC,
        # or explicitly R_GC >= 8.6 kpc in common frame; both are clearly documented!).
        in_wedge = (_l_dist(l_deg, 0.0) <= 15.0) | (_l_dist(l_deg, 180.0) <= 15.0)
        if scope == "with_extrapolation":
            return valid_xy & (r_gc >= 3.5) & (r_gc <= 25.0) & (~in_wedge)
        return valid_xy & (r_gc >= 8.6) & (r_gc <= 25.0) & (~in_wedge)

    if model_id in {"HH14_HII", "HH14_MULTI", "HH14_HII_R85", "HH14_MULTI_R85"}:
        # Hou & Han (2014): all-sky H II / GMC / maser catalog covering R_GC in [2.5, 22.0] kpc.
        # In Figs. 11 & 14, far-side GC cone (Y < 0, 340 <= l <= 20 deg) has dashed/uncertain positions.
        in_farside_uncertain = (y < 0.0) & ((l_deg >= 340.0) | (l_deg <= 20.0))
        base = valid_xy & (r_gc >= 2.5) & (r_gc <= 22.0)
        if scope == "primary_fitted":
            return base & (~in_farside_uncertain)
        return base

    if model_id in {"S24", "S24_M1a", "S24_M1b", "S24_M2a", "S24_M2b_CONT"}:
        # Sun et al. (2024): Northern outer Galaxy MWISP 12CO survey (Perseus, Outer, OSC).
        # Covers outer disk beyond Perseus inner envelope (R_GC >= 8.5 kpc, up to 22.5 kpc),
        # azimuth beta in [-27.3, +155.8] deg (northern sky + Q3 outer extension),
        # excluding the anti-center kinematic gap around beta ~ 0 deg (|beta| < 3.8 deg) unless continuous.
        in_radial = (r_gc >= 8.5) & (r_gc <= 22.5)
        if scope == "primary_fitted":
            # Strictly outside the Perseus anti-center gap (-3.8..1.5) and within northern outer survey
            in_az = ((beta_deg >= -27.3) & (beta_deg <= -3.8)) | ((beta_deg >= 1.5) & (beta_deg <= 155.8))
            return valid_xy & in_radial & in_az
        if model_id == "S24_M2b_CONT":
            in_az = (beta_deg >= -27.3) & (beta_deg <= 155.8)
            return valid_xy & in_radial & in_az
        in_az = ((beta_deg >= -27.3) & (beta_deg <= -3.8)) | ((beta_deg >= 1.5) & (beta_deg <= 155.8))
        return valid_xy & in_radial & in_az

    if model_id == "D25":
        # Drimmel et al. (2025): recommended fitting interval -90 <= beta <= 0 deg, R_GC in [4.0, 22.0] kpc
        if scope == "published_extended":
            return valid_xy & (beta_deg >= -120.0) & (beta_deg <= 60.0) & (r_gc >= 3.5) & (r_gc <= 24.0)
        return valid_xy & (beta_deg >= -90.0) & (beta_deg <= 0.0) & (r_gc >= 3.5) & (r_gc <= 22.5)

    if model_id == "R19":
        # Reid et al. (2019):
        #   primary_fitted / published_full: maser parallax fitted footprint (beta in [-23, +115] deg, R_GC in [3.0, 16.5] kpc)
        #   published_extended: A7 BDC v2.4 global 4-arm network across all 4 quadrants (R_GC in [2.5, 18.0] kpc)
        if scope == "published_extended":
            return valid_xy & (r_gc >= 2.5) & (r_gc <= 18.5)
        return valid_xy & (beta_deg >= -23.0) & (beta_deg <= 115.0) & (r_gc >= 3.0) & (r_gc <= 16.5)

    if model_id == "X23":
        # Xu et al. (2023):
        #   primary_fitted: maser fits (beta in [-44, +141] deg, R_GC in [3.0, 16.5] kpc)
        #   published_full: maser + OB2 fits (extends into Q3/Q4 down to beta = -80 deg, R_GC in [3.0, 16.5] kpc)
        #   published_extended: A7 global network with Q4 extensions & bar connections (beta in [-140, +141] deg, R_GC in [2.5, 17.5] kpc)
        if scope == "primary_fitted":
            return valid_xy & (beta_deg >= -44.0) & (beta_deg <= 141.0) & (r_gc >= 3.0) & (r_gc <= 16.5)
        if scope == "published_extended":
            return valid_xy & (beta_deg >= -140.0) & (beta_deg <= 141.0) & (r_gc >= 2.5) & (r_gc <= 17.5)
        return valid_xy & (beta_deg >= -80.0) & (beta_deg <= 141.0) & (r_gc >= 3.0) & (r_gc <= 16.5)

    if model_id == "LIN26_NEW":
        return valid_xy & (r_gc >= 3.0) & (r_gc <= 18.0)

    raise ValueError(f"Unknown model_id for domain mask: {model_id!r}")


def get_model_domain_table() -> pd.DataFrame:
    """Return structured documentation of every primary model's spatial domain (for model_domains.csv)."""
    specs = [
        ModelDomainSpec(
            "L06", "published_full",
            "Outer-disk H I map: 8.6 <= R_GC <= 25.0 kpc, excluding +/-15 deg wedges around Sun-GC line (|l|<=15 or |l-180|<=15 deg).",
            8.6, 25.0, "All azimuths outside +/-15 deg of Sun-GC line", "R_GC < 8.6 kpc; |l|<=15 deg; |l-180|<=15 deg",
            False, "Levine et al. (2006) Sect. 2 & Figs. 1, 3, 4A",
        ),
        ModelDomainSpec(
            "HH14_HII", "published_full",
            "All-sky H II region disk: 2.5 <= R_GC <= 22.0 kpc (primary_fitted excludes far-side 340<=l<=20 deg dashed cone).",
            2.5, 22.0, "Full disk (theta 40..620 deg across 6 PL arms + Local)", "Far-side 340<=l<=20 deg flagged weakly constrained",
            True, "Hou & Han (2014) Table 4, Figs. 11 & 14",
        ),
        ModelDomainSpec(
            "HH14_MULTI", "published_full",
            "All-sky 3-tracer disk (H II + GMCs + masers): 2.5 <= R_GC <= 22.0 kpc (primary_fitted excludes far-side 340<=l<=20 deg cone).",
            2.5, 22.0, "Full disk (theta 40..625 deg across 6 PL arms + Local)", "Far-side 340<=l<=20 deg flagged weakly constrained",
            True, "Hou & Han (2014) Table 4, Figs. 11 & 14",
        ),
        ModelDomainSpec(
            "R19", "published_full",
            "Maser parallax fitted footprint: -23 <= beta <= +115 deg, 3.0 <= R_GC <= 16.5 kpc (published_extended: full-disk BDC v2.4, R_GC in [2.5, 18.5]).",
            3.0, 16.5, "-23 <= beta <= +115 deg (fitted); all-sky (A7 extended)", "Q4 / far-side absent in primary maser fits",
            True, "Reid et al. (2019) Table 2 & BDC v2.4 (Exp. A7)",
        ),
        ModelDomainSpec(
            "X23", "published_full",
            "Maser + OB2 fitted footprint: -80 <= beta <= +141 deg, 3.0 <= R_GC <= 16.5 kpc (primary_fitted masers: -44..+141 deg; A7 extended: -140..+141 deg).",
            3.0, 16.5, "-80 <= beta <= +141 deg (maser+OB2); -140..+141 (A7 extended)", "Far-side Q4 & Outer arm global connection unresolved",
            True, "Xu et al. (2023) Table 2 & Fig. 5 (Exp. A7)",
        ),
        ModelDomainSpec(
            "S24", "published_full",
            "Northern outer-disk MWISP 12CO survey: 8.5 <= R_GC <= 22.5 kpc, beta in [-27.3,-3.8] U [1.5,155.8] deg.",
            8.5, 22.5, "beta in [-27.3,-3.8] U [1.5,155.8] deg", "Inner Galaxy (R<8.5 kpc), Local Arm, Q4, anti-center gap (-3.8..1.5 deg)",
            False, "Sun et al. (2024) Table 1 & Fig. 3",
        ),
        ModelDomainSpec(
            "D25", "published_full",
            "Recommended Cepheid fitting wedge: -90 <= beta <= 0 deg, 3.5 <= R_GC <= 22.5 kpc (published_extended: SpiralMap [-120,+60] deg).",
            3.5, 22.5, "-90 <= beta <= 0 deg (fitted); -120..+60 deg (SpiralMap extrap)", "Q1/Q2 (beta>0) & far side outside recommended fit interval",
            False, "Drimmel et al. (2025) Table 2 & Figs. 7-9",
        ),
    ]
    return pd.DataFrame([s.__dict__ for s in specs])


def compute_paired_domain_masks(
    df_paired: pd.DataFrame,
    model_ids: list[str] | None = None,
    scope: str = "published_full",
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute per-model masks at S25, DR4, and JOINT (both S25 & DR4 inside domain) positions."""
    mids = EXTENDED_COMPARISON_MODELS if model_ids is None else model_ids
    xs = df_paired["x_s25_kpc"].to_numpy(dtype=float)
    ys = df_paired["y_s25_kpc"].to_numpy(dtype=float)
    xd = df_paired["x_dr4_kpc"].to_numpy(dtype=float)
    yd = df_paired["y_dr4_kpc"].to_numpy(dtype=float)
    out: dict[str, dict[str, np.ndarray]] = {}
    for mid in mids:
        m_s25 = evaluate_model_domain_mask(mid, xs, ys, scope=scope, solar_radius_kpc=solar_radius_kpc)
        m_dr4 = evaluate_model_domain_mask(mid, xd, yd, scope=scope, solar_radius_kpc=solar_radius_kpc)
        out[mid] = {
            "s25": m_s25,
            "dr4": m_dr4,
            "joint": m_s25 & m_dr4,
        }
    return out


def compute_pairwise_common_support(
    masks: dict[str, dict[str, np.ndarray]],
    model_ids: list[str] | None = None,
    r_gc_s25_kpc: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute pairwise and group common-support sample counts using joint paired eligibility."""
    mids = EXTENDED_COMPARISON_MODELS if model_ids is None else model_ids
    n_tot = len(next(iter(masks.values()))["joint"])
    rows = []
    for m1 in mids:
        for m2 in mids:
            j = masks[m1]["joint"] & masks[m2]["joint"]
            n_j = int(j.sum())
            rows.append({
                "model_a": m1,
                "model_b": m2,
                "n_common_joint": n_j,
                "frac_of_paired_sample": round(n_j / n_tot, 4) if n_tot else 0.0,
                "n_common_s25": int((masks[m1]["s25"] & masks[m2]["s25"]).sum()),
                "n_common_dr4": int((masks[m1]["dr4"] & masks[m2]["dr4"]).sum()),
                "robust_ge_20": bool(n_j >= 20),
            })
    # Add Gaia 5-model and Extended 7-model all-model common rows (full & 10-20 kpc outer-disk subset)
    gaia_j = np.ones(n_tot, dtype=bool)
    for m in GAIA_COMPARISON_MODELS:
        if m in masks:
            gaia_j &= masks[m]["joint"]
    ext_j = np.ones(n_tot, dtype=bool)
    for m in mids:
        ext_j &= masks[m]["joint"]
    group_entries: list[tuple[str, np.ndarray]] = [
        ("ALL_GAIA_5", gaia_j),
        ("ALL_EXTENDED_7", ext_j),
    ]
    if r_gc_s25_kpc is not None:
        in_od = (r_gc_s25_kpc >= 10.0) & (r_gc_s25_kpc <= 20.0)
        group_entries.extend([
            ("ALL_GAIA_5_10_20", gaia_j & in_od),
            ("ALL_EXTENDED_7_10_20", ext_j & in_od),
            (
                "D25_HH14_10_20",
                masks["D25"]["joint"] & masks["HH14_HII"]["joint"] & masks["HH14_MULTI"]["joint"] & in_od,
            ),
        ])
    if "R19" in masks and "X23" in masks:
        group_entries.append(("R19_X23_COMMON", masks["R19"]["joint"] & masks["X23"]["joint"]))
    for label, arr in group_entries:
        n_j = int(arr.sum())
        rows.append({
            "model_a": label,
            "model_b": label,
            "n_common_joint": n_j,
            "frac_of_paired_sample": round(n_j / n_tot, 4) if n_tot else 0.0,
            "n_common_s25": n_j,
            "n_common_dr4": n_j,
            "robust_ge_20": bool(n_j >= 20),
        })
    return pd.DataFrame(rows)

