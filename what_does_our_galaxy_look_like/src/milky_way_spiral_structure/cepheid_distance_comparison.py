"""Comparison, parallax validation, and spatial-displacement metrics for Experiment B6."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC, heliocentric_to_galactocentric
from .geometry import distance_points_to_polylines, sample_segment_curve


def summarize_paired_distances(
    df: pd.DataFrame,
    label: str = "B6_primary",
    n_boot: int = 2000,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Compute signed/abs/fractional distance differences, Delta mu, and bootstrap CIs."""
    d_dr4 = df["d_dr4_kpc"].to_numpy(dtype=float)
    d_s25 = df["dist_kpc"].to_numpy(dtype=float)
    ok = np.isfinite(d_dr4) & np.isfinite(d_s25) & (d_s25 > 0) & (d_dr4 > 0)
    d_dr4, d_s25 = d_dr4[ok], d_s25[ok]
    if len(d_dr4) == 0:
        return {"sample": label, "n": 0}

    dd = d_dr4 - d_s25
    pct = 100.0 * dd / d_s25
    dmu = 5.0 * np.log10(d_dr4 / d_s25)
    mad_pct = float(1.4826 * np.median(np.abs(pct - np.median(pct))))

    rng = np.random.default_rng(seed)
    boot_med_pct = np.empty(n_boot, dtype=float)
    boot_med_dd = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, len(d_dr4), size=len(d_dr4))
        boot_med_pct[i] = float(np.median(pct[idx]))
        boot_med_dd[i] = float(np.median(dd[idx]))

    return {
        "sample": label,
        "n": int(len(d_dr4)),
        "median_delta_d_kpc": float(np.median(dd)),
        "median_delta_d_ci_lo": float(np.percentile(boot_med_dd, 2.5)),
        "median_delta_d_ci_hi": float(np.percentile(boot_med_dd, 97.5)),
        "median_abs_delta_d_kpc": float(np.median(np.abs(dd))),
        "median_pct_diff": float(np.median(pct)),
        "median_pct_diff_ci_lo": float(np.percentile(boot_med_pct, 2.5)),
        "median_pct_diff_ci_hi": float(np.percentile(boot_med_pct, 97.5)),
        "robust_sigma_pct": mad_pct,
        "pct_diff_p16": float(np.percentile(pct, 16.0)),
        "pct_diff_p84": float(np.percentile(pct, 84.0)),
        "median_delta_mu_mag": float(np.median(dmu)),
        "frac_within_5pct": float(np.mean(np.abs(pct) <= 5.0)),
        "frac_within_10pct": float(np.mean(np.abs(pct) <= 10.0)),
        "frac_within_20pct": float(np.mean(np.abs(pct) <= 20.0)),
        "median_frac_err_dr4_pct": float(100.0 * np.nanmedian(df["frac_d_err"].to_numpy(dtype=float)[ok])),
        "median_frac_err_s25_pct": float(100.0 * np.nanmedian(df["frac_err_dist"].to_numpy(dtype=float)[ok])),
    }


def compute_parallax_validation(
    df: pd.DataFrame,
    epsilon_mas: float = -0.014,
) -> pd.DataFrame:
    """Evaluate Delta_plx = plx_cat - plx_bias + epsilon - 1/d_phot (in microarcsec)."""
    plx = pd.to_numeric(df["parallax"], errors="coerce").to_numpy(dtype=float)
    e_plx = pd.to_numeric(df["parallax_error"], errors="coerce").to_numpy(dtype=float)
    bias = pd.to_numeric(df["tentative_parallax_bias"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    d_phot = pd.to_numeric(df["d_dr4_kpc"], errors="coerce").to_numpy(dtype=float)
    e_d = pd.to_numeric(df["d_err_sym_kpc"], errors="coerce").to_numpy(dtype=float)

    plx_phot = 1.0 / d_phot
    e_plx_phot = e_d / (d_phot ** 2)
    resid_mas = plx - bias + epsilon_mas - plx_phot
    resid_uas = 1000.0 * resid_mas
    sig_comb_mas = np.hypot(e_plx, e_plx_phot)
    z_score = resid_mas / np.where(sig_comb_mas > 0, sig_comb_mas, np.nan)
    frac_plx = np.where(plx > 0, e_plx / plx, np.inf)

    rows = []
    for tag, mask in [
        ("all_valid_plx", np.isfinite(resid_uas) & np.isfinite(e_plx) & (e_plx > 0)),
        ("plx_err_lt_20pct", np.isfinite(resid_uas) & (plx > 0) & (frac_plx < 0.20)),
        ("plx_err_lt_10pct", np.isfinite(resid_uas) & (plx > 0) & (frac_plx < 0.10)),
    ]:
        rv = resid_uas[mask]
        zv = z_score[mask]
        if len(rv) == 0:
            rows.append({"subset": tag, "n": 0})
            continue
        med = float(np.median(rv))
        nmad = float(1.4826 * np.median(np.abs(rv - med)))
        rows.append({
            "subset": tag,
            "n": int(len(rv)),
            "median_resid_uas": med,
            "nmad_resid_uas": nmad,
            "p16_resid_uas": float(np.percentile(rv, 16.0)),
            "p84_resid_uas": float(np.percentile(rv, 84.0)),
            "median_z": float(np.nanmedian(zv)),
            "nmad_z": float(1.4826 * np.nanmedian(np.abs(zv - np.nanmedian(zv)))),
        })
    return pd.DataFrame(rows)


def compute_spatial_displacements(
    df: pd.DataFrame,
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> pd.DataFrame:
    """Compute fixed-(l, b) Cartesian displacements in the common R_sun=8.122 kpc frame."""
    out = df.copy()
    l_deg = out["GLON"].to_numpy(dtype=float)
    b_deg = out["GLAT"].to_numpy(dtype=float)
    xs, ys = heliocentric_to_galactocentric(out["dist_kpc"].to_numpy(dtype=float), l_deg, b_deg, solar_radius_kpc)
    xd, yd = heliocentric_to_galactocentric(out["d_dr4_kpc"].to_numpy(dtype=float), l_deg, b_deg, solar_radius_kpc)
    out["x_s25_kpc"] = xs
    out["y_s25_kpc"] = ys
    out["x_dr4_kpc"] = xd
    out["y_dr4_kpc"] = yd
    out["delta_r_plane_kpc"] = np.hypot(xd - xs, yd - ys)
    out["z_s25_kpc"] = out["dist_kpc"].to_numpy(dtype=float) * np.sin(np.deg2rad(b_deg))
    out["z_dr4_kpc"] = out["d_dr4_kpc"].to_numpy(dtype=float) * np.sin(np.deg2rad(b_deg))
    out["dr4_moved_beyond_25kpc"] = out["d_dr4_kpc"] > 25.0
    return out


def compute_q1_model_distance_check(
    df_disp: pd.DataFrame,
    models: dict[str, list],
    solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> dict[str, float]:
    """Repeat Experiment B3 Q1 nearest-arm comparison on identical matched Cepheids."""
    q1 = df_disp[df_disp["quadrant"] == 1].copy()
    r19_polys = [(c["x_kpc"], c["y_kpc"]) for c in (sample_segment_curve(s, step_deg=0.1, frame_mode="harmonized", target_solar_radius_kpc=solar_radius_kpc) for s in models["R19_fitted"])]
    x23_polys = [(c["x_kpc"], c["y_kpc"]) for c in (sample_segment_curve(s, step_deg=0.1, frame_mode="harmonized", target_solar_radius_kpc=solar_radius_kpc) for s in models["X23_maser"])]

    d_r19_s25 = distance_points_to_polylines(q1["x_s25_kpc"].to_numpy(), q1["y_s25_kpc"].to_numpy(), r19_polys)
    d_x23_s25 = distance_points_to_polylines(q1["x_s25_kpc"].to_numpy(), q1["y_s25_kpc"].to_numpy(), x23_polys)
    d_r19_dr4 = distance_points_to_polylines(q1["x_dr4_kpc"].to_numpy(), q1["y_dr4_kpc"].to_numpy(), r19_polys)
    d_x23_dr4 = distance_points_to_polylines(q1["x_dr4_kpc"].to_numpy(), q1["y_dr4_kpc"].to_numpy(), x23_polys)

    return {
        "n_q1_matched": int(len(q1)),
        "s25_med_r19_pc": float(1000.0 * np.median(d_r19_s25)),
        "s25_med_x23_pc": float(1000.0 * np.median(d_x23_s25)),
        "s25_diff_r19_minus_x23_pc": float(1000.0 * (np.median(d_r19_s25) - np.median(d_x23_s25))),
        "dr4_med_r19_pc": float(1000.0 * np.median(d_r19_dr4)),
        "dr4_med_x23_pc": float(1000.0 * np.median(d_x23_dr4)),
        "dr4_diff_r19_minus_x23_pc": float(1000.0 * (np.median(d_r19_dr4) - np.median(d_x23_dr4))),
    }

