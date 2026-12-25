"""Gaia DR4 classical Cepheid PWZ distance reconstruction (Appendix A, arXiv:2612.03531).

Implements the exact published calibration from Gaia Collaboration et al. (2026)
Table A.1 without refitting, preserving 64-bit source identifiers as strings:
  - Fundamentalization: P_F = P_1O * (1.418 + 0.114 * log10(P_1O))
  - Period-Color: C_0 = 0.881 + 0.318 * (log10(P_F) - 1.0), sigma_PC = 0.063 mag
  - Dynamic Wesenheit: q = q0 + q1 * E, w_G = G - q * C (negative E flagged, not truncated)
  - PWZ: W_G = alpha + beta * (log10(P_F) - 1.0) + gamma * [Fe/H]
  - Distance: mu = w_G - W_G, d = 10^((mu - 10) / 5) kpc  (NO epsilon applied!)
  - Metallicity: rescaled SOS ([Fe/H]_cal = 1.367 [Fe/H]_SOS + 0.025, sigma=0.29)
    or 15-iteration radial gradient ([Fe/H] = -0.064 R_GC + 0.530, sigma=0.11, R_0=8.12 kpc).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PWZ_SEED = 20261223


def load_pwz_calibration(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fundamentalize_period(p_1o: np.ndarray | float, c0: float = 1.418, c1: float = 0.114) -> np.ndarray | float:
    """Convert first-overtone period P_1O (days) to fundamentalized equivalent P_F."""
    p = np.asarray(p_1o, dtype=float)
    pf = p * (c0 + c1 * np.log10(p))
    return float(pf) if np.ndim(p_1o) == 0 else pf


def select_fundamental_period_row(row: pd.Series, c0: float = 1.418, c1: float = 0.114) -> tuple[float, float, str]:
    """Select (P_F, e_P_F, period_origin) from a vari_cepheid row per Appendix A rules."""
    pf = pd.to_numeric(row.get("pf"), errors="coerce")
    epf = pd.to_numeric(row.get("pf_error"), errors="coerce")
    p1o = pd.to_numeric(row.get("p1_o"), errors="coerce")
    ep1o = pd.to_numeric(row.get("p1_o_error"), errors="coerce")
    mode = str(row.get("mode_best_classification", "")).strip().upper()

    if np.isfinite(pf) and pf > 0:
        return float(pf), (float(epf) if np.isfinite(epf) and epf >= 0 else 0.0), "pf_direct"
    if np.isfinite(p1o) and p1o > 0 and mode in {"FIRST_OVERTONE", "MULTI", "1O", "F1O", "1O2O", ""}:
        pf_val = float(fundamentalize_period(p1o, c0, c1))
        # Derivative dP_F / dP_1O = c0 + c1*(log10(P_1O) + 1/ln(10))
        dp = c0 + c1 * (math.log10(float(p1o)) + 1.0 / math.log(10.0))
        epf_val = abs(dp) * float(ep1o) if np.isfinite(ep1o) and ep1o >= 0 else 0.0
        return pf_val, epf_val, "p1o_fundamentalized"
    return float("nan"), float("nan"), "invalid_or_2o_only"


def intrinsic_color(log10_pf: np.ndarray | float, a0: float = 0.881, a1: float = 0.318) -> np.ndarray | float:
    return a0 + a1 * (np.asarray(log10_pf, dtype=float) - 1.0)


def dynamic_wesenheit(
    g_mag: np.ndarray | float,
    bp_mag: np.ndarray | float,
    rp_mag: np.ndarray | float,
    log10_pf: np.ndarray | float,
    q0: float = 1.970,
    q1: float = -0.107,
    a0: float = 0.881,
    a1: float = 0.318,
    c_scatter: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (w_G, C_obs, C_0, E) without truncating negative color excess."""
    c_obs = np.asarray(bp_mag, dtype=float) - np.asarray(rp_mag, dtype=float)
    c0 = intrinsic_color(log10_pf, a0=a0, a1=a1) + np.asarray(c_scatter, dtype=float)
    excess = c_obs - c0
    q = q0 + q1 * excess
    w_g = np.asarray(g_mag, dtype=float) - q * c_obs
    return w_g, c_obs, c0, excess


def absolute_wesenheit(
    log10_pf: np.ndarray | float,
    feh: np.ndarray | float,
    alpha: float = -5.969,
    beta: float = -3.251,
    gamma: float = -0.268,
) -> np.ndarray:
    return alpha + beta * (np.asarray(log10_pf, dtype=float) - 1.0) + gamma * np.asarray(feh, dtype=float)


def distance_from_modulus(mu: np.ndarray | float) -> np.ndarray:
    """Convert distance modulus mu = w_G - W_G to distance in kpc."""
    return 10.0 ** ((np.asarray(mu, dtype=float) - 10.0) / 5.0)


def galactocentric_radius_kpc(
    d_kpc: np.ndarray | float,
    l_deg: np.ndarray | float,
    b_deg: np.ndarray | float,
    r_sun_kpc: np.ndarray | float = 8.12,
) -> np.ndarray:
    d = np.asarray(d_kpc, dtype=float)
    lr = np.deg2rad(np.asarray(l_deg, dtype=float))
    br = np.deg2rad(np.asarray(b_deg, dtype=float))
    cb = np.cos(br)
    r2 = np.asarray(r_sun_kpc, dtype=float) ** 2 + (d * cb) ** 2 - 2.0 * np.asarray(r_sun_kpc, dtype=float) * d * cb * np.cos(lr)
    return np.sqrt(np.maximum(r2, 0.0))


def rescale_sos_metallicity(feh_sos: np.ndarray | float, slope: float = 1.367, intercept: float = 0.025) -> np.ndarray:
    return slope * np.asarray(feh_sos, dtype=float) + intercept


def solve_deterministic_distance(
    p_f_days: float,
    g_mag: float,
    bp_mag: float,
    rp_mag: float,
    l_deg: float,
    b_deg: float,
    cal: dict[str, Any],
    feh_sos: float | None = None,
    truncate_negative_excess: bool = False,
) -> dict[str, float | str | bool]:
    """Deterministic single-star Appendix A PWZ distance calculation."""
    pc = cal["period_color"]
    pwz = cal["pwz_table_a1"]
    sos = cal["metallicity_sos"]
    grad = cal["metallicity_gradient"]

    log10_pf = math.log10(p_f_days)
    w_g, c_obs, c0, excess = dynamic_wesenheit(
        g_mag, bp_mag, rp_mag, log10_pf,
        q0=pwz["q0"], q1=pwz["q1"], a0=pc["a0"], a1=pc["a1"],
    )
    if truncate_negative_excess and float(excess) < 0.0:
        excess = 0.0
        q = pwz["q0"]
        w_g = g_mag - q * c_obs

    has_sos = feh_sos is not None and np.isfinite(feh_sos)
    if has_sos:
        feh = float(rescale_sos_metallicity(feh_sos, sos["slope"], sos["intercept"]))
        w_abs = float(absolute_wesenheit(log10_pf, feh, pwz["alpha"], pwz["beta"], pwz["gamma"]))
        d_kpc = float(distance_from_modulus(float(w_g) - w_abs))
        r_gc = float(galactocentric_radius_kpc(d_kpc, l_deg, b_deg, grad["solar_radius_kpc"]))
        feh_flag = "sos"
        conv_err = 0.0
        converged = True
    else:
        feh = 0.0  # strictly initialized at [Fe/H] = 0 (NOT from Skowron!)
        d_prev = float("nan")
        d_kpc = float("nan")
        r_gc = float("nan")
        for _ in range(int(grad["n_iterations"])):
            w_abs = float(absolute_wesenheit(log10_pf, feh, pwz["alpha"], pwz["beta"], pwz["gamma"]))
            d_kpc = float(distance_from_modulus(float(w_g) - w_abs))
            r_gc = float(galactocentric_radius_kpc(d_kpc, l_deg, b_deg, grad["solar_radius_kpc"]))
            feh = float(grad["slope_dex_per_kpc"] * r_gc + grad["intercept_dex"])
            conv_err = abs(d_kpc - d_prev) if np.isfinite(d_prev) else float("inf")
            d_prev = d_kpc
        feh_flag = "grad"
        converged = bool(np.isfinite(d_kpc) and conv_err < 1e-4)

    return {
        "w_g_mag": float(w_g),
        "c_obs_mag": float(c_obs),
        "c0_mag": float(c0),
        "color_excess_mag": float(excess),
        "feh_cal_dex": float(feh),
        "feh_flag": feh_flag,
        "w_abs_mag": float(w_abs),
        "mu_mag": float(w_g) - float(w_abs),
        "d_kpc": float(d_kpc),
        "r_gc_kpc": float(r_gc),
        "grad_conv_err_kpc": float(conv_err),
        "converged": converged,
    }


def _asymmetric_normal(rng: np.random.Generator, mu: float, err_low: float, err_up: float, n: int) -> np.ndarray:
    """Split-normal draw matching Table A.1 upper/lower posterior errors."""
    if err_low == err_up:
        return rng.normal(mu, err_up, size=n)
    z = rng.normal(0.0, 1.0, size=n)
    return np.where(z >= 0.0, mu + z * err_up, mu + z * err_low)


def compute_star_mc_distance(
    p_f_days: float,
    e_p_f_days: float,
    g_mag: float,
    e_g_mag: float,
    bp_mag: float,
    e_bp_mag: float,
    rp_mag: float,
    e_rp_mag: float,
    l_deg: float,
    b_deg: float,
    cal: dict[str, Any],
    feh_sos: float | None = None,
    e_feh_sos: float | None = None,
    n_draws: int = 1000,
    seed: int = PWZ_SEED,
    sos_error_mode: str = "combined",
    truncate_negative_excess: bool = False,
) -> dict[str, Any]:
    """Full Appendix A Monte Carlo distance & uncertainty propagation for one Cepheid.

    sos_error_mode:
      - 'combined': propagate sqrt((slope * e_feh_sos)^2 + 0.29^2)
      - 'cal_scatter_only': use published 0.29 dex scatter directly as effective uncertainty
    """
    rng = np.random.default_rng(seed)
    pc = cal["period_color"]
    pwz = cal["pwz_table_a1"]
    sos = cal["metallicity_sos"]
    grad = cal["metallicity_gradient"]
    qf = cal["quality_flags"]

    # Draw observables coherently (same BP/RP used for C and E)
    pf_s = rng.normal(p_f_days, max(e_p_f_days, 0.0), size=n_draws) if e_p_f_days > 0 else np.full(n_draws, p_f_days)
    valid_p = pf_s > 0
    g_s = rng.normal(g_mag, max(e_g_mag, 0.0), size=n_draws) if e_g_mag > 0 else np.full(n_draws, g_mag)
    bp_s = rng.normal(bp_mag, max(e_bp_mag, 0.0), size=n_draws) if e_bp_mag > 0 else np.full(n_draws, bp_mag)
    rp_s = rng.normal(rp_mag, max(e_rp_mag, 0.0), size=n_draws) if e_rp_mag > 0 else np.full(n_draws, rp_mag)
    c_scat = rng.normal(0.0, pc["intrinsic_scatter_mag"], size=n_draws)

    # PWZ parameter posterior draws + intrinsic scatter
    q0_s = _asymmetric_normal(rng, pwz["q0"], pwz["q0_err_low"], pwz["q0_err_up"], n_draws)
    q1_s = _asymmetric_normal(rng, pwz["q1"], pwz["q1_err_low"], pwz["q1_err_up"], n_draws)
    a_s = _asymmetric_normal(rng, pwz["alpha"], pwz["alpha_err_low"], pwz["alpha_err_up"], n_draws)
    b_s = _asymmetric_normal(rng, pwz["beta"], pwz["beta_err_low"], pwz["beta_err_up"], n_draws)
    g_pwz_s = _asymmetric_normal(rng, pwz["gamma"], pwz["gamma_err_low"], pwz["gamma_err_up"], n_draws)
    w_scat = rng.normal(0.0, pwz["sigma_int"], size=n_draws)
    r_sun_s = rng.normal(grad["solar_radius_kpc"], grad["solar_radius_err_kpc"], size=n_draws)

    log10_pf = np.log10(np.where(valid_p, pf_s, p_f_days))
    c_obs = bp_s - rp_s
    c0 = intrinsic_color(log10_pf, pc["a0"], pc["a1"]) + c_scat
    excess = c_obs - c0
    if truncate_negative_excess:
        excess = np.maximum(excess, 0.0)
    q_s = q0_s + q1_s * excess
    w_g = g_s - q_s * c_obs

    has_sos = feh_sos is not None and np.isfinite(feh_sos)
    if has_sos:
        if sos_error_mode == "combined" and e_feh_sos is not None and np.isfinite(e_feh_sos) and e_feh_sos > 0:
            feh_obs_s = rng.normal(feh_sos, e_feh_sos, size=n_draws)
            feh_s = rescale_sos_metallicity(feh_obs_s, sos["slope"], sos["intercept"]) + rng.normal(0.0, sos["calibration_scatter_dex"], size=n_draws)
        else:
            feh_mu = float(rescale_sos_metallicity(feh_sos, sos["slope"], sos["intercept"]))
            feh_s = rng.normal(feh_mu, sos["calibration_scatter_dex"], size=n_draws)
        w_abs = absolute_wesenheit(log10_pf, feh_s, a_s, b_s, g_pwz_s) + w_scat
        d_s = distance_from_modulus(w_g - w_abs)
        r_gc_s = galactocentric_radius_kpc(d_s, l_deg, b_deg, r_sun_s)
        conv_ok = valid_p & np.isfinite(d_s) & (d_s > 0)
        feh_flag = "sos"
    else:
        # Draw intrinsic gradient offset ONCE and hold fixed across all 15 iterations
        feh_offset = rng.normal(0.0, grad["intrinsic_scatter_dex"], size=n_draws)
        feh_s = np.zeros(n_draws, dtype=float)
        d_prev = np.full(n_draws, np.nan)
        d_s = np.full(n_draws, np.nan)
        r_gc_s = np.full(n_draws, np.nan)
        conv_delta = np.full(n_draws, np.inf)
        for _ in range(int(grad["n_iterations"])):
            w_abs = absolute_wesenheit(log10_pf, feh_s, a_s, b_s, g_pwz_s) + w_scat
            d_s = distance_from_modulus(w_g - w_abs)
            r_gc_s = galactocentric_radius_kpc(d_s, l_deg, b_deg, r_sun_s)
            feh_s = grad["slope_dex_per_kpc"] * r_gc_s + grad["intercept_dex"] + feh_offset
            conv_delta = np.abs(d_s - d_prev)
            d_prev = d_s.copy()
        conv_ok = valid_p & np.isfinite(d_s) & (d_s > 0) & (d_s < 200.0) & np.isfinite(conv_delta) & (conv_delta < 1e-2)
        feh_flag = "grad"

    det = solve_deterministic_distance(
        p_f_days, g_mag, bp_mag, rp_mag, l_deg, b_deg, cal,
        feh_sos=feh_sos, truncate_negative_excess=truncate_negative_excess,
    )
    dv = d_s[conv_ok]
    rv = r_gc_s[conv_ok]
    fv = feh_s[conv_ok]
    if len(dv) == 0:
        return {"ok": False, "feh_flag": feh_flag, "conv_frac": 0.0, **det}

    d_med = float(np.median(dv))
    d_p16 = float(np.percentile(dv, 16.0))
    d_p84 = float(np.percentile(dv, 84.0))
    err_lo = d_med - d_p16
    err_hi = d_p84 - d_med
    return {
        "ok": True,
        "distance_origin": "author_recalculation_gaia_dr4",
        "feh_flag": feh_flag,
        "d_det_kpc": float(det["d_kpc"]),
        "d_dr4_kpc": d_med,
        "d_p16_kpc": d_p16,
        "d_p84_kpc": d_p84,
        "d_err_low_kpc": err_lo,
        "d_err_up_kpc": err_hi,
        "d_err_sym_kpc": 0.5 * (err_lo + err_hi),
        "frac_d_err": (0.5 * (err_lo + err_hi)) / d_med if d_med > 0 else float("nan"),
        "r_gc_med_kpc": float(np.median(rv)),
        "feh_med_dex": float(np.median(fv)),
        "feh_err_dex": float(0.5 * (np.percentile(fv, 84.0) - np.percentile(fv, 16.0))),
        "c_obs_mag": float(det["c_obs_mag"]),
        "c0_mag": float(det["c0_mag"]),
        "color_excess_mag": float(det["color_excess_mag"]),
        "w_g_mag": float(det["w_g_mag"]),
        "w_abs_mag": float(det["w_abs_mag"]),
        "conv_frac": float(np.mean(conv_ok)),
        "grad_conv_err_kpc": float(det["grad_conv_err_kpc"]),
        "flag_neg_excess": bool(det["color_excess_mag"] < 0.0),
        "flag_warn_excess": bool(det["color_excess_mag"] > qf["color_excess_warn_mag"]),
        "flag_high_excess": bool(det["color_excess_mag"] > qf["color_excess_high_mag"]),
        "flag_faint_bp": bool(bp_mag > qf["g_bp_max_mag"]),
        "flag_feh_out_of_range": bool(np.median(fv) < qf["feh_min_dex"] or np.median(fv) > qf["feh_max_dex"]),
        "flag_rgc_gt_30": bool(np.median(rv) > qf["r_gc_max_kpc"]),
        "flag_non_converged": bool(not det["converged"]),
    }


def compute_catalog_dr4_distances(
    df_matched: pd.DataFrame,
    cal: dict[str, Any],
    n_draws: int = 1000,
    seed: int = PWZ_SEED,
    sos_error_mode: str = "combined",
) -> pd.DataFrame:
    """Run MC distance reconstruction for every matched Cepheid row."""
    rows: list[dict[str, Any]] = []
    for idx, r in df_matched.iterrows():
        pf, epf, p_orig = select_fundamental_period_row(
            r, cal["fundamentalization"]["c0"], cal["fundamentalization"]["c1"]
        )
        g_mag = pd.to_numeric(r.get("int_average_g"), errors="coerce")
        eg = pd.to_numeric(r.get("int_average_g_error"), errors="coerce")
        bp = pd.to_numeric(r.get("int_average_bp"), errors="coerce")
        ebp = pd.to_numeric(r.get("int_average_bp_error"), errors="coerce")
        rp = pd.to_numeric(r.get("int_average_rp"), errors="coerce")
        erp = pd.to_numeric(r.get("int_average_rp_error"), errors="coerce")
        feh_sos = pd.to_numeric(r.get("metallicity"), errors="coerce")
        efeh = pd.to_numeric(r.get("metallicity_error"), errors="coerce")
        l_deg = pd.to_numeric(r.get("l"), errors="coerce")
        b_deg = pd.to_numeric(r.get("b"), errors="coerce")
        if not np.isfinite(l_deg):
            l_deg = pd.to_numeric(r.get("GLON"), errors="coerce")
        if not np.isfinite(b_deg):
            b_deg = pd.to_numeric(r.get("GLAT"), errors="coerce")

        missing_phot_err = not (np.isfinite(eg) and np.isfinite(ebp) and np.isfinite(erp))
        base = {
            "dr4_source_id": str(r.get("dr4_source_id", "")),
            "dr3_source_id": str(r.get("GaiaDR3", r.get("dr3_source_id", ""))),
            "p_f_dr4_days": pf,
            "e_p_f_dr4_days": epf,
            "period_origin": p_orig,
            "missing_phot_err": bool(missing_phot_err),
        }
        if not (np.isfinite(pf) and pf > 0 and np.isfinite(g_mag) and np.isfinite(bp) and np.isfinite(rp)):
            rows.append({**base, "ok": False, "distance_origin": "excluded_missing_period_or_photometry"})
            continue

        mc = compute_star_mc_distance(
            p_f_days=float(pf),
            e_p_f_days=float(epf) if np.isfinite(epf) else 0.0,
            g_mag=float(g_mag),
            e_g_mag=float(eg) if np.isfinite(eg) else 0.0,
            bp_mag=float(bp),
            e_bp_mag=float(ebp) if np.isfinite(ebp) else 0.0,
            rp_mag=float(rp),
            e_rp_mag=float(erp) if np.isfinite(erp) else 0.0,
            l_deg=float(l_deg),
            b_deg=float(b_deg),
            cal=cal,
            feh_sos=float(feh_sos) if np.isfinite(feh_sos) else None,
            e_feh_sos=float(efeh) if np.isfinite(efeh) else None,
            n_draws=n_draws,
            seed=seed + int(idx),
            sos_error_mode=sos_error_mode,
        )
        rows.append({**base, **mc})
    return pd.DataFrame(rows)

