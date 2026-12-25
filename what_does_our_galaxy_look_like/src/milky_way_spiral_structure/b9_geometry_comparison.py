"""Experiment B9: Quantitative geometrical comparison across ORIGINAL_NATIVE, SPIRALMAP, and GAIA_FIG22.

Implements Sections 8 & 9:
  - Radial differences Delta r(theta) = r_Fig22(theta) - r_original(theta) on common unwrapped azimuths
  - Bidirectional nearest-curve distances in the Galactic plane (interior vs. full extent)
  - Smoothed local pitch-angle comparison psi(theta) and constant-pitch log-spiral linearity test
  - Domain & extrapolation comparison table (published fit vs. weakly constrained vs. SpiralMap vs. Fig. 22)
  - Evidence-backed discrepancy classification using Section 9 taxonomy codes
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .b9_independent_models import IndependentArmSegment


def _unwrap_to_fig22_branch(theta_deg: np.ndarray, ref_center_deg: float = 360.0) -> np.ndarray:
    """Unwrap an azimuth array (in degrees) smoothly and shift near ref_center_deg."""
    rad = np.unwrap(np.deg2rad(theta_deg))
    deg = np.rad2deg(rad)
    mid = float(np.median(deg))
    shift = round((ref_center_deg - mid) / 360.0) * 360.0
    return deg + shift


def _bidirectional_curve_distances(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
) -> dict[str, float]:
    """Compute bidirectional nearest-point distances between two polylines in kpc."""
    if len(x1) == 0 or len(x2) == 0:
        return {"d_1to2_med_kpc": np.nan, "d_2to1_med_kpc": np.nan, "d_sym_med_kpc": np.nan, "d_1to2_p95_kpc": np.nan, "d_2to1_p95_kpc": np.nan}
    t1 = cKDTree(np.column_stack([x1, y1]))
    t2 = cKDTree(np.column_stack([x2, y2]))
    d12, _ = t2.query(np.column_stack([x1, y1]), k=1)
    d21, _ = t1.query(np.column_stack([x2, y2]), k=1)
    return {
        "d_1to2_med_kpc": float(np.median(d12)),
        "d_2to1_med_kpc": float(np.median(d21)),
        "d_sym_med_kpc": 0.5 * (float(np.median(d12)) + float(np.median(d21))),
        "d_1to2_p95_kpc": float(np.percentile(d12, 95.0)),
        "d_2to1_p95_kpc": float(np.percentile(d21, 95.0)),
    }


def _match_radial_on_common_theta(
    th_orig_deg: np.ndarray,
    r_orig_kpc: np.ndarray,
    th_f22_unw_deg: np.ndarray,
    r_f22_kpc: np.ndarray,
) -> dict[str, Any]:
    """Evaluate Delta r(theta) = r_Fig22(theta) - r_orig(theta) preserving branch identity (360-deg alignment)."""
    if len(th_orig_deg) < 3 or len(th_f22_unw_deg) < 3:
        return {"n_overlap": 0, "span_deg": 0.0}

    # Unwrap original azimuth and test candidate 360-deg shifts to maximize overlap with Fig. 22 branch
    o_unw_base = np.rad2deg(np.unwrap(np.deg2rad(th_orig_deg)))
    # Ensure strictly increasing order for interpolation
    if o_unw_base[-1] < o_unw_base[0]:
        o_unw_base = o_unw_base[::-1]
        r_orig_use = r_orig_kpc[::-1]
    else:
        r_orig_use = r_orig_kpc

    best_shift = 0.0
    best_overlap = -1.0
    f_min, f_max = float(th_f22_unw_deg.min()), float(th_f22_unw_deg.max())
    for k in (-2, -1, 0, 1, 2):
        sh = k * 360.0
        lo = max(f_min, float(o_unw_base.min() + sh))
        hi = min(f_max, float(o_unw_base.max() + sh))
        ov = hi - lo
        if ov > best_overlap:
            best_overlap = ov
            best_shift = sh

    if best_overlap <= 2.0:
        return {"n_overlap": 0, "span_deg": 0.0}

    o_unw = o_unw_base + best_shift
    # Sort monotonically in case of tiny numerical jitter
    order = np.argsort(o_unw)
    o_unw, r_orig_sorted = o_unw[order], r_orig_use[order]
    lo = max(f_min, float(o_unw[0]))
    hi = min(f_max, float(o_unw[-1]))
    in_ov = (th_f22_unw_deg >= lo) & (th_f22_unw_deg <= hi)
    if int(in_ov.sum()) < 3:
        return {"n_overlap": 0, "span_deg": 0.0}

    th_eval = th_f22_unw_deg[in_ov]
    r_f22_eval = r_f22_kpc[in_ov]
    r_o_interp = np.interp(th_eval, o_unw, r_orig_sorted)
    dr = r_f22_eval - r_o_interp
    adr = np.abs(dr)
    return {
        "n_overlap": int(len(dr)),
        "theta_lo_deg": float(lo),
        "theta_hi_deg": float(hi),
        "span_deg": float(hi - lo),
        "theta_eval": th_eval,
        "dr_kpc": dr,
        "med_signed_dr_kpc": float(np.median(dr)),
        "med_abs_dr_kpc": float(np.median(adr)),
        "rms_dr_kpc": float(np.sqrt(np.mean(dr**2))),
        "p95_abs_dr_kpc": float(np.percentile(adr, 95.0)),
        "max_abs_dr_kpc": float(np.max(adr)),
    }


def run_b9_geometry_comparison(
    ind_models: dict[str, list[IndependentArmSegment]],
    sm_models: dict[str, list[IndependentArmSegment]],
    fig22_dig: dict[str, Any],
    b6_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare ORIGINAL_NATIVE, SPIRALMAP, and GAIA_FIG22 geometries for all five Gaia Fig. 22 models."""
    fig22_segs = fig22_dig["segments_by_model"]
    unc_df = fig22_dig["uncertainties_df"]

    geom_rows: list[dict[str, Any]] = []
    pitch_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []
    profiles: dict[tuple[str, str], dict[str, Any]] = {}  # for Fig B9.2 plotting

    # Cepheid positions in Figure 22 polar coordinates (for domain coverage counts)
    xd = b6_df["x_dr4_kpc"].to_numpy(dtype=float)
    yd = b6_df["y_dr4_kpc"].to_numpy(dtype=float)
    r_ceph = np.hypot(xd, yd)
    th_ceph_mod = np.rad2deg(np.arctan2(-xd, yd)) % 360.0
    th_ceph_unw = np.where(th_ceph_mod < 180.0, th_ceph_mod + 360.0, th_ceph_mod)

    for model_id in ("L06", "HH14_HII", "HH14_MULTI", "S24", "D25"):
        orig_segs = ind_models[model_id]
        f22_segs = fig22_segs[model_id]
        sm_segs = sm_models.get(model_id, [])

        # Group ORIGINAL_NATIVE segments by canonical arm (handles S24 split sub-segments cleanly)
        orig_by_canon: dict[str, list[IndependentArmSegment]] = {}
        for s in orig_segs:
            orig_by_canon.setdefault(s.arm_id_canonical, []).append(s)
        sm_by_canon: dict[str, list[IndependentArmSegment]] = {}
        for s in sm_segs:
            sm_by_canon.setdefault(s.arm_id_canonical, []).append(s)

        # Pair arms: for L06 (Arm 1..4 vs Sag-Car/Local/Perseus), find nearest original arm to each Fig. 22 arm
        pairs: list[tuple[str, list[IndependentArmSegment], IndependentArmSegment | None]] = []
        if model_id == "L06":
            used_orig: set[str] = set()
            for fs in f22_segs:
                best_o = None
                best_d = 1e9
                for cname, olist in orig_by_canon.items():
                    ox = np.concatenate([o.x_art_native_kpc for o in olist])
                    oy = np.concatenate([o.y_art_native_kpc for o in olist])
                    d = _bidirectional_curve_distances(ox, oy, fs.x_art_native_kpc, fs.y_art_native_kpc)["d_sym_med_kpc"]
                    if d < best_d:
                        best_d = d
                        best_o = cname
                used_orig.add(best_o)
                pairs.append((f"{fs.arm_id_native} (nearest: {best_o})", orig_by_canon[best_o], fs))
            for cname, olist in orig_by_canon.items():
                if cname not in used_orig:
                    pairs.append((f"{cname} (absent in Fig. 22)", olist, None))
        else:
            seen_c: set[str] = set()
            for fs in f22_segs:
                cn = fs.arm_id_canonical
                seen_c.add(cn)
                pairs.append((cn, orig_by_canon.get(cn, []), fs))
            for cn, olist in orig_by_canon.items():
                if cn not in seen_c:
                    pairs.append((cn, olist, None))

        for label, olist, fs in pairs:
            ox_nat = np.concatenate([o.x_art_native_kpc for o in olist]) if olist else np.array([])
            oy_nat = np.concatenate([o.y_art_native_kpc for o in olist]) if olist else np.array([])
            ox_h = np.concatenate([o.x_art_harm_kpc for o in olist]) if olist else np.array([])
            oy_h = np.concatenate([o.y_art_harm_kpc for o in olist]) if olist else np.array([])
            or_nat = np.concatenate([o.r_native_kpc for o in olist]) if olist else np.array([])
            opsi = np.concatenate([o.pitch_analytic_deg for o in olist]) if olist else np.array([])

            # SpiralMap counterpart (if available)
            canon_lookup = olist[0].arm_id_canonical if olist else (fs.arm_id_canonical if fs else "")
            sml = sm_by_canon.get(canon_lookup, [])
            sm_x = np.concatenate([s.x_art_harm_kpc for s in sml]) if sml else np.array([])
            sm_y = np.concatenate([s.y_art_harm_kpc for s in sml]) if sml else np.array([])
            sm_dist = _bidirectional_curve_distances(ox_h, oy_h, sm_x, sm_y)["d_sym_med_kpc"] if (len(ox_h) and len(sm_x)) else np.nan

            if fs is None:
                geom_rows.append({
                    "model_id": model_id, "arm_label": label, "fig22_present": False,
                    "overlap_span_deg": 0.0, "med_signed_dr_kpc": np.nan, "med_abs_dr_kpc": np.nan,
                    "rms_dr_kpc": np.nan, "p95_abs_dr_kpc": np.nan, "max_abs_dr_kpc": np.nan,
                    "orig_to_fig22_med_kpc": np.nan, "fig22_to_orig_med_kpc": np.nan,
                    "orig_to_spiralmap_med_kpc": round(sm_dist, 4) if np.isfinite(sm_dist) else np.nan,
                    "notes": "Published arm absent from Gaia Figure 22.",
                })
                domain_rows.append({
                    "model_id": model_id, "arm_label": label,
                    "orig_r_min_kpc": round(float(or_nat.min()), 2) if len(or_nat) else np.nan,
                    "orig_r_max_kpc": round(float(or_nat.max()), 2) if len(or_nat) else np.nan,
                    "spiralmap_present": bool(len(sml) > 0),
                    "fig22_present": False,
                    "fig22_theta_min_unw": np.nan, "fig22_theta_max_unw": np.nan,
                    "fig22_r_min_kpc": np.nan, "fig22_r_max_kpc": np.nan,
                    "n_b6_cepheids_in_fig22_theta": 0,
                })
                continue

            # Compute radial differences across sub-segments of olist (preserving gaps for S24!)
            all_th_ev, all_dr = [], []
            for oseg in olist:
                res = _match_radial_on_common_theta(oseg.theta_fig22_deg, oseg.r_native_kpc, fs.theta_fig22_deg, fs.r_native_kpc)
                if res["n_overlap"] >= 3:
                    all_th_ev.append(res["theta_eval"])
                    all_dr.append(res["dr_kpc"])

            if all_dr:
                th_cat = np.concatenate(all_th_ev)
                dr_cat = np.concatenate(all_dr)
                adr = np.abs(dr_cat)
                span = float(len(dr_cat))  # 1-deg bins
                med_s = float(np.median(dr_cat))
                med_a = float(np.median(adr))
                rms = float(np.sqrt(np.mean(dr_cat**2)))
                p95 = float(np.percentile(adr, 95.0))
                mx = float(np.max(adr))
                profiles[(model_id, label)] = {
                    "theta_eval": th_cat, "dr_kpc": dr_cat,
                    "theta_f22": fs.theta_fig22_deg, "psi_f22": fs.pitch_analytic_deg,
                    "orig_segs": olist, "f22_seg": fs,
                }
            else:
                span, med_s, med_a, rms, p95, mx = 0.0, np.nan, np.nan, np.nan, np.nan, np.nan

            # Plane bidirectional distances (both native & harmonized — compare in harmonized frame!)
            bd = _bidirectional_curve_distances(ox_h, oy_h, fs.x_art_harm_kpc, fs.y_art_harm_kpc)
            geom_rows.append({
                "model_id": model_id, "arm_label": label, "fig22_present": True,
                "overlap_span_deg": round(span, 1),
                "med_signed_dr_kpc": round(med_s, 4) if np.isfinite(med_s) else np.nan,
                "med_abs_dr_kpc": round(med_a, 4) if np.isfinite(med_a) else np.nan,
                "rms_dr_kpc": round(rms, 4) if np.isfinite(rms) else np.nan,
                "p95_abs_dr_kpc": round(p95, 4) if np.isfinite(p95) else np.nan,
                "max_abs_dr_kpc": round(mx, 4) if np.isfinite(mx) else np.nan,
                "orig_to_fig22_med_kpc": round(bd["d_1to2_med_kpc"], 4),
                "fig22_to_orig_med_kpc": round(bd["d_2to1_med_kpc"], 4),
                "orig_to_spiralmap_med_kpc": round(sm_dist, 4) if np.isfinite(sm_dist) else np.nan,
                "notes": f"Fig. 22 log-spiral fit vs. {olist[0].source_table if olist else 'none'}",
            })

            # Pitch-angle summary row
            u_row = unc_df[(unc_df["model_id"] == model_id) & (unc_df["arm_fig22"] == fs.arm_id_native)].iloc[0]
            psi_f22 = fs.pitch_analytic_deg[10:-10] if len(fs.pitch_analytic_deg) > 25 else fs.pitch_analytic_deg
            pitch_rows.append({
                "model_id": model_id,
                "arm_label": label,
                "orig_pitch_min_deg": round(float(opsi.min()), 2) if len(opsi) else np.nan,
                "orig_pitch_med_deg": round(float(np.median(opsi)), 2) if len(opsi) else np.nan,
                "orig_pitch_max_deg": round(float(opsi.max()), 2) if len(opsi) else np.nan,
                "orig_is_constant_pitch": bool(len(opsi) and (opsi.max() - opsi.min() < 0.05)),
                "fig22_local_pitch_p10_deg": round(float(np.percentile(psi_f22, 10.0)), 2),
                "fig22_local_pitch_med_deg": round(float(np.median(psi_f22)), 2),
                "fig22_local_pitch_p90_deg": round(float(np.percentile(psi_f22, 90.0)), 2),
                "fig22_const_log_pitch_deg": float(u_row["const_log_pitch_fit_deg"]),
                "fig22_const_log_r_at_0_kpc": float(u_row["const_log_r_at_theta0_kpc"]),
                "fig22_const_log_r2": float(u_row["const_log_r2"]),
                "fig22_const_log_rms_kpc": float(u_row["const_log_rms_kpc"]),
                "fig22_consistent_with_const_pitch": bool(u_row["const_log_rms_kpc"] < 0.08),
            })

            n_c_in = int(np.sum((th_ceph_unw >= fs.theta_fig22_deg.min()) & (th_ceph_unw <= fs.theta_fig22_deg.max()) & (r_ceph <= 20.0)))
            domain_rows.append({
                "model_id": model_id, "arm_label": label,
                "orig_r_min_kpc": round(float(or_nat.min()), 2) if len(or_nat) else np.nan,
                "orig_r_max_kpc": round(float(or_nat.max()), 2) if len(or_nat) else np.nan,
                "spiralmap_present": bool(len(sml) > 0),
                "fig22_present": True,
                "fig22_theta_min_unw": round(float(fs.theta_fig22_deg.min()), 1),
                "fig22_theta_max_unw": round(float(fs.theta_fig22_deg.max()), 1),
                "fig22_r_min_kpc": round(float(fs.r_native_kpc.min()), 2),
                "fig22_r_max_kpc": round(float(fs.r_native_kpc.max()), 2),
                "n_b6_cepheids_in_fig22_theta": n_c_in,
            })

    # Evidence-backed discrepancy classifications (Section 9 taxonomy)
    class_rows = [
        {
            "model_id": "L06",
            "discrepancy_summary": "Fig. 22 plots 3 named arms (Sag-Car, Local, Perseus) extrapolated inward to r~2–3.6 kpc from theta=180 deg with psi=22.0/24.5/21.0 deg instead of Table 1's 4 outer-disk arms (R>=8.6 kpc, psi=24/24/25/21 deg).",
            "primary_codes": "ARM_IDENTIFICATION; EXTRAPOLATION; PARAMETERIZATION",
            "secondary_codes": "SOLAR_DISTANCE",
            "evidence": "Table 1 of Levine et al. (2006) defines 4 unnamed outer-disk arms (R_0=8.5 kpc); SpiralMap implements 4 arms starting at R=R_sun (8.277 kpc default, proportionally scaled); Gaia Fig. 22 digitizes cleanly as 3 log-spirals (RMS 0.026–0.048 kpc) matching Sec. 4.3.1's stated r(theta)=r_0 exp((theta-phi_0) tan psi) parameterization.",
        },
        {
            "model_id": "HH14_HII",
            "discrepancy_summary": "Fig. 22 plots 6 concentric constant-pitch logarithmic spirals (psi=11.2–14.3 deg, R^2>=0.9989, RMS<=0.041 kpc) over a uniform 360-deg sweep starting at theta=180 deg, omitting the polynomial-logarithmic curvature and Table 4 Local Arm.",
            "primary_codes": "PARAMETERIZATION; EXTRAPOLATION",
            "secondary_codes": "MODEL_VARIANT; SOLAR_DISTANCE",
            "evidence": "Hou & Han (2014) Table 4 & pinned SpiralMap spiral_houhan_HII both use cubic/quadratic polynomial-logarithmic spirals with azimuth-varying pitch angles; Gaia Sec. 4.3.1 explicitly states using r(theta)=r_0 exp((theta-phi_0) tan psi). Also note: SpiralMap omits Table 4's Local Arm (R_i=8.10, theta_i=52.2, psi=2.36) for HH14_HII.",
        },
        {
            "model_id": "HH14_MULTI",
            "discrepancy_summary": "Fig. 22 plots 6 concentric constant-pitch logarithmic spirals (psi=10.2–13.2 deg, R^2>=0.9986, RMS<=0.039 kpc) from theta=180 deg, omitting the polynomial-logarithmic curvature and the Table 4 / SpiralMap Local Arm.",
            "primary_codes": "PARAMETERIZATION; EXTRAPOLATION",
            "secondary_codes": "SOLAR_DISTANCE",
            "evidence": "Hou & Han (2014) Table 4 & pinned SpiralMap spiral_houhan both use variable-pitch polynomial-logarithmic spirals plus a separate Local Arm; digitized Fig. 22 curves fit constant-pitch log spirals with exact round parameters (r0=4.2/5.3/6.8/9.6/12.0/15.0 kpc, psi=10.2/11.1/11.8/12.2/12.7/13.2 deg).",
        },
        {
            "model_id": "S24",
            "discrepancy_summary": "Fig. 22 plots 3 continuous constant-pitch logarithmic spirals (Perseus 11.5 deg/10.2 kpc, Outer 12.0 deg/13.0 kpc, OSC 12.5 deg/15.8 kpc; RMS<=0.028 kpc) across all 4 quadrants, removing the Outer-arm kink (3.5->10.9 deg) and anticenter gaps.",
            "primary_codes": "PARAMETERIZATION; EXTRAPOLATION",
            "secondary_codes": "MODEL_VARIANT",
            "evidence": "Sun et al. (2024) is absent from pinned SpiralMap (3f0c3aa). Original Table 1 (all 4 variants M1a–M2b) has a sharp kink in Outer (3.2–3.6 deg to 10.9–11.1 deg), Perseus pitch 8.8–9.8 deg, and northern-sky observational gaps around the anticenter; Fig. 22 shows smooth constant-pitch curves across 360 deg.",
        },
        {
            "model_id": "D25",
            "discrepancy_summary": "Fig. 22 reproduces Table 2 pitch angles and r(0) for Perseus (21.52 deg / 11.82 kpc), Local (15.76 deg / 9.50 kpc), and Sag-Car (14.70 deg / 7.39 kpc) to <=0.01 kpc, but extrapolates all 4 arms over 360 deg and offsets Scutum outward by +0.50 kpc (r(0)=5.26 vs. exp(1.56)=4.76 kpc).",
            "primary_codes": "EXTRAPOLATION; PARAMETER_ROUNDING",
            "secondary_codes": "SOLAR_DISTANCE; UNRESOLVED",
            "evidence": "Three outer arms match Drimmel (2025) Table 2 to <0.01 kpc within [-90, 0] deg (SpiralMap pickle differs by <=0.04 kpc from Table 2 rounding). The +0.50 kpc Scutum offset (5.26 vs. 4.76 kpc, consistent with ln R0=1.66 vs. 1.56) is flagged UNRESOLVED pending Gaia plotting code.",
        },
    ]

    return {
        "geometry_comparison": pd.DataFrame(geom_rows),
        "pitch_angle_comparison": pd.DataFrame(pitch_rows),
        "model_domain_comparison": pd.DataFrame(domain_rows),
        "discrepancy_classification": pd.DataFrame(class_rows),
        "profiles": profiles,
    }

