"""Task P3-8: Two-dimensional Zermelo navigation in localized circulation fields and Figure P3-7."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from experiments._phase2_plot_style import (
    AMBER_ACCENT,
    BLUE_MAIN,
    GREEN_ACCENT,
    NAVY,
    ORANGE_MAIN,
    PURPLE_MAIN,
    RED_ACCENT,
    SLATE,
    TEAL_MAIN,
    PanelSpec,
    add_shared_bottom_legend,
    create_four_panel_card_figure,
    style_data_axes,
)
from river_crossing.adcp.data_models import save_parquet, write_netcdf_dataset
from river_crossing.diagnostics.kinematics import evaluate_trajectory_kinematics
from river_crossing.flows.streamfunctions import (
    EmpiricalBackgroundVortexFlow,
    MultiVortexFlow,
    SingleVortexFlow,
    StreamfunctionFlow,
    VortexSpec,
)
from river_crossing.phase3.config import ExecutionMode, Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.phase3.provenance import write_phase3_execution_metadata
from river_crossing.phase3.schemas import build_trajectory_dataframe
from river_crossing.results import NavigationResult
from river_crossing.solvers.zermelo import solve_zermelo_cross_river


def analyze_flow_topology(
    flow_id: str,
    flow: StreamfunctionFlow,
    *,
    x_min: float = -1.5,
    x_max: float = 1.5,
    nx: int = 121,
    ny: int = 81,
) -> dict[str, Any]:
    """Quantify dimensionless vorticity, flow reversal, stagnation points, and streamline topology (Section 11.6)."""
    xg = np.linspace(x_min, x_max, nx, dtype=np.float64)
    yg = np.linspace(0.0, 1.0, ny, dtype=np.float64)
    XX, YY = np.meshgrid(xg, yg, indexing="xy")

    wx, wy = flow.velocity_grid(XX, YY)
    speed = np.hypot(wx, wy)
    omega_f = flow.vorticity_grid(XX, YY)

    psi_grid = flow.streamfunction_grid(XX, YY)

    min_wx = float(np.min(wx))
    max_wx = float(np.max(wx))
    max_abs_wy = float(np.max(np.abs(wy)))
    max_speed = float(np.max(speed))
    max_abs_vort = float(np.max(np.abs(omega_f)))
    has_reversal = bool(min_wx < -1e-6)

    # Search for interior stagnation points (0 < Y < 1 where ||w|| == 0)
    int_speed = speed[1:-1, :]
    has_stagnation = False
    min_int_speed = float(np.min(int_speed))
    if min_int_speed < 0.08:
        flat_idx = int(np.argmin(int_speed))
        iy, ix = divmod(flat_idx, nx)
        x0 = float(XX[iy + 1, ix])
        y0 = float(YY[iy + 1, ix])
        try:
            lsq = least_squares(
                lambda p: flow.velocity(float(p[0]), float(p[1])),
                np.array([x0, y0], dtype=np.float64),
                bounds=([x_min, 1e-3], [x_max, 1.0 - 1e-3]),
                xtol=1e-11,
                ftol=1e-11,
            )
            if float(np.hypot(lsq.fun[0], lsq.fun[1])) < 1e-7:
                has_stagnation = True
        except Exception:
            pass

    # Closed streamlines occur if Psi attains a strict interior local extremum or exceeds bank range [Psi(0), Psi(1)]
    psi_b0 = float(flow.streamfunction(0.0, 0.0))
    psi_b1 = float(flow.streamfunction(0.0, 1.0))
    p_lo, p_hi = min(psi_b0, psi_b1), max(psi_b0, psi_b1)
    psi_int = psi_grid[1:-1, 1:-1]
    outside_bank_psi = bool(float(np.min(psi_int)) < p_lo - 1e-6 or float(np.max(psi_int)) > p_hi + 1e-6)

    # Also check strict 8-neighbor interior extremum of Psi
    center = psi_grid[1:-1, 1:-1]
    is_loc_max = np.ones_like(center, dtype=bool)
    is_loc_min = np.ones_like(center, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = psi_grid[1 + dy : ny - 1 + dy, 1 + dx : nx - 1 + dx]
            is_loc_max &= center > nb + 1e-8
            is_loc_min &= center < nb - 1e-8
    has_closed = bool(outside_bank_psi or np.any(is_loc_max) or np.any(is_loc_min))

    topo_label = (
        "recirculating_closed_eddy"
        if has_closed
        else ("reversed_shear_open_streamlines" if has_reversal else "localized_circulation_open_streamlines")
    )

    return {
        "flow_id": flow_id,
        "max_speed_dimless": max_speed,
        "min_wx_dimless": min_wx,
        "max_wx_dimless": max_wx,
        "max_wy_positive_dimless": float(np.max(wy)),
        "min_wy_negative_dimless": float(np.min(wy)),
        "max_abs_wy_dimless": max_abs_wy,
        "max_abs_vorticity_dimless": max_abs_vort,
        "has_local_flow_reversal": has_reversal,
        "has_interior_stagnation_point": has_stagnation,
        "has_closed_streamlines": has_closed,
        "topology_classification": topo_label,
        "theoretical_tau_lower_bound": 1.0 / (1.0 + max(0.0, float(np.max(wy)))),
    }


def _solve_and_summarize_2d(
    case_id: str,
    flow: StreamfunctionFlow,
    L: float,
    V: float,
    n_scan: int,
    *,
    max_tau: float = 40.0,
    n_samples: int = 501,
) -> tuple[NavigationResult, list[NavigationResult], dict[str, Any]]:
    res = solve_zermelo_cross_river(
        flow,
        river_width=L,
        boat_speed=V,
        n_scan=n_scan,
        max_tau=max_tau,
        n_samples=n_samples,
    )
    cands: list[NavigationResult] = list(res.metadata.get("candidates", [res] if res.success else []))
    if res.success:
        kr = evaluate_trajectory_kinematics(res, flow, boat_speed=V, river_width=L)
        rec = {
            "case_id": case_id,
            "solver_status": res.status.value,
            "converged": True,
            "num_candidate_extremals": len(cands),
            "fastest_tau": res.normalized_time,
            "fastest_time_s": res.crossing_time,
            "second_candidate_tau": cands[1].normalized_time if len(cands) >= 2 else math.nan,
            "initial_heading_deg": math.degrees(float(res.heading[0])),
            "final_heading_deg": math.degrees(float(res.heading[-1])),
            "path_length_over_L": res.path_length / L,
            "min_X": float(np.min(res.x)) / L,
            "max_X": float(np.max(res.x)) / L,
            "endpoint_error_dimless": res.endpoint_error / L,
            "max_steering_rate_deg_s": kr.max_steering_rate_deg_s,
            "min_relative_turning_radius_m": kr.min_relative_turning_radius_m,
            "max_ground_acceleration_m_s2": kr.max_ground_acceleration_m_s2,
            "faster_than_still_water": bool(res.normalized_time < 1.0 - 1e-7),
            "optimality_terminology": "fastest_computed_extremal",
        }
    else:
        rec = {
            "case_id": case_id,
            "solver_status": res.status.value,
            "converged": False,
            "num_candidate_extremals": 0,
            "fastest_tau": math.nan,
            "fastest_time_s": math.nan,
            "second_candidate_tau": math.nan,
            "initial_heading_deg": math.nan,
            "final_heading_deg": math.nan,
            "path_length_over_L": math.nan,
            "min_X": math.nan,
            "max_X": math.nan,
            "endpoint_error_dimless": math.nan,
            "max_steering_rate_deg_s": math.nan,
            "min_relative_turning_radius_m": math.nan,
            "max_ground_acceleration_m_s2": math.nan,
            "faster_than_still_water": False,
            "optimality_terminology": "unresolved",
        }
    return res, cands, rec


def run_vortical_experiments(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Execute Task P3-8 single/multi-circulation sweeps, symmetry, tau<1 search, and empirical-inspired 2D runs."""
    L = float(config.reference["synthetic_river_width_m"])
    V = float(config.reference["boat_speed_m_s"])
    vcfg = config.vortical

    beta_ref = float(vcfg["reference_beta"])
    sig_ref = float(vcfg["reference_sigma"])
    xc_ref = float(vcfg["reference_x_center"])
    yc_ref = float(vcfg["reference_y_center"])

    scan_sizes = [int(s) for s in config.shooting["heading_scan_sizes"]]
    n_scan_ref = scan_sizes[0] if config.mode == "quick" else scan_sizes[1]  # 181 quick, 721 standard/extended
    max_tau = float(config.shooting["max_dimensionless_time"])

    amp_list = [float(a) for a in vcfg["amplitudes"]]
    sec_amps = [float(a) for a in vcfg["secondary_amplitudes"]]
    if config.mode == "quick":
        sec_amps = [-0.10, 0.10]

    v1_rows: list[dict[str, Any]] = []
    pos_rows: list[dict[str, Any]] = []
    scale_rows: list[dict[str, Any]] = []
    bg_rows: list[dict[str, Any]] = []
    topo_rows: list[dict[str, Any]] = []
    sym_rows: list[dict[str, Any]] = []
    below_rows: list[dict[str, Any]] = []
    multi_rows: list[dict[str, Any]] = []
    emp2d_rows: list[dict[str, Any]] = []
    cand_frames: list[pd.DataFrame] = []

    v1_results_by_amp: dict[float, NavigationResult] = {}

    # 1. V1: Principal single-circulation amplitude sweep (Section 11.3)
    for amp in amp_list:
        cid = f"V1_beta{beta_ref:.2f}_Xc{xc_ref:+.2f}_Yc{yc_ref:.2f}_sig{sig_ref:.2f}_Av{amp:+.3f}"
        fl = SingleVortexFlow(
            beta=beta_ref,
            amplitude=amp,
            x_center=xc_ref,
            y_center=yc_ref,
            length_scale=sig_ref,
        )
        topo = analyze_flow_topology(cid, fl)
        topo_rows.append({"experiment": "V1_amplitude", "amplitude": amp, "beta": beta_ref, "x_center": xc_ref, "y_center": yc_ref, "sigma": sig_ref, **topo})

        res, cands, srec = _solve_and_summarize_2d(cid, fl, L, V, n_scan_ref, max_tau=max_tau)
        v1_results_by_amp[round(amp, 6)] = res
        v1_rows.append(
            {
                "amplitude": amp,
                "beta": beta_ref,
                "x_center": xc_ref,
                "y_center": yc_ref,
                "sigma": sig_ref,
                **srec,
                "theoretical_tau_lower_bound": topo["theoretical_tau_lower_bound"],
                "topology_classification": topo["topology_classification"],
            }
        )
        for rank_idx, c_res in enumerate(cands):
            kr_c = evaluate_trajectory_kinematics(c_res, fl, boat_speed=V, river_width=L)
            df_c = build_trajectory_dataframe(
                f"{cid}_cand{rank_idx}",
                c_res,
                navigable_width_m=L,
                boat_speed_m_s=V,
                physical_width_m=L,
                steering_rate_rad_s=kr_c.steering_rate_rad_s,
                relative_turning_radius_m=kr_c.relative_turning_radius_m,
                ground_acceleration_m_s2=kr_c.ground_acceleration_m_s2,
                ground_curvature_m_inv=kr_c.ground_curvature_m_inv,
            )
            cand_frames.append(df_c)

    # Reflection-symmetry verification on V1 centered circulation pairs (+A_v, -A_v) (Section 11.7)
    pos_amps = sorted([a for a in amp_list if a > 0.0])
    for amp in pos_amps:
        r_pos = v1_results_by_amp.get(round(amp, 6))
        r_neg = v1_results_by_amp.get(round(-amp, 6))
        if r_pos is not None and r_neg is not None and r_pos.success and r_neg.success:
            tau_p = r_pos.normalized_time
            tau_n = r_neg.normalized_time
            rel_t_diff = abs(tau_p - tau_n) / tau_p
            # Pointwise reflection check: X_-(tau) = -X_+(tau_f - tau), Y_-(tau) = 1 - Y_+(tau_f - tau)
            Xp = r_pos.x / L
            Yp = r_pos.y / L
            Xn = r_neg.x / L
            Yn = r_neg.y / L
            pos_refl_err = float(
                np.max(np.hypot(Xn - (-Xp[::-1]), Yn - (1.0 - Yp[::-1])))
            )
            th_diff = np.mod(r_neg.heading - r_pos.heading[::-1] + math.pi, 2.0 * math.pi) - math.pi
            hdg_refl_err = float(np.max(np.abs(th_diff)))
            sym_rows.append(
                {
                    "amplitude_abs": amp,
                    "tau_plus": tau_p,
                    "tau_minus": tau_n,
                    "abs_tau_discrepancy": abs(tau_p - tau_n),
                    "rel_tau_discrepancy": rel_t_diff,
                    "passes_1e6_time_symmetry": bool(rel_t_diff <= 1e-6),
                    "max_pointwise_position_reflection_err_dimless": pos_refl_err,
                    "max_pointwise_heading_reflection_err_rad": hdg_refl_err,
                }
            )

    # 2. V2 & V3: Vortex position sweeps (X_c and Y_c)
    n_scan_sec = scan_sizes[0] if config.mode != "extended" else scan_sizes[1]
    for xc in [float(x) for x in vcfg["x_centers"]]:
        for amp in sec_amps:
            cid = f"V2_Xc{xc:+.2f}_Av{amp:+.3f}"
            fl = SingleVortexFlow(beta=beta_ref, amplitude=amp, x_center=xc, y_center=yc_ref, length_scale=sig_ref)
            topo = analyze_flow_topology(cid, fl)
            _, _, srec = _solve_and_summarize_2d(cid, fl, L, V, n_scan_sec, max_tau=max_tau)
            pos_rows.append({"sweep_id": "V2_x_center", "x_center": xc, "y_center": yc_ref, "amplitude": amp, "sigma": sig_ref, "beta": beta_ref, **srec, "theoretical_tau_lower_bound": topo["theoretical_tau_lower_bound"]})

    for yc in [float(y) for y in vcfg["y_centers"]]:
        for amp in sec_amps:
            cid = f"V3_Yc{yc:.2f}_Av{amp:+.3f}"
            fl = SingleVortexFlow(beta=beta_ref, amplitude=amp, x_center=xc_ref, y_center=yc, length_scale=sig_ref)
            topo = analyze_flow_topology(cid, fl)
            _, _, srec = _solve_and_summarize_2d(cid, fl, L, V, n_scan_sec, max_tau=max_tau)
            pos_rows.append({"sweep_id": "V3_y_center", "x_center": xc_ref, "y_center": yc, "amplitude": amp, "sigma": sig_ref, "beta": beta_ref, **srec, "theoretical_tau_lower_bound": topo["theoretical_tau_lower_bound"]})

    # 3. V4: Length-scale sweep
    for sig in [float(s) for s in vcfg["length_scales"]]:
        for amp in sec_amps:
            cid = f"V4_sig{sig:.2f}_Av{amp:+.3f}"
            fl = SingleVortexFlow(beta=beta_ref, amplitude=amp, x_center=xc_ref, y_center=yc_ref, length_scale=sig)
            topo = analyze_flow_topology(cid, fl)
            topo_rows.append({"experiment": "V4_sigma", "amplitude": amp, "beta": beta_ref, "x_center": xc_ref, "y_center": yc_ref, "sigma": sig, **topo})
            _, _, srec = _solve_and_summarize_2d(cid, fl, L, V, n_scan_sec, max_tau=max_tau)
            scale_rows.append({"sigma": sig, "amplitude": amp, "beta": beta_ref, "x_center": xc_ref, "y_center": yc_ref, **srec})

    # 4. V5: Background current strength sweep + fixed physical current rescaled by 1/V
    for bv in [float(b) for b in vcfg["background_betas"]]:
        for amp in sec_amps:
            cid = f"V5_beta{bv:.2f}_Av{amp:+.3f}"
            fl = SingleVortexFlow(beta=bv, amplitude=amp, x_center=xc_ref, y_center=yc_ref, length_scale=sig_ref)
            _, _, srec = _solve_and_summarize_2d(cid, fl, L, V, n_scan_sec, max_tau=max_tau)
            bg_rows.append({"sweep_mode": "dimensionless_beta_varied", "boat_speed_m_s": V, "beta": bv, "amplitude": amp, **srec})

    # Fixed dimensional physical current (U_phys = 0.75 m/s, Psi_v_phys corresponding to A_v=0.10 at V_ref=1.5 m/s)
    for V_test in (1.0, 1.25, 1.5, 2.0, 2.5):
        scale_v = V / V_test
        bv_eff = beta_ref * scale_v
        amp_eff = 0.10 * scale_v
        cid = f"V5_fixed_phys_V{V_test:.2f}"
        fl = SingleVortexFlow(beta=bv_eff, amplitude=amp_eff, x_center=xc_ref, y_center=yc_ref, length_scale=sig_ref)
        _, _, srec = _solve_and_summarize_2d(cid, fl, L, V_test, n_scan_sec, max_tau=max_tau)
        bg_rows.append({"sweep_mode": "fixed_physical_current_varying_V", "boat_speed_m_s": V_test, "beta": bv_eff, "amplitude": amp_eff, **srec})

    # 5. Exploratory faster-than-still-water (tau < 1) search (Section 11.8)
    below_configs: list[tuple[str, str, StreamfunctionFlow]] = [
        ("centered_Av015_beta050", "single_centered", SingleVortexFlow(0.50, 0.15, 0.0, 0.5, 0.15)),
        ("centered_Av020_beta050", "single_centered", SingleVortexFlow(0.50, 0.20, 0.0, 0.5, 0.15)),
        ("centered_Av025_beta050", "single_centered", SingleVortexFlow(0.50, 0.25, 0.0, 0.5, 0.15)),
        ("centered_Av015_beta025", "single_weak_bg", SingleVortexFlow(0.25, 0.15, 0.0, 0.5, 0.15)),
        ("updraft_aligned_Xc_m015_Av010_beta050", "offset_updraft", SingleVortexFlow(0.50, 0.10, -0.15, 0.5, 0.15)),
        ("updraft_aligned_Xc_m015_Av015_beta050", "offset_updraft", SingleVortexFlow(0.50, 0.15, -0.15, 0.5, 0.15)),
        ("updraft_aligned_Xc_m015_Av012_beta025", "offset_updraft", SingleVortexFlow(0.25, 0.12, -0.15, 0.5, 0.15)),
        (
            "dipole_cross_jet_Av008_beta050",
            "counter_rotating_dipole_jet",
            MultiVortexFlow(
                beta=0.50,
                vortices=(
                    VortexSpec(amplitude=0.08, x_center=-0.16, y_center=0.50, length_scale=0.16),
                    VortexSpec(amplitude=-0.08, x_center=0.16, y_center=0.50, length_scale=0.16),
                ),
            ),
        ),
    ]
    for b_id, b_family, b_flow in below_configs:
        topo = analyze_flow_topology(b_id, b_flow)
        res_b, cands_b, srec_b = _solve_and_summarize_2d(b_id, b_flow, L, V, n_scan_ref, max_tau=max_tau)
        below_rows.append(
            {
                "candidate_id": b_id,
                "family": b_family,
                **srec_b,
                "still_water_time_s": L / V,
                "time_saved_vs_still_water_s": (L / V - res_b.crossing_time) if res_b.success else math.nan,
                "pct_faster_than_still_water": 100.0 * (1.0 - res_b.normalized_time) if res_b.success else math.nan,
                "theoretical_tau_lower_bound": topo["theoretical_tau_lower_bound"],
                "respects_theoretical_lower_bound": bool(
                    (not res_b.success) or (res_b.normalized_time >= topo["theoretical_tau_lower_bound"] - 1e-7)
                ),
                "max_wy_positive_dimless": topo["max_wy_positive_dimless"],
                "topology_classification": topo["topology_classification"],
            }
        )
        for rank_idx, c_res in enumerate(cands_b):
            kr_c = evaluate_trajectory_kinematics(c_res, b_flow, boat_speed=V, river_width=L)
            cand_frames.append(
                build_trajectory_dataframe(
                    f"below_still_{b_id}_cand{rank_idx}",
                    c_res,
                    navigable_width_m=L,
                    boat_speed_m_s=V,
                    physical_width_m=L,
                    steering_rate_rad_s=kr_c.steering_rate_rad_s,
                    relative_turning_radius_m=kr_c.relative_turning_radius_m,
                    ground_acceleration_m_s2=kr_c.ground_acceleration_m_s2,
                    ground_curvature_m_inv=kr_c.ground_curvature_m_inv,
                )
            )

    # 6. Multiple circulation regions D1..D4 (Section 11.9)
    multi_configs: list[tuple[str, str, MultiVortexFlow]] = [
        (
            "D1_two_same_sign",
            "Two separated same-sign circulations (+0.08, +0.08)",
            MultiVortexFlow(
                beta=0.50,
                vortices=(
                    VortexSpec(0.08, -0.25, 0.35, 0.15),
                    VortexSpec(0.08, 0.25, 0.65, 0.15),
                ),
            ),
        ),
        (
            "D2_two_opposite_sign",
            "Two separated opposite-sign circulations (+0.08, -0.08)",
            MultiVortexFlow(
                beta=0.50,
                vortices=(
                    VortexSpec(0.08, -0.25, 0.35, 0.15),
                    VortexSpec(-0.08, 0.25, 0.65, 0.15),
                ),
            ),
        ),
        (
            "D3_displaced_strong_pair",
            "Displaced opposite-sign pair (+0.11, -0.11)",
            MultiVortexFlow(
                beta=0.50,
                vortices=(
                    VortexSpec(0.11, -0.30, 0.30, 0.15),
                    VortexSpec(-0.11, 0.20, 0.70, 0.15),
                ),
            ),
        ),
        (
            "D4_three_circulations",
            "Three staggered localized circulations (+0.08, -0.10, +0.08)",
            MultiVortexFlow(
                beta=0.50,
                vortices=(
                    VortexSpec(0.08, -0.32, 0.28, 0.14),
                    VortexSpec(-0.10, 0.00, 0.52, 0.15),
                    VortexSpec(0.08, 0.32, 0.74, 0.14),
                ),
            ),
        ),
    ]
    multi_flows_map: dict[str, MultiVortexFlow] = {}
    for m_id, m_desc, m_flow in multi_configs:
        multi_flows_map[m_id] = m_flow
        topo = analyze_flow_topology(m_id, m_flow)
        topo_rows.append({"experiment": "multi_vortex", "amplitude": math.nan, "beta": m_flow.beta, "x_center": math.nan, "y_center": math.nan, "sigma": math.nan, **topo})
        res_m, cands_m, srec_m = _solve_and_summarize_2d(m_id, m_flow, L, V, n_scan_ref, max_tau=max_tau)
        multi_rows.append(
            {
                "config_id": m_id,
                "description": m_desc,
                **srec_m,
                "topology_classification": topo["topology_classification"],
            }
        )
        for rank_idx, c_res in enumerate(cands_m):
            kr_c = evaluate_trajectory_kinematics(c_res, m_flow, boat_speed=V, river_width=L)
            cand_frames.append(
                build_trajectory_dataframe(
                    f"multi_{m_id}_cand{rank_idx}",
                    c_res,
                    navigable_width_m=L,
                    boat_speed_m_s=V,
                    physical_width_m=L,
                    steering_rate_rad_s=kr_c.steering_rate_rad_s,
                    relative_turning_radius_m=kr_c.relative_turning_radius_m,
                    ground_acceleration_m_s2=kr_c.ground_acceleration_m_s2,
                    ground_curvature_m_inv=kr_c.ground_curvature_m_inv,
                )
            )

    # 7. Empirical-inspired 2D background streamfunction (Section 11.10)
    sec_id = str(config.reference["section"])
    for stg_id in ("S3", "S1"):
        sc_e3 = repo.get_scenario(sec_id, stg_id, "E3_smooth_hermite")
        L_emp = sc_e3.wetted_width_m
        for amp in (0.0, 0.05, -0.05, 0.10, -0.10):
            vspecs = () if amp == 0.0 else (VortexSpec(amplitude=amp, x_center=0.0, y_center=0.5, length_scale=0.15),)
            fl_e2d = EmpiricalBackgroundVortexFlow(sc_e3.flow, boat_speed=V, vortices=vspecs)
            eid = f"emp2d_{sec_id}_{stg_id}_Av{amp:+.2f}"
            res_e, cands_e, srec_e = _solve_and_summarize_2d(eid, fl_e2d, L_emp, V, n_scan_sec, max_tau=max_tau)
            emp2d_rows.append(
                {
                    "field_provenance_label": "empirical_inspired_synthetic_current",
                    "section_id": sec_id,
                    "hydraulic_stage": stg_id,
                    "background_reconstruction": "E3_smooth_hermite_c2_antiderivative",
                    "river_width_m": L_emp,
                    "boat_speed_m_s": V,
                    "vortex_amplitude": amp,
                    **srec_e,
                }
            )
            if res_e.success:
                kr_e = evaluate_trajectory_kinematics(res_e, fl_e2d, boat_speed=V, river_width=L_emp)
                cand_frames.append(
                    build_trajectory_dataframe(
                        eid,
                        res_e,
                        navigable_width_m=L_emp,
                        boat_speed_m_s=V,
                        physical_width_m=L_emp,
                        steering_rate_rad_s=kr_e.steering_rate_rad_s,
                        relative_turning_radius_m=kr_e.relative_turning_radius_m,
                        ground_acceleration_m_s2=kr_e.ground_acceleration_m_s2,
                        ground_curvature_m_inv=kr_e.ground_curvature_m_inv,
                    )
                )

    tables = {
        "single_vortex_amplitude_sweep": pd.DataFrame(v1_rows),
        "vortex_position_sweep": pd.DataFrame(pos_rows),
        "vortex_length_scale_sweep": pd.DataFrame(scale_rows),
        "vortex_background_strength_sweep": pd.DataFrame(bg_rows),
        "flow_topology_diagnostics": pd.DataFrame(topo_rows),
        "vortex_reflection_symmetry": pd.DataFrame(sym_rows),
        "below_still_water_candidates": pd.DataFrame(below_rows),
        "multi_vortex_navigation": pd.DataFrame(multi_rows),
        "empirical_inspired_2d_navigation": pd.DataFrame(emp2d_rows),
        "zermelo_candidate_extremals": pd.concat(cand_frames, ignore_index=True) if cand_frames else pd.DataFrame(),
    }
    return tables, {"multi_flows_map": multi_flows_map, "v1_results": v1_results_by_amp}


def export_synthetic_velocity_fields_nc(out_path: Path, multi_flows_map: dict[str, MultiVortexFlow]) -> None:
    """Export representative 2D synthetic velocity, streamfunction, and vorticity grids to NetCDF-3."""
    fields: list[tuple[str, StreamfunctionFlow]] = [
        ("V1_Av_0.000", SingleVortexFlow(0.5, 0.0, 0.0, 0.5, 0.15)),
        ("V1_Av_pos0.100", SingleVortexFlow(0.5, 0.10, 0.0, 0.5, 0.15)),
        ("V1_Av_neg0.100", SingleVortexFlow(0.5, -0.10, 0.0, 0.5, 0.15)),
        ("V1_Av_pos0.200", SingleVortexFlow(0.5, 0.20, 0.0, 0.5, 0.15)),
        ("D1_two_same_sign", multi_flows_map["D1_two_same_sign"]),
        ("D2_two_opposite_sign", multi_flows_map["D2_two_opposite_sign"]),
        ("D4_three_circulations", multi_flows_map["D4_three_circulations"]),
    ]
    xg = np.linspace(-1.2, 1.2, 121, dtype=np.float64)
    yg = np.linspace(0.0, 1.0, 61, dtype=np.float64)
    XX, YY = np.meshgrid(xg, yg, indexing="xy")

    nf = len(fields)
    ny, nx = XX.shape
    wx_arr = np.empty((nf, ny, nx), dtype=np.float64)
    wy_arr = np.empty((nf, ny, nx), dtype=np.float64)
    psi_arr = np.empty((nf, ny, nx), dtype=np.float64)
    vort_arr = np.empty((nf, ny, nx), dtype=np.float64)
    f_ids = np.array([fid for fid, _ in fields])

    for k, (_, fl) in enumerate(fields):
        wx, wy = fl.velocity_grid(XX, YY)
        wx_arr[k] = wx
        wy_arr[k] = wy
        vort_arr[k] = fl.vorticity_grid(XX, YY)
        psi_arr[k] = fl.streamfunction_grid(XX, YY)

    write_netcdf_dataset(
        out_path,
        dimensions={"field": nf, "Y": ny, "X": nx},
        variables={
            "field_id": (("field",), f_ids, {"description": "Synthetic 2D streamfunction configuration"}),
            "X": (("X",), xg, {"units": "1", "description": "Normalized longitudinal coordinate x / L"}),
            "Y": (("Y",), yg, {"units": "1", "description": "Normalized transverse coordinate y / L"}),
            "w_x": (("field", "Y", "X"), wx_arr, {"units": "1", "description": "Dimensionless downstream velocity u_x / V"}),
            "w_y": (("field", "Y", "X"), wy_arr, {"units": "1", "description": "Dimensionless transverse velocity u_y / V"}),
            "streamfunction": (("field", "Y", "X"), psi_arr, {"units": "1"}),
            "vorticity": (("field", "Y", "X"), vort_arr, {"units": "1"}),
        },
        global_attrs={"title": "Phase 3 Synthetic 2D Incompressible Streamfunction Fields (Task P3-8)"},
    )


def render_figure_p3_7(
    config: Phase3Config,
    tables: dict[str, pd.DataFrame],
    aux: dict[str, Any],
) -> Path:
    """Render Figure P3-7: Navigation in Two-Dimensional Currents (Section 16)."""
    fig_dir = config.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "fig_phase3_p7_vortical_navigation.png"

    L = float(config.reference["synthetic_river_width_m"])
    fig, axes = create_four_panel_card_figure(
        "Optimal Zermelo Navigation in Two-Dimensional Currents",
        "Localized circulation perturbations, competing extremals, symmetry, and tau < 1 crossings",
        (
            PanelSpec("A", "Streamlines and Route (Av = +0.10)", "Parabolic beta = 0.50 with circulation", "blue"),
            PanelSpec("B", "Multiple Candidate Extremals (D1)", "Three competing routes in two-cell flow", "purple"),
            PanelSpec("C", "Opposite Circulation Symmetry", "Reflection X_-(tau) = -X_+(tau_f - tau)", "teal"),
            PanelSpec("D", "Time vs Circulation Amplitude", "Still-water limit tau = 1 and tau < 1 routes", "orange"),
        ),
        has_bottom_legend=True,
    )
    ax_a, ax_b, ax_c, ax_d = axes

    # Panel A: Streamlines + velocity vectors + fastest route for A_v = +0.10 ONLY (no multi-field arrow confusion!)
    fl_a = SingleVortexFlow(0.50, 0.10, 0.0, 0.50, 0.15)
    xg = np.linspace(-0.75, 0.75, 81, dtype=np.float64)
    yg = np.linspace(0.0, 1.0, 51, dtype=np.float64)
    XX, YY = np.meshgrid(xg, yg, indexing="xy")
    wx, wy = fl_a.velocity_grid(XX, YY)
    spd = np.hypot(wx, wy)
    ax_a.contourf(XX, YY, spd, levels=14, cmap="Blues", alpha=0.35, zorder=1)
    ax_a.streamplot(xg, yg, wx, wy, color="#64748b", linewidth=1.0, density=1.1, arrowsize=1.0, zorder=2)

    gdf_p10 = tables["zermelo_candidate_extremals"]
    gdf_p10 = gdf_p10[gdf_p10["scenario_id"] == "V1_beta0.50_Xc+0.00_Yc0.50_sig0.15_Av+0.100_cand0"]
    if not gdf_p10.empty:
        ax_a.plot(gdf_p10["X"], gdf_p10["Y"], color=PURPLE_MAIN, linewidth=3.4, zorder=6)
    ax_a.scatter([0.0, 0.0], [0.0, 1.0], color=NAVY, s=90, zorder=7)
    style_data_axes(ax_a, "Longitudinal X = x / L", "Transverse Y = y / L")
    ax_a.set_xlim(-0.72, 0.72)
    ax_a.set_ylim(-0.03, 1.03)

    # Panel B: Multiple candidate extremals on D1_two_same_sign (3 genuinely distinct competing branches!)
    fl_b = MultiVortexFlow(
        beta=0.50,
        vortices=(
            VortexSpec(0.08, -0.25, 0.35, 0.15),
            VortexSpec(0.08, 0.25, 0.65, 0.15),
        ),
    )
    wx_b, wy_b = fl_b.velocity_grid(XX, YY)
    ax_b.contourf(XX, YY, np.hypot(wx_b, wy_b), levels=14, cmap="Purples", alpha=0.26, zorder=1)
    ax_b.streamplot(xg, yg, wx_b, wy_b, color="#94a3b8", linewidth=0.9, density=1.0, arrowsize=0.9, zorder=2)

    cand_df = tables["zermelo_candidate_extremals"]
    cand_styles = [
        (PURPLE_MAIN, "-", 3.4, "Rank 1 (fastest)"),
        (ORANGE_MAIN, "--", 2.8, "Rank 2 extremal"),
        (TEAL_MAIN, "-.", 2.6, "Rank 3 extremal"),
    ]
    for idx_c in range(3):
        gdf = cand_df[cand_df["scenario_id"] == f"multi_D1_two_same_sign_cand{idx_c}"]
        if not gdf.empty:
            col, ls, lw, tag = cand_styles[idx_c]
            tau_c = float(gdf["tau"].iloc[-1])
            ax_b.plot(
                gdf["X"],
                gdf["Y"],
                color=col,
                linestyle=ls,
                linewidth=lw,
                label=f"{tag}: tau = {tau_c:.3f}",
                zorder=6 - idx_c,
            )
    ax_b.scatter([0.0, 0.0], [0.0, 1.0], color=NAVY, s=90, zorder=8)
    style_data_axes(ax_b, "Longitudinal X = x / L", "Transverse Y = y / L")
    ax_b.set_xlim(-0.72, 0.72)
    ax_b.set_ylim(-0.03, 1.03)
    ax_b.legend(loc="lower right", fontsize=12.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel C: Reflection symmetry for Av = 0, +0.10, -0.10 WITHOUT single-field vector arrows (Phase 1 review Option B!)
    ax_c.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.6, zorder=2)
    for amp_v, col, ls, lbl in [
        (0.0, SLATE, "--", "Av = 0.00 (1D background)"),
        (0.10, PURPLE_MAIN, "-", "Av = +0.10"),
        (-0.10, TEAL_MAIN, "-", "Av = -0.10 (reflected)"),
    ]:
        gdf_v = cand_df[cand_df["scenario_id"] == f"V1_beta0.50_Xc+0.00_Yc0.50_sig0.15_Av{amp_v:+.3f}_cand0"]
        if not gdf_v.empty:
            tau_v = float(gdf_v["tau"].iloc[-1])
            ax_c.plot(
                gdf_v["X"],
                gdf_v["Y"],
                color=col,
                linestyle=ls,
                linewidth=3.1,
                label=f"{lbl}: tau = {tau_v:.4f}",
                zorder=5,
            )
    ax_c.scatter([0.0, 0.0], [0.0, 1.0], color=NAVY, s=90, zorder=7)
    style_data_axes(ax_c, "Longitudinal X = x / L", "Transverse Y = y / L")
    ax_c.set_xlim(-0.42, 0.42)
    ax_c.set_ylim(-0.03, 1.03)
    ax_c.legend(loc="lower right", fontsize=12.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: Crossing time tau = T / T0 vs circulation amplitude A_v, highlighting tau = 1 still-water threshold
    v1_df = tables["single_vortex_amplitude_sweep"].sort_values("amplitude")
    below_df = tables["below_still_water_candidates"]

    ax_d.axhline(1.0, color=RED_ACCENT, linestyle="--", linewidth=2.2, zorder=3)
    ax_d.axhspan(0.84, 1.0, facecolor=GREEN_ACCENT, alpha=0.12, zorder=1)
    ax_d.text(
        -0.195,
        1.008,
        "Still-water limit tau = 1.000",
        fontsize=13.0,
        fontweight="bold",
        color=RED_ACCENT,
    )

    ax_d.plot(
        v1_df["amplitude"],
        v1_df["fastest_tau"],
        color=PURPLE_MAIN,
        marker="o",
        markersize=7.0,
        linewidth=3.0,
        label="Centered circulation (Xc = 0)",
        zorder=5,
    )
    if v1_df["second_candidate_tau"].notna().any():
        sub2 = v1_df[v1_df["second_candidate_tau"].notna()]
        ax_d.scatter(
            sub2["amplitude"],
            sub2["second_candidate_tau"],
            color=ORANGE_MAIN,
            marker="^",
            s=85,
            label="Secondary extremal branch",
            zorder=6,
        )

    # Overlay upstream-offset updraft points (Xc = -0.15) demonstrating even stronger tau < 1 gain!
    off_sub = below_df[below_df["candidate_id"].str.startswith("updraft_aligned_Xc_m015") & below_df["candidate_id"].str.endswith("beta050")]
    if not off_sub.empty:
        amps_off = [0.10 if "Av010" in cid else 0.15 for cid in off_sub["candidate_id"]]
        ax_d.scatter(
            amps_off,
            off_sub["fastest_tau"],
            color=GREEN_ACCENT,
            edgecolor=NAVY,
            marker="D",
            s=115,
            label="Offset +u_y flow (Xc = -0.15, tau < 1)",
            zorder=7,
        )

    style_data_axes(ax_d, "Circulation perturbation amplitude Av", "Crossing time tau = T / T0")
    ax_d.set_xlim(-0.215, 0.215)
    ax_d.set_ylim(0.86, 1.22)
    ax_d.legend(loc="upper center", fontsize=12.4, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    handles = [
        mlines.Line2D([], [], color=PURPLE_MAIN, linewidth=3.2, label="Fastest extremal"),
        mlines.Line2D([], [], color=TEAL_MAIN, linewidth=3.0, label="Reflected (-Av)"),
        mlines.Line2D([], [], color=ORANGE_MAIN, linestyle="--", linewidth=2.8, label="Secondary extremal"),
        mlines.Line2D([], [], color=RED_ACCENT, linestyle="--", linewidth=2.2, label="Still water (tau = 1)"),
        mlines.Line2D([], [], color=GREEN_ACCENT, marker="D", linestyle="None", markersize=9, label="Faster than still (tau < 1)"),
    ]
    add_shared_bottom_legend(fig, handles, [str(h.get_label()) for h in handles], ncol=5, fontsize=13.2)

    fig.savefig(out_path, dpi=int(config.output["figure_dpi"]))
    plt.close(fig)
    return out_path


def run_p3_8(config: Phase3Config, repo: Phase2BRepository | None = None) -> dict[str, pd.DataFrame]:
    """Execute Task P3-8 2D vortical navigation experiments and render Figure P3-7."""
    if repo is None:
        repo = Phase2BRepository(config)

    out_dir = config.phase3_dir / "vortical"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables, aux = run_vortical_experiments(config, repo)
    for name, df in tables.items():
        if name == "zermelo_candidate_extremals":
            save_parquet(df, out_dir / f"{name}.parquet")
        else:
            df.to_csv(out_dir / f"{name}.csv", index=False)

    export_synthetic_velocity_fields_nc(out_dir / "synthetic_velocity_fields.nc", aux["multi_flows_map"])
    render_figure_p3_7(config, tables, aux)
    write_phase3_execution_metadata(config, executed_tasks=["P3-8_vortical_2d_navigation"])
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Task P3-8 2D vortical Zermelo navigation.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config/phase3.toml")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "extended"])
    args = parser.parse_args()

    mode: ExecutionMode = args.mode  # type: ignore[assignment]
    cfg = Phase3Config.from_toml(args.config, mode=mode)
    tables = run_p3_8(cfg)
    below = tables["below_still_water_candidates"]
    n_fast = int(below["faster_than_still_water"].sum())
    print(
        f"[P3-8] Completed V1..V5, D1..D4, symmetry, and found {n_fast}/{len(below)} faster-than-still-water cases."
    )


if __name__ == "__main__":
    main()

