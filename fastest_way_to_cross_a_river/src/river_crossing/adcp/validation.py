"""Analytical profile comparisons, discharge validation, PY13 vs PY17 spatial comparison, and Phase 1 solver integration (Tasks 2.10, 2.11.7, 2.12.1)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import betaln

from ..flows.empirical import EmpiricalLongitudinalFlow
from ..models import LongitudinalFlow
from ..results import NavigationResult, NavigationStatus
from ..solvers.longitudinal import solve_optimal_longitudinal, solve_straight_trajectory
from ..solvers.zermelo import solve_zermelo_cross_river
from .bathymetry import SessionBankGeometry
from .data_models import Phase2Config, RegisteredTransect, SectionGeometry
from .reconstruction import ReconstructedScenario, compute_max_abs_shear_generic
from .uncertainty import bootstrap_transect_profiles, sort_transect_ids_chronologically

G_STANDARD = 9.80665


def water_kinematic_viscosity_m2_s(temperature_c: float) -> float:
    """Estimate freshwater kinematic viscosity nu(T) [m^2/s] from temperature in Celsius (Section 3)."""
    t = 15.0 if (not math.isfinite(temperature_c)) else float(np.clip(temperature_c, 0.0, 40.0))
    return 1.792e-6 / (1.0 + 0.0337 * t + 0.000221 * t * t)


def compute_profile_shape_metrics(flow: LongitudinalFlow, n_grid: int = 2001) -> dict[str, float]:
    """Compute U, U_max, U_min, K_u, C_u, A_u, and max |u'(y)| on [0, L] (Sections 2.10.1-2.10.2 & 3)."""
    L = flow.river_width
    U = flow.mean_velocity()
    U_max = flow.max_velocity()
    U_min = flow.min_velocity()
    K_u = (U_max / U) if abs(U) > 1e-12 else math.nan

    y = np.linspace(0.0, L, n_grid, dtype=np.float64)
    u = np.asarray(flow.velocity(y), dtype=np.float64)
    var_integral = float(np.trapezoid((u - U) ** 2, y) / L)
    C_u = (math.sqrt(max(0.0, var_integral)) / abs(U)) if abs(U) > 1e-12 else math.nan

    half_n = (n_grid + 1) // 2
    y_half = y[:half_n]
    u_left_half = u[:half_n]
    u_mirror = np.asarray(flow.velocity(L - y_half), dtype=np.float64)
    num_asym = float(np.trapezoid(np.abs(u_left_half - u_mirror), y_half))
    den_asym = float(np.trapezoid(np.abs(u), y))
    A_u = (num_asym / den_asym) if den_asym > 1e-12 else math.nan

    max_shear = compute_max_abs_shear_generic(flow)
    return {
        "mean_velocity_m_s": U,
        "max_velocity_m_s": U_max,
        "min_velocity_m_s": U_min,
        "shape_factor_Ku": K_u,
        "velocity_cv_Cu": C_u,
        "asymmetry_index_Au": A_u,
        "max_abs_shear_s_inv": max_shear,
    }


def _eval_generalized_m3(Y: NDArray[np.float64], U_scale: float, p: float) -> NDArray[np.float64]:
    """Evaluate M3 u_p(Y) = U_scale / (4^p B(p+1, p+1)) * [4 Y (1 - Y)]^p safely via log-Beta."""
    Yc = np.clip(Y, 1e-12, 1.0 - 1e-12)
    log_norm = -(p * math.log(4.0) + float(betaln(p + 1.0, p + 1.0)))
    shape = np.maximum(0.0, 4.0 * Yc * (1.0 - Yc))
    return float(U_scale) * np.exp(log_norm) * np.power(shape, p)


def _eval_asymmetric_beta(Y: NDArray[np.float64], U_scale: float, a: float, b: float) -> NDArray[np.float64]:
    """Evaluate optional asymmetric model u_{a,b}(Y) = U_scale / B(a+1, b+1) * Y^a (1 - Y)^b (Section 2.10.4)."""
    Yc = np.clip(Y, 1e-12, 1.0 - 1e-12)
    log_c = -float(betaln(a + 1.0, b + 1.0))
    return float(U_scale) * np.exp(log_c + a * np.log(Yc) + b * np.log(1.0 - Yc))


def fit_analytical_models_to_measured_bins(
    section_id: str,
    session_id: str,
    y_supp: NDArray[np.float64],
    u_supp: NDArray[np.float64],
    se_supp: NDArray[np.float64],
    wetted_width_m: float,
    matched_mean_U: float,
) -> list[dict[str, object]]:
    """Fit M1 (Uniform), M2 (Parabolic), M3 (Generalized), and M3b (Asymmetric Beta) on measured bins (Section 2.10.3-2.10.4)."""
    Y_b = np.clip(y_supp / wetted_width_m, 1e-6, 1.0 - 1e-6)
    s_eff = np.maximum(np.where(np.isfinite(se_supp) & (se_supp > 0.0), se_supp, 0.015), 0.015)

    weight_schemes: list[tuple[str, NDArray[np.float64]]] = [
        ("equal_bin_weights", np.ones_like(u_supp, dtype=np.float64)),
        ("uncertainty_weights", 1.0 / (s_eff * s_eff)),
    ]

    rows: list[dict[str, object]] = []

    def _record(
        model_id: str,
        comparison_mode: str,
        weight_name: str,
        u_pred: NDArray[np.float64],
        u_scale_used: float,
        p_val: float = math.nan,
        a_val: float = math.nan,
        b_val: float = math.nan,
    ) -> None:
        rmse = float(np.sqrt(np.mean((u_pred - u_supp) ** 2)))
        nrmse = (rmse / abs(matched_mean_U)) if abs(matched_mean_U) > 1e-12 else math.nan
        y_peak = (a_val / (a_val + b_val)) if (math.isfinite(a_val) and math.isfinite(b_val) and (a_val + b_val) > 0) else 0.5
        rows.append(
            {
                "section_id": section_id,
                "session_id": session_id,
                "model_id": model_id,
                "comparison_mode": comparison_mode,
                "weighting": weight_name,
                "reference_empirical_U_m_s": matched_mean_U,
                "model_mean_U_m_s": u_scale_used,
                "exponent_p": p_val,
                "exponent_a": a_val,
                "exponent_b": b_val,
                "Y_max_location": y_peak,
                "rmse_m_s": rmse,
                "nrmse": nrmse,
            }
        )

    for w_name, omega in weight_schemes:
        sqrt_w = np.sqrt(omega)

        # M1 Uniform
        if w_name == "equal_bin_weights":
            _record("M1_uniform", "shape_only_matched_U", w_name, np.full_like(Y_b, matched_mean_U), matched_mean_U, p_val=0.0)
        u_m1_fit = float(np.sum(omega * u_supp) / np.sum(omega))
        _record("M1_uniform", "best_fit_scale", w_name, np.full_like(Y_b, u_m1_fit), u_m1_fit, p_val=0.0)

        # M2 Parabolic
        phi_parab = 6.0 * Y_b * (1.0 - Y_b)
        if w_name == "equal_bin_weights":
            _record("M2_parabolic", "shape_only_matched_U", w_name, matched_mean_U * phi_parab, matched_mean_U, p_val=1.0)
        denom_p = float(np.sum(omega * phi_parab * phi_parab))
        u_m2_fit = float(np.sum(omega * phi_parab * u_supp) / denom_p) if denom_p > 1e-15 else matched_mean_U
        _record("M2_parabolic", "best_fit_scale", w_name, u_m2_fit * phi_parab, u_m2_fit, p_val=1.0)

        # M3 Generalized symmetric: shape-only (fixed U = matched_mean_U)
        opt_p = minimize_scalar(
            lambda p: float(np.sum(omega * ((_eval_generalized_m3(Y_b, matched_mean_U, float(p)) - u_supp) ** 2))),
            bounds=(0.01, 5.0),
            method="bounded",
            options={"xatol": 1e-6},
        )
        p_shape = float(opt_p.x)
        _record(
            "M3_generalized",
            "shape_only_matched_U",
            w_name,
            _eval_generalized_m3(Y_b, matched_mean_U, p_shape),
            matched_mean_U,
            p_val=p_shape,
        )

        # M3 Generalized symmetric: best-fit (jointly optimize U_fit and p)
        res_m3 = least_squares(
            lambda prm: sqrt_w * (_eval_generalized_m3(Y_b, float(prm[0]), float(prm[1])) - u_supp),
            x0=np.array([matched_mean_U, p_shape], dtype=np.float64),
            bounds=([0.01, 0.01], [5.0, 5.0]),
        )
        u_m3_fit, p_best = float(res_m3.x[0]), float(res_m3.x[1])
        _record(
            "M3_generalized",
            "best_fit_scale_and_shape",
            w_name,
            _eval_generalized_m3(Y_b, u_m3_fit, p_best),
            u_m3_fit,
            p_val=p_best,
        )

        # M3b Optional Asymmetric Beta: shape-only & best-fit
        res_ab_shape = least_squares(
            lambda prm: sqrt_w * (_eval_asymmetric_beta(Y_b, matched_mean_U, float(prm[0]), float(prm[1])) - u_supp),
            x0=np.array([p_shape, p_shape], dtype=np.float64),
            bounds=([0.01, 0.01], [6.0, 6.0]),
        )
        a_sh, b_sh = float(res_ab_shape.x[0]), float(res_ab_shape.x[1])
        _record(
            "M3b_asymmetric_beta",
            "shape_only_matched_U",
            w_name,
            _eval_asymmetric_beta(Y_b, matched_mean_U, a_sh, b_sh),
            matched_mean_U,
            a_val=a_sh,
            b_val=b_sh,
        )

        res_ab_best = least_squares(
            lambda prm: sqrt_w * (_eval_asymmetric_beta(Y_b, float(prm[0]), float(prm[1]), float(prm[2])) - u_supp),
            x0=np.array([u_m3_fit, a_sh, b_sh], dtype=np.float64),
            bounds=([0.01, 0.01, 0.01], [5.0, 6.0, 6.0]),
        )
        u_ab_fit, a_bf, b_bf = float(res_ab_best.x[0]), float(res_ab_best.x[1]), float(res_ab_best.x[2])
        _record(
            "M3b_asymmetric_beta",
            "best_fit_scale_and_shape",
            w_name,
            _eval_asymmetric_beta(Y_b, u_ab_fit, a_bf, b_bf),
            u_ab_fit,
            a_val=a_bf,
            b_val=b_bf,
        )

    return rows


def validate_session_discharges(
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    bathy_df: pd.DataFrame,
    geom_df: pd.DataFrame,
    mean_profiles_df: pd.DataFrame,
    config: Phase2Config,
) -> pd.DataFrame:
    """Compute Q_reconstructed = int_0^L h(y) u_x^depth(y) dy and compare with reported & published Q (Section 2.10.6)."""
    primary_bw = float(config.profiles["transverse_bin_width_m"])
    pub_q = config.published_discharges
    main_step = int(config.qc["main_transect_step"])

    mp_da = mean_profiles_df[
        (mean_profiles_df["representation"] == "depth_averaged")
        & (np.isclose(mean_profiles_df["bin_width_m"], primary_bw))
    ].copy()
    geom_primary = geom_df[np.isclose(geom_df["bin_width_m"], primary_bw)].copy()

    grouped_tr: dict[tuple[str, str], list[RegisteredTransect]] = {}
    for rt in registered_transects:
        if accepted_map.get(rt.transect.transect_id, True) and (not rt.start_edge_inverted):
            grouped_tr.setdefault((rt.transect.section_id, rt.transect.session_id), []).append(rt)

    rows: list[dict[str, object]] = []
    for _, grow in geom_primary.sort_values(["section_id", "session_id"]).iterrows():
        sec_id = str(grow["section_id"])
        sess_id = str(grow["session_id"])
        L_riv = float(grow["wetted_width_m"])
        area_rec = float(grow["area_reconstructed_m2"])

        b_sub = bathy_df[(bathy_df["section_id"] == sec_id) & (bathy_df["session_id"] == sess_id)].sort_values("y_center_m")
        u_sub = mp_da[(mp_da["section_id"] == sec_id) & (mp_da["session_id"] == sess_id)].sort_values("y_center_m")

        y_b = b_sub["y_center_m"].to_numpy(dtype=np.float64)
        h_b = b_sub["depth_reconstructed_m"].to_numpy(dtype=np.float64)

        u_obs_df = u_sub[u_sub["n_transects"] >= 2]
        if len(u_obs_df) < 2:
            u_obs_df = u_sub[u_sub["n_transects"] >= 1]
        y_u = u_obs_df["y_center_m"].to_numpy(dtype=np.float64)
        ux_u = u_obs_df["u_x_mean_m_s"].to_numpy(dtype=np.float64)

        # Full-width [0, L_riv] integration grid with linear bank continuation to 0
        y_fine = np.linspace(0.0, L_riv, 2001, dtype=np.float64)
        yk_h = np.unique(np.concatenate([[0.0], y_b, [L_riv]]))
        hk_h = np.interp(yk_h, np.concatenate([[0.0], y_b, [L_riv]]), np.concatenate([[0.0], h_b, [0.0]]))
        h_fine = np.interp(y_fine, yk_h, hk_h)

        yk_u, u_idx = np.unique(np.concatenate([[0.0], y_u, [L_riv]]), return_index=True)
        uk_u = np.concatenate([[0.0], ux_u, [0.0]])[u_idx]
        u_fine = np.interp(y_fine, yk_u, uk_u)

        q_reconstructed = float(np.trapezoid(h_fine * u_fine, y_fine))

        # Measured-only contribution vs extrapolated edge contribution
        in_meas = (y_fine >= float(y_u[0])) & (y_fine <= float(y_u[-1]))
        q_measured_part = float(np.trapezoid(h_fine[in_meas] * u_fine[in_meas], y_fine[in_meas])) if np.any(in_meas) else 0.0

        # Individual transect reported discharges and individual transect kinematic integrals
        acc_list = grouped_tr.get((sec_id, sess_id), [])
        rep_qs = [
            float(rt.transect.metadata["reported_discharge_m3_s"])
            for rt in acc_list
            if math.isfinite(float(rt.transect.metadata.get("reported_discharge_m3_s", math.nan)))
        ]
        q_reported_med = float(np.median(rep_qs)) if rep_qs else math.nan
        q_reported_mean = float(np.mean(rep_qs)) if rep_qs else math.nan
        q_reported_std = float(np.std(rep_qs, ddof=1)) if len(rep_qs) >= 2 else math.nan

        indiv_rec_qs: list[float] = []
        for rt in acc_list:
            tr = rt.transect
            m_ok = tr.valid_ensemble & (tr.step == main_step) & np.isfinite(rt.y_river_m) & np.isfinite(rt.u_x_depth_avg)
            if int(np.sum(m_ok)) < 10:
                continue
            y_t = rt.y_river_m[m_ok]
            order = np.argsort(y_t)
            y_ts = y_t[order]
            hu_ts = (tr.depth_m[m_ok] * rt.u_x_depth_avg[m_ok])[order]
            yk_t, idx_t = np.unique(np.concatenate([[0.0], y_ts, [L_riv]]), return_index=True)
            huk_t = np.concatenate([[0.0], hu_ts, [0.0]])[idx_t]
            indiv_rec_qs.append(float(np.trapezoid(huk_t, yk_t)))

        q_indiv_mean = float(np.mean(indiv_rec_qs)) if indiv_rec_qs else math.nan
        eps_q = ((q_reconstructed - q_reported_med) / q_reported_med) if (math.isfinite(q_reported_med) and q_reported_med > 0) else math.nan
        u_bulk = (q_reported_med / area_rec) if (math.isfinite(q_reported_med) and area_rec > 0) else math.nan

        rows.append(
            {
                "section_id": sec_id,
                "session_id": sess_id,
                "n_accepted_transects": len(acc_list),
                "published_session_discharge_m3_s": pub_q.get(sess_id, math.nan),
                "reported_discharge_median_m3_s": q_reported_med,
                "reported_discharge_mean_m3_s": q_reported_mean,
                "reported_discharge_std_m3_s": q_reported_std,
                "reconstructed_discharge_profile_product_m3_s": q_reconstructed,
                "reconstructed_discharge_measured_part_m3_s": q_measured_part,
                "reconstructed_discharge_extrapolated_part_m3_s": q_reconstructed - q_measured_part,
                "reconstructed_discharge_individual_transect_mean_m3_s": q_indiv_mean,
                "relative_discharge_diff_eps_Q": eps_q,
                "wetted_area_reconstructed_m2": area_rec,
                "bulk_velocity_m_s": u_bulk,
            }
        )

    return pd.DataFrame(rows)


def compare_cross_sections_py13_py17(
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    section_geometries: dict[str, SectionGeometry],
    all_scenarios: dict[tuple[str, str], dict[str, ReconstructedScenario]],
    geom_df: pd.DataFrame,
    long_diag_df: pd.DataFrame,
    boot_sum_df: pd.DataFrame,
    config: Phase2Config,
) -> pd.DataFrame:
    """Compare PY13 and PY17 across common sessions and assess 2D reconstruction feasibility (Sections 2.10.7 & 2.12.1)."""
    primary_bw = float(config.profiles["transverse_bin_width_m"])
    geom_p = geom_df[np.isclose(geom_df["bin_width_m"], primary_bw)].set_index(["section_id", "session_id"])
    diag_p = long_diag_df[
        (long_diag_df["representation"] == "upper_025_075")
        & (np.isclose(long_diag_df["bin_width_m"], primary_bw))
    ].set_index(["section_id", "session_id"])
    boot_p = boot_sum_df.set_index(["section_id", "session_id"])

    # Geographical separation between PY13 and PY17 origins
    if "PY13" in section_geometries and "PY17" in section_geometries:
        g13 = section_geometries["PY13"]
        g17 = section_geometries["PY17"]
        dr = g17.r0 - g13.r0
        euclid_dist_m = float(np.linalg.norm(dr))
        downstream_sep_m = float(np.dot(dr, 0.5 * (g13.e_x + g17.e_x)))
        azimuth_diff_deg = (g17.transverse_azimuth_deg - g13.transverse_azimuth_deg + 180.0) % 360.0 - 180.0
    else:
        euclid_dist_m = math.nan
        downstream_sep_m = math.nan
        azimuth_diff_deg = math.nan

    rows: list[dict[str, object]] = []
    for sess_id in config.stable_stages:
        k13 = ("PY13", sess_id)
        k17 = ("PY17", sess_id)
        if k13 not in all_scenarios or k17 not in all_scenarios:
            continue

        sc13 = all_scenarios[k13]["E1_linear_bank_zero"]
        sc17 = all_scenarios[k17]["E1_linear_bank_zero"]
        m13 = compute_profile_shape_metrics(sc13.flow)
        m17 = compute_profile_shape_metrics(sc17.flow)

        # Normalized shape difference D_{13,17} on mutually supported normalized interval and on [0, 1]
        Y_grid = np.linspace(0.0, 1.0, 1001, dtype=np.float64)
        u13_norm = np.asarray(sc13.flow.velocity(Y_grid * sc13.wetted_width_m), dtype=np.float64) / m13["mean_velocity_m_s"]
        u17_norm = np.asarray(sc17.flow.velocity(Y_grid * sc17.wetted_width_m), dtype=np.float64) / m17["mean_velocity_m_s"]
        d_full = math.sqrt(float(np.trapezoid((u13_norm - u17_norm) ** 2, Y_grid)))

        ya_mut = max(sc13.observed_y_min_m / sc13.wetted_width_m, sc17.observed_y_min_m / sc17.wetted_width_m)
        yb_mut = min(sc13.observed_y_max_m / sc13.wetted_width_m, sc17.observed_y_max_m / sc17.wetted_width_m)
        in_mut = (Y_grid >= ya_mut) & (Y_grid <= yb_mut)
        if int(np.sum(in_mut)) >= 5 and yb_mut > ya_mut:
            # Normalize each profile by its mean over the mutually observed interval
            u13_m = np.asarray(sc13.flow.velocity(Y_grid[in_mut] * sc13.wetted_width_m), dtype=np.float64)
            u17_m = np.asarray(sc17.flow.velocity(Y_grid[in_mut] * sc17.wetted_width_m), dtype=np.float64)
            m13_mut = float(np.trapezoid(u13_m, Y_grid[in_mut]) / (yb_mut - ya_mut))
            m17_mut = float(np.trapezoid(u17_m, Y_grid[in_mut]) / (yb_mut - ya_mut))
            d_mutual = math.sqrt(
                float(
                    np.trapezoid(((u13_m / m13_mut) - (u17_m / m17_mut)) ** 2, Y_grid[in_mut])
                    / (yb_mut - ya_mut)
                )
            )
        else:
            d_mutual = math.nan

        # Temporal overlap between PY13 and PY17 measurements in this session (Task 2.12.1)
        t13 = [
            (float(rt.transect.time_s[0]), float(rt.transect.time_s[-1]))
            for rt in registered_transects
            if rt.transect.section_id == "PY13"
            and rt.transect.session_id == sess_id
            and accepted_map.get(rt.transect.transect_id, True)
        ]
        t17 = [
            (float(rt.transect.time_s[0]), float(rt.transect.time_s[-1]))
            for rt in registered_transects
            if rt.transect.section_id == "PY17"
            and rt.transect.session_id == sess_id
            and accepted_map.get(rt.transect.transect_id, True)
        ]
        if t13 and t17:
            start_13, end_13 = min(a for a, _ in t13), max(b for _, b in t13)
            start_17, end_17 = min(a for a, _ in t17), max(b for _, b in t17)
            overlap_s = max(0.0, min(end_13, end_17) - max(start_13, start_17))
            overlap_min = overlap_s / 60.0
        else:
            overlap_min = 0.0

        rows.append(
            {
                "session_id": sess_id,
                "section_origin_distance_m": euclid_dist_m,
                "downstream_separation_m": downstream_sep_m,
                "section_azimuth_diff_deg": azimuth_diff_deg,
                "temporal_overlap_minutes": overlap_min,
                "teams_confounded_with_section": True,
                "PY13_wetted_width_m": sc13.wetted_width_m,
                "PY17_wetted_width_m": sc17.wetted_width_m,
                "PY13_mean_depth_m": float(geom_p.loc[k13, "mean_depth_m"]),
                "PY17_mean_depth_m": float(geom_p.loc[k17, "mean_depth_m"]),
                "PY13_upper_U_m_s": m13["mean_velocity_m_s"],
                "PY17_upper_U_m_s": m17["mean_velocity_m_s"],
                "PY13_upper_U_max_m_s": m13["max_velocity_m_s"],
                "PY17_upper_U_max_m_s": m17["max_velocity_m_s"],
                "PY13_asymmetry_Au": m13["asymmetry_index_Au"],
                "PY17_asymmetry_Au": m17["asymmetry_index_Au"],
                "PY13_R_perp": float(diag_p.loc[k13, "R_perp"]),
                "PY17_R_perp": float(diag_p.loc[k17, "R_perp"]),
                "PY13_between_transect_std_m_s": float(boot_p.loc[k13, "median_between_transect_std_ux_m_s"]),
                "PY17_between_transect_std_m_s": float(boot_p.loc[k17, "median_between_transect_std_ux_m_s"]),
                "mutual_normalized_interval_min": ya_mut,
                "mutual_normalized_interval_max": yb_mut,
                "D_13_17_mutual_supported": d_mutual,
                "D_13_17_full_E1": d_full,
            }
        )

    return pd.DataFrame(rows)


def _kinematic_speed_residual(res: NavigationResult, flow: LongitudinalFlow, boat_speed: float) -> float:
    """Verify actual trajectory kinematics |(dx/dt - u(y))^2 + (dy/dt)^2|^{1/2} == V on resampled regular paths.

    Returns math.nan for failed or boundary-assisted trajectories (whose bank-holding segments
    are not evaluated by this interior-path check) rather than a misleading zero residual.
    """
    if (not res.success) or res.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED or res.time.size < 5:
        return math.nan
    uni = res.resample(401)
    dt = np.diff(uni.time)
    if np.any(dt <= 0.0):
        return math.nan
    vx_mid = np.diff(uni.x) / dt
    vy_mid = np.diff(uni.y) / dt
    y_mid = 0.5 * (uni.y[:-1] + uni.y[1:])
    u_mid = np.asarray(flow.velocity(y_mid), dtype=np.float64)
    water_rel_speed = np.hypot(vx_mid - u_mid, vy_mid)
    return float(np.max(np.abs(water_rel_speed - boat_speed)))


def run_phase1_solver_integration_validation(
    all_scenarios: dict[tuple[str, str], dict[str, ReconstructedScenario]],
    config: Phase2Config,
) -> pd.DataFrame:
    """Run Phase 1 longitudinal and Zermelo solvers across empirical scenarios and boat speeds (Section 2.11.7)."""
    boat_speeds = [float(v) for v in config.navigation_validation["boat_speeds_m_s"]]
    target_scenarios = (
        "E0_measured_only",
        "E1_linear_bank_zero",
        "E3_smooth_hermite",
        "E4_clearance_2.0m",
    )

    target_groups = {
        ("PY13", "S3"),
        ("PY13", "S1"),
        ("PY13", "S2"),
        ("PY13", "S2Bis"),
        ("PY17", "S1"),
    }
    rows: list[dict[str, object]] = []
    for (sec_id, sess_id), scen_map in sorted(all_scenarios.items()):
        if (sec_id, sess_id) not in target_groups:
            continue
        for sc_id in target_scenarios:
            if sc_id not in scen_map:
                continue
            sc = scen_map[sc_id]
            fl = sc.flow
            L = fl.river_width

            for V in boat_speeds:
                res_str = solve_straight_trajectory(fl, river_width=L, boat_speed=V)
                res_opt = solve_optimal_longitudinal(fl, river_width=L, boat_speed=V)

                kin_err_str = _kinematic_speed_residual(res_str, fl, V) if res_str.success else math.nan
                kin_err_opt = _kinematic_speed_residual(res_opt, fl, V) if res_opt.success else math.nan

                # Independent 2D Pontryagin-Zermelo ODE shooting verification on a C2 cubic approximation of smooth E3
                zerm_time = math.nan
                zerm_diff = math.nan
                zerm_end_err = math.nan
                zerm_note = ""
                if (
                    res_opt.success
                    and res_opt.status == NavigationStatus.OPTIMAL_REGULAR
                    and sc_id == "E3_smooth_hermite"
                    and sec_id == "PY13"
                    and sess_id == "S1"
                    and abs(V - 2.0) <= 1e-9
                ):
                    # Evaluate smooth E3 profile on a uniform 101-knot C2 cubic spline for blind 1D event-driven DOP853 Zermelo shooting
                    y_unif = np.linspace(0.0, L, 101, dtype=np.float64)
                    u_unif = np.maximum(0.0, np.asarray(fl.velocity(y_unif), dtype=np.float64))
                    fl_unif = EmpiricalLongitudinalFlow(y_unif, u_unif, interpolation="cubic")
                    ro_unif = solve_optimal_longitudinal(fl_unif, river_width=L, boat_speed=V)
                    res_z = solve_zermelo_cross_river(
                        fl_unif,
                        river_width=L,
                        boat_speed=V,
                        n_scan=25,
                    )
                    zerm_note = "C2 cubic spline approximation of E3 (101 uniform knots; blind cross-river Zermelo shooting)"
                    if res_z.success:
                        zerm_time = res_z.crossing_time
                        zerm_diff = abs(res_z.crossing_time - ro_unif.crossing_time)
                        zerm_end_err = res_z.endpoint_error

                rows.append(
                    {
                        "section_id": sec_id,
                        "session_id": sess_id,
                        "scenario_id": sc_id,
                        "domain_width_m": L,
                        "boat_speed_m_s": V,
                        "profile_U_mean_m_s": fl.mean_velocity(),
                        "profile_U_max_m_s": fl.max_velocity(),
                        "profile_U_min_m_s": fl.min_velocity(),
                        "beta_U_over_V": fl.mean_velocity() / V,
                        "straight_status": res_str.status.value,
                        "straight_crossing_time_s": res_str.crossing_time if res_str.success else math.nan,
                        "straight_kinematic_residual_m_s": kin_err_str,
                        "optimal_status": res_opt.status.value,
                        "optimal_crossing_time_s": res_opt.crossing_time if res_opt.success else math.nan,
                        "optimal_normalized_time": res_opt.normalized_time if res_opt.success else math.nan,
                        "optimal_multiplier_q": res_opt.multiplier if res_opt.multiplier is not None else math.nan,
                        "optimality_gap_dimless": res_opt.optimality_gap if res_opt.optimality_gap is not None else math.nan,
                        "optimal_endpoint_error_m": res_opt.endpoint_error if res_opt.success else math.nan,
                        "optimal_kinematic_residual_m_s": kin_err_opt,
                        "max_downstream_excursion_m": float(np.max(res_opt.x)) if (res_opt.success and res_opt.x.size) else math.nan,
                        "min_upstream_excursion_m": float(np.min(res_opt.x)) if (res_opt.success and res_opt.x.size) else math.nan,
                        "zermelo_crossing_time_s": zerm_time,
                        "zermelo_vs_longitudinal_abs_diff_s": zerm_diff,
                        "zermelo_endpoint_error_m": zerm_end_err,
                        "zermelo_profile_note": zerm_note,
                        "requires_unsupported_interior_hold": res_opt.status == NavigationStatus.UNSUPPORTED,
                    }
                )

    return pd.DataFrame(rows)


def run_comparisons_and_validation(
    registered_transects: list[RegisteredTransect],
    accepted_map: dict[str, bool],
    section_geometries: dict[str, SectionGeometry],
    bank_geoms: dict[tuple[str, str], SessionBankGeometry],
    bathy_df: pd.DataFrame,
    geom_df: pd.DataFrame,
    mean_profiles_df: pd.DataFrame,
    long_diag_df: pd.DataFrame,
    boot_sum_df: pd.DataFrame,
    all_scenarios: dict[tuple[str, str], dict[str, ReconstructedScenario]],
    config: Phase2Config,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute Tasks 2.10, 2.11.7, 2.12.1, and Section 3 summary exports."""
    primary_bw = float(config.profiles["transverse_bin_width_m"])
    pub_q = config.published_discharges

    discharge_df = validate_session_discharges(
        registered_transects, accepted_map, bathy_df, geom_df, mean_profiles_df, config
    )
    cross_sec_df = compare_cross_sections_py13_py17(
        registered_transects,
        accepted_map,
        section_geometries,
        all_scenarios,
        geom_df,
        long_diag_df,
        boot_sum_df,
        config,
    )
    nav_val_df = run_phase1_solver_integration_validation(all_scenarios, config)

    mp_up = mean_profiles_df[
        (mean_profiles_df["representation"] == "upper_025_075")
        & (np.isclose(mean_profiles_df["bin_width_m"], primary_bw))
    ].copy()
    geom_p = geom_df[np.isclose(geom_df["bin_width_m"], primary_bw)].set_index(["section_id", "session_id"])
    diag_p = long_diag_df[
        (long_diag_df["representation"] == "upper_025_075")
        & (np.isclose(long_diag_df["bin_width_m"], primary_bw))
    ].set_index(["section_id", "session_id"])
    q_idx = discharge_df.set_index(["section_id", "session_id"])

    fit_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for (sec_id, sess_id), scen_map in sorted(all_scenarios.items()):
        sc_e1 = scen_map["E1_linear_bank_zero"]
        sc_e0 = scen_map["E0_measured_only"]
        metrics_e1 = compute_profile_shape_metrics(sc_e1.flow)
        metrics_e0 = compute_profile_shape_metrics(sc_e0.flow)

        grp_mp = mp_up[(mp_up["section_id"] == sec_id) & (mp_up["session_id"] == sess_id)].sort_values("y_center_m")
        supp = grp_mp[grp_mp["well_supported"]]
        y_supp = supp["y_center_m"].to_numpy(dtype=np.float64)
        u_supp = supp["u_x_mean_m_s"].to_numpy(dtype=np.float64)
        se_supp = supp["u_x_se_m_s"].to_numpy(dtype=np.float64)

        fits_g = fit_analytical_models_to_measured_bins(
            section_id=sec_id,
            session_id=sess_id,
            y_supp=y_supp,
            u_supp=u_supp,
            se_supp=se_supp,
            wetted_width_m=sc_e1.wetted_width_m,
            matched_mean_U=metrics_e1["mean_velocity_m_s"],
        )
        fit_rows.extend(fits_g)

        def _get_rmse(model_id: str, mode: str = "shape_only_matched_U") -> tuple[float, float]:
            for r in fits_g:
                if (
                    r["model_id"] == model_id
                    and r["comparison_mode"] == mode
                    and r["weighting"] == "equal_bin_weights"
                ):
                    return float(r["rmse_m_s"]), float(r.get("exponent_p", math.nan))
            return math.nan, math.nan

        rmse_m1, _ = _get_rmse("M1_uniform")
        rmse_m2, _ = _get_rmse("M2_parabolic")
        rmse_m3, p_star = _get_rmse("M3_generalized")
        rmse_ab, _ = _get_rmse("M3b_asymmetric_beta")

        # Session mean water temperature across accepted transects
        temps = [
            float(rt.transect.metadata["mean_temperature_c"])
            for rt in registered_transects
            if rt.transect.section_id == sec_id
            and rt.transect.session_id == sess_id
            and accepted_map.get(rt.transect.transect_id, True)
            and math.isfinite(float(rt.transect.metadata.get("mean_temperature_c", math.nan)))
        ]
        t_mean = float(np.mean(temps)) if temps else 14.0
        nu = water_kinematic_viscosity_m2_s(t_mean)

        H_mean = float(geom_p.loc[(sec_id, sess_id), "mean_depth_m"])
        area_m2 = float(geom_p.loc[(sec_id, sess_id), "area_reconstructed_m2"])
        u_bulk = float(q_idx.loc[(sec_id, sess_id), "bulk_velocity_m_s"])
        re_H = (abs(u_bulk) * H_mean / nu) if (math.isfinite(u_bulk) and H_mean > 0) else math.nan
        fr = (abs(u_bulk) / math.sqrt(G_STANDARD * H_mean)) if (math.isfinite(u_bulk) and H_mean > 0) else math.nan

        # Includes all mandatory columns from Section 2.10.8 + Section 3 physical parameters
        summary_rows.append(
            {
                "section_id": sec_id,
                "session_id": sess_id,
                "n_accepted_transects": int(q_idx.loc[(sec_id, sess_id), "n_accepted_transects"]),
                "published_discharge_m3_s": pub_q.get(sess_id, math.nan),
                "reported_discharge_m3_s": float(q_idx.loc[(sec_id, sess_id), "reported_discharge_median_m3_s"]),
                "reconstructed_discharge_m3_s": float(q_idx.loc[(sec_id, sess_id), "reconstructed_discharge_profile_product_m3_s"]),
                "wetted_width_m": sc_e1.wetted_width_m,
                "measured_width_m": sc_e0.observed_width_m,
                "mean_depth_m": H_mean,
                "wetted_area_m2": area_m2,
                "bulk_velocity_m_s": u_bulk,
                "upper_mean_velocity_m_s": metrics_e1["mean_velocity_m_s"],
                "upper_max_velocity_m_s": metrics_e1["max_velocity_m_s"],
                "upper_min_velocity_m_s": metrics_e1["min_velocity_m_s"],
                "measured_only_mean_velocity_m_s": metrics_e0["mean_velocity_m_s"],
                "measured_only_min_velocity_m_s": metrics_e0["min_velocity_m_s"],
                "velocity_shape_factor": metrics_e1["shape_factor_Ku"],
                "velocity_cv": metrics_e1["velocity_cv_Cu"],
                "asymmetry_index": metrics_e1["asymmetry_index_Au"],
                "transverse_velocity_ratio": float(diag_p.loc[(sec_id, sess_id), "R_perp"]),
                "max_transverse_shear_s_inv": metrics_e1["max_abs_shear_s_inv"],
                "fitted_exponent_p": p_star,
                "uniform_rmse_m_s": rmse_m1,
                "parabolic_rmse_m_s": rmse_m2,
                "generalized_rmse_m_s": rmse_m3,
                "asymmetric_beta_rmse_m_s": rmse_ab,
                "mean_temperature_c": t_mean,
                "kinematic_viscosity_m2_s": nu,
                "reynolds_number_Re_H": re_H,
                "froude_number_Fr": fr,
            }
        )

    fits_df = pd.DataFrame(fit_rows)
    session_summary_df = pd.DataFrame(summary_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        session_summary_df.to_csv(out_dir / "session_summary.csv", index=False)
        fits_df.to_csv(out_dir / "analytical_profile_fits.csv", index=False)
        discharge_df.to_csv(out_dir / "discharge_validation.csv", index=False)
        cross_sec_df.to_csv(out_dir / "cross_section_comparison.csv", index=False)
        nav_val_df.to_csv(out_dir / "navigation_integration_validation.csv", index=False)

    return session_summary_df, fits_df, discharge_df, cross_sec_df, nav_val_df


def _e1_mean_velocity_from_bins(
    y_supp: NDArray[np.float64],
    u_supp: NDArray[np.float64],
    wetted_width_m: float,
) -> float:
    """Fast exact trapezoidal full-width E1 mean velocity with linear zero-bank continuations."""
    ok = np.isfinite(u_supp)
    if int(np.sum(ok)) < 2:
        return math.nan
    y_v = y_supp[ok]
    u_v = u_supp[ok]
    y_full = np.concatenate([[0.0], y_v, [wetted_width_m]])
    u_full = np.concatenate([[0.0], u_v, [0.0]])
    return float(np.trapezoid(u_full, y_full) / wetted_width_m)


def _beta_shape_from_logs(
    log_Y: NDArray[np.float64],
    log_1mY: NDArray[np.float64],
    a: float,
    b: float,
) -> NDArray[np.float64]:
    """Evaluate normalized Beta basis phi(Y; a, b) = Y^a (1 - Y)^b / B(a+1, b+1) from precomputed logs."""
    return np.exp(-float(betaln(a + 1.0, b + 1.0)) + a * log_Y + b * log_1mY)


def _sample_chronological_block_indices(
    n_tr: int,
    block_size: int,
    rng: np.random.Generator,
) -> NDArray[np.intp]:
    """Draw n_tr transect indices using chronological non-overlapping blocks of size block_size."""
    if block_size <= 1 or n_tr <= block_size:
        return rng.integers(0, n_tr, size=n_tr)
    blocks = [np.arange(s, min(s + block_size, n_tr)) for s in range(0, n_tr, block_size)]
    n_blk = len(blocks)
    n_draw = int(math.ceil(n_tr / block_size))
    chosen = rng.integers(0, n_blk, size=n_draw)
    cat = np.concatenate([blocks[int(c)] for c in chosen])
    while cat.size < n_tr:
        cat = np.concatenate([cat, blocks[int(rng.integers(0, n_blk))]])
    return cat[:n_tr]


def _fit_m3_and_m3b_fast(
    Y_b: NDArray[np.float64],
    u_b: NDArray[np.float64],
    U_matched: float,
    *,
    p_init: float = 0.25,
    ab_init: tuple[float, float] = (0.4, 0.15),
) -> dict[str, float]:
    """Fit M3 (symmetric) and M3b (asymmetric Beta) in both matched-U and best-fit modes.

    Uses precomputed log(Y), log(1 - Y) and closed-form optimal scale U*(a, b) = (phi . u) / (phi . phi)
    for fast, exact profile-likelihood optimization across 1,000+ bootstrap replicates.
    """
    log_Y = np.log(Y_b)
    log_1mY = np.log(1.0 - Y_b)
    log_prod = log_Y + log_1mY

    def _phi_sym(p: float) -> NDArray[np.float64]:
        return np.exp(-float(betaln(p + 1.0, p + 1.0)) + p * log_prod)

    # 1. M3 shape-only (fixed U_matched)
    opt_p = minimize_scalar(
        lambda p: float(np.mean((U_matched * _phi_sym(float(p)) - u_b) ** 2)),
        bounds=(0.01, 5.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    p_sh = float(opt_p.x)

    # 2. M3 best-fit (exact profile scale U*(p) for each trial p)
    def _m3_best_obj(p: float) -> float:
        phi = _phi_sym(float(p))
        u_opt = float(np.clip(np.dot(phi, u_b) / max(float(np.dot(phi, phi)), 1e-15), 0.01, 5.0))
        return float(np.mean((u_opt * phi - u_b) ** 2))

    opt_p_bf = minimize_scalar(
        _m3_best_obj,
        bounds=(0.01, 5.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    p_bf = float(opt_p_bf.x)
    phi_bf = _phi_sym(p_bf)
    u_m3_bf = float(np.clip(np.dot(phi_bf, u_b) / max(float(np.dot(phi_bf, phi_bf)), 1e-15), 0.01, 5.0))

    # 3. M3b asymmetric Beta shape-only (fixed U_matched)
    res_ab_sh = least_squares(
        lambda prm: U_matched * _beta_shape_from_logs(log_Y, log_1mY, float(prm[0]), float(prm[1])) - u_b,
        x0=np.array([ab_init[0], ab_init[1]], dtype=np.float64),
        bounds=([0.01, 0.01], [6.0, 6.0]),
        xtol=1e-6,
        ftol=1e-6,
        max_nfev=60,
    )
    a_sh, b_sh = float(res_ab_sh.x[0]), float(res_ab_sh.x[1])

    # 4. M3b asymmetric Beta best-fit (exact profile scale U*(a, b))
    def _ab_best_res(prm: NDArray[np.float64]) -> NDArray[np.float64]:
        phi = _beta_shape_from_logs(log_Y, log_1mY, float(prm[0]), float(prm[1]))
        u_opt = float(np.clip(np.dot(phi, u_b) / max(float(np.dot(phi, phi)), 1e-15), 0.01, 5.0))
        return u_opt * phi - u_b

    res_ab_bf = least_squares(
        _ab_best_res,
        x0=np.array([a_sh, b_sh], dtype=np.float64),
        bounds=([0.01, 0.01], [6.0, 6.0]),
        xtol=1e-6,
        ftol=1e-6,
        max_nfev=60,
    )
    a_bf, b_bf = float(res_ab_bf.x[0]), float(res_ab_bf.x[1])
    phi_ab_bf = _beta_shape_from_logs(log_Y, log_1mY, a_bf, b_bf)
    u_ab_bf = float(np.clip(np.dot(phi_ab_bf, u_b) / max(float(np.dot(phi_ab_bf, phi_ab_bf)), 1e-15), 0.01, 5.0))

    return {
        "p_shape": p_sh,
        "u_m3_best": u_m3_bf,
        "p_best": p_bf,
        "a_shape": a_sh,
        "b_shape": b_sh,
        "ymax_shape": a_sh / (a_sh + b_sh),
        "u_ab_best": u_ab_bf,
        "a_best": a_bf,
        "b_best": b_bf,
        "ymax_best": a_bf / (a_bf + b_bf),
    }


def _extract_stage_transect_matrix(
    tb_primary: pd.DataFrame,
    mp_primary: pd.DataFrame,
    sec_id: str,
    stage_id: str,
    wetted_width_m: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return (y_supp, Y_supp, u_mean_supp, ux_tr_mat[n_tr_chrono, n_supp]) for one (section, stage)."""
    mp_g = (
        mp_primary.loc[(mp_primary["section_id"] == sec_id) & (mp_primary["session_id"] == stage_id)]
        .sort_values(by="bin_idx")
        .reset_index(drop=True)
    )
    supp = mp_g.loc[mp_g["well_supported"]].reset_index(drop=True)
    tb_g = tb_primary.loc[(tb_primary["section_id"] == sec_id) & (tb_primary["session_id"] == stage_id)]

    y_supp = supp["y_center_m"].to_numpy(dtype=np.float64)
    Y_supp = np.clip(y_supp / wetted_width_m, 1e-6, 1.0 - 1e-6)
    u_mean_supp = supp["u_x_mean_m_s"].to_numpy(dtype=np.float64)
    supp_bins = supp["bin_idx"].to_numpy(dtype=np.int32)
    bin_to_col = {int(b): j for j, b in enumerate(supp_bins)}

    tr_ids, _ = sort_transect_ids_chronologically(tb_g)
    tr_to_row = {tid: i for i, tid in enumerate(tr_ids)}
    ux_mat = np.full((len(tr_ids), supp_bins.size), math.nan, dtype=np.float64)

    for row in tb_g.to_dict("records"):
        b_id = int(row["bin_idx"])
        col = bin_to_col.get(b_id)
        if col is not None:
            i_row = tr_to_row[str(row["transect_id"])]
            ux_mat[i_row, col] = float(row["u_x_median_m_s"])

    return y_supp, Y_supp, u_mean_supp, ux_mat


def run_section_8_4_validation(
    tr_binned_df: pd.DataFrame,
    mean_profiles_df: pd.DataFrame,
    bank_geoms: dict[tuple[str, str], SessionBankGeometry],
    config: Phase2Config,
    out_dir: Path | None = None,
    n_bootstrap: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute Section 8.4 validation across all stable hydraulic stages.

    Methodological scope note: well-supported spatial bins and stage bank geometries are conditioned
    on the full stage dataset; blocked cross-validation therefore evaluates profile-model fitting
    conditional on fixed river geometry and spatial support rather than re-estimating bank geometry
    inside every fold.

    Outputs:
      1. Chronological K-fold blocked cross-validation (out-of-sample vs in-sample RMSE) for M1, M2, M3, M3b.
      2. Bootstrap uncertainty (95% CIs, block=1 and block=2) in a, b, Y_max = a/(a+b), and symmetric p,
         plus direct bootstrap difference CIs (S2Bis - S3) exported when out_dir is provided.
      3. Shared-shape normalized asymmetric Beta model u_s(y) = U_s / B(a+1, b+1) * Y^a (1 - Y)^b
         compared fairly on the EXACT SAME held-out validation blocks as the stage-specific models
         (retaining K=5 for well-sampled stages and K=2 for low-sample stages), evaluated both
         including and excluding low-sample stages (n_tr < low_sample_transect_threshold), with
         block-1 and block-2 shared-shape bootstrap CIs and leave-one-stage-out (LOSO) RMSE.
    """
    import warnings

    sec84_cfg = config.section_8_4
    n_boot = int(sec84_cfg.get("bootstrap_replicates", 1000)) if n_bootstrap is None else int(n_bootstrap)
    low_sample_thr = int(sec84_cfg.get("low_sample_transect_threshold", 10))

    primary_bw = float(config.profiles["transverse_bin_width_m"])
    conf_lvl = float(config.uncertainty["confidence_level"])
    base_seed = int(config.seed)
    alpha = 0.5 * (1.0 - conf_lvl)
    q_lo, q_hi = 100.0 * alpha, 100.0 * (1.0 - alpha)

    mp_p = mean_profiles_df.loc[
        (mean_profiles_df["representation"] == "upper_025_075")
        & (np.isclose(mean_profiles_df["bin_width_m"], primary_bw))
    ].copy()
    tb_p = tr_binned_df.loc[
        (tr_binned_df["representation"] == "upper_025_075")
        & (np.isclose(tr_binned_df["bin_width_m"], primary_bw))
    ].copy()

    cv_rows: list[dict[str, object]] = []
    unc_rows: list[dict[str, object]] = []
    shared_rows: list[dict[str, object]] = []
    diff_ci_rows: list[dict[str, object]] = []

    section_stage_data: dict[str, list[dict[str, Any]]] = {}
    stage_cv_lookup: dict[tuple[str, str, str], tuple[float, float, int]] = {}
    stage_boot_reps: dict[tuple[str, str, int], dict[str, NDArray[np.float64]]] = {}

    stable_order = list(config.stable_stages)
    ordered_keys = [
        (sec, stg)
        for sec in config.sections
        for stg in stable_order
        if (sec, stg) in bank_geoms
    ]

    for g_idx, (sec_id, stage_id) in enumerate(ordered_keys):
        L_riv = bank_geoms[(sec_id, stage_id)].wetted_width_m
        y_supp, Y_supp, u_full, ux_mat = _extract_stage_transect_matrix(
            tb_p, mp_p, sec_id, stage_id, L_riv
        )
        n_tr = ux_mat.shape[0]
        if n_tr < 4 or y_supp.size < 5:
            continue

        U_e1_full = _e1_mean_velocity_from_bins(y_supp, u_full, L_riv)
        full_fit = _fit_m3_and_m3b_fast(Y_supp, u_full, U_e1_full)

        # In-sample predictions on full stage mean
        phi_parab = 6.0 * Y_supp * (1.0 - Y_supp)
        u_m1_bf_full = float(np.mean(u_full))
        u_m2_bf_full = float(np.dot(phi_parab, u_full) / np.dot(phi_parab, phi_parab))
        insample_preds: dict[tuple[str, str], NDArray[np.float64]] = {
            ("M1_uniform", "shape_only_matched_U"): np.full_like(Y_supp, U_e1_full),
            ("M1_uniform", "best_fit_scale_and_shape"): np.full_like(Y_supp, u_m1_bf_full),
            ("M2_parabolic", "shape_only_matched_U"): U_e1_full * phi_parab,
            ("M2_parabolic", "best_fit_scale_and_shape"): u_m2_bf_full * phi_parab,
            ("M3_generalized", "shape_only_matched_U"): _eval_generalized_m3(Y_supp, U_e1_full, full_fit["p_shape"]),
            ("M3_generalized", "best_fit_scale_and_shape"): _eval_generalized_m3(Y_supp, full_fit["u_m3_best"], full_fit["p_best"]),
            ("M3b_asymmetric_beta", "shape_only_matched_U"): _eval_asymmetric_beta(Y_supp, U_e1_full, full_fit["a_shape"], full_fit["b_shape"]),
            ("M3b_asymmetric_beta", "best_fit_scale_and_shape"): _eval_asymmetric_beta(Y_supp, full_fit["u_ab_best"], full_fit["a_best"], full_fit["b_best"]),
        }

        # 1. Chronological K-fold blocked cross-validation across transects
        k_folds = min(5, max(2, n_tr // 2))
        blocks = np.array_split(np.arange(n_tr), k_folds)
        block_sq_errs: dict[tuple[str, str], list[float]] = {k: [] for k in insample_preds}
        transect_sq_errs: dict[tuple[str, str], list[float]] = {k: [] for k in insample_preds}

        for val_idx in blocks:
            train_mask = np.ones(n_tr, dtype=bool)
            train_mask[val_idx] = False
            tr_train = ux_mat[train_mask]
            tr_val = ux_mat[val_idx]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                u_tr = np.nanmean(tr_train, axis=0)
                u_va = np.nanmean(tr_val, axis=0)

            ok_tr = np.isfinite(u_tr)
            ok_va = np.isfinite(u_va)
            if int(np.sum(ok_tr)) < 5 or int(np.sum(ok_va)) < 3:
                continue

            U_tr = _e1_mean_velocity_from_bins(y_supp[ok_tr], u_tr[ok_tr], L_riv)
            f_tr = _fit_m3_and_m3b_fast(
                Y_supp[ok_tr],
                u_tr[ok_tr],
                U_tr,
                p_init=full_fit["p_shape"],
                ab_init=(full_fit["a_shape"], full_fit["b_shape"]),
            )
            phi_tr = 6.0 * Y_supp[ok_tr] * (1.0 - Y_supp[ok_tr])
            u_m1_tr = float(np.mean(u_tr[ok_tr]))
            u_m2_tr = float(np.dot(phi_tr, u_tr[ok_tr]) / np.dot(phi_tr, phi_tr))

            fold_preds: dict[tuple[str, str], NDArray[np.float64]] = {
                ("M1_uniform", "shape_only_matched_U"): np.full_like(Y_supp, U_tr),
                ("M1_uniform", "best_fit_scale_and_shape"): np.full_like(Y_supp, u_m1_tr),
                ("M2_parabolic", "shape_only_matched_U"): U_tr * phi_parab,
                ("M2_parabolic", "best_fit_scale_and_shape"): u_m2_tr * phi_parab,
                ("M3_generalized", "shape_only_matched_U"): _eval_generalized_m3(Y_supp, U_tr, f_tr["p_shape"]),
                ("M3_generalized", "best_fit_scale_and_shape"): _eval_generalized_m3(Y_supp, f_tr["u_m3_best"], f_tr["p_best"]),
                ("M3b_asymmetric_beta", "shape_only_matched_U"): _eval_asymmetric_beta(Y_supp, U_tr, f_tr["a_shape"], f_tr["b_shape"]),
                ("M3b_asymmetric_beta", "best_fit_scale_and_shape"): _eval_asymmetric_beta(Y_supp, f_tr["u_ab_best"], f_tr["a_best"], f_tr["b_best"]),
            }

            for key, pred_all in fold_preds.items():
                block_sq_errs[key].extend(((pred_all[ok_va] - u_va[ok_va]) ** 2).tolist())
                diff_tr = tr_val - pred_all[None, :]
                fin_tr = np.isfinite(diff_tr)
                if np.any(fin_tr):
                    transect_sq_errs[key].extend((diff_tr[fin_tr] ** 2).tolist())

        for (model_id, mode), pred_in in insample_preds.items():
            in_rmse = float(np.sqrt(np.mean((pred_in - u_full) ** 2)))
            cv_blk_rmse = math.sqrt(float(np.mean(block_sq_errs[(model_id, mode)]))) if block_sq_errs[(model_id, mode)] else math.nan
            cv_tr_rmse = math.sqrt(float(np.mean(transect_sq_errs[(model_id, mode)]))) if transect_sq_errs[(model_id, mode)] else math.nan
            cv_rows.append(
                {
                    "section_id": sec_id,
                    "session_id": stage_id,
                    "n_accepted_transects": n_tr,
                    "low_sample_stage": bool(n_tr < low_sample_thr),
                    "n_cv_blocks": k_folds,
                    "model_id": model_id,
                    "comparison_mode": mode,
                    "reference_empirical_U_m_s": U_e1_full,
                    "insample_rmse_m_s": in_rmse,
                    "blocked_cv_block_mean_rmse_m_s": cv_blk_rmse,
                    "blocked_cv_block_mean_nrmse": cv_blk_rmse / U_e1_full,
                    "blocked_cv_individual_transect_rmse_m_s": cv_tr_rmse,
                    "cv_minus_insample_rmse_m_s": cv_blk_rmse - in_rmse,
                }
            )
            if model_id == "M3b_asymmetric_beta":
                stage_cv_lookup[(sec_id, stage_id, mode)] = (in_rmse, cv_blk_rmse, k_folds)

        # 2. Bootstrap uncertainty in exponents a, b, Y_max, and symmetric p (block=1 and block=2)
        for blk_sz, seed_off in ((1, 503), (2, 709)):
            boot = bootstrap_transect_profiles(
                ux_mat,
                n_replicates=n_boot,
                confidence_level=conf_lvl,
                seed=base_seed + seed_off + 31 * (g_idx + 1),
                block_size=blk_sz,
            )
            bux = boot["boot_ux"]
            p_sh_arr = np.full(n_boot, math.nan)
            a_sh_arr = np.full(n_boot, math.nan)
            b_sh_arr = np.full(n_boot, math.nan)
            ym_sh_arr = np.full(n_boot, math.nan)
            a_bf_arr = np.full(n_boot, math.nan)
            b_bf_arr = np.full(n_boot, math.nan)
            ym_bf_arr = np.full(n_boot, math.nan)

            for r in range(n_boot):
                u_r = bux[r]
                ok_r = np.isfinite(u_r)
                if int(np.sum(ok_r)) < 5:
                    continue
                U_r = _e1_mean_velocity_from_bins(y_supp[ok_r], u_r[ok_r], L_riv)
                fr = _fit_m3_and_m3b_fast(
                    Y_supp[ok_r],
                    u_r[ok_r],
                    U_r,
                    p_init=full_fit["p_shape"],
                    ab_init=(full_fit["a_shape"], full_fit["b_shape"]),
                )
                p_sh_arr[r] = fr["p_shape"]
                a_sh_arr[r] = fr["a_shape"]
                b_sh_arr[r] = fr["b_shape"]
                ym_sh_arr[r] = fr["ymax_shape"]
                a_bf_arr[r] = fr["a_best"]
                b_bf_arr[r] = fr["b_best"]
                ym_bf_arr[r] = fr["ymax_best"]

            stage_boot_reps[(sec_id, stage_id, blk_sz)] = {
                "a_shape": a_sh_arr,
                "b_shape": b_sh_arr,
                "Y_max_shape": ym_sh_arr,
                "p_shape": p_sh_arr,
            }

            def _stats(arr: NDArray[np.float64]) -> tuple[float, float, float]:
                fin = arr[np.isfinite(arr)]
                if fin.size < 5:
                    return math.nan, math.nan, math.nan
                lo, hi = np.percentile(fin, [q_lo, q_hi])
                return float(np.std(fin, ddof=1)), float(lo), float(hi)

            p_sd, p_lo, p_hi = _stats(p_sh_arr)
            ash_sd, ash_lo, ash_hi = _stats(a_sh_arr)
            bsh_sd, bsh_lo, bsh_hi = _stats(b_sh_arr)
            ysh_sd, ysh_lo, ysh_hi = _stats(ym_sh_arr)
            abf_sd, abf_lo, abf_hi = _stats(a_bf_arr)
            bbf_sd, bbf_lo, bbf_hi = _stats(b_bf_arr)
            ybf_sd, ybf_lo, ybf_hi = _stats(ym_bf_arr)

            unc_rows.append(
                {
                    "section_id": sec_id,
                    "session_id": stage_id,
                    "n_accepted_transects": n_tr,
                    "low_sample_stage": bool(n_tr < low_sample_thr),
                    "bootstrap_block_size": blk_sz,
                    "bootstrap_replicates": n_boot,
                    "p_shape_est": full_fit["p_shape"],
                    "p_shape_se": p_sd,
                    "p_shape_ci_low": p_lo,
                    "p_shape_ci_high": p_hi,
                    "a_shape_est": full_fit["a_shape"],
                    "a_shape_se": ash_sd,
                    "a_shape_ci_low": ash_lo,
                    "a_shape_ci_high": ash_hi,
                    "b_shape_est": full_fit["b_shape"],
                    "b_shape_se": bsh_sd,
                    "b_shape_ci_low": bsh_lo,
                    "b_shape_ci_high": bsh_hi,
                    "Y_max_shape_est": full_fit["ymax_shape"],
                    "Y_max_shape_se": ysh_sd,
                    "Y_max_shape_ci_low": ysh_lo,
                    "Y_max_shape_ci_high": ysh_hi,
                    "a_best_est": full_fit["a_best"],
                    "a_best_se": abf_sd,
                    "a_best_ci_low": abf_lo,
                    "a_best_ci_high": abf_hi,
                    "b_best_est": full_fit["b_best"],
                    "b_best_se": bbf_sd,
                    "b_best_ci_low": bbf_lo,
                    "b_best_ci_high": bbf_hi,
                    "Y_max_best_est": full_fit["ymax_best"],
                    "Y_max_best_se": ybf_sd,
                    "Y_max_best_ci_low": ybf_lo,
                    "Y_max_best_ci_high": ybf_hi,
                }
            )

        section_stage_data.setdefault(sec_id, []).append(
            {
                "stage_id": stage_id,
                "n_tr": n_tr,
                "low_sample": bool(n_tr < low_sample_thr),
                "L_riv": L_riv,
                "y_supp": y_supp,
                "Y_supp": Y_supp,
                "u_full": u_full,
                "U_e1_full": U_e1_full,
                "ux_mat": ux_mat,
                "cv_blocks": blocks,
                "full_fit": full_fit,
            }
        )

    # Direct bootstrap difference CIs between low-flow (S3) and high-flow (S2Bis) extremes (Section 5)
    for sec_id, stg_list in sorted(section_stage_data.items()):
        stage_ids_present = {str(d["stage_id"]): d for d in stg_list}
        if "S3" in stage_ids_present and "S2Bis" in stage_ids_present:
            d_lo, d_hi = stage_ids_present["S3"], stage_ids_present["S2Bis"]
            for blk_sz in (1, 2):
                r_lo = stage_boot_reps.get((sec_id, "S3", blk_sz))
                r_hi = stage_boot_reps.get((sec_id, "S2Bis", blk_sz))
                if r_lo is None or r_hi is None:
                    continue
                for prm_name, est_key in (("a_shape", "a_shape"), ("b_shape", "b_shape"), ("Y_max_shape", "ymax_shape")):
                    diffs = r_hi[prm_name] - r_lo[prm_name]
                    fin = diffs[np.isfinite(diffs)]
                    if fin.size >= 5:
                        ci_l, ci_h = np.percentile(fin, [q_lo, q_hi])
                        est_diff = float(d_hi["full_fit"][est_key] - d_lo["full_fit"][est_key])
                        diff_ci_rows.append(
                            {
                                "section_id": sec_id,
                                "contrast": "S2Bis_minus_S3",
                                "parameter": prm_name,
                                "bootstrap_block_size": blk_sz,
                                "bootstrap_replicates": n_boot,
                                "point_difference": est_diff,
                                "boot_se": float(np.std(fin, ddof=1)),
                                "ci_low": float(ci_l),
                                "ci_high": float(ci_h),
                                "excludes_zero_95pct": bool((ci_l > 0.0) or (ci_h < 0.0)),
                            }
                        )

    # 3. Shared-shape normalized asymmetric Beta model across stages per cross section
    def _fit_shared_ab_matched_u(
        stage_items: list[tuple[NDArray[np.float64], NDArray[np.float64], float]],
        x0: tuple[float, float] = (0.4, 0.15),
    ) -> tuple[float, float]:
        precomp = [
            (np.log(Y_s), np.log(1.0 - Y_s), u_s, U_s, U_s * math.sqrt(Y_s.size))
            for Y_s, u_s, U_s in stage_items
        ]

        def _res(prm: NDArray[np.float64]) -> NDArray[np.float64]:
            a_v, b_v = float(prm[0]), float(prm[1])
            log_norm = -float(betaln(a_v + 1.0, b_v + 1.0))
            parts = [
                (U_s * np.exp(log_norm + a_v * lY + b_v * l1mY) - u_s) / denom
                for lY, l1mY, u_s, U_s, denom in precomp
            ]
            return np.concatenate(parts)

        fit = least_squares(
            _res,
            x0=np.array([x0[0], x0[1]], dtype=np.float64),
            bounds=([0.01, 0.01], [6.0, 6.0]),
            xtol=1e-6,
            ftol=1e-6,
            max_nfev=80,
        )
        return float(fit.x[0]), float(fit.x[1])

    def _fit_shared_ab_best_scales(
        stage_items: list[tuple[NDArray[np.float64], NDArray[np.float64], float]],
        x0_ab: tuple[float, float],
    ) -> tuple[float, float, list[float]]:
        """Profile-likelihood shared-shape fit using exact closed-form optimal stage scales U_s*(a, b)."""
        precomp = [
            (np.log(Y_s), np.log(1.0 - Y_s), u_s, U_ref_s * math.sqrt(Y_s.size))
            for Y_s, u_s, U_ref_s in stage_items
        ]

        def _res(prm: NDArray[np.float64]) -> NDArray[np.float64]:
            a_v, b_v = float(prm[0]), float(prm[1])
            log_norm = -float(betaln(a_v + 1.0, b_v + 1.0))
            parts = []
            for lY, l1mY, u_s, denom in precomp:
                phi = np.exp(log_norm + a_v * lY + b_v * l1mY)
                u_sc = float(np.clip(np.dot(phi, u_s) / max(float(np.dot(phi, phi)), 1e-15), 0.01, 5.0))
                parts.append((u_sc * phi - u_s) / denom)
            return np.concatenate(parts)

        fit = least_squares(
            _res,
            x0=np.array([x0_ab[0], x0_ab[1]], dtype=np.float64),
            bounds=([0.01, 0.01], [6.0, 6.0]),
            xtol=1e-6,
            ftol=1e-6,
            max_nfev=80,
        )
        a_opt, b_opt = float(fit.x[0]), float(fit.x[1])
        log_norm = -float(betaln(a_opt + 1.0, b_opt + 1.0))
        scales: list[float] = []
        for lY, l1mY, u_s, _ in precomp:
            phi = np.exp(log_norm + a_opt * lY + b_opt * l1mY)
            scales.append(float(np.clip(np.dot(phi, u_s) / max(float(np.dot(phi, phi)), 1e-15), 0.01, 5.0)))
        return a_opt, b_opt, scales

    for sec_idx, (sec_id, all_stg_list) in enumerate(sorted(section_stage_data.items())):
        if len(all_stg_list) < 2:
            continue

        # Run pooled analysis on all stable stages AND (if any low-sample stage exists) excluding low-sample stages
        stage_subsets: list[tuple[str, list[dict[str, Any]]]] = [("all_stable_stages", all_stg_list)]
        well_only = [d for d in all_stg_list if not d["low_sample"]]
        if 2 <= len(well_only) < len(all_stg_list):
            stage_subsets.append(("well_sampled_stages_excl_low_n", well_only))

        for sub_idx, (subset_name, stg_list) in enumerate(stage_subsets):
            full_items = [(d["Y_supp"], d["u_full"], d["U_e1_full"]) for d in stg_list]
            a_sh_glob, b_sh_glob = _fit_shared_ab_matched_u(full_items)
            a_bf_glob, b_bf_glob, u_bf_scales = _fit_shared_ab_best_scales(full_items, (a_sh_glob, b_sh_glob))

            # Stratified bootstrap for BOTH block_size=1 and chronological block_size=2 on shared (a, b, Y_max)
            sh_cis: dict[int, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = {}
            for blk_sz, blk_off in ((1, 911), (2, 1301)):
                rng_sh = np.random.default_rng(base_seed + blk_off + 37 * sec_idx + 11 * sub_idx)
                sh_a_reps = np.full(n_boot, math.nan)
                sh_b_reps = np.full(n_boot, math.nan)
                sh_ym_reps = np.full(n_boot, math.nan)
                for r in range(n_boot):
                    rep_items: list[tuple[NDArray[np.float64], NDArray[np.float64], float]] = []
                    for d in stg_list:
                        mat = d["ux_mat"]
                        idx_r = _sample_chronological_block_indices(mat.shape[0], blk_sz, rng_sh)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            u_r = np.nanmean(mat[idx_r], axis=0)
                        ok_r = np.isfinite(u_r)
                        if int(np.sum(ok_r)) >= 5:
                            U_r = _e1_mean_velocity_from_bins(d["y_supp"][ok_r], u_r[ok_r], d["L_riv"])
                            rep_items.append((d["Y_supp"][ok_r], u_r[ok_r], U_r))
                    if len(rep_items) == len(stg_list):
                        ar, br = _fit_shared_ab_matched_u(rep_items, x0=(a_sh_glob, b_sh_glob))
                        sh_a_reps[r] = ar
                        sh_b_reps[r] = br
                        sh_ym_reps[r] = ar / (ar + br)
                sh_cis[blk_sz] = (
                    np.nanpercentile(sh_a_reps, [q_lo, q_hi]),
                    np.nanpercentile(sh_b_reps, [q_lo, q_hi]),
                    np.nanpercentile(sh_ym_reps, [q_lo, q_hi]),
                )

            a_ci_b1, b_ci_b1, ym_ci_b1 = sh_cis[1]
            a_ci_b2, b_ci_b2, ym_ci_b2 = sh_cis[2]

            # FAIR per-stage / per-fold cross-validation:
            # For each target stage s and EVERY validation block k in stage s's own folds (K=5 for well-sampled
            # stages, K=2 for low-sample stages), train the shared-shape model on stage s's remaining training
            # transects PLUS all transects from the other stages in the subset, then evaluate on the EXACT SAME
            # held-out block k used for stage-specific CV.
            sh_cv_sq: dict[tuple[str, str], list[float]] = {
                (d["stage_id"], mode): []
                for d in stg_list
                for mode in ("shape_only_matched_U", "best_fit_scale_and_shape")
            }
            loso_results: dict[tuple[str, str], tuple[float, float, float]] = {}

            for idx_t, d_t in enumerate(stg_list):
                stg_id_t = str(d_t["stage_id"])
                mat_t = d_t["ux_mat"]
                n_tr_t = mat_t.shape[0]

                # 3a. Per-fold fair CV matching stage-specific held-out blocks identically
                for val_idx in d_t["cv_blocks"]:
                    tr_mask = np.ones(n_tr_t, dtype=bool)
                    tr_mask[val_idx] = False
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        u_tr = np.nanmean(mat_t[tr_mask], axis=0)
                        u_va = np.nanmean(mat_t[val_idx], axis=0)
                    ok_tr = np.isfinite(u_tr)
                    ok_va = np.isfinite(u_va)
                    if int(np.sum(ok_tr)) < 5 or int(np.sum(ok_va)) < 3:
                        continue
                    U_tr = _e1_mean_velocity_from_bins(d_t["y_supp"][ok_tr], u_tr[ok_tr], d_t["L_riv"])

                    train_items_tk: list[tuple[NDArray[np.float64], NDArray[np.float64], float]] = []
                    for idx_s, d_s in enumerate(stg_list):
                        if idx_s == idx_t:
                            train_items_tk.append((d_t["Y_supp"][ok_tr], u_tr[ok_tr], U_tr))
                        else:
                            train_items_tk.append((d_s["Y_supp"], d_s["u_full"], d_s["U_e1_full"]))

                    a_k_sh, b_k_sh = _fit_shared_ab_matched_u(train_items_tk, x0=(a_sh_glob, b_sh_glob))
                    a_k_bf, b_k_bf, u_k_scales = _fit_shared_ab_best_scales(train_items_tk, (a_k_sh, b_k_sh))

                    pred_sh = _eval_asymmetric_beta(d_t["Y_supp"][ok_va], U_tr, a_k_sh, b_k_sh)
                    pred_bf = _eval_asymmetric_beta(d_t["Y_supp"][ok_va], u_k_scales[idx_t], a_k_bf, b_k_bf)
                    sh_cv_sq[(stg_id_t, "shape_only_matched_U")].extend(((pred_sh - u_va[ok_va]) ** 2).tolist())
                    sh_cv_sq[(stg_id_t, "best_fit_scale_and_shape")].extend(((pred_bf - u_va[ok_va]) ** 2).tolist())

                # 3b. Leave-one-stage-out (LOSO) generalization to an unseen discharge regime
                other_items = [
                    (d_s["Y_supp"], d_s["u_full"], d_s["U_e1_full"])
                    for idx_s, d_s in enumerate(stg_list)
                    if idx_s != idx_t
                ]
                a_lo_sh, b_lo_sh = _fit_shared_ab_matched_u(other_items, x0=(a_sh_glob, b_sh_glob))
                pred_lo_sh = _eval_asymmetric_beta(d_t["Y_supp"], d_t["U_e1_full"], a_lo_sh, b_lo_sh)
                rmse_lo_sh = float(np.sqrt(np.mean((pred_lo_sh - d_t["u_full"]) ** 2)))
                loso_results[(stg_id_t, "shape_only_matched_U")] = (a_lo_sh, b_lo_sh, rmse_lo_sh)

                a_lo_bf, b_lo_bf, _ = _fit_shared_ab_best_scales(other_items, (a_lo_sh, b_lo_sh))
                phi_lo_bf = _eval_asymmetric_beta(d_t["Y_supp"], 1.0, a_lo_bf, b_lo_bf)
                u_sc_lo = float(np.clip(np.dot(phi_lo_bf, d_t["u_full"]) / max(float(np.dot(phi_lo_bf, phi_lo_bf)), 1e-15), 0.01, 5.0))
                rmse_lo_bf = float(np.sqrt(np.mean((u_sc_lo * phi_lo_bf - d_t["u_full"]) ** 2)))
                loso_results[(stg_id_t, "best_fit_scale_and_shape")] = (a_lo_bf, b_lo_bf, rmse_lo_bf)

            # Record per-stage and pooled comparison rows
            for mode, a_g, b_g, scales_g in (
                ("shape_only_matched_U", a_sh_glob, b_sh_glob, [d["U_e1_full"] for d in stg_list]),
                ("best_fit_scale_and_shape", a_bf_glob, b_bf_glob, u_bf_scales),
            ):
                stage_in_spec_list: list[float] = []
                stage_cv_spec_list: list[float] = []
                stage_in_sh_list: list[float] = []
                stage_cv_sh_list: list[float] = []
                stage_loso_list: list[float] = []

                for idx_s, d in enumerate(stg_list):
                    stg_id = str(d["stage_id"])
                    pred_g = _eval_asymmetric_beta(d["Y_supp"], scales_g[idx_s], a_g, b_g)
                    in_sh = float(np.sqrt(np.mean((pred_g - d["u_full"]) ** 2)))
                    cv_sh = math.sqrt(float(np.mean(sh_cv_sq[(stg_id, mode)]))) if sh_cv_sq[(stg_id, mode)] else math.nan
                    in_spec, cv_spec, n_folds_s = stage_cv_lookup.get((sec_id, stg_id, mode), (math.nan, math.nan, 0))
                    a_lo, b_lo, rmse_lo = loso_results[(stg_id, mode)]

                    stage_in_spec_list.append(in_spec)
                    stage_cv_spec_list.append(cv_spec)
                    stage_in_sh_list.append(in_sh)
                    stage_cv_sh_list.append(cv_sh)
                    stage_loso_list.append(rmse_lo)

                    ff = d["full_fit"]
                    a_spec = ff["a_shape"] if mode == "shape_only_matched_U" else ff["a_best"]
                    b_spec = ff["b_shape"] if mode == "shape_only_matched_U" else ff["b_best"]

                    shared_rows.append(
                        {
                            "section_id": sec_id,
                            "stage_subset": subset_name,
                            "session_id": stg_id,
                            "n_accepted_transects": d["n_tr"],
                            "low_sample_stage": d["low_sample"],
                            "n_cv_blocks_evaluated": n_folds_s,
                            "comparison_mode": mode,
                            "reference_empirical_U_m_s": d["U_e1_full"],
                            "shared_a": a_g,
                            "shared_b": b_g,
                            "shared_Y_max": a_g / (a_g + b_g),
                            "shared_a_ci_low": float(a_ci_b1[0]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_a_ci_high": float(a_ci_b1[1]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_b_ci_low": float(b_ci_b1[0]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_b_ci_high": float(b_ci_b1[1]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_Y_max_ci_low": float(ym_ci_b1[0]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_Y_max_ci_high": float(ym_ci_b1[1]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_a_block2_ci_low": float(a_ci_b2[0]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_a_block2_ci_high": float(a_ci_b2[1]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_b_block2_ci_low": float(b_ci_b2[0]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_b_block2_ci_high": float(b_ci_b2[1]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_Y_max_block2_ci_low": float(ym_ci_b2[0]) if mode == "shape_only_matched_U" else math.nan,
                            "shared_Y_max_block2_ci_high": float(ym_ci_b2[1]) if mode == "shape_only_matched_U" else math.nan,
                            "stage_specific_a": a_spec,
                            "stage_specific_b": b_spec,
                            "stage_specific_insample_rmse_m_s": in_spec,
                            "shared_shape_insample_rmse_m_s": in_sh,
                            "stage_specific_blocked_cv_rmse_m_s": cv_spec,
                            "shared_shape_blocked_cv_rmse_m_s": cv_sh,
                            "cv_rmse_penalty_shared_minus_specific_m_s": cv_sh - cv_spec,
                            "shared_shape_blocked_cv_nrmse": cv_sh / d["U_e1_full"],
                            "loso_shared_a": a_lo,
                            "loso_shared_b": b_lo,
                            "loso_shared_shape_rmse_m_s": rmse_lo,
                        }
                    )

                mean_U_sub = float(np.mean([d["U_e1_full"] for d in stg_list]))
                shared_rows.append(
                    {
                        "section_id": sec_id,
                        "stage_subset": subset_name,
                        "session_id": "ALL_STABLE_STAGES_MEAN",
                        "n_accepted_transects": int(sum(d["n_tr"] for d in stg_list)),
                        "low_sample_stage": False,
                        "n_cv_blocks_evaluated": int(sum(stage_cv_lookup[(sec_id, str(d["stage_id"]), mode)][2] for d in stg_list)),
                        "comparison_mode": mode,
                        "reference_empirical_U_m_s": mean_U_sub,
                        "shared_a": a_g,
                        "shared_b": b_g,
                        "shared_Y_max": a_g / (a_g + b_g),
                        "shared_a_ci_low": float(a_ci_b1[0]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_a_ci_high": float(a_ci_b1[1]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_b_ci_low": float(b_ci_b1[0]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_b_ci_high": float(b_ci_b1[1]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_Y_max_ci_low": float(ym_ci_b1[0]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_Y_max_ci_high": float(ym_ci_b1[1]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_a_block2_ci_low": float(a_ci_b2[0]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_a_block2_ci_high": float(a_ci_b2[1]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_b_block2_ci_low": float(b_ci_b2[0]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_b_block2_ci_high": float(b_ci_b2[1]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_Y_max_block2_ci_low": float(ym_ci_b2[0]) if mode == "shape_only_matched_U" else math.nan,
                        "shared_Y_max_block2_ci_high": float(ym_ci_b2[1]) if mode == "shape_only_matched_U" else math.nan,
                        "stage_specific_a": math.nan,
                        "stage_specific_b": math.nan,
                        "stage_specific_insample_rmse_m_s": float(np.nanmean(stage_in_spec_list)),
                        "shared_shape_insample_rmse_m_s": float(np.nanmean(stage_in_sh_list)),
                        "stage_specific_blocked_cv_rmse_m_s": float(np.nanmean(stage_cv_spec_list)),
                        "shared_shape_blocked_cv_rmse_m_s": float(np.nanmean(stage_cv_sh_list)),
                        "cv_rmse_penalty_shared_minus_specific_m_s": float(np.nanmean(stage_cv_sh_list) - np.nanmean(stage_cv_spec_list)),
                        "shared_shape_blocked_cv_nrmse": float(np.nanmean(stage_cv_sh_list) / mean_U_sub),
                        "loso_shared_a": math.nan,
                        "loso_shared_b": math.nan,
                        "loso_shared_shape_rmse_m_s": float(np.nanmean(stage_loso_list)),
                    }
                )

    cv_df = pd.DataFrame(cv_rows)
    unc_df = pd.DataFrame(unc_rows)
    shared_df = pd.DataFrame(shared_rows)
    diff_ci_df = pd.DataFrame(diff_ci_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cv_df.to_csv(out_dir / "analytical_model_blocked_cv.csv", index=False)
        unc_df.to_csv(out_dir / "asymmetric_beta_uncertainty.csv", index=False)
        shared_df.to_csv(out_dir / "shared_shape_comparison.csv", index=False)
        if not diff_ci_df.empty:
            diff_ci_df.to_csv(out_dir / "parameter_discharge_difference_ci.csv", index=False)

    return cv_df, unc_df, shared_df


def quantify_axis_rotation_sensitivity(
    mean_profiles_df: pd.DataFrame,
    config: Phase2Config,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    """Quantify sensitivity of u_x, u_y, and R_perp to perturbations in the section coordinate orientation.

    Rotates the local (e_x, e_y) basis by delta_alpha (degrees, counterclockwise):
      u_x(dalpha) =  u_x cos(dalpha) + u_y sin(dalpha)
      u_y(dalpha) = -u_x sin(dalpha) + u_y cos(dalpha)
    and also computes the zero-mean-transverse alignment angle delta_alpha_zero_uy_deg.
    """
    primary_bw = float(config.profiles["transverse_bin_width_m"])
    angles_deg = [
        float(a)
        for a in config.section_8_4.get(
            "axis_rotation_perturbations_deg", [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
        )
    ]

    mp_p = mean_profiles_df.loc[
        (mean_profiles_df["representation"] == "upper_025_075")
        & (np.isclose(mean_profiles_df["bin_width_m"], primary_bw))
        & (mean_profiles_df["well_supported"])
    ].copy()

    rows: list[dict[str, object]] = []
    for (sec_id, sess_id), grp in mp_p.groupby(["section_id", "session_id"], sort=True):
        g = grp.sort_values(by="y_center_m")
        y = g["y_center_m"].to_numpy(dtype=np.float64)
        ux0 = g["u_x_mean_m_s"].to_numpy(dtype=np.float64)
        uy0 = g["u_y_mean_m_s"].to_numpy(dtype=np.float64)
        ok = np.isfinite(y) & np.isfinite(ux0) & np.isfinite(uy0)
        if int(np.sum(ok)) < 3:
            continue
        y_v, ux_v, uy_v = y[ok], ux0[ok], uy0[ok]
        span = float(y_v[-1] - y_v[0])
        if span <= 0.0:
            continue

        ux_mean_0 = float(np.trapezoid(ux_v, y_v) / span)
        uy_mean_0 = float(np.trapezoid(uy_v, y_v) / span)
        alpha_zero_deg = math.degrees(math.atan2(uy_mean_0, ux_mean_0))

        for ang_deg in angles_deg:
            rad = math.radians(ang_deg)
            c, s = math.cos(rad), math.sin(rad)
            ux_r = ux_v * c + uy_v * s
            uy_r = -ux_v * s + uy_v * c
            ux_rms = math.sqrt(float(np.trapezoid(ux_r ** 2, y_v) / span))
            uy_rms = math.sqrt(float(np.trapezoid(uy_r ** 2, y_v) / span))
            r_perp = uy_rms / max(ux_rms, 1e-12)
            r_perp_max = float(np.max(np.abs(uy_r)) / max(float(np.max(np.abs(ux_r))), 1e-12))
            ux_mean = float(np.trapezoid(ux_r, y_v) / span)
            uy_mean = float(np.trapezoid(uy_r, y_v) / span)
            rows.append(
                {
                    "section_id": str(sec_id),
                    "session_id": str(sess_id),
                    "delta_alpha_deg": ang_deg,
                    "u_x_mean_m_s": ux_mean,
                    "delta_u_x_mean_m_s": ux_mean - ux_mean_0,
                    "u_y_mean_m_s": uy_mean,
                    "delta_u_y_mean_m_s": uy_mean - uy_mean_0,
                    "u_y_rms_m_s": uy_rms,
                    "R_perp": r_perp,
                    "R_perp_max": r_perp_max,
                    "zero_mean_uy_angle_deg": alpha_zero_deg,
                }
            )

    rot_df = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        rot_df.to_csv(out_dir / "axis_rotation_sensitivity.csv", index=False)
    return rot_df

