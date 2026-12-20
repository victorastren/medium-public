"""Near-bank velocity continuations (E0-E3) and restricted navigable domains (E4) (Task 2.9)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.interpolate import PchipInterpolator

from ..flows.empirical import EmpiricalLongitudinalFlow, InterpolationMethod, RestrictedLongitudinalFlow
from ..models import LongitudinalFlow
from .bathymetry import SessionBankGeometry
from .data_models import Phase2Config


@dataclass
class ReconstructedScenario:
    """Container pairing a Phase-1-compatible LongitudinalFlow with explicit observed/extrapolated bounds."""

    section_id: str
    session_id: str
    scenario_id: str
    family: str
    description: str
    flow: LongitudinalFlow
    wetted_width_m: float
    navigable_y_min_m: float
    navigable_y_max_m: float
    navigable_width_m: float
    observed_y_min_m: float
    observed_y_max_m: float
    observed_width_m: float
    right_extrapolated_width_m: float
    left_extrapolated_width_m: float
    parameters: dict[str, Any]


def evaluate_monotonic_hermite_edge(
    xi: NDArray[np.float64],
    d_edge: float,
    u_join: float,
    du_dxi_join: float,
) -> tuple[NDArray[np.float64], float, float, bool]:
    """Evaluate C^1 cubic Hermite continuation u(xi) from bank (xi=0, u=0) to join (xi=d_edge, u=u_join) (Section 2.9.5).

    Enforces Fritsch-Carlson monotonicity constraints so no unsupported velocity reversal
    or artificial local maximum can occur in [0, d_edge].

    Returns (u_values, bank_slope_s0, effective_join_slope_s1, was_clamped).
    """
    if d_edge <= 1e-12:
        return np.full_like(xi, u_join, dtype=np.float64), 0.0, float(du_dxi_join), False
    if abs(u_join) <= 1e-14:
        return np.zeros_like(xi, dtype=np.float64), 0.0, 0.0, abs(du_dxi_join) > 1e-12

    secant = u_join / d_edge
    raw_ratio = du_dxi_join / secant
    clamped = False
    if raw_ratio < 0.0:
        # Interior derivative opposes rise from zero at bank -> clamp join slope to 0 to prevent overshoot
        alpha_1 = 0.0
        clamped = True
    elif raw_ratio > 2.8:
        alpha_1 = 2.8
        clamped = True
    else:
        alpha_1 = raw_ratio

    # Select bank derivative ratio alpha_0 > 0 inside Fritsch-Carlson monotonic circle alpha_0^2 + alpha_1^2 <= 9
    max_alpha_0 = math.sqrt(max(0.0, 9.0 - alpha_1 * alpha_1))
    alpha_0 = min(max(1.25, 2.0 - 0.5 * alpha_1), 0.98 * max_alpha_0)

    s0 = alpha_0 * secant
    s1 = alpha_1 * secant

    t = np.clip(xi / d_edge, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2

    u_vals = (h10 * d_edge * s0) + (h01 * u_join) + (h11 * d_edge * s1)
    return u_vals, s0, s1, clamped


def build_full_width_knots(
    y_obs: NDArray[np.float64],
    u_obs: NDArray[np.float64],
    L_river: float,
    mode: str,
    *,
    p_right: float = 1.0,
    p_left: float = 1.0,
    n_edge_subknots: int = 32,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Construct strictly increasing full-width [0, L_river] knot arrays for E1, E2, or E3 (Section 2.9.3-2.9.5)."""
    y_a = float(y_obs[0])
    y_b = float(y_obs[-1])
    u_a = float(u_obs[0])
    u_b = float(u_obs[-1])

    obs_pchip = PchipInterpolator(y_obs, u_obs, extrapolate=False)
    obs_dp = obs_pchip.derivative(1)
    du_dy_a = float(obs_dp(y_a))
    du_dy_b = float(obs_dp(y_b))

    d_r = y_a
    d_l = max(0.0, L_river - y_b)
    meta: dict[str, Any] = {
        "y_a_m": y_a,
        "y_b_m": y_b,
        "u_a_m_s": u_a,
        "u_b_m_s": u_b,
        "du_dy_a_obs_s_inv": du_dy_a,
        "du_dy_b_obs_s_inv": du_dy_b,
    }

    # Right bank [0, y_a)
    if d_r > 1e-6:
        if mode == "linear":
            t_r = np.linspace(0.0, 1.0, n_edge_subknots, endpoint=False, dtype=np.float64)
            y_r = d_r * t_r
            u_r = u_a * t_r
        elif mode == "power":
            # Cluster knots near bank y = 0 when p < 1 to capture steep boundary gradient smoothly
            cluster_exp = max(1.0, min(3.0, 1.0 / max(p_right, 0.2)))
            s_grid = np.linspace(0.0, 1.0, n_edge_subknots, endpoint=False, dtype=np.float64)
            t_r = s_grid ** cluster_exp
            y_r = d_r * t_r
            u_r = u_a * (t_r ** p_right)
            meta["p_right"] = p_right
        elif mode == "hermite":
            y_r = np.linspace(0.0, d_r, n_edge_subknots, endpoint=False, dtype=np.float64)
            u_r, s0_r, s1_r, clamp_r = evaluate_monotonic_hermite_edge(y_r, d_r, u_a, du_dy_a)
            meta["right_bank_slope_s_inv"] = s0_r
            meta["right_join_slope_s_inv"] = s1_r
            meta["right_join_clamped"] = clamp_r
        else:
            raise ValueError(f"Unsupported near-bank continuation mode '{mode}'.")
    else:
        y_r = np.empty(0, dtype=np.float64)
        u_r = np.empty(0, dtype=np.float64)

    # Left bank (y_b, L_river] parameterized by distance xi = L_river - y from Left Bank
    if d_l > 1e-6:
        if mode == "linear":
            t_l = np.linspace(0.0, 1.0, n_edge_subknots, endpoint=False, dtype=np.float64)
            xi_l = d_l * t_l
            u_l_xi = u_b * t_l
        elif mode == "power":
            cluster_exp = max(1.0, min(3.0, 1.0 / max(p_left, 0.2)))
            s_grid = np.linspace(0.0, 1.0, n_edge_subknots, endpoint=False, dtype=np.float64)
            t_l = s_grid ** cluster_exp
            xi_l = d_l * t_l
            u_l_xi = u_b * (t_l ** p_left)
            meta["p_left"] = p_left
        elif mode == "hermite":
            xi_l = np.linspace(0.0, d_l, n_edge_subknots, endpoint=False, dtype=np.float64)
            # Note: d/dxi = -d/dy
            u_l_xi, s0_l, s1_l, clamp_l = evaluate_monotonic_hermite_edge(xi_l, d_l, u_b, -du_dy_b)
            meta["left_bank_slope_s_inv"] = -s0_l
            meta["left_join_slope_s_inv"] = -s1_l
            meta["left_join_clamped"] = clamp_l
        else:
            raise ValueError(f"Unsupported near-bank continuation mode '{mode}'.")

        # Reverse so y increases strictly toward L_river
        y_l = (L_river - xi_l)[::-1]
        u_l = u_l_xi[::-1]
    else:
        y_l = np.empty(0, dtype=np.float64)
        u_l = np.empty(0, dtype=np.float64)

    y_all = np.concatenate([y_r, y_obs, y_l])
    u_all = np.concatenate([u_r, u_obs, u_l])
    y_all[0] = 0.0
    y_all[-1] = L_river

    # Ensure strict monotonicity in floating point
    keep = np.concatenate([[True], np.diff(y_all) > 1e-11])
    return y_all[keep], u_all[keep], meta


def compute_max_abs_shear_generic(flow: LongitudinalFlow) -> float:
    """Compute max_{y in [0, L]} |u'(y)| [1/s] for EmpiricalLongitudinalFlow or RestrictedLongitudinalFlow."""
    if isinstance(flow, EmpiricalLongitudinalFlow):
        return flow.max_abs_shear()
    grid = np.linspace(0.0, flow.river_width, 2001, dtype=np.float64)
    return float(np.max(np.abs(np.asarray(flow.derivative(grid), dtype=np.float64))))


def build_session_reconstructions(
    section_id: str,
    session_id: str,
    y_obs: NDArray[np.float64],
    u_obs: NDArray[np.float64],
    wetted_width_m: float,
    power_exponents: list[float],
    clearances_m: list[float],
    nav_depth_rows: list[dict[str, Any]],
    interpolation: InterpolationMethod = "pchip",
) -> list[ReconstructedScenario]:
    """Build E0, E1, E2(p), E3, and E4 scenarios for one (section_id, session_id) without mean renormalization."""
    y_a = float(y_obs[0])
    y_b = float(y_obs[-1])
    L_obs = y_b - y_a
    d_r = y_a
    d_l = max(0.0, wetted_width_m - y_b)

    scenarios: list[ReconstructedScenario] = []

    # E0: Measured interval only [y_a, y_b] shifted to [0, y_b - y_a]
    flow_e0 = EmpiricalLongitudinalFlow(y_obs - y_a, u_obs, interpolation=interpolation)
    scenarios.append(
        ReconstructedScenario(
            section_id=section_id,
            session_id=session_id,
            scenario_id="E0_measured_only",
            family="E0",
            description="Observation-supported interval only (no near-bank extrapolation)",
            flow=flow_e0,
            wetted_width_m=wetted_width_m,
            navigable_y_min_m=y_a,
            navigable_y_max_m=y_b,
            navigable_width_m=L_obs,
            observed_y_min_m=y_a,
            observed_y_max_m=y_b,
            observed_width_m=L_obs,
            right_extrapolated_width_m=0.0,
            left_extrapolated_width_m=0.0,
            parameters={"interpolation": interpolation},
        )
    )

    # E1: Linear continuation to zero velocity at both banks
    y_e1, u_e1, meta_e1 = build_full_width_knots(y_obs, u_obs, wetted_width_m, mode="linear")
    flow_e1 = EmpiricalLongitudinalFlow(y_e1, u_e1, interpolation=interpolation)
    scenarios.append(
        ReconstructedScenario(
            section_id=section_id,
            session_id=session_id,
            scenario_id="E1_linear_bank_zero",
            family="E1",
            description="Linear continuation from observed edges to zero bank velocity",
            flow=flow_e1,
            wetted_width_m=wetted_width_m,
            navigable_y_min_m=0.0,
            navigable_y_max_m=wetted_width_m,
            navigable_width_m=wetted_width_m,
            observed_y_min_m=y_a,
            observed_y_max_m=y_b,
            observed_width_m=L_obs,
            right_extrapolated_width_m=d_r,
            left_extrapolated_width_m=d_l,
            parameters={"interpolation": interpolation, **meta_e1},
        )
    )

    # E1 piecewise-linear variant (for exact cusp vs smooth peak sensitivity)
    flow_e1_lin = EmpiricalLongitudinalFlow(
        np.unique(np.concatenate([[0.0], y_obs, [wetted_width_m]])),
        np.concatenate([[0.0] if y_a > 0 else [], u_obs, [0.0] if d_l > 0 else []]),
        interpolation="linear",
    )
    scenarios.append(
        ReconstructedScenario(
            section_id=section_id,
            session_id=session_id,
            scenario_id="E1_piecewise_linear_knots",
            family="E1_linear",
            description="Piecewise-linear profile with linear bank continuation",
            flow=flow_e1_lin,
            wetted_width_m=wetted_width_m,
            navigable_y_min_m=0.0,
            navigable_y_max_m=wetted_width_m,
            navigable_width_m=wetted_width_m,
            observed_y_min_m=y_a,
            observed_y_max_m=y_b,
            observed_width_m=L_obs,
            right_extrapolated_width_m=d_r,
            left_extrapolated_width_m=d_l,
            parameters={"interpolation": "linear"},
        )
    )

    # E2: Symmetric power-law continuations p in {0.25, 0.5, 1.0, 2.0}
    for p_val in power_exponents:
        y_e2, u_e2, meta_e2 = build_full_width_knots(
            y_obs, u_obs, wetted_width_m, mode="power", p_right=p_val, p_left=p_val
        )
        flow_e2 = EmpiricalLongitudinalFlow(y_e2, u_e2, interpolation=interpolation)
        scenarios.append(
            ReconstructedScenario(
                section_id=section_id,
                session_id=session_id,
                scenario_id=f"E2_power_p{p_val:.2f}",
                family="E2",
                description=f"Power-law near-bank continuation with exponent p={p_val:.2f}",
                flow=flow_e2,
                wetted_width_m=wetted_width_m,
                navigable_y_min_m=0.0,
                navigable_y_max_m=wetted_width_m,
                navigable_width_m=wetted_width_m,
                observed_y_min_m=y_a,
                observed_y_max_m=y_b,
                observed_width_m=L_obs,
                right_extrapolated_width_m=d_r,
                left_extrapolated_width_m=d_l,
                parameters={"p_right": p_val, "p_left": p_val, **meta_e2},
            )
        )

    # E3: Smooth monotonic C^1 cubic Hermite continuation
    y_e3, u_e3, meta_e3 = build_full_width_knots(y_obs, u_obs, wetted_width_m, mode="hermite")
    flow_e3 = EmpiricalLongitudinalFlow(y_e3, u_e3, interpolation=interpolation)
    scenarios.append(
        ReconstructedScenario(
            section_id=section_id,
            session_id=session_id,
            scenario_id="E3_smooth_hermite",
            family="E3",
            description="Monotonic C1 cubic Hermite continuation to zero bank velocity",
            flow=flow_e3,
            wetted_width_m=wetted_width_m,
            navigable_y_min_m=0.0,
            navigable_y_max_m=wetted_width_m,
            navigable_width_m=wetted_width_m,
            observed_y_min_m=y_a,
            observed_y_max_m=y_b,
            observed_width_m=L_obs,
            right_extrapolated_width_m=d_r,
            left_extrapolated_width_m=d_l,
            parameters={"interpolation": interpolation, **meta_e3},
        )
    )

    # E4a: Symmetrical bank clearances delta in clearances_m applied to full-width E3 smooth profile
    for delta in clearances_m:
        if delta <= 0.0:
            continue
        if 2.0 * delta >= wetted_width_m - 5.0:
            continue
        y_n0 = float(delta)
        y_n1 = wetted_width_m - float(delta)
        flow_e4 = RestrictedLongitudinalFlow(flow_e3, y_min=y_n0, y_max=y_n1)
        scenarios.append(
            ReconstructedScenario(
                section_id=section_id,
                session_id=session_id,
                scenario_id=f"E4_clearance_{delta:.1f}m",
                family="E4_clearance",
                description=f"Restricted navigable domain with symmetrical {delta:.1f} m bank clearance",
                flow=flow_e4,
                wetted_width_m=wetted_width_m,
                navigable_y_min_m=y_n0,
                navigable_y_max_m=y_n1,
                navigable_width_m=y_n1 - y_n0,
                observed_y_min_m=y_a,
                observed_y_max_m=y_b,
                observed_width_m=L_obs,
                right_extrapolated_width_m=max(0.0, y_a - y_n0),
                left_extrapolated_width_m=max(0.0, y_n1 - y_b),
                parameters={"clearance_right_m": delta, "clearance_left_m": delta, "base_profile": "E3_smooth_hermite"},
            )
        )

    # E4b: Asymmetrical bathymetric minimum-depth domains Omega_{h_min}
    for nrow in nav_depth_rows:
        if not bool(nrow.get("has_accessible_domain", False)):
            continue
        h_min = float(nrow["h_min_m"])
        y_n0 = float(nrow["y_nav_min_m"])
        y_n1 = float(nrow["y_nav_max_m"])
        if y_n1 - y_n0 <= 5.0:
            continue
        flow_h = RestrictedLongitudinalFlow(flow_e3, y_min=y_n0, y_max=y_n1)
        scenarios.append(
            ReconstructedScenario(
                section_id=section_id,
                session_id=session_id,
                scenario_id=f"E4_min_depth_{h_min:.2f}m",
                family="E4_min_depth",
                description=f"Bathymetry-constrained navigable domain h(y) >= {h_min:.2f} m",
                flow=flow_h,
                wetted_width_m=wetted_width_m,
                navigable_y_min_m=y_n0,
                navigable_y_max_m=y_n1,
                navigable_width_m=y_n1 - y_n0,
                observed_y_min_m=y_a,
                observed_y_max_m=y_b,
                observed_width_m=L_obs,
                right_extrapolated_width_m=max(0.0, y_a - y_n0),
                left_extrapolated_width_m=max(0.0, y_n1 - y_b),
                parameters={"h_min_m": h_min, "base_profile": "E3_smooth_hermite"},
            )
        )

    return scenarios


def reconstruct_near_bank_scenarios(
    mean_profiles_df: pd.DataFrame,
    nav_sensitivity_df: pd.DataFrame,
    bank_geoms: dict[tuple[str, str], SessionBankGeometry],
    config: Phase2Config,
    out_dir: Path | None = None,
) -> tuple[dict[tuple[str, str], dict[str, ReconstructedScenario]], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute Task 2.9 across all (section_id, session_id) pairs and export reconstruction deliverables."""
    primary_bw = float(config.profiles["transverse_bin_width_m"])
    power_exps = [float(p) for p in config.near_bank["power_exponents"]]
    clearances = [float(c) for c in config.near_bank["clearances_m"]]
    interp_method: InterpolationMethod = str(config.raw_dict.get("interpolation", {}).get("method", "pchip"))  # type: ignore[assignment]

    mp_sub = mean_profiles_df[
        (mean_profiles_df["representation"] == "upper_025_075")
        & (np.isclose(mean_profiles_df["bin_width_m"], primary_bw))
    ].copy()

    all_scenarios: dict[tuple[str, str], dict[str, ReconstructedScenario]] = {}
    scenario_rows: list[dict[str, object]] = []
    profile_curve_rows: list[dict[str, object]] = []
    nav_dom_rows: list[dict[str, object]] = []
    metadata_tree: dict[str, Any] = {
        "interpolation_method": interp_method,
        "power_exponents": power_exps,
        "clearances_m": clearances,
        "minimum_depths_m": [float(d) for d in config.near_bank["minimum_depths_m"]],
        "groups": {},
    }

    for (sec_id, sess_id), bgeom in sorted(bank_geoms.items()):
        grp = mp_sub[(mp_sub["section_id"] == sec_id) & (mp_sub["session_id"] == sess_id)].sort_values("y_center_m")
        supp = grp[grp["well_supported"]]
        if len(supp) < 3:
            continue

        y_obs = supp["y_center_m"].to_numpy(dtype=np.float64)
        u_obs = supp["u_x_mean_m_s"].to_numpy(dtype=np.float64)
        L_riv = bgeom.wetted_width_m

        nav_rows_g = nav_sensitivity_df[
            (nav_sensitivity_df["section_id"] == sec_id) & (nav_sensitivity_df["session_id"] == sess_id)
        ].to_dict("records")

        scen_list = build_session_reconstructions(
            section_id=sec_id,
            session_id=sess_id,
            y_obs=y_obs,
            u_obs=u_obs,
            wetted_width_m=L_riv,
            power_exponents=power_exps,
            clearances_m=clearances,
            nav_depth_rows=nav_rows_g,
            interpolation=interp_method,
        )
        all_scenarios[(sec_id, sess_id)] = {sc.scenario_id: sc for sc in scen_list}
        metadata_tree["groups"][f"{sec_id}_{sess_id}"] = {
            "wetted_width_m": L_riv,
            "observed_interval_m": [float(y_obs[0]), float(y_obs[-1])],
            "scenarios": {sc.scenario_id: sc.parameters for sc in scen_list},
        }

        for sc in scen_list:
            fl = sc.flow
            u_mean = fl.mean_velocity()
            u_max = fl.max_velocity()
            u_min = fl.min_velocity()
            u_right_b = float(fl.velocity(0.0))
            u_left_b = float(fl.velocity(fl.river_width))
            shear_max = compute_max_abs_shear_generic(fl)

            row_common = {
                "section_id": sec_id,
                "session_id": sess_id,
                "scenario_id": sc.scenario_id,
                "family": sc.family,
                "description": sc.description,
                "wetted_width_m": sc.wetted_width_m,
                "navigable_y_min_m": sc.navigable_y_min_m,
                "navigable_y_max_m": sc.navigable_y_max_m,
                "navigable_width_m": sc.navigable_width_m,
                "observed_y_min_m": sc.observed_y_min_m,
                "observed_y_max_m": sc.observed_y_max_m,
                "observed_width_m": sc.observed_width_m,
                "right_extrapolated_width_m": sc.right_extrapolated_width_m,
                "left_extrapolated_width_m": sc.left_extrapolated_width_m,
                "mean_velocity_m_s": u_mean,
                "max_velocity_m_s": u_max,
                "min_velocity_m_s": u_min,
                "shape_factor_Ku": (u_max / u_mean) if abs(u_mean) > 1e-12 else math.nan,
                "right_boundary_velocity_m_s": u_right_b,
                "left_boundary_velocity_m_s": u_left_b,
                "max_abs_shear_s_inv": shear_max,
                "critical_peak_classification": fl.critical_peak_classification().value,
            }
            scenario_rows.append(row_common)

            if sc.family.startswith("E4") or sc.family == "E0":
                nav_dom_rows.append(row_common)

            # Sample full-width curves E0, E1, E2, E3 for plotting and CSV deliverables
            if sc.family in ("E0", "E1", "E2", "E3"):
                y_local = np.linspace(0.0, fl.river_width, 301, dtype=np.float64)
                u_vals = np.asarray(fl.velocity(y_local), dtype=np.float64)
                du_vals = np.asarray(fl.derivative(y_local), dtype=np.float64)
                y_phys = sc.navigable_y_min_m + y_local
                for yp, yl, uv, duv in zip(y_phys, y_local, u_vals, du_vals):
                    if yp < sc.observed_y_min_m - 1e-9:
                        reg_label = "extrapolated_right"
                    elif yp > sc.observed_y_max_m + 1e-9:
                        reg_label = "extrapolated_left"
                    else:
                        reg_label = "observed"
                    profile_curve_rows.append(
                        {
                            "section_id": sec_id,
                            "session_id": sess_id,
                            "scenario_id": sc.scenario_id,
                            "family": sc.family,
                            "y_river_m": float(yp),
                            "y_domain_m": float(yl),
                            "Y_river_normalized": float(yp / sc.wetted_width_m),
                            "region": reg_label,
                            "is_observed": reg_label == "observed",
                            "u_x_m_s": float(uv),
                            "du_x_dy_s_inv": float(duv),
                        }
                    )

    scenarios_df = pd.DataFrame(scenario_rows)
    curves_df = pd.DataFrame(profile_curve_rows)
    nav_dom_df = pd.DataFrame(nav_dom_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        scenarios_df.to_csv(out_dir / "near_bank_scenarios.csv", index=False)
        curves_df.to_csv(out_dir / "reconstructed_profiles.csv", index=False)
        nav_dom_df.to_csv(out_dir / "navigable_domain_profiles.csv", index=False)
        with open(out_dir / "reconstruction_metadata.json", "w", encoding="utf-8") as f_js:
            json.dump(metadata_tree, f_js, indent=2)

    return all_scenarios, scenarios_df, curves_df, nav_dom_df

