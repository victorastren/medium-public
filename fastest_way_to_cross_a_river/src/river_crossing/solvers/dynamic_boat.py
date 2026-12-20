"""Newtonian point-mass boat model with quadratic water-relative drag (Subphases 3E and 3F)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import brentq, minimize

from ..diagnostics.kinematics import evaluate_trajectory_kinematics
from ..flows.longitudinal import LongitudinalAs2DFlow
from ..models import FlowField, LongitudinalFlow, validate_profile_width
from ..results import NavigationResult, compute_arc_length

StartCondition = Literal["cold_start", "cruising_start"]


@dataclass(frozen=True)
class DynamicBoatParameters:
    """Physical parameters of the force-based point-mass boat model (Phase 3E Sections 2-3).

    Equilibrium force balance `F_p = k_d * V_inf^2` matches the terminal water-relative speed
    `V_inf` to the kinematic propulsion speed `V_ref`.
    """

    effective_mass_kg: float = 100.0
    drag_coeff_kg_m: float = 10.0
    terminal_speed_m_s: float = 1.5

    def __post_init__(self) -> None:
        if self.effective_mass_kg <= 0.0 or not math.isfinite(self.effective_mass_kg):
            raise ValueError(f"effective_mass_kg must be positive, got {self.effective_mass_kg}.")
        if self.drag_coeff_kg_m <= 0.0 or not math.isfinite(self.drag_coeff_kg_m):
            raise ValueError(f"drag_coeff_kg_m must be positive, got {self.drag_coeff_kg_m}.")
        if self.terminal_speed_m_s <= 0.0 or not math.isfinite(self.terminal_speed_m_s):
            raise ValueError(f"terminal_speed_m_s must be positive, got {self.terminal_speed_m_s}.")

    @property
    def propulsion_force_n(self) -> float:
        """Constant thrust magnitude F_p = k_d * V_inf^2 [N]."""
        return self.drag_coeff_kg_m * (self.terminal_speed_m_s ** 2)

    @property
    def equilibrium_power_w(self) -> float:
        """Equilibrium mechanical propulsive power P_eq = F_p * V_inf [W]."""
        return self.propulsion_force_n * self.terminal_speed_m_s

    @property
    def response_time_s(self) -> float:
        """Characteristic inertial response time t_c = m_eff / (k_d * V_inf) [s]."""
        return self.effective_mass_kg / (self.drag_coeff_kg_m * self.terminal_speed_m_s)

    def stokes_number(self, river_width_m: float) -> float:
        """Dimensionless boat Stokes number St_b = t_c / T_0 = m_eff / (k_d * L)."""
        return self.effective_mass_kg / (self.drag_coeff_kg_m * float(river_width_m))


def _log_cosh_stable(z: float) -> float:
    """Overflow-free evaluation of ln(cosh(z)) = |z| + ln((1 + exp(-2 |z|)) / 2)."""
    az = abs(float(z))
    return az + math.log(0.5 * (1.0 + math.exp(-2.0 * az)))


def solve_dynamic_uniform_analytical(
    river_width_m: float,
    current_speed_m_s: float,
    boat: DynamicBoatParameters,
    *,
    start_condition: StartCondition = "cold_start",
) -> dict[str, Any]:
    """Exact analytical dynamic crossing time in still water or uniform current (Tasks P3E-1, Sections 4-5).

    Solves `V t_c ln(cosh(T / t_c)) = sqrt(L^2 + U^2 T^2)` for cold start (`v_r(0) = 0`),
    and returns exact `T_kin = L / sqrt(V^2 - U^2)` for cruising start (`||v_r(0)|| = V`).
    """
    L = float(river_width_m)
    U = abs(float(current_speed_m_s))
    V = boat.terminal_speed_m_s
    tc = boat.response_time_s
    beta = U / V

    if beta >= 1.0 - 1e-15:
        return {
            "reachable": False,
            "kinematic_time_s": math.inf,
            "dynamic_time_s": math.inf,
            "delta_time_s": math.nan,
            "rel_error_pct": math.nan,
            "asymptotic_delta_time_s": math.nan,
            "optimal_heading_deg": math.nan,
            "stokes_number": boat.stokes_number(L),
        }

    t_kin = L / math.sqrt(V * V - U * U)
    asymp_dt = (tc * math.log(2.0)) / (1.0 - beta * beta)

    if start_condition == "cruising_start":
        th_deg = math.degrees(math.acos(-current_speed_m_s / V))
        return {
            "reachable": True,
            "kinematic_time_s": t_kin,
            "dynamic_time_s": t_kin,
            "delta_time_s": 0.0,
            "rel_error_pct": 0.0,
            "asymptotic_delta_time_s": 0.0,
            "optimal_heading_deg": th_deg,
            "stokes_number": boat.stokes_number(L),
        }

    if U == 0.0:
        y_val = L / (V * tc)
        if y_val > 35.0:
            z_star = y_val + math.log(2.0)
        else:
            z_star = math.acosh(math.exp(y_val))
        t_dyn = tc * z_star
        th_deg = 90.0
    else:
        def _res(t_val: float) -> float:
            return V * tc * _log_cosh_stable(t_val / tc) - math.hypot(L, U * t_val)

        t_lo = 0.5 * t_kin
        t_hi = max(t_kin + 4.0 * asymp_dt, 2.0 * t_kin)
        while _res(t_hi) < 0.0 and t_hi < 1e6:
            t_hi *= 2.0
        t_dyn = float(brentq(_res, t_lo, t_hi, xtol=1e-12, rtol=1e-12))
        th_deg = math.degrees(math.atan2(L, -current_speed_m_s * t_dyn))

    dt = t_dyn - t_kin
    return {
        "reachable": True,
        "kinematic_time_s": t_kin,
        "dynamic_time_s": t_dyn,
        "delta_time_s": dt,
        "rel_error_pct": 100.0 * dt / t_kin,
        "asymptotic_delta_time_s": asymp_dt,
        "optimal_heading_deg": th_deg,
        "stokes_number": boat.stokes_number(L),
    }


def evaluate_kinematic_force_requirements(
    kin_result: NavigationResult,
    flow: LongitudinalFlow | FlowField,
    boat: DynamicBoatParameters,
    *,
    river_width_m: float,
) -> dict[str, Any]:
    """Evaluate required propulsion force F_req = m_eff * a_kin + k_d * V^2 * e_theta (Task P3E-2, Section 7)."""
    V = boat.terminal_speed_m_s
    kr = evaluate_trajectory_kinematics(kin_result, flow, boat_speed=V, river_width=river_width_m)
    if not kin_result.success or kin_result.time.size < 2:
        return {
            "stokes_number": boat.stokes_number(river_width_m),
            "max_chi_steering": math.nan,
            "max_chi_shear": math.nan,
            "max_force_ratio_gamma": math.nan,
            "median_force_ratio_gamma": math.nan,
            "p95_force_ratio_gamma": math.nan,
            "fraction_time_exceeding_max_thrust": math.nan,
            "max_required_force_n": math.nan,
        }

    tc = boat.response_time_s
    Fp = boat.propulsion_force_n
    kd = boat.drag_coeff_kg_m
    meff = boat.effective_mass_kg

    th = kin_result.heading
    e_th = np.column_stack([np.cos(th), np.sin(th)])
    ag = kr.ground_acceleration_m_s2
    f_req = meff * ag + (kd * V * V) * e_th
    f_mag = np.hypot(f_req[:, 0], f_req[:, 1])
    gamma = f_mag / Fp

    phys_2d = (
        LongitudinalAs2DFlow(flow)
        if isinstance(flow, LongitudinalFlow)
        else flow.as_physical(river_width_m, V)
    )
    shear_norms = np.empty(kin_result.time.size, dtype=np.float64)
    for k in range(kin_result.time.size):
        J = phys_2d.jacobian(float(kin_result.x[k]), float(kin_result.y[k]))
        if np.all(np.isfinite(J)):
            shear_norms[k] = float(np.linalg.norm(J, ord=2))
        else:
            shear_norms[k] = math.inf

    finite_gamma = gamma[np.isfinite(gamma)]
    dt = np.diff(kin_result.time)
    exceed_mid = 0.5 * ((gamma[:-1] > 1.0 + 1e-6).astype(float) + (gamma[1:] > 1.0 + 1e-6).astype(float))
    frac_exceed = float(np.sum(exceed_mid * dt) / max(kin_result.crossing_time, 1e-12))

    return {
        "stokes_number": boat.stokes_number(river_width_m),
        "response_time_tc_s": tc,
        "reference_thrust_Fp_n": Fp,
        "singularity_status": kr.singularity_status.value,
        "max_chi_steering": tc * kr.max_steering_rate_rad_s,
        "max_chi_shear": tc * float(np.max(shear_norms)),
        "max_force_ratio_gamma": float(np.max(gamma)),
        "median_force_ratio_gamma": float(np.median(finite_gamma)) if finite_gamma.size > 0 else math.nan,
        "p95_force_ratio_gamma": float(np.percentile(finite_gamma, 95)) if finite_gamma.size > 0 else math.nan,
        "fraction_time_exceeding_max_thrust": frac_exceed,
        "max_required_force_n": float(np.max(f_mag)),
        "gamma_series": gamma,
    }


def _as_physical_2d_flow(
    flow: LongitudinalFlow | FlowField,
    river_width_m: float,
    boat_speed_m_s: float,
) -> FlowField:
    if isinstance(flow, LongitudinalFlow):
        validate_profile_width(flow, river_width_m)
        return LongitudinalAs2DFlow(flow)
    return flow.as_physical(river_width=river_width_m, boat_speed=boat_speed_m_s)


def integrate_dynamic_control_feasibility(
    flow: LongitudinalFlow | FlowField,
    river_width_m: float,
    boat: DynamicBoatParameters,
    *,
    start: tuple[float, float],
    destination: tuple[float, float],
    start_condition: StartCondition,
    s_nodes: NDArray[np.float64],
    theta_nodes: NDArray[np.float64],
    crossing_time_s: float,
    n_check_samples: int = 1001,
) -> dict[str, Any]:
    """Independently reintegrate a discrete dynamic propulsion-angle schedule through continuous 4-state ODE (Task P3F-1).

    Uses stiff implicit Radau integration when `St_b <= 0.03` (asymptotic zero-inertia regime)
    and high-order explicit RK integration otherwise. Does NOT clip integrated coordinates.
    """
    L = float(river_width_m)
    V = boat.terminal_speed_m_s
    Fp = boat.propulsion_force_n
    kd = boat.drag_coeff_kg_m
    meff = boat.effective_mass_kg
    St_b = boat.stokes_number(L)
    phys_flow = _as_physical_2d_flow(flow, L, V)

    if crossing_time_s <= 0.0 or not math.isfinite(crossing_time_s):
        return {
            "continuous_ode_success": False,
            "continuous_ode_endpoint_error_m": math.nan,
            "continuous_ode_terminal_dx_m": math.nan,
            "continuous_ode_terminal_dy_m": math.nan,
            "continuous_min_y_m": math.nan,
            "continuous_max_y_m": math.nan,
            "continuous_domain_violation_m": math.nan,
            "continuous_trajectory_feasible": False,
            "ode_integrator": "none",
        }

    th_unw = np.unwrap(np.asarray(theta_nodes, dtype=np.float64))
    t_nodes = np.asarray(s_nodes, dtype=np.float64) * float(crossing_time_s)
    th_fn = interp1d(
        t_nodes,
        th_unw,
        kind="linear",
        bounds_error=False,
        fill_value=(float(th_unw[0]), float(th_unw[-1])),
    )

    x0, y0 = float(start[0]), float(start[1])
    u0 = phys_flow.velocity(x0, min(L, max(0.0, y0)))
    if start_condition == "cold_start":
        vx0, vy0 = float(u0[0]), float(u0[1])
    else:
        th0 = float(th_unw[0])
        vx0 = float(u0[0]) + V * math.cos(th0)
        vy0 = float(u0[1]) + V * math.sin(th0)

    def _rhs(t_val: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
        xv, yv, vxv, vyv = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        # Evaluate current without altering or clipping the integrated state yv
        yc_eval = min(L, max(0.0, yv))
        u_loc = phys_flow.velocity(xv, yc_eval)
        vrx = vxv - float(u_loc[0])
        vry = vyv - float(u_loc[1])
        vr_mag = math.hypot(vrx, vry)
        th_v = float(th_fn(t_val))
        ax = (Fp * math.cos(th_v) - kd * vr_mag * vrx) / meff
        ay = (Fp * math.sin(th_v) - kd * vr_mag * vry) / meff
        return np.array([vxv, vyv, ax, ay], dtype=np.float64)

    method_name = "Radau" if St_b <= 0.03 else "DOP853"
    sol = solve_ivp(
        _rhs,
        (0.0, float(crossing_time_s)),
        np.array([x0, y0, vx0, vy0], dtype=np.float64),
        method=method_name,
        rtol=1e-9,
        atol=1e-11,
        dense_output=True,
    )
    if not sol.success or sol.sol is None:
        return {
            "continuous_ode_success": False,
            "continuous_ode_endpoint_error_m": math.nan,
            "continuous_ode_terminal_dx_m": math.nan,
            "continuous_ode_terminal_dy_m": math.nan,
            "continuous_min_y_m": math.nan,
            "continuous_max_y_m": math.nan,
            "continuous_domain_violation_m": math.nan,
            "continuous_trajectory_feasible": False,
            "ode_integrator": method_name,
        }

    t_chk = np.linspace(0.0, float(crossing_time_s), max(101, int(n_check_samples)), dtype=np.float64)
    z_chk = sol.sol(t_chk)
    x_end, y_end = float(z_chk[0, -1]), float(z_chk[1, -1])
    dx_end = x_end - float(destination[0])
    dy_end = y_end - float(destination[1])
    end_err = math.hypot(dx_end, dy_end)

    min_y = float(np.min(z_chk[1]))
    max_y = float(np.max(z_chk[1]))
    dom_viol = max(0.0, -min_y, max_y - L)

    # Diagnostic tolerances for continuous agreement with discrete collocation
    end_tol_m = max(0.10, 1.5e-3 * L)
    dom_tol_m = max(0.02, 5.0e-4 * L)
    cont_feas = bool(end_err <= end_tol_m and dom_viol <= dom_tol_m)

    return {
        "continuous_ode_success": True,
        "continuous_ode_endpoint_error_m": end_err,
        "continuous_ode_terminal_dx_m": dx_end,
        "continuous_ode_terminal_dy_m": dy_end,
        "continuous_min_y_m": min_y,
        "continuous_max_y_m": max_y,
        "continuous_domain_violation_m": dom_viol,
        "continuous_trajectory_feasible": cont_feas,
        "ode_integrator": method_name,
    }


def simulate_open_loop_dynamic_execution(
    kin_result: NavigationResult,
    flow: LongitudinalFlow | FlowField,
    boat: DynamicBoatParameters,
    *,
    river_width_m: float,
    start_condition: StartCondition = "cold_start",
    n_samples: int = 501,
    lower_bank_contact_tol_m: float = 1e-4,
    domain_exit_tol_m: float = 1e-2,
) -> dict[str, Any]:
    """Execute kinematic heading schedule theta_kin(t) in the dynamic point-mass boat model (Tasks P3E-3 & P3F-2).

    Integrates the unmodified Newtonian point-mass equations without artificial transverse-force
    clamping and exports unclipped trajectory coordinates together with explicit bank-contact
    and domain-exit event diagnostics.
    """
    if not kin_result.success or kin_result.time.size < 2:
        return {"success": False}

    L = float(river_width_m)
    V = boat.terminal_speed_m_s
    Fp = boat.propulsion_force_n
    kd = boat.drag_coeff_kg_m
    meff = boat.effective_mass_kg
    St_b = boat.stokes_number(L)
    phys_flow = _as_physical_2d_flow(flow, L, V)

    t_src, u_idx = np.unique(kin_result.time, return_index=True)
    th_src = np.unwrap(kin_result.heading[u_idx])
    T_kin = float(kin_result.crossing_time)

    th_fn = interp1d(
        t_src,
        th_src,
        kind="linear",
        bounds_error=False,
        fill_value=(float(th_src[0]), float(th_src[-1])),
    )

    x0 = float(kin_result.x[0])
    y0 = float(kin_result.y[0])
    u0 = phys_flow.velocity(x0, min(L, max(0.0, y0)))
    if start_condition == "cold_start":
        vx0 = float(u0[0])
        vy0 = float(u0[1])
    else:
        th0 = float(th_src[0])
        vx0 = float(u0[0]) + V * math.cos(th0)
        vy0 = float(u0[1]) + V * math.sin(th0)

    def _rhs(t_val: float, state: NDArray[np.float64]) -> NDArray[np.float64]:
        xv, yv, vxv, vyv = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        yc_eval = min(L, max(0.0, yv))
        u_loc = phys_flow.velocity(xv, yc_eval)
        vrx = vxv - float(u_loc[0])
        vry = vyv - float(u_loc[1])
        vr_mag = math.hypot(vrx, vry)
        th_v = float(th_fn(t_val))
        ax = (Fp * math.cos(th_v) - kd * vr_mag * vrx) / meff
        ay = (Fp * math.sin(th_v) - kd * vr_mag * vry) / meff
        return np.array([vxv, vyv, ax, ay], dtype=np.float64)

    def _event_top(_t: float, state: NDArray[np.float64]) -> float:
        return float(state[1] - L)

    _event_top.terminal = True  # type: ignore[attr-defined]
    _event_top.direction = 1.0  # type: ignore[attr-defined]

    def _event_lower_contact(_t: float, state: NDArray[np.float64]) -> float:
        return float(state[1] + lower_bank_contact_tol_m)

    _event_lower_contact.terminal = False  # type: ignore[attr-defined]
    _event_lower_contact.direction = -1.0  # type: ignore[attr-defined]

    def _event_lower_exit(_t: float, state: NDArray[np.float64]) -> float:
        return float(state[1] + domain_exit_tol_m)

    _event_lower_exit.terminal = False  # type: ignore[attr-defined]
    _event_lower_exit.direction = -1.0  # type: ignore[attr-defined]

    def _event_runaway(_t: float, state: NDArray[np.float64]) -> float:
        return float(state[1] + 0.5 * L)

    _event_runaway.terminal = True  # type: ignore[attr-defined]
    _event_runaway.direction = -1.0  # type: ignore[attr-defined]

    t_max = 2.5 * T_kin
    method_name = "Radau" if St_b <= 0.03 else "DOP853"
    sol = solve_ivp(
        _rhs,
        (0.0, t_max),
        np.array([x0, y0, vx0, vy0], dtype=np.float64),
        method=method_name,
        rtol=1e-9,
        atol=1e-11,
        events=[_event_top, _event_lower_contact, _event_lower_exit, _event_runaway],
        dense_output=True,
    )
    if not sol.success or sol.sol is None:
        return {"success": False}

    reached_top_event = len(sol.t_events[0]) > 0
    contact_event = len(sol.t_events[1]) > 0
    lower_exit_event = len(sol.t_events[2]) > 0

    if reached_top_event:
        t_end = float(sol.t_events[0][0])
        reached_bank = True
    else:
        t_end = float(sol.t[-1])
        reached_bank = False

    dest = kin_result.metadata.get("destination", (0.0, L))
    dest_x = float(dest[0]) if isinstance(dest, (tuple, list)) else 0.0
    dest_y = float(dest[1]) if isinstance(dest, (tuple, list)) else L

    t_eval_kin = min(T_kin, t_end)
    z_at_tkin = sol.sol(t_eval_kin)
    pos_err_at_tkin = math.hypot(float(z_at_tkin[0]) - dest_x, float(z_at_tkin[1]) - dest_y)
    z_end = sol.sol(t_end)
    bank_miss_x = float(z_end[0] - dest_x) if reached_bank else math.nan

    t_grid = np.linspace(0.0, t_end, n_samples, dtype=np.float64)
    z_grid = sol.sol(t_grid)
    raw_x = z_grid[0].copy()
    raw_y = z_grid[1].copy()

    raw_min_y = float(np.min(raw_y))
    raw_max_y = float(np.max(raw_y))
    dom_violation_m = max(0.0, -raw_min_y, raw_max_y - L)
    bank_contact = bool(contact_event or raw_min_y < -lower_bank_contact_tol_m)
    domain_exit = bool(lower_exit_event or raw_min_y < -domain_exit_tol_m or raw_max_y > L + domain_exit_tol_m)
    first_exit_t = float(sol.t_events[2][0]) if lower_exit_event else math.nan

    if domain_exit:
        outcome = "domain_exit_lower_bank" if raw_min_y < -domain_exit_tol_m else "domain_exit_upper_bank"
    elif bank_contact:
        outcome = "bank_contact_valid_arrival" if reached_bank else "bank_contact_incomplete"
    elif reached_bank:
        outcome = "valid_arrival"
    else:
        outcome = "in_domain_incomplete"

    wx_g, wy_g = phys_flow.velocity_grid(raw_x, np.clip(raw_y, 0.0, L))
    vr_speed = np.hypot(z_grid[2] - wx_g, z_grid[3] - wy_g)

    return {
        "success": True,
        "navigation_outcome": outcome,
        "reached_opposite_bank": reached_bank,
        "bank_contact_detected": bank_contact,
        "domain_exit_detected": domain_exit,
        "first_domain_exit_time_s": first_exit_t,
        "raw_min_y_m": raw_min_y,
        "raw_max_y_m": raw_max_y,
        "domain_violation_m": dom_violation_m,
        "planned_kinematic_time_s": T_kin,
        "evaluated_at_time_s": t_eval_kin,
        "bank_arrival_time_s": t_end if reached_bank else math.nan,
        "pos_error_at_T_kin_m": pos_err_at_tkin,
        "dx_at_T_kin_m": float(z_at_tkin[0] - dest_x),
        "dy_at_T_kin_m": float(z_at_tkin[1] - dest_y),
        "longitudinal_bank_miss_m": bank_miss_x,
        "max_relative_speed_m_s": float(np.max(vr_speed)),
        "max_relative_speed_dev_m_s": float(np.max(np.abs(vr_speed - V))),
        "time_s": t_grid,
        "x_m": raw_x,
        "y_m": raw_y,
        "vx_m_s": z_grid[2].copy(),
        "vy_m_s": z_grid[3].copy(),
        "heading_rad": np.asarray(th_fn(t_grid), dtype=np.float64),
        "current_x_m_s": wx_g,
        "current_y_m_s": wy_g,
    }


def _solve_dynamic_collocation_stage(
    dimless_flow: FlowField,
    X_A: float,
    Y_A: float,
    X_B: float,
    Y_B: float,
    wA_x: float,
    wA_y: float,
    St_b: float,
    start_condition: StartCondition,
    N: int,
    seed_trajs: list[
        tuple[
            str,
            NDArray[np.float64],  # s_in
            NDArray[np.float64],  # X_in
            NDArray[np.float64],  # Y_in
            NDArray[np.float64],  # Vx_in
            NDArray[np.float64],  # Vy_in
            NDArray[np.float64],  # th_in
            float,                # tau_in
        ]
    ],
    maxiter: int,
    ftol: float,
) -> tuple[
    list[
        tuple[
            str,
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            float,
            float,
            bool,
            int,
            str,
        ]
    ],
    list[dict[str, Any]],
]:
    """Run St_b-balanced 4-state trapezoidal collocation across all supplied seeds without premature termination."""
    h = 1.0 / N
    s_nodes = np.linspace(0.0, 1.0, N + 1, dtype=np.float64)
    n_int = N - 1
    off_X = 0
    off_Y = n_int
    off_Vx = 2 * n_int
    off_Vy = off_Vx + (N + 1)
    off_th = off_Vy + (N + 1)
    idx_tau = off_th + (N + 1)
    n_vars = idx_tau + 1

    def _unpack(
        z: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
        Xf = np.empty(N + 1, dtype=np.float64)
        Yf = np.empty(N + 1, dtype=np.float64)
        Xf[0], Xf[-1] = X_A, X_B
        Yf[0], Yf[-1] = Y_A, Y_B
        Xf[1:-1] = z[off_X : off_X + n_int]
        Yf[1:-1] = z[off_Y : off_Y + n_int]
        Vxf = z[off_Vx : off_Vx + N + 1]
        Vyf = z[off_Vy : off_Vy + N + 1]
        thf = z[off_th : off_th + N + 1]
        return Xf, Yf, Vxf, Vyf, thf, float(z[idx_tau])

    grad_obj = np.zeros(n_vars, dtype=np.float64)
    grad_obj[idx_tau] = 1.0

    def _obj(z: NDArray[np.float64]) -> float:
        return float(z[idx_tau])

    def _obj_jac(_z: NDArray[np.float64]) -> NDArray[np.float64]:
        return grad_obj

    eps_vr2 = 1e-12
    # Multiply momentum rows by min(1.0, St_b / 0.1) so Jacobian stays O(1) as St_b -> 0 while preserving exact St_b ~ 0.13 scaling
    mom_scale = min(1.0, St_b / 0.10)
    eff_inv_St = mom_scale / St_b

    def _eq_fun(z: NDArray[np.float64]) -> NDArray[np.float64]:
        Xf, Yf, Vxf, Vyf, thf, tau_v = _unpack(z)
        wx, wy = dimless_flow.velocity_grid(Xf, Yf)
        vrx = Vxf - wx
        vry = Vyf - wy
        vrm = np.sqrt(vrx * vrx + vry * vry + eps_vr2)
        fx_m = eff_inv_St * (np.cos(thf) - vrm * vrx)
        fy_m = eff_inv_St * (np.sin(thf) - vrm * vry)

        alpha = 0.5 * h * tau_v
        c_x = (Xf[1:] - Xf[:-1]) - alpha * (Vxf[:-1] + Vxf[1:])
        c_y = (Yf[1:] - Yf[:-1]) - alpha * (Vyf[:-1] + Vyf[1:])
        c_vx = mom_scale * (Vxf[1:] - Vxf[:-1]) - alpha * (fx_m[:-1] + fx_m[1:])
        c_vy = mom_scale * (Vyf[1:] - Vyf[:-1]) - alpha * (fy_m[:-1] + fy_m[1:])

        if start_condition == "cold_start":
            ic_x = Vxf[0] - wA_x
            ic_y = Vyf[0] - wA_y
        else:
            ic_x = Vxf[0] - (wA_x + math.cos(float(thf[0])))
            ic_y = Vyf[0] - (wA_y + math.sin(float(thf[0])))

        return np.concatenate([c_x, c_y, c_vx, c_vy, np.array([ic_x, ic_y], dtype=np.float64)])

    def _raw_unscaled_defect(z: NDArray[np.float64]) -> float:
        eq = _eq_fun(z)
        d_pos = float(np.max(np.abs(eq[: 2 * N])))
        d_vel = float(np.max(np.abs(eq[2 * N : 4 * N]))) / max(mom_scale, 1e-6)
        d_ic = float(np.max(np.abs(eq[4 * N :])))
        return max(d_pos, min(d_vel, float(np.max(np.abs(eq[2 * N : 4 * N])))), d_ic)

    def _eq_jac(z: NDArray[np.float64]) -> NDArray[np.float64]:
        Xf, Yf, Vxf, Vyf, thf, tau_v = _unpack(z)
        wx, wy, j00, j01, j10, j11 = dimless_flow.velocity_and_jacobian_grid(Xf, Yf)

        vrx = Vxf - wx
        vry = Vyf - wy
        vrm = np.sqrt(vrx * vrx + vry * vry + eps_vr2)
        c_th = np.cos(thf)
        s_th = np.sin(thf)
        fx_m = eff_inv_St * (c_th - vrm * vrx)
        fy_m = eff_inv_St * (s_th - vrm * vry)

        dDx_dvrx = vrm + (vrx * vrx) / vrm
        dDx_dvry = (vrx * vry) / vrm
        dDy_dvrx = dDx_dvry
        dDy_dvry = vrm + (vry * vry) / vrm

        dax_dVx = -eff_inv_St * dDx_dvrx
        dax_dVy = -eff_inv_St * dDx_dvry
        day_dVx = -eff_inv_St * dDy_dvrx
        day_dVy = -eff_inv_St * dDy_dvry

        dax_dX = -dax_dVx * j00 - dax_dVy * j10
        dax_dY = -dax_dVx * j01 - dax_dVy * j11
        day_dX = -day_dVx * j00 - day_dVy * j10
        day_dY = -day_dVx * j01 - day_dVy * j11

        dax_dth = -eff_inv_St * s_th
        day_dth = eff_inv_St * c_th

        alpha = 0.5 * h * tau_v
        J_mat = np.zeros((4 * N + 2, n_vars), dtype=np.float64)
        ks = np.arange(N)

        k_l = ks[1:]
        J_mat[k_l, off_X + (k_l - 1)] = -1.0
        J_mat[N + k_l, off_Y + (k_l - 1)] = -1.0
        k_r = ks[:-1]
        J_mat[k_r, off_X + k_r] = 1.0
        J_mat[N + k_r, off_Y + k_r] = 1.0

        J_mat[ks, off_Vx + ks] = -alpha
        J_mat[ks, off_Vx + ks + 1] = -alpha
        J_mat[N + ks, off_Vy + ks] = -alpha
        J_mat[N + ks, off_Vy + ks + 1] = -alpha
        J_mat[ks, idx_tau] = -0.5 * h * (Vxf[:-1] + Vxf[1:])
        J_mat[N + ks, idx_tau] = -0.5 * h * (Vyf[:-1] + Vyf[1:])

        r_vx = 2 * N + ks
        r_vy = 3 * N + ks

        J_mat[2 * N + k_l, off_X + (k_l - 1)] += -alpha * dax_dX[k_l]
        J_mat[2 * N + k_l, off_Y + (k_l - 1)] += -alpha * dax_dY[k_l]
        J_mat[3 * N + k_l, off_X + (k_l - 1)] += -alpha * day_dX[k_l]
        J_mat[3 * N + k_l, off_Y + (k_l - 1)] += -alpha * day_dY[k_l]

        J_mat[2 * N + k_r, off_X + k_r] += -alpha * dax_dX[k_r + 1]
        J_mat[2 * N + k_r, off_Y + k_r] += -alpha * dax_dY[k_r + 1]
        J_mat[3 * N + k_r, off_X + k_r] += -alpha * day_dX[k_r + 1]
        J_mat[3 * N + k_r, off_Y + k_r] += -alpha * day_dY[k_r + 1]

        J_mat[r_vx, off_Vx + ks] += -mom_scale - alpha * dax_dVx[ks]
        J_mat[r_vx, off_Vx + ks + 1] += mom_scale - alpha * dax_dVx[ks + 1]
        J_mat[r_vx, off_Vy + ks] += -alpha * dax_dVy[ks]
        J_mat[r_vx, off_Vy + ks + 1] += -alpha * dax_dVy[ks + 1]

        J_mat[r_vy, off_Vy + ks] += -mom_scale - alpha * day_dVy[ks]
        J_mat[r_vy, off_Vy + ks + 1] += mom_scale - alpha * day_dVy[ks + 1]
        J_mat[r_vy, off_Vx + ks] += -alpha * day_dVx[ks]
        J_mat[r_vy, off_Vx + ks + 1] += -alpha * day_dVx[ks + 1]

        J_mat[r_vx, off_th + ks] += -alpha * dax_dth[ks]
        J_mat[r_vx, off_th + ks + 1] += -alpha * dax_dth[ks + 1]
        J_mat[r_vy, off_th + ks] += -alpha * day_dth[ks]
        J_mat[r_vy, off_th + ks + 1] += -alpha * day_dth[ks + 1]

        J_mat[r_vx, idx_tau] = -0.5 * h * (fx_m[:-1] + fx_m[1:])
        J_mat[r_vy, idx_tau] = -0.5 * h * (fy_m[:-1] + fy_m[1:])

        J_mat[4 * N, off_Vx] = 1.0
        J_mat[4 * N + 1, off_Vy] = 1.0
        if start_condition == "cruising_start":
            J_mat[4 * N, off_th] = math.sin(float(thf[0]))
            J_mat[4 * N + 1, off_th] = -math.cos(float(thf[0]))

        return J_mat

    bounds: list[tuple[float | None, float | None]] = (
        [(-12.0, 12.0)] * n_int
        + [(0.0, 1.0)] * n_int
        + [(-6.0, 6.0)] * (N + 1)
        + [(-4.0, 4.0)] * (N + 1)
        + [(-2.0 * math.pi, 3.0 * math.pi)] * (N + 1)
        + [(1e-2, 45.0)]
    )

    candidates: list[
        tuple[
            str,
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            float,
            float,
            bool,
            int,
            str,
        ]
    ] = []
    seed_records: list[dict[str, Any]] = []

    for seed_label, s_in, X_in, Y_in, Vx_in, Vy_in, th_in, tau_in in seed_trajs:
        z0 = np.zeros(n_vars, dtype=np.float64)
        z0[off_X : off_X + n_int] = np.interp(s_nodes, s_in, X_in)[1:-1]
        z0[off_Y : off_Y + n_int] = np.clip(np.interp(s_nodes, s_in, Y_in)[1:-1], 1e-4, 1.0 - 1e-4)
        z0[off_Vx : off_Vx + N + 1] = np.interp(s_nodes, s_in, Vx_in)
        z0[off_Vy : off_Vy + N + 1] = np.interp(s_nodes, s_in, Vy_in)
        z0[off_th : off_th + N + 1] = np.interp(s_nodes, s_in, np.unwrap(th_in))
        z0[idx_tau] = max(2e-2, min(44.5, float(tau_in)))
        if start_condition == "cold_start":
            z0[off_Vx] = wA_x
            z0[off_Vy] = wA_y
        else:
            th0_v = float(z0[off_th])
            z0[off_Vx] = wA_x + math.cos(th0_v)
            z0[off_Vy] = wA_y + math.sin(th0_v)

        res_opt = minimize(
            _obj,
            z0,
            jac=_obj_jac,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "eq", "fun": _eq_fun, "jac": _eq_jac}],
            options={"maxiter": maxiter, "ftol": ftol, "disp": False},
        )
        eq_scaled_err = float(np.max(np.abs(_eq_fun(res_opt.x))))
        raw_def = _raw_unscaled_defect(res_opt.x)
        tau_c = float(res_opt.x[idx_tau])
        opt_ok = bool(res_opt.success)
        opt_status = int(res_opt.status)
        opt_msg = str(res_opt.message)
        disc_feas = bool(eq_scaled_err <= 2e-5 and 1e-2 < tau_c < 44.9)

        seed_records.append(
            {
                "seed_label": seed_label,
                "n_intervals": N,
                "optimizer_success": opt_ok,
                "optimizer_status": opt_status,
                "optimizer_message": opt_msg,
                "discrete_feasible": disc_feas,
                "tau_f": tau_c,
                "max_collocation_defect_dimless": max(eq_scaled_err, raw_def),
                "nit": int(res_opt.nit),
            }
        )

        if disc_feas:
            Xo, Yo, Vxo, Vyo, tho, _ = _unpack(res_opt.x)
            mean_x = float(np.mean(Xo))
            cand_item = (
                seed_label,
                s_nodes,
                Xo,
                Yo,
                Vxo,
                Vyo,
                tho,
                tau_c,
                max(eq_scaled_err, raw_def),
                opt_ok,
                opt_status,
                opt_msg,
            )
            is_dup = False
            for idx_b, br in enumerate(candidates):
                if abs(tau_c - br[7]) <= 2e-3 and abs(mean_x - float(np.mean(br[2]))) <= 1.5e-2:
                    is_dup = True
                    # Prefer converged optimizer status first, then smaller crossing time
                    better = (opt_ok and not br[9]) or ((opt_ok == br[9]) and tau_c < br[7])
                    if better:
                        candidates[idx_b] = cand_item
                    break
            if not is_dup:
                candidates.append(cand_item)

    # Sort putting optimizer_success=True candidates first, ordered ascending by tau_f
    candidates.sort(key=lambda c: (0 if c[9] else 1, c[7]))
    return candidates, seed_records


def solve_dynamic_minimum_time(
    flow: LongitudinalFlow | FlowField,
    river_width_m: float,
    boat: DynamicBoatParameters,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    start_condition: StartCondition = "cold_start",
    kinematic_seed: NavigationResult | None = None,
    n_intervals: int = 120,
    maxiter: int = 500,
    ftol: float = 1e-9,
    n_samples: int = 501,
) -> dict[str, Any]:
    """Reoptimize minimum-time trajectory for the dynamic point-mass boat via multi-start collocation (Tasks P3E-4, P3F-1, P3F-3).

    Evaluates all principal initial guesses on the exploration mesh without premature termination,
    refines distinct branches across progressive collocation meshes, records optimizer convergence
    separately from discrete defect feasibility, and validates the final control schedule via
    independent continuous ODE integration.
    """
    L = float(river_width_m)
    V = boat.terminal_speed_m_s
    phys_flow = _as_physical_2d_flow(flow, L, V)

    pt_a = (0.0, 0.0) if start is None else (float(start[0]), float(start[1]))
    pt_b = (0.0, L) if destination is None else (float(destination[0]), float(destination[1]))
    u_start = phys_flow.velocity(pt_a[0], min(L, max(0.0, pt_a[1])))

    N = int(n_intervals)
    if N < 12:
        raise ValueError(f"n_intervals must be >= 12, got {N}.")

    dimless_flow = phys_flow.as_dimensionless(river_width=L, boat_speed=V)
    X_A, Y_A = pt_a[0] / L, pt_a[1] / L
    X_B, Y_B = pt_b[0] / L, pt_b[1] / L
    wA_x, wA_y = float(u_start[0]) / V, float(u_start[1]) / V
    St_b = boat.stokes_number(L)

    # Construct principal multi-start initializations (evaluated completely on discovery mesh!)
    s_base = np.linspace(0.0, 1.0, 61, dtype=np.float64)
    X_lin = X_A + (X_B - X_A) * s_base
    Y_lin = np.clip(Y_A + (Y_B - Y_A) * s_base, 1e-3, 1.0 - 1e-3)
    init_seeds: list[
        tuple[
            str,
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            float,
        ]
    ] = []

    if kinematic_seed is not None and kinematic_seed.success and kinematic_seed.time.size >= 2:
        s_ks = np.linspace(0.0, 1.0, int(kinematic_seed.x.size), dtype=np.float64)
        tau_k = kinematic_seed.normalized_time + (St_b * math.log(2.0) if start_condition == "cold_start" else 0.0)
        init_seeds.append(
            (
                "kinematic_optimal_seed",
                s_ks,
                kinematic_seed.x / L,
                np.clip(kinematic_seed.y / L, 1e-4, 1.0 - 1e-4),
                kinematic_seed.ground_velocity[:, 0] / V,
                kinematic_seed.ground_velocity[:, 1] / V,
                np.unwrap(kinematic_seed.heading),
                tau_k,
            )
        )

    for s_lbl, bow_x, th_0, tau_0 in [
        ("smooth_upstream_chord", -0.15, 0.72 * math.pi, 1.75),
        ("deep_upstream_arc", -0.55, 0.88 * math.pi, 2.35),
        ("downstream_sweep_chord", 0.12, 0.58 * math.pi, 1.55),
    ]:
        wx_b, wy_b = dimless_flow.velocity_grid(X_lin + bow_x * np.sin(math.pi * s_base), Y_lin)
        init_seeds.append(
            (
                s_lbl,
                s_base,
                X_lin + bow_x * np.sin(math.pi * s_base),
                Y_lin,
                wx_b + math.cos(th_0),
                wy_b + math.sin(th_0),
                np.full_like(s_base, th_0),
                tau_0,
            )
        )

    all_seed_records: list[dict[str, Any]] = []
    prev_stage_tau = math.nan

    if N <= 45:
        cands, recs = _solve_dynamic_collocation_stage(
            dimless_flow, X_A, Y_A, X_B, Y_B, wA_x, wA_y, St_b, start_condition, N, init_seeds, maxiter, ftol
        )
        all_seed_records.extend(recs)
    else:
        n_explore = 32
        cands_c, recs_c = _solve_dynamic_collocation_stage(
            dimless_flow,
            X_A,
            Y_A,
            X_B,
            Y_B,
            wA_x,
            wA_y,
            St_b,
            start_condition,
            n_explore,
            init_seeds,
            min(maxiter, 260),
            max(ftol, 1e-8),
        )
        all_seed_records.extend(recs_c)
        if not cands_c:
            return {
                "success": False,
                "start_condition": start_condition,
                "optimizer_success": False,
                "optimizer_termination_message": "No feasible trajectory discovered on coarse multi-start mesh.",
                "seed_diagnostics": all_seed_records,
            }

        # Progressive refinement through midpoint mesh N_mid -> N so mesh_crossing_time_change_pct is always measured
        active = [(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]) for c in cands_c[:2]]
        n_mid = max(48, N // 2)
        if n_mid < N - 10:
            cands_m, recs_m = _solve_dynamic_collocation_stage(
                dimless_flow,
                X_A,
                Y_A,
                X_B,
                Y_B,
                wA_x,
                wA_y,
                St_b,
                start_condition,
                n_mid,
                active,
                min(maxiter, 200),
                max(ftol, 1e-9),
            )
            all_seed_records.extend(recs_m)
            if cands_m:
                prev_stage_tau = cands_m[0][7]
                active = [(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]) for c in cands_m[:2]]
        else:
            prev_stage_tau = cands_c[0][7]

        cands, recs_f = _solve_dynamic_collocation_stage(
            dimless_flow,
            X_A,
            Y_A,
            X_B,
            Y_B,
            wA_x,
            wA_y,
            St_b,
            start_condition,
            N,
            active,
            min(maxiter, 220),
            ftol,
        )
        all_seed_records.extend(recs_f)

    if not cands:
        return {
            "success": False,
            "start_condition": start_condition,
            "optimizer_success": False,
            "optimizer_termination_message": "Fine collocation stage did not satisfy discrete feasibility.",
            "seed_diagnostics": all_seed_records,
        }

    (
        selected_seed,
        s_nodes,
        Xf,
        Yf,
        Vxf,
        Vyf,
        thf,
        tau_best,
        max_def,
        opt_ok,
        opt_status,
        opt_msg,
    ) = cands[0]

    T_dyn = tau_best * (L / V)
    mesh_chg_pct = (
        100.0 * abs(tau_best - prev_stage_tau) / prev_stage_tau
        if (math.isfinite(prev_stage_tau) and prev_stage_tau > 0.0)
        else math.nan
    )

    # Independent continuous ODE integration validation (Task P3F-1)
    ode_val = integrate_dynamic_control_feasibility(
        flow,
        L,
        boat,
        start=pt_a,
        destination=pt_b,
        start_condition=start_condition,
        s_nodes=s_nodes,
        theta_nodes=thf,
        crossing_time_s=T_dyn,
    )
    cont_feas = bool(ode_val["continuous_trajectory_feasible"])
    if opt_ok and cont_feas:
        sol_class = "converged_and_continuously_feasible"
    elif opt_ok and (not cont_feas):
        sol_class = "converged_discrete_continuous_drift"
    elif (not opt_ok) and cont_feas:
        sol_class = "feasible_continuously_validated_unflagged_optimizer"
    else:
        sol_class = "discrete_feasible_only"

    s_out = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    X_o = np.interp(s_out, s_nodes, Xf)
    Y_o = np.interp(s_out, s_nodes, Yf)
    Vx_o = np.interp(s_out, s_nodes, Vxf)
    Vy_o = np.interp(s_out, s_nodes, Vyf)
    th_o = np.interp(s_out, s_nodes, np.unwrap(thf))

    t_o = s_out * T_dyn
    x_o = X_o * L
    y_o = Y_o * L
    vx_o = Vx_o * V
    vy_o = Vy_o * V
    wx_o, wy_o = dimless_flow.velocity_grid(X_o, np.clip(Y_o, 0.0, 1.0))
    ux_o = wx_o * V
    uy_o = wy_o * V
    vr_spd = np.hypot(vx_o - ux_o, vy_o - uy_o)

    return {
        "success": True,
        "start_condition": start_condition,
        "selected_seed": selected_seed,
        "num_distinct_feasible_branches": len(cands),
        "n_collocation_intervals": N,
        "crossing_time_s": T_dyn,
        "normalized_time": tau_best,
        "path_length_m": compute_arc_length(x_o, y_o),
        "discrete_collocation_feasible": True,
        "max_collocation_defect_dimless": max_def,
        "optimizer_success": opt_ok,
        "optimizer_status": opt_status,
        "optimizer_termination_message": opt_msg,
        "mesh_crossing_time_change_pct": mesh_chg_pct,
        **ode_val,
        "solution_classification": sol_class,
        "optimality_evidence": "multi_start_local_collocation_candidate_no_global_certificate",
        "min_x_m": float(np.min(x_o)),
        "max_x_m": float(np.max(x_o)),
        "max_upstream_excursion_m": max(0.0, -float(np.min(x_o - pt_a[0]))),
        "max_relative_speed_m_s": float(np.max(vr_spd)),
        "min_relative_speed_m_s": float(np.min(vr_spd)),
        "max_relative_speed_dev_m_s": float(np.max(np.abs(vr_spd - V))),
        "seed_diagnostics": all_seed_records,
        "time_s": t_o,
        "x_m": x_o,
        "y_m": y_o,
        "vx_m_s": vx_o,
        "vy_m_s": vy_o,
        "heading_rad": th_o,
        "current_x_m_s": ux_o,
        "current_y_m_s": uy_o,
        "relative_speed_m_s": vr_spd,
    }
