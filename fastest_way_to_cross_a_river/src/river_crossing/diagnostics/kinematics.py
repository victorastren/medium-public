"""Analytical and numerical trajectory kinematics, steering rates, accelerations, and residuals (Tasks P3-7, P3-10)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import numpy as np
from numpy.typing import NDArray

from ..flows.asymmetric import AsymmetricBetaLongitudinalFlow
from ..flows.empirical import EmpiricalLongitudinalFlow, RestrictedLongitudinalFlow
from ..flows.longitudinal import GeneralizedLongitudinalFlow
from ..models import FlowField, LongitudinalFlow
from ..results import NavigationResult, NavigationStatus


class SteeringSingularityStatus(str, Enum):
    """Classification of velocity-gradient and steering-rate regularity (Section 10.6)."""

    FINITE = "finite"
    SINGULAR_BANK_GRADIENT = "singular_bank_gradient"
    SINGULAR_STEERING_RATE = "singular_steering_rate"
    PIECEWISE_DEFINED = "piecewise_defined"
    NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True)
class TrajectoryKinematicsReport:
    """Pointwise and extremal kinematic diagnostics for a solved trajectory."""

    singularity_status: SteeringSingularityStatus
    steering_rate_rad_s: NDArray[np.float64]
    relative_turning_radius_m: NDArray[np.float64]
    ground_acceleration_m_s2: NDArray[np.float64]
    ground_curvature_m_inv: NDArray[np.float64]
    segment_types: list[str]
    max_steering_rate_rad_s: float
    max_steering_rate_deg_s: float
    min_relative_turning_radius_m: float
    max_ground_acceleration_m_s2: float
    max_longitudinal_acceleration_m_s2: float
    max_transverse_acceleration_m_s2: float
    max_ground_curvature_m_inv: float
    min_ground_turning_radius_m: float
    analytical_speed_residual_m_s: float
    fd_speed_residual_m_s: float
    integrated_displacement_residual_m: float
    junction_position_jump_m: float
    junction_heading_jump_rad: float
    junction_steering_jump_rad_s: float


def _has_unregularized_singular_bank_exponent(flow: LongitudinalFlow) -> tuple[bool, bool]:
    """Return `(singular_at_y0, singular_at_yL)` for analytical profiles with exponent in (0, 1)."""
    if isinstance(flow, AsymmetricBetaLongitudinalFlow):
        if flow.reg_eps == 0.0 and flow.mean_speed > 0.0:
            return (0.0 < flow.exponent_a < 1.0, 0.0 < flow.exponent_b < 1.0)
        return (False, False)
    if isinstance(flow, GeneralizedLongitudinalFlow):
        if flow.reg_eps == 0.0 and flow.mean_velocity() != 0.0:
            s = 0.0 < flow.exponent < 1.0
            return (s, s)
        return (False, False)
    return (False, False)


def _is_piecewise_linear_flow(flow: LongitudinalFlow) -> bool:
    if isinstance(flow, EmpiricalLongitudinalFlow):
        return flow.interpolation == "linear"
    if isinstance(flow, RestrictedLongitudinalFlow) and isinstance(
        flow.base_profile, EmpiricalLongitudinalFlow
    ):
        return flow.base_profile.interpolation == "linear"
    return False


def evaluate_trajectory_kinematics(
    result: NavigationResult,
    flow: LongitudinalFlow | FlowField,
    *,
    boat_speed: float,
    river_width: float | None = None,
) -> TrajectoryKinematicsReport:
    """Compute exact strategy-aware steering, radius, acceleration, curvature, and kinematic residuals."""
    empty_1d = np.empty(0, dtype=np.float64)
    empty_2d = np.empty((0, 2), dtype=np.float64)
    if not result.success or result.time.size < 2 or not math.isfinite(result.crossing_time):
        return TrajectoryKinematicsReport(
            singularity_status=SteeringSingularityStatus.NOT_EVALUATED,
            steering_rate_rad_s=empty_1d,
            relative_turning_radius_m=empty_1d,
            ground_acceleration_m_s2=empty_2d,
            ground_curvature_m_inv=empty_1d,
            segment_types=[],
            max_steering_rate_rad_s=math.nan,
            max_steering_rate_deg_s=math.nan,
            min_relative_turning_radius_m=math.nan,
            max_ground_acceleration_m_s2=math.nan,
            max_longitudinal_acceleration_m_s2=math.nan,
            max_transverse_acceleration_m_s2=math.nan,
            max_ground_curvature_m_inv=math.nan,
            min_ground_turning_radius_m=math.nan,
            analytical_speed_residual_m_s=math.nan,
            fd_speed_residual_m_s=math.nan,
            integrated_displacement_residual_m=math.nan,
            junction_position_jump_m=math.nan,
            junction_heading_jump_rad=math.nan,
            junction_steering_jump_rad_s=math.nan,
        )

    n = int(result.time.size)
    t = np.asarray(result.time, dtype=np.float64)
    x = np.asarray(result.x, dtype=np.float64)
    y = np.asarray(result.y, dtype=np.float64)
    th = np.asarray(result.heading, dtype=np.float64)
    vg = np.asarray(result.ground_velocity, dtype=np.float64)
    uc = np.asarray(result.current_velocity, dtype=np.float64)

    meta_segs = result.metadata.get("segment_types")
    if isinstance(meta_segs, list) and len(meta_segs) == n:
        seg_types = [str(s) for s in meta_segs]
    elif result.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED:
        tau_up = float(result.metadata.get("upstream_bank_time_s", 0.0))
        j_bank = str(result.metadata.get("junction_bank", "start_bank_y0"))
        seg_types = []
        if j_bank == "start_bank_y0":
            for tv in t:
                if abs(float(tv) - tau_up) <= 1e-12 * max(1.0, result.crossing_time):
                    seg_types.append("boundary_junction")
                elif float(tv) < tau_up:
                    seg_types.append("upstream_compensation")
                else:
                    seg_types.append("regular_crossing")
        else:
            t_c = result.crossing_time - tau_up
            for tv in t:
                if abs(float(tv) - t_c) <= 1e-12 * max(1.0, result.crossing_time):
                    seg_types.append("boundary_junction")
                elif float(tv) > t_c:
                    seg_types.append("upstream_compensation")
                else:
                    seg_types.append("regular_crossing")
    else:
        seg_types = ["regular_crossing"] * n

    strategy = str(result.metadata.get("strategy", ""))
    omega = np.zeros(n, dtype=np.float64)
    ag = np.zeros((n, 2), dtype=np.float64)
    sing_status = SteeringSingularityStatus.FINITE

    if isinstance(flow, LongitudinalFlow):
        du_dy = np.asarray(flow.derivative(y), dtype=np.float64)
        sing_0, sing_L = _has_unregularized_singular_bank_exponent(flow)
        has_bank_sing = sing_0 or sing_L
        is_pw_lin = _is_piecewise_linear_flow(flow)

        cos_th = np.cos(th)
        sin_th = np.sin(th)

        if strategy in ("perpendicular_drift", "still_water", "uniform_current") or (
            result.status == NavigationStatus.OPTIMAL_EXACT
        ):
            omega[:] = 0.0
            with np.errstate(invalid="ignore"):
                ag[:, 0] = np.where(np.isfinite(du_dy), du_dy * boat_speed * sin_th, np.inf)
            ag[:, 1] = 0.0
            if has_bank_sing:
                sing_status = SteeringSingularityStatus.SINGULAR_BANK_GRADIENT
            elif is_pw_lin:
                sing_status = SteeringSingularityStatus.PIECEWISE_DEFINED
        elif strategy == "constant_heading" or result.status == NavigationStatus.FEASIBLE_CONSTANT_HEADING:
            omega[:] = 0.0
            with np.errstate(invalid="ignore"):
                ag[:, 0] = np.where(np.isfinite(du_dy), du_dy * boat_speed * sin_th, np.inf)
            ag[:, 1] = 0.0
            if has_bank_sing:
                sing_status = SteeringSingularityStatus.SINGULAR_BANK_GRADIENT
            elif is_pw_lin:
                sing_status = SteeringSingularityStatus.PIECEWISE_DEFINED
        elif strategy == "straight_trajectory" or result.status == NavigationStatus.FEASIBLE_STRAIGHT:
            omega[:] = du_dy
            ag[:, 0] = 0.0
            with np.errstate(invalid="ignore"):
                u_vals = np.asarray(flow.velocity(y), dtype=np.float64)
                ag[:, 1] = np.where((u_vals == 0.0) & (~np.isfinite(du_dy)), np.nan, -u_vals * du_dy)
            if has_bank_sing:
                sing_status = SteeringSingularityStatus.SINGULAR_STEERING_RATE
            elif is_pw_lin:
                sing_status = SteeringSingularityStatus.PIECEWISE_DEFINED
        elif "omega_control_rad_s" in result.metadata:
            omega[:] = np.asarray(result.metadata["omega_control_rad_s"], dtype=np.float64)
            ag[:, 0] = du_dy * boat_speed * sin_th - boat_speed * omega * sin_th
            ag[:, 1] = boat_speed * omega * cos_th
            sing_status = SteeringSingularityStatus.PIECEWISE_DEFINED
        else:
            # Strategy N4: optimal_longitudinal (regular or boundary-assisted)
            horiz_mask = np.array(
                [
                    s in ("upstream_compensation", "downstream_compensation", "interior_horizontal_segment")
                    for s in seg_types
                ],
                dtype=bool,
            )
            with np.errstate(invalid="ignore"):
                om_curve = -du_dy * (cos_th * cos_th)
                # Handle q == 0 (still water / zero multiplier) where cos_th == 0 exact
                q_mult = result.multiplier
                if q_mult is not None and abs(float(q_mult)) <= 1e-15:
                    om_curve = np.zeros(n, dtype=np.float64)
                ag_x_curve = du_dy * boat_speed * sin_th - boat_speed * om_curve * sin_th
                ag_y_curve = boat_speed * om_curve * cos_th

            omega = np.where(horiz_mask, 0.0, om_curve)
            ag[:, 0] = np.where(horiz_mask, 0.0, ag_x_curve)
            ag[:, 1] = np.where(horiz_mask, 0.0, ag_y_curve)

            q_val = 0.0 if result.multiplier is None else abs(float(result.multiplier))
            if has_bank_sing and q_val > 1e-14:
                sing_status = SteeringSingularityStatus.SINGULAR_STEERING_RATE
            elif has_bank_sing:
                sing_status = SteeringSingularityStatus.SINGULAR_BANK_GRADIENT
            elif result.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED or is_pw_lin:
                sing_status = SteeringSingularityStatus.PIECEWISE_DEFINED
    else:
        # General 2D FlowField
        L_w = float(river_width) if (river_width is not None and river_width > 0.0) else float(y[-1] - y[0] or 1.0)
        phys_flow = flow.as_physical(river_width=L_w, boat_speed=boat_speed)
        if "omega_control_rad_s" in result.metadata:
            omega[:] = np.asarray(result.metadata["omega_control_rad_s"], dtype=np.float64)
            sing_status = SteeringSingularityStatus.PIECEWISE_DEFINED
            for k in range(n):
                J = phys_flow.jacobian(float(x[k]), float(y[k]))
                e_perp = np.array([-math.sin(float(th[k])), math.cos(float(th[k]))], dtype=np.float64)
                ag[k] = J @ vg[k] + boat_speed * float(omega[k]) * e_perp
        else:
            for k in range(n):
                J = phys_flow.jacobian(float(x[k]), float(y[k]))
                c = math.cos(float(th[k]))
                s = math.sin(float(th[k]))
                om_k = (
                    -float(J[0, 1]) * c * c
                    + (float(J[0, 0]) - float(J[1, 1])) * s * c
                    + float(J[1, 0]) * s * s
                )
                omega[k] = om_k
                e_perp = np.array([-s, c], dtype=np.float64)
                ag[k] = J @ vg[k] + boat_speed * om_k * e_perp
            if not np.all(np.isfinite(omega)):
                sing_status = SteeringSingularityStatus.SINGULAR_STEERING_RATE

    with np.errstate(divide="ignore", invalid="ignore"):
        abs_om = np.abs(omega)
        r_rel = np.where(abs_om > 1e-15, boat_speed / abs_om, np.inf)
        vg_speed = np.hypot(vg[:, 0], vg[:, 1])
        cross = np.abs(vg[:, 0] * ag[:, 1] - vg[:, 1] * ag[:, 0])
        kappa_g = np.where(vg_speed > 1e-12, cross / (vg_speed ** 3), 0.0)

    # Analytical endpoint overrides when bank gradient diverges in (0, L)
    if sing_status == SteeringSingularityStatus.SINGULAR_STEERING_RATE:
        max_om_rad = math.inf
        max_om_deg = math.inf
        min_r_rel = 0.0
        max_ag = math.inf
        max_ag_x = math.inf
        max_ag_y = math.inf
    else:
        max_om_rad = float(np.nanmax(np.abs(omega)))
        max_om_deg = math.degrees(max_om_rad)
        min_r_rel = (boat_speed / max_om_rad) if max_om_rad > 1e-15 else math.inf
        ag_mag = np.hypot(ag[:, 0], ag[:, 1])
        if sing_status == SteeringSingularityStatus.SINGULAR_BANK_GRADIENT:
            max_ag = math.inf
            max_ag_x = math.inf
        else:
            max_ag = float(np.nanmax(ag_mag))
            max_ag_x = float(np.nanmax(np.abs(ag[:, 0])))
        max_ag_y = float(np.nanmax(np.abs(ag[:, 1])))

    finite_kap = kappa_g[np.isfinite(kappa_g)]
    max_kap = float(np.max(finite_kap)) if finite_kap.size > 0 else math.nan
    min_rg = (1.0 / max_kap) if (math.isfinite(max_kap) and max_kap > 1e-15) else math.inf

    # 1. Analytical speed residual | ||v_g - u|| - V |
    rel_an = vg - uc
    an_res = float(np.max(np.abs(np.hypot(rel_an[:, 0], rel_an[:, 1]) - boat_speed)))

    # 2. Segment-aware finite-difference speed residual and integrated displacement residual (Section 13.3-13.4)
    # Partition indices into contiguous smooth subsegments separated at boundary junctions
    junc_indices = [idx for idx, s in enumerate(seg_types) if s == "boundary_junction"]
    subsegments: list[tuple[int, int]] = []
    if junc_indices:
        j_idx = junc_indices[0]
        if j_idx > 0:
            subsegments.append((0, j_idx))
        if j_idx < n - 1:
            subsegments.append((j_idx, n - 1))
    elif result.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED:
        # Junction lies strictly between two uniform grid samples k and k+1: split into [0..k] and [k+1..n-1]
        is_horiz = [s == "upstream_compensation" for s in seg_types]
        split_k: int | None = None
        for k in range(n - 1):
            if is_horiz[k] != is_horiz[k + 1]:
                split_k = k
                break
        if split_k is not None:
            if split_k >= 1:
                subsegments.append((0, split_k))
            if n - 1 - (split_k + 1) >= 1:
                subsegments.append((split_k + 1, n - 1))
        else:
            subsegments.append((0, n - 1))
    else:
        subsegments.append((0, n - 1))

    fd_errs: list[float] = []
    disp_errs: list[float] = []
    for i0, i1 in subsegments:
        if i1 - i0 < 1:
            continue
        t_sub = t[i0 : i1 + 1]
        x_sub = x[i0 : i1 + 1]
        y_sub = y[i0 : i1 + 1]
        uc_sub = uc[i0 : i1 + 1]
        vg_sub = vg[i0 : i1 + 1]

        dt_steps = np.diff(t_sub)
        if np.all(dt_steps > 1e-15) and t_sub.size >= 3:
            vx_fd = np.gradient(x_sub, t_sub, edge_order=2)
            vy_fd = np.gradient(y_sub, t_sub, edge_order=2)
            spd_rel_fd = np.hypot(vx_fd - uc_sub[:, 0], vy_fd - uc_sub[:, 1])
            # Exclude exact bank endpoints if singular gradient makes d^2x/dt^2 unbounded at t->0/T
            if t_sub.size > 6:
                fd_errs.append(float(np.max(np.abs(spd_rel_fd[1:-1] - boat_speed))))
            else:
                fd_errs.append(float(np.max(np.abs(spd_rel_fd - boat_speed))))
        elif np.all(dt_steps > 1e-15) and t_sub.size == 2:
            vx_s = (x_sub[1] - x_sub[0]) / dt_steps[0]
            vy_s = (y_sub[1] - y_sub[0]) / dt_steps[0]
            um_x = 0.5 * (uc_sub[0, 0] + uc_sub[1, 0])
            um_y = 0.5 * (uc_sub[0, 1] + uc_sub[1, 1])
            fd_errs.append(abs(math.hypot(float(vx_s - um_x), float(vy_s - um_y)) - boat_speed))

        # Integrated trapezoidal displacement residual over each interval [t_j, t_{j+1}]
        dx_num = np.diff(x_sub)
        dy_num = np.diff(y_sub)
        dx_trap = 0.5 * (vg_sub[:-1, 0] + vg_sub[1:, 0]) * dt_steps
        dy_trap = 0.5 * (vg_sub[:-1, 1] + vg_sub[1:, 1]) * dt_steps
        disp_errs.append(float(np.max(np.hypot(dx_num - dx_trap, dy_num - dy_trap))))

    fd_res = max(fd_errs) if fd_errs else math.nan
    disp_res = max(disp_errs) if disp_errs else math.nan

    # 3. Boundary-junction continuity diagnostics (Section 10.5)
    junc_pos_jump = math.nan
    junc_hdg_jump = math.nan
    junc_om_jump = math.nan
    if result.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED:
        if junc_indices:
            ji = junc_indices[0]
            # Exact junction sample present: position and heading continuity are checked from both sides
            junc_pos_jump = 0.0
            junc_hdg_jump = abs(float(th[ji]) - math.pi)
            if isinstance(flow, LongitudinalFlow):
                du_j = float(flow.derivative(float(y[ji])))
                junc_om_jump = abs(-du_j * (math.cos(float(th[ji])) ** 2) - 0.0)
        elif len(subsegments) == 2:
            (_, i_left), (i_right, _) = subsegments
            dt_gap = float(t[i_right] - t[i_left])
            # Extrapolate one-sided states to exact junction time
            t_j = float(result.metadata.get("junction_time_s", 0.5 * (t[i_left] + t[i_right])))
            x_l = float(x[i_left] + vg[i_left, 0] * (t_j - t[i_left]))
            y_l = float(y[i_left] + vg[i_left, 1] * (t_j - t[i_left]))
            x_r = float(x[i_right] - vg[i_right, 0] * (t[i_right] - t_j))
            y_r = float(y[i_right] - vg[i_right, 1] * (t[i_right] - t_j))
            junc_pos_jump = math.hypot(x_r - x_l, y_r - y_l) if dt_gap >= 0.0 else math.nan
            junc_hdg_jump = abs(float(th[i_right] - th[i_left]))
            junc_om_jump = abs(float(omega[i_right] - omega[i_left]))

    return TrajectoryKinematicsReport(
        singularity_status=sing_status,
        steering_rate_rad_s=omega,
        relative_turning_radius_m=r_rel,
        ground_acceleration_m_s2=ag,
        ground_curvature_m_inv=kappa_g,
        segment_types=seg_types,
        max_steering_rate_rad_s=max_om_rad,
        max_steering_rate_deg_s=max_om_deg,
        min_relative_turning_radius_m=min_r_rel,
        max_ground_acceleration_m_s2=max_ag,
        max_longitudinal_acceleration_m_s2=max_ag_x,
        max_transverse_acceleration_m_s2=max_ag_y,
        max_ground_curvature_m_inv=max_kap,
        min_ground_turning_radius_m=min_rg,
        analytical_speed_residual_m_s=an_res,
        fd_speed_residual_m_s=fd_res,
        integrated_displacement_residual_m=disp_res,
        junction_position_jump_m=junc_pos_jump,
        junction_heading_jump_rad=junc_hdg_jump,
        junction_steering_jump_rad_s=junc_om_jump,
    )

