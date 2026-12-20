"""Standardized output schemas for Phase 3 summary tables and Parquet trajectory files (Section 15)."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from ..models import LongitudinalFlow
from ..results import NavigationResult, NavigationStatus

NAVIGATION_SUMMARY_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "section_id",
    "hydraulic_stage",
    "flow_model",
    "reconstruction_id",
    "navigation_strategy",
    "boat_speed_m_s",
    "physical_width_m",
    "navigable_width_m",
    "domain_y_min_m",
    "domain_y_max_m",
    "mean_current_m_s",
    "min_current_m_s",
    "max_current_m_s",
    "beta",
    "flow_exponent_a",
    "flow_exponent_b",
    "solver_status",
    "destination_reached",
    "crossing_time_s",
    "normalized_time",
    "path_length_m",
    "longitudinal_arrival_error_m",
    "max_upstream_excursion_m",
    "max_downstream_excursion_m",
    "boundary_segment_time_s",
    "boundary_segment_length_m",
    "multiplier_q",
    "optimality_gap",
    "endpoint_error_m",
    "kinematic_residual_m_s",
    "max_steering_rate_deg_s",
    "min_relative_turning_radius_m",
    "max_ground_acceleration_m_s2",
    "optimality_evidence",
)

TRAJECTORY_PARQUET_COLUMNS: tuple[str, ...] = (
    "scenario_id",
    "sample_id",
    "time_s",
    "tau",
    "x_m",
    "y_m",
    "X",
    "Y",
    "heading_rad",
    "heading_deg",
    "current_x_m_s",
    "current_y_m_s",
    "ground_velocity_x_m_s",
    "ground_velocity_y_m_s",
    "ground_speed_m_s",
    "steering_rate_rad_s",
    "relative_turning_radius_m",
    "ground_acceleration_x_m_s2",
    "ground_acceleration_y_m_s2",
    "ground_curvature_m_inv",
    "segment_type",
)

VALID_SEGMENT_TYPES: frozenset[str] = frozenset(
    {
        "regular_crossing",
        "upstream_compensation",
        "downstream_compensation",
        "interior_horizontal_segment",
        "boundary_junction",
    }
)


def make_summary_record(
    *,
    scenario_id: str,
    section_id: str,
    hydraulic_stage: str,
    flow_model: str,
    reconstruction_id: str,
    navigation_strategy: str,
    boat_speed_m_s: float,
    physical_width_m: float,
    navigable_width_m: float,
    domain_y_min_m: float,
    domain_y_max_m: float,
    mean_current_m_s: float,
    min_current_m_s: float,
    max_current_m_s: float,
    result: NavigationResult,
    flow_exponent_a: float = math.nan,
    flow_exponent_b: float = math.nan,
    longitudinal_arrival_error_m: float | None = None,
    kinematic_residual_m_s: float = math.nan,
    max_steering_rate_deg_s: float = math.nan,
    min_relative_turning_radius_m: float = math.nan,
    max_ground_acceleration_m_s2: float = math.nan,
    optimality_evidence: str | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized Section 15.1 navigation summary dictionary.

    Unavailable or inapplicable diagnostics remain NaN/None rather than zero.
    """
    beta = mean_current_m_s / boat_speed_m_s if boat_speed_m_s > 0.0 else math.nan
    finite_ok = bool(result.success and math.isfinite(result.crossing_time))

    # Note: Strategy N1 (perpendicular drift) reaches opposite bank y=L with nonzero Delta x
    arr_err = longitudinal_arrival_error_m
    if arr_err is None:
        if finite_ok and result.x.size > 0:
            dest = result.metadata.get("destination", (0.0, navigable_width_m))
            dest_x = float(dest[0]) if isinstance(dest, (tuple, list)) else 0.0
            arr_err = float(result.x[-1]) - dest_x
        else:
            arr_err = math.nan

    dest_reached = bool(
        finite_ok
        and result.metadata.get("reaches_prescribed_destination", True)
        and (not math.isfinite(arr_err) or abs(arr_err) <= 1e-3 * max(1.0, navigable_width_m))
    )

    if finite_ok and result.x.size > 0:
        x_start = float(result.x[0])
        dx_rel = result.x - x_start
        max_up = float(max(0.0, -float(np.min(dx_rel))))
        max_dn = float(max(0.0, float(np.max(dx_rel))))
    else:
        max_up = math.nan
        max_dn = math.nan

    if finite_ok:
        if result.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED:
            b_time = float(result.metadata.get("upstream_bank_time_s", math.nan))
            b_dist = float(result.metadata.get("upstream_bank_distance_m", math.nan))
        elif result.status in (
            NavigationStatus.OPTIMAL_EXACT,
            NavigationStatus.OPTIMAL_REGULAR,
            NavigationStatus.FEASIBLE_STRAIGHT,
        ):
            b_time = 0.0
            b_dist = 0.0
        else:
            b_time = float(result.metadata.get("upstream_bank_time_s", math.nan))
            b_dist = float(result.metadata.get("upstream_bank_distance_m", math.nan))
    else:
        b_time = math.nan
        b_dist = math.nan

    if optimality_evidence is None:
        if result.status == NavigationStatus.OPTIMAL_EXACT:
            optimality_evidence = "level_5_exact_closed_form"
        elif (
            result.status in (NavigationStatus.OPTIMAL_REGULAR, NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED)
            and result.optimality_gap is not None
            and math.isfinite(result.optimality_gap)
            and abs(result.optimality_gap) <= 1e-7
        ):
            optimality_evidence = "level_5_globally_certified_minimum"
        elif result.status == NavigationStatus.CANDIDATE_EXTREMAL:
            optimality_evidence = "level_3_fastest_computed_extremal"
        elif finite_ok:
            optimality_evidence = "level_1_feasible_solution"
        else:
            optimality_evidence = None

    rec: dict[str, Any] = {
        "scenario_id": scenario_id,
        "section_id": section_id,
        "hydraulic_stage": hydraulic_stage,
        "flow_model": flow_model,
        "reconstruction_id": reconstruction_id,
        "navigation_strategy": navigation_strategy,
        "boat_speed_m_s": float(boat_speed_m_s),
        "physical_width_m": float(physical_width_m),
        "navigable_width_m": float(navigable_width_m),
        "domain_y_min_m": float(domain_y_min_m),
        "domain_y_max_m": float(domain_y_max_m),
        "mean_current_m_s": float(mean_current_m_s),
        "min_current_m_s": float(min_current_m_s),
        "max_current_m_s": float(max_current_m_s),
        "beta": float(beta),
        "flow_exponent_a": float(flow_exponent_a),
        "flow_exponent_b": float(flow_exponent_b),
        "solver_status": result.status.value,
        "destination_reached": dest_reached,
        "crossing_time_s": float(result.crossing_time) if finite_ok else math.nan,
        "normalized_time": float(result.normalized_time) if finite_ok else math.nan,
        "path_length_m": float(result.path_length) if finite_ok else math.nan,
        "longitudinal_arrival_error_m": float(arr_err) if arr_err is not None else math.nan,
        "max_upstream_excursion_m": max_up,
        "max_downstream_excursion_m": max_dn,
        "boundary_segment_time_s": b_time,
        "boundary_segment_length_m": b_dist,
        "multiplier_q": float(result.multiplier) if result.multiplier is not None else math.nan,
        "optimality_gap": float(result.optimality_gap) if result.optimality_gap is not None else math.nan,
        "endpoint_error_m": float(result.endpoint_error) if finite_ok else math.nan,
        "kinematic_residual_m_s": float(kinematic_residual_m_s),
        "max_steering_rate_deg_s": float(max_steering_rate_deg_s),
        "min_relative_turning_radius_m": float(min_relative_turning_radius_m),
        "max_ground_acceleration_m_s2": float(max_ground_acceleration_m_s2),
        "optimality_evidence": optimality_evidence,
    }
    if extra_fields:
        rec.update(extra_fields)
    return rec


def build_trajectory_dataframe(
    scenario_id: str,
    result: NavigationResult,
    *,
    navigable_width_m: float,
    boat_speed_m_s: float,
    domain_y_min_m: float = 0.0,
    physical_width_m: float | None = None,
    steering_rate_rad_s: NDArray[np.float64] | None = None,
    relative_turning_radius_m: NDArray[np.float64] | None = None,
    ground_acceleration_m_s2: NDArray[np.float64] | None = None,
    ground_curvature_m_inv: NDArray[np.float64] | None = None,
    segment_types: list[str] | NDArray[Any] | None = None,
) -> pd.DataFrame:
    """Convert a successful NavigationResult into the Section 15.2 Parquet trajectory DataFrame.

    Note: `y_m` is stored in physical river coordinates (`domain_y_min_m + result.y`),
    and `Y` is normalized by `physical_width_m` (when supplied) or `navigable_width_m`,
    preserving exact transformation back to the physical cross section.
    """
    if not result.success or result.time.size == 0 or not math.isfinite(result.crossing_time):
        return pd.DataFrame(columns=list(TRAJECTORY_PARQUET_COLUMNS))

    n = int(result.time.size)
    L_ref = float(physical_width_m) if (physical_width_m is not None and physical_width_m > 0.0) else float(navigable_width_m)
    T0_domain = float(navigable_width_m) / float(boat_speed_m_s)

    t_s = np.asarray(result.time, dtype=np.float64)
    tau = t_s / T0_domain if T0_domain > 0.0 else np.full(n, math.nan, dtype=np.float64)
    x_m = np.asarray(result.x, dtype=np.float64)
    y_phys_m = float(domain_y_min_m) + np.asarray(result.y, dtype=np.float64)
    X_norm = x_m / L_ref
    Y_norm = y_phys_m / L_ref

    th_rad = np.asarray(result.heading, dtype=np.float64)
    th_deg = np.degrees(th_rad)

    ux = np.asarray(result.current_velocity[:, 0], dtype=np.float64)
    uy = np.asarray(result.current_velocity[:, 1], dtype=np.float64)
    vgx = np.asarray(result.ground_velocity[:, 0], dtype=np.float64)
    vgy = np.asarray(result.ground_velocity[:, 1], dtype=np.float64)
    vgs = np.hypot(vgx, vgy)

    om = (
        np.full(n, math.nan, dtype=np.float64)
        if steering_rate_rad_s is None
        else np.asarray(steering_rate_rad_s, dtype=np.float64)
    )
    r_rel = (
        np.full(n, math.nan, dtype=np.float64)
        if relative_turning_radius_m is None
        else np.asarray(relative_turning_radius_m, dtype=np.float64)
    )
    if ground_acceleration_m_s2 is None:
        agx = np.full(n, math.nan, dtype=np.float64)
        agy = np.full(n, math.nan, dtype=np.float64)
    else:
        ag = np.asarray(ground_acceleration_m_s2, dtype=np.float64)
        agx = ag[:, 0]
        agy = ag[:, 1]
    kap = (
        np.full(n, math.nan, dtype=np.float64)
        if ground_curvature_m_inv is None
        else np.asarray(ground_curvature_m_inv, dtype=np.float64)
    )

    if segment_types is None:
        meta_segs = result.metadata.get("segment_types")
        if isinstance(meta_segs, list) and len(meta_segs) == n:
            seg_list = [str(s) for s in meta_segs]
        else:
            seg_list = ["regular_crossing"] * n
    else:
        seg_list = [str(s) for s in segment_types]

    return pd.DataFrame(
        {
            "scenario_id": [scenario_id] * n,
            "sample_id": np.arange(n, dtype=np.int64),
            "time_s": t_s,
            "tau": tau,
            "x_m": x_m,
            "y_m": y_phys_m,
            "X": X_norm,
            "Y": Y_norm,
            "heading_rad": th_rad,
            "heading_deg": th_deg,
            "current_x_m_s": ux,
            "current_y_m_s": uy,
            "ground_velocity_x_m_s": vgx,
            "ground_velocity_y_m_s": vgy,
            "ground_speed_m_s": vgs,
            "steering_rate_rad_s": om,
            "relative_turning_radius_m": r_rel,
            "ground_acceleration_x_m_s2": agx,
            "ground_acceleration_y_m_s2": agy,
            "ground_curvature_m_inv": kap,
            "segment_type": seg_list,
        }
    )

