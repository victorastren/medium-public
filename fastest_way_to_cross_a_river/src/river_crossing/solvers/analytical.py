"""Closed-form analytical navigation solvers for still water (M0) and uniform current (M1)."""

from __future__ import annotations

import math
import numpy as np

from ..geometry import (
    DEFAULT_TRAJECTORY_SAMPLES,
    Nondimensionalizer,
    validate_river_endpoints,
)
from ..results import NavigationResult, NavigationStatus, make_failed_result


def solve_still_water(
    river_width: float,
    boat_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """Exact minimum-time solution in still water u(x, y) = 0 (Model M0)."""
    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}.")

    dx = pt_b[0] - pt_a[0]
    dy = pt_b[1] - pt_a[1]
    dist = math.hypot(dx, dy)

    theta = 0.5 * math.pi if dist == 0.0 else math.atan2(dy, dx)
    crossing_time = dist / boat_speed
    normalized_time = crossing_time / scaler.reference_time

    time = np.linspace(0.0, crossing_time, n_samples, dtype=np.float64)
    frac = np.linspace(0.0, 1.0, n_samples, dtype=np.float64) if dist > 0.0 else np.zeros(n_samples)
    x = pt_a[0] + frac * dx
    y = pt_a[1] + frac * dy
    heading = np.full(n_samples, theta, dtype=np.float64)

    current_vel = np.zeros((n_samples, 2), dtype=np.float64)
    ground_vel = np.tile(
        np.array([boat_speed * math.cos(theta), boat_speed * math.sin(theta)], dtype=np.float64),
        (n_samples, 1),
    )

    is_standard_crossing = abs(dx) == 0.0 and abs(dy - river_width) <= 1e-12
    multiplier = 0.0 if is_standard_crossing else -math.cos(theta)

    return NavigationResult(
        success=True,
        status=NavigationStatus.OPTIMAL_EXACT,
        crossing_time=crossing_time,
        normalized_time=normalized_time,
        time=time,
        x=x,
        y=y,
        heading=heading,
        current_velocity=current_vel,
        ground_velocity=ground_vel,
        path_length=dist,
        endpoint_error=0.0,
        multiplier=multiplier,
        optimality_gap=0.0,
        metadata={
            "model": "M0_still_water",
            "river_width": river_width,
            "boat_speed": boat_speed,
            "current_speed": 0.0,
            "beta": 0.0,
            "start": pt_a,
            "destination": pt_b,
        },
    )


def solve_uniform_current(
    river_width: float,
    boat_speed: float,
    current_speed: float,
    *,
    start: tuple[float, float] | None = None,
    destination: tuple[float, float] | None = None,
    n_samples: int = DEFAULT_TRAJECTORY_SAMPLES,
) -> NavigationResult:
    """Exact minimum-time solution in a uniform longitudinal current u = (U, 0) (Model M1)."""
    if not math.isfinite(current_speed):
        raise ValueError(f"current_speed must be finite, got {current_speed}.")
    scaler = Nondimensionalizer(river_width=river_width, boat_speed=boat_speed)
    pt_a, pt_b = validate_river_endpoints(river_width, start=start, destination=destination)
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}.")

    dx = pt_b[0] - pt_a[0]
    dy = pt_b[1] - pt_a[1]
    dist_sq = dx * dx + dy * dy
    dist = math.sqrt(dist_sq)
    beta = current_speed / boat_speed

    meta = {
        "model": "M1_uniform_current",
        "river_width": river_width,
        "boat_speed": boat_speed,
        "current_speed": current_speed,
        "beta": beta,
        "start": pt_a,
        "destination": pt_b,
    }

    if dist == 0.0:
        theta = 0.5 * math.pi
        time = np.zeros(n_samples, dtype=np.float64)
        x = np.full(n_samples, pt_a[0], dtype=np.float64)
        y = np.full(n_samples, pt_a[1], dtype=np.float64)
        heading = np.full(n_samples, theta, dtype=np.float64)
        current_vel = np.tile(np.array([current_speed, 0.0]), (n_samples, 1))
        ground_vel = current_vel + boat_speed * np.column_stack([np.cos(heading), np.sin(heading)])
        return NavigationResult(
            success=True,
            status=NavigationStatus.OPTIMAL_EXACT,
            crossing_time=0.0,
            normalized_time=0.0,
            time=time,
            x=x,
            y=y,
            heading=heading,
            current_velocity=current_vel,
            ground_velocity=ground_vel,
            path_length=0.0,
            endpoint_error=0.0,
            multiplier=0.0,
            optimality_gap=0.0,
            metadata=meta,
        )

    # Reference perpendicular crossing A=(x_A, 0) -> B=(x_A, L)
    if abs(dx) == 0.0 and dy > 0.0:
        if abs(beta) >= 1.0:
            meta["reason"] = "Destination directly across river is unreachable for |U| >= V."
            return make_failed_result(
                status=NavigationStatus.UNREACHABLE,
                crossing_time=math.inf,
                normalized_time=math.inf,
                metadata=meta,
            )
        theta = math.acos(-beta)
        crossing_time = dy / math.sqrt(
            (boat_speed - current_speed) * (boat_speed + current_speed)
        )
    else:
        # General displacement (dx, dy): solve (V^2 - U^2) T^2 + 2 U dx T - D^2 = 0 for min T > 0
        U = current_speed
        V = boat_speed
        disc = V * V * dist_sq - U * U * (dy * dy)
        if abs(V - abs(U)) <= 1e-15 * V:
            if U * dx <= 0.0:
                meta["reason"] = "Destination lies outside the critical drift half-plane |U| = V."
                return make_failed_result(
                    status=NavigationStatus.UNREACHABLE,
                    crossing_time=math.inf,
                    normalized_time=math.inf,
                    metadata=meta,
                )
            crossing_time = dist_sq / (2.0 * U * dx)
        elif abs(U) < V:
            crossing_time = (-U * dx + math.sqrt(max(0.0, disc))) / ((V - U) * (V + U))
        else:
            if U * dx <= 0.0 or disc < -1e-14 * V * V * dist_sq:
                meta["reason"] = "Destination lies outside the downstream reachability cone for |U| > V."
                return make_failed_result(
                    status=NavigationStatus.UNREACHABLE,
                    crossing_time=math.inf,
                    normalized_time=math.inf,
                    metadata=meta,
                )
            crossing_time = (U * dx - math.sqrt(max(0.0, disc))) / ((U - V) * (U + V))
            if crossing_time <= 0.0:
                return make_failed_result(
                    status=NavigationStatus.UNREACHABLE,
                    crossing_time=math.inf,
                    normalized_time=math.inf,
                    metadata=meta,
                )

        cos_th = max(-1.0, min(1.0, (dx / crossing_time - U) / V))
        sin_th = max(-1.0, min(1.0, (dy / crossing_time) / V))
        theta = math.atan2(sin_th, cos_th)

    normalized_time = crossing_time / scaler.reference_time
    time = np.linspace(0.0, crossing_time, n_samples, dtype=np.float64)
    frac = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    x = pt_a[0] + frac * dx
    y = pt_a[1] + frac * dy
    heading = np.full(n_samples, theta, dtype=np.float64)

    current_vel = np.tile(np.array([current_speed, 0.0], dtype=np.float64), (n_samples, 1))
    vx_ground = current_speed + boat_speed * math.cos(theta)
    vy_ground = boat_speed * math.sin(theta)
    ground_vel = np.tile(np.array([vx_ground, vy_ground], dtype=np.float64), (n_samples, 1))

    # Scalar longitudinal multiplier q satisfying cos(theta) = -q / (1 + q * beta)
    denom = 1.0 + beta * math.cos(theta)
    multiplier = (-math.cos(theta) / denom) if abs(denom) > 1e-15 else None

    endpoint_err = math.hypot(
        (pt_a[0] + vx_ground * crossing_time) - pt_b[0],
        (pt_a[1] + vy_ground * crossing_time) - pt_b[1],
    )

    return NavigationResult(
        success=True,
        status=NavigationStatus.OPTIMAL_EXACT,
        crossing_time=crossing_time,
        normalized_time=normalized_time,
        time=time,
        x=x,
        y=y,
        heading=heading,
        current_velocity=current_vel,
        ground_velocity=ground_vel,
        path_length=dist,
        endpoint_error=endpoint_err,
        multiplier=multiplier,
        optimality_gap=0.0,
        metadata=meta,
    )

