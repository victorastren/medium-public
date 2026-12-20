"""Standardized solution status codes and trajectory result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d


class NavigationStatus(str, Enum):
    """Detailed outcome classification for river-crossing solvers."""

    OPTIMAL_EXACT = "optimal_exact"
    OPTIMAL_REGULAR = "optimal_regular"
    OPTIMAL_BOUNDARY_ASSISTED = "optimal_boundary_assisted"
    FEASIBLE_STRAIGHT = "feasible_straight"
    FEASIBLE_CONSTANT_HEADING = "feasible_constant_heading"
    KINEMATIC_BENCHMARK = "kinematic_benchmark"
    CANDIDATE_EXTREMAL = "candidate_extremal"
    UNREACHABLE = "unreachable"
    UNSUPPORTED = "unsupported"
    NUMERICAL_FAILURE = "numerical_failure"


def compute_arc_length(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Compute polyline arc length of a discrete trajectory (x_k, y_k)."""
    if x.size < 2:
        return 0.0
    dx = np.diff(x)
    dy = np.diff(y)
    return float(np.sum(np.hypot(dx, dy)))


@dataclass
class NavigationResult:
    """Standardized output returned by all analytical and numerical navigation solvers."""

    success: bool
    status: NavigationStatus
    crossing_time: float
    normalized_time: float
    time: NDArray[np.float64]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    heading: NDArray[np.float64]
    current_velocity: NDArray[np.float64]
    ground_velocity: NDArray[np.float64]
    path_length: float
    endpoint_error: float
    multiplier: float | None = None
    optimality_gap: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def resample(self, n_samples: int = 501) -> NavigationResult:
        """Return a copy of the result resampled onto uniformly spaced physical times.

        Heading is interpolated using unwrapped angles (preserving constant propulsion
        speed relative to the interpolated local current velocity).
        """
        if not self.success or self.time.size < 2 or not math.isfinite(self.crossing_time):
            return self
        if n_samples < 2:
            raise ValueError(f"n_samples must be >= 2, got {n_samples}.")

        if self.crossing_time == 0.0:
            idx = np.zeros(n_samples, dtype=int)
            return NavigationResult(
                success=self.success,
                status=self.status,
                crossing_time=self.crossing_time,
                normalized_time=self.normalized_time,
                time=np.zeros(n_samples, dtype=np.float64),
                x=self.x[idx].copy(),
                y=self.y[idx].copy(),
                heading=self.heading[idx].copy(),
                current_velocity=self.current_velocity[idx].copy(),
                ground_velocity=self.ground_velocity[idx].copy(),
                path_length=0.0,
                endpoint_error=self.endpoint_error,
                multiplier=self.multiplier,
                optimality_gap=self.optimality_gap,
                metadata=dict(self.metadata),
            )

        # Deduplicate strictly monotonic time stamps if any corner point is repeated
        t_src, unique_idx = np.unique(self.time, return_index=True)
        t_new = np.linspace(0.0, self.crossing_time, n_samples, dtype=np.float64)

        x_new = interp1d(t_src, self.x[unique_idx], kind="linear")(t_new)
        y_new = interp1d(t_src, self.y[unique_idx], kind="linear")(t_new)

        unwrapped_heading = np.unwrap(self.heading[unique_idx])
        heading_new = interp1d(t_src, unwrapped_heading, kind="linear")(t_new)

        u_x_new = interp1d(t_src, self.current_velocity[unique_idx, 0], kind="linear")(t_new)
        u_y_new = interp1d(t_src, self.current_velocity[unique_idx, 1], kind="linear")(t_new)
        current_new = np.column_stack([u_x_new, u_y_new])

        # Infer boat propulsion speed from source relative velocity
        rel_src = self.ground_velocity[unique_idx] - self.current_velocity[unique_idx]
        boat_speed = float(np.median(np.hypot(rel_src[:, 0], rel_src[:, 1])))
        ground_new = current_new + boat_speed * np.column_stack(
            [np.cos(heading_new), np.sin(heading_new)]
        )

        return NavigationResult(
            success=self.success,
            status=self.status,
            crossing_time=self.crossing_time,
            normalized_time=self.normalized_time,
            time=np.asarray(t_new, dtype=np.float64),
            x=np.asarray(x_new, dtype=np.float64),
            y=np.asarray(y_new, dtype=np.float64),
            heading=np.asarray(heading_new, dtype=np.float64),
            current_velocity=np.asarray(current_new, dtype=np.float64),
            ground_velocity=np.asarray(ground_new, dtype=np.float64),
            path_length=self.path_length,
            endpoint_error=self.endpoint_error,
            multiplier=self.multiplier,
            optimality_gap=self.optimality_gap,
            metadata=dict(self.metadata),
        )


def make_failed_result(
    status: NavigationStatus,
    crossing_time: float = math.nan,
    normalized_time: float = math.nan,
    metadata: dict[str, Any] | None = None,
) -> NavigationResult:
    """Construct an empty NavigationResult representing an unreachable or failed solve."""
    empty_1d = np.empty(0, dtype=np.float64)
    empty_2d = np.empty((0, 2), dtype=np.float64)
    return NavigationResult(
        success=False,
        status=status,
        crossing_time=crossing_time,
        normalized_time=normalized_time,
        time=empty_1d,
        x=empty_1d,
        y=empty_1d,
        heading=empty_1d,
        current_velocity=empty_2d,
        ground_velocity=empty_2d,
        path_length=math.nan,
        endpoint_error=math.nan,
        multiplier=None,
        optimality_gap=None,
        metadata={} if metadata is None else dict(metadata),
    )

