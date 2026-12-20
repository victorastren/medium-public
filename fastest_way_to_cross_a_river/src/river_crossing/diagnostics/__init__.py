"""Diagnostics package for kinematics, reachability, trajectory discrepancies, and uncertainty."""

from .kinematics import (
    SteeringSingularityStatus,
    TrajectoryKinematicsReport,
    evaluate_trajectory_kinematics,
)
from .reachability import (
    classify_empirical_navigation_regime,
    classify_model_vs_reference_reachability,
)
from .trajectory_comparison import (
    OpenLoopExecutionResult,
    TrajectoryComparisonMetrics,
    compare_trajectories,
    execute_heading_schedule_in_longitudinal_flow,
)
from .uncertainty import summarize_conditional_crossing_times

__all__ = [
    "SteeringSingularityStatus",
    "TrajectoryKinematicsReport",
    "evaluate_trajectory_kinematics",
    "classify_model_vs_reference_reachability",
    "classify_empirical_navigation_regime",
    "TrajectoryComparisonMetrics",
    "OpenLoopExecutionResult",
    "compare_trajectories",
    "execute_heading_schedule_in_longitudinal_flow",
    "summarize_conditional_crossing_times",
]

