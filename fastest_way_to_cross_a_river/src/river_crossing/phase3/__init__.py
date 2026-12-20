"""Phase 3 and Phase 3E numerical experiment orchestration modules."""

from .config import ExecutionMode, Phase3Config
from .critical_thresholds import (
    CriticalThresholdsResult,
    compute_beta_critical_thresholds,
    evaluate_empirical_fitted_thresholds,
    get_representative_beta_profiles,
    sweep_ab_parameter_space,
    sweep_current_strength_for_representative_profiles,
    sweep_shape_and_asymmetry,
    trace_critical_regime_boundary,
)
from .empirical_inputs import ConnectedDepthComponent, Phase2BRepository, StageAnalyticalFitSet
from .model_comparison import (
    ScaledLongitudinalFlow,
    build_domain_consistent_analytical_models,
    run_analytical_vs_empirical_comparisons,
)
from .provenance import (
    REQUIRED_PHASE2B_INPUTS,
    build_phase3_execution_metadata,
    write_phase3_execution_metadata,
)
from .scenarios import (
    evaluate_four_strategies_on_scenario,
    run_empirical_navigation_experiments,
)
from .schemas import (
    NAVIGATION_SUMMARY_COLUMNS,
    TRAJECTORY_PARQUET_COLUMNS,
    build_trajectory_dataframe,
    make_summary_record,
)

__all__ = [
    "ExecutionMode",
    "Phase3Config",
    "CriticalThresholdsResult",
    "compute_beta_critical_thresholds",
    "get_representative_beta_profiles",
    "sweep_ab_parameter_space",
    "sweep_shape_and_asymmetry",
    "trace_critical_regime_boundary",
    "evaluate_empirical_fitted_thresholds",
    "sweep_current_strength_for_representative_profiles",
    "ConnectedDepthComponent",
    "StageAnalyticalFitSet",
    "Phase2BRepository",
    "ScaledLongitudinalFlow",
    "build_domain_consistent_analytical_models",
    "run_analytical_vs_empirical_comparisons",
    "REQUIRED_PHASE2B_INPUTS",
    "build_phase3_execution_metadata",
    "write_phase3_execution_metadata",
    "evaluate_four_strategies_on_scenario",
    "run_empirical_navigation_experiments",
    "NAVIGATION_SUMMARY_COLUMNS",
    "TRAJECTORY_PARQUET_COLUMNS",
    "make_summary_record",
    "build_trajectory_dataframe",
]
