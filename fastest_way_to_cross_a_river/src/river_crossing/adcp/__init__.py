"""Phase 2 ADCP empirical processing package for the Rhone at Pyrimont."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from .bathymetry import (
    SessionBankGeometry,
    estimate_and_apply_bank_positions,
    reconstruct_bathymetry_and_navigable_domains,
)
from .coordinates import (
    compute_utm31n_meridian_convergence_deg,
    estimate_section_geometry,
    export_geometry_deliverables,
    register_transects,
    rotate_velocity_enu_to_local,
)
from .data_models import (
    ADCPTransect,
    Phase2Config,
    RawADCPTransect,
    RegisteredTransect,
    SectionGeometry,
    read_parquet,
    save_parquet,
    write_netcdf_dataset,
)
from .inventory import (
    EXPECTED_INVENTORY_COUNTS,
    assign_hydraulic_stages,
    build_inventory_tables,
    export_inventory,
    load_all_standardized_transects,
    verify_expected_inventory,
)
from .matlab_reader import (
    iter_archive_raw_transects,
    parse_archive_hierarchy,
    read_matlab_transect,
    sontek_time_to_iso,
    standardize_transect,
    wgs84_to_utm31n_array,
)
from .quality_control import (
    TransectQCResult,
    compute_robust_mad_flags,
    evaluate_transect_qc,
    run_quality_control_suite,
)
from .reconstruction import (
    ReconstructedScenario,
    build_full_width_knots,
    build_session_reconstructions,
    evaluate_monotonic_hermite_edge,
    reconstruct_near_bank_scenarios,
)
from .transverse_profiles import (
    TransectSampleTrack,
    bin_and_aggregate_transect_velocities,
    build_tracks_for_representation,
    classify_transverse_ratio,
    deduplicate_ensemble_samples,
    reconstruct_transverse_profiles,
    select_penalized_spline_by_blocked_cv,
    solve_reinsch_penalized_spline,
)
from .uncertainty import (
    bootstrap_transect_profiles,
    compute_pairwise_covariance,
    quantify_profile_uncertainty,
    sort_transect_ids_chronologically,
)
from .validation import (
    compare_cross_sections_py13_py17,
    compute_profile_shape_metrics,
    fit_analytical_models_to_measured_bins,
    quantify_axis_rotation_sensitivity,
    run_comparisons_and_validation,
    run_phase1_solver_integration_validation,
    run_section_8_4_validation,
    validate_session_discharges,
    water_kinematic_viscosity_m2_s,
)
from .vertical_profiles import (
    analyze_vertical_structure,
    compute_layer_overlap_velocity,
    compute_measured_column_average,
    estimate_ensemble_surface_velocities,
)


@dataclass
class StageAPreparedDataset:
    """In-memory Stage A bundle with bank-registered coordinates and baseline QC flags."""

    config: Phase2Config
    transects: list[ADCPTransect]
    section_geometries: dict[str, SectionGeometry]
    registered_transects: list[RegisteredTransect]
    qc_results: list[TransectQCResult]
    qc_summary_df: pd.DataFrame
    qc_rejection_df: pd.DataFrame
    accepted_map: dict[str, bool]
    qc_status_map: dict[str, str]
    bank_geometries: dict[tuple[str, str], SessionBankGeometry]
    bank_estimates_df: pd.DataFrame


def prepare_stage_a_dataset(config: Phase2Config | None = None) -> StageAPreparedDataset:
    """Load all 250 transects, assign chronological hydraulic stages, register, apply QC, and shift Right Bank to y=0."""
    cfg = Phase2Config.from_toml() if config is None else config
    transects = assign_hydraulic_stages(load_all_standardized_transects(cfg), cfg)
    main_step = int(cfg.qc["main_transect_step"])
    sec_geoms = {
        sec: estimate_section_geometry(transects, sec, main_step=main_step)
        for sec in cfg.sections
    }
    reg_transects = register_transects(transects, sec_geoms, cfg)
    qc_results, qc_summary_df, qc_rej_df = run_quality_control_suite(reg_transects, cfg, out_dir=None)
    accepted_map = {r.transect_id: r.accepted for r in qc_results}
    qc_status_map = {r.transect_id: str(r.summary_metrics["qc_status"]) for r in qc_results}
    bank_geoms, bank_est_df = estimate_and_apply_bank_positions(
        reg_transects, accepted_map, main_step=main_step
    )
    return StageAPreparedDataset(
        config=cfg,
        transects=transects,
        section_geometries=sec_geoms,
        registered_transects=reg_transects,
        qc_results=qc_results,
        qc_summary_df=qc_summary_df,
        qc_rejection_df=qc_rej_df,
        accepted_map=accepted_map,
        qc_status_map=qc_status_map,
        bank_geometries=bank_geoms,
        bank_estimates_df=bank_est_df,
    )


__all__ = [
    "ADCPTransect",
    "EXPECTED_INVENTORY_COUNTS",
    "Phase2Config",
    "RawADCPTransect",
    "ReconstructedScenario",
    "RegisteredTransect",
    "SectionGeometry",
    "SessionBankGeometry",
    "StageAPreparedDataset",
    "TransectQCResult",
    "TransectSampleTrack",
    "analyze_vertical_structure",
    "assign_hydraulic_stages",
    "bin_and_aggregate_transect_velocities",
    "bootstrap_transect_profiles",
    "build_full_width_knots",
    "build_inventory_tables",
    "build_session_reconstructions",
    "build_tracks_for_representation",
    "classify_transverse_ratio",
    "compare_cross_sections_py13_py17",
    "compute_layer_overlap_velocity",
    "compute_measured_column_average",
    "compute_pairwise_covariance",
    "compute_profile_shape_metrics",
    "compute_robust_mad_flags",
    "compute_utm31n_meridian_convergence_deg",
    "deduplicate_ensemble_samples",
    "estimate_and_apply_bank_positions",
    "estimate_ensemble_surface_velocities",
    "estimate_section_geometry",
    "evaluate_monotonic_hermite_edge",
    "evaluate_transect_qc",
    "export_geometry_deliverables",
    "export_inventory",
    "fit_analytical_models_to_measured_bins",
    "iter_archive_raw_transects",
    "load_all_standardized_transects",
    "parse_archive_hierarchy",
    "prepare_stage_a_dataset",
    "quantify_axis_rotation_sensitivity",
    "quantify_profile_uncertainty",
    "read_matlab_transect",
    "read_parquet",
    "reconstruct_bathymetry_and_navigable_domains",
    "reconstruct_near_bank_scenarios",
    "reconstruct_transverse_profiles",
    "register_transects",
    "rotate_velocity_enu_to_local",
    "run_comparisons_and_validation",
    "run_phase1_solver_integration_validation",
    "run_quality_control_suite",
    "run_section_8_4_validation",
    "save_parquet",
    "select_penalized_spline_by_blocked_cv",
    "solve_reinsch_penalized_spline",
    "sontek_time_to_iso",
    "sort_transect_ids_chronologically",
    "standardize_transect",
    "validate_session_discharges",
    "verify_expected_inventory",
    "water_kinematic_viscosity_m2_s",
    "wgs84_to_utm31n_array",
    "write_netcdf_dataset",
]

