"""Reusable spiral-arm geometry, coordinate, comparison, and uncertainty tools."""

from .coordinates import (
    DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
    drimmel_to_common,
    galactic_quadrant,
    galactocentric_polar_to_cartesian,
    galactocentric_cartesian_to_polar,
    harmonize_galactocentric_cartesian,
    heliocentric_to_galactocentric,
    galactocentric_to_heliocentric_plane,
)
from .geometry import (
    analytical_arc_length,
    distance_points_to_polylines,
    evaluate_kinked_log_spiral,
    evaluate_log_spiral,
    find_log_spiral_intersection,
    find_tangencies,
    harmonize_curve,
    polyline_arc_length,
    resample_polyline_by_arclength,
    sample_segment_curve,
)
from .models import (
    MODEL_COLORS,
    SpiralSegment,
    load_all_models,
    load_connections,
    load_segments_csv,
)
from .comparisons import (
    compare_named_arm_radial_differences,
    compare_nearest_curve_distances,
    compute_radii_at_azimuth,
    summarize_model_coverage,
)
from .uncertainties import (
    first_order_radius_sigma,
    log_radius_sensitivities,
    monte_carlo_radius_envelope,
)

__all__ = [
    "DEFAULT_COMPARISON_SOLAR_RADIUS_KPC",
    "MODEL_COLORS",
    "SpiralSegment",
    "analytical_arc_length",
    "compare_named_arm_radial_differences",
    "compare_nearest_curve_distances",
    "compute_radii_at_azimuth",
    "distance_points_to_polylines",
    "drimmel_to_common",
    "evaluate_kinked_log_spiral",
    "evaluate_log_spiral",
    "find_log_spiral_intersection",
    "find_tangencies",
    "first_order_radius_sigma",
    "galactic_quadrant",
    "galactocentric_cartesian_to_polar",
    "galactocentric_polar_to_cartesian",
    "galactocentric_to_heliocentric_plane",
    "harmonize_curve",
    "harmonize_galactocentric_cartesian",
    "heliocentric_to_galactocentric",
    "load_all_models",
    "load_connections",
    "load_segments_csv",
    "log_radius_sensitivities",
    "monte_carlo_radius_envelope",
    "polyline_arc_length",
    "resample_polyline_by_arclength",
    "sample_segment_curve",
    "summarize_model_coverage",
]

