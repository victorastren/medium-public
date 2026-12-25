"""Quantitative model-to-model comparison metrics across spiral geometries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .coordinates import DEFAULT_COMPARISON_SOLAR_RADIUS_KPC
from .geometry import (
    analytical_arc_length,
    distance_points_to_polylines,
    resample_polyline_by_arclength,
    sample_segment_curve,
)
from .models import SpiralSegment


def summarize_model_coverage(models: dict[str, list[SpiralSegment]]) -> pd.DataFrame:
    """Summarize azimuth spans, radial endpoints, arc lengths, and pitch angles per segment."""
    rows = []
    for key, segments in models.items():
        for seg in segments:
            r_min_az = float(seg.radius(seg.azimuth_min_deg))
            r_max_az = float(seg.radius(seg.azimuth_max_deg))
            curve = sample_segment_curve(seg, step_deg=0.1, max_spacing_kpc=0.025)
            arc_num = float(curve["arc_length_kpc"][-1])
            arc_ana = analytical_arc_length(seg)
            rows.append(
                {
                    "model_key": key,
                    "model_id": seg.model_id,
                    "variant": seg.variant,
                    "segment_id": seg.segment_id,
                    "arm_name": seg.arm_name,
                    "canonical_arm": seg.canonical_arm,
                    "tracer": seg.tracer,
                    "constraint_category": seg.constraint_category,
                    "n_sources_arm": seg.n_sources_arm,
                    "n_sources_fit_sample": seg.n_sources_fit_sample,
                    "n_sources_total": seg.n_sources_total,
                    "azimuth_min_deg": seg.azimuth_min_deg,
                    "azimuth_max_deg": seg.azimuth_max_deg,
                    "azimuth_span_deg": seg.azimuth_max_deg - seg.azimuth_min_deg,
                    "radius_at_min_az_kpc": r_min_az,
                    "radius_at_max_az_kpc": r_max_az,
                    "pitch_low_deg": seg.pitch_low_deg,
                    "pitch_high_deg": seg.pitch_high_deg,
                    "width_kpc": seg.width_kpc,
                    "analytical_arc_length_kpc": arc_ana,
                    "numerical_arc_length_kpc": arc_num,
                    "arc_length_rel_err": abs(arc_num - arc_ana) / arc_ana if arc_ana > 0 else 0.0,
                    "native_solar_radius_kpc": seg.native_solar_radius_kpc,
                }
            )
    return pd.DataFrame(rows)


def compute_radii_at_azimuth(
    models: dict[str, list[SpiralSegment]],
    azimuth_deg: float = 0.0,
    frame_mode: str = "native",
    target_solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> pd.DataFrame:
    """Evaluate radii at a common azimuth (native or harmonized heliocentric-preserving)."""
    rows = []
    for key, segments in models.items():
        for seg in segments:
            in_fit = seg.azimuth_min_deg <= azimuth_deg <= seg.azimuth_max_deg
            r_val = float(seg.radius(azimuth_deg))
            delta_y = 0.0
            if frame_mode == "harmonized":
                # Along beta=0 deg (X=0, Y=R), rigid translation in Y preserves beta_c=0
                # (for Y_c > 0) and shifts R_c = Y + (R_{sun,c} - R_{sun,m}).
                delta_y = float(target_solar_radius_kpc - seg.native_solar_radius_kpc)
                if abs(azimuth_deg) < 1e-12:
                    r_val = r_val + delta_y
                else:
                    raise NotImplementedError("Harmonized exact radial evaluation at non-zero beta uses sampled curves.")
            rows.append(
                {
                    "model_key": key,
                    "segment_id": seg.segment_id,
                    "arm_name": seg.arm_name,
                    "canonical_arm": seg.canonical_arm,
                    "frame_mode": frame_mode,
                    "azimuth_deg": azimuth_deg,
                    "delta_y_kpc": delta_y,
                    "radius_kpc": r_val,
                    "within_fitted_range": in_fit,
                }
            )
    return pd.DataFrame(rows)


def compare_named_arm_radial_differences(
    model_a_segments: list[SpiralSegment],
    model_b_segments: list[SpiralSegment],
    step_deg: float = 0.1,
    pairs: list[tuple[str, str, str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Compare radial separations Delta R = R_a(beta) - R_b(beta) over overlapping azimuth intervals."""
    map_a = {s.segment_id: s for s in model_a_segments}
    map_b = {s.segment_id: s for s in model_b_segments}

    if pairs is None:
        pairs = []
        for sa in model_a_segments:
            for sb in model_b_segments:
                if sa.canonical_arm == sb.canonical_arm:
                    pairs.append((sa.canonical_arm, sa.segment_id, sb.segment_id))

    rows = []
    profiles: dict[str, dict[str, np.ndarray]] = {}
    for label, id_a, id_b in pairs:
        sa = map_a[id_a]
        sb = map_b[id_b]
        b_lo = max(sa.azimuth_min_deg, sb.azimuth_min_deg)
        b_hi = min(sa.azimuth_max_deg, sb.azimuth_max_deg)
        if b_hi < b_lo:
            rows.append(
                {
                    "comparison": label,
                    "segment_a": id_a,
                    "segment_b": id_b,
                    "overlap_min_deg": np.nan,
                    "overlap_max_deg": np.nan,
                    "overlap_span_deg": 0.0,
                    "mean_signed_dr_kpc": np.nan,
                    "median_abs_dr_kpc": np.nan,
                    "rms_dr_kpc": np.nan,
                    "max_abs_dr_kpc": np.nan,
                }
            )
            continue
        n_pts = max(2, int(np.ceil((b_hi - b_lo) / step_deg)) + 1)
        beta = np.linspace(b_lo, b_hi, n_pts)
        dr = sa.radius(beta) - sb.radius(beta)
        key = f"{id_a}__vs__{id_b}"
        profiles[key] = {"beta_deg": beta, "delta_r_kpc": dr, "r_a_kpc": sa.radius(beta), "r_b_kpc": sb.radius(beta)}
        rows.append(
            {
                "comparison": label,
                "segment_a": id_a,
                "segment_b": id_b,
                "overlap_min_deg": b_lo,
                "overlap_max_deg": b_hi,
                "overlap_span_deg": b_hi - b_lo,
                "mean_signed_dr_kpc": float(np.mean(dr)),
                "median_abs_dr_kpc": float(np.median(np.abs(dr))),
                "rms_dr_kpc": float(np.sqrt(np.mean(dr ** 2))),
                "max_abs_dr_kpc": float(np.max(np.abs(dr))),
            }
        )
    return pd.DataFrame(rows), profiles


def _directed_nearest_distances(
    source_segments: list[SpiralSegment],
    target_segments: list[SpiralSegment],
    resample_spacing_kpc: float = 0.05,
    geometry_only: bool = True,
    frame_mode: str = "native",
    target_solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> list[dict]:
    if geometry_only:
        target_polys = [
            (c["x_kpc"], c["y_kpc"])
            for c in (
                sample_segment_curve(
                    s,
                    step_deg=0.1,
                    max_spacing_kpc=0.025,
                    frame_mode=frame_mode,
                    target_solar_radius_kpc=target_solar_radius_kpc,
                )
                for s in target_segments
            )
        ]
        all_d = []
        for seg in source_segments:
            c = sample_segment_curve(
                seg,
                step_deg=0.1,
                max_spacing_kpc=0.025,
                frame_mode=frame_mode,
                target_solar_radius_kpc=target_solar_radius_kpc,
            )
            xr, yr, _ = resample_polyline_by_arclength(c["x_kpc"], c["y_kpc"], spacing_kpc=resample_spacing_kpc)
            d = distance_points_to_polylines(xr, yr, target_polys)
            all_d.append(d)
        merged = np.concatenate(all_d) if all_d else np.array([])
        return [
            {
                "frame_mode": frame_mode,
                "mode": "geometry_only",
                "source_segment": "ALL",
                "target_segment": "ALL",
                "n_samples": int(merged.size),
                "median_dist_kpc": float(np.median(merged)) if merged.size else np.nan,
                "p90_dist_kpc": float(np.percentile(merged, 90)) if merged.size else np.nan,
                "rms_dist_kpc": float(np.sqrt(np.mean(merged ** 2))) if merged.size else np.nan,
                "max_dist_kpc": float(np.max(merged)) if merged.size else np.nan,
            }
        ]

    rows = []
    for seg_s in source_segments:
        matches = [t for t in target_segments if t.canonical_arm == seg_s.canonical_arm]
        if not matches:
            continue
        target_polys = [
            (c["x_kpc"], c["y_kpc"])
            for c in (
                sample_segment_curve(
                    t,
                    step_deg=0.1,
                    max_spacing_kpc=0.025,
                    frame_mode=frame_mode,
                    target_solar_radius_kpc=target_solar_radius_kpc,
                )
                for t in matches
            )
        ]
        c_s = sample_segment_curve(
            seg_s,
            step_deg=0.1,
            max_spacing_kpc=0.025,
            frame_mode=frame_mode,
            target_solar_radius_kpc=target_solar_radius_kpc,
        )
        xr, yr, _ = resample_polyline_by_arclength(c_s["x_kpc"], c_s["y_kpc"], spacing_kpc=resample_spacing_kpc)
        d = distance_points_to_polylines(xr, yr, target_polys)
        rows.append(
            {
                "frame_mode": frame_mode,
                "mode": "named_arm",
                "source_segment": seg_s.segment_id,
                "target_segment": ",".join(t.segment_id for t in matches),
                "n_samples": int(d.size),
                "median_dist_kpc": float(np.median(d)),
                "p90_dist_kpc": float(np.percentile(d, 90)),
                "rms_dist_kpc": float(np.sqrt(np.mean(d ** 2))),
                "max_dist_kpc": float(np.max(d)),
            }
        )
    return rows


def compare_nearest_curve_distances(
    name_a: str,
    model_a_segments: list[SpiralSegment],
    name_b: str,
    model_b_segments: list[SpiralSegment],
    resample_spacing_kpc: float = 0.05,
    frame_mode: str = "native",
    target_solar_radius_kpc: float = DEFAULT_COMPARISON_SOLAR_RADIUS_KPC,
) -> pd.DataFrame:
    """Compute bidirectional (A->B and B->A) nearest-curve distances in both modes."""
    records = []
    for mode_geom in (True, False):
        for direction, src, tgt in (
            (f"{name_a}->{name_b}", model_a_segments, model_b_segments),
            (f"{name_b}->{name_a}", model_b_segments, model_a_segments),
        ):
            for rec in _directed_nearest_distances(
                src,
                tgt,
                resample_spacing_kpc=resample_spacing_kpc,
                geometry_only=mode_geom,
                frame_mode=frame_mode,
                target_solar_radius_kpc=target_solar_radius_kpc,
            ):
                rec["direction"] = direction
                records.append(rec)
    cols = [
        "direction",
        "frame_mode",
        "mode",
        "source_segment",
        "target_segment",
        "n_samples",
        "median_dist_kpc",
        "p90_dist_kpc",
        "rms_dist_kpc",
        "max_dist_kpc",
    ]
    return pd.DataFrame(records)[cols]

