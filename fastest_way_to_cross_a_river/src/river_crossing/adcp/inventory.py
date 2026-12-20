"""Data inventory and metadata extraction for all 250 Pyrimont MATLAB exports (Task 2.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd

from .data_models import ADCPTransect, Phase2Config
from .matlab_reader import iter_archive_raw_transects, standardize_transect

EXPECTED_INVENTORY_COUNTS: dict[tuple[str, str], int] = {
    ("S1", "PY13"): 24,
    ("S1", "PY17"): 26,
    ("S2", "PY13"): 31,
    ("S2", "PY17"): 44,
    ("S2Bis", "PY13"): 16,
    ("S3", "PY13"): 24,
    ("S3", "PY17"): 18,
    ("S4", "PY13"): 43,
    ("S4", "PY17"): 24,
}


def load_all_standardized_transects(config: Phase2Config) -> list[ADCPTransect]:
    """Read and standardize all matching MATLAB transects directly from the ZIP archive."""
    transects: list[ADCPTransect] = []
    for raw in iter_archive_raw_transects(
        config.archive_path,
        sections=config.sections,
        sessions=config.sessions,
    ):
        transects.append(standardize_transect(raw))
    return transects


def _match_hydraulic_window(
    t_iso: str,
    windows: list[dict[str, object]],
) -> tuple[str | None, bool]:
    """Return (stage_id, is_transition) for the configured window containing t_iso, or (None, False)."""
    if not t_iso:
        return None, False
    for win in windows:
        w_start = str(win["start_iso"])
        w_end = str(win["end_iso"])
        if w_start <= t_iso < w_end:
            return str(win["stage_id"]), bool(win.get("is_transition", False))
    return None, False


def assign_hydraulic_stages(
    transects: Iterable[ADCPTransect],
    config: Phase2Config,
) -> list[ADCPTransect]:
    """Reclassify transects into chronological stationary hydraulic stages (S1, S2, S2Bis, S3, S4, S4Bis).

    Checks the ENTIRE transect interval [start_time_iso, end_time_iso] against the configured
    time windows:
      - Preserves the raw archive folder label in metadata['archive_session_id'].
      - Flags transects crossing a stage boundary (start_stage != end_stage) with
        metadata['stage_boundary_overlap'] = True.
      - Flags unmatched timestamps explicitly with metadata['hydraulic_stage_unmatched'] = True
        and hydraulic_stage = 'unmatched' instead of silently falling back to archive_session_id.
    """
    windows = config.hydraulic_stages.get("windows", [])
    out: list[ADCPTransect] = []
    for tr in transects:
        meta = tr.metadata
        if "archive_session_id" not in meta:
            meta["archive_session_id"] = tr.session_id
        t_start = str(meta.get("start_time_iso", ""))
        t_end = str(meta.get("end_time_iso", "")) or t_start

        if not windows:
            matched_stage = str(meta["archive_session_id"])
            start_stage = matched_stage
            end_stage = matched_stage
            is_trans = False
            boundary_overlap = False
            unmatched = False
        else:
            st_stage, st_trans = _match_hydraulic_window(t_start, windows)
            en_stage, en_trans = _match_hydraulic_window(t_end, windows)
            if st_stage is None or en_stage is None:
                matched_stage = "unmatched"
                start_stage = st_stage or "unmatched"
                end_stage = en_stage or "unmatched"
                is_trans = bool(st_trans or en_trans)
                boundary_overlap = False
                unmatched = True
            elif st_stage != en_stage:
                matched_stage = f"overlap_{st_stage}_to_{en_stage}"
                start_stage = st_stage
                end_stage = en_stage
                is_trans = bool(st_trans or en_trans)
                boundary_overlap = True
                unmatched = False
            else:
                matched_stage = st_stage
                start_stage = st_stage
                end_stage = en_stage
                is_trans = st_trans
                boundary_overlap = False
                unmatched = False

        meta["hydraulic_stage"] = matched_stage
        meta["start_hydraulic_stage"] = start_stage
        meta["end_hydraulic_stage"] = end_stage
        meta["is_transition_ramp"] = is_trans
        meta["stage_boundary_overlap"] = boundary_overlap
        meta["hydraulic_stage_unmatched"] = unmatched
        tr.session_id = matched_stage
        out.append(tr)
    return out


def build_inventory_tables(
    transects: Iterable[ADCPTransect],
    config: Phase2Config,
    qc_status_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create per-transect metadata table and hierarchical session/section/team/instrument summary."""
    pub_q = config.published_discharges
    rows: list[dict[str, object]] = []

    for tr in transects:
        meta = tr.metadata
        status = (
            qc_status_map[tr.transect_id]
            if (qc_status_map is not None and tr.transect_id in qc_status_map)
            else ("ok_preliminary" if meta.get("reported_discharge_m3_s", 0.0) > 0.0 else "flagged_negative_or_invalid_q")
        )
        archive_sess = str(meta.get("archive_session_id", tr.session_id))
        stage_id = str(meta.get("hydraulic_stage", tr.session_id))
        rows.append(
            {
                "transect_id": tr.transect_id,
                "archive_path": tr.archive_path,
                "archive_session_id": archive_sess,
                "session_id": stage_id,
                "hydraulic_stage": stage_id,
                "is_transition_ramp": bool(meta.get("is_transition_ramp", False)),
                "stage_boundary_overlap": bool(meta.get("stage_boundary_overlap", False)),
                "hydraulic_stage_unmatched": bool(meta.get("hydraulic_stage_unmatched", False)),
                "section_id": tr.section_id,
                "team_id": tr.team_id,
                "instrument_serial": tr.instrument_serial,
                "instrument_type": tr.instrument_type,
                "start_time": meta["start_time_iso"],
                "end_time": meta["end_time_iso"],
                "duration_s": meta["duration_s"],
                "n_ensembles": tr.n_ensembles,
                "n_depth_cells": tr.n_depth_cells,
                "start_bank": meta["start_bank"],
                "coordinate_system": meta["coordinate_system"],
                "velocity_reference": meta["velocity_reference"],
                "track_reference": meta["track_reference"],
                "depth_reference": meta["depth_reference"],
                "transducer_depth_m": meta["transducer_depth_m"],
                "start_edge_distance_m": meta["start_edge_distance_m"],
                "end_edge_distance_m": meta["end_edge_distance_m"],
                "left_edge_distance_m": meta["left_edge_distance_m"],
                "right_edge_distance_m": meta["right_edge_distance_m"],
                "reported_discharge_m3_s": meta["reported_discharge_m3_s"],
                "published_session_discharge_m3_s": pub_q.get(tr.session_id, np.nan),
                "reported_area_m2": meta["reported_area_m2"],
                "mean_temperature_c": meta["mean_temperature_c"],
                "has_valid_gps": meta["has_valid_gps"],
                "qc_status": status,
            }
        )

    inv_df = pd.DataFrame(rows)

    # Hierarchical summary grouped by hydraulic stage, section, team, and instrument
    grp_cols = ["session_id", "section_id", "team_id", "instrument_serial", "instrument_type"]
    summary_df = (
        inv_df.groupby(grp_cols, as_index=False)
        .agg(
            n_transects=("transect_id", "count"),
            n_with_gps=("has_valid_gps", "sum"),
            published_discharge_m3_s=("published_session_discharge_m3_s", "first"),
            median_reported_discharge_m3_s=("reported_discharge_m3_s", "median"),
            iqr_reported_discharge_m3_s=(
                "reported_discharge_m3_s",
                lambda s: float(np.nanpercentile(s, 75) - np.nanpercentile(s, 25)),
            ),
            median_reported_area_m2=("reported_area_m2", "median"),
            mean_temperature_c=("mean_temperature_c", "mean"),
            median_duration_s=("duration_s", "median"),
        )
        .sort_values(["section_id", "session_id"])
        .reset_index(drop=True)
    )
    return inv_df, summary_df


def verify_expected_inventory(inv_df: pd.DataFrame) -> None:
    """Assert that the loaded archive matches all 250 expected Pyrimont MATLAB exports."""
    if len(inv_df) != 250:
        raise ValueError(f"Expected 250 total MATLAB transects, found {len(inv_df)}.")
    sess_col = "archive_session_id" if "archive_session_id" in inv_df.columns else "session_id"
    observed = inv_df.groupby([sess_col, "section_id"]).size().to_dict()
    for key, exp_count in EXPECTED_INVENTORY_COUNTS.items():
        got = int(observed.get(key, 0))
        if got != exp_count:
            raise ValueError(f"Inventory mismatch for {key}: expected {exp_count}, got {got}.")


def export_inventory(
    inv_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Export transect_inventory.csv and grouped inventory_summary.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    inv_path = out_dir / "transect_inventory.csv"
    sum_path = out_dir / "inventory_summary.csv"
    inv_df.to_csv(inv_path, index=False)
    summary_df.to_csv(sum_path, index=False)
    return inv_path, sum_path

