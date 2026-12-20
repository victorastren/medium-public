"""Three-level ADCP quality control: cell, ensemble, and transect filtering + sensitivity analysis (Task 2.4)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .data_models import Phase2Config, RegisteredTransect, save_parquet


@dataclass
class TransectQCResult:
    """Detailed cell-, ensemble-, and transect-level QC flags without overwriting raw data."""

    transect_id: str
    session_id: str
    section_id: str
    accepted: bool
    rejection_reasons: list[str]
    valid_cell_mask: NDArray[np.bool_]
    cell_outlier_flag: NDArray[np.bool_]
    valid_main_ensemble_mask: NDArray[np.bool_]
    valid_start_edge_mask: NDArray[np.bool_]
    valid_end_edge_mask: NDArray[np.bool_]
    ensemble_flags: dict[str, NDArray[np.bool_]]
    cell_rejection_counts: dict[str, int]
    summary_metrics: dict[str, Any]


def compute_robust_mad_flags(
    values: NDArray[np.float64],
    valid_mask: NDArray[np.bool_],
    sigma_threshold: float = 5.0,
) -> NDArray[np.bool_]:
    """Flag statistical outliers beyond sigma_threshold * 1.4826 * MAD (Section 2.4.5).

    Diagnostic flag only: genuine flow fluctuations and negative velocities are retained
    unless separately excluded.
    """
    flags = np.zeros_like(valid_mask, dtype=np.bool_)
    obs = values[valid_mask]
    obs = obs[np.isfinite(obs)]
    if obs.size < 10:
        return flags
    med = float(np.median(obs))
    mad = float(np.median(np.abs(obs - med)))
    s_robust = 1.4826 * mad
    if s_robust <= 1e-12:
        return flags
    flags[valid_mask] = np.abs(values[valid_mask] - med) > (sigma_threshold * s_robust)
    return flags


def evaluate_transect_qc(
    reg_tr: RegisteredTransect,
    *,
    main_step: int = 3,
    max_hdop: float = 5.0,
    max_pitch_deg: float = 15.0,
    max_roll_deg: float = 15.0,
    max_longitudinal_offset_m: float = 15.0,
    min_valid_depth_cells: int = 2,
    min_valid_ensemble_fraction: float = 0.50,
    min_measured_span_m: float = 45.0,
    min_snr_db: float = 1.0,
    beam_angle_deg: float = 25.0,
    mad_outlier_sigma: float = 5.0,
) -> TransectQCResult:
    """Apply cell-, ensemble-, and transect-level quality control to a RegisteredTransect."""
    tr = reg_tr.transect
    n_ens = tr.n_ensembles
    n_cells = tr.n_depth_cells

    # -------------------------------------------------------------------------
    # 1. Cell-level QC (Section 2.4.3 & 2.4.4)
    # Note: Missing WaterTrack.Correlation (NaN on M9 SmartPulse) is NOT rejected,
    # and genuine zero water velocities (u_E = 0, u_N = 0) are NOT treated as missing.
    # -------------------------------------------------------------------------
    vel_finite = np.all(np.isfinite(tr.velocity_enu[:, :, :3]), axis=2)
    in_water_col = (tr.cell_top_m >= 0.0) & (tr.cell_bottom_m <= tr.depth_m[:, None])

    # Sidelobe interference & instrument bottom-cell discard limit:
    # z_max_sidelobe = d + (h - d) * cos(gamma)
    d_imm = float(tr.metadata.get("transducer_depth_m", 0.0))
    cos_gamma = math.cos(math.radians(beam_angle_deg))
    z_sidelobe = d_imm + np.maximum(0.0, tr.depth_m - d_imm) * cos_gamma

    discard_pct = float(tr.metadata.get("discard_percent", 10.0)) / 100.0
    z_inst_limit = tr.depth_m * (1.0 - discard_pct)
    # Strictly enforce the more restrictive of the acoustic sidelobe limit and the
    # instrument-configured bottom discard percentage. Note: SonTek RiverSurveyor's
    # MATLAB export already NaN-masks the configured extrapolation_nDiscardCells (= 1)
    # bottom cell in WaterTrack.Velocity (verified across all 58,128 Pyrimont main
    # ensembles where Summary.Cells == count of finite in-column cells), so we do not
    # discard an additional bottom cell a second time.
    z_usable_max = np.minimum(z_sidelobe, z_inst_limit)
    clear_of_sidelobe = tr.cell_bottom_m <= (z_usable_max[:, None] + 1e-6)

    # Acoustic SNR across 4 beams (allow if SNR is all-NaN, else require min beam SNR >= threshold)
    import warnings

    snr_finite = np.any(np.isfinite(tr.snr_db), axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        min_beam_snr = np.nanmin(tr.snr_db, axis=2)
    snr_ok = (~snr_finite) | (min_beam_snr >= min_snr_db)

    valid_cell = vel_finite & in_water_col & clear_of_sidelobe & snr_ok

    # Diagnostic 5-MAD statistical outlier flag (recorded separately, not auto-deleted)
    outlier_x = compute_robust_mad_flags(reg_tr.u_x_cell, valid_cell, sigma_threshold=mad_outlier_sigma)
    outlier_y = compute_robust_mad_flags(reg_tr.u_y_cell, valid_cell, sigma_threshold=mad_outlier_sigma)
    cell_outlier_flag = outlier_x | outlier_y

    cell_rej_counts = {
        "padded_or_nan_velocity": int(np.sum(~vel_finite)),
        "below_depth_column": int(np.sum(vel_finite & (~in_water_col))),
        "sidelobe_bottom_interference": int(np.sum(vel_finite & in_water_col & (~clear_of_sidelobe))),
        "low_snr": int(np.sum(vel_finite & in_water_col & clear_of_sidelobe & (~snr_ok))),
        "flagged_mad_outlier_diagnostic": int(np.sum(cell_outlier_flag)),
        "accepted_cells": int(np.sum(valid_cell)),
    }

    # -------------------------------------------------------------------------
    # 2. Ensemble-level QC (Section 2.4.1 & 2.4.2)
    # -------------------------------------------------------------------------
    time_ok = np.isfinite(tr.time_s) & (tr.time_s > 0.0)
    depth_ok = np.isfinite(tr.depth_m) & (tr.depth_m > 0.0)
    pos_ok = np.isfinite(reg_tr.x_local_m) & np.isfinite(reg_tr.y_river_m)
    ref_ok = tr.track_reference > 0

    if reg_tr.registration_method == "gps_utm":
        gps_fix_ok = (tr.gps_quality > 0) & np.isfinite(tr.easting_m)
        hdop_ok = (~gps_fix_ok) | (np.isfinite(tr.hdop) & (tr.hdop <= max_hdop))
        positioning_ok = pos_ok & (
            (tr.step != main_step) | (gps_fix_ok & hdop_ok)
        )
    else:
        gps_fix_ok = np.ones(n_ens, dtype=np.bool_)
        hdop_ok = np.ones(n_ens, dtype=np.bool_)
        positioning_ok = pos_ok

    tilt_ok = (np.abs(tr.pitch_deg) <= max_pitch_deg) & (np.abs(tr.roll_deg) <= max_roll_deg)
    offset_ok = np.abs(reg_tr.x_local_m) <= max_longitudinal_offset_m
    n_valid_cells_ens = np.sum(valid_cell, axis=1)
    cells_count_ok = n_valid_cells_ens >= min_valid_depth_cells

    base_ens_ok = time_ok & depth_ok & ref_ok & positioning_ok & tilt_ok & offset_ok & cells_count_ok

    valid_main = (tr.step == main_step) & base_ens_ok
    valid_start_edge = (tr.step == 2) & time_ok & depth_ok & pos_ok
    valid_end_edge = (tr.step == 4) & time_ok & depth_ok & pos_ok

    ens_flags = {
        "fail_time": ~time_ok,
        "fail_depth": ~depth_ok,
        "fail_reference": ~ref_ok,
        "fail_gps_or_hdop": ~positioning_ok,
        "fail_pitch_roll": ~tilt_ok,
        "fail_longitudinal_offset": ~offset_ok,
        "fail_min_cells": ~cells_count_ok,
    }

    # -------------------------------------------------------------------------
    # 3. Transect-level QC (Section 2.4.6)
    # -------------------------------------------------------------------------
    reasons: list[str] = []
    if int(tr.metadata.get("coordinate_system_code", 2)) != 2:
        reasons.append("non_enu_coordinates")
    if int(tr.metadata.get("velocity_reference_code", 1)) == 0:
        reasons.append("unreferenced_instrument_velocity")
    if reg_tr.start_edge_inverted:
        reasons.append("inverted_start_edge_negative_discharge")
    if bool(tr.metadata.get("hydraulic_stage_unmatched", False)):
        reasons.append("unmatched_hydraulic_stage_timestamp")
    if bool(tr.metadata.get("stage_boundary_overlap", False)):
        reasons.append("hydraulic_stage_boundary_overlap")
    if bool(tr.metadata.get("is_transition_ramp", False)):
        reasons.append("hydraulic_transition_ramp")

    n_main_total = int(np.sum(tr.step == main_step))
    n_main_valid = int(np.sum(valid_main))
    frac_valid_main = (n_main_valid / n_main_total) if n_main_total > 0 else 0.0
    if n_main_total < 10 or frac_valid_main < min_valid_ensemble_fraction:
        reasons.append("insufficient_valid_main_ensembles")

    if n_main_valid >= 2:
        y_acc = reg_tr.y_river_m[valid_main]
        valid_span = float(np.nanmax(y_acc) - np.nanmin(y_acc))
    else:
        valid_span = 0.0
    if valid_span < min_measured_span_m:
        reasons.append("incomplete_transverse_span")

    rep_q = float(tr.metadata.get("reported_discharge_m3_s", math.nan))
    if not math.isfinite(rep_q) or rep_q <= 0.0:
        if "inverted_start_edge_negative_discharge" not in reasons:
            reasons.append("nonpositive_reported_discharge")

    # Update transect masks with baseline QC results
    tr.valid_cell = valid_cell
    tr.valid_ensemble = valid_main

    # Mixed track-reference check during Step == 3
    main_trefs = np.unique(tr.track_reference[tr.step == main_step])
    mixed_ref = bool(main_trefs.size > 1)

    # Total potentially in-column cells across Step == 3
    in_col_main = int(np.sum(in_water_col[tr.step == main_step]))
    valid_cells_main = int(np.sum(valid_cell[tr.step == main_step]))
    frac_valid_cells = (valid_cells_main / in_col_main) if in_col_main > 0 else 0.0

    # Mean longitudinal water speed over valid main ensembles
    mean_ux = float(np.nanmean(reg_tr.u_x_depth_avg[valid_main])) if n_main_valid > 0 else math.nan

    accepted = len(reasons) == 0
    summary = {
        "transect_id": tr.transect_id,
        "session_id": tr.session_id,
        "section_id": tr.section_id,
        "team_id": tr.team_id,
        "instrument_serial": tr.instrument_serial,
        "registration_method": reg_tr.registration_method,
        "crossing_direction": reg_tr.crossing_direction,
        "accepted": accepted,
        "qc_status": "accepted" if accepted else ";".join(reasons),
        "n_ensembles_total": n_ens,
        "n_main_ensembles": n_main_total,
        "n_valid_main_ensembles": n_main_valid,
        "fraction_valid_main_ensembles": frac_valid_main,
        "fraction_valid_water_column_cells": frac_valid_cells,
        "measured_valid_span_m": valid_span,
        "reported_discharge_m3_s": rep_q,
        "reported_area_m2": float(tr.metadata.get("reported_area_m2", math.nan)),
        "mean_depth_avg_ux_m_s": mean_ux,
        "mixed_track_reference": mixed_ref,
        "gps_vs_bt_span_diff_m": reg_tr.diagnostics.get("gps_vs_bt_span_diff_m", math.nan),
        "start_edge_inverted": reg_tr.start_edge_inverted,
        "n_flagged_mad_outliers": cell_rej_counts["flagged_mad_outlier_diagnostic"],
    }

    return TransectQCResult(
        transect_id=tr.transect_id,
        session_id=tr.session_id,
        section_id=tr.section_id,
        accepted=accepted,
        rejection_reasons=reasons,
        valid_cell_mask=valid_cell,
        cell_outlier_flag=cell_outlier_flag,
        valid_main_ensemble_mask=valid_main,
        valid_start_edge_mask=valid_start_edge,
        valid_end_edge_mask=valid_end_edge,
        ensemble_flags=ens_flags,
        cell_rejection_counts=cell_rej_counts,
        summary_metrics=summary,
    )


def run_quality_control_suite(
    registered_transects: list[RegisteredTransect],
    config: Phase2Config,
    out_dir: Path | None = None,
) -> tuple[list[TransectQCResult], pd.DataFrame, pd.DataFrame]:
    """Run baseline QC across all transects, flag session discharge outliers, and run threshold sensitivity."""
    qcfg = config.qc
    results: list[TransectQCResult] = []
    for rt in registered_transects:
        res = evaluate_transect_qc(
            rt,
            main_step=int(qcfg["main_transect_step"]),
            max_hdop=float(qcfg["max_hdop"]),
            max_pitch_deg=float(qcfg["max_pitch_deg"]),
            max_roll_deg=float(qcfg["max_roll_deg"]),
            max_longitudinal_offset_m=float(qcfg["max_longitudinal_offset_m"]),
            min_valid_depth_cells=int(qcfg["min_valid_depth_cells"]),
            min_valid_ensemble_fraction=float(qcfg["min_valid_ensemble_fraction"]),
            min_measured_span_m=float(qcfg.get("min_measured_span_m", 45.0)),
            min_snr_db=float(qcfg.get("min_snr_db", 1.0)),
            beam_angle_deg=float(qcfg.get("beam_angle_deg", 25.0)),
            mad_outlier_sigma=float(qcfg.get("mad_outlier_sigma", 5.0)),
        )
        results.append(res)

    summary_df = pd.DataFrame([r.summary_metrics for r in results])

    # Flag (without auto-discarding) unusual within-session discharge residuals (> 3.5 robust sigma)
    summary_df["discharge_residual_flag"] = False
    for (_, _), grp in summary_df[summary_df["accepted"]].groupby(["session_id", "section_id"]):
        q_vals = grp["reported_discharge_m3_s"].to_numpy(dtype=np.float64)
        if q_vals.size >= 5:
            med_q = float(np.nanmedian(q_vals))
            s_rob = max(1.4826 * float(np.nanmedian(np.abs(q_vals - med_q))), 0.02 * abs(med_q))
            flag_idx = grp.index[np.abs(q_vals - med_q) > 3.5 * s_rob]
            summary_df.loc[flag_idx, "discharge_residual_flag"] = True

    # Aggregate rejection reason statistics + threshold sensitivity sweep (Section 2.4.2 & 2.4.6)
    stat_rows: list[dict[str, object]] = []
    main_step = int(qcfg["main_transect_step"])

    total_main_ens = sum(int(np.sum(rt.transect.step == main_step)) for rt in registered_transects)
    for flag_name in (
        "fail_time",
        "fail_depth",
        "fail_reference",
        "fail_gps_or_hdop",
        "fail_pitch_roll",
        "fail_longitudinal_offset",
        "fail_min_cells",
    ):
        cnt = sum(
            int(np.sum(res.ensemble_flags[flag_name][rt.transect.step == main_step]))
            for rt, res in zip(registered_transects, results)
        )
        stat_rows.append(
            {
                "category": "baseline_main_ensemble_rejection",
                "parameter": flag_name,
                "setting": "baseline",
                "rejected_count": cnt,
                "total_count": total_main_ens,
                "rejected_fraction": cnt / max(1, total_main_ens),
            }
        )

    for cell_key in (
        "padded_or_nan_velocity",
        "below_depth_column",
        "sidelobe_bottom_interference",
        "low_snr",
        "flagged_mad_outlier_diagnostic",
        "accepted_cells",
    ):
        cnt = sum(res.cell_rejection_counts[cell_key] for res in results)
        tot_c = sum(rt.transect.n_ensembles * rt.transect.n_depth_cells for rt in registered_transects)
        stat_rows.append(
            {
                "category": "baseline_cell_accounting",
                "parameter": cell_key,
                "setting": "baseline",
                "rejected_count": cnt,
                "total_count": tot_c,
                "rejected_fraction": cnt / max(1, tot_c),
            }
        )

    # Sensitivity sweep over longitudinal offset, HDOP, pitch/roll, min_cells
    sens_specs: list[tuple[str, str, list[float]]] = [
        ("max_longitudinal_offset_m", "longitudinal_offset_m", list(qcfg.get("sensitivity_longitudinal_offsets_m", [3.0, 5.0, 10.0, 15.0]))),
        ("max_hdop", "hdop", list(qcfg.get("sensitivity_hdops", [3.0, 5.0, 8.0]))),
        ("max_pitch_deg", "pitch_roll_deg", list(qcfg.get("sensitivity_pitch_roll_deg", [10.0, 15.0, 20.0]))),
        ("min_valid_depth_cells", "min_valid_cells", [float(c) for c in qcfg.get("sensitivity_min_cells", [1, 2, 3])]),
    ]
    for kw_name, label_name, val_list in sens_specs:
        for v in val_list:
            kw: dict[str, Any] = {
                "main_step": main_step,
                "max_hdop": float(qcfg["max_hdop"]),
                "max_pitch_deg": float(qcfg["max_pitch_deg"]),
                "max_roll_deg": float(qcfg["max_roll_deg"]),
                "max_longitudinal_offset_m": float(qcfg["max_longitudinal_offset_m"]),
                "min_valid_depth_cells": int(qcfg["min_valid_depth_cells"]),
                "min_valid_ensemble_fraction": float(qcfg["min_valid_ensemble_fraction"]),
                "min_measured_span_m": float(qcfg.get("min_measured_span_m", 45.0)),
            }
            if kw_name == "max_pitch_deg":
                kw["max_pitch_deg"] = float(v)
                kw["max_roll_deg"] = float(v)
            elif kw_name == "min_valid_depth_cells":
                kw["min_valid_depth_cells"] = int(v)
            else:
                kw[kw_name] = float(v)

            n_tr_rej = 0
            n_ens_rej = 0
            for rt in registered_transects:
                r_s = evaluate_transect_qc(rt, **kw)
                if not r_s.accepted:
                    n_tr_rej += 1
                m_mask = rt.transect.step == main_step
                n_ens_rej += int(np.sum(m_mask) - np.sum(r_s.valid_main_ensemble_mask))
            # Restore baseline masks on rt.transect after sensitivity evaluation
            for rt, base_res in zip(registered_transects, results):
                rt.transect.valid_cell = base_res.valid_cell_mask
                rt.transect.valid_ensemble = base_res.valid_main_ensemble_mask

            stat_rows.append(
                {
                    "category": "sensitivity_main_ensembles",
                    "parameter": label_name,
                    "setting": str(v),
                    "rejected_count": n_ens_rej,
                    "total_count": total_main_ens,
                    "rejected_fraction": n_ens_rej / max(1, total_main_ens),
                }
            )
            stat_rows.append(
                {
                    "category": "sensitivity_transects",
                    "parameter": label_name,
                    "setting": str(v),
                    "rejected_count": n_tr_rej,
                    "total_count": len(registered_transects),
                    "rejected_fraction": n_tr_rej / max(1, len(registered_transects)),
                }
            )

    rej_stats_df = pd.DataFrame(stat_rows)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(out_dir / "transect_qc_summary.csv", index=False)
        rej_stats_df.to_csv(out_dir / "qc_rejection_statistics.csv", index=False)
        with open(out_dir / "qc_config_used.json", "w", encoding="utf-8") as f_cfg:
            json.dump(qcfg, f_cfg, indent=2)

        ens_qc_frames = []
        for rt, res in zip(registered_transects, results):
            tr = rt.transect
            ens_qc_frames.append(
                pd.DataFrame(
                    {
                        "transect_id": tr.transect_id,
                        "session_id": tr.session_id,
                        "section_id": tr.section_id,
                        "ensemble_idx": np.arange(tr.n_ensembles, dtype=np.int32),
                        "step": tr.step,
                        "valid_main_ensemble": res.valid_main_ensemble_mask,
                        "valid_start_edge": res.valid_start_edge_mask,
                        "valid_end_edge": res.valid_end_edge_mask,
                        "n_valid_cells": np.sum(res.valid_cell_mask, axis=1),
                        "n_mad_outliers": np.sum(res.cell_outlier_flag, axis=1),
                        **res.ensemble_flags,
                    }
                )
            )
        save_parquet(pd.concat(ens_qc_frames, ignore_index=True), out_dir / "ensemble_qc.parquet")

    return results, summary_df, rej_stats_df
