"""Physical-time synchronized trajectory tables for Phase 4 comparative animations A1..A4 (Section 17)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.interpolate import interp1d

from ..adcp.data_models import save_parquet
from ..flows.empirical import RestrictedLongitudinalFlow
from ..flows.streamfunctions import SingleVortexFlow
from ..results import NavigationResult, NavigationStatus
from ..solvers.longitudinal import (
    solve_constant_heading_longitudinal,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
)
from ..solvers.zermelo import solve_zermelo_cross_river
from .config import Phase3Config
from .empirical_inputs import Phase2BRepository


def _synchronize_boats_on_physical_time(
    animation_id: str,
    boats: list[tuple[str, NavigationResult, float, float, float]],
    *,
    dt_frame_s: float = 0.25,
) -> pd.DataFrame:
    """Sample multiple boats on a shared physical-time clock `t in [0, max_k T_k]` (Section 17).

    Faster boats arrive first (`arrival_status = 'arrived'`) and remain stationary at their
    destination with zero propulsion and ground velocity while slower boats finish crossing.
    Unreachable boats are recorded at `t = 0` with `arrival_status = 'unreachable'`.
    """
    finite_times = [res.crossing_time for _, res, _, _, _ in boats if res.success and math.isfinite(res.crossing_time)]
    t_max = max(finite_times) if finite_times else 1.0
    n_frames = max(2, int(math.ceil(t_max / dt_frame_s)) + 1)
    t_clock = np.linspace(0.0, t_max, n_frames, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for boat_label, res, y0_offset, L_phys, V in boats:
        if not res.success or res.time.size < 2 or not math.isfinite(res.crossing_time):
            rows.append(
                {
                    "animation_id": animation_id,
                    "boat_id": boat_label,
                    "frame_id": 0,
                    "time_s": 0.0,
                    "crossing_duration_s": math.nan,
                    "x_m": 0.0,
                    "y_m": y0_offset,
                    "X": 0.0,
                    "Y": y0_offset / L_phys,
                    "heading_rad": math.nan,
                    "heading_deg": math.nan,
                    "current_x_m_s": math.nan,
                    "current_y_m_s": math.nan,
                    "propulsion_x_m_s": 0.0,
                    "propulsion_y_m_s": 0.0,
                    "ground_velocity_x_m_s": 0.0,
                    "ground_velocity_y_m_s": 0.0,
                    "active_segment": "none",
                    "segment_start_time_s": math.nan,
                    "segment_end_time_s": math.nan,
                    "arrival_status": res.status.value,
                }
            )
            continue

        t_src, uidx = np.unique(res.time, return_index=True)
        T_k = float(res.crossing_time)
        x_fn = interp1d(t_src, res.x[uidx], kind="linear", bounds_error=False, fill_value=(float(res.x[0]), float(res.x[-1])))
        y_fn = interp1d(t_src, res.y[uidx], kind="linear", bounds_error=False, fill_value=(float(res.y[0]), float(res.y[-1])))
        th_unw = np.unwrap(res.heading[uidx])
        th_fn = interp1d(t_src, th_unw, kind="linear", bounds_error=False, fill_value=(float(th_unw[0]), float(th_unw[-1])))
        ux_fn = interp1d(t_src, res.current_velocity[uidx, 0], kind="linear", bounds_error=False, fill_value=(float(res.current_velocity[0, 0]), float(res.current_velocity[-1, 0])))
        uy_fn = interp1d(t_src, res.current_velocity[uidx, 1], kind="linear", bounds_error=False, fill_value=(float(res.current_velocity[0, 1]), float(res.current_velocity[-1, 1])))

        is_ba = res.status == NavigationStatus.OPTIMAL_BOUNDARY_ASSISTED
        t_junc = float(res.metadata.get("junction_time_s", 0.0)) if is_ba else 0.0
        j_bank = str(res.metadata.get("junction_bank", "start_bank_y0"))

        for fid, tv in enumerate(t_clock):
            t_f = float(tv)
            if t_f >= T_k - 1e-12:
                xv = float(res.x[-1])
                yv = y0_offset + float(res.y[-1])
                thv = float(th_unw[-1])
                uxv = float(res.current_velocity[-1, 0])
                uyv = float(res.current_velocity[-1, 1])
                px, py = 0.0, 0.0
                gx, gy = 0.0, 0.0
                seg = "arrived_at_destination"
                seg_t0, seg_t1 = T_k, t_max
                arr_stat = "arrived"
            else:
                xv = float(x_fn(t_f))
                yv = y0_offset + float(y_fn(t_f))
                thv = float(th_fn(t_f))
                uxv = float(ux_fn(t_f))
                uyv = float(uy_fn(t_f))
                px = V * math.cos(thv)
                py = V * math.sin(thv)
                gx = uxv + px
                gy = uyv + py
                arr_stat = "in_transit"
                if is_ba and j_bank == "start_bank_y0":
                    if abs(t_f - t_junc) <= 0.5 * dt_frame_s:
                        seg = "boundary_junction"
                        seg_t0, seg_t1 = t_junc, t_junc
                    elif t_f < t_junc:
                        seg = "upstream_compensation"
                        seg_t0, seg_t1 = 0.0, t_junc
                    else:
                        seg = "regular_crossing"
                        seg_t0, seg_t1 = t_junc, T_k
                elif is_ba:
                    if abs(t_f - t_junc) <= 0.5 * dt_frame_s:
                        seg = "boundary_junction"
                        seg_t0, seg_t1 = t_junc, t_junc
                    elif t_f > t_junc:
                        seg = "upstream_compensation"
                        seg_t0, seg_t1 = t_junc, T_k
                    else:
                        seg = "regular_crossing"
                        seg_t0, seg_t1 = 0.0, t_junc
                else:
                    seg = "regular_crossing"
                    seg_t0, seg_t1 = 0.0, T_k

            rows.append(
                {
                    "animation_id": animation_id,
                    "boat_id": boat_label,
                    "frame_id": fid,
                    "time_s": t_f,
                    "crossing_duration_s": T_k,
                    "x_m": xv,
                    "y_m": yv,
                    "X": xv / L_phys,
                    "Y": yv / L_phys,
                    "heading_rad": thv,
                    "heading_deg": math.degrees(thv),
                    "current_x_m_s": uxv,
                    "current_y_m_s": uyv,
                    "propulsion_x_m_s": px,
                    "propulsion_y_m_s": py,
                    "ground_velocity_x_m_s": gx,
                    "ground_velocity_y_m_s": gy,
                    "active_segment": seg,
                    "segment_start_time_s": seg_t0,
                    "segment_end_time_s": seg_t1,
                    "arrival_status": arr_stat,
                }
            )
    return pd.DataFrame(rows)


def export_phase3_animation_datasets(
    config: Phase3Config,
    repo: Phase2BRepository,
) -> Path:
    """Export physical-time synchronized Parquet datasets for Animations A1..A4 (Section 17)."""
    out_dir = config.phase3_dir / "animations"
    out_dir.mkdir(parents=True, exist_ok=True)
    sec_id = str(config.reference["section"])
    V_ref = float(config.reference["boat_speed_m_s"])
    L_syn = float(config.reference["synthetic_river_width_m"])

    frames: list[pd.DataFrame] = []

    # A1: Straight versus constant-heading versus optimized crossing at PY13 S1 (E3)
    sc_s1 = repo.get_scenario(sec_id, "S1", "E3_smooth_hermite")
    L_s1 = sc_s1.wetted_width_m
    frames.append(
        _synchronize_boats_on_physical_time(
            "A1_straight_vs_optimized_PY13_S1",
            [
                ("straight_N2", solve_straight_trajectory(sc_s1.flow, L_s1, V_ref, n_samples=601), 0.0, L_s1, V_ref),
                ("constant_heading_N3", solve_constant_heading_longitudinal(sc_s1.flow, L_s1, V_ref, n_samples=601), 0.0, L_s1, V_ref),
                ("optimal_N4", solve_optimal_longitudinal(sc_s1.flow, L_s1, V_ref, n_samples=601, include_junction_samples=True), 0.0, L_s1, V_ref),
            ],
        )
    )

    # A2: Increasing discharge across S3, S1, S2, S2Bis at PY13 (E3)
    a2_boats: list[tuple[str, NavigationResult, float, float, float]] = []
    for stg in ("S3", "S1", "S2", "S2Bis"):
        sc = repo.get_scenario(sec_id, stg, "E3_smooth_hermite")
        Lw = sc.wetted_width_m
        r_opt = solve_optimal_longitudinal(sc.flow, Lw, V_ref, n_samples=601, include_junction_samples=True)
        a2_boats.append((f"PY13_{stg}_optimal", r_opt, 0.0, Lw, V_ref))
    frames.append(_synchronize_boats_on_physical_time("A2_increasing_discharge_PY13", a2_boats))

    # A3: Near-bank accessibility on PY13 S2Bis across d in {0, 1, 2, 6} m
    sc_s2b = repo.get_scenario(sec_id, "S2Bis", "E3_smooth_hermite")
    L_s2b = sc_s2b.wetted_width_m
    a3_boats: list[tuple[str, NavigationResult, float, float, float]] = []
    for dv in (0.0, 1.0, 2.0, 6.0):
        fl_d = sc_s2b.flow if dv == 0.0 else RestrictedLongitudinalFlow(sc_s2b.flow, dv, L_s2b - dv)
        r_d = solve_optimal_longitudinal(fl_d, fl_d.river_width, V_ref, n_samples=601, include_junction_samples=True)
        a3_boats.append((f"clearance_{dv:.1f}m", r_d, dv, L_s2b, V_ref))
    frames.append(_synchronize_boats_on_physical_time("A3_near_bank_accessibility_S2Bis", a3_boats))

    # A4: Two-dimensional circulation comparing Av=0, centered Av=+0.15, and offset +u_y circulation tau<1
    a4_boats: list[tuple[str, NavigationResult, float, float, float]] = [
        ("background_Av0", solve_zermelo_cross_river(SingleVortexFlow(0.50, 0.0, 0.0, 0.50, 0.15), L_syn, V_ref, n_scan=361), 0.0, L_syn, V_ref),
        ("centered_Av_pos015", solve_zermelo_cross_river(SingleVortexFlow(0.50, 0.15, 0.0, 0.50, 0.15), L_syn, V_ref, n_scan=361), 0.0, L_syn, V_ref),
        ("transverse_current_offset_tau_lt_1", solve_zermelo_cross_river(SingleVortexFlow(0.50, 0.15, -0.15, 0.50, 0.15), L_syn, V_ref, n_scan=361), 0.0, L_syn, V_ref),
    ]
    frames.append(_synchronize_boats_on_physical_time("A4_two_dimensional_circulation", a4_boats))

    all_anim = pd.concat(frames, ignore_index=True)
    out_path = out_dir / "synchronized_animation_trajectories.parquet"
    save_parquet(all_anim, out_path)
    return out_path

