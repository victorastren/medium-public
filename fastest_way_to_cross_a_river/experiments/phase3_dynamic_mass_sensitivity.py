#!/usr/bin/env python3
"""Standalone Phase 3E/3F extension: effective boat-mass sensitivity at PY13 (S2Bis).

Sweeps effective boat mass m_eff in {25, 50, 80, 100, 140, 200, 400, 800} kg
across four bank clearances d in {0, 2, 4, 8} m and both initial conditions
(cold_start, cruising_start) — 64 dynamic optimizations + 4 kinematic references —
while holding k_d = 10 kg/m, V = 1.5 m/s, F_p = 22.5 N, and E3_smooth_hermite fixed.

Features:
  - Per-configuration disk caching (resumable if interrupted)
  - Parallel execution across CPU cores with single-thread BLAS guard
  - Automatic mesh refinement (210 / 280 intervals) for flagged, high-mass, or
    reversal-adjacent configurations
  - Regression check at m_eff = 100 kg against validated bank-clearance results
  - Monotonicity & interior-minimum diagnostics per (d, start_condition)

Outputs under outputs/phase3/dynamic_mass_sensitivity/:
  - mass_sensitivity_results.csv
  - mass_sensitivity_trajectories.parquet
  - mass_sensitivity_mesh_convergence.csv
  - mass_sensitivity_validation.csv
  - mass_sensitivity_summary.json
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import pickle
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from river_crossing.adcp.data_models import save_parquet
from river_crossing.flows.empirical import RestrictedLongitudinalFlow
from river_crossing.phase3.config import Phase3Config
from river_crossing.phase3.empirical_inputs import Phase2BRepository
from river_crossing.solvers.dynamic_boat import (
    DynamicBoatParameters,
    StartCondition,
    solve_dynamic_minimum_time,
)
from river_crossing.solvers.longitudinal import solve_optimal_longitudinal

SECTION_ID = "PY13"
STAGE_ID = "S2Bis"
RECON_ID = "E3_smooth_hermite"
EXPECTED_WIDTH_M = 72.37264250230656

K_D = 10.0
V_EQ = 1.5
REF_MASS_KG = 100.0
BANK_CLEARANCES_M = (0.0, 2.0, 4.0, 8.0)
EFFECTIVE_MASSES_KG = (25.0, 50.0, 80.0, 100.0, 140.0, 200.0, 400.0, 800.0)
START_CONDITIONS: tuple[StartCondition, ...] = ("cold_start", "cruising_start")

OUT_DIR = ROOT / "outputs" / "phase3" / "dynamic_mass_sensitivity"
CACHE_DIR = OUT_DIR / "cache"
RESULTS_CSV = OUT_DIR / "mass_sensitivity_results.csv"
TRAJ_PARQUET = OUT_DIR / "mass_sensitivity_trajectories.parquet"
MESH_CSV = OUT_DIR / "mass_sensitivity_mesh_convergence.csv"
VALID_CSV = OUT_DIR / "mass_sensitivity_validation.csv"
SUMMARY_JSON = OUT_DIR / "mass_sensitivity_summary.json"

REF_100KG_TIMES: dict[tuple[float, str], float] = {
    (0.0, "cold_start"): 96.655,
    (0.0, "cruising_start"): 92.027,
    (2.0, "cold_start"): 140.867,
    (2.0, "cruising_start"): 130.433,
    (4.0, "cold_start"): 180.141,
    (4.0, "cruising_start"): 163.724,
    (8.0, "cold_start"): 285.004,
    (8.0, "cruising_start"): 250.553,
}


def _cache_path(d: float, mass: float, sc: str, n_intervals: int) -> Path:
    return CACHE_DIR / f"d{d:.2f}_m{mass:06.1f}_{sc}_n{n_intervals}.pkl"


def _wrap_deg(rad: float) -> float:
    return float(((math.degrees(rad) + 180.0) % 360.0) - 180.0)


def _solve_one(task: tuple[float, float, str, int]) -> dict[str, Any]:
    """Worker solving (or loading from cache) a single (d, mass, start_condition, n_intervals) case."""
    d, mass, sc, n_intervals = task
    cpath = _cache_path(d, mass, sc, n_intervals)
    if cpath.is_file():
        with cpath.open("rb") as fh:
            return pickle.load(fh)

    config = Phase3Config.from_toml(None, mode="standard")
    repo = Phase2BRepository(config)
    scenario = repo.get_scenario(SECTION_ID, STAGE_ID, RECON_ID)
    L = float(scenario.wetted_width_m)
    flow = scenario.flow
    restricted_flow = flow if d == 0.0 else RestrictedLongitudinalFlow(flow, y_min=d, y_max=L - d)
    L_d = L - 2.0 * d

    kinematic = solve_optimal_longitudinal(
        restricted_flow, L_d, V_EQ, n_samples=601, include_junction_samples=True
    )
    assert kinematic.success, f"Kinematic solver failed at d={d}"
    T_kin = float(kinematic.crossing_time)

    boat = DynamicBoatParameters(
        effective_mass_kg=mass,
        drag_coeff_kg_m=K_D,
        terminal_speed_m_s=V_EQ,
    )
    sm: StartCondition = sc  # type: ignore[assignment]
    dyn = solve_dynamic_minimum_time(
        restricted_flow,
        L_d,
        boat,
        start_condition=sm,
        kinematic_seed=kinematic,
        n_intervals=n_intervals,
        maxiter=500,
        ftol=1e-9,
        n_samples=501,
    )

    record: dict[str, Any] = {
        "clearance_m": d,
        "effective_mass_kg": mass,
        "start_condition": sc,
        "n_intervals": n_intervals,
        "navigable_width_m": L_d,
        "response_time_s": float(boat.response_time_s),
        "stokes_number": float(boat.stokes_number(L_d)),
        "kinematic_time_s": T_kin,
        "success": bool(dyn.get("success", False)),
        "optimizer_success": bool(dyn.get("optimizer_success", False)),
        "optimizer_status": int(dyn.get("optimizer_status", -1)),
        "optimizer_termination_message": str(dyn.get("optimizer_termination_message", "")),
        "continuous_trajectory_feasible": bool(dyn.get("continuous_trajectory_feasible", False)),
        "solution_classification": str(dyn.get("solution_classification", "failed")),
        "selected_seed": str(dyn.get("selected_seed", "")),
        "num_distinct_feasible_branches": int(dyn.get("num_distinct_feasible_branches", 0)),
    }

    if dyn.get("success", False):
        T_dyn = float(dyn["crossing_time_s"])
        dT = T_dyn - T_kin
        dT_pct = 100.0 * dT / T_kin
        x_arr = np.asarray(dyn["x_m"], dtype=np.float64)
        y_phys = np.asarray(dyn["y_m"], dtype=np.float64) + d
        th_arr = np.asarray(dyn["heading_rad"], dtype=np.float64)
        record.update(
            {
                "dynamic_time_s": T_dyn,
                "delta_time_s": dT,
                "relative_delta_pct": dT_pct,
                "max_relative_speed_m_s": float(dyn["max_relative_speed_m_s"]),
                "max_upstream_excursion_m": float(dyn["max_upstream_excursion_m"]),
                "max_downstream_excursion_m": max(0.0, float(np.max(x_arr))),
                "path_length_m": float(dyn["path_length_m"]),
                "initial_heading_deg": _wrap_deg(float(th_arr[0])),
                "mesh_change_pct": float(dyn["mesh_crossing_time_change_pct"]),
                "continuous_ode_endpoint_error_m": float(dyn["continuous_ode_endpoint_error_m"]),
                "continuous_domain_violation_m": float(dyn["continuous_domain_violation_m"]),
                "max_collocation_defect_dimless": float(dyn["max_collocation_defect_dimless"]),
                "time_s": np.asarray(dyn["time_s"], dtype=np.float64),
                "x_m": x_arr,
                "y_m": y_phys,
                "vx_m_s": np.asarray(dyn["vx_m_s"], dtype=np.float64),
                "vy_m_s": np.asarray(dyn["vy_m_s"], dtype=np.float64),
                "heading_rad": th_arr,
                "current_x_m_s": np.asarray(dyn["current_x_m_s"], dtype=np.float64),
                "current_y_m_s": np.asarray(dyn["current_y_m_s"], dtype=np.float64),
                "relative_speed_m_s": np.asarray(dyn["relative_speed_m_s"], dtype=np.float64),
            }
        )
    else:
        record.update(
            {
                "dynamic_time_s": math.nan,
                "delta_time_s": math.nan,
                "relative_delta_pct": math.nan,
                "max_relative_speed_m_s": math.nan,
                "max_upstream_excursion_m": math.nan,
                "max_downstream_excursion_m": math.nan,
                "path_length_m": math.nan,
                "initial_heading_deg": math.nan,
                "mesh_change_pct": math.nan,
                "continuous_ode_endpoint_error_m": math.nan,
                "continuous_domain_violation_m": math.nan,
                "max_collocation_defect_dimless": math.nan,
            }
        )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with cpath.open("wb") as fh:
        pickle.dump(record, fh)
    return record


def _run_batch(tasks: list[tuple[float, float, str, int]], max_workers: int, label: str) -> list[dict[str, Any]]:
    if not tasks:
        return []
    results: list[dict[str, Any]] = []
    print(f"\n[{label}] Running {len(tasks)} optimizations with {max_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_solve_one, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            t = futs[fut]
            rec = fut.result()
            results.append(rec)
            d, m, sc, n = t
            t_str = f"{rec['dynamic_time_s']:.3f} s ({rec['relative_delta_pct']:+.2f}%)" if math.isfinite(rec["dynamic_time_s"]) else "FAILED"
            print(
                f"  [{i:2d}/{len(tasks)}] d={d:3.1f}m m={m:5.0f}kg {sc:14s} N={n:3d} -> "
                f"{t_str} | opt={rec['optimizer_success']} ode={rec['continuous_trajectory_feasible']} "
                f"chg={rec['mesh_change_pct']:.3f}% err={rec['continuous_ode_endpoint_error_m']:.4f}m",
                flush=True,
            )
    return results


def _detect_reversals(results_map: dict[tuple[float, float, str], dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Identify any reversal in consecutive travel-time differences across EFFECTIVE_MASSES_KG."""
    reversals: dict[str, list[dict[str, Any]]] = {}
    for d in BANK_CLEARANCES_M:
        for sc in START_CONDITIONS:
            key = f"d={d:g}m_{sc}"
            pts = []
            for m in EFFECTIVE_MASSES_KG:
                r = results_map[(d, m, sc)]
                if r["success"] and math.isfinite(r["dynamic_time_s"]):
                    pts.append((m, float(r["dynamic_time_s"])))
            found = []
            for i in range(1, len(pts) - 1):
                d_prev = pts[i][1] - pts[i - 1][1]
                d_next = pts[i + 1][1] - pts[i][1]
                if d_prev * d_next < 0:
                    kind = "local_minimum" if (d_prev < 0 and d_next > 0) else "local_maximum"
                    found.append(
                        {
                            "mass_kg": pts[i][0],
                            "time_s": pts[i][1],
                            "kind": kind,
                            "delta_prev_s": d_prev,
                            "delta_next_s": d_next,
                            "neighbors_kg": [pts[i - 1][0], pts[i][0], pts[i + 1][0]],
                        }
                    )
            reversals[key] = found
    return reversals


def _pick_preferred(existing: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Prefer converged + continuously feasible solution, then finer mesh resolution."""
    def score(r: dict[str, Any]) -> tuple[int, int, int, int]:
        return (
            int(bool(r["success"])),
            int(bool(r["continuous_trajectory_feasible"])),
            int(bool(r["optimizer_success"])),
            int(r["n_intervals"]),
        )
    return candidate if score(candidate) > score(existing) else existing


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dynamic boat-mass sensitivity sweep.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    parser.add_argument("--skip-refine", action="store_true", help="Skip 210/280 mesh refinement stage")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    config = Phase3Config.from_toml(None, mode="standard")
    repo = Phase2BRepository(config)
    scenario = repo.get_scenario(SECTION_ID, STAGE_ID, RECON_ID)
    L = float(scenario.wetted_width_m)
    flow = scenario.flow
    assert abs(L - EXPECTED_WIDTH_M) < 1e-6

    # Stage 1: Kinematic references (4 solutions)
    kin_refs: dict[float, Any] = {}
    traj_frames: list[pd.DataFrame] = []
    for d in BANK_CLEARANCES_M:
        rflow = flow if d == 0.0 else RestrictedLongitudinalFlow(flow, y_min=d, y_max=L - d)
        L_d = L - 2.0 * d
        kin = solve_optimal_longitudinal(rflow, L_d, V_EQ, n_samples=601, include_junction_samples=True)
        assert kin.success and kin.status.value == "optimal_boundary_assisted"
        kin_refs[d] = kin
        n_k = int(kin.time.size)
        yk_phys = np.asarray(kin.y, dtype=np.float64) + d
        xk_phys = np.asarray(kin.x, dtype=np.float64)
        th_k = np.asarray(kin.heading, dtype=np.float64)
        ux_k = np.asarray(flow.velocity(yk_phys), dtype=np.float64)
        uy_k = np.zeros(n_k, dtype=np.float64)
        vx_k = ux_k + V_EQ * np.cos(th_k)
        vy_k = V_EQ * np.sin(th_k)
        traj_frames.append(
            pd.DataFrame(
                {
                    "effective_mass_kg": np.zeros(n_k, dtype=np.float64),
                    "clearance_m": np.full(n_k, d, dtype=np.float64),
                    "model_variant": ["kinematic"] * n_k,
                    "n_intervals": np.zeros(n_k, dtype=np.int64),
                    "sample_id": np.arange(n_k, dtype=np.int64),
                    "time_s": np.asarray(kin.time, dtype=np.float64),
                    "x_m": xk_phys,
                    "y_m": yk_phys,
                    "vx_m_s": vx_k,
                    "vy_m_s": vy_k,
                    "heading_rad": th_k,
                    "current_x_m_s": ux_k,
                    "current_y_m_s": uy_k,
                    "relative_speed_m_s": np.hypot(vx_k - ux_k, vy_k - uy_k),
                }
            )
        )
        print(f"[KINEMATIC] d={d:3.1f}m L_d={L_d:.2f}m T_kin={kin.crossing_time:.3f} s", flush=True)

    # Stage 2: Initial 64 dynamic optimizations at N = 140
    base_tasks = [
        (d, m, sc, 140)
        for d in BANK_CLEARANCES_M
        for m in EFFECTIVE_MASSES_KG
        for sc in START_CONDITIONS
    ]
    all_runs = _run_batch(base_tasks, args.workers, "STAGE 1 (N=140)")
    best_map: dict[tuple[float, float, str], dict[str, Any]] = {
        (r["clearance_m"], r["effective_mass_kg"], r["start_condition"]): r
        for r in all_runs
    }

    # Verify 100 kg regression against baseline N=140 runs
    reg_diffs = {}
    for (d, sc), exp_t in REF_100KG_TIMES.items():
        got_t = float(best_map[(d, REF_MASS_KG, sc)]["dynamic_time_s"])
        reg_diffs[f"d={d:g}m_{sc}"] = got_t - exp_t
        print(f"[REGRESSION 100 kg] d={d:3.1f}m {sc:14s}: got={got_t:.3f} s, ref={exp_t:.3f} s (diff={got_t-exp_t:+.4f} s)", flush=True)

    reversals_140 = _detect_reversals(best_map)
    for k, rev in reversals_140.items():
        if rev:
            print(f"[REVERSAL @ N=140] {k}: {rev}", flush=True)

    # Stage 3: Targeted mesh refinement (N = 210, then N = 280 if still flagged)
    if not args.skip_refine:
        refine_set: set[tuple[float, float, str]] = set()
        for key, r in best_map.items():
            d, m, sc = key
            if (
                (not r["success"])
                or (not r["optimizer_success"])
                or (not r["continuous_trajectory_feasible"])
                or (math.isfinite(r["mesh_change_pct"]) and r["mesh_change_pct"] > 0.5)
                or m >= 800.0
            ):
                refine_set.add(key)
        for rev_key, rev_list in reversals_140.items():
            if not rev_list:
                continue
            d_str, sc_part = rev_key.split("_", 1)
            d_val = float(d_str[2:-1])
            for rev in rev_list:
                for mn in rev["neighbors_kg"]:
                    refine_set.add((d_val, float(mn), sc_part))

        tasks_210 = sorted((d, m, sc, 210) for (d, m, sc) in refine_set)
        runs_210 = _run_batch(tasks_210, args.workers, "STAGE 2 REFINEMENT (N=210)")
        all_runs.extend(runs_210)

        need_280: set[tuple[float, float, str]] = set()
        for r in runs_210:
            key = (r["clearance_m"], r["effective_mass_kg"], r["start_condition"])
            prev = best_map[key]
            delta_vs_140 = (
                100.0 * abs(r["dynamic_time_s"] - prev["dynamic_time_s"]) / prev["dynamic_time_s"]
                if (r["success"] and prev["success"] and math.isfinite(prev["dynamic_time_s"]))
                else math.inf
            )
            if (
                (not r["success"])
                or (not r["continuous_trajectory_feasible"])
                or (delta_vs_140 > 0.5)
                or (r["effective_mass_kg"] >= 800.0)
            ):
                need_280.add(key)
            best_map[key] = _pick_preferred(prev, r)

        if need_280:
            tasks_280 = sorted((d, m, sc, 280) for (d, m, sc) in need_280)
            runs_280 = _run_batch(tasks_280, args.workers, "STAGE 3 REFINEMENT (N=280)")
            all_runs.extend(runs_280)
            for r in runs_280:
                key = (r["clearance_m"], r["effective_mass_kg"], r["start_condition"])
                best_map[key] = _pick_preferred(best_map[key], r)

    # Build output tables
    ref_time_map = {
        (d, sc): float(best_map[(d, REF_MASS_KG, sc)]["dynamic_time_s"])
        for d in BANK_CLEARANCES_M
        for sc in START_CONDITIONS
    }

    res_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for d in BANK_CLEARANCES_M:
        for sc in START_CONDITIONS:
            for m in EFFECTIVE_MASSES_KG:
                r = best_map[(d, m, sc)]
                L_d = float(r["navigable_width_m"])
                end_tol = max(0.10, 0.0015 * L_d)
                dom_tol = max(0.02, 0.0005 * L_d)
                ref_t = ref_time_map[(d, sc)]
                d_vs_ref = float(r["dynamic_time_s"]) - ref_t if math.isfinite(r["dynamic_time_s"]) else math.nan

                res_rows.append(
                    {
                        "effective_mass_kg": m,
                        "clearance_m": d,
                        "navigable_width_m": L_d,
                        "start_condition": sc,
                        "response_time_s": r["response_time_s"],
                        "stokes_number": r["stokes_number"],
                        "kinematic_time_s": r["kinematic_time_s"],
                        "dynamic_time_s": r["dynamic_time_s"],
                        "delta_time_s": r["delta_time_s"],
                        "relative_delta_pct": r["relative_delta_pct"],
                        "delta_vs_reference_mass_s": d_vs_ref,
                        "max_relative_speed_m_s": r["max_relative_speed_m_s"],
                        "max_upstream_excursion_m": r["max_upstream_excursion_m"],
                        "max_downstream_excursion_m": r["max_downstream_excursion_m"],
                        "path_length_m": r["path_length_m"],
                        "initial_heading_deg": r["initial_heading_deg"],
                        "n_intervals": r["n_intervals"],
                        "optimizer_success": r["optimizer_success"],
                        "continuous_trajectory_feasible": r["continuous_trajectory_feasible"],
                        "mesh_change_pct": r["mesh_change_pct"],
                        "continuous_ode_endpoint_error_m": r["continuous_ode_endpoint_error_m"],
                        "continuous_domain_violation_m": r["continuous_domain_violation_m"],
                        "max_collocation_defect_dimless": r["max_collocation_defect_dimless"],
                        "selected_seed": r["selected_seed"],
                        "num_distinct_feasible_branches": r["num_distinct_feasible_branches"],
                    }
                )
                val_rows.append(
                    {
                        "effective_mass_kg": m,
                        "clearance_m": d,
                        "start_condition": sc,
                        "n_intervals": r["n_intervals"],
                        "endpoint_tol_m": end_tol,
                        "continuous_ode_endpoint_error_m": r["continuous_ode_endpoint_error_m"],
                        "endpoint_ok": bool(math.isfinite(r["continuous_ode_endpoint_error_m"]) and r["continuous_ode_endpoint_error_m"] <= end_tol),
                        "domain_tol_m": dom_tol,
                        "continuous_domain_violation_m": r["continuous_domain_violation_m"],
                        "domain_ok": bool(math.isfinite(r["continuous_domain_violation_m"]) and r["continuous_domain_violation_m"] <= dom_tol),
                        "optimizer_success": r["optimizer_success"],
                        "continuous_trajectory_feasible": r["continuous_trajectory_feasible"],
                        "solution_classification": r["solution_classification"],
                        "optimizer_termination_message": r["optimizer_termination_message"],
                    }
                )
                if r["success"] and "time_s" in r:
                    n_d = int(r["time_s"].size)
                    traj_frames.append(
                        pd.DataFrame(
                            {
                                "effective_mass_kg": np.full(n_d, m, dtype=np.float64),
                                "clearance_m": np.full(n_d, d, dtype=np.float64),
                                "model_variant": [sc] * n_d,
                                "n_intervals": np.full(n_d, int(r["n_intervals"]), dtype=np.int64),
                                "sample_id": np.arange(n_d, dtype=np.int64),
                                "time_s": r["time_s"],
                                "x_m": r["x_m"],
                                "y_m": r["y_m"],
                                "vx_m_s": r["vx_m_s"],
                                "vy_m_s": r["vy_m_s"],
                                "heading_rad": r["heading_rad"],
                                "current_x_m_s": r["current_x_m_s"],
                                "current_y_m_s": r["current_y_m_s"],
                                "relative_speed_m_s": r["relative_speed_m_s"],
                            }
                        )
                    )

    mesh_rows = [
        {
            "effective_mass_kg": r["effective_mass_kg"],
            "clearance_m": r["clearance_m"],
            "start_condition": r["start_condition"],
            "n_intervals": r["n_intervals"],
            "dynamic_time_s": r["dynamic_time_s"],
            "relative_delta_pct": r["relative_delta_pct"],
            "mesh_change_pct": r["mesh_change_pct"],
            "continuous_ode_endpoint_error_m": r["continuous_ode_endpoint_error_m"],
            "continuous_domain_violation_m": r["continuous_domain_violation_m"],
            "max_collocation_defect_dimless": r["max_collocation_defect_dimless"],
            "optimizer_success": r["optimizer_success"],
            "continuous_trajectory_feasible": r["continuous_trajectory_feasible"],
            "selected_seed": r["selected_seed"],
        }
        for r in sorted(all_runs, key=lambda x: (x["clearance_m"], x["start_condition"], x["effective_mass_kg"], x["n_intervals"]))
    ]

    df_res = pd.DataFrame(res_rows)
    df_mesh = pd.DataFrame(mesh_rows)
    df_val = pd.DataFrame(val_rows)
    df_traj = pd.concat(traj_frames, ignore_index=True)

    df_res.to_csv(RESULTS_CSV, index=False)
    df_mesh.to_csv(MESH_CSV, index=False)
    df_val.to_csv(VALID_CSV, index=False)
    save_parquet(df_traj, TRAJ_PARQUET)

    reversals_final = _detect_reversals(best_map)
    minima_summary: dict[str, Any] = {}
    for d in BANK_CLEARANCES_M:
        for sc in START_CONDITIONS:
            sub = df_res[(df_res["clearance_m"] == d) & (df_res["start_condition"] == sc)].sort_values("effective_mass_kg")
            idx_min = sub["dynamic_time_s"].idxmin()
            row_min = sub.loc[idx_min]
            diffs = np.diff(sub["dynamic_time_s"].to_numpy(dtype=float))
            minima_summary[f"d={d:g}m_{sc}"] = {
                "min_mass_kg": float(row_min["effective_mass_kg"]),
                "min_time_s": float(row_min["dynamic_time_s"]),
                "min_rel_delta_pct": float(row_min["relative_delta_pct"]),
                "monotone_increasing": bool(np.all(diffs >= -1e-9)),
                "monotone_decreasing": bool(np.all(diffs <= 1e-9)),
                "reversals": reversals_final[f"d={d:g}m_{sc}"],
            }

    summary = {
        "n_total": int(len(df_res)),
        "n_optimizer_converged": int(df_res["optimizer_success"].sum()),
        "n_continuously_feasible": int(df_res["continuous_trajectory_feasible"].sum()),
        "n_mesh_runs_total": int(len(df_mesh)),
        "max_endpoint_error_m": float(df_res["continuous_ode_endpoint_error_m"].max()),
        "max_domain_violation_m": float(df_res["continuous_domain_violation_m"].max()),
        "max_collocation_defect_dimless": float(df_res["max_collocation_defect_dimless"].max()),
        "max_regression_100kg_abs_diff_s": float(max(abs(v) for v in reg_diffs.values())),
        "regression_100kg_diffs_s": reg_diffs,
        "series_summary": minima_summary,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n[SAVED] {RESULTS_CSV} ({len(df_res)} rows)")
    print(f"[SAVED] {MESH_CSV} ({len(df_mesh)} rows)")
    print(f"[SAVED] {VALID_CSV} ({len(df_val)} rows)")
    print(f"[SAVED] {TRAJ_PARQUET} ({len(df_traj)} rows)")
    print(f"[SAVED] {SUMMARY_JSON}")
    print(
        f"[CHECK] converged={summary['n_optimizer_converged']}/{summary['n_total']}, "
        f"feasible={summary['n_continuously_feasible']}/{summary['n_total']}, "
        f"max_reg_diff={summary['max_regression_100kg_abs_diff_s']:.4f} s, "
        f"max_end_err={summary['max_endpoint_error_m']:.4f} m, "
        f"max_dom_viol={summary['max_domain_violation_m']:.4f} m"
    )


if __name__ == "__main__":
    main()

