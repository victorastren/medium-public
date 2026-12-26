#!/usr/bin/env python3
"""Targeted N=280 cruising-start minima refinement extending phase3_dynamic_mass_sensitivity.

Computes uniform-mesh (N = 280 collocation intervals) cruising-start minimum travel
times on dense brackets around the apparent minima at d in {0, 2, 4, 8} m, reusing
the existing disk cache under outputs/phase3/dynamic_mass_sensitivity/cache/.

After the N = 280 bracket sweep, verifies every located interior minimum and its
two immediate neighbors at N = 360 to confirm stability against discretization error.

Outputs under outputs/phase3/dynamic_mass_sensitivity/:
  - mass_minima_refinement.csv          (all N=280 bracket rows)
  - mass_minima_refinement_n360.csv     (N=360 verification rows around minima)
  - mass_minima_refinement_summary.json (located minima, curvature, stability checks)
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
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from experiments.phase3_dynamic_mass_sensitivity import (
    OUT_DIR,
    _solve_one,
)

# Common N = 280 bracket grids per clearance (cruising_start)
REFINED_GRIDS: dict[float, tuple[float, ...]] = {
    0.0: (80.0, 90.0, 100.0, 110.0, 120.0, 140.0),
    2.0: (200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 800.0),
    4.0: (200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0),
    8.0: (400.0, 800.0, 1000.0, 1200.0, 1600.0),
}

REF_CSV = OUT_DIR / "mass_minima_refinement.csv"
REF360_CSV = OUT_DIR / "mass_minima_refinement_n360.csv"
REF_SUMMARY = OUT_DIR / "mass_minima_refinement_summary.json"


def _run_tasks(tasks: list[tuple[float, float, str, int]], workers: int, label: str) -> list[dict[str, Any]]:
    if not tasks:
        return []
    out: list[dict[str, Any]] = []
    print(f"\n[{label}] Running {len(tasks)} cruising_start optimizations with {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_solve_one, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            d, m, sc, n = futs[fut]
            r = fut.result()
            out.append(r)
            t_str = f"{r['dynamic_time_s']:.4f} s ({r['relative_delta_pct']:+.3f}%)" if math.isfinite(r["dynamic_time_s"]) else "FAILED"
            print(
                f"  [{i:2d}/{len(tasks)}] d={d:3.1f}m m={m:6.0f}kg N={n:3d} -> {t_str} | "
                f"opt={r['optimizer_success']} ode={r['continuous_trajectory_feasible']} "
                f"chg={r['mesh_change_pct']:.4f}% err={r['continuous_ode_endpoint_error_m']:.4f}m",
                flush=True,
            )
    return out


def _strip_arrays(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    drop = {"time_s", "x_m", "y_m", "vx_m_s", "vy_m_s", "heading_rad", "current_x_m_s", "current_y_m_s", "relative_speed_m_s"}
    return [{k: v for k, v in r.items() if k not in drop} for r in records]


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted N=280/360 cruising-start minima refinement.")
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes")
    parser.add_argument("--skip-n360", action="store_true", help="Skip N=360 verification around located minima")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Stage 1: Common N = 280 sweep across all four brackets
    tasks_280 = [
        (d, m, "cruising_start", 280)
        for d, masses in REFINED_GRIDS.items()
        for m in masses
    ]
    runs_280 = _run_tasks(tasks_280, args.workers, "COMMON MESH N=280")
    df_280 = pd.DataFrame(_strip_arrays(runs_280)).sort_values(["clearance_m", "effective_mass_kg"]).reset_index(drop=True)
    df_280.to_csv(REF_CSV, index=False)

    # Identify minimum and bracket neighbors per clearance
    summary: dict[str, Any] = {"mesh_common_n": 280, "clearances": {}}
    n360_tasks: list[tuple[float, float, str, int]] = []
    for d in sorted(REFINED_GRIDS.keys()):
        sub = df_280[df_280["clearance_m"] == d].sort_values("effective_mass_kg").reset_index(drop=True)
        idx_min = int(sub["dynamic_time_s"].idxmin())
        row_min = sub.loc[idx_min]
        is_interior = 0 < idx_min < (len(sub) - 1)
        m_min = float(row_min["effective_mass_kg"])
        t_min = float(row_min["dynamic_time_s"])
        d_left = float(sub.loc[idx_min - 1, "dynamic_time_s"] - t_min) if idx_min > 0 else math.nan
        d_right = float(sub.loc[idx_min + 1, "dynamic_time_s"] - t_min) if idx_min < len(sub) - 1 else math.nan
        summary["clearances"][f"d={d:g}m"] = {
            "grid_masses_kg": [float(x) for x in sub["effective_mass_kg"]],
            "min_mass_kg": m_min,
            "min_time_s": t_min,
            "min_relative_delta_pct": float(row_min["relative_delta_pct"]),
            "is_interior_minimum": bool(is_interior),
            "delta_above_min_left_s": d_left,
            "delta_above_min_right_s": d_right,
            "bracket_left_kg": float(sub.loc[idx_min - 1, "effective_mass_kg"]) if idx_min > 0 else None,
            "bracket_right_kg": float(sub.loc[idx_min + 1, "effective_mass_kg"]) if idx_min < len(sub) - 1 else None,
        }
        if is_interior and not args.skip_n360:
            for j in (idx_min - 1, idx_min, idx_min + 1):
                n360_tasks.append((d, float(sub.loc[j, "effective_mass_kg"]), "cruising_start", 360))
        elif (not is_interior) and not args.skip_n360:
            # Verify the boundary point at N=360 as well
            n360_tasks.append((d, m_min, "cruising_start", 360))

    # Stage 2: N = 360 verification around each located minimum
    if n360_tasks:
        runs_360 = _run_tasks(n360_tasks, args.workers, "VERIFICATION MESH N=360")
        df_360 = pd.DataFrame(_strip_arrays(runs_360)).sort_values(["clearance_m", "effective_mass_kg"]).reset_index(drop=True)
        df_360.to_csv(REF360_CSV, index=False)
        for d in sorted(REFINED_GRIDS.keys()):
            sub3 = df_360[df_360["clearance_m"] == d].sort_values("effective_mass_kg").reset_index(drop=True)
            if sub3.empty:
                continue
            key = f"d={d:g}m"
            idx3 = int(sub3["dynamic_time_s"].idxmin())
            r3 = sub3.loc[idx3]
            t280_same = float(df_280[(df_280["clearance_m"] == d) & (df_280["effective_mass_kg"] == r3["effective_mass_kg"])]["dynamic_time_s"].iloc[0])
            summary["clearances"][key]["n360_check"] = {
                "masses_kg": [float(x) for x in sub3["effective_mass_kg"]],
                "times_s": [float(x) for x in sub3["dynamic_time_s"]],
                "min_mass_kg": float(r3["effective_mass_kg"]),
                "min_time_s": float(r3["dynamic_time_s"]),
                "matches_n280_min_mass": bool(float(r3["effective_mass_kg"]) == summary["clearances"][key]["min_mass_kg"]),
                "max_abs_diff_vs_n280_s": float(
                    max(
                        abs(
                            float(row["dynamic_time_s"])
                            - float(df_280[(df_280["clearance_m"] == d) & (df_280["effective_mass_kg"] == row["effective_mass_kg"])]["dynamic_time_s"].iloc[0])
                        )
                        for _, row in sub3.iterrows()
                    )
                ),
                "diff_at_min_vs_n280_s": float(r3["dynamic_time_s"]) - t280_same,
            }

    REF_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {REF_CSV} ({len(df_280)} rows)")
    if n360_tasks:
        print(f"[SAVED] {REF360_CSV} ({len(n360_tasks)} rows)")
    print(f"[SAVED] {REF_SUMMARY}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

