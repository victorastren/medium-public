#!/usr/bin/env python3
"""Benchmark and regime study for Model M2 (parabolic longitudinal current)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing import (  # noqa: E402
    DEFAULT_BOAT_SPEED,
    DEFAULT_RIVER_WIDTH,
    ParabolicLongitudinalFlow,
    find_parabolic_critical_beta2,
    solve_optimal_longitudinal,
    solve_straight_trajectory,
    solve_uniform_current,
    solve_zermelo,
)

RESULTS_DIR = ROOT_DIR / "outputs" / "results"


def run_parabolic_benchmarks(
    river_width: float = DEFAULT_RIVER_WIDTH,
    boat_speed: float = DEFAULT_BOAT_SPEED,
) -> pd.DataFrame:
    """Evaluate Section 1.4.5 parabolic-current benchmark table and export sample trajectories."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    beta_2 = find_parabolic_critical_beta2()
    print(
        f"Parabolic critical thresholds: beta_1 = {2.0 / 3.0:.6f}, "
        f"beta_2 = {beta_2:.6f}, beta_3 = 1.000000"
    )

    betas = [0.0, 0.2, 0.5, 2.0 / 3.0, beta_2, 0.8, 1.0, 1.2, 1.5, 2.0]
    rows: list[dict[str, object]] = []
    traj_frames: list[pd.DataFrame] = []

    for beta in betas:
        U = beta * boat_speed
        prof = ParabolicLongitudinalFlow(river_width, U)
        unif = solve_uniform_current(river_width, boat_speed, U)
        straight = solve_straight_trajectory(prof, river_width, boat_speed)
        opt = solve_optimal_longitudinal(prof, river_width, boat_speed, n_samples=501)
        zerm = solve_zermelo(prof, river_width, boat_speed) if beta < beta_2 - 1e-6 else None

        rel_gain = (
            (straight.crossing_time - opt.crossing_time) / straight.crossing_time
            if straight.success
            else math.nan
        )

        rows.append(
            {
                "beta": beta,
                "mean_current_m_s": U,
                "max_current_m_s": prof.max_velocity(),
                "status": opt.status.value,
                "multiplier_q": opt.multiplier,
                "uniform_T_over_T0": unif.normalized_time if unif.success else math.inf,
                "straight_T_over_T0": straight.normalized_time if straight.success else math.inf,
                "optimal_T_over_T0": opt.normalized_time,
                "zermelo_T_over_T0": (
                    zerm.normalized_time if (zerm is not None and zerm.success) else math.nan
                ),
                "crossing_time_opt_s": opt.crossing_time,
                "relative_time_saved_GT": rel_gain,
                "X_min": float(np.min(opt.x)) / river_width,
                "X_max": float(np.max(opt.x)) / river_width,
                "path_length_m": opt.path_length,
                "upstream_bank_tau": float(opt.metadata.get("upstream_bank_tau", 0.0)),
                "optimality_gap": opt.optimality_gap,
                "endpoint_error_m": opt.endpoint_error,
            }
        )

        traj_frames.append(
            pd.DataFrame(
                {
                    "beta": np.full(opt.time.size, round(beta, 6)),
                    "status": opt.status.value,
                    "time_s": opt.time,
                    "tau": opt.time / (river_width / boat_speed),
                    "x_m": opt.x,
                    "y_m": opt.y,
                    "X": opt.x / river_width,
                    "Y": opt.y / river_width,
                    "heading_rad": opt.heading,
                    "heading_deg": np.degrees(opt.heading),
                }
            )
        )

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "parabolic_current_benchmarks.csv"
    df.to_csv(out_csv, index=False)

    traj_csv = RESULTS_DIR / "parabolic_sample_trajectories.csv"
    pd.concat(traj_frames, ignore_index=True).to_csv(traj_csv, index=False)

    print(f"[OK] Saved parabolic benchmarks to {out_csv}")
    print(f"[OK] Saved parabolic sample trajectories to {traj_csv}")
    print(
        df[
            [
                "beta",
                "status",
                "multiplier_q",
                "uniform_T_over_T0",
                "straight_T_over_T0",
                "optimal_T_over_T0",
                "zermelo_T_over_T0",
                "optimality_gap",
            ]
        ].to_string(index=False)
    )
    return df


if __name__ == "__main__":
    run_parabolic_benchmarks()

