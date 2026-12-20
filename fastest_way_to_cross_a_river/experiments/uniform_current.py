#!/usr/bin/env python3
"""Benchmark study for Model M1 (uniform longitudinal current) across exact, longitudinal, and Zermelo solvers."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing import (  # noqa: E402
    DEFAULT_BOAT_SPEED,
    DEFAULT_RIVER_WIDTH,
    UniformLongitudinalFlow,
    solve_optimal_longitudinal,
    solve_uniform_current,
    solve_zermelo,
)

RESULTS_DIR = ROOT_DIR / "outputs" / "results"


def run_uniform_benchmarks(
    river_width: float = DEFAULT_RIVER_WIDTH,
    boat_speed: float = DEFAULT_BOAT_SPEED,
) -> pd.DataFrame:
    """Evaluate Section 1.2 uniform-current reference cases and cross-solver consistency."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    current_speeds = [0.00, 0.30, 0.75, 1.20, 1.35, 1.485, 1.50, 1.80]
    rows: list[dict[str, object]] = []

    for U in current_speeds:
        beta = U / boat_speed
        exact = solve_uniform_current(river_width, boat_speed, U)
        prof = UniformLongitudinalFlow(river_width, U)
        long_res = solve_optimal_longitudinal(prof, river_width, boat_speed)
        zerm_res = solve_zermelo(prof, river_width, boat_speed) if beta < 1.0 else None

        rows.append(
            {
                "river_width_m": river_width,
                "boat_speed_m_s": boat_speed,
                "current_speed_m_s": U,
                "beta": beta,
                "reachable": exact.success,
                "status": exact.status.value,
                "optimal_heading_deg": (
                    math.degrees(float(exact.heading[0])) if exact.success else math.nan
                ),
                "crossing_time_exact_s": exact.crossing_time,
                "normalized_time_exact": exact.normalized_time,
                "crossing_time_longitudinal_s": long_res.crossing_time,
                "crossing_time_zermelo_s": (
                    zerm_res.crossing_time if (zerm_res is not None and zerm_res.success) else math.nan
                ),
                "longitudinal_abs_err_s": (
                    abs(long_res.crossing_time - exact.crossing_time)
                    if exact.success
                    else math.nan
                ),
                "zermelo_abs_err_s": (
                    abs(zerm_res.crossing_time - exact.crossing_time)
                    if (exact.success and zerm_res is not None and zerm_res.success)
                    else math.nan
                ),
            }
        )

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "uniform_current_benchmarks.csv"
    df.to_csv(out_csv, index=False)
    print(f"[OK] Saved uniform-current benchmarks to {out_csv}")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run_uniform_benchmarks()

