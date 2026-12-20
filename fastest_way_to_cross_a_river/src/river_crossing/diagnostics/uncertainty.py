"""Statistical summary helpers for conditional bootstrap crossing-time distributions (Section 9.4-9.8)."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from numpy.typing import NDArray


def summarize_conditional_crossing_times(
    times_s: NDArray[np.float64],
    statuses: list[str],
) -> dict[str, Any]:
    """Summarize bootstrap crossing times explicitly conditioned on destination reachability (Section 9.5).

    Never conflates conditional finite-time statistics with unconditional expectations when
    some replicates are unreachable.
    """
    n_tot = len(statuses)
    n_unreachable = sum(1 for s in statuses if s == "unreachable")
    n_unsupported = sum(1 for s in statuses if s == "unsupported")
    n_failed = sum(1 for s in statuses if s in ("numerical_failure", "invalid_replicate"))

    arr = np.asarray(times_s, dtype=np.float64)
    finite_mask = np.isfinite(arr) & np.array(
        [s not in ("unreachable", "unsupported", "numerical_failure", "invalid_replicate") for s in statuses],
        dtype=bool,
    )
    valid_vals = arr[finite_mask]
    n_feasible = int(valid_vals.size)
    n_valid_eval = n_feasible + n_unreachable

    reach_frac = (n_feasible / n_valid_eval) if n_valid_eval > 0 else math.nan
    unreach_frac = (n_unreachable / n_valid_eval) if n_valid_eval > 0 else math.nan

    if n_feasible == 0:
        return {
            "n_total_replicates": n_tot,
            "n_valid_evaluated": n_valid_eval,
            "n_feasible": 0,
            "n_unreachable": n_unreachable,
            "n_unsupported": n_unsupported,
            "n_numerical_or_invalid": n_failed,
            "feasible_fraction": reach_frac,
            "unreachable_fraction": unreach_frac,
            "is_conditional_on_reachability": True,
            "unconditional_mean_finite": False,
            "conditional_median_s": math.nan,
            "conditional_mean_s": math.nan,
            "conditional_std_s": math.nan,
            "conditional_q025_s": math.nan,
            "conditional_q25_s": math.nan,
            "conditional_q75_s": math.nan,
            "conditional_iqr_s": math.nan,
            "conditional_q95_s": math.nan,
            "conditional_q975_s": math.nan,
            "conditional_q99_s": math.nan,
        }

    qs = np.percentile(valid_vals, [2.5, 25.0, 50.0, 75.0, 95.0, 97.5, 99.0])
    c_mean = float(np.mean(valid_vals))
    c_std = float(np.std(valid_vals, ddof=1)) if n_feasible >= 2 else 0.0

    return {
        "n_total_replicates": n_tot,
        "n_valid_evaluated": n_valid_eval,
        "n_feasible": n_feasible,
        "n_unreachable": n_unreachable,
        "n_unsupported": n_unsupported,
        "n_numerical_or_invalid": n_failed,
        "feasible_fraction": reach_frac,
        "unreachable_fraction": unreach_frac,
        "is_conditional_on_reachability": bool(n_unreachable > 0),
        "unconditional_mean_finite": bool(n_unreachable == 0 and n_unsupported == 0 and n_failed == 0),
        "conditional_median_s": float(qs[2]),
        "conditional_mean_s": c_mean,
        "conditional_std_s": c_std,
        "conditional_q025_s": float(qs[0]),
        "conditional_q25_s": float(qs[1]),
        "conditional_q75_s": float(qs[3]),
        "conditional_iqr_s": float(qs[3] - qs[1]),
        "conditional_q95_s": float(qs[4]),
        "conditional_q975_s": float(qs[5]),
        "conditional_q99_s": float(qs[6]),
    }

