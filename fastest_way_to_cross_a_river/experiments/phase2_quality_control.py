#!/usr/bin/env python3
"""Phase 2 Task 2.4: Three-level ADCP quality control and threshold sensitivity analysis."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from river_crossing.adcp import (  # noqa: E402
    Phase2Config,
    StageAPreparedDataset,
    prepare_stage_a_dataset,
    run_quality_control_suite,
)


def run_phase2_quality_control(
    stage_a: StageAPreparedDataset | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute cell-, ensemble-, and transect-level QC and export QC deliverables."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    out_dir = ROOT_DIR / "outputs" / "phase2" / "qc"
    _, summary_df, rej_df = run_quality_control_suite(sa.registered_transects, sa.config, out_dir=out_dir)

    n_acc = int(summary_df["accepted"].sum())
    print(f"[OK] Quality control accepted {n_acc} / {len(summary_df)} transects -> {out_dir}")
    rejected = summary_df[~summary_df["accepted"]]
    if not rejected.empty:
        print("Rejected transects:")
        print(
            rejected[["transect_id", "session_id", "section_id", "qc_status", "reported_discharge_m3_s"]].to_string(
                index=False
            )
        )
    return summary_df, rej_df


if __name__ == "__main__":
    run_phase2_quality_control()

