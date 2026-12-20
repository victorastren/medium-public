#!/usr/bin/env python3
"""Phase 2 Task 2.1: Inventory and hierarchical summary of all 250 Pyrimont MATLAB exports."""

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
    build_inventory_tables,
    export_inventory,
    prepare_stage_a_dataset,
    verify_expected_inventory,
)


def run_phase2_inventory(stage_a: StageAPreparedDataset | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract metadata for all 250 transects, verify expected archive counts, and save CSV tables."""
    sa = prepare_stage_a_dataset(Phase2Config.from_toml()) if stage_a is None else stage_a
    inv_df, sum_df = build_inventory_tables(sa.transects, sa.config, qc_status_map=sa.qc_status_map)
    verify_expected_inventory(inv_df)

    out_dir = ROOT_DIR / "outputs" / "phase2" / "inventory"
    inv_path, sum_path = export_inventory(inv_df, sum_df, out_dir)
    print(f"[OK] Verified all {len(inv_df)} Pyrimont MATLAB transects -> {inv_path}")
    print(f"[OK] Saved hierarchical session/section/team/instrument summary -> {sum_path}")
    print(sum_df.to_string(index=False))
    return inv_df, sum_df


if __name__ == "__main__":
    run_phase2_inventory()

