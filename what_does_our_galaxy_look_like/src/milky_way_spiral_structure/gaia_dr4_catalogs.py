"""Gaia DR4 cached catalog loading and DR3->DR4 neighbourhood cross-matching (B6).

Strictly preserves 64-bit Gaia source IDs as strings and never selects ambiguous
counterparts based on distance agreement with Skowron et al. (2025).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cepheid_pwz_distances import select_fundamental_period_row


def load_dr4_vari_cepheid(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"dr4_source_id": str, "solution_id": str})
    df["dr4_source_id"] = df["dr4_source_id"].astype(str).str.strip()
    return df


def load_dr3_neighbourhood(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"dr3_source_id": str, "dr4_source_id": str})
    df["dr3_source_id"] = df["dr3_source_id"].astype(str).str.strip()
    df["dr4_source_id"] = df["dr4_source_id"].astype(str).str.strip()
    for col in ("angular_distance", "magnitude_difference"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Robust boolean parsing for TAP CSV strings
    for col in ("probable_match", "proper_motion_propagation"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower().isin({"true", "t", "1"})
    return df


def _is_classical_cepheid_dr4(row: pd.Series) -> bool:
    t = str(row.get("type_best_classification", "")).strip().upper()
    return t in {"DCEP", "DCEP_F", "DCEP_1O", "DCEP_MULTI"}


def crossmatch_skowron_to_dr4(
    df_s25: pd.DataFrame,
    df_nb: pd.DataFrame,
    df_dr4: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-match Skowron DR3 IDs to Gaia DR4 vari_cepheid via dr3_neighbourhood.

    Status categories:
      - unique_probable_match
      - unique_validated_match
      - ambiguous_match
      - no_dr4_counterpart
      - dr4_counterpart_not_in_cepheid_table
      - classification_disagreement
    """
    dr4_idx = df_dr4.set_index("dr4_source_id", drop=False)
    dr4_id_set = set(dr4_idx.index)
    nb_grouped = {k: g for k, g in df_nb.groupby("dr3_source_id")}

    cand_rows: list[dict] = []
    val_rows: list[dict] = []

    for _, srow in df_s25.iterrows():
        dr3_id = str(srow["GaiaDR3"]).strip()
        s25_period = pd.to_numeric(srow.get("Period"), errors="coerce")
        cand_df = nb_grouped.get(dr3_id)

        if cand_df is None or cand_df.empty:
            val_rows.append({
                "ID": srow["ID"],
                "dr3_source_id": dr3_id,
                "dr4_source_id": "",
                "match_status": "no_dr4_counterpart",
                "n_candidates": 0,
                "n_in_cepheid_table": 0,
                "angular_distance_mas": np.nan,
                "magnitude_difference": np.nan,
                "probable_match": False,
                "dr4_type": "",
                "dr4_mode": "",
                "period_rel_diff": np.nan,
            })
            continue

        # Record all candidates before selection
        cep_cands = []
        for _, crow in cand_df.iterrows():
            d4 = str(crow["dr4_source_id"]).strip()
            in_cep = d4 in dr4_id_set
            d4_type = str(dr4_idx.loc[d4, "type_best_classification"]) if in_cep else ""
            if in_cep:
                cep_cands.append(crow)
            cand_rows.append({
                "ID": srow["ID"],
                "dr3_source_id": dr3_id,
                "dr4_source_id": d4,
                "angular_distance_mas": float(crow["angular_distance"]) if pd.notna(crow["angular_distance"]) else np.nan,
                "magnitude_difference": float(crow["magnitude_difference"]) if pd.notna(crow["magnitude_difference"]) else np.nan,
                "proper_motion_propagation": bool(crow.get("proper_motion_propagation", False)),
                "probable_match": bool(crow.get("probable_match", False)),
                "in_vari_cepheid": in_cep,
                "dr4_type": d4_type,
            })

        if len(cep_cands) == 0:
            best = cand_df.sort_values("angular_distance").iloc[0]
            val_rows.append({
                "ID": srow["ID"],
                "dr3_source_id": dr3_id,
                "dr4_source_id": str(best["dr4_source_id"]),
                "match_status": "dr4_counterpart_not_in_cepheid_table",
                "n_candidates": int(len(cand_df)),
                "n_in_cepheid_table": 0,
                "angular_distance_mas": float(best["angular_distance"]),
                "magnitude_difference": float(best["magnitude_difference"]),
                "probable_match": bool(best.get("probable_match", False)),
                "dr4_type": "",
                "dr4_mode": "",
                "period_rel_diff": np.nan,
            })
            continue

        # Select among vari_cepheid counterparts WITHOUT looking at derived distance!
        chosen = None
        status = ""
        if len(cep_cands) == 1:
            chosen = cep_cands[0]
            d4 = str(chosen["dr4_source_id"])
            dr4_r = dr4_idx.loc[d4]
            if not _is_classical_cepheid_dr4(dr4_r):
                status = "classification_disagreement"
            elif bool(chosen.get("probable_match", False)):
                status = "unique_probable_match"
            else:
                status = "unique_validated_match"
        else:
            # Resolve multi-candidate only if EXACTLY ONE is probable_match + DCEP
            prob_cands = [c for c in cep_cands if bool(c.get("probable_match", False)) and _is_classical_cepheid_dr4(dr4_idx.loc[str(c["dr4_source_id"])])]
            if len(prob_cands) == 1:
                chosen = prob_cands[0]
                status = "unique_probable_match"
            else:
                # Try strict period + separation agreement (never distance!)
                scored = []
                for c in cep_cands:
                    d4 = str(c["dr4_source_id"])
                    dr4_r = dr4_idx.loc[d4]
                    pf, _, _ = select_fundamental_period_row(dr4_r)
                    pdif = abs(pf - s25_period) / s25_period if (np.isfinite(pf) and np.isfinite(s25_period) and s25_period > 0) else np.inf
                    scored.append((c, float(c["angular_distance"]), pdif, _is_classical_cepheid_dr4(dr4_r)))
                good = [t for t in scored if t[3] and t[2] < 0.02 and t[1] < 200.0]
                if len(good) == 1:
                    chosen = good[0][0]
                    status = "unique_validated_match"
                else:
                    best = min(scored, key=lambda t: t[1])[0]
                    chosen = best
                    status = "ambiguous_match"

        d4 = str(chosen["dr4_source_id"])
        dr4_r = dr4_idx.loc[d4]
        pf, _, _ = select_fundamental_period_row(dr4_r)
        pdif = abs(pf - s25_period) / s25_period if (np.isfinite(pf) and np.isfinite(s25_period) and s25_period > 0) else np.nan
        val_rows.append({
            "ID": srow["ID"],
            "dr3_source_id": dr3_id,
            "dr4_source_id": d4,
            "match_status": status,
            "n_candidates": int(len(cand_df)),
            "n_in_cepheid_table": int(len(cep_cands)),
            "angular_distance_mas": float(chosen["angular_distance"]) if pd.notna(chosen["angular_distance"]) else np.nan,
            "magnitude_difference": float(chosen["magnitude_difference"]) if pd.notna(chosen["magnitude_difference"]) else np.nan,
            "probable_match": bool(chosen.get("probable_match", False)),
            "dr4_type": str(dr4_r.get("type_best_classification", "")),
            "dr4_mode": str(dr4_r.get("mode_best_classification", "")),
            "period_rel_diff": float(pdif) if np.isfinite(pdif) else np.nan,
        })

    return pd.DataFrame(cand_rows), pd.DataFrame(val_rows)

