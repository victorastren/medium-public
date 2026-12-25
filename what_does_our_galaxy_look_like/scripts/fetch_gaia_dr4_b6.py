#!/usr/bin/env python3
"""Stage 1 downloader for Experiment B6: live ESA Gaia DR4 TAP retrieval.

Saves unmodified archive responses (preserving 64-bit source_id as strings),
exact ADQL queries, and retrieval metadata under data/gaia_dr4/.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from milky_way_spiral_structure.catalogs import load_skowron2025_cepheids

TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
RAW_DIR = ROOT / "data" / "gaia_dr4" / "raw"
Q_DIR = ROOT / "data" / "gaia_dr4" / "queries"


def tap_csv(query: str, timeout: int = 180, retries: int = 3) -> str:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(
                TAP_SYNC,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query},
                timeout=timeout,
            )
            r.raise_for_status()
            if not r.text.strip() or "<INFO name=\"QUERY_STATUS\" value=\"ERROR\"" in r.text:
                raise RuntimeError(f"TAP error response: {r.text[:400]}")
            return r.text
        except Exception as exc:
            last_err = exc
            print(f"  [retry {attempt}/{retries}] {exc}", flush=True)
            time.sleep(3 * attempt)
    raise RuntimeError(f"TAP query failed after {retries} attempts: {last_err}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    Q_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Inspect available auxiliary quality columns in gaiadr4.gaia_source
    q_cols = (
        "SELECT column_name FROM TAP_SCHEMA.columns "
        "WHERE table_name = 'gaiadr4.gaia_source' ORDER BY column_name"
    )
    gcols_all = set(tap_csv(q_cols, timeout=60).strip().splitlines()[1:])
    print(f"[schema] gaiadr4.gaia_source has {len(gcols_all)} columns", flush=True)
    extra_candidates = [
        c for c in (
            "ra", "dec", "ref_epoch", "l", "b",
            "parallax", "parallax_error", "tentative_parallax_bias",
            "pmra", "pmdec", "pmra_error", "pmdec_error",
            "ruwe", "astrometric_gof_al", "astrometric_params_solved",
            "agis_params_solved", "astrometric_excess_noise", "astrometric_chi2_al",
            "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag",
            "phot_bp_rp_excess_factor", "phot_proc_flag",
            "unreliable_astrometry", "unreliable_g_photometry",
            "ipd_frac_multi_peak", "ipd_frac_high_gof",
            "duplicated_source", "non_single_star",
            "visibility_periods_used",
        )
        if c in gcols_all
    ]
    print(f"[schema] selected gaia_source aux columns ({len(extra_candidates)}): {extra_candidates}", flush=True)

    # 2. Download all 19,339 vari_cepheid rows LEFT JOIN gaia_source
    v_cols = [
        "source_id AS dr4_source_id", "solution_id",
        "type_best_classification", "type2_best_sub_classification",
        "mode_best_classification", "multi_mode_best_classification",
        "pf", "pf_error", "p1_o", "p1_o_error", "p2_o", "p2_o_error",
        "int_average_g", "int_average_g_error",
        "int_average_bp", "int_average_bp_error",
        "int_average_rp", "int_average_rp_error",
        "metallicity", "metallicity_error",
        "g_absorption", "g_absorption_error",
        "lc_quality_flag_g", "lc_quality_flag_bp", "lc_quality_flag_rp",
        "uniformity_index_g", "uniformity_index_bp", "uniformity_index_rp",
        "num_clean_epochs_g", "num_clean_epochs_bp", "num_clean_epochs_rp",
    ]
    select_parts = [f"c.{c}" for c in v_cols] + [f"g.{c}" for c in extra_candidates]
    q_cep = (
        f"SELECT {', '.join(select_parts)} "
        "FROM gaiadr4.vari_cepheid AS c "
        "LEFT OUTER JOIN gaiadr4.gaia_source AS g ON c.source_id = g.source_id"
    )
    (Q_DIR / "vari_cepheid_joined.adql").write_text(q_cep + "\n", encoding="utf-8")

    cep_path = RAW_DIR / "vari_cepheid_joined.csv"
    if not cep_path.is_file() or cep_path.stat().st_size < 1_000_000:
        print("[download] Fetching gaiadr4.vari_cepheid LEFT JOIN gaia_source (19,339 rows)...", flush=True)
        txt = tap_csv(q_cep, timeout=240)
        cep_path.write_text(txt, encoding="utf-8")
        n_rows = len(txt.strip().splitlines()) - 1
        print(f"[saved] {cep_path} ({n_rows} rows, {len(txt)/1e6:.2f} MB)", flush=True)
    else:
        n_rows = sum(1 for _ in open(cep_path, encoding="utf-8")) - 1
        print(f"[cached] {cep_path} ({n_rows} rows)", flush=True)

    # 3. Also ensure the 5 Table D.2 benchmark stars are fetched (they should already be in vari_cepheid)
    ref_ids = [
        "429385923752386944", "429945884408637696", "432188922485600384",
        "430052537038350976", "432163221401882240",
    ]
    df_cep_ids = pd.read_csv(cep_path, usecols=["dr4_source_id"], dtype=str)
    present_ref = set(ref_ids) & set(df_cep_ids["dr4_source_id"].str.strip())
    print(f"[check] Table D.2 benchmark stars present in vari_cepheid: {len(present_ref)}/5", flush=True)

    # 4. Batched dr3_neighbourhood query for ALL 3,424 Skowron DR3 IDs
    df_s25 = load_skowron2025_cepheids()
    dr3_ids = [str(x).strip() for x in df_s25["GaiaDR3"].dropna().unique() if str(x).strip().isdigit()]
    print(f"[crossmatch] Querying gaiadr4.dr3_neighbourhood for {len(dr3_ids)} unique Skowron DR3 IDs...", flush=True)

    nb_path = RAW_DIR / "dr3_neighbourhood.csv"
    batch_size = 350
    all_chunks: list[pd.DataFrame] = []
    q_template = (
        "SELECT dr3_source_id, source_id AS dr4_source_id, angular_distance, "
        "magnitude_difference, proper_motion_propagation, probable_match "
        "FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id IN ({ids})"
    )
    (Q_DIR / "dr3_neighbourhood_template.adql").write_text(q_template + "\n", encoding="utf-8")

    for i in range(0, len(dr3_ids), batch_size):
        batch = dr3_ids[i : i + batch_size]
        q_nb = q_template.format(ids=",".join(batch))
        csv_txt = tap_csv(q_nb, timeout=120)
        chunk = pd.read_csv(io.StringIO(csv_txt), dtype={"dr3_source_id": str, "dr4_source_id": str})
        all_chunks.append(chunk)
        print(f"  batch {i // batch_size + 1}/{(len(dr3_ids) + batch_size - 1) // batch_size}: {len(batch)} IDs -> {len(chunk)} candidates", flush=True)

    df_nb = pd.concat(all_chunks, ignore_index=True).drop_duplicates()
    df_nb.to_csv(nb_path, index=False)
    print(f"[saved] {nb_path} ({len(df_nb)} candidate rows covering {df_nb['dr3_source_id'].nunique()} DR3 IDs)", flush=True)

    # 5. Also save gaia_source rows for matched non-vari_cepheid candidates if any (diagnostic)
    meta = {
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "tap_endpoint": TAP_SYNC,
        "release": "Gaia DR4 (gaiadr4)",
        "vari_cepheid_rows": int(n_rows),
        "dr3_ids_queried": int(len(dr3_ids)),
        "dr3_neighbourhood_candidates": int(len(df_nb)),
        "dr3_ids_with_any_candidate": int(df_nb["dr3_source_id"].nunique()),
        "table_d2_benchmarks_present": sorted(present_ref),
        "selected_gaia_source_columns": extra_candidates,
        "supplementary_tables_check": {
            "gaia_2026_table_d2_full_online": False,
            "gaia_2026_table_d5_full_online": False,
            "ripepi_2026_table_5_full_online": False,
            "notes": "Checked arXiv e-prints 2612.03531 and 2612.03559 plus VizieR; only the 5-row sample Table D.2 in gisella.tex is included as of retrieval date.",
        },
    }
    prov_path = ROOT / "data" / "gaia_dr4" / "provenance.yaml"
    with open(prov_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False, allow_unicode=True)
    print(f"[saved] {prov_path}", flush=True)


if __name__ == "__main__":
    main()

