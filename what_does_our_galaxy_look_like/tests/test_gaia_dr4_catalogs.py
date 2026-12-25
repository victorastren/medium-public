"""Unit tests for Gaia DR4 catalog loading and DR3->DR4 cross-matching."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from milky_way_spiral_structure.catalogs import load_skowron2025_cepheids
from milky_way_spiral_structure.gaia_dr4_catalogs import (
    crossmatch_skowron_to_dr4,
    load_dr3_neighbourhood,
    load_dr4_vari_cepheid,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "gaia_dr4" / "raw"


@unittest.skipUnless((RAW_DIR / "vari_cepheid_joined.csv").is_file() and (RAW_DIR / "dr3_neighbourhood.csv").is_file(), "DR4 raw cache missing")
class TestGaiaDR4Catalogs(unittest.TestCase):
    def test_source_ids_preserved_as_exact_strings(self) -> None:
        df_dr4 = load_dr4_vari_cepheid(RAW_DIR / "vari_cepheid_joined.csv")
        self.assertEqual(len(df_dr4), 19339)
        self.assertTrue(pd.api.types.is_string_dtype(df_dr4["dr4_source_id"]) or df_dr4["dr4_source_id"].dtype == object)
        # Ensure zero float scientific notation corruption
        self.assertFalse(df_dr4["dr4_source_id"].str.contains(r"\.|e\+", case=False).any())
        # Verify all 5 Table D.2 benchmark stars exist
        refs = {
            "429385923752386944", "429945884408637696", "432188922485600384",
            "430052537038350976", "432163221401882240",
        }
        self.assertTrue(refs.issubset(set(df_dr4["dr4_source_id"])))

    def test_crossmatch_reconciles_all_3424_skowron_rows(self) -> None:
        df_s25 = load_skowron2025_cepheids()
        df_s25["GaiaDR3"] = df_s25["GaiaDR3"].astype(str).str.strip()
        df_nb = load_dr3_neighbourhood(RAW_DIR / "dr3_neighbourhood.csv")
        df_dr4 = load_dr4_vari_cepheid(RAW_DIR / "vari_cepheid_joined.csv")
        _, df_val = crossmatch_skowron_to_dr4(df_s25, df_nb, df_dr4)
        self.assertEqual(len(df_val), 3424)
        valid_statuses = {
            "unique_probable_match", "unique_validated_match", "ambiguous_match",
            "no_dr4_counterpart", "dr4_counterpart_not_in_cepheid_table", "classification_disagreement",
        }
        self.assertTrue(set(df_val["match_status"]).issubset(valid_statuses))


if __name__ == "__main__":
    unittest.main()

