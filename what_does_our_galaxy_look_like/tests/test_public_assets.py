#!/usr/bin/env python3
"""Unit and integrity tests for the public companion release of:
"What Does Our Galaxy Really Look Like?"
"""

from __future__ import annotations

import ast
import re
import unicodedata
import unittest
from pathlib import Path
from PIL import Image

TEST_DIR = Path(__file__).resolve().parent
BASE_DIR = TEST_DIR.parent
IMAGES_DIR = BASE_DIR / "images"
README_PATH = BASE_DIR / "README.md"

EXPECTED_PUBLICATION_FIGURES = [
    "fig01_milky_way_structure.png",
    "fig02_stellar_distance_methods.png",
    "fig03_ab_spatial_coverage.png",
    "fig03_cd_catalog_comparison.png",
    "fig04_ab_spiral_arm_networks.png",
    "fig04_cd_spiral_arm_comparison.png",
    "fig04_ef_gas_spiral_arm_models.png",
    "fig04_gh_multi_tracer_spiral_arm_models.png",
    "fig05_ab_outer_disk_geometry.png",
    "fig05_cd_model_distance_comparison.png",
    "fig06_a_far_side_maser_geometry.png",
    "fig07_spiral_structure_summary.png",
    "fig08_annotated_milky_way.png",
]

EXPECTED_SUPPLEMENTARY_FIGURES = [
    "fig06_b_junction_coverage.png",
    "fig06_far_side_maser_constraints.png",
]


class TestPublicAssets(unittest.TestCase):
    """Validate public figures, scripts, curated data, and README invariants."""

    def test_all_scientific_figures_present_and_high_res(self) -> None:
        for fname in EXPECTED_PUBLICATION_FIGURES + EXPECTED_SUPPLEMENTARY_FIGURES:
            fpath = IMAGES_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing scientific figure: {fpath}")
            self.assertGreater(fpath.stat().st_size, 50_000, f"Figure suspiciously small: {fpath}")
            with Image.open(fpath) as img:
                self.assertEqual(img.format, "PNG")
                self.assertGreaterEqual(img.width, 2400, f"Figure narrower than 2400 px: {fname} ({img.width})")
                self.assertGreater(img.height, 0)

    def test_figure_generation_scripts_parse_cleanly(self) -> None:
        scripts = sorted(BASE_DIR.glob("generate_fig*.py"))
        self.assertEqual(len(scripts), 8, f"Expected 8 generate_fig*.py scripts, found {len(scripts)}.")
        for script in scripts:
            src = script.read_text(encoding="utf-8")
            ast.parse(src, filename=str(script))

    def test_curated_data_and_experiment_outputs_exist(self) -> None:
        required_paths = [
            "data/catalogs/skowron2025_cepheids.tsv",
            "data/catalogs/xu2023_masers.tsv",
            "data/gaia_dr4/crossmatch_validated.csv",
            "data/gaia_dr4/raw/vari_cepheid_joined.csv",
            "data/experiment_b9/raw/gaia_fig22/page20_img-000.png",
            "outputs/experiment_a/summary.md",
            "outputs/experiment_a7/summary.md",
            "outputs/experiment_b/summary.md",
            "outputs/experiment_b5/summary.md",
            "outputs/experiment_b6/summary.md",
            "outputs/experiment_b7/summary.md",
            "outputs/experiment_b8/summary.md",
            "outputs/experiment_b9/summary.md",
        ]
        for rel in required_paths:
            full = BASE_DIR / rel
            self.assertTrue(full.exists(), f"Missing required file for reproducibility: {rel}")
            self.assertGreater(full.stat().st_size, 100, f"Required file unexpectedly small: {rel}")

    def test_readme_sections_links_and_bibliography(self) -> None:
        self.assertTrue(README_PATH.exists(), "Local README.md is missing.")
        text = README_PATH.read_text(encoding="utf-8")

        for section in (
            "## Article Overview",
            "## Data and Provenance",
            "## Experiments and Scientific Results",
            "## Sensitivity Analysis",
            "## Reproducibility",
            "## References\n",
            "## Extended Bibliography",
            "## Further Reading\n",
            "## Data Sources\n",
            "## License\n",
        ):
            self.assertIn(section, text, f"README missing required section: {section.strip()}")

        # Compute valid GitHub-style heading anchors from README
        anchors = set()
        for h in re.findall(r"^#{1,6}\s+(.+?)\s*$", text, flags=re.M):
            slug = h.lower()
            slug = re.sub(r"[^\w\s-]", "", slug)
            slug = re.sub(r"\s+", "-", slug.strip())
            anchors.add(slug)

        # Verify all relative markdown links and internal #anchors resolve cleanly
        for _label, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://")):
                continue
            if target.startswith("#"):
                self.assertIn(target[1:], anchors, f"Broken internal anchor in README.md: {target}")
                continue
            resolved = (BASE_DIR / target).resolve()
            self.assertTrue(resolved.exists(), f"Broken relative link in README.md: {target} -> {resolved}")

        def _norm_key(head: str) -> str:
            lead = re.split(r"[,(]", head, maxsplit=1)[0].strip()
            decomposed = unicodedata.normalize("NFKD", lead)
            return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()

        # Verify 25 alphabetically sorted References
        refs_text = text.split("## References\n", 1)[1].split("## Extended Bibliography", 1)[0]
        refs = [(int(n), h) for n, h in re.findall(r"^(\d+)\.\s+\*\*(.*?)\*\*", refs_text, flags=re.M)]
        self.assertEqual(len(refs), 26, f"Expected 26 References entries, found {len(refs)}.")
        self.assertEqual([n for n, _ in refs], list(range(1, 27)), "References must be numbered 1..26.")
        keys = [_norm_key(h) for _, h in refs]
        self.assertEqual(keys, sorted(keys), "References in README.md are not sorted alphabetically.")

        # Verify 8 alphabetically sorted Extended Bibliography entries
        ext_text = text.split("## Extended Bibliography\n", 1)[1].split("## Further Reading", 1)[0]
        ext = [(int(n), h) for n, h in re.findall(r"^(\d+)\.\s+\*\*(.*?)\*\*", ext_text, flags=re.M)]
        self.assertEqual(len(ext), 7, f"Expected 7 Extended Bibliography entries, found {len(ext)}.")
        self.assertEqual([n for n, _ in ext], list(range(1, 8)), "Extended Bibliography must be numbered 1..7.")
        ext_keys = [_norm_key(h) for _, h in ext]
        self.assertEqual(ext_keys, sorted(ext_keys), "Extended Bibliography entries are not sorted alphabetically.")

        # Verify Further Reading (1) and Data Sources (7)
        fr_text = text.split("## Further Reading\n", 1)[1].split("## Data Sources", 1)[0]
        fr = [(int(n), h) for n, h in re.findall(r"^(\d+)\.\s+\*\*(.*?)\*\*", fr_text, flags=re.M)]
        self.assertEqual(len(fr), 1, f"Expected 1 Further Reading entry, found {len(fr)}.")

        ds_text = text.split("## Data Sources\n", 1)[1]
        ds = [(int(n), h) for n, h in re.findall(r"^(\d+)\.\s+\*\*(.*?)\*\*", ds_text, flags=re.M)]
        self.assertEqual(len(ds), 7, f"Expected 7 Data Sources entries, found {len(ds)}.")
        self.assertEqual([n for n, _ in ds], list(range(1, 8)), "Data Sources must be numbered 1..7.")


if __name__ == "__main__":
    unittest.main()

