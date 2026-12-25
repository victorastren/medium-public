#!/usr/bin/env python3
"""Retrieve and audit primary literature sources and pre-run checksums for Experiment B7.

Reproducible provenance script:
  - Computes SHA-256 checksums for all pre-existing inputs, code, tests, outputs, and article files.
  - Verifies local cached primary literature PDFs/TeX/HTML and pinned SpiralMap commit.
  - Rechecks live availability of Gaia DR4 supplementary tables (Clementini Table D.2 / Ripepi Table 5)
    at CDS and Harvard VizieR mirror.
  - Writes data/experiment_b7/provenance/{retrieval_manifest.json,model_sources.yaml}.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
B7_DATA = ROOT / "data" / "experiment_b7"
B7_RAW = B7_DATA / "raw"
B7_PROV = B7_DATA / "provenance"

SPIRALMAP_REPO = "https://github.com/Abhaypru/SpiralMap"
SPIRALMAP_COMMIT = "3f0c3aa05bb9023cbeca1fb56f42a8a857bf4e66"
SPIRALMAP_COMMIT_DATE = "2026-05-28T06:39:46Z"

EXISTING_TRACKED_ROOTS = [
    "article.md",
    "compile_medium_680px.py",
    "medium_680px.css",
    "raw_drafts",
    "images",
    "src",
    "scripts",
    "tests",
    "data/catalogs",
    "data/models",
    "data/global_networks",
    "data/far_side_masers",
    "data/gaia_dr4",
    "outputs/experiment_a",
    "outputs/experiment_a7",
    "outputs/experiment_b",
    "outputs/experiment_b5",
    "outputs/experiment_b6",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_existing_checksums(root: Path = ROOT, exclude_b7: bool = True) -> dict[str, str]:
    """Compute SHA-256 checksums of pre-existing workspace files (excluding B7 additions)."""
    checksums: dict[str, str] = {}
    b7_tokens = (
        "experiment_b7",
        "extended_spiral_models",
        "spiral_model_validation",
        "spiral_model_domains",
        "extended_model_comparison",
        "extended_model_plotting",
    )
    for item in EXISTING_TRACKED_ROOTS:
        p = root / item
        if p.is_file():
            checksums[str(p.relative_to(root))] = sha256_file(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if not f.is_file():
                    continue
                if "__pycache__" in f.parts or f.name.endswith(".pyc"):
                    continue
                rel = str(f.relative_to(root))
                if exclude_b7 and any(tok in rel for tok in b7_tokens):
                    continue
                checksums[rel] = sha256_file(f)
    return checksums


def check_gaia_dr4_supplementary_availability() -> dict[str, Any]:
    """Recheck CDS and Harvard VizieR mirror for Clementini (2026) Table D.2 / Ripepi (2026) Table 5."""
    status: dict[str, Any] = {
        "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cds_strasbourg_status": "unknown",
        "vizier_harvard_2612_03531": "not_checked",
        "vizier_harvard_2612_03559": "not_checked",
        "official_table_d2_available": False,
        "official_ripepi_table5_available": False,
    }
    try:
        req = urllib.request.Request("https://cdsarc.cds.unistra.fr/ftp/J/A+A/", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = resp.read(4096).decode("utf-8", errors="ignore")
            status["cds_strasbourg_status"] = "unavailable_maintenance" if "Page unavailable" in body else f"http_{resp.status}"
    except Exception as exc:
        status["cds_strasbourg_status"] = f"error:{type(exc).__name__}"

    for key, aid in [("vizier_harvard_2612_03531", "2612.03531"), ("vizier_harvard_2612_03559", "2612.03559")]:
        try:
            url = f"https://vizier.cfa.harvard.edu/viz-bin/asu-txt?-meta&-words={aid}"
            with urllib.request.urlopen(url, timeout=8) as resp:
                body = resp.read(8192).decode("utf-8", errors="ignore")
                if "Table or Catalog not found" in body:
                    status[key] = "not_found"
                else:
                    status[key] = "found_check_manually"
        except Exception as exc:
            status[key] = f"error:{type(exc).__name__}"
    return status


def build_model_sources_yaml() -> dict[str, Any]:
    return {
        "experiment": "B7_extended_spiral_arm_model_comparison",
        "comparison_groups": {
            "gaia_comparison_group": ["L06", "HH14_HII", "HH14_MULTI", "S24", "D25"],
            "extended_comparison_group": ["L06", "HH14_HII", "HH14_MULTI", "R19", "X23", "S24", "D25"],
            "secondary_diagnostic_outside_primary": ["LIN26_NEW"],
        },
        "models": {
            "L06": {
                "publication": "Levine, Blitz & Heiles (2006), Science 312, 1773",
                "doi": "10.1126/science.1128455",
                "arxiv": "astro-ph/0605728",
                "tracers": "Atomic hydrogen (21-cm H I LAB survey)",
                "geometry": "logarithmic",
                "native_r_sun_kpc": 8.5,
                "native_rotation_model": "Flat circular V_c=220 km/s + m=1 epicyclic streamline correction",
                "primary_numerical_source": "Table 1",
                "visual_validation_source": "Figure 4A",
                "radial_domain_kpc": [8.6, 25.0],
                "excluded_regions": "Within +/-15 deg of Sun-GC line (|l|<=15 deg and |l-180|<=15 deg); inner disk R<8.6 kpc",
            },
            "HH14_HII": {
                "publication": "Hou & Han (2014), A&A 569, A125",
                "doi": "10.1051/0004-6361/201424039",
                "arxiv": "1407.7331",
                "tracers": "H II regions only",
                "geometry": "polynomial_logarithmic_plus_log_local",
                "native_r_sun_kpc": 8.3,
                "native_rotation_model": "Flat rotation curve R_0=8.3 kpc, Theta_0=239 km/s (Brunthaler et al. 2011); sensitivity R_0=8.5 kpc, Theta_0=220 km/s",
                "primary_numerical_source": "Table 4",
                "visual_validation_source": "Figures 11, 12, and 14 (lower left)",
                "uncertain_farside_region": "Far side of GC in 340 deg <= l <= 20 deg (dashed in Figs. 11 & 14)",
            },
            "HH14_MULTI": {
                "publication": "Hou & Han (2014), A&A 569, A125",
                "doi": "10.1051/0004-6361/201424039",
                "arxiv": "1407.7331",
                "tracers": "H II regions, GMCs, and 6.7-GHz methanol masers",
                "geometry": "polynomial_logarithmic_plus_log_local",
                "native_r_sun_kpc": 8.3,
                "native_rotation_model": "Flat rotation curve R_0=8.3 kpc, Theta_0=239 km/s; sensitivity R_0=8.5 kpc, Theta_0=220 km/s",
                "primary_numerical_source": "Table 4",
                "visual_validation_source": "Figures 11, 12, and 14 (lower right)",
                "uncertain_farside_region": "Far side of GC in 340 deg <= l <= 20 deg (dashed in Figs. 11 & 14)",
            },
            "R19": {
                "publication": "Reid et al. (2019), ApJ 885, 131",
                "doi": "10.3847/1538-4357/ab4a11",
                "arxiv": "1910.03357",
                "tracers": "HMSFR maser VLBI parallaxes (+ BDC v2.4 extended loci)",
                "geometry": "piecewise_logarithmic",
                "native_r_sun_kpc": 8.15,
                "native_rotation_model": "Fit A5 (R_0=8.15 kpc, Theta_0=236 km/s)",
                "primary_numerical_source": "Table 2 (Experiment A) & BDC v2.4 (Experiment A7)",
            },
            "X23": {
                "publication": "Xu et al. (2023), ApJ 947, 54",
                "doi": "10.3847/1538-4357/acc45c",
                "arxiv": "2304.10690",
                "tracers": "Masers and young OB2 stars (+ Fig. 5 proposed branches)",
                "geometry": "logarithmic_plus_proposed_branches",
                "native_r_sun_kpc": 8.15,
                "native_rotation_model": "Reid et al. (2019) A5 (R_0=8.15 kpc)",
                "primary_numerical_source": "Table 2 (Experiment A) & Spiral_arms.svg vector paths (Experiment A7)",
            },
            "S24": {
                "publication": "Sun et al. (2024), ApJL 977, L35",
                "doi": "10.3847/2041-8213/ad9605",
                "arxiv": "2411.11220",
                "tracers": "MWISP 12CO molecular clouds (N=32,162)",
                "geometry": "piecewise_logarithmic",
                "native_r_sun_kpc": 8.15,
                "native_rotation_model": "Reid et al. (2019) Fit A5 (R_0=8.15 kpc)",
                "primary_numerical_source": "Table 1 (primary: Model 2, sample b; sensitivity: M1a, M1b, M2a)",
                "visual_validation_source": "Figure 3",
                "excluded_regions": "Inner Galaxy & Local arm; anti-center gap around phi~0 deg; Perseus fit excludes Q2 and phi>72 deg",
            },
            "D25": {
                "publication": "Drimmel et al. (2025), A&A 698, A230",
                "doi": "10.1051/0004-6361/202451100",
                "arxiv": "2406.09127",
                "tracers": "Dynamically young Classical Cepheids (WISE mid-IR)",
                "geometry": "logarithmic",
                "native_r_sun_kpc": 8.277,
                "native_rotation_model": "GRAVITY R_0=8.277 kpc",
                "primary_numerical_source": "Table 2 (Experiment A); SpiralMap ArmAttributes_dyoungW1_bw025.pkl for Gaia Fig. 22 check",
            },
        },
        "verification_references": {
            "gaia_dr4_2026": {
                "arxiv": "2612.03531",
                "section": "Section 4.3.1 (p. 19) & Figure 22 (p. 20)",
                "section_url": "https://arxiv.org/pdf/2612.03531v1#page=19",
                "figure_22_url": "https://arxiv.org/pdf/2612.03531v1#page=20",
                "local_raw_files": [
                    "data/experiment_b7/raw/gaia_dr4/gaia_dr4_2612.03531.pdf",
                    "data/experiment_b7/raw/gaia_dr4/gaia_dr4_2612.03531v1.html",
                    "data/experiment_b7/raw/gaia_dr4/spiralArmsNew.png",
                ],
            },
            "trentin_2026": {
                "arxiv": "2511.04269",
                "figures": "Figures 7 & 8",
                "local_raw_files": ["data/experiment_b7/raw/trentin_2026/trentin_2026_2511.04269.pdf"],
            },
            "spiralmap": {
                "repo": SPIRALMAP_REPO,
                "commit_sha": SPIRALMAP_COMMIT,
                "commit_date": SPIRALMAP_COMMIT_DATE,
                "reference_arxiv": "2506.11383",
                "local_raw_files": [
                    "data/experiment_b7/raw/spiralmap/models_.py",
                    "data/experiment_b7/raw/spiralmap/mytools.py",
                    "data/experiment_b7/raw/spiralmap/ArmAttributes_dyoungW1_bw025.pkl",
                ],
            },
        },
    }


def main() -> None:
    B7_PROV.mkdir(parents=True, exist_ok=True)
    # Only write input_checksums.json if it doesn't already exist (preserve pre-run baseline)
    chk_path = B7_PROV / "input_checksums.json"
    if not chk_path.exists():
        checksums = collect_existing_checksums(ROOT)
        chk_path.write_text(json.dumps(checksums, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Wrote {len(checksums)} pre-run SHA-256 checksums to {chk_path}")
    else:
        print(f"Preserved existing pre-run baseline checksums at {chk_path}")

    raw_files = {}
    for p in sorted(B7_RAW.rglob("*")):
        if p.is_file() and "/src/" not in str(p):
            raw_files[str(p.relative_to(ROOT))] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    dr4_supp = check_gaia_dr4_supplementary_availability()
    manifest = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "spiralmap_commit": SPIRALMAP_COMMIT,
        "spiralmap_commit_date": SPIRALMAP_COMMIT_DATE,
        "gaia_dr4_supplementary_check": dr4_supp,
        "raw_files": raw_files,
    }
    (B7_PROV / "retrieval_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sources_yaml = build_model_sources_yaml()
    with open(B7_PROV / "model_sources.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(sources_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"Wrote retrieval_manifest.json ({len(raw_files)} raw files) and model_sources.yaml")
    print("Gaia DR4 supplementary check:", json.dumps(dr4_supp, indent=2))


if __name__ == "__main__":
    main()

