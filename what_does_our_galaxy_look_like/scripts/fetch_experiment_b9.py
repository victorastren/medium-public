#!/usr/bin/env python3
"""Experiment B9: Pre-execution baseline SHA-256 snapshot, PDF Figure 22 extraction, and primary source retrieval.

Strictly read-only with respect to all pre-existing files (Experiments A–B8, article.md, figures, tests).
Creates files ONLY under data/experiment_b9/.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
B9_DATA = BASE_DIR / "data" / "experiment_b9"
RAW_DIR = B9_DATA / "raw"
PROC_DIR = B9_DATA / "processed"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_baseline_manifest() -> dict:
    """Hash all pre-existing project files (excluding .zip archives, __pycache__, and B9 files)."""
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE_DIR, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--short", "."], cwd=BASE_DIR, text=True).splitlines()

    files: dict[str, dict] = {}
    for p in sorted(BASE_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(BASE_DIR).as_posix()
        # Exclude zip backups, caches, and B9's own files
        if rel.endswith(".zip") or "__pycache__" in p.parts or rel.startswith(".git/"):
            continue
        if (
            rel.startswith("data/experiment_b9/")
            or rel.startswith("outputs/experiment_b9/")
            or rel in {
                "scripts/fetch_experiment_b9.py",
                "scripts/run_experiment_b9.py",
            }
            or rel.startswith("src/milky_way_spiral_structure/b9_")
            or rel.startswith("tests/test_b9_")
        ):
            continue
        files[rel] = {
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }

    manifest = {
        "experiment": "B9",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head,
        "git_status_short": git_status,
        "file_count": len(files),
        "files": files,
    }
    B9_DATA.mkdir(parents=True, exist_ok=True)
    (B9_DATA / "baseline_sha256_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def extract_gaia_fig22_from_pdf() -> dict:
    """Extract Figure 22 directly from the archived arXiv PDF (page 20) via pdfimages -png."""
    pdf_path = BASE_DIR / "data" / "experiment_b7" / "raw" / "gaia_dr4" / "gaia_dr4_2612.03531.pdf"
    html_png = BASE_DIR / "data" / "experiment_b7" / "raw" / "gaia_dr4" / "spiralArmsNew.png"
    out_dir = RAW_DIR / "gaia_fig22"
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = out_dir / "page20_img"
    subprocess.check_call(["pdfimages", "-png", "-f", "20", "-l", "20", str(pdf_path), str(prefix)])

    # Also render full page 20 at 300 dpi for visual verification of labels/caption
    subprocess.check_call(["pdftoppm", "-png", "-r", "300", "-f", "20", "-l", "20", str(pdf_path), str(out_dir / "page20_render")])

    # Inspect extracted images
    from PIL import Image
    extracted = []
    main_fig = None
    for img_p in sorted(out_dir.glob("page20_img-*.png")):
        im = Image.open(img_p)
        info = {
            "file": img_p.relative_to(BASE_DIR).as_posix(),
            "width": im.width,
            "height": im.height,
            "mode": im.mode,
            "sha256": sha256_file(img_p),
        }
        extracted.append(info)
        if im.width == 1600 and im.height == 1091:
            main_fig = img_p

    # Check pixel equality between PDF-extracted image and arXiv HTML spiralArmsNew.png
    pixel_exact_with_html_png = False
    max_pixel_diff = None
    if main_fig is not None and html_png.is_file():
        import numpy as np
        a = np.asarray(Image.open(main_fig).convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(html_png).convert("RGB"), dtype=np.int16)
        if a.shape == b.shape:
            max_pixel_diff = int(np.max(np.abs(a - b)))
            pixel_exact_with_html_png = (max_pixel_diff == 0)

    return {
        "source_pdf": pdf_path.relative_to(BASE_DIR).as_posix(),
        "source_pdf_sha256": sha256_file(pdf_path),
        "pdf_page": 20,
        "extraction_method": "embedded_raster_via_pdfimages_png",
        "main_figure_file": main_fig.relative_to(BASE_DIR).as_posix() if main_fig else None,
        "main_figure_sha256": sha256_file(main_fig) if main_fig else None,
        "html_png_sha256": sha256_file(html_png) if html_png.is_file() else None,
        "pixel_exact_with_html_png": pixel_exact_with_html_png,
        "max_pixel_diff_vs_html_png": max_pixel_diff,
        "extracted_objects": extracted,
    }


def fetch_drimmel_2025() -> dict:
    """Retrieve Drimmel et al. (2025) arXiv:2406.09127 PDF and TeX source for independent Table 2 verification."""
    d_dir = RAW_DIR / "drimmel_2025"
    d_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    targets = [
        ("pdf", "https://arxiv.org/pdf/2406.09127", d_dir / "drimmel_2025_2406.09127.pdf"),
        ("src_tar", "https://arxiv.org/e-print/2406.09127", d_dir / "drimmel_2025_2406.09127_src.tar.gz"),
    ]
    for key, url, dst in targets:
        if not dst.is_file() or dst.stat().st_size == 0:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (MilkyWaySpiralValidation/B9)"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                dst.write_bytes(resp.read())
        results[key] = {
            "url": url,
            "file": dst.relative_to(BASE_DIR).as_posix(),
            "size_bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }

    # Extract TeX source if gzipped tar
    src_dir = d_dir / "src"
    src_dir.mkdir(exist_ok=True)
    tar_path = d_dir / "drimmel_2025_2406.09127_src.tar.gz"
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf.getmembers():
                if member.name.endswith((".tex", ".bbl", ".bib", ".dat", ".csv", ".txt")):
                    member.name = Path(member.name).name
                    tf.extract(member, src_dir)
        results["extracted_tex_files"] = sorted(p.name for p in src_dir.iterdir() if p.is_file())
    except Exception as exc:
        results["extract_note"] = str(exc)

    return results


def write_model_sources_yaml() -> None:
    """Document authoritative source precedence and exact primary references for all validated models."""
    content = """# Experiment B9 — Authoritative Source Hierarchy & Model Provenance
source_precedence:
  - 1. Original peer-reviewed publication and its supplementary materials
  - 2. Official numerical files or code supplied by the model authors
  - 3. Third-party implementations (notably SpiralMap, Prusty & Khanna 2025)
  - 4. Geometrical measurements extracted from published figures (Gaia DR4 Figure 22)

gaia_dr4_reference:
  citation: "Gaia Collaboration, Clementini, G., Garofalo, A., Ripepi, V., et al. (2026)"
  arxiv_id: "2612.03531v1"
  section: "4.3.1 (page 19)"
  figure: "Figure 22 (page 20)"
  adopted_r_sun_kpc: 8.122
  r_sun_source: "Astropy v4.0 default (GRAVITY Collaboration 2018)"
  stated_package: "SpiralArm [sic: SpiralMap] (Prusty & Khanna 2025)"
  stated_parameterization: "r(theta) = r_0 * exp((theta - phi_0) * tan(psi))"
  spiralmap_version_identifiable_from_paper: false

spiralmap_pinned_reference:
  repository: "https://github.com/Abhaypru/SpiralMap"
  commit_sha: "3f0c3aa05bb9023cbeca1fb56f42a8a857bf4e66"
  default_r_sun_kpc: 8.277
  contains_sun_2024: false

gaia_fig22_models:
  L06:
    publication: "Levine, Blitz & Heiles (2006), Science 312, 1773 (arXiv:astro-ph/0605728)"
    primary_source: "Table 1, Eq. (1), Fig. 4A"
    native_r_sun_kpc: 8.5
    geometry_type: "4 logarithmic spirals (outer H I disk R >= 8.6 kpc)"
    local_raw_source: "data/experiment_b7/raw/levine_2006/src/astrophspiral.tex"
  HH14_HII:
    publication: "Hou & Han (2014), A&A 569, A125 (arXiv:1407.7331)"
    primary_source: "Tables 3 & 4 (H II regions, R_0=8.3 kpc, Theta_0=239 km/s, plus R_0=8.5 kpc variant)"
    native_r_sun_kpc: 8.3
    geometry_type: "6 polynomial-logarithmic spirals"
    local_raw_source: "data/experiment_b7/raw/hou_han_2014/src/ms.tex"
  HH14_MULTI:
    publication: "Hou & Han (2014), A&A 569, A125 (arXiv:1407.7331)"
    primary_source: "Tables 3 & 4 (H II + GMCs + masers, R_0=8.3 kpc, Theta_0=239 km/s, plus Local Arm & R_0=8.5 kpc variant)"
    native_r_sun_kpc: 8.3
    geometry_type: "6 polynomial-logarithmic spirals + logarithmic Local Arm"
    local_raw_source: "data/experiment_b7/raw/hou_han_2014/src/ms.tex"
  S24:
    publication: "Sun et al. (2024), ApJL 977, L35 (arXiv:2411.11220)"
    primary_source: "Table 1 (Model 1a/1b/2a/2b), Eq. (1), Fig. 3"
    native_r_sun_kpc: 8.15
    geometry_type: "3 piecewise kinked logarithmic spirals with observational gaps"
    local_raw_source: "data/experiment_b7/raw/sun_2024/sun_2024_2411.11220v1.html"
  D25:
    publication: "Drimmel et al. (2025), A&A 698, A230 (arXiv:2406.09127)"
    primary_source: "Table 2, Figs. 7–9, recommended fitting interval [-90, 0] deg"
    native_r_sun_kpc: 8.277
    geometry_type: "4 logarithmic spirals (dynamically young classical Cepheids)"
    local_raw_source: "data/experiment_b9/raw/drimmel_2025/"

complementary_b8_models:
  R19: "Reid et al. (2019), ApJ 885, 131, Table 2 (R_0=8.15 kpc)"
  X23: "Xu et al. (2023), ApJ 947, 54, Table 2 (R_0=8.15 kpc)"
  TC93: "Taylor & Cordes (1993), ApJ 411, 674, Table 1 cubic splines (R_0=8.5 kpc)"
  CG21: "Castro-Ginard et al. (2021), A&A 652, A162, Table 1 (R_0=8.178 kpc)"
  L26_NEW: "Lin et al. (2026a), ApJL 1009, L33, Table 3 + 4 age variants (R_0=8.15 kpc)"
  V95: "Vallee (1995), ApJ 454, 119, doi:10.1086/176470 (R_0=8.0 kpc)"
  D00_NIR: "Drimmel (2000), A&A 358, L13, 2 main NIR arms only (R_0=8.0 kpc)"
  LEM22: "Lemasle et al. (2022), A&A 668, A40, Table 4, 18 segments <150 Myr (R_0=8.2 kpc)"
"""
    (B9_DATA / "model_sources.yaml").write_text(content, encoding="utf-8")


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    print("[B9 Fetch 1/4] Creating baseline SHA-256 manifest of all pre-existing project files...")
    manifest = build_baseline_manifest()
    print(f"    Recorded {manifest['file_count']} baseline files at HEAD {manifest['git_head'][:10]}")

    print("[B9 Fetch 2/4] Extracting Figure 22 directly from arXiv PDF (page 20)...")
    fig22_info = extract_gaia_fig22_from_pdf()
    print(f"    Main Figure 22: {fig22_info['main_figure_file']} (pixel_exact_with_html_png={fig22_info['pixel_exact_with_html_png']}, max_diff={fig22_info['max_pixel_diff_vs_html_png']})")

    print("[B9 Fetch 3/4] Retrieving Drimmel et al. (2025) arXiv:2406.09127 for independent verification...")
    d25_info = fetch_drimmel_2025()
    print(f"    Drimmel (2025) retrieved: {d25_info.get('extracted_tex_files', [])[:6]}")

    print("[B9 Fetch 4/4] Writing retrieval_manifest.json and model_sources.yaml...")
    write_model_sources_yaml()
    retrieval = {
        "experiment": "B9",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "gaia_fig22_extraction": fig22_info,
        "drimmel_2025": d25_info,
    }
    (B9_DATA / "retrieval_manifest.json").write_text(json.dumps(retrieval, indent=2), encoding="utf-8")
    print("    Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
