#!/usr/bin/env python3
"""Fetch Experiment B8 raw sources into data/experiment_b8/raw/ (no existing files touched)."""

from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "experiment_b8" / "raw"
COMMIT = "3f0c3aa05bb9023cbeca1fb56f42a8a857bf4e66"
SM_RAW = f"https://raw.githubusercontent.com/Abhaypru/SpiralMap/{COMMIT}/src/SpiralMap/datafiles"

DOWNLOADS: list[tuple[str, str]] = [
    # 1. Lin et al. (2026a) ApJL 1009, L33 e-print source tarball (contains Table 2 & 3 LaTeX!)
    ("https://arxiv.org/e-print/2609.34208", "lin_2026a/lin_2026a_2609.34208_src.tar.gz"),
    # 2. Castro-Ginard et al. (2021) A&A 652, A162 full PDF
    ("https://www.aanda.org/articles/aa/pdf/2021/08/aa39751-20.pdf", "castro_ginard_2021/aa39751-20.pdf"),
    # 3. Drimmel (2000) A&A 358, L13 e-print source & PDF
    ("https://arxiv.org/pdf/astro-ph/0005241.pdf", "drimmel_2000/drimmel_2000_0005241.pdf"),
    # 4. SpiralMap pinned data files for Poggio (2021), Gaia DR3 (2023), Drimmel (2000) NIR
    (f"{SM_RAW}/Poggio_cont_2021/overdens_grid_locscale03.npy", "spiralmap_maps/Poggio_cont_2021/overdens_grid_locscale03.npy"),
    (f"{SM_RAW}/Poggio_cont_2021/xvalues.npy", "spiralmap_maps/Poggio_cont_2021/xvalues.npy"),
    (f"{SM_RAW}/Poggio_cont_2021/yvalues.npy", "spiralmap_maps/Poggio_cont_2021/yvalues.npy"),
    (f"{SM_RAW}/Poggio_cont_2021/Poggio_cont_2021_pproj_contours.pkl", "spiralmap_maps/Poggio_cont_2021/Poggio_cont_2021_pproj_contours.pkl"),
    (f"{SM_RAW}/GaiaPVP_cont_2022/over_dens_grid_threshold_0_003_dens.npy", "spiralmap_maps/GaiaPVP_cont_2022/over_dens_grid_threshold_0_003_dens.npy"),
    (f"{SM_RAW}/GaiaPVP_cont_2022/xvalues_dens.npy", "spiralmap_maps/GaiaPVP_cont_2022/xvalues_dens.npy"),
    (f"{SM_RAW}/GaiaPVP_cont_2022/yvalues_dens.npy", "spiralmap_maps/GaiaPVP_cont_2022/yvalues_dens.npy"),
    (f"{SM_RAW}/GaiaPVP_cont_2022/GaiaPVP_cont_2022_pproj_contours.pkl", "spiralmap_maps/GaiaPVP_cont_2022/GaiaPVP_cont_2022_pproj_contours.pkl"),
    (f"{SM_RAW}/Drimmel_NIR/Drimmel2armspiral.fits", "spiralmap_maps/Drimmel_NIR/Drimmel2armspiral.fits"),
    (f"{SM_RAW}/Drimmel_NIR/Readme_spiral_m2_147.txt", "spiralmap_maps/Drimmel_NIR/Readme_spiral_m2_147.txt"),
    (f"{SM_RAW}/Drimmel_NIR/spiral_m2_147.dat", "spiralmap_maps/Drimmel_NIR/spiral_m2_147.dat"),
    (f"{SM_RAW}/spiral.bib", "spiralmap_maps/spiral.bib"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MW-Spiral-B8-Research/1.0)"}

    for url, rel in DOWNLOADS:
        dest = RAW_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        entry: dict = {"url": url, "path": f"data/experiment_b8/raw/{rel}"}
        if dest.is_file() and dest.stat().st_size > 0:
            entry["status"] = "cached"
            entry["size"] = dest.stat().st_size
            entry["sha256"] = _sha256(dest)
            manifest.append(entry)
            print(f"[cached] {rel} ({entry['size']:,} B)")
            continue
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            dest.write_bytes(data)
            entry["status"] = "downloaded"
            entry["size"] = len(data)
            entry["sha256"] = _sha256(dest)
            print(f"[ok]     {rel} ({len(data):,} B)")
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = str(exc)
            print(f"[FAIL]   {rel}: {exc}")
        manifest.append(entry)

    # Extract Lin 2026a source tarball if present
    lin_tar = RAW_DIR / "lin_2026a" / "lin_2026a_2609.34208_src.tar.gz"
    if lin_tar.is_file():
        src_dir = RAW_DIR / "lin_2026a" / "src"
        src_dir.mkdir(parents=True, exist_ok=True)
        try:
            with tarfile.open(lin_tar, "r:*") as tf:
                tf.extractall(src_dir, filter="data")
            print(f"[extract] lin_2026a/src -> {len(list(src_dir.iterdir()))} items")
        except Exception as exc:
            print(f"[extract-warn] lin_2026a: {exc}")

    out_manifest = BASE_DIR / "data" / "experiment_b8" / "retrieval_manifest.json"
    out_manifest.write_text(json.dumps({"spiralmap_commit": COMMIT, "files": manifest}, indent=2))
    print(f"Wrote {out_manifest}")


if __name__ == "__main__":
    main()

