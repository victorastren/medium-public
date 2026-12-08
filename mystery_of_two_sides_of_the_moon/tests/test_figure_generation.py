#!/usr/bin/env python3
"""
Scientific, spherical-harmonic, geometrical, heat-budget, and figure-rendering
validation tests for:
"Why Are the Two Sides of the Moon So Different? From ancient volcanic activity
to the discovery of hidden radioactive heat sources"
"""

from __future__ import annotations

import importlib
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path
import matplotlib
import numpy as np
from PIL import Image
from scipy.special import lpmv

TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent
CODE_DIR = PROJECT_DIR / "code" if (PROJECT_DIR / "code").is_dir() else PROJECT_DIR
IMAGES_DIR = PROJECT_DIR / "images"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

gen_all = importlib.import_module("generate_all_figures")
fig_mod = importlib.import_module("plot_lunar_hemispheric_dichotomy")
fig03_mod = importlib.import_module("plot_lunar_magma_ocean_crystallization")
fig04_mod = importlib.import_module("plot_asymmetric_lunar_volcanism")
fig05_mod = importlib.import_module("plot_lunar_heat_flow_measurements")
fig06_mod = importlib.import_module("plot_subcrustal_radioactive_enrichment")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

EXPECTED_FIGURES = (
    ("fig01_lunar_surface_and_topography.png", (3900, 2887), 1.30),
    ("fig02_lunar_crust_and_thorium.png", (3900, 2887), 1.30),
    ("fig03_lunar_magma_ocean_crystallization.png", (4400, 3650), 1.20),
    ("fig04_asymmetric_lunar_volcanism.png", (4400, 3650), 1.20),
    ("fig05_lunar_heat_flow_measurements.png", (4400, 3650), 1.20),
    ("fig06_subcrustal_radioactive_enrichment.png", (4400, 4050), 1.08),
)


class TestLunarHemisphericDichotomyAndFigures(unittest.TestCase):
    """Verify spherical harmonics, projections, physical models, datasets, and PNGs."""

    def test_spherical_harmonic_4pi_normalization_analytical_and_scipy(self) -> None:
        """Verify 4-pi geodesy normalization (csphase=+1) on zonal & nonzonal harmonics."""
        lats = np.array([-90.0, 0.0, 90.0], dtype=np.float64)
        lons = np.array([0.0, 90.0], dtype=np.float64)

        # 1. C_00 = 40 -> uniform 40.0 everywhere
        clm = np.zeros((3, 3), dtype=np.float64)
        slm = np.zeros((3, 3), dtype=np.float64)
        clm[0, 0] = 40.0
        g00 = fig_mod.evaluate_4pi_spherical_harmonics(clm, slm, lats, lons)
        np.testing.assert_allclose(g00, 40.0, atol=1e-13)

        # 2. C_10 = 1 at north pole (lat = +90) -> sqrt(3)
        clm.fill(0.0)
        clm[1, 0] = 1.0
        g10 = fig_mod.evaluate_4pi_spherical_harmonics(clm, slm, lats, lons)
        self.assertAlmostEqual(float(g10[2, 0]), math.sqrt(3.0), places=12)

        # 3. C_11 = 1 at equator, 0 deg lon -> sqrt(3)
        clm.fill(0.0)
        clm[1, 1] = 1.0
        g11 = fig_mod.evaluate_4pi_spherical_harmonics(clm, slm, lats, lons)
        self.assertAlmostEqual(float(g11[1, 0]), math.sqrt(3.0), places=12)

        # 4. S_11 = 1 at equator, 90 deg E -> sqrt(3)
        clm.fill(0.0)
        slm.fill(0.0)
        slm[1, 1] = 1.0
        gs11 = fig_mod.evaluate_4pi_spherical_harmonics(clm, slm, lats, lons)
        self.assertAlmostEqual(float(gs11[1, 1]), math.sqrt(3.0), places=12)

        # 5. C_22 = 1 at equator, 0 deg lon -> sqrt(15) / 2
        clm.fill(0.0)
        slm.fill(0.0)
        clm[2, 2] = 1.0
        g22 = fig_mod.evaluate_4pi_spherical_harmonics(clm, slm, lats, lons)
        self.assertAlmostEqual(float(g22[1, 0]), 0.5 * math.sqrt(15.0), places=12)

        # 6. Full random spectrum up to degree 12 vs independent scipy.special.lpmv
        rng = np.random.default_rng(2026)
        lmax = 12
        clm_r = rng.normal(size=(lmax + 1, lmax + 1))
        slm_r = rng.normal(size=(lmax + 1, lmax + 1))
        for l in range(lmax + 1):
            slm_r[l, 0] = 0.0
            for m in range(l + 1, lmax + 1):
                clm_r[l, m] = 0.0
                slm_r[l, m] = 0.0

        lats_g = np.linspace(-90.0, 90.0, 37)
        lons_g = np.linspace(-180.0, 180.0, 72, endpoint=False)
        t_g = np.cos(np.radians(90.0 - lats_g))
        lon_rad = np.radians(lons_g)

        ref = np.zeros((lats_g.size, lons_g.size), dtype=np.float64)
        for l in range(lmax + 1):
            for m in range(l + 1):
                norm4pi = math.sqrt(
                    (1.0 if m == 0 else 2.0)
                    * (2 * l + 1)
                    * math.factorial(l - m)
                    / math.factorial(l + m)
                )
                plm_no_cs = ((-1) ** m) * lpmv(m, l, t_g) * norm4pi
                ref += plm_no_cs[:, None] * (
                    clm_r[l, m] * np.cos(m * lon_rad)[None, :]
                    + slm_r[l, m] * np.sin(m * lon_rad)[None, :]
                )

        got = fig_mod.evaluate_4pi_spherical_harmonics(clm_r, slm_r, lats_g, lons_g)
        self.assertLess(float(np.max(np.abs(got - ref))), 1.0e-12)

    def test_crustal_cache_provenance_and_revalidation(self) -> None:
        """Verify missing .sh guard and automatic recomputation of stale .npz caches."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            missing_sh = tmp_path / "nonexistent.sh"
            npz_tmp = tmp_path / "test_cache.npz"
            with self.assertRaises(FileNotFoundError):
                fig_mod.synthesize_broquet_crustal_thickness(
                    sh_path=missing_sh,
                    cache_npz=npz_tmp,
                )

            sh_tmp = tmp_path / "test_crust.sh"
            # Synthetic model: C_00 = 40, C_11 = 5 -> at (0, 0) value = 40 + 5*sqrt(3)
            sh_tmp.write_text(
                "0, 0, 40.0, 0.0\n1, 0, 0.0, 0.0\n1, 1, 5.0, 0.0\n",
                encoding="utf-8",
            )
            # Pre-seed a stale cache without provenance metadata
            np.savez(
                npz_tmp,
                lats=np.array([0.0], dtype=np.float32),
                lons=np.array([0.0], dtype=np.float32),
                crust_km=np.array([[999.0]], dtype=np.float32),
            )

            lats, lons, crust = fig_mod.synthesize_broquet_crustal_thickness(
                sh_path=sh_tmp,
                cache_npz=npz_tmp,
                lmax=1,
                step_deg=10.0,
            )
            i0 = int(np.argmin(np.abs(lats - 0.0)))
            j0 = int(np.argmin(np.abs(lons - 0.0)))
            self.assertAlmostEqual(
                float(crust[i0, j0]),
                40.0 + 5.0 * math.sqrt(3.0),
                places=4,
            )

            # Second call hits valid provenance-tagged cache cleanly
            lats2, lons2, crust2 = fig_mod.synthesize_broquet_crustal_thickness(
                sh_path=sh_tmp,
                cache_npz=npz_tmp,
                lmax=1,
                step_deg=10.0,
            )
            np.testing.assert_allclose(crust2, crust, rtol=1e-6)
            np.testing.assert_array_equal(lats2, lats)
            np.testing.assert_array_equal(lons2, lons)

    def test_orthographic_projection_and_cylindrical_samplers(self) -> None:
        """Verify east-positive, north-upward orthographic geometry and cylindrical samplers."""
        x0, y0 = fig_mod.project_feature_xy(0.0, 0.0, lon0_deg=0.0)
        self.assertAlmostEqual(x0, 0.0, places=12)
        self.assertAlmostEqual(y0, 0.0, places=12)

        xf, yf = fig_mod.project_feature_xy(0.0, 180.0, lon0_deg=180.0)
        self.assertAlmostEqual(xf, 0.0, places=12)
        self.assertAlmostEqual(yf, 0.0, places=12)

        xp, yp = fig_mod.project_feature_xy(18.0, -57.0, lon0_deg=0.0)
        self.assertLess(xp, -0.7)
        self.assertGreater(yp, 0.25)

        xc, yc = fig_mod.project_feature_xy(17.0, 59.0, lon0_deg=0.0)
        self.assertGreater(xc, 0.7)
        self.assertGreater(yc, 0.25)

        xs, ys = fig_mod.project_feature_xy(-53.0, -169.0, lon0_deg=180.0)
        self.assertGreater(xs, 0.05)
        self.assertLess(ys, -0.75)

        with self.assertRaises(ValueError):
            fig_mod.project_feature_xy(27.0, 148.0, lon0_deg=0.0)

        # Orthographic disk grid symmetry & center coordinates
        lat_g, lon_g, inside, alpha = fig_mod.orthographic_latlon_grid(lon0_deg=0.0, n_px=101)
        self.assertEqual(lat_g.shape, (101, 101))
        self.assertAlmostEqual(float(lat_g[50, 50]), 0.0, places=12)
        self.assertAlmostEqual(float(lon_g[50, 50]), 0.0, places=12)
        self.assertTrue(bool(inside[50, 50]))
        self.assertFalse(bool(inside[0, 0]))
        self.assertAlmostEqual(float(alpha[50, 50]), 1.0, places=12)
        self.assertAlmostEqual(float(alpha[0, 0]), 0.0, places=12)

        # Bilinear sampler orientation & periodic wrap across +-180 deg
        lats_grid = np.linspace(-90.0, 90.0, 181)
        lons_grid = np.linspace(-180.0, 180.0, 360, endpoint=False)
        field_s2n = np.sin(np.radians(lats_grid))[:, None] + np.cos(np.radians(lons_grid))[None, :]
        field_n2s = field_s2n[::-1, :]
        q_lat = np.array([30.0, -45.0, 0.0])
        q_lon = np.array([-179.5, 179.5, 0.0])
        s_s2n = fig_mod.sample_cylindrical_bilinear(
            field_s2n, q_lat, q_lon, north_to_south=False, pixel_registered=False
        )
        s_n2s = fig_mod.sample_cylindrical_bilinear(
            field_n2s, q_lat, q_lon, north_to_south=True, pixel_registered=False
        )
        expected_val = np.sin(np.radians(q_lat)) + np.cos(np.radians(q_lon))
        np.testing.assert_allclose(s_s2n, expected_val, atol=2e-4)
        np.testing.assert_allclose(s_n2s, expected_val, atol=2e-4)

        # RGBA disk rendering for both RGB and scalar+colormap inputs
        rgb_dummy = np.full((101, 101, 3), 0.5, dtype=np.float32)
        rgba_rgb = fig_mod.render_rgba_disk(rgb_dummy, alpha)
        self.assertEqual(rgba_rgb.shape, (101, 101, 4))
        self.assertAlmostEqual(float(rgba_rgb[50, 50, 3]), 1.0, places=6)
        self.assertAlmostEqual(float(rgba_rgb[0, 0, 3]), 0.0, places=6)

        rgba_scalar = fig_mod.render_rgba_disk(
            lat_g,
            alpha,
            cmap=matplotlib.colormaps["viridis"],
            norm=matplotlib.colors.Normalize(vmin=-90.0, vmax=90.0),
        )
        self.assertEqual(rgba_scalar.shape, (101, 101, 4))
        self.assertAlmostEqual(float(rgba_scalar[50, 50, 3]), 1.0, places=6)

    def test_datasets_physical_consistency(self) -> None:
        """Verify units, global ranges, and regional contrasts of all 4 datasets."""
        datasets = fig_mod.load_all_datasets()

        lroc = datasets["lroc_rgb"]
        self.assertEqual(lroc.shape, (2048, 4096, 3))
        self.assertGreaterEqual(float(lroc.min()), 0.0)
        self.assertLessEqual(float(lroc.max()), 1.0)

        ldem = datasets["ldem_km"]
        self.assertEqual(ldem.shape, (2880, 5760))
        self.assertAlmostEqual(float(ldem.min()), -8.98, delta=0.25)
        self.assertAlmostEqual(float(ldem.max()), 10.69, delta=0.25)

        lats = datasets["ct_lats"]
        lons = datasets["ct_lons"]
        crust = datasets["crust_km"]
        w_lat = np.cos(np.radians(lats)).copy()
        w_lat[0] *= 0.5
        w_lat[-1] *= 0.5
        mean_crust = float(np.sum(crust * w_lat[:, None]) / (np.sum(w_lat) * lons.size))
        self.assertAlmostEqual(mean_crust, 40.0, places=3)
        self.assertAlmostEqual(float(crust.min()), 3.03, delta=0.1)
        self.assertAlmostEqual(float(crust.max()), 77.66, delta=0.1)

        i_proc = int(np.argmin(np.abs(lats - 18.0)))
        j_proc = int(np.argmin(np.abs(lons - (-57.0))))
        i_fsh = int(np.argmin(np.abs(lats - 5.0)))
        j_fsh = int(np.argmin(np.abs(lons - (-135.0))))
        self.assertLess(float(crust[i_proc, j_proc]), 38.0)
        self.assertGreater(float(crust[i_fsh, j_fsh]), 70.0)

        th = datasets["thorium_ppm"]
        self.assertEqual(th.shape, (360, 720))
        self.assertFalse(np.isnan(th).any())
        self.assertAlmostEqual(float(th.min()), 0.3, delta=0.1)
        self.assertAlmostEqual(float(th.max()), 12.9, delta=0.2)

    def test_ideal_incompatible_enrichment_curve(self) -> None:
        """Verify mass-conservation incompatible-element enrichment benchmarks."""
        self.assertAlmostEqual(fig03_mod.ideal_incompatible_enrichment(0.0), 1.0, places=12)
        self.assertAlmostEqual(fig03_mod.ideal_incompatible_enrichment(0.50), 2.0, places=12)
        self.assertAlmostEqual(fig03_mod.ideal_incompatible_enrichment(0.75), 4.0, places=12)
        self.assertAlmostEqual(fig03_mod.ideal_incompatible_enrichment(0.90), 10.0, places=12)
        self.assertAlmostEqual(fig03_mod.ideal_incompatible_enrichment(0.99), 100.0, places=10)
        arr = fig03_mod.ideal_incompatible_enrichment(np.array([0.0, 0.5, 0.9]))
        np.testing.assert_allclose(arr, np.array([1.0, 2.0, 10.0]), rtol=1e-12)
        with self.assertRaises(ValueError):
            fig03_mod.ideal_incompatible_enrichment(1.0)
        with self.assertRaises(ValueError):
            fig03_mod.ideal_incompatible_enrichment(-0.1)

    def test_buoyancy_pressure_deficit_model(self) -> None:
        """Verify Figure 4 hydrostatic buoyancy-deficit benchmarks and input validation."""
        self.assertAlmostEqual(fig04_mod.buoyancy_pressure_deficit_mpa(0.0), 0.0, places=12)
        self.assertAlmostEqual(fig04_mod.buoyancy_pressure_deficit_mpa(30.0), 9.72, places=6)
        self.assertAlmostEqual(fig04_mod.buoyancy_pressure_deficit_mpa(70.0), 22.68, places=6)
        arr = fig04_mod.buoyancy_pressure_deficit_mpa(np.array([30.0, 70.0]))
        np.testing.assert_allclose(arr, np.array([9.72, 22.68]), rtol=1e-12)
        with self.assertRaises(ValueError):
            fig04_mod.buoyancy_pressure_deficit_mpa(-5.0)

    def test_figure5_sites_pkt_contour_table1_and_fourier_law(self) -> None:
        """Verify Figure 5 landing sites, PKT contour isolation, Table 1 data, and Fourier law."""
        expected_xy = {
            "Apollo 15": (0.057, 0.440),
            "Apollo 17": (0.480, 0.345),
            "Blue Ghost": (0.836, 0.318),
        }
        for name, (ex, ey) in expected_xy.items():
            info = fig05_mod.LANDING_SITES[name]
            x, y = fig_mod.project_feature_xy(info["lat_deg"], info["lon_deg"], 0.0)
            self.assertAlmostEqual(x, ex, delta=0.002)
            self.assertAlmostEqual(y, ey, delta=0.002)

        t1 = fig05_mod.LISTER_TABLE1
        self.assertEqual(len(t1["depth_cm"]), 9)
        self.assertEqual(int(np.count_nonzero(np.isfinite(t1["temp_c"]))), 7)
        self.assertEqual(int(np.count_nonzero(t1["temp_in_fit"])), 5)
        self.assertEqual(int(np.count_nonzero(np.isfinite(t1["k_insitu_mw_m_k"]))), 7)
        self.assertEqual(int(np.count_nonzero(np.isfinite(t1["k_model_mw_m_k"]))), 9)
        self.assertTrue(np.isnan(t1["temp_c"][6]) and np.isnan(t1["temp_c"][8]))
        self.assertTrue(np.isnan(t1["k_insitu_mw_m_k"][5]) and np.isnan(t1["k_insitu_mw_m_k"][7]))

        self.assertAlmostEqual(fig05_mod.fourier_conductive_heat_flux_mw_m2(14.0, 1.0), 14.0, places=12)
        vec_q = fig05_mod.fourier_conductive_heat_flux_mw_m2(np.array([10.0, 14.0]), np.array([1.2, 1.0]))
        np.testing.assert_allclose(vec_q, np.array([12.0, 14.0]), rtol=1e-12)
        with self.assertRaises(ValueError):
            fig05_mod.fourier_conductive_heat_flux_mw_m2(-1.0, 1.0)

        # Verify contiguous PKT extractor retains main region and suppresses isolated pockets
        th_synth = np.ones((80, 80), dtype=np.float64)
        inside_mask = np.ones((80, 80), dtype=bool)
        th_synth[15:40, 15:40] = 8.0  # Main contiguous PKT region
        th_synth[62:67, 62:67] = 8.0  # Small isolated pocket outside PKT
        pkt_field = fig05_mod.extract_main_pkt_field(
            th_synth, inside_mask, threshold_ppm=3.5, smooth_sigma_px=1.0
        )
        self.assertGreater(float(pkt_field[27, 27]), 6.0)
        self.assertLess(float(pkt_field[64, 64]), 3.5)

        empty_field = fig05_mod.extract_main_pkt_field(
            np.zeros((20, 20)), np.ones((20, 20), dtype=bool), threshold_ppm=3.5, smooth_sigma_px=1.0
        )
        np.testing.assert_array_equal(empty_field, 0.0)

    def test_figure6_heat_budget_decomposition(self) -> None:
        """Verify Figure 6 expected reference ranges and inferred excess heat fluxes."""
        mc = fig06_mod.compute_site_heat_budget("Mare Crisium")
        self.assertAlmostEqual(mc["baseline_mid"], 5.5, places=12)
        self.assertAlmostEqual(mc["crustal_mid"], 1.5, places=12)
        self.assertEqual(mc["expected_range"], (5.0, 9.0))
        self.assertAlmostEqual(mc["expected_mid"], 7.0, places=12)
        self.assertAlmostEqual(mc["observed"], 14.0, places=12)
        self.assertAlmostEqual(mc["observed_err"], 2.0, places=12)
        self.assertEqual(mc["excess_range"], (5.0, 9.0))
        self.assertAlmostEqual(mc["excess_mid"], 7.0, places=12)

        ms = fig06_mod.compute_site_heat_budget("Mare Serenitatis")
        self.assertAlmostEqual(ms["baseline_mid"], 5.5, places=12)
        self.assertAlmostEqual(ms["crustal_mid"], 2.5, places=12)
        self.assertEqual(ms["expected_range"], (6.0, 10.0))
        self.assertAlmostEqual(ms["expected_mid"], 8.0, places=12)
        self.assertAlmostEqual(ms["observed"], 16.0, places=12)
        self.assertAlmostEqual(ms["observed_err"], 2.0, places=12)
        self.assertEqual(ms["excess_range"], (6.0, 10.0))
        self.assertAlmostEqual(ms["excess_mid"], 8.0, places=12)

        with self.assertRaises(KeyError):
            fig06_mod.compute_site_heat_budget("Apollo 15")

    def test_rendered_figure_dimensions_and_chronological_references(self) -> None:
        """Verify rendered Figures 1-6 dimensions/aspect ratios and bibliography parity/ordering."""
        for fname, expected_size, min_ratio in EXPECTED_FIGURES:
            png_path = IMAGES_DIR / fname
            self.assertTrue(png_path.exists(), f"Missing {png_path}")
            with png_path.open("rb") as fh:
                self.assertEqual(fh.read(8), PNG_MAGIC)
            with Image.open(png_path) as img:
                self.assertEqual(img.format, "PNG")
                self.assertEqual((img.width, img.height), expected_size)
                self.assertGreaterEqual(
                    img.width / img.height,
                    min_ratio,
                    f"{fname} must be landscape (W/H >= {min_ratio}) so Medium click-to-zoom magnifies.",
                )

        doc_candidates = [
            p for p in (PROJECT_DIR / "article.md", PROJECT_DIR / "README.md") if p.exists()
        ]
        self.assertGreaterEqual(len(doc_candidates), 1, "Neither article.md nor README.md found.")

        extracted_blocks: list[str] = []
        for doc_path in doc_candidates:
            txt = doc_path.read_text(encoding="utf-8")
            self.assertIn("## References & Further Reading", txt, f"Missing references in {doc_path.name}")
            ref_section = txt.split("## References & Further Reading", 1)[1]
            # Strip any trailing sections (e.g., License in medium-public README.md)
            ref_section = re.split(r"\n---\s*\n|\n## ", ref_section, maxsplit=1)[0].strip()
            extracted_blocks.append(ref_section)

            refs_tail = ref_section.split("### References", 1)[1]
            self.assertIn("### Further Reading", refs_tail)
            refs_block, further_block = refs_tail.split("### Further Reading", 1)

            years = [int(y) for y in re.findall(r"\((\d{4})\)\.\*\*", refs_block)]
            self.assertEqual(len(years), 24, f"Expected 24 references in {doc_path.name}, got {len(years)}")
            self.assertEqual(years, sorted(years), f"References not chronological in {doc_path.name}: {years}")

            further_years = [int(y) for y in re.findall(r"\((\d{4})\)\.\*\*", further_block)]
            self.assertEqual(len(further_years), 2)
            self.assertEqual(
                further_years,
                sorted(further_years),
                f"Further Reading not chronological in {doc_path.name}: {further_years}",
            )

        if len(extracted_blocks) == 2:
            self.assertEqual(
                extracted_blocks[0],
                extracted_blocks[1],
                "References & Further Reading in README.md must exactly match article.md.",
            )

    def test_isolated_generation_of_all_six_figures(self) -> None:
        """Render Figures 1-6 into an isolated temporary directory and verify PNG outputs."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            ok = gen_all.generate_all(output_dir=tmp_dir, dpi=100, n_disk_px=240)
            self.assertTrue(ok, "generate_all_figures.generate_all() returned False")

            for fname, (pub_w, pub_h), min_ratio in EXPECTED_FIGURES:
                fpath = tmp_dir / fname
                self.assertTrue(fpath.exists(), f"Expected figure not generated: {fname}")
                self.assertGreater(fpath.stat().st_size, 50_000)
                with fpath.open("rb") as fh:
                    self.assertEqual(fh.read(8), PNG_MAGIC)
                with Image.open(fpath) as img:
                    self.assertEqual(img.format, "PNG")
                    self.assertGreaterEqual(img.width / img.height, min_ratio)
                    self.assertAlmostEqual(
                        img.width / img.height,
                        pub_w / pub_h,
                        places=2,
                    )


if __name__ == "__main__":
    unittest.main()
