# What Does Our Galaxy Really Look Like?

This directory contains the reproducible Python codebase, curated observational catalogs and model parameters, precomputed numerical outputs, automated test suite, scientific figure scripts, and publication figures supporting the article **What Does Our Galaxy Really Look Like? What Gaia's latest observations tell us and what remains uncertain**.

This is a **preliminary companion release** preserving Experiments A–B9, the 11 publication figures (Figures 1–6), and supplementary scientific figures.

> **Note on included images:** This repository hosts the **11 publication scientific figures** (Figures 1, 2, 3A–B, 3C–D, 4A–B, 4C–D, 4E–F, 4G–H, 5A–B, 5C–D, 6) plus 2 supplementary Figure 6 outputs (see [Supplementary Figures](#supplementary-figures)). Non-scientific third-party editorial assets (such as the ESO/S. Brunier visible-light panorama) and raw downloaded arXiv PDF/tarball archives are intentionally excluded.

---

## Article Overview

The article asks to what extent recent **Gaia DR4** classical Cepheid observations and **far-side VLBI maser measurements** resolve long-standing disagreements about the Milky Way's spiral structure. Rather than refitting a new global model, it compares seven published spiral-arm prescriptions from six papers—spanning all five considered by [Gaia Collaboration et al. (2026, Figure 22)](https://arxiv.org/pdf/2612.03531v1#page=20) alongside [Reid et al. (2019)](https://doi.org/10.3847/1538-4357/ab4a11) and [Xu et al. (2023)](https://doi.org/10.3847/1538-4357/acc45c)—and tests how recalculated distances and newly measured masers affect model agreement.

### Key Findings
- **Complementary, uneven tracer coverage:** About 74% of the 219 compiled masers lie in the first Galactic quadrant (Q1 = 161), whereas young classical Cepheids provide dense coverage in Q4 (315 DR4-recalculated stars vs. only 7 masers).
- **Reddening-dependent distance shifts:** Recalculating distances for 789 matched classical Cepheids using the Gaia DR4 luminosity calibration shifts distances upward by a median of **+10.5%** relative to [Skowron et al. (2025)](https://doi.org/10.3847/1538-4365/adc3f3), with dispersion increasing strongly at higher color excess.
- **Gaia DR4 sample limitations:** Of the 983 young classical Cepheids selected from Skowron et al. (2025), 886 were cross-matched with Gaia DR4 and 789 satisfied the criteria for the paired distance comparison. Their distances were recalculated using Gaia DR4 photometry and the published period–Wesenheit–metallicity calibration. This reconstructed sample is not equivalent to the Gaia Collaboration's sample of 3,588 high-reliability classical Cepheids. The complete supplementary catalogs required to reproduce that selection were unavailable at the time of the analysis.
- **Common-domain comparisons:** The seven primary spiral-arm prescriptions cover different Galactic regions and have different total fitted arm lengths. Only 14 Cepheids in the 10–20 kpc Galactocentric interval lie within the fitting domains of all seven models. Consequently, the main quantitative comparisons use larger samples within the common fitting domains of selected subsets of models, rather than constructing a global ranking across unequal observational domains.
- **Outer-disk spiral geometry:** For the same 53 Cepheids within the common fitting domains of the three models, selected at Galactocentric radii of 10–20 kpc using Skowron's distances, Gaia DR4 recalculations yield median nearest-arm distances of **585 pc** for [Drimmel et al. (2025)](https://doi.org/10.1051/0004-6361/202451100) (Skowron: 730 pc), **964 pc** for the combined-tracer model of [Hou & Han (2014)](https://doi.org/10.1051/0004-6361/201424039) (Skowron: 938 pc), and **1,477 pc** for their H II region model (Skowron: 1,433 pc). The median individual changes and their 95% paired bootstrap confidence intervals are **−24.7 pc** `[−92.5, +49.1]`, **+138.4 pc** `[+40.9, +657.4]`, and **+122.0 pc** `[+26.6, +628.4]`, respectively. These results favor Drimmel's more open spiral geometry in this region, but its improvement remains statistically inconclusive. Overlap with Drimmel's original fitting sample also limits the independence of the comparison.
- **Global connectivity remains open:** Across 515 Cepheids in the common fitting domains of Reid (2019) and Xu (2023), Xu's segments remain closer under both calibrations, but differences in total fitted arm length (`~117 kpc` vs. `~68 kpc`) prevent a decisive morphological verdict.
- **Far-side maser constraints:** The expanded 219-source maser catalog raises the count of estimated positions within 3 kpc of Xu's extrapolated Perseus–Sagittarius junction from 1 to 9, with 2 within 2 kpc and 0 within 1 kpc—improving coverage without conclusively confirming the connection.

### Publication Figures & Generating Scripts

| Figure | Description | Script |
|---|---|---|
| **Figure 1** | [Schematic edge-on structure of the Milky Way](images/fig01_milky_way_structure.png) | `generate_fig01_milky_way_structure.py` |
| **Figure 2** | [Two complementary methods for determining stellar distances](images/fig02_stellar_distance_methods.png) | `generate_fig02_stellar_distance_methods.py` |
| **Figure 3 (A–B)** | [Spatial coverage of masers and classical Cepheids](images/fig03_ab_spatial_coverage.png) | `generate_fig03_dr4_comparison.py` |
| **Figure 3 (C–D)** | [Comparison of Cepheid distance estimates from Skowron (2025) and Gaia DR4](images/fig03_cd_catalog_comparison.png) | `generate_fig03_dr4_comparison.py` |
| **Figure 4 (A–B)** | [Competing global spiral-arm networks (Reid 2019 & Xu 2023)](images/fig04_ab_spiral_arm_networks.png) | `generate_fig04_spiral_arm_models.py` |
| **Figure 4 (C–D)** | [Cepheid constraints (Drimmel 2025) and three-model comparison](images/fig04_cd_spiral_arm_comparison.png) | `generate_fig04_spiral_arm_models.py` |
| **Figure 4 (E–F)** | [Spiral structure traced by Galactic gas (Levine 2006 & Sun 2024)](images/fig04_ef_gas_spiral_arm_models.png) | `generate_fig04_spiral_arm_models.py` |
| **Figure 4 (G–H)** | [Spiral structure inferred from multiple tracers (Hou & Han 2014)](images/fig04_gh_multi_tracer_spiral_arm_models.png) | `generate_fig04_spiral_arm_models.py` |
| **Figure 5 (A–B)** | [Competing interpretations of spiral structure in the outer Galaxy](images/fig05_ab_outer_disk_geometry.png) | `generate_fig05_gaia_dr4_tests.py` |
| **Figure 5 (C–D)** | [Impact of Gaia DR4 on model agreement](images/fig05_cd_model_distance_comparison.png) | `generate_fig05_gaia_dr4_tests.py` |
| **Figure 6** | [Testing the proposed Perseus–Sagittarius connection](images/fig06_a_far_side_maser_geometry.png) | `generate_fig06_far_side_masers.py` |

### Supplementary Figures

The Figure 6 generation script (`generate_fig06_far_side_masers.py`) also produces two supplementary PNGs preserved in `images/`, alongside experiment-level diagnostic figures:

- **Figure 6 (B):** [images/fig06_b_junction_coverage.png](images/fig06_b_junction_coverage.png) — Grouped bar chart of cumulative maser counts within 1, 2, and 3 kpc of the proposed Perseus–Sagittarius junction (`0/0/1`, `0/2/6`, `0/2/9`).
- **Combined Figure 6:** [images/fig06_far_side_maser_constraints.png](images/fig06_far_side_maser_constraints.png) — Vertically stacked composite combining Figure 6 (A) and Figure 6 (B).
- **Experiment B7–B9 diagnostic figures:** archived under [outputs/experiment_b7/figures/](outputs/experiment_b7/figures/), [outputs/experiment_b8/figures/](outputs/experiment_b8/figures/), and [outputs/experiment_b9/figures/](outputs/experiment_b9/figures/) (with earlier stage diagnostics under `outputs/experiment_a/figures/`, `outputs/experiment_a7/figures/`, `outputs/experiment_b/figures/`, `outputs/experiment_b5/figures/`, and `outputs/experiment_b6/figures/`).

---

## Data and Provenance

All derived CSV/TSV/YAML catalogs, Gaia DR4 cross-match extracts, BeSSeL BDC v2.4 arm loci, Xu (2023) vector path extracts, pinned `SpiralMap` reference files, and the extracted Gaia DR4 Figure 22 RGB raster (`page20_img-000.png`) needed to reproduce the figures, experiments, and unit tests are bundled under `data/`. See the formal numbered [Data Sources](#data-sources) list at the end of this README for full bibliographic URLs and VizieR identifiers.

| Directory | Contents | Role |
|---|---|---|
| `data/catalogs/` | `skowron2025_cepheids.tsv`, `xu2023_masers.tsv` | Baseline Cepheid and maser catalogs |
| `data/gaia_dr4/` | ADQL queries, PWZ calibration YAML, `vari_cepheid_joined.csv`, `dr3_neighbourhood.csv`, validated cross-match | Experiment B6 distance recalculation |
| `data/far_side_masers/` | `lin_2026_new_masers.csv`, `lin_2026_far_side_compilation.csv`, provenance | Experiment B5 expanded 219-maser catalog |
| `data/global_networks/` | Harmonized R19/X23 global segments, BDC v2.4 files, `Spiral_arms.svg` | Experiment A7 global spiral networks |
| `data/models/` | Fitted spiral-arm parameter tables (R19, X23, D25) | Experiments A, A7, B–B9 |
| `data/experiment_b7/` | Processed segments/domains/parameters, provenance, pinned `SpiralMap` code | Experiment B7 (7 primary models) |
| `data/experiment_b8/` | Extended model parameters/domains, `spiralmap_maps/`, SHA-256 baseline manifest | Experiment B8 (10 primary + 4 variants + 3 historical) |
| `data/experiment_b9/` | Independent geometry/parameter tables, `fig22_digitized_curves.csv`, `page20_img-000.png` | Experiment B9 validation & Gaia Figure 22 digitization |

*Maser catalog identifiers:* The expanded catalog contains 219 entries with 218 unique normalized identifiers. Two entries inherited from Xu et al. (2023), `NGC281` and `NGC281W`, share the identifier `G123.06-06.30` but correspond to distinct catalog positions and parallax measurements. Both original entries are retained.

*Note on excluded raw archives:* Third-party downloaded arXiv PDFs and `.tar.gz`/`.bin` source bundles are not redistributed here. Retrieval scripts (`scripts/fetch_gaia_dr4_b6.py`, `scripts/fetch_experiment_b7.py`, `scripts/fetch_experiment_b8.py`, `scripts/fetch_experiment_b9.py`) are provided for reference, but see the manifest warning under [Reproducibility](#reproducibility) before executing `fetch_experiment_b9.py`.

---

## Experiments and Scientific Results

Each experiment is preserved as an independent, non-regressing stage under `outputs/` with tabular CSVs, diagnostic figures, provenance JSON, and Markdown reports:

| Experiment | Focus | Key Results | Summary Report |
|---|---|---|---|
| **A** | Baseline spiral-arm geometry (`R19`, `X23`, `D25`) | Analytical pitch-angle, tangency, arc-length, and R19/X23 intersection verification | [outputs/experiment_a/summary.md](outputs/experiment_a/summary.md) |
| **A7** | Global spiral-arm networks | Heliocentric-preserving harmonization (`R_☉ = 8.122 kpc`), R19/X23 extended connections, nominal Perseus–Sagittarius junction at `(2.243, −5.516) kpc` | [outputs/experiment_a7/summary.md](outputs/experiment_a7/summary.md) |
| **B** | Baseline Cepheid–model comparison | Skowron (2025) quadrant coverage and nearest-arm comparison | [outputs/experiment_b/summary.md](outputs/experiment_b/summary.md) |
| **B5** | Far-side masers ([Lin et al., 2026b](https://doi.org/10.3847/1538-4365/aead92)) | Deduplicated 219-maser catalog; cumulative counts near proposed junction: `0/0/1` (`Xu 204`) → `0/2/6` (`+Lin 212`) → `0/2/9` (`Expanded 219`) within `1/2/3 kpc` | [outputs/experiment_b5/summary.md](outputs/experiment_b5/summary.md) |
| **B6** | Gaia DR4 Cepheid distance recalculation | `N = 789` matched young Cepheids; median relative shift `+10.5%`, median planar shift `0.62 kpc` | [outputs/experiment_b6/summary.md](outputs/experiment_b6/summary.md) |
| **B7** | Seven-model comparison (Gaia 5 + R19 + X23) | Fair common-sample outer-disk test (`N = 53`), Reid vs. Xu (`N = 515`), coordinate-frame sensitivity | [outputs/experiment_b7/summary.md](outputs/experiment_b7/summary.md) |
| **B8** | Extended literature audit & additional models | 10 primary models (7 B7 models plus `TC93`, `CG21`, and `L26_NEW`), 4 Lin (2026a) age-dependent variants, and 3 historical or supplementary benchmarks (`V95`, `D00_NIR`, `LEM22`). | [outputs/experiment_b8/summary.md](outputs/experiment_b8/summary.md) |
| **B9** | Independent validation & Gaia Figure 22 audit | 138/138 independent validation checks passed. Independently reconstructed models agree with B7/B8 to within 0.03 pc for Hou & Han, Sun, and Drimmel, with a 3.6 pc difference for Levine attributable to the radial fitting boundary. Digitization of all 22 spiral-arm curves in Gaia DR4 Figure 22 quantifies the effects of alternative parameterizations and extrapolation beyond published fitting intervals. | [outputs/experiment_b9/summary.md](outputs/experiment_b9/summary.md) |

---

## Sensitivity Analysis

### Comparison with Gaia DR4 Figure 22

Experiment B9 independently reconstructed the published spiral-arm prescriptions and compared them with the curves illustrated in [Gaia Collaboration et al. (2026), Figure 22](https://arxiv.org/pdf/2612.03531v1#page=20).

Within digitization uncertainties (`σ_r = 0.070–0.079 kpc`), all 22 extracted curves are consistent with constant-pitch logarithmic spirals extending across a wider azimuthal range than the original published fitting intervals in several models. These differences affect the inferred agreement between models and Cepheid observations.

For the common sample of 53 outer-disk Cepheids (`R_GC ∈ [10, 20] kpc`, selected using Skowron's distances), the median individual changes in nearest-arm distances (`Δr_i = r_DR4 − r_Skowron`) are:

| Model | Original published prescriptions | Digitized Gaia Figure 22 curves |
|---|---|---|
| Drimmel et al. (2025) | −24.7 pc | +11.3 pc |
| Hou & Han (2014), H II regions | +122.0 pc | −45.5 pc |
| Hou & Han (2014), combined tracers | +138.4 pc | −24.1 pc |

The reversal of these point estimates reflects the combined effects of different mathematical parameterizations and spatial extrapolations. All three 95% paired bootstrap confidence intervals obtained using the digitized Gaia Figure 22 curves include zero. Comparisons using the original published prescriptions and their tested variants preserve the conclusions presented in the article.

One discrepancy remains unresolved: an approximately 0.50 kpc radial offset in the Scutum–Centaurus arm of Drimmel et al. (2025) as illustrated in Gaia Figure 22. Resolving its origin would require access to the original plotting implementation.

Neither Reid et al. (2019) nor Xu et al. (2023) appears in Gaia Figure 22; their common-domain comparison (`N = 515`) is unaffected.

### Detailed Reports

- [Executive summary](outputs/experiment_b9/summary.md)
- [Independent model validation](outputs/experiment_b9/validation_report.md)
- [Comparison with Gaia Figure 22](outputs/experiment_b9/fig22_comparison_report.md)
- [Scientific impact on Experiments B7 and B8](outputs/experiment_b9/scientific_impact_report.md)
- [Non-regression and baseline integrity](outputs/experiment_b9/non_regression_report.md)

---

## Reproducibility

### Directory Structure

```text
what_does_our_galaxy_look_like/
├── README.md                                 # Project documentation, results & bibliography
├── pyproject.toml                            # Package metadata (milky-way-spiral-structure)
├── requirements.txt                          # Python dependencies
├── src/milky_way_spiral_structure/           # Core geometry, catalogs, models & B5–B9 modules
├── scripts/                                  # Experiment runners (run_experiment_*.py) & fetchers
├── data/                                     # Curated catalogs, model parameters & Gaia DR4 extracts
├── outputs/                                  # Precomputed tables, reports, provenance & diagnostic plots
├── images/                                   # 11 publication PNGs + 2 supplementary Figure 6 PNGs
├── tests/                                    # Unit, regression & public-asset verification tests
└── generate_fig*.py                          # 6 standalone figure-generation scripts
```

### Installation

Requires **Python 3.10+**:

```bash
cd what_does_our_galaxy_look_like
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

*Optional dependencies:* `pytest` is **not** included in `requirements.txt`; install it separately via `pip install -e ".[dev]"` (or use Python's built-in `unittest` runner below). Optional `astropy>=5.3` is declared under `[astronomy]` in `pyproject.toml`.

### Regenerating All Publication Figures

All precomputed inputs are bundled under `outputs/` and `data/`, so every figure script runs standalone without downloading additional data:

```bash
for script in \
  generate_fig01_milky_way_structure.py \
  generate_fig02_stellar_distance_methods.py \
  generate_fig03_dr4_comparison.py \
  generate_fig04_spiral_arm_models.py \
  generate_fig05_gaia_dr4_tests.py \
  generate_fig06_far_side_masers.py
do
  python3 "$script"
done
```

### Rerunning Experiments

Run numerical experiments inside a **disposable copy** of this directory if you want to preserve the archived outputs and historical provenance manifests unchanged:

```bash
python3 scripts/run_experiment_a.py
python3 scripts/run_experiment_a7.py
python3 scripts/run_experiment_b.py
python3 scripts/run_experiment_b5.py
python3 scripts/run_experiment_b6.py
python3 scripts/run_experiment_b7.py
python3 scripts/run_experiment_b8.py
python3 scripts/run_experiment_b9.py
```

> **Manifest warning:** `scripts/fetch_experiment_b9.py` rebuilds `data/experiment_b9/baseline_sha256_manifest.json` when invoked. Do **not** run `fetch_experiment_b9.py` directly inside this directory if you wish to preserve the archived development-stage manifest; run fetch scripts only in a disposable working copy.

### Historical Validation and Public-Release Integrity

The original experiment reports and SHA-256 manifests (`data/experiment_b8/baseline_sha256_manifest.json` with 296 entries and `data/experiment_b9/baseline_sha256_manifest.json` with 429 entries) document the development-stage validation of the numerical experiments. The public companion release intentionally excludes selected third-party raw archives (arXiv PDFs and source tarballs) and private editorial files (`article.md`, compiled drafts). Historical manifest checks and public-release asset checks are consequently distinct from numerical non-regression tests.

### Running the Test Suite

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

or with optional `pytest`:

```bash
pytest -q
```

---

## References

1. **Alexander, S. (1852).** *On the origin of the forms and the present condition of some of the clusters of stars, and several of the nebulae.* The Astronomical Journal, 2, 97–103. [DOI: 10.1086/100231](https://doi.org/10.1086/100231)
2. **Bailer-Jones, C. A. L. (2015).** *Estimating distances from parallaxes.* Publications of the Astronomical Society of the Pacific, 127(956), 994–1009. [DOI: 10.1086/683116](https://doi.org/10.1086/683116)
3. **Bhardwaj, A., Marconi, M., Rejkuba, M., et al. (2023).** *Precise empirical determination of metallicity dependence of near-infrared period–luminosity relations for RR Lyrae variables.* The Astrophysical Journal Letters, 944, L51. [DOI: 10.3847/2041-8213/acba7f](https://doi.org/10.3847/2041-8213/acba7f)
4. **Breuval, L., Riess, A. G., Kervella, P., Anderson, R. I., & Romaniello, M. (2022).** *An improved calibration of the wavelength dependence of metallicity on the Cepheid Leavitt law.* The Astrophysical Journal, 939, 89. [DOI: 10.3847/1538-4357/ac97e2](https://doi.org/10.3847/1538-4357/ac97e2)
5. **Drimmel, R. (2000).** *Evidence for a two-armed spiral in the Milky Way.* Astronomy & Astrophysics, 358, L13–L16. [arXiv:astro-ph/0005241](https://arxiv.org/abs/astro-ph/0005241)
6. **Drimmel, R., Khanna, S., Poggio, E., & Skowron, D. M. (2025).** *The Milky Way as seen by classical Cepheids. II. Spiral structure.* Astronomy & Astrophysics, 698, A230. [DOI: 10.1051/0004-6361/202451100](https://doi.org/10.1051/0004-6361/202451100)
7. **European Space Agency (2026, December 2).** *Gaia unveils two-billion-star map of our galaxy and beyond.* [ESA article](https://www.esa.int/articles/about-us/directorates/science/gaia/gaia-unveils-two-billion-star-map-of-our-galaxy-and-beyond)
8. **European Space Agency (2026, December 2).** *The Milky Way galaxy and its neighbours (face-on).* [ESA visualization](https://www.esa.int/media/about-us/directorates/science/gaia/the-milky-way-galaxy-and-its-neighbours-face-on). Credits: ESA/Gaia/DPAC. Acknowledgment: Stefan Payne-Wardenaar.
9. **Gaia Collaboration, Drimmel, R., Romero-Gómez, M., Chemin, L., et al. (2023).** *Gaia Data Release 3: Mapping the asymmetric disc of the Milky Way.* Astronomy & Astrophysics, 674, A37. [DOI: 10.1051/0004-6361/202243797](https://doi.org/10.1051/0004-6361/202243797)
10. **Gaia Collaboration, Clementini, G., Garofalo, A., Ripepi, V., et al. (2026).** *Gaia Data Release 4: Classical pulsating stars, a gold mine for exploring the Milky Way in Space and Time.* arXiv preprint, [arXiv:2612.03531](https://arxiv.org/abs/2612.03531). See notably [Section 4.3.1 (p. 19)](https://arxiv.org/pdf/2612.03531v1#page=19) and [Figure 22 (p. 20)](https://arxiv.org/pdf/2612.03531v1#page=20) for the comparison of Galactic spiral-arm models.
11. **Gingerich, O. (1985).** *The discovery of the spiral arms of the Milky Way.* In *The Milky Way Galaxy*, IAU Symposium, 106, 59–70. [DOI: 10.1017/S0074180900242095](https://doi.org/10.1017/S0074180900242095)
12. **GRAVITY Collaboration (2019).** *A geometric distance measurement to the Galactic center black hole with 0.3% uncertainty.* Astronomy & Astrophysics, 625, L10. [DOI: 10.1051/0004-6361/201935656](https://doi.org/10.1051/0004-6361/201935656)
13. **Herschel, W. (1785).** *On the construction of the heavens.* Philosophical Transactions of the Royal Society of London, 75, 213–266. Presented to the Royal Society on February 3, 1785. [DOI: 10.1098/rstl.1785.0012](https://doi.org/10.1098/rstl.1785.0012) · [Original manuscript (Royal Society Archives)](https://makingscience.royalsociety.org/items/l-and-p_8_130/paper-on-the-construction-of-the-heavens-by-william-herschel) · [Original reconstruction of the Milky Way (Plate 8, Figure 4)](https://pictures.royalsociety.org/image-rs-9810)
14. **Hou, L. G., & Han, J. L. (2014).** *The observed spiral structure of the Milky Way.* Astronomy & Astrophysics, 569, A125. [DOI: 10.1051/0004-6361/201424039](https://doi.org/10.1051/0004-6361/201424039)
15. **Kapteyn, J. C. (1922).** *First attempt at a theory of the arrangement and motion of the sidereal system.* The Astrophysical Journal, 55, 302–328. [DOI: 10.1086/142670](https://doi.org/10.1086/142670) · [Original publication (NASA ADS)](https://articles.adsabs.harvard.edu/pdf/1922ApJ....55..302K)
16. **Khoperskov, S., Kordopatis, G., van de Ven, G., & Steinmetz, M. (2026).** *A joint dynamical solution for the Galactic potential, bar pattern speed and solar parameters from Gaia DR4.* arXiv preprint, [arXiv:2612.26826](https://arxiv.org/abs/2612.26826).
17. **Leavitt, H. S., & Pickering, E. C. (1912).** *Periods of 25 variable stars in the Small Magellanic Cloud.* Harvard College Observatory Circular, 173, 1–3. [Original publication (NASA ADS)](https://articles.adsabs.harvard.edu/pdf/1912HarCi.173....1L)
18. **Levine, E. S., Blitz, L., & Heiles, C. (2006).** *The spiral structure of the outer Milky Way in hydrogen.* Science, 312(5781), 1773–1777. [DOI: 10.1126/science.1128455](https://doi.org/10.1126/science.1128455)
19. **Lin, Z. H., Hao, C. J., Liu, D. J., Li, Y. J., et al. (2026a).** *Large-scale spiral structure of the Milky Way traced by young classical Cepheids.* The Astrophysical Journal Letters, 1009, L33. [DOI: 10.3847/2041-8213/aea61c](https://doi.org/10.3847/2041-8213/aea61c)
20. **Lin, Z. H., Xu, Y., Reid, M., Li, J. J., & Bian, S. B. (2026b).** *Trigonometric parallaxes of maser sources toward the far side of the Milky Way.* The Astrophysical Journal Supplement Series, 287, 31. [DOI: 10.3847/1538-4365/aead92](https://doi.org/10.3847/1538-4365/aead92)
21. **Poggio, E., Drimmel, R., Cantat-Gaudin, T., et al. (2021).** *Galactic spiral structure revealed by Gaia EDR3.* Astronomy & Astrophysics, 651, A104. [DOI: 10.1051/0004-6361/202140687](https://doi.org/10.1051/0004-6361/202140687)
22. **Prusty, A. K., & Khanna, S. (2025).** *SpiralMap: A Python library of the Milky Way's spiral arms.* arXiv preprint, [arXiv:2506.11383](https://arxiv.org/abs/2506.11383), revised March 2026.
23. **Reid, M. J., Menten, K. M., Brunthaler, A., et al. (2019).** *Trigonometric parallaxes of high-mass star-forming regions: Our view of the Milky Way.* The Astrophysical Journal, 885, 131. [DOI: 10.3847/1538-4357/ab4a11](https://doi.org/10.3847/1538-4357/ab4a11)
24. **Skowron, D. M., Drimmel, R., Khanna, S., Spagna, A., Poggio, E., & Ramos, P. (2025).** *The Milky Way as seen by classical Cepheids. I. Distances based on mid-infrared photometry.* The Astrophysical Journal Supplement Series, 278, 57. [DOI: 10.3847/1538-4365/adc3f3](https://doi.org/10.3847/1538-4365/adc3f3)
25. **Sun, Y., Yang, J., Zhang, S., Yan, Q. Z., Su, Y., et al. (2024).** *A new view of the spiral structure of the northern outer Milky Way in carbon monoxide.* The Astrophysical Journal Letters, 977, L35. [DOI: 10.3847/2041-8213/ad9605](https://doi.org/10.3847/2041-8213/ad9605)
26. **Xu, Y., Hao, C. J., Liu, D. J., et al. (2023).** *What does the Milky Way look like?* The Astrophysical Journal, 947, 54. [DOI: 10.3847/1538-4357/acc45c](https://doi.org/10.3847/1538-4357/acc45c)

## Extended Bibliography

The following publications complement the references listed in the article, providing additional perspectives on Galactic spiral structure, alternative spiral-arm models, and complementary observational constraints. Some of these models were considered in the supplementary numerical experiments.

1. **Bian, S. B., Wu, Y. W., Xu, Y., et al. (2024).** *On the structure of the Sagittarius spiral arm in the inner Milky Way.* The Astronomical Journal, 167, 267. [DOI: 10.3847/1538-3881/ad4030](https://doi.org/10.3847/1538-3881/ad4030)
2. **Castro-Ginard, A., et al. (2021).** *Milky Way spiral arms from open clusters in Gaia EDR3.* Astronomy & Astrophysics, 652, A162. [DOI: 10.1051/0004-6361/202039751](https://doi.org/10.1051/0004-6361/202039751)
3. **Hyland, L. J., Reid, M. J., Ellingsen, S. P., et al. (2026).** *An updated model for the Perseus spiral arm from trigonometric parallax and 3D kinematic distances of distant massive stars.* The Astrophysical Journal, 1004, 209. [DOI: 10.3847/1538-4357/ae64f5](https://doi.org/10.3847/1538-4357/ae64f5)
4. **Lemasle, B., Lala, H. N., Kovtyukh, V., et al. (2022).** *Tracing the Milky Way warp and spiral arms with classical Cepheids.* Astronomy & Astrophysics, 668, A40. [DOI: 10.1051/0004-6361/202243273](https://doi.org/10.1051/0004-6361/202243273)
5. **Poggio, E., Drimmel, R., Khanna, S., Andrae, R., & Lattanzi, M. G. (2026).** *The flare and spiral structure of the Milky Way's disk as traced by young giant stars.* The Astrophysical Journal, 1010, 158. [DOI: 10.3847/1538-4357/aea55f](https://doi.org/10.3847/1538-4357/aea55f)
6. **Taylor, J. H., & Cordes, J. M. (1993).** *Pulsar distances and the Galactic distribution of free electrons.* The Astrophysical Journal, 411, 674. [DOI: 10.1086/172870](https://doi.org/10.1086/172870)
7. **Vallée, J. P. (1995).** *The Milky Way's spiral arms traced by magnetic fields, dust, gas, and stars.* The Astrophysical Journal, 454, 119. [DOI: 10.1086/176470](https://doi.org/10.1086/176470)

## Further Reading

1. **Trentin, E., Catanzaro, G., Ripepi, V., et al. (2026).** *Cepheid Metallicity in the Leavitt Law (C-MetaLL) survey: VIII. Spectroscopic detection of rare earth dysprosium, erbium, lutetium, and thorium in classical Cepheids.* Astronomy & Astrophysics, 707, A142. [arXiv:2511.04269](https://arxiv.org/abs/2511.04269). See Figures 7 and 8 for the discussion of alternative interpretations of Galactic spiral structure.

## Data Sources

1. **Xu et al. (2023).** *Astrometric parameters of masers associated with high-mass star-forming regions.* [VizieR catalog J/ApJ/947/54](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=J%2FApJ%2F947%2F54).
2. **Skowron et al. (2025).** *Classical Cepheid distance catalog.* [VizieR catalog J/ApJS/278/57](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=J%2FApJS%2F278%2F57).
3. **Reid et al. (2019).** *BeSSeL Survey Bayesian Distance Calculator (version 2.4) spiral-arm loci.* Used to reconstruct the extended global network in Figure 4A; referenced in Appendix A of [Reid et al. (2019)](https://doi.org/10.3847/1538-4357/ab4a11) and archived in [BD_wrapper (BDC v2.4)](https://github.com/mriener/BD_wrapper/tree/master/BDC/v2.4).
4. **Lin et al. (2026b).** *Astrometric measurements and supplementary compilation of far-side masers.* Tables 1, 2, A2, and B1; used in Figures 3 and 6. [arXiv:2609.34219](https://arxiv.org/abs/2609.34219).
5. **ESA Gaia Archive (Gaia DR4).** *Tables `gaiadr4.vari_cepheid`, `gaiadr4.gaia_source`, and `gaiadr4.dr3_neighbourhood`.* Used for the cross-match and classical Cepheid distance recalculation underlying Figures 3 and 5. [Gaia Archive](https://gea.esac.esa.int/archive/) · [DR4 Documentation](https://gea.esac.esa.int/archive/documentation/GDR4/).
6. **Published spiral-arm parameters.** Numerical parameters and fitting intervals used to reconstruct the spiral-arm models and perform the comparisons in Figures 4 and 5: [Levine et al. (2006)](https://arxiv.org/abs/astro-ph/0605728), Table 1 · [Hou & Han (2014)](https://arxiv.org/abs/1407.7331), Table 4 · [Reid et al. (2019)](https://arxiv.org/abs/1910.03357), Table 2 · [Xu et al. (2023)](https://arxiv.org/abs/2304.10690), Table 2 and published spiral-arm loci · [Sun et al. (2024)](https://arxiv.org/abs/2411.11220), Table 1 (Model 2, sample b) · [Drimmel et al. (2025)](https://arxiv.org/abs/2406.09127), Table 2.
7. **SpiralMap (Prusty & Khanna, 2025).** Published spiral-arm implementations used to cross-check model parameters and compare our reconstructions with those considered by the Gaia Collaboration. [GitHub repository, version used](https://github.com/Abhaypru/SpiralMap/tree/3f0c3aa05bb9023cbeca1fb56f42a8a857bf4e66).

---

## License

The original Python code developed for this project is licensed under the MIT License - see the [LICENSE](../LICENSE) file for details.

Third-party catalogs, software, published model materials, and extracted reference figures remain subject to their respective source licenses and usage conditions. See the [Data Sources](#data-sources) and provenance documentation for attribution and retrieval information.
