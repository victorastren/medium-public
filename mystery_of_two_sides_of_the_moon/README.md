# Why Are the Two Sides of the Moon So Different?

This directory contains the standalone Python codebase, planetary remote-sensing and gravity datasets, physical heat-budget models, unit tests, and visualization suite supporting the article **Why Are the Two Sides of the Moon So Different? From ancient volcanic activity to the discovery of hidden radioactive heat sources**.

Combining global lunar observations from NASA's Lunar Reconnaissance Orbiter (LROC WAC & LOLA), Gravity Recovery and Interior Laboratory (GRAIL), and Lunar Prospector missions with subsurface thermal data from Apollo 15, Apollo 17, and the March 2025 **Blue Ghost** lunar lander ([Nagihara et al., 2025](https://doi.org/10.3847/PSJ/ae0465); [Nagihara et al., 2026](https://doi.org/10.1126/sciadv.aej4551)), the project reproduces the global geological dichotomy of the Moon, models early lunar magma ocean differentiation and asymmetric volcanism, and quantifies the evidence for hidden subcrustal radioactive heat sources beneath the lunar near side.

---

## 🗺️ Visual Architecture & Scientific Figures

The project provides reproducible scripts generating all six scientific figures:

### 1. [Lunar Surface Appearance and Topography](code/plot_lunar_hemispheric_dichotomy.py)
![Lunar Surface Appearance and Topography](images/fig01_lunar_surface_and_topography.png)
* **Global Surface & Topographic Dichotomy**: Compares orthographic projections of the lunar near side ($0^\circ\;\mathrm{lat}, 0^\circ\;\mathrm{lon}$) and far side ($0^\circ\;\mathrm{lat}, 180^\circ\;\mathrm{lon}$) across photometrically normalized LROC Wide Angle Camera imagery (Panel A, illustrating the $\sim 20\times$ larger mare basalt coverage on the near side; [Taguchi et al., 2017](https://doi.org/10.1002/2016JE005246)) and LOLA laser altimetry elevation relative to a $1,737.4\;\mathrm{km}$ reference sphere (Panel B, contrasting the elevated far-side highlands with the $\sim 2,400\;\mathrm{km}$ South Pole-Aitken impact basin).
* **Script**: `code/plot_lunar_hemispheric_dichotomy.py`

---

### 2. [Lunar Crustal Thickness and Thorium Abundance](code/plot_lunar_hemispheric_dichotomy.py)
![Lunar Crustal Thickness and Thorium Abundance](images/fig02_lunar_crust_and_thorium.png)
* **Crustal Architecture & Surface Radiogenic Distribution**: Synthesizes the GRAIL gravity-derived spherical-harmonic crustal thickness model of [Broquet, Maia, & Wieczorek (2025)](https://doi.org/10.1029/2025JE009139) up to degree and order $\ell_{\max} = 600$ ($40.0\;\mathrm{km}$ global mean; $\sim 30\;\mathrm{km}$ beneath Oceanus Procellarum vs. $\sim 70\;\mathrm{km}$ beneath parts of the far-side highlands, Panel A) alongside the $0.5^\circ \times 0.5^\circ$ Lunar Prospector Gamma-Ray Spectrometer surface thorium map ($5\text{–}12\;\mathrm{ppm}$ around Mare Imbrium vs. $< 2\;\mathrm{ppm}$ across most highlands, Panel B; [Lawrence et al., 2003](https://doi.org/10.1029/2003JE002050)).
* **Script**: `code/plot_lunar_hemispheric_dichotomy.py`

---

### 3. [Crystallization of the Lunar Magma Ocean](code/plot_lunar_magma_ocean_crystallization.py)
![Crystallization of the Lunar Magma Ocean](images/fig03_lunar_magma_ocean_crystallization.png)
* **Fractional Crystallization & KREEP Concentration**: Illustrates the four sequential stages of lunar differentiation from an initial global magma ocean ($\sim 4.5\;\mathrm{Ga}$, Panel A) through dense olivine/orthopyroxene mantle settling (Panel B), buoyant plagioclase flotation forming the primordial anorthositic crust (Panel C; [Borg & Carlson, 2023](https://doi.org/10.1146/annurev-earth-031621-060538)), and near-complete solidification at $\sim 4.43\;\mathrm{Ga}$ leaving a subcrustal KREEP-rich residual layer enriched in incompatible heat-producing elements ($^{40}\mathrm{K}$, $\mathrm{U}$, $\mathrm{Th}$; [Dauphas et al., 2025](https://doi.org/10.1073/pnas.2413802121), Panel D), paired with the idealized incompatible-element enrichment curve $C_{\mathrm{liquid}} / C_0 = 1 / (1 - f)$ (Panel E).
* **Script**: `code/plot_lunar_magma_ocean_crystallization.py`

---

### 4. [Physical Mechanisms of Asymmetric Lunar Volcanism](code/plot_asymmetric_lunar_volcanism.py)
![Physical Mechanisms of Asymmetric Lunar Volcanism](images/fig04_asymmetric_lunar_volcanism.png)
* **Magma Buoyancy, Solidus Crossing & Mantle Redistribution**: Quantifies the hydrostatic negative-buoyancy pressure deficit $\Delta P_b = (\rho_{\mathrm{magma}} - \rho_{\mathrm{crust}}) g h$ across thin near-side ($\sim 30\;\mathrm{km}$) and thick far-side ($\sim 70\;\mathrm{km}$) anorthositic crust (Panel A; [Wieczorek et al., 2001](<https://doi.org/10.1016/S0012-821X(00)00355-1>)), compares radiogenic temperature elevation and KREEP-induced solidus depression promoting partial melting $T > T_{\mathrm{solidus}}$ (Panel B; [Elardo et al., 2020](https://doi.org/10.1038/s41561-020-0559-4)), and depicts impact-induced solid-state mantle convection redistributing KREEP-rich material toward the near side after the South Pole-Aitken impact (Panel C; [Jones et al., 2022](https://doi.org/10.1126/sciadv.abm8475)).
* **Script**: `code/plot_asymmetric_lunar_volcanism.py`

---

### 5. [Measuring the Moon's Internal Heat](code/plot_lunar_heat_flow_measurements.py)
![Measuring the Moon's Internal Heat](images/fig05_lunar_heat_flow_measurements.png)
* **In Situ Lunar Heat-Flow Measurements**: Maps the Apollo 15 ($21 \pm 3\;\mathrm{mW\,m^{-2}}$), Apollo 17 ($16 \pm 2\;\mathrm{mW\,m^{-2}}$), and Blue Ghost ($14 \pm 2\;\mathrm{mW\,m^{-2}}$ at Mare Crisium) landing sites over the near-side Lunar Prospector thorium distribution and contiguous Procellarum KREEP Terrane contour (Panel A), diagrams the Blue Ghost **LISTER** pneumatic regolith probe and Fourier conduction law $q = k\,\frac{dT}{dz}$ in the presence of solar thermal waves (Panel B), and plots the complete 9-depth equilibrium regolith temperature and thermal conductivity profiles reported in Table 1 of [Nagihara et al. (2026)](https://doi.org/10.1126/sciadv.aej4551) (Panel C).
* **Script**: `code/plot_lunar_heat_flow_measurements.py`

---

### 6. [Evidence for Subcrustal Radioactive Enrichment](code/plot_subcrustal_radioactive_enrichment.py)
![Evidence for Subcrustal Radioactive Enrichment](images/fig06_subcrustal_radioactive_enrichment.png)
* **Lunar Heat-Budget Decomposition & Subcrustal KREEP Reservoir**: Presents the vertical steady-state heat balance $q = q_m + \int_0^h A(z)\,dz$ separating crustal radiogenic heating, background mantle flux, and inferred subcrustal enrichment (Panel A), compares reference model fluxes excluding subcrustal sources ($5\text{–}9\;\mathrm{mW\,m^{-2}}$ at Mare Crisium; $6\text{–}10\;\mathrm{mW\,m^{-2}}$ at Mare Serenitatis) against the observed $14 \pm 2$ and $16 \pm 2\;\mathrm{mW\,m^{-2}}$ surface fluxes (Panel B), and illustrates a proposed discontinuous subcrustal KREEP-rich reservoir extending eastward from Oceanus Procellarum beneath Mare Serenitatis and Mare Crisium (Panel C).
* **Script**: `code/plot_subcrustal_radioactive_enrichment.py`

---

## 🔬 Physical Formulations & Dataset Specifications

1. **Geodesy-Normalized Spherical Harmonic Synthesis** (`plot_lunar_hemispheric_dichotomy.py`):
   Evaluates real $4\pi$-normalized associated Legendre functions (`csphase = +1`, without Condon-Shortley phase) up to $\ell_{\max} = 600$ on a $0.25^\circ \times 0.25^\circ$ global grid from `Moon_CrustThickness_c40_rhoc2550-2850.sh`, verifying area-weighted global mean crustal thickness $\bar{h} = 40.000\;\mathrm{km}$ and caching results with SHA-256 provenance verification.
2. **Incompatible-Element Enrichment** (`plot_lunar_magma_ocean_crystallization.py`):
   Mass conservation in the perfectly incompatible limit ($D = 0$) gives $C_{\mathrm{liquid}}(f) / C_0 = 1 / (1 - f)$ for crystallized mass fraction $f \in [0, 1)$, yielding $2\times$ at $f = 0.50$, $4\times$ at $f = 0.75$, $10\times$ at $f = 0.90$, and $100\times$ at $f = 0.99$.
3. **Hydrostatic Magma Buoyancy Deficit** (`plot_asymmetric_lunar_volcanism.py`):
   For basaltic magma ascending through lower-density anorthositic crust ($\Delta\rho = \rho_{\mathrm{magma}} - \rho_{\mathrm{crust}} \approx 200\;\mathrm{kg\,m^{-3}}$, $g = 1.62\;\mathrm{m\,s^{-2}}$), the hydrostatic pressure deficit scales linearly with crustal thickness as $\Delta P_b = \Delta\rho\,g\,h$ ($9.72\;\mathrm{MPa}$ at $30\;\mathrm{km}$ vs. $22.68\;\mathrm{MPa}$ at $70\;\mathrm{km}$).
4. **Conductive Heat Transport & Crustal-Mantle Heat Balance** (`plot_lunar_heat_flow_measurements.py`, `plot_subcrustal_radioactive_enrichment.py`):

$$q = k \frac{dT}{dz} \qquad q = q_m + \int_0^h A(z)\,dz$$

   Combining background mantle heat flux ($4\text{–}7\;\mathrm{mW\,m^{-2}}$) with homogeneous basin-fill crustal radiogenic production ($1\text{–}2\;\mathrm{mW\,m^{-2}}$ across the $\sim 8\;\mathrm{km}$ Mare Crisium fill; $2\text{–}3\;\mathrm{mW\,m^{-2}}$ across the $\sim 10\;\mathrm{km}$ Mare Serenitatis fill) leaves an inferred subcrustal excess heat flux of $5\text{–}9\;\mathrm{mW\,m^{-2}}$ at Mare Crisium and $6\text{–}10\;\mathrm{mW\,m^{-2}}$ at Mare Serenitatis.

---

## 📁 Directory Structure

```text
mystery_of_two_sides_of_the_moon/
├── README.md                                     # Project documentation, figure gallery & bibliography
├── requirements.txt                              # Python package dependencies
├── data/                                         # Public spacecraft & geophysical datasets
│   ├── Moon_CrustThickness_c40_rhoc2550-2850.sh  # Broquet et al. (2025) GRAIL spherical-harmonic model
│   ├── broquet_readme.txt                        # Crustal model parameter metadata
│   ├── ldem_16.tif                               # LOLA 16 px/deg global lunar elevation DEM
│   ├── lroc_color_poles_4k.tif                   # LROC WAC global color mosaic (4096 x 2048)
│   └── thoriumhd.dat                             # Lunar Prospector 0.5 deg thorium abundance grid
├── images/                                       # Publication scientific figures (Figures 1–6)
│   ├── fig01_lunar_surface_and_topography.png
│   ├── fig02_lunar_crust_and_thorium.png
│   ├── fig03_lunar_magma_ocean_crystallization.png
│   ├── fig04_asymmetric_lunar_volcanism.png
│   ├── fig05_lunar_heat_flow_measurements.png
│   └── fig06_subcrustal_radioactive_enrichment.png
├── code/                                         # Dataset synthesis, physical models & plotting scripts
│   ├── generate_all_figures.py                   # Master batch runner for all 6 scientific figures
│   ├── plot_lunar_hemispheric_dichotomy.py       # Renders Figures 1 & 2
│   ├── plot_lunar_magma_ocean_crystallization.py # Renders Figure 3
│   ├── plot_asymmetric_lunar_volcanism.py        # Renders Figure 4
│   ├── plot_lunar_heat_flow_measurements.py      # Renders Figure 5
│   └── plot_subcrustal_radioactive_enrichment.py # Renders Figure 6
└── tests/                                        # Automated unit, dataset & figure-generation test suite
    ├── __init__.py
    └── test_figure_generation.py
```

---

## 💻 Installation & Dependencies

The codebase requires Python 3.10+ with standard scientific libraries:

```bash
# Navigate to the project directory
cd mystery_of_two_sides_of_the_moon

# Create and activate a clean virtual environment
python3 -m venv venv
source venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### Dependencies
* `numpy >= 2.0`: Spherical-harmonic synthesis, orthographic projection, and array operations
* `scipy >= 1.13`: Connected-component PKT contour extraction, Gaussian smoothing, and associated Legendre benchmarks
* `matplotlib >= 3.9`: Publication-grade scientific plotting and custom schematic rendering
* `pillow >= 10.0`: High-resolution GeoTIFF/TIFF ingestion and PNG verification
* `pytest >= 8.0`: Automated unit test execution (optional; standard library `unittest` is also supported)

---

## 🚀 Usage

### Generate All 6 Scientific Figures
To re-render Figures 1–6 into `images/` (synthesizing and caching the $0.25^\circ$ global GRAIL crustal grid on first run if absent):

```bash
python3 code/generate_all_figures.py
```

Or run each plotting script individually:

```bash
python3 code/plot_lunar_hemispheric_dichotomy.py
python3 code/plot_lunar_magma_ocean_crystallization.py
python3 code/plot_asymmetric_lunar_volcanism.py
python3 code/plot_lunar_heat_flow_measurements.py
python3 code/plot_subcrustal_radioactive_enrichment.py
```

---

## 🧪 Running the Test Suite

Run the complete test suite using either `unittest` or `pytest`:

```bash
# Using Python standard library unittest
python3 -m unittest discover -s tests -v

# Or using pytest
pytest tests/ -v
```

The test suite validates:
1. **Spherical Harmonic Synthesis & Cache Provenance**: Exact $4\pi$ geodesy normalization (`csphase = +1`) against closed-form analytical harmonics and independent `scipy.special.lpmv` evaluations up to degree 12, missing-file guards, and SHA-256 provenance invalidation of stale `.npz` caches.
2. **Orthographic Geometry & Global Samplers**: East-positive, north-upward orthographic projection coordinates, hidden-hemisphere rejection, periodic $\pm 180^\circ$ cylindrical bilinear interpolation, native $0.5^\circ$ thorium binning, and anti-aliased RGBA disk rendering.
3. **Planetary Dataset Physical Integrity**: Exact grid dimensions, finite-value checks, physical min/max bounds across LROC WAC, LOLA elevation, GRAIL crustal thickness ($40.000\;\mathrm{km}$ area-weighted global mean; $< 38\;\mathrm{km}$ in Oceanus Procellarum vs. $> 70\;\mathrm{km}$ in the far-side highlands), and Lunar Prospector thorium ($0.3\text{–}12.9\;\mathrm{ppm}$).
4. **Physical & Heat-Budget Models**: Incompatible-element enrichment $1/(1-f)$, hydrostatic magma buoyancy pressure deficits, contiguous PKT contour isolation, complete 9-depth LISTER Table 1 thermal data, Fourier heat conduction, and Mare Crisium / Mare Serenitatis heat-budget decompositions.
5. **Asset Dimensions, Bibliography Ordering & Isolated Figure Rendering**: Pixel dimensions and landscape aspect ratios of all 6 pre-rendered PNGs, chronological ordering of all 24 references and 2 further-reading items, and end-to-end rendering of all 6 figures into an isolated temporary directory.

---

## References & Further Reading

### References

1. **Langseth, M. G., Jr., Clark, S. P., Jr., Chute, J. L., Jr., Keihm, S. J., & Wechsler, A. E. (1972).** *Heat-Flow Experiment.* In Apollo 15 Preliminary Science Report, Section 11, NASA SP-289. [NASA Technical Reports Server](https://ntrs.nasa.gov/citations/19720015175)
2. **Langseth, M. G., Jr., Keihm, S. J., & Chute, J. L., Jr. (1973).** *Heat Flow Experiment.* In Apollo 17 Preliminary Science Report, Section 9, NASA SP-330. [NASA Technical Reports Server](https://ntrs.nasa.gov/citations/19740010326)
3. **Langseth, M. G., Keihm, S. J., & Peters, K. (1976).** *Revised lunar heat-flow values.* Proceedings of the 7th Lunar Science Conference, 3, 3143–3171. [NASA Technical Reports Server](https://ntrs.nasa.gov/citations/19770051977)
4. **Wieczorek, M. A., & Phillips, R. J. (2000).** *The “Procellarum KREEP Terrane”: Implications for mare volcanism and lunar evolution.* Journal of Geophysical Research: Planets, 105(E8), 20417–20430. [DOI: 10.1029/1999JE001092](https://doi.org/10.1029/1999JE001092)
5. **Wieczorek, M. A., Zuber, M. T., & Phillips, R. J. (2001).** *The role of magma buoyancy on the eruption of lunar basalts.* Earth and Planetary Science Letters, 185(1–2), 71–83. [DOI: 10.1016/S0012-821X(00)00355-1](<https://doi.org/10.1016/S0012-821X(00)00355-1>)
6. **Lawrence, D. J., Elphic, R. C., Feldman, W. C., Prettyman, T. H., Gasnault, O., & Maurice, S. (2003).** *Small-Area Thorium Features on the Lunar Surface.* Journal of Geophysical Research: Planets, 108(E9), 5102. [DOI: 10.1029/2003JE002050](https://doi.org/10.1029/2003JE002050) · [Lunar Prospector spectrometer data](https://pds-geosciences.wustl.edu/missions/lunarp/reduced_special.html)
7. **Canup, R. M. (2004).** *Dynamics of Lunar Formation.* Annual Review of Astronomy and Astrophysics, 42, 441–475. [DOI: 10.1146/annurev.astro.41.082201.113457](https://doi.org/10.1146/annurev.astro.41.082201.113457)
8. **Garrick-Bethell, I., & Zuber, M. T. (2009).** *Elliptical structure of the lunar South Pole–Aitken basin.* Icarus, 204(2), 399–408. [DOI: 10.1016/j.icarus.2009.05.032](https://doi.org/10.1016/j.icarus.2009.05.032)
9. **Wieczorek, M. A., et al. (2013).** *The Crust of the Moon as Seen by GRAIL.* Science, 339(6120), 671–675. [DOI: 10.1126/science.1231530](https://doi.org/10.1126/science.1231530) · [GRAIL Crustal Thickness Archive](https://doi.org/10.5281/zenodo.997347)
10. **Roy, A., Wright, J. T., & Sigurðsson, S. (2014).** *Earthshine on a Young Moon: Explaining the Lunar Farside Highlands.* The Astrophysical Journal Letters, 788(2), L42. [DOI: 10.1088/2041-8205/788/2/L42](https://doi.org/10.1088/2041-8205/788/2/L42)
11. **Taguchi, M., Morota, T., & Kato, S. (2017).** *Lateral Heterogeneity of Lunar Volcanic Activity According to Volumes of Mare Basalts in the Farside Basins.* Journal of Geophysical Research: Planets, 122(7), 1505–1521. [DOI: 10.1002/2016JE005246](https://doi.org/10.1002/2016JE005246)
12. **NASA Scientific Visualization Studio (2019).** *CGI Moon Kit.* [LROC imagery and LOLA elevation data](https://svs.gsfc.nasa.gov/4720/)
13. **Elardo, S. M., Laneuville, M., McCubbin, F. M., & Shearer, C. K. (2020).** *Early crust building enhanced on the Moon’s nearside by mantle melting-point depression.* Nature Geoscience, 13, 339–343. [DOI: 10.1038/s41561-020-0559-4](https://doi.org/10.1038/s41561-020-0559-4)
14. **Jones, M. J., et al. (2022).** *A South Pole–Aitken impact origin of the lunar compositional asymmetry.* Science Advances, 8(14), eabm8475. [DOI: 10.1126/sciadv.abm8475](https://doi.org/10.1126/sciadv.abm8475)
15. **Zhang, N., Ding, M., Zhu, M.-H., Li, H., Li, H., & Yue, Z. (2022).** *Lunar compositional asymmetry explained by mantle overturn following the South Pole–Aitken impact.* Nature Geoscience, 15, 37–41. [DOI: 10.1038/s41561-021-00872-4](https://doi.org/10.1038/s41561-021-00872-4)
16. **Borg, L. E., & Carlson, R. W. (2023).** *The Evolving Chronology of Moon Formation.* Annual Review of Earth and Planetary Sciences, 51, 25–52. [DOI: 10.1146/annurev-earth-031621-060538](https://doi.org/10.1146/annurev-earth-031621-060538)
17. **Kuskov, O. L., Kronrod, E. V., & Kronrod, V. A. (2024).** *Chemical Composition, Mineralogy, and Physical Properties of the Moon’s Mantle: A Review.* Geochemistry International, 62, 1227–1290. [DOI: 10.1134/S0016702924700733](https://doi.org/10.1134/S0016702924700733)
18. **Broquet, A., Maia, J., & Wieczorek, M. A. (2025).** *On the Crustal Architecture of the Terrestrial Planets.* Journal of Geophysical Research: Planets, 130, e2025JE009139. [DOI: 10.1029/2025JE009139](https://doi.org/10.1029/2025JE009139) · [Numerical data](https://doi.org/10.5281/zenodo.15181140)
19. **Dauphas, N., et al. (2025).** *Completion of lunar magma ocean solidification at 4.43 Ga.* Proceedings of the National Academy of Sciences, 122(2), e2413802121. [DOI: 10.1073/pnas.2413802121](https://doi.org/10.1073/pnas.2413802121)
20. **He, S., et al. (2025).** *A relatively cool lunar farside mantle inferred from Chang’e-6 basalts and remote sensing.* Nature Geoscience, 18(11), 1103–1108. [DOI: 10.1038/s41561-025-01815-z](https://doi.org/10.1038/s41561-025-01815-z)
21. **Nagihara, S., et al. (2025).** *The Lunar Instrumentation for Subsurface Thermal Exploration with Rapidity (LISTER) on Blue Ghost Mission 1 to Mare Crisium. I. Pneumatic Excavation of Regolith.* The Planetary Science Journal, 6(10), 232. [DOI: 10.3847/PSJ/ae0465](https://doi.org/10.3847/PSJ/ae0465)
22. **NASA (2025).** *First Photo of the Lunar Far Side.* NASA Science. [NASA Science](https://science.nasa.gov/resource/first-photo-of-the-lunar-far-side/)
23. **Park, R. S., et al. (2025).** *Thermal asymmetry in the Moon’s mantle inferred from monthly tidal response.* Nature, 641(8065), 1188–1192. [DOI: 10.1038/s41586-025-08949-5](https://doi.org/10.1038/s41586-025-08949-5)
24. **Nagihara, S., et al. (2026).** *Heat flow in Mare Crisium: The first robotic measurement on the Moon.* Science Advances, 12(48), eaej4551. [DOI: 10.1126/sciadv.aej4551](https://doi.org/10.1126/sciadv.aej4551)

### Further Reading

Selected studies on lunar laser altimetry and lunar far-side volcanism.

1. **Smith, D. E., et al. (2010).** *Initial Observations from the Lunar Orbiter Laser Altimeter (LOLA).* Geophysical Research Letters, 37, L18204. [DOI: 10.1029/2010GL043751](https://doi.org/10.1029/2010GL043751)
2. **Cui, Z., et al. (2024).** *A sample of the Moon’s far side retrieved by Chang’e-6 contains 2.83-billion-year-old basalt.* Science, 386(6728), 1395–1399. [DOI: 10.1126/science.adt1093](https://doi.org/10.1126/science.adt1093)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](../LICENSE) file for details.

