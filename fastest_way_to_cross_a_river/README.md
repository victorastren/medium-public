# What Is the Fastest Way to Cross a River?

This directory contains the reproducible Python codebase, precomputed numerical outputs, automated test suite, scientific figure scripts, and publication figures supporting the article **What Is the Fastest Way to Cross a River? From elementary geometry to the calculus of variations and optimal control theory**.

The project develops a hierarchy of navigation models of increasing physical and mathematical complexity, spanning still water and uniform currents, nonuniform longitudinal shear flows (calculus of variations), two-dimensional vortical currents (Pontryagin's maximum principle and Zermelo's navigation equation), and Newtonian point-mass boat dynamics (direct collocation). It evaluates these models against October 2010 acoustic Doppler current profiler (ADCP) velocity measurements on the Rhône at Pyrimont ([Pobanz et al., 2011](https://gdh-hydrometrie.org/wp-content/uploads/2020/03/Intercomparaison_ADCP_GE2010_v6-en_def.pdf); [Despax et al., 2022](https://doi.org/10.5281/zenodo.7142646)).

> **Note on included images:** This repository hosts the **18 scientific figures** (Figures 3–11, 13.1–13.2, P1–P5) and **42 rendered equation PNGs** (`images/math/`). Non-scientific editorial/archival assets used in the article (the AI-generated cover image, Figure 1 locator map, Figure 2 campaign illustration, and Figure 12 Zermelo / *Graf Zeppelin* historical portrait row) are intentionally excluded.

---

## 📊 Scientific Figures & Generating Scripts

### Uniform & Nonuniform Longitudinal Currents (Figures 3–11)

| Figure | Description | Script |
|---|---|---|
| **Figure 3** | [Crossing in still water and in a uniform longitudinal current](images/river_crossing_uniform_current_geometry.png) | `generate_figure3_uniform_current_geometry.py` |
| **Figure 4** | [Navigation strategies in a uniform longitudinal current](images/river_crossing_navigation_strategies.png) | `generate_figure3_uniform_current_geometry.py` |
| **Figure 5** | [Influence of current strength on river crossing](images/river_crossing_current_strength.png) | `generate_figure4_current_strength.py` |
| **Figure 6** | [Influence of current strength and velocity profile shape](images/river_crossing_nonuniform_velocity_profiles.png) | `generate_figure6_nonuniform_velocity_profiles.py` |
| **Figure 7** | [Comparison of navigation strategies in nonuniform longitudinal currents](images/river_crossing_nonuniform_navigation_strategies.png) | `generate_figure7_nonuniform_navigation_strategies.py` |
| **Figure 8** | [Comparison of navigation strategies at different current strengths](images/river_crossing_navigation_strategy_comparison.png) | `generate_figure8_navigation_strategy_comparison.py` |
| **Figure 9** | [Optimal navigation in a nonuniform longitudinal current](images/river_crossing_optimal_heading.png) | `generate_figure9_optimal_heading.py` |
| **Figure 10** | [Bank-assisted navigation in a parabolic current](images/river_crossing_bank_assisted_navigation.png) | `generate_figure10_bank_assisted_navigation.py` |
| **Figure 11** | [Minimum travel times across longitudinal current profiles](images/river_crossing_optimal_travel_times.png) | `generate_figure11_optimal_travel_times.py` |

### Two-Dimensional Currents & Zermelo's Problem (Figures 13.1–13.2)

| Figure | Description | Script |
|---|---|---|
| **Figure 13.1** | [Navigation in two-dimensional currents](images/river_crossing_two_dimensional_navigation_fields.png) | `generate_figure12_two_dimensional_navigation.py` |
| **Figure 13.2** | [Influence of vortex circulation on navigation](images/river_crossing_two_dimensional_navigation_analysis.png) | `generate_figure12_two_dimensional_navigation.py` |

### Application to the Rhône at Pyrimont (Figures P1–P5)

| Figure | Description | Script |
|---|---|---|
| **Figure P1** | [ADCP velocity measurements at Pyrimont](images/rhone_pyrimont_adcp_measurements.png) | `generate_figure6_adcp_measurements.py` |
| **Figure P2** | [Mean near-surface velocity profiles at Pyrimont](images/rhone_pyrimont_mean_velocity_profiles.png) | `generate_figure7_velocity_profiles.py` |
| **Figure P3** | [Analytical and empirical longitudinal velocity profiles at Pyrimont](images/rhone_pyrimont_analytical_empirical_profiles.png) | `generate_figure_p3_analytical_empirical_profiles.py` |
| **Figure P4.1** | [Experimental configurations at Pyrimont](images/rhone_pyrimont_predicted_travel_times_overview.png) | `generate_figure_p4_predicted_travel_times.py` |
| **Figure P4.2** | [Predicted travel times at Pyrimont](images/rhone_pyrimont_predicted_travel_times_strategies.png) | `generate_figure_p4_predicted_travel_times.py` |
| **Figure P4.3** | [Agreement with reconstructed travel time estimates](images/rhone_pyrimont_predicted_travel_times_accuracy.png) | `generate_figure_p4_predicted_travel_times.py` |
| **Figure P5** | [Influence of boat inertia on travel times](images/rhone_pyrimont_boat_inertia.png) | `generate_figure_p5_boat_inertia.py` |

*(Note: `generate_figure6_adcp_measurements.py` and `generate_figure7_velocity_profiles.py` retain their original internal development filenames while generating Figures P1 and P2, respectively.)*

---

## 📁 Directory Structure

```text
fastest_way_to_cross_a_river/
├── README.md                                 # Project documentation, figure index & reproducibility guide
├── pyproject.toml                            # Package configuration & pytest settings
├── requirements.txt                          # Python dependencies
├── config/
│   ├── phase2.toml                           # ADCP campaign windows, QC thresholds & reference discharges
│   └── phase3.toml                           # Analytical, vortical, accessibility & dynamic solver config
├── src/river_crossing/                       # Core Python package
│   ├── adcp/                                 # ADCP reader, QC, coordinate transform, vertical/transverse binning
│   ├── flows/                                # Analytical Beta, asymmetric, streamfunction & empirical flow fields
│   ├── solvers/                              # Longitudinal variational, Zermelo shooting & dynamic collocation solvers
│   ├── diagnostics/                          # Kinematic, steering-rate & open-loop trajectory diagnostics
│   ├── validation/                           # Analytical & numerical cross-validation utilities
│   └── phase3/                               # Critical thresholds, HJB, uncertainty & Phase 2B data repository
├── experiments/                              # Phase 1–3 experiment runners (incl. phase3e_e1_extension.py)
├── outputs/                                  # Curated precomputed inputs (~22.6 MB; 28 files)
│   ├── results/                              # Phase 1 sweeps, parabolic benchmarks & critical thresholds
│   ├── phase2/                               # Inventory, QC, mean profiles, vertical fields (.nc), fits & geometry
│   └── phase3/                               # Asymmetric thresholds, vortex sweep, empirical regimes & E1 dynamics
├── images/                                   # 18 scientific figure PNGs + 42 equation PNGs in images/math/
├── tests/                                    # 15 unittest/pytest modules (core solvers, ADCP, Phase 3 & figures)
└── generate_*.py                             # 14 standalone scientific figure-generation scripts
```

---

## 💻 Installation

Requires **Python 3.11+**:

```bash
cd fastest_way_to_cross_a_river
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

---

## 🔄 Reproducibility Workflow

### 1. Quick reproduction of all scientific figures (no raw download required)

All 28 derived CSV, Parquet, and NetCDF files consumed by the 14 figure scripts are bundled in `outputs/`, so every scientific figure can be regenerated immediately:

```bash
for script in \
  generate_figure3_uniform_current_geometry.py \
  generate_figure4_current_strength.py \
  generate_figure6_nonuniform_velocity_profiles.py \
  generate_figure7_nonuniform_navigation_strategies.py \
  generate_figure8_navigation_strategy_comparison.py \
  generate_figure9_optimal_heading.py \
  generate_figure10_bank_assisted_navigation.py \
  generate_figure11_optimal_travel_times.py \
  generate_figure12_two_dimensional_navigation.py \
  generate_figure6_adcp_measurements.py \
  generate_figure7_velocity_profiles.py \
  generate_figure_p3_analytical_empirical_profiles.py \
  generate_figure_p4_predicted_travel_times.py \
  generate_figure_p5_boat_inertia.py
do
  python3 "$script"
done
```

### 2. Re-running theoretical and dynamic calculations

Phase 1 and Phase 3 analytical, vortical, empirical, and `E1` dynamic collocation experiments can be re-executed directly from `experiments/` using the bundled `outputs/phase2/` tables:

```bash
python3 experiments/current_strength_sweep.py
python3 experiments/parabolic_current.py
python3 experiments/zermelo_validation.py
python3 experiments/phase3_critical_thresholds.py
python3 experiments/phase3_asymmetric_models.py
python3 experiments/phase3_vortical_flows.py
python3 experiments/phase3e_e1_extension.py
```

### 3. Full end-to-end ADCP processing from raw measurements

The raw October 2010 Génissiat–Pyrimont ADCP campaign archive is **not** redistributed here. To rerun Phase 2 from scratch:

1. Download the dataset from [Despax et al. (2022) on Zenodo](https://doi.org/10.5281/zenodo.7142646).
2. Place the archive at `data/raw/2010_Genissiat_data.zip` (matching `config/phase2.toml`).
3. Run the Phase 2 pipeline scripts in `experiments/phase2_*.py` in sequence (`inventory` → `quality_control` → `registration` → `bathymetry` → `velocity_profiles` → `reconstruction` → `comparisons` → `uncertainty`).

---

## 🧪 Running the Test Suite

Run all unit, numerical, empirical-regression, and figure-asset tests:

```bash
pytest -q
```

or with the standard library runner:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Two ADCP archive-reader tests (`test_adcp_coordinates.py` and `test_adcp_reader.py`) automatically skip when the external Zenodo archive `data/raw/2010_Genissiat_data.zip` is absent.

---

## References

1. **Zermelo, E. (1931).** *Über das Navigationsproblem bei ruhender oder veränderlicher Windverteilung.* Zeitschrift für Angewandte Mathematik und Mechanik, 11(2), 114–124. [Original paper](https://doi.org/10.1002/zamm.19310110205) · [English translation (2013)](https://doi.org/10.1007/978-3-540-70856-8_14)
2. **Pontryagin, L. S., Boltyanskii, V. G., Gamkrelidze, R. V., & Mishchenko, E. F. (1962).** *The Mathematical Theory of Optimal Processes.* Interscience Publishers, New York. English translation by K. N. Trirogoff, edited by L. W. Neustadt. [DOI (1987 reprint)](https://doi.org/10.1201/9780203749319)
3. **Pobanz, K., Le Coz, J., & Pierrefeu, G. (2011).** *Intercomparison of ADCPs on the Rhône downstream of Génissiat dam (2010/10/12–15).* Groupe Doppler France, Intercomparison ADCP 2. Technical report, final version dated April 7, 2011, 59 pp. [Full report (PDF)](https://gdh-hydrometrie.org/wp-content/uploads/2020/03/Intercomparaison_ADCP_GE2010_v6-en_def.pdf)
4. **Liberzon, D. (2012).** *Calculus of Variations and Optimal Control Theory: A Concise Introduction.* Princeton University Press. [Online version](https://liberzon.csl.illinois.edu/teaching/cvoc/)
5. **Ebbinghaus, H.-D., & Peckhaus, V. (2015).** *Ernst Zermelo: An Approach to His Life and Work.* 2nd ed., Springer. [DOI: 10.1007/978-3-662-47997-1](https://doi.org/10.1007/978-3-662-47997-1)
6. **Kelly, M. (2017).** *An Introduction to Trajectory Optimization: How to Do Your Own Direct Collocation.* SIAM Review, 59(4), 849–904. [DOI: 10.1137/16M1062569](https://doi.org/10.1137/16M1062569) · [arXiv:1707.00284](https://arxiv.org/abs/1707.00284)
7. **Kong, Q., Siauw, T., & Bayen, A. M. (2020).** *Python Programming and Numerical Methods: A Guide for Engineers and Scientists.* Academic Press. [Chapter 23.2: The Shooting Method](https://pythonnumericalmethods.studentorg.berkeley.edu/notebooks/chapter23.02-The-Shooting-Method.html)
8. **Despax, A., Le Coz, J., Mueller, D. S., Hauet, A., Calmel, B., Pierrefeu, G., Naudet, G., Blanquart, B., & Pobanz, K. (2023).** *Validation of an uncertainty propagation method for moving-boat acoustic Doppler current profiler discharge measurements.* Water Resources Research, 59(1), e2021WR031878. [DOI: 10.1029/2021WR031878](https://doi.org/10.1029/2021WR031878)

## Further Reading

1. **Fraser, C. G. (2013).** *Introductory note to Zermelo's 1930 and 1931 papers on the navigation problem.* In H.-D. Ebbinghaus & A. Kanamori (Eds.), *Ernst Zermelo: Collected Works / Gesammelte Werke, Volume II: Calculus of Variations, Applied Mathematics, and Physics* (pp. 672–678). Springer. [PDF](https://cfraser.artsci.utoronto.ca/Zermelo1930.pdf)

## Data Sources

1. **Despax et al. (2022).** *Validation of an uncertainty propagation method for moving-boat ADCP discharge measurements.* Zenodo. [DOI: 10.5281/zenodo.7142646](https://doi.org/10.5281/zenodo.7142646). Rhône velocity measurements archived in support of Despax et al. (2023).
2. **[Natural Earth](https://www.naturalearthdata.com/).** Geographical data at 1:10 million scale. Public domain.
3. **[OpenStreetMap](https://www.openstreetmap.org/copyright).** Geographical data © OpenStreetMap contributors, ODbL 1.0.
4. **[Mapzen Terrain Tiles](https://registry.opendata.aws/terrain-tiles/).** Digital elevation data for terrain relief.

