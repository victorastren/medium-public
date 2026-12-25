# Experiment B (B1–B3) Summary: Observational Tracers and Model Comparison

## 1. B1 — Catalog Acquisition & Quality Audit

Both public catalogs were retrieved live from the Harvard CfA VizieR mirror (`vizier.cfa.harvard.edu`) and stored under `data/catalogs/`:

| Catalog | File | Total Rows | Key Quality & Sample Notes |
|---|---|---:|---|
| Xu et al. (2023) `J/ApJ/947/54/table1` | `xu2023_masers.tsv` | **204** | **199** overlap R19 (`197` flag `1` + `2` flag `2` components of `G123.06-06.30`); **5** new masers (`R19=0`); **20** unassigned (`Arm='???'`). Median `e_plx/plx = 9.45%`; `172` have `e_plx/plx < 20%`. |
| Skowron et al. (2025) `J/ApJS/278/57` | `skowron2025_cepheids.tsv` | **3,424** | **52** sources lie beyond the adopted `25 kpc` distance limit (max `180.9 kpc`, `OGLE-GD-CEP-1755`; not necessarily erroneous measurements). Primary quality filter `Q < 5` (matching Drimmel et al. 2025; excludes missing `Q`): **`983`** young Cepheids (`<100 Myr`, `d <= 25 kpc`) and **`313`** aged `20–60 Myr`. Unfiltered sensitivity totals: `1,000` (`<100 Myr`) and `318` (`20–60 Myr`). Catalog-quoted median `e_Dist/Dist = 3.98%` (statistical only; Skowron et al. report **~6% total accuracy** including systematic terms). |

*Independence caveat*: Skowron et al. (2025) supplied the data used to construct **D25** (Drimmel et al. 2025) and **Lin et al. (2026)**; it is **not** an independent validation sample for D25.

## 2. B2 — Spatial Coverage by Galactic Quadrant (Harmonized `R☉ = 8.122 kpc`)

| Sample | Q1 (0–90°) | Q2 (90–180°) | Q3 (180–270°) | Q4 (270–360°) |
|---|---:|---:|---:|---:|
| VLBI masers (all 204) | **146** (71.6%) | 35 (17.2%) | 16 (7.8%) | **7** (3.4%) |
| Young Cepheids `<100 Myr, Q<5` (983) | **421** (42.8%) | 70 (7.1%) | 54 (5.5%) | **438** (44.6%) |
| Young Cepheids `<100 Myr, all` (1,000) | 432 (43.2%) | 71 (7.1%) | 55 (5.5%) | 442 (44.2%) |
| All Cepheids `d <= 25 kpc` (3,372) | 967 (28.7%) | 580 (17.2%) | 600 (17.8%) | **1,225** (36.3%) |

## 3. B3 — Nearest-Arm Distances & Paired Model Comparison

| Sample | N | R19 med (kpc) | R19 `<0.5 kpc` | X23 med (kpc) | X23 `<0.5 kpc` | D25 med in native `[-90°, 0°]` (`N`) |
|---|---:|---:|---:|---:|---:|---:|
| `masers_all` | 204 | 0.264 | 74.0% | 0.324 | 66.7% | 0.680 (`23`) |
| `masers_f_lt_20pct` | 172 | 0.255 | 79.1% | 0.287 | 69.2% | 0.612 (`20`) |
| `cepheids_disk_le25kpc` | 3,372 | 2.265 | 19.5% | 2.217 | 19.8% | 0.655 (`1,633`) |
| **`cepheids_age_lt100_q5`** | **983** | **1.193** | **28.4%** | **1.291** | **28.9%** | **0.652 (`453`)** |
| `cepheids_age_lt100_all` | 1,000 | 1.189 | 28.4% | 1.281 | 28.9% | 0.656 (`455`) |
| **`cepheids_age_20_60_q5`** | **313** | **1.160** | **32.3%** | **1.239** | **31.0%** | **0.624 (`132`)** |
| `cepheids_age_20_60_all` | 318 | 1.157 | 32.1% | 1.221 | 30.8% | 0.624 (`132`) |

### Key findings
1. **No decisive preference between R19 and X23 fitted segments in Q1 (`N = 421`, `<100 Myr, Q < 5`)**:
   - Median nearest-arm distance: **439 pc (R19)** vs **455 pc (X23)** (paired difference **`−15.8 pc`**).
   - Fraction within `500 pc`: **53.7% (R19)** vs **53.7% (X23)** — composed of **191** stars within `500 pc` of both models, **35** of R19 only, **35** of X23 only, and **160** of neither.
   - Preliminary paired bootstrap (2,000 resamples, assuming independent stars without spatial clustering): 95% CI **`−64.1 to +43.4 pc`**.
   - Paired Monte Carlo sensitivity scenarios (200 draws, independent fractional distance errors):
     - `4%` scenario: `med(R19) − med(X23)` mean **`−12.2 pc`**, 2.5–97.5% **`−38.0 to +15.2 pc`**.
     - `6%` scenario: `med(R19) − med(X23)` mean **`−14.2 pc`**, 2.5–97.5% **`−42.7 to +12.2 pc`**.
2. **Distinction from Lin et al. (2026)**:
   - Our Experiment B comparison uses **Table 2 fitted segments only** (total length: **68.05 kpc** for `R19_fitted`, **76.19 kpc** for `X23_maser`), avoiding assumed far-side connections.
   - Lin et al. (2026) evaluate **extended spiral-arm networks within `R < 15 kpc`** (reported total lengths: `222.5 kpc` for R19, `172.8 kpc` for X23), explaining the difference in global nearest-arm statistics.
3. **X23 Perseus–Sagittarius bifurcation (`d = 13.82 kpc`, `l = 9.34°`) lies in an observational gap**:

| Search radius | Masers | Young Cepheids (all) | Young Cepheids (`Q < 5`) |
|---:|---:|---:|---:|
| 0.5 kpc | 0 | 0 | 0 |
| 1.0 kpc | 0 | 1 | 0 |
| 1.5 kpc | 0 | 1 | 0 |
| 2.0 kpc | 0 | 3 | 2 |
| 3.0 kpc | 1 | 6 | 5 |

   - The single young Cepheid within `1.5 kpc`, **`D19-1169`** (`l = 6.32°, b = +0.25°, d = 13.28 kpc, Age = 79 Myr`), has a **missing `Q` quality indicator** (`NaN`).
   - This represents an **observational gap in the selected catalogs**, not evidence of an absence of stars or spiral structure. At `d = 13.82 kpc`, a 6% distance uncertainty corresponds to **`±0.83 kpc`** along the line of sight.

## 4. Outputs Generated
- Tables: `outputs/experiment_b/tables/` (`cepheids_beyond_25kpc_limit.csv`, `quadrant_coverage_b1_b2.csv`, `nearest_arm_summary_b3.csv`, `nearest_arm_by_quadrant_b3.csv`, `x23_ps_bifurcation_radius_audit.csv`, `experiment_b_metadata.json`)
- Figures: `outputs/experiment_b/figures/` (`fig_b1_spatial_coverage.png`, `fig_b2_uncertainties_and_vertical.png`, `fig_b3_nearest_arm_comparison.png`, `fig_b4_discrimination_map.png`, `fig_b5_smoothing_sensitivity.png`)
  - *Figure B5 methodology note*: `975` of `983` selected young Cepheids (`<100 Myr, Q < 5`) fall inside the plotted `[-16, +16] kpc` map boundaries. Panels use **independently normalized color scales** to highlight ridge merging across smoothing scales (peak densities: `30.6`, `19.0`, and `12.0 stars kpc⁻²` at `σ = 0.25`, `0.50`, and `1.00 kpc`).
- **B4 pending**: ready to plug in the validated Gaia DR4 Cepheid catalog (`Clementini et al. 2026`, `3,588` high-reliability sources) once available.
