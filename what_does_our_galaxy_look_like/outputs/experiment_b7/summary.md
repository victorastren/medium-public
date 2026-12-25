# Experiment B7 — Extended Comparison of Seven Galactic Spiral-Arm Models

## Executive Overview
Experiment B7 extends Experiments A1–A7 and B1–B6 to **seven published spiral-arm prescriptions** from six publications—incorporating all five models evaluated in Gaia Collaboration et al. (2026, [Section 4.3.1, p. 19](https://arxiv.org/pdf/2612.03531v1#page=19); [Figure 22, p. 20](https://arxiv.org/pdf/2612.03531v1#page=20): `L06`, `HH14_HII`, `HH14_MULTI`, `S24`, `D25`) alongside the maser and young-star global frameworks (`R19`, `X23`)—evaluated on the exact paired Cepheid sample from Experiment B6 (`N = 789` stars: `Q1=353`, `Q2=70`, `Q3=51`, `Q4=315`) without modifying any existing experiment, catalog, or article file.

### Model-Specific Supported-Domain Summary (Paired `N = 789` Reference Sample)
> **Methodological guardrail:** Models cover very different regions of the Galaxy (`N = 189` for `S24` to `N = 782` for `HH14`) and span widely differing total arm lengths (`68–194 kpc`). Do **not** read the table below as a single global leaderboard across unequal domains. Also note that `med(Δr_i) = median(r_DR4,i − r_S25,i)` and `med(r_DR4) − med(r_S25)` are distinct statistics and are reported separately throughout.

| Model | Eligible `N` (Cov.) | Arm Len. (kpc) | S25 Med. (kpc) | DR4 Med. (kpc) | `med(Δr_i)` [95% boot CI] (kpc) | `med(r_DR4)−med(r_S25)` | Frac. Decreased | 10k MC `Δr` [2.5–97.5%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L06` | 270 (34.2%) | 166.2 | 1.192 | 1.303 | +0.026 [-0.007, +0.072] | +0.111 | 46.3% | +0.031 [+0.002, +0.078] |
| `HH14_HII` | 782 (99.1%) | 181.9 | 0.501 | 0.558 | +0.036 [+0.022, +0.047] | +0.057 | 38.2% | +0.038 [+0.026, +0.052] |
| `HH14_MULTI` | 782 (99.1%) | 194.2 | 0.455 | 0.524 | +0.038 [+0.023, +0.049] | +0.069 | 38.7% | +0.038 [+0.025, +0.052] |
| `R19` | 515 (65.3%) | 68.0 | 0.562 | 0.593 | +0.015 [+0.006, +0.029] | +0.031 | 43.1% | +0.016 [+0.005, +0.030] |
| `X23` | 717 (90.9%) | 117.0 | 0.534 | 0.631 | +0.061 [+0.045, +0.086] | +0.097 | 32.8% | +0.066 [+0.049, +0.083] |
| `S24` | 189 (23.9%) | 94.5 | 0.744 | 0.840 | +0.015 [-0.021, +0.059] | +0.096 | 48.1% | +0.035 [-0.005, +0.084] |
| `D25` | 331 (41.9%) | 70.8 | 0.637 | 0.663 | +0.004 [-0.013, +0.017] | +0.026 | 48.3% | +0.009 [-0.001, +0.023] |

### Fair Common-Sample Outer-Disk Comparison: `D25 ∩ HH14_HII ∩ HH14_MULTI` (`10–20 kpc`, `N = 53`)
Using the exact same **53 Cepheids** simultaneously covered by `D25`, `HH14_HII`, and `HH14_MULTI` with radial selection fixed at Skowron `R_GC ∈ [10, 20] kpc` (`10,000`-draw paired star-level bootstrap):

| Model | S25 Med. (kpc) | DR4 Med. (kpc) | `med(r_DR4)−med(r_S25)` (pc) | `med(Δr_i)` (pc) | 95% Bootstrap CI for `med(Δr_i)` (pc) |
|---|---:|---:|---:|---:|---:|
| `D25` | 0.730 | 0.585 | -145.2 | -24.7 | [-92.5, +49.1] |
| `HH14_HII` | 1.433 | 1.477 | +44.2 | +122.0 | [+26.6, +628.4] |
| `HH14_MULTI` | 0.938 | 0.964 | +26.8 | +138.4 | [+40.9, +657.4] |

### Common-Support Intersections (`ALL_GAIA_5`: `N = 29`; `ALL_EXTENDED_7`: `N = 23`)
The `ALL_GAIA_5` intersection spans `N = 29` stars in total: **`18` inside `10–20 kpc`** and **`11` at `R_GC < 10 kpc`** (`8.6–10 kpc`). Similarly, `ALL_EXTENDED_7` contains `N = 23` stars in total: **`14` inside `10–20 kpc`** and **`9` at `R_GC < 10 kpc`**. Neither full intersection should be described as entirely representative of `10–20 kpc`.

| Model | Gaia-5 Full (`N=29`) S25 → DR4 | Gaia-5 `med(Δr_i)` | Gaia-5 `med(r_DR4)−med(r_S25)` | All-7 Full (`N=23`) S25 → DR4 | All-7 `med(Δr_i)` | All-7 `med(r_DR4)−med(r_S25)` |
|---|---:|---:|---:|---:|---:|---:|
| `L06` | 1.151 → 1.072 | -0.012 | -0.080 | 1.151 → 1.105 | -0.012 | -0.046 |
| `HH14_HII` | 0.528 → 0.597 | +0.009 | +0.069 | 0.528 → 0.580 | +0.012 | +0.052 |
| `HH14_MULTI` | 0.431 → 0.505 | +0.015 | +0.074 | 0.423 → 0.399 | +0.015 | -0.023 |
| `R19` | — | — | — | 0.581 → 0.605 | +0.040 | +0.025 |
| `X23` | — | — | — | 0.242 → 0.219 | -0.016 | -0.023 |
| `S24` | 1.294 → 1.126 | -0.005 | -0.169 | 1.275 → 1.126 | +0.015 | -0.150 |
| `D25` | 0.725 → 0.603 | +0.006 | -0.121 | 0.556 → 0.603 | +0.008 | +0.048 |

---
## Answers to the Seven Scientific Questions (Section 14)

### 1. Do the seven models agree on the locations of major spiral-arm segments?
- **Inner & solar-neighborhood core (partial agreement):** Across `R_GC < 8 kpc` and along the near Sagittarius–Carina ridge in Q4/Q1, all models that prescribe inner arms (`HH14_HII`, `HH14_MULTI`, `R19`, `X23`, `D25`) place coherent loci near the observed Cepheid ridge, yielding median DR4 point-to-arm distances of **`0.46–0.65 kpc`** (`fig_b7_01_model_atlas.png`, `fig_b7_03_cepheid_density_overlays.png`, `radial_comparison.csv`).
- **Outer disk & far side (major divergence):** Beyond `R_GC = 10 kpc`, pitch angles diverge by more than a factor of two—from tightly wound molecular/maser arms (`S24` Perseus `8.8°`, `Outer` `3.5°/10.9°`, `R19` `~9–10°`, `HH14` `~10–13°`) to wide-open H I / Cepheid spirals (`L06` `21°–25°`, `D25` Perseus `21.5°`). Furthermore, `HH14` and `R19` (extended) enforce continuous global 4–6-arm patterns while `X23`, `S24`, and `D25` leave far-side or inner connections incomplete or unresolved (`fig_b7_01_model_atlas.png`, `fig_b7_02_model_coverage.png`).
- **Coordinate-frame sensitivity:** Varying between native, heliocentric-preserving harmonized, and radially rescaled frames shifts DR4 median residuals by `0.004–0.029 kpc` for six models and **`0.064 kpc` for `L06`** (`native = 1.240`, `harmonized = 1.303`, `rescaled = 1.276 kpc`), still much smaller than inter-model outer-disk disagreements (`fig_b7_06_sensitivity_analysis.png`).

### 2. Can we confirm the Gaia Collaboration's conclusions regarding the more open geometry of the outer spiral arms?
- **Qualitative directional support, not statistically conclusive** (`fig_b7_03b_gaia_style_comparison.png`, `fig_b7_05_outer_disk_morphologies.png`, `outer_disk_comparison.csv`).
- **Fair common-sample test (`D25 ∩ HH14_HII ∩ HH14_MULTI`, `10–20 kpc`, `N = 53`):** On the exact same 53 outer-disk Cepheids, `D25` moves closer under DR4 (`0.730 → 0.585 kpc`, `med(Δr_i) = -24.7 pc`, `med(r_DR4)−med(r_S25) = -145.2 pc`), whereas both Hou & Han models worsen (`HH14_HII`: `1.433 → 1.477 kpc`, `med(Δr_i) = +122.0 pc`, 95% CI `[+26.6, +628.4] pc`; `HH14_MULTI`: `0.938 → 0.964 kpc`, `med(Δr_i) = +138.4 pc`, 95% CI `[+40.9, +657.4] pc`). However, the 95% star-level bootstrap CI for `D25`'s paired change spans **`[-92.5, +49.1] pc`**, crossing zero—so `D25`'s improvement is **not statistically conclusive**.
- **Other outer-disk diagnostics & limitations:** On the `ALL_GAIA_5` full common domain (`N = 29`, of which only `18` lie in `10–20 kpc`), `L06` and `S24` show small negative `med(Δr_i)` (`−12` and `−5 pc`), `D25` shows `med(Δr_i) = +6 pc` (even though its `med(r_DR4)−med(r_S25)` is `−121 pc`), and both `HH14` models show positive `med(Δr_i)` (`+9` and `+15 pc`). In `Q3` `10–20 kpc`, `R19` (`N=16`) and `S24` (`N=19`) fall below `N = 20`. Because our paired sample contains `789` Cepheids (only `51` total in Q3) rather than Gaia's `3,588` high-reliability DCEPs, it provides directional support for Gaia's open-arm vs. tight-arm tension without excluding distinct outer arms.

### 3. Does agreement improve or deteriorate after DR4 distance recalculation?
- **Across full model-specific domains, median point-to-arm distances increase slightly for all seven models:** `med(Δr_i)` ranges from `+0.004 kpc` (`D25`, 95% CI `[-0.013, +0.017]`) and `+0.015 kpc` (`R19`) up to `+0.061 kpc` (`X23`, CI `[+0.045, +0.086]`), though the increases are **not statistically significant for all seven models** (`L06`, `S24`, and `D25` CIs include zero). This does **not** imply that Gaia DR4 distances are less accurate—only that a revised distance calibration does not automatically move stars closer to previously fitted arm loci.
- **Physical driver:** In Experiment B6, the median DR4−Skowron distance difference is **`+10.5%` across the complete paired sample (`N = 789`)** (not exclusively heavily reddened stars), though extinction strongly amplifies the upper tail (restricting to `E(G_BP−G_RP) ≤ 2.5`, `N = 476`, reduces the median to `+4.4%`). These shifts migrate `140` of `789` stars across radial bins.

### 4. Can the recalculated DR4 distances distinguish between Reid (2019) and Xu (2023)?
- **The revised DR4 distances do not resolve the competing global connectivity of the two models** (a more defensible statement than claiming statistical equivalence).
- On the exact **Q1 primary-fit benchmark (`N = 353`)**, `R19` moves from `457.8` to `508.4 pc`, and `X23` moves from `427.2` to `481.5 pc` (difference of medians `30.6 pc` S25 / `27.0 pc` DR4).
- On their **common `published_full` domain (`N = 515`)**, `X23` yields **smaller nearest-arm medians** than `R19`: S25 `X23 = 418.9 pc` vs. `R19 = 562.2 pc` (`diff of medians = +143.2 pc`, `med(R19−X23) = +63.4 pc`); DR4 `X23 = 465.5 pc` vs. `R19 = 592.7 pc` (`diff of medians = +127.2 pc`, `med(R19−X23) = +61.3 pc`). However, `X23` includes longer and additional arm segments (`117.0` vs. `68.1 kpc`), so curve complexity and endpoint effects limit interpreting this offset as evidence for one global topology over the other.

### 5. Which conclusions change when restricting to younger (`20–60 Myr`) or less reddened (`E(BP−RP) ≤ 2.5`) Cepheids?
- **Low-reddening restriction (`E(BP−RP) ≤ 2.5`, `N = 476`):** Sharply reduces the DR4–Skowron residual shift across almost every model (consistent with B6's drop in median `δ_d` from `+10.5%` on all `789` stars to `+4.4%` at low reddening; `fig_b7_04_paired_model_residuals.png` Panel D, `sensitivity_summary.csv`).
- **Younger Cepheids (`20–60 Myr`, `N = 221`) & Fundamental-mode only (`N = 677`):** Preserve the relative ordering of models on their supported domains, though `Age 20–60 Myr` shows slightly larger DR4 outward shifts (`+13.4%` median `δ_d` in B6) because younger Cepheids lie deeper in dusty mid-plane star-forming regions.

### 6. Which differences reflect model geometry vs. tracer populations, distance methods, or observational domains?
- **Observational domains & curve complexity dominate naïve global metrics:** `HH14_MULTI` (`194.2 kpc` across 7 arms) and `HH14_HII` (`181.9 kpc`) cover `99.1%` of the sample, whereas `S24` (3 outer CO arms, `94.5 kpc`, `24.0%` coverage) and `L06` (4 wide-open outer H I arms, `166.2 kpc`, `34.2%` coverage) cover far smaller fractions. Adding A7 extensions to `R19` lowers its residual purely through additional curve length (`fig_b7_06_sensitivity_analysis.png` Panel A).
- **Complementary maser sample (non-independent calibration caveat):** On the `219`-maser compilation from Experiment B5, maser-anchored models (`R19`, `X23`) yield the smallest residuals (`fig_b7_06_sensitivity_analysis.png` Panel D), **but this is not an independent validation**, because the maser calibration and test samples overlap substantially.
- **Parameter & frame choices:** Switching between Sun `M1a/M1b/M2a/M2b` (`< 0.08 kpc`), Hou & Han `R_0=8.3` vs `8.5 kpc` (`< 0.05 kpc`), or `native`/`harmonized`/`rescaled` frames (`0.004–0.029 kpc`, except **`L06` = `0.064 kpc`**) produces much smaller effects than inter-model outer-disk pitch-angle differences.

### 7. What remains uncertain about the appearance of the Milky Way?
- **Outer-disk pitch angle vs. arm multiplicity (`10–20 kpc`):** Whether distant Q3/Q4 young stars trace an open `~21°–25°` Perseus extension (`L06`, `D25`) or distinct, more tightly wound Outer/OSC arms (`HH14`, `S24`, `R19`, `X23`) remains unresolved in our paired sample (`N = 53` shared by `D25` & `HH14`; `N = 18` shared by all 5 Gaia models in `10–20 kpc`).
- **Far-side global connectivity (`Y < 0`, `340° ≤ l ≤ 20°`):** Every model relies on dashed extrapolations, kinematic-distance assumptions, or explicitly leaves connections unresolved beyond the Galactic Center.
- **Optical extinction systematics & missing official DR4 flags:** Until full machine-readable Gaia DR4 Table D.2 and Ripepi et al. Table 5 classification flags are released at CDS, optical PWZ distances carry sample-wide `+10.5%` offsets (and larger tails at high reddening) relative to mid-IR WISE distances.

---
## Supporting Diagnostic Figures (`outputs/experiment_b7/figures/`)
- `fig_b7_01_model_atlas.png` — Unified seven-model atlas with provenance & constraint line styles
- `fig_b7_02_model_coverage.png` — Spatial footprints, quadrant/radial coverage & pairwise common support
- `fig_b7_03_cepheid_density_overlays.png` — Identically normalized Skowron vs. DR4 DoG density overlays (all 7 models)
- `fig_b7_03b_gaia_style_comparison.png` — Methodological adaptation of Gaia DR4 Fig. 22 (p. 20) polar view (`N = 789`; not an exact reproduction)
- `fig_b7_04_paired_model_residuals.png` — Paired point-to-arm distances, `Δr_i` CIs, quadrant matrix & selection robustness
- `fig_b7_05_outer_disk_morphologies.png` — `10–20 kpc` outer-disk morphologies & fair `D25 ∩ HH14` (`N = 53`) common-sample comparison
- `fig_b7_06_sensitivity_analysis.png` — Scope, published variants, coordinate frame/MC, and secondary catalog sensitivity
