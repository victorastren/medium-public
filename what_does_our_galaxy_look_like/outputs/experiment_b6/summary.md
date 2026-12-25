# Experiment B6 — Reconstructing Classical Cepheid Distances from Gaia DR4

## 1. Data Retrieval & Supplementary Availability
- **Archive**: Live ESA Gaia DR4 TAP (`gaiadr4.vari_cepheid` = `19339` rows, `gaiadr4.dr3_neighbourhood` = `4015` candidates for `3424` unique Skowron DR3 IDs).
- **Retrieved**: `2026-12-23T20:17:02.605552+00:00`.
- **Supplementary tables**: Full machine-readable Gaia Collaboration Table D.2 / D.5 and Ripepi Table 5 were **not** available in arXiv e-prints (`2612.03531`, `2612.03559`) or VizieR at retrieval time. Five published sample rows in Table D.2 (`gisella.tex`) were used for external validation. Because Ripepi Table 5 (`OK`/`UNCERTAIN`) is unavailable, `B6_primary` is **not** claimed equivalent to Gaia's 3,588 high-reliability sample.

## 2. Sample Selection & Cross-Match Reconciliation
| Stage / Status | N | Notes |
|---|---:|---|
| `S25_full` | 3424 | All Skowron et al. (2025) Cepheids |
| `S25_young` | 983 | Age<100 Myr, Q<5, Skowron d<=25 kpc |
| `young_match:unique_probable_match` | 880 | DR3->DR4 dr3_neighbourhood status |
| `young_match:classification_disagreement` | 86 | DR3->DR4 dr3_neighbourhood status |
| `young_match:dr4_counterpart_not_in_cepheid_table` | 11 | DR3->DR4 dr3_neighbourhood status |
| `young_match:unique_validated_match` | 6 | DR3->DR4 dr3_neighbourhood status |
| `B6_matched` | 886 | unique_probable_match + unique_validated_match |
| `B6_valid` | 886 | Valid period & G/BP/RP int_average photometry |
| `B6_primary` | 789 | Converged, BP<=21, R_GC<=30 kpc (no new 25 kpc cut) |
| `B6_age20_60` | 221 | Primary restricted to 20<=Age<=60 Myr |

## 3. Table D.2 External Benchmark Validation
| DR4 source ID | `d_pub` (kpc) | `d_rec` (kpc) | Rel. err (%) | `σ_FeH` pub / comb / cal-only |
|---|---:|---:|---:|---|
| `429385923752386944` | 3.19 | 3.19 | -0.10% | 0.29 / 0.41 / 0.29 |
| `429945884408637696` | 5.45 | 5.44 | -0.12% | 0.30 / 0.41 / 0.29 |
| `432188922485600384` | 8.25 | 8.28 | +0.37% | 0.30 / 0.41 / 0.29 |
| `430052537038350976` | 10.60 | 10.59 | -0.13% | 0.31 / 0.41 / 0.29 |
| `432163221401882240` | 3.19 | 3.20 | +0.25% | 0.27 / 0.40 / 0.29 |

## 4. Primary Paired Comparison: DR4 Recalculated vs. Skowron (2025)
- **`B6_primary` (`N = 789`)**:
  - Median `Δd` = **`+0.480 kpc`** (95% CI `[+0.358, +0.591]`)
  - Median `|Δd|` = **`0.616 kpc`**
  - Median `δ_d` = **`+10.49%`** (16–84%: `[-3.4%, +29.5%]`, NMAD = `16.7%`)
  - Median `Δμ` = **`+0.217 mag`**
  - Agreement: **`25.9%`** within 5%, **`42.5%`** within 10%, **`67.3%`** within 20%
  - Reported median fractional uncertainty: DR4 **`7.52%`** (combined SOS err) vs. **`6.68%`** (cal-scatter-only, matching Table D.2 `σ_FeH`) vs. Skowron **`4.09%`** (statistical only).
  - Cal-scatter-only sensitivity median `δ_d` = **`+10.54%`**.
  - Spearman correlation of `δ_d`: `E(G_BP − G_RP)` → **`0.604`**, Skowron `A_W1` → **`0.695`** (association only, not causal attribution).
  - MC convergence (`1k` vs `10k`): median `|δd|` = `0.225%`, max = `4.413%`.

## 5. Spatial Displacements & Optional Q1 Model Comparison (B3)
- Median `ΔR_plane` = **`0.615 kpc`**; `>0.25 kpc`: `67.3%`; `>0.50 kpc`: `55.0%`; `>1.00 kpc`: `36.4%`; moved beyond `25 kpc`: **`2`**.
- **Matched Q1 Cepheids (`N = 353`)**:
  - Skowron distances: `R19` med `457.8 pc` vs `X23` `427.2 pc` (`Δ = +30.6 pc`).
  - DR4 distances: `R19` med `508.4 pc` vs `X23` `481.5 pc` (`Δ = +27.0 pc`).
