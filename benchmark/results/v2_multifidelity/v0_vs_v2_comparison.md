# Comparison: V0 vs. V2a (Cross-Domain Rescore) vs. V2b (March & Willcox MF-RBF Refine)

## Overall Summary (Bank 1 — 30 complexes)

| Variant | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Median Top-1 RMSD | Median Native Drift | Total Time (ms/lig) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_vanilla` | **46.7%** | 60.0% | 66.7% | 3.135 A | 0.364 A | 7681.3 |
| `v2a_rescore` | **50.0%** | 63.3% | 66.7% | 1.875 A | — | 7774.1 (+92.8) |
| `v2b_mf_rbf` | **53.3%** | 60.0% | 66.7% | 1.495 A | 0.297 A | 12907.4 (+5226.1) |

## By Stratum (`Top-1 <= 2.0 A` / Median RMSD)

| Variant | Rigid | Medium | Flexible |
| --- | --- | --- | --- |
| `v0_vanilla` | 40.0% (5.079 A) | 70.0% (1.039 A) | 30.0% (4.661 A) |
| `v2a_rescore` | 40.0% (3.142 A) | 60.0% (1.039 A) | 50.0% (2.092 A) |
| `v2b_mf_rbf` | 40.0% (3.143 A) | 60.0% (1.047 A) | 60.0% (1.471 A) |

## Component Ablation (`V2a` Top-1 <= 2.0 A)

| Component | Top-1 <= 2A |
| --- | ---: |
| `v0_baseline` | 46.7% |
| `v2_plus_hbonds` | 40.0% |
| `v2_plus_pi_halogen` | 46.7% |
| `v2_plus_elec_desolv` | 50.0% |
| `v2_plus_sinkhorn` | 50.0% |
| `v2_plus_lrt` | 46.7% |
| `v2a_full_rescore` | 50.0% |

## Per-Complex Trajectory (`V0` -> `V2a` -> `V2b`)

| PDB | Stratum | V0 Top-1 | V2a Top-1 | V2b Top-1 | V0 Drift | V2b Drift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `32MA` | `rigid` | 0.82 A | 0.82 A | 0.82 A | 0.328 A | 0.281 A |
| `39CY` | `rigid` | 7.495 A | 4.141 A | 4.388 A | 0.493 A | 3.278 A |
| `9PJJ` | `rigid` | 0.858 A | 2.143 A | 2.184 A | 0.874 A | 0.686 A |
| `20YI` | `rigid` | 4.149 A | 4.149 A | 4.101 A | 0.269 A | 0.303 A |
| `36ZI` | `rigid` | 9.99 A | 8.349 A | 8.37 A | 0.206 A | 0.138 A |
| `46DZ` | `rigid` | 6.008 A | 1.295 A | 1.313 A | 0.912 A | 0.554 A |
| `25TZ` | `rigid` | 0.803 A | 0.803 A | 0.81 A | 0.385 A | 0.302 A |
| `34CJ` | `rigid` | 8.476 A | 5.643 A | 5.638 A | 0.233 A | 0.312 A |
| `9T3K` | `rigid` | 1.279 A | 1.279 A | 1.265 A | 0.424 A | 0.624 A |
| `9ZVS` | `rigid` | 7.873 A | 8.072 A | 8.12 A | 0.566 A | 0.506 A |
| `12RQ` | `medium` | 1.534 A | 4.724 A | 4.693 A | 0.98 A | 0.701 A |
| `26WV` | `medium` | 0.307 A | 0.307 A | 0.311 A | 0.179 A | 0.14 A |
| `27SG` | `medium` | 11.764 A | 11.255 A | 11.25 A | 0.69 A | 0.614 A |
| `32LW` | `medium` | 0.453 A | 0.453 A | 0.473 A | 0.473 A | 0.407 A |
| `9T7Y` | `medium` | 1.393 A | 1.393 A | 1.375 A | 0.455 A | 0.341 A |
| `7G0Z` | `medium` | 5.056 A | 5.056 A | 5.065 A | 0.204 A | 0.163 A |
| `7APW` | `medium` | 0.329 A | 0.329 A | 0.321 A | 0.344 A | 0.173 A |
| `8PB5` | `medium` | 0.685 A | 0.685 A | 0.72 A | 0.278 A | 0.293 A |
| `7OUZ` | `medium` | 0.328 A | 0.328 A | 0.327 A | 0.242 A | 0.2 A |
| `7P1Q` | `medium` | 3.894 A | 3.894 A | 3.953 A | 0.285 A | 0.15 A |
| `32LV` | `flexible` | 8.05 A | 5.389 A | 5.382 A | 0.6 A | 0.26 A |
| `9TCT` | `flexible` | 0.735 A | 0.735 A | 0.729 A | 0.266 A | 0.149 A |
| `9T9K` | `flexible` | 0.598 A | 0.598 A | 0.596 A | 0.132 A | 0.124 A |
| `9ONU` | `flexible` | 2.377 A | 1.608 A | 1.615 A | 0.846 A | 0.543 A |
| `9XIJ` | `flexible` | 6.786 A | 6.786 A | 6.894 A | 0.615 A | 0.33 A |
| `7FEZ` | `flexible` | 4.339 A | 2.576 A | 2.567 A | 0.219 A | 0.224 A |
| `8UVZ` | `flexible` | 4.982 A | 4.392 A | 0.854 A | 0.286 A | 0.212 A |
| `7E2S` | `flexible` | 1.273 A | 1.273 A | 1.327 A | 0.454 A | 0.275 A |
| `7Z09` | `flexible` | 10.277 A | 6.079 A | 6.122 A | 0.873 A | 0.9 A |
| `7TBR` | `flexible` | 10.57 A | 1.283 A | 1.31 A | 0.322 A | 0.218 A |
