# Comparison: V0 vs. V2a (Cross-Domain Rescore) vs. V2b (March & Willcox MF-RBF Refine)

## Overall Summary (Bank 1 — 30 complexes)

| Variant | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Median Top-1 RMSD | Median Native Drift | Total Time (ms/lig) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_vanilla` | **50.0%** | 63.3% | 66.7% | 1.912 A | 0.364 A | 10563.9 |
| `v2a_rescore` | **56.7%** | 60.0% | 66.7% | 1.453 A | — | 10679.2 (+115.3) |
| `v2b_mf_rbf` | **56.7%** | 63.3% | 66.7% | 1.464 A | 0.297 A | 11488.5 (+924.6) |

## By Stratum (`Top-1 <= 2.0 A` / Median RMSD)

| Variant | Rigid | Medium | Flexible |
| --- | --- | --- | --- |
| `v0_vanilla` | 40.0% (5.18 A) | 70.0% (0.941 A) | 40.0% (3.394 A) |
| `v2a_rescore` | 40.0% (3.167 A) | 70.0% (0.762 A) | 60.0% (1.615 A) |
| `v2b_mf_rbf` | 30.0% (3.394 A) | 80.0% (0.778 A) | 60.0% (1.464 A) |

## Component Ablation (`V2a` Top-1 <= 2.0 A)

| Component | Top-1 <= 2A |
| --- | ---: |
| `v0_baseline` | 50.0% |
| `v2_plus_hbonds` | 46.7% |
| `v2_plus_pi_halogen` | 46.7% |
| `v2_plus_elec_desolv` | 50.0% |
| `v2_plus_sinkhorn` | 53.3% |
| `v2_plus_lrt` | 53.3% |
| `v2a_full_rescore` | 56.7% |

## Per-Complex Trajectory (`V0` -> `V2a` -> `V2b`)

| PDB | Stratum | V0 Top-1 | V2a Top-1 | V2b Top-1 | V0 Drift | V2b Drift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `32MA` | `rigid` | 0.891 A | 0.891 A | 2.444 A | 0.328 A | 0.279 A |
| `39CY` | `rigid` | 7.353 A | 4.187 A | 4.403 A | 0.493 A | 2.73 A |
| `9PJJ` | `rigid` | 0.856 A | 2.146 A | 2.184 A | 0.874 A | 0.686 A |
| `20YI` | `rigid` | 4.363 A | 4.363 A | 4.345 A | 0.269 A | 0.305 A |
| `36ZI` | `rigid` | 10.0 A | 7.459 A | 7.459 A | 0.206 A | 0.138 A |
| `46DZ` | `rigid` | 5.997 A | 1.346 A | 1.364 A | 0.912 A | 0.554 A |
| `25TZ` | `rigid` | 0.395 A | 0.395 A | 0.349 A | 0.385 A | 0.302 A |
| `34CJ` | `rigid` | 8.49 A | 5.382 A | 5.396 A | 0.233 A | 0.312 A |
| `9T3K` | `rigid` | 1.271 A | 1.271 A | 1.269 A | 0.424 A | 0.624 A |
| `9ZVS` | `rigid` | 7.856 A | 8.077 A | 8.118 A | 0.566 A | 0.505 A |
| `12RQ` | `medium` | 1.19 A | 4.709 A | 1.202 A | 0.98 A | 0.701 A |
| `26WV` | `medium` | 0.692 A | 0.692 A | 0.699 A | 0.179 A | 0.14 A |
| `27SG` | `medium` | 11.717 A | 4.509 A | 4.509 A | 0.69 A | 0.614 A |
| `32LW` | `medium` | 0.44 A | 0.44 A | 0.449 A | 0.473 A | 0.407 A |
| `9T7Y` | `medium` | 1.39 A | 1.39 A | 1.739 A | 0.455 A | 0.341 A |
| `7G0Z` | `medium` | 5.055 A | 5.055 A | 5.064 A | 0.204 A | 0.163 A |
| `7APW` | `medium` | 0.324 A | 0.324 A | 0.319 A | 0.344 A | 0.173 A |
| `8PB5` | `medium` | 0.685 A | 0.685 A | 0.692 A | 0.278 A | 0.293 A |
| `7OUZ` | `medium` | 0.343 A | 0.343 A | 0.341 A | 0.242 A | 0.2 A |
| `7P1Q` | `medium` | 3.907 A | 0.833 A | 0.857 A | 0.285 A | 0.15 A |
| `32LV` | `flexible` | 8.092 A | 7.867 A | 7.847 A | 0.6 A | 0.26 A |
| `9TCT` | `flexible` | 0.736 A | 0.736 A | 0.736 A | 0.266 A | 0.149 A |
| `9T9K` | `flexible` | 0.543 A | 1.397 A | 1.397 A | 0.132 A | 0.124 A |
| `9ONU` | `flexible` | 2.389 A | 1.509 A | 1.498 A | 0.846 A | 0.543 A |
| `9XIJ` | `flexible` | 6.686 A | 7.421 A | 7.421 A | 0.615 A | 0.33 A |
| `7FEZ` | `flexible` | 4.4 A | 3.726 A | 3.758 A | 0.219 A | 0.224 A |
| `8UVZ` | `flexible` | 5.101 A | 0.741 A | 0.741 A | 0.286 A | 0.211 A |
| `7E2S` | `flexible` | 1.302 A | 1.302 A | 1.371 A | 0.454 A | 0.274 A |
| `7Z09` | `flexible` | 9.943 A | 9.767 A | 9.717 A | 0.873 A | 0.89 A |
| `7TBR` | `flexible` | 1.436 A | 1.72 A | 1.429 A | 0.322 A | 0.218 A |
