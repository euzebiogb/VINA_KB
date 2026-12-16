# Comparison: V0 vs. V2a (Cross-Domain Rescore) vs. V2b (March & Willcox MF-RBF Refine)

## Overall Summary (Bank 1 — 30 complexes)

| Variant | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Median Top-1 RMSD | Median Native Drift | Total Time (ms/lig) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_vanilla` | **50.0%** | 63.3% | 66.7% | 1.912 A | 0.364 A | 10563.9 |
| `v2a_rescore` | **50.0%** | 63.3% | 66.7% | 1.894 A | — | 10687.5 (+123.6) |
| `v2b_mf_rbf` | **53.3%** | 66.7% | 66.7% | 1.471 A | 0.306 A | 11338.7 (+774.8) |

## By Stratum (`Top-1 <= 2.0 A` / Median RMSD)

| Variant | Rigid | Medium | Flexible |
| --- | --- | --- | --- |
| `v0_vanilla` | 40.0% (5.18 A) | 70.0% (0.941 A) | 40.0% (3.394 A) |
| `v2a_rescore` | 40.0% (4.27 A) | 60.0% (1.041 A) | 50.0% (2.955 A) |
| `v2b_mf_rbf` | 40.0% (4.263 A) | 70.0% (0.964 A) | 50.0% (2.96 A) |

## Component Ablation (`V2a` Top-1 <= 2.0 A)

| Component | Top-1 <= 2A |
| --- | ---: |
| `v0_baseline` | 50.0% |
| `v2_plus_hbonds` | 50.0% |
| `v2_plus_pi_halogen` | 46.7% |
| `v2_plus_elec_desolv` | 50.0% |
| `v2_plus_sinkhorn` | 50.0% |
| `v2_plus_lrt` | 53.3% |
| `v2a_full_rescore` | 50.0% |

## Per-Complex Trajectory (`V0` -> `V2a` -> `V2b`)

| PDB | Stratum | V0 Top-1 | V2a Top-1 | V2b Top-1 | V0 Drift | V2b Drift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `32MA` | `rigid` | 0.891 A | 0.891 A | 0.892 A | 0.328 A | 0.377 A |
| `39CY` | `rigid` | 7.353 A | 4.176 A | 4.175 A | 0.493 A | 2.523 A |
| `9PJJ` | `rigid` | 0.856 A | 0.856 A | 0.856 A | 0.874 A | 0.682 A |
| `20YI` | `rigid` | 4.363 A | 4.363 A | 4.351 A | 0.269 A | 0.246 A |
| `36ZI` | `rigid` | 10.0 A | 10.0 A | 10.021 A | 0.206 A | 0.153 A |
| `46DZ` | `rigid` | 5.997 A | 5.997 A | 5.975 A | 0.912 A | 0.423 A |
| `25TZ` | `rigid` | 0.395 A | 0.395 A | 0.399 A | 0.385 A | 0.366 A |
| `34CJ` | `rigid` | 8.49 A | 5.382 A | 5.387 A | 0.233 A | 0.227 A |
| `9T3K` | `rigid` | 1.271 A | 1.271 A | 1.273 A | 0.424 A | 0.4 A |
| `9ZVS` | `rigid` | 7.856 A | 6.932 A | 8.08 A | 0.566 A | 0.512 A |
| `12RQ` | `medium` | 1.19 A | 2.279 A | 1.234 A | 0.98 A | 0.554 A |
| `26WV` | `medium` | 0.692 A | 0.692 A | 0.695 A | 0.179 A | 0.133 A |
| `27SG` | `medium` | 11.717 A | 11.717 A | 11.728 A | 0.69 A | 0.246 A |
| `32LW` | `medium` | 0.44 A | 0.44 A | 0.417 A | 0.473 A | 0.374 A |
| `9T7Y` | `medium` | 1.39 A | 1.39 A | 1.411 A | 0.455 A | 0.558 A |
| `7G0Z` | `medium` | 5.055 A | 5.055 A | 5.069 A | 0.204 A | 0.174 A |
| `7APW` | `medium` | 0.324 A | 0.324 A | 0.32 A | 0.344 A | 0.18 A |
| `8PB5` | `medium` | 0.685 A | 0.685 A | 0.692 A | 0.278 A | 0.238 A |
| `7OUZ` | `medium` | 0.343 A | 0.343 A | 0.342 A | 0.242 A | 0.255 A |
| `7P1Q` | `medium` | 3.907 A | 3.907 A | 3.935 A | 0.285 A | 0.151 A |
| `32LV` | `flexible` | 8.092 A | 8.092 A | 7.854 A | 0.6 A | 0.399 A |
| `9TCT` | `flexible` | 0.736 A | 0.736 A | 0.734 A | 0.266 A | 0.171 A |
| `9T9K` | `flexible` | 0.543 A | 0.543 A | 0.544 A | 0.132 A | 0.128 A |
| `9ONU` | `flexible` | 2.389 A | 1.509 A | 1.503 A | 0.846 A | 0.574 A |
| `9XIJ` | `flexible` | 6.686 A | 6.686 A | 6.967 A | 0.615 A | 0.331 A |
| `7FEZ` | `flexible` | 4.4 A | 4.4 A | 4.417 A | 0.219 A | 0.376 A |
| `8UVZ` | `flexible` | 5.101 A | 5.101 A | 5.101 A | 0.286 A | 0.208 A |
| `7E2S` | `flexible` | 1.302 A | 1.302 A | 1.309 A | 0.454 A | 0.248 A |
| `7Z09` | `flexible` | 9.943 A | 9.767 A | 9.774 A | 0.873 A | 0.794 A |
| `7TBR` | `flexible` | 1.436 A | 1.436 A | 1.439 A | 0.322 A | 0.282 A |
