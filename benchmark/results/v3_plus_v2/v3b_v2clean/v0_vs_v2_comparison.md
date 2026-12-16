# Comparison: V0 vs. V2a (Cross-Domain Rescore) vs. V2b (March & Willcox MF-RBF Refine)

## Overall Summary (Bank 1 — 30 complexes)

| Variant | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Median Top-1 RMSD | Median Native Drift | Total Time (ms/lig) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_vanilla` | **43.3%** | 66.7% | 70.0% | 3.176 A | 0.364 A | 10841.8 |
| `v2a_rescore` | **46.7%** | 66.7% | 70.0% | 2.348 A | — | 10958.2 (+116.4) |
| `v2b_mf_rbf` | **46.7%** | 63.3% | 70.0% | 2.384 A | 0.306 A | 11643.3 (+801.5) |

## By Stratum (`Top-1 <= 2.0 A` / Median RMSD)

| Variant | Rigid | Medium | Flexible |
| --- | --- | --- | --- |
| `v0_vanilla` | 30.0% (5.186 A) | 60.0% (1.038 A) | 40.0% (4.848 A) |
| `v2a_rescore` | 30.0% (4.267 A) | 60.0% (1.038 A) | 50.0% (3.021 A) |
| `v2b_mf_rbf` | 30.0% (4.261 A) | 60.0% (1.049 A) | 50.0% (3.018 A) |

## Component Ablation (`V2a` Top-1 <= 2.0 A)

| Component | Top-1 <= 2A |
| --- | ---: |
| `v0_baseline` | 43.3% |
| `v2_plus_hbonds` | 43.3% |
| `v2_plus_pi_halogen` | 46.7% |
| `v2_plus_elec_desolv` | 46.7% |
| `v2_plus_sinkhorn` | 46.7% |
| `v2_plus_lrt` | 50.0% |
| `v2a_full_rescore` | 46.7% |

## Per-Complex Trajectory (`V0` -> `V2a` -> `V2b`)

| PDB | Stratum | V0 Top-1 | V2a Top-1 | V2b Top-1 | V0 Drift | V2b Drift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `32MA` | `rigid` | 2.447 A | 2.447 A | 2.447 A | 0.328 A | 0.377 A |
| `39CY` | `rigid` | 7.377 A | 4.17 A | 4.163 A | 0.493 A | 2.523 A |
| `9PJJ` | `rigid` | 0.861 A | 0.861 A | 0.861 A | 0.874 A | 0.682 A |
| `20YI` | `rigid` | 4.364 A | 4.364 A | 4.359 A | 0.269 A | 0.246 A |
| `36ZI` | `rigid` | 10.028 A | 9.671 A | 9.945 A | 0.206 A | 0.153 A |
| `46DZ` | `rigid` | 6.008 A | 6.008 A | 6.008 A | 0.912 A | 0.423 A |
| `25TZ` | `rigid` | 0.82 A | 0.82 A | 0.809 A | 0.385 A | 0.366 A |
| `34CJ` | `rigid` | 8.506 A | 5.381 A | 5.377 A | 0.233 A | 0.227 A |
| `9T3K` | `rigid` | 1.285 A | 1.311 A | 1.3 A | 0.424 A | 0.4 A |
| `9ZVS` | `rigid` | 7.833 A | 6.86 A | 8.071 A | 0.566 A | 0.512 A |
| `12RQ` | `medium` | 2.248 A | 2.248 A | 2.321 A | 0.98 A | 0.554 A |
| `26WV` | `medium` | 0.683 A | 0.683 A | 0.691 A | 0.179 A | 0.133 A |
| `27SG` | `medium` | 11.757 A | 11.757 A | 11.753 A | 0.69 A | 0.246 A |
| `32LW` | `medium` | 0.455 A | 0.455 A | 0.427 A | 0.473 A | 0.374 A |
| `9T7Y` | `medium` | 1.391 A | 1.391 A | 1.408 A | 0.455 A | 0.558 A |
| `7G0Z` | `medium` | 5.062 A | 5.062 A | 5.069 A | 0.204 A | 0.174 A |
| `7APW` | `medium` | 0.329 A | 0.329 A | 0.327 A | 0.344 A | 0.18 A |
| `8PB5` | `medium` | 0.684 A | 0.684 A | 0.685 A | 0.278 A | 0.238 A |
| `7OUZ` | `medium` | 0.327 A | 0.327 A | 0.326 A | 0.242 A | 0.255 A |
| `7P1Q` | `medium` | 3.905 A | 3.905 A | 3.939 A | 0.285 A | 0.151 A |
| `32LV` | `flexible` | 7.901 A | 7.901 A | 5.387 A | 0.6 A | 0.399 A |
| `9TCT` | `flexible` | 0.738 A | 0.738 A | 0.737 A | 0.266 A | 0.171 A |
| `9T9K` | `flexible` | 0.588 A | 0.588 A | 0.591 A | 0.132 A | 0.128 A |
| `9ONU` | `flexible` | 1.418 A | 1.418 A | 1.421 A | 0.846 A | 0.574 A |
| `9XIJ` | `flexible` | 6.7 A | 6.7 A | 6.781 A | 0.615 A | 0.331 A |
| `7FEZ` | `flexible` | 4.471 A | 4.471 A | 4.471 A | 0.219 A | 0.376 A |
| `8UVZ` | `flexible` | 5.225 A | 5.225 A | 5.214 A | 0.286 A | 0.208 A |
| `7E2S` | `flexible` | 1.263 A | 1.263 A | 1.263 A | 0.454 A | 0.248 A |
| `7Z09` | `flexible` | 7.285 A | 10.091 A | 10.091 A | 0.873 A | 0.794 A |
| `7TBR` | `flexible` | 10.628 A | 1.57 A | 1.566 A | 0.322 A | 0.282 A |
