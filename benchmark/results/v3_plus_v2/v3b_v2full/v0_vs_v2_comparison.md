# Comparison: V0 vs. V2a (Cross-Domain Rescore) vs. V2b (March & Willcox MF-RBF Refine)

## Overall Summary (Bank 1 — 30 complexes)

| Variant | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Median Top-1 RMSD | Median Native Drift | Total Time (ms/lig) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_vanilla` | **43.3%** | 66.7% | 70.0% | 3.176 A | 0.364 A | 10841.8 |
| `v2a_rescore` | **56.7%** | 60.0% | 70.0% | 1.364 A | — | 10958.8 (+117.0) |
| `v2b_mf_rbf` | **56.7%** | 60.0% | 70.0% | 1.475 A | 0.297 A | 11793.5 (+951.7) |

## By Stratum (`Top-1 <= 2.0 A` / Median RMSD)

| Variant | Rigid | Medium | Flexible |
| --- | --- | --- | --- |
| `v0_vanilla` | 30.0% (5.186 A) | 60.0% (1.038 A) | 40.0% (4.848 A) |
| `v2a_rescore` | 40.0% (3.154 A) | 70.0% (0.778 A) | 60.0% (1.341 A) |
| `v2b_mf_rbf` | 40.0% (3.257 A) | 70.0% (0.805 A) | 60.0% (1.475 A) |

## Component Ablation (`V2a` Top-1 <= 2.0 A)

| Component | Top-1 <= 2A |
| --- | ---: |
| `v0_baseline` | 43.3% |
| `v2_plus_hbonds` | 50.0% |
| `v2_plus_pi_halogen` | 46.7% |
| `v2_plus_elec_desolv` | 46.7% |
| `v2_plus_sinkhorn` | 46.7% |
| `v2_plus_lrt` | 50.0% |
| `v2a_full_rescore` | 56.7% |

## Per-Complex Trajectory (`V0` -> `V2a` -> `V2b`)

| PDB | Stratum | V0 Top-1 | V2a Top-1 | V2b Top-1 | V0 Drift | V2b Drift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `32MA` | `rigid` | 2.447 A | 0.777 A | 0.721 A | 0.328 A | 0.279 A |
| `39CY` | `rigid` | 7.377 A | 4.17 A | 4.415 A | 0.493 A | 2.73 A |
| `9PJJ` | `rigid` | 0.861 A | 2.137 A | 2.181 A | 0.874 A | 0.686 A |
| `20YI` | `rigid` | 4.364 A | 4.364 A | 4.334 A | 0.269 A | 0.305 A |
| `36ZI` | `rigid` | 10.028 A | 7.45 A | 7.45 A | 0.206 A | 0.138 A |
| `46DZ` | `rigid` | 6.008 A | 1.337 A | 1.381 A | 0.912 A | 0.554 A |
| `25TZ` | `rigid` | 0.82 A | 0.82 A | 0.831 A | 0.385 A | 0.302 A |
| `34CJ` | `rigid` | 8.506 A | 5.381 A | 5.391 A | 0.233 A | 0.312 A |
| `9T3K` | `rigid` | 1.285 A | 1.311 A | 1.286 A | 0.424 A | 0.624 A |
| `9ZVS` | `rigid` | 7.833 A | 8.075 A | 8.126 A | 0.566 A | 0.505 A |
| `12RQ` | `medium` | 2.248 A | 4.702 A | 4.615 A | 0.98 A | 0.701 A |
| `26WV` | `medium` | 0.683 A | 0.683 A | 0.684 A | 0.179 A | 0.14 A |
| `27SG` | `medium` | 11.757 A | 9.795 A | 12.017 A | 0.69 A | 0.614 A |
| `32LW` | `medium` | 0.455 A | 0.455 A | 0.461 A | 0.473 A | 0.407 A |
| `9T7Y` | `medium` | 1.391 A | 1.391 A | 1.781 A | 0.455 A | 0.341 A |
| `7G0Z` | `medium` | 5.062 A | 5.062 A | 5.067 A | 0.204 A | 0.163 A |
| `7APW` | `medium` | 0.329 A | 0.329 A | 0.323 A | 0.344 A | 0.173 A |
| `8PB5` | `medium` | 0.684 A | 0.684 A | 0.727 A | 0.278 A | 0.293 A |
| `7OUZ` | `medium` | 0.327 A | 0.327 A | 0.305 A | 0.242 A | 0.2 A |
| `7P1Q` | `medium` | 3.905 A | 0.873 A | 0.884 A | 0.285 A | 0.15 A |
| `32LV` | `flexible` | 7.901 A | 5.405 A | 7.941 A | 0.6 A | 0.26 A |
| `9TCT` | `flexible` | 0.738 A | 0.738 A | 0.741 A | 0.266 A | 0.149 A |
| `9T9K` | `flexible` | 0.588 A | 0.588 A | 0.597 A | 0.132 A | 0.124 A |
| `9ONU` | `flexible` | 1.418 A | 1.418 A | 1.382 A | 0.846 A | 0.543 A |
| `9XIJ` | `flexible` | 6.7 A | 6.911 A | 7.455 A | 0.615 A | 0.33 A |
| `7FEZ` | `flexible` | 4.471 A | 4.471 A | 4.47 A | 0.219 A | 0.224 A |
| `8UVZ` | `flexible` | 5.225 A | 1.024 A | 1.024 A | 0.286 A | 0.211 A |
| `7E2S` | `flexible` | 1.263 A | 1.263 A | 1.314 A | 0.454 A | 0.274 A |
| `7Z09` | `flexible` | 7.285 A | 10.091 A | 10.126 A | 0.873 A | 0.89 A |
| `7TBR` | `flexible` | 10.628 A | 1.127 A | 1.569 A | 0.322 A | 0.218 A |
