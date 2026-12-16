# Comparison: V0 (Vanilla Vina 1.1.2) vs. V1 KB Ablations (Bank 1 — 30 complexes)

## Overall Summary

| Variant | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Median Top-1 RMSD | Median Native Drift | Mean Time (ms) | Median Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_vanilla` | **46.7%** | 60.0% | 66.7% | 3.135 A | 0.364 A | 7681.3 | 5660.8 |
| `v1a_scam_dfire` | **0.0%** | 3.3% | 6.7% | 12.643 A | 8.223 A | 14023.4 | 10378.1 |
| `v1b_scam_sm_sobolev` | **16.7%** | 16.7% | 26.7% | 6.33 A | 0.968 A | 9337.1 | 7624.4 |
| `v1c_vina_kb_residual` | **30.0%** | 36.7% | 53.3% | 5.393 A | 0.582 A | 7877.1 | 5481.2 |

## By Stratum (Top-1 <= 2.0 A / Median Top-1 RMSD / Mean Time)

| Variant | Rigid | Medium | Flexible |
| --- | --- | --- | --- |
| `v0_vanilla` | 40.0% (5.079 A, 1918 ms) | 70.0% (1.039 A, 6526 ms) | 30.0% (4.661 A, 14601 ms) |
| `v1a_scam_dfire` | 0.0% (11.903 A, 3130 ms) | 0.0% (12.473 A, 12497 ms) | 0.0% (13.142 A, 26442 ms) |
| `v1b_scam_sm_sobolev` | 10.0% (5.229 A, 2555 ms) | 30.0% (6.201 A, 8200 ms) | 10.0% (7.222 A, 17256 ms) |
| `v1c_vina_kb_residual` | 20.0% (5.496 A, 2274 ms) | 50.0% (2.108 A, 6383 ms) | 20.0% (6.912 A, 14974 ms) |

## Rescues vs. Regressions (`V1c` vs. `V0` Top-1 RMSD)

| PDB | Stratum | V0 Top-1 | V1b Top-1 | V1c Top-1 | V0 Drift | V1c Drift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `32MA` | `rigid` | 0.82 A | 2.117 A | 2.111 A | 0.328 A | 0.445 A |
| `39CY` | `rigid` | 7.495 A | 3.965 A | 6.565 A | 0.493 A | 1.09 A |
| `9PJJ` | `rigid` | 0.858 A | 11.355 A | 0.844 A | 0.874 A | 0.724 A |
| `20YI` | `rigid` | 4.149 A | 7.364 A | 5.6 A | 0.269 A | 0.466 A |
| `36ZI` | `rigid` | 9.99 A | 8.282 A | 10.268 A | 0.206 A | 0.344 A |
| `46DZ` | `rigid` | 6.008 A | 2.058 A | 6.334 A | 0.912 A | 0.837 A |
| `25TZ` | `rigid` | 0.803 A | 1.144 A | 3.335 A | 0.385 A | 0.709 A |
| `34CJ` | `rigid` | 8.476 A | 9.489 A | 6.614 A | 0.233 A | 0.487 A |
| `9T3K` | `rigid` | 1.279 A | 5.297 A | 1.27 A | 0.424 A | 1.054 A |
| `9ZVS` | `rigid` | 7.873 A | 5.162 A | 5.392 A | 0.566 A | 0.556 A |
| `12RQ` | `medium` | 1.534 A | 9.073 A | 1.523 A | 0.98 A | 1.18 A |
| `26WV` | `medium` | 0.307 A | 8.211 A | 1.491 A | 0.179 A | 0.2 A |
| `27SG` | `medium` | 11.764 A | 12.031 A | 11.499 A | 0.69 A | 0.833 A |
| `32LW` | `medium` | 0.453 A | 6.28 A | 2.557 A | 0.473 A | 0.669 A |
| `9T7Y` | `medium` | 1.393 A | 1.236 A | 5.989 A | 0.455 A | 0.641 A |
| `7G0Z` | `medium` | 5.056 A | 0.968 A | 0.775 A | 0.204 A | 0.481 A |
| `7APW` | `medium` | 0.329 A | 6.122 A | 1.66 A | 0.344 A | 0.33 A |
| `8PB5` | `medium` | 0.685 A | 1.214 A | 1.259 A | 0.278 A | 0.342 A |
| `7OUZ` | `medium` | 0.328 A | 5.828 A | 4.264 A | 0.242 A | 0.348 A |
| `7P1Q` | `medium` | 3.894 A | 6.766 A | 5.082 A | 0.285 A | 0.855 A |
| `32LV` | `flexible` | 8.05 A | 8.0 A | 13.478 A | 0.6 A | 0.526 A |
| `9TCT` | `flexible` | 0.735 A | 0.933 A | 0.798 A | 0.266 A | 0.32 A |
| `9T9K` | `flexible` | 0.598 A | 13.581 A | 11.525 A | 0.132 A | 0.268 A |
| `9ONU` | `flexible` | 2.377 A | 9.736 A | 1.921 A | 0.846 A | 0.882 A |
| `9XIJ` | `flexible` | 6.786 A | 6.38 A | 7.845 A | 0.615 A | 0.607 A |
| `7FEZ` | `flexible` | 4.339 A | 2.672 A | 5.457 A | 0.219 A | 0.698 A |
| `8UVZ` | `flexible` | 4.982 A | 3.467 A | 5.394 A | 0.286 A | 0.315 A |
| `7E2S` | `flexible` | 1.273 A | 9.136 A | 6.261 A | 0.454 A | 0.801 A |
| `7Z09` | `flexible` | 10.277 A | 7.457 A | 7.563 A | 0.873 A | 2.416 A |
| `7TBR` | `flexible` | 10.57 A | 6.987 A | 10.484 A | 0.322 A | 0.509 A |
