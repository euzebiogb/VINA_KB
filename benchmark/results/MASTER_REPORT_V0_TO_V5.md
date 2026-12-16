# Master Benchmark Report: V0 -> V5 (All 4 Tracks Completed)

## 1. Zero-Leakage Audit Across All Splits
- Verified `zero_leakage_verified = True` across `Train-Pre2020` (`N = 158`, max release `2019-12-04`), `Bank 1` (`N = 30`, min `2021-08-25`), `Bank 2` (`N = 20` Apo/Holo pairs), and `Bank 4` (`N = 50`, min `2020-01-01`).
- Zero overlap in PDB IDs, UniProt accessions, or ligand `comp_id` across every pair of splits.

## 2. Bank 1 — Redocking Speed & Accuracy (30 Post-2021 Complexes, `--cpu 4`)

| Version / Pipeline | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Med RMSD | Med Drift | Rigid Top-1 | Medium Top-1 | Flex Top-1 | Time (ms/lig) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0: Vanilla Vina 1.1.2** | **46.7%** | 60.0% | 66.7% | **3.135 A** | 0.364 A | 40.0% | 70.0% | 30.0% | 7681 |
| **V1c: C++ 168x17 KB Residual** | **30.0%** | 36.7% | 53.3% | **5.393 A** | 0.582 A | 20.0% | 50.0% | 20.0% | 7877 |
| **V3a: C++ SVGD+MAP-Elites+CMA** | **50.0%** | 63.3% | 66.7% | **1.912 A** | 0.364 A | 40.0% | 70.0% | 40.0% | 10564 |
| **V3b: V3a + B-Factor DRO Grid** | **43.3%** | 66.7% | 70.0% | **3.176 A** | 0.364 A | 30.0% | 60.0% | 40.0% | 10842 |
| **V4-S1 (Native C++ Fast ex=4 + V2.1)** | **46.7%** | 63.3% | 70.0% | **2.415 A** | 0.364 A | 30.0% | 60.0% | 50.0% | 3859 |
| **V4a (Native C++ V3b + V2.1 Rescore)** | **53.3%** | 63.3% | 66.7% | **1.532 A** | 0.364 A | 40.0% | 70.0% | 50.0% | 11175 |
| **V4b (Native C++ V3b + V2.1 MF-RBF)** | **53.3%** | 63.3% | 66.7% | **1.533 A** | 0.326 A | 40.0% | 70.0% | 50.0% | 11007 |
| **V5: CARC Cascade (alpha=0.10, 46.7% S1-exit)** | **50.0%** | — | — | — | — | — | — | — | 9383 (1.17x) |

## 3. Bank 2 — Apo/Holo Cross-Docking (20 True Apo-Holo Pairs, `--cpu 4`)

| Version / Pipeline | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Top-1 <= 2.5A | Med RMSD | Time (ms/lig) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0-Holo (Upper-Bound Redock)** | 40.0% | 60.0% | 75.0% | 45.0% | 3.470 A | 5460 |
| **V0-Cross (Vanilla Vina 1.1.2)** | 10.0% | 25.0% | 40.0% | 25.0% | 4.494 A | 5577 |
| **V3b-Cross (C++ Search + DRO 0.35)** | 10.0% | 25.0% | 35.0% | 25.0% | 4.746 A | 8202 |
| **V4-S1-Cross (Native C++ Fast ex=4)** | 10.0% | 30.0% | 35.0% | 30.0% | 3.748 A | 2868 |
| **V4a-Cross (Native C++ V3b + V2.1)** | **20.0%** | **40.0%** | **45.0%** | **30.0%** | 4.151 A | 8333 |
| **V4b-Cross (Native C++ V3b + V2.1 MF-RBF)** | **20.0%** | **40.0%** | **45.0%** | **30.0%** | 4.167 A | 8361 |
| **V5-Cross (CARC alpha=0.05, tau=0.85, 0% excess miss)** | **20.0%** | — | — | — | — | 11229 |

## 4. V5 Conformal Cascade (CARC/CRC) & ConfDock Atom-Level UQ Summary
See full details in [v5_conformal_report.md](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v5_conformal/v5_conformal_report.md).
