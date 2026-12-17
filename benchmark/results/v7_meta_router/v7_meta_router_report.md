# Vina-KB V7: Instance-Specific Algorithm Selection + Explicit Conformal Abstention ('Intractable Cases')

## 1. Zero-Leakage Protocol
- **Training (`Train-Pre2020`, `N = 158`):** 5-fold UniProt-grouped `StratifiedGroupKFold` selected model families without touching any calibration or blind test set, then refit on all `N = 158` complexes.
- **Conformal Calibration (`Bank 4`, `N = 50`):** Calibrated finite-sample Conformal Risk Control (CRC) thresholds $\hat{\tau}(\alpha)$ on frozen V7 probabilities (`0%` UniProt/PDB overlap with Train).
- **Blind Evaluation (`PoseBusters N = 227`, `Bank 1 N = 30`, `Bank 2-40 N = 40`):** Zero tuning or peeking.

## 2. Model Family Selection on Train-Pre2020 (5-Fold UniProt-Grouped CV)
| Target | Feature Mode | Selected Family | OOF Routed Acc (l=0) | OOF Routed Tradeoff (l=0.02) | OOF Brier | OOF All-Fail AUROC | OOF All-Fail AUPRC |
|---|---|---|---|---|---|---|---|
| `top1_2A` | `V7-Pre` | `HistGB_d2` | 48.73% | 50.00% | 0.1857 | 0.8144 | 0.7785 |
| `top1_2A` | `V7-Online` | `ShallowRF` | 49.37% | 49.37% | 0.1604 | 0.8575 | 0.8316 |
| `pb_valid_2A` | `V7-Pre` | `HistGB_d2` | 48.73% | 48.10% | 0.1939 | 0.8186 | 0.7921 |
| `pb_valid_2A` | `V7-Online` | `ShallowRF` | 47.47% | 47.47% | 0.1685 | 0.8451 | 0.8323 |

## 3. Blind Evaluation Summary (Top-1 <= 2.0 A & PB-Valid <= 2.0 A)
| Cohort (N) | Target | SBS (Best Single) | V0 (Vanilla) | V7-Pre (Acc / Tradeoff) | V7-Online (Acc / Tradeoff) | Oracle (VBS) | All-Fail (Intractable) | V7-Online vs SBS McNemar p | V7-Online Intractable AUROC / AUPRC |
|---|---|---|---|---|---|---|---|---|---|
| PoseBusters (227) | `top1_2A` | `v4_s1` (77.5%) | 73.6% | 76.7% / 76.7% | **76.7% / 77.5%** | 85.5% | 14.5% (33) | +4/-4 (p=1.0000) | **0.871** / 0.520 |
| PoseBusters (227) | `pb_valid_2A` | `v4_s1` (68.7%) | 64.3% | 66.5% / 66.5% | **67.0% / 67.0%** | 74.9% | 25.1% (57) | +2/-6 (p=0.2891) | **0.755** / 0.509 |
| Bank 1 (30) | `top1_2A` | `v4b` (53.3%) | 46.7% | 50.0% / 50.0% | **46.7% / 46.7%** | 56.7% | 43.3% (13) | +0/-2 (p=0.5000) | **0.860** / 0.831 |
| Bank 1 (30) | `pb_valid_2A` | `v4b` (53.3%) | 46.7% | 46.7% / 46.7% | **46.7% / 50.0%** | 56.7% | 43.3% (13) | +0/-1 (p=1.0000) | **0.873** / 0.853 |
| Bank 2-40 Apo/Holo (40) | `top1_2A` | `v4b` (20.0%) | 17.5% | 17.5% / 17.5% | **20.0% / 20.0%** | 27.5% | 72.5% (29) | +0/-0 (p=1.0000) | **0.696** / 0.878 |
| Bank 2-40 Apo/Holo (40) | `pb_valid_2A` | `v4b` (17.5%) | 15.0% | 17.5% / 17.5% | **17.5% / 17.5%** | 25.0% | 75.0% (30) | +0/-0 (p=1.0000) | **0.677** / 0.881 |

## 4. Conformal Abstention ('Intractable Cases') on Blind PoseBusters (N = 227) & Bank 2-40 (N = 40)
| Cohort | Mode | Alpha | Cal Tau (`p_solv >= tau`) | Coverage (%) | Abstained (%) | Accepted All-Fail Leak (%) | Accepted Routed Success (%) | Abstained True All-Fail Precision (%) |
|---|---|---|---|---|---|---|---|---|
| PoseBusters (227) | `V7-Pre` | alpha_0.10 | 0.990 | 0.0% | 100.0% | None | None | 14.5 |
| PoseBusters (227) | `V7-Pre` | alpha_0.15 | 0.645 | 61.2% | 38.8% | 5.8 | 85.6 | 28.4 |
| PoseBusters (227) | `V7-Pre` | alpha_0.20 | 0.580 | 72.2% | 27.8% | 6.1 | 86.6 | 36.5 |
| PoseBusters (227) | `V7-Pre` | alpha_0.25 | 0.540 | 77.1% | 22.9% | 6.9 | 85.7 | 40.4 |
| PoseBusters (227) | `V7-Online` | alpha_0.10 | 0.990 | 0.0% | 100.0% | None | None | 14.5 |
| PoseBusters (227) | `V7-Online` | alpha_0.15 | 0.650 | 51.1% | 48.9% | 0.9 | 95.7 | 28.8 |
| PoseBusters (227) | `V7-Online` | alpha_0.20 | 0.635 | 53.3% | 46.7% | 0.8 | 95.0 | 30.2 |
| PoseBusters (227) | `V7-Online` | alpha_0.25 | 0.430 | 82.4% | 17.6% | 8.0 | 85.6 | 45.0 |
| Bank 2-40 (40) | `V7-Pre` | alpha_0.10 | 0.990 | 0.0% | 100.0% | None | None | 72.5 |
| Bank 2-40 (40) | `V7-Pre` | alpha_0.15 | 0.645 | 30.0% | 70.0% | 66.7 | 16.7 | 75.0 |
| Bank 2-40 (40) | `V7-Pre` | alpha_0.20 | 0.580 | 40.0% | 60.0% | 68.8 | 12.5 | 75.0 |
| Bank 2-40 (40) | `V7-Pre` | alpha_0.25 | 0.540 | 47.5% | 52.5% | 73.7 | 10.5 | 71.4 |
| Bank 2-40 (40) | `V7-Online` | alpha_0.10 | 0.990 | 0.0% | 100.0% | None | None | 72.5 |
| Bank 2-40 (40) | `V7-Online` | alpha_0.15 | 0.650 | 2.5% | 97.5% | 100.0 | 0.0 | 71.8 |
| Bank 2-40 (40) | `V7-Online` | alpha_0.20 | 0.635 | 2.5% | 97.5% | 100.0 | 0.0 | 71.8 |
| Bank 2-40 (40) | `V7-Online` | alpha_0.25 | 0.430 | 45.0% | 55.0% | 66.7 | 16.7 | 77.3 |

## 5. Solver Selection Breakdown (`V7-Pre` / `V7-Online` on Blind PoseBusters Top-1)
- **`V7-Pre`:** counts={'v0': 28, 'v4_s1': 63, 'v4b': 60, 'v6a': 28, 'v6b': 48}, median time=10196.2 ms (vs V0=8346 ms, V4-S1=6460 ms, V6a=17291 ms), median RMSD=0.859 A.
- **`V7-Online`:** counts={'v0': 3, 'v4_s1': 94, 'v4b': 52, 'v6a': 20, 'v6b': 58}, median time=14251.2 ms (vs V0=8346 ms, V4-S1=6460 ms, V6a=17291 ms), median RMSD=0.868 A.
