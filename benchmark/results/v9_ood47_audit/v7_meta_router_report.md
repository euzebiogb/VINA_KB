# Vina-KB V7: Instance-Specific Algorithm Selection + Explicit Conformal Abstention ('Intractable Cases')

## 1. Zero-Leakage Protocol
- **Training (`Train-Pre2020`, `N = 180`):** 5-fold UniProt-grouped `StratifiedGroupKFold` selected model families without touching any calibration or blind test set, then refit on all `N = 158` complexes.
- **Conformal Calibration (`Bank 4`, `N = 59`):** Calibrated finite-sample Conformal Risk Control (CRC) thresholds $\hat{\tau}(\alpha)$ on frozen V7 probabilities (`0%` UniProt/PDB overlap with Train).
- **Blind Evaluation (`PoseBusters N = 227`, `Bank 1 N = 30`, `Bank 2-40 N = 40`):** Zero tuning or peeking.

## 2. Model Family Selection on Train-Pre2020 (5-Fold UniProt-Grouped CV)
| Target | Feature Mode | Selected Family | OOF Routed Acc (l=0) | OOF Routed Tradeoff (l=0.02) | OOF Brier | OOF All-Fail AUROC | OOF All-Fail AUPRC |
|---|---|---|---|---|---|---|---|
| `top1_2A` | `V7-Pre` | `LogReg_L2` | 47.78% | 47.78% | 0.2054 | 0.8075 | 0.7879 |
| `top1_2A` | `V7-Online` | `ShallowRF` | 49.44% | 48.89% | 0.1675 | 0.8589 | 0.8342 |
| `pb_valid_2A` | `V7-Pre` | `ShallowRF` | 45.00% | 43.89% | 0.1995 | 0.7982 | 0.7752 |
| `pb_valid_2A` | `V7-Online` | `ShallowRF` | 45.00% | 45.56% | 0.1783 | 0.8435 | 0.8291 |

## 3. Blind Evaluation Summary (Top-1 <= 2.0 A & PB-Valid <= 2.0 A)
| Cohort (N) | Target | SBS (Best Single) | V0 (Vanilla) | V7-Pre (Acc / Tradeoff) | V7-Online (Acc / Tradeoff) | Oracle (VBS) | All-Fail (Intractable) | V7-Online vs SBS McNemar p | V7-Online Intractable AUROC / AUPRC |
|---|---|---|---|---|---|---|---|---|---|
| PoseBusters (227) | `top1_2A` | `v4_s1` (77.5%) | 73.6% | 76.7% / 76.2% | **77.5% / 77.5%** | 85.5% | 14.5% (33) | +2/-2 (p=1.0000) | **0.853** / 0.499 |
| PoseBusters (227) | `pb_valid_2A` | `v4_s1` (68.7%) | 64.3% | 67.4% / 67.0% | **65.2% / 67.4%** | 74.9% | 25.1% (57) | +1/-4 (p=0.3750) | **0.749** / 0.490 |
| Bank 1 (30) | `top1_2A` | `v4b` (53.3%) | 46.7% | 46.7% / 46.7% | **46.7% / 46.7%** | 56.7% | 43.3% (13) | +0/-2 (p=0.5000) | **0.842** / 0.823 |
| Bank 1 (30) | `pb_valid_2A` | `v4b` (53.3%) | 46.7% | 46.7% / 46.7% | **46.7% / 50.0%** | 56.7% | 43.3% (13) | +0/-1 (p=1.0000) | **0.851** / 0.838 |
| Bank 2-40 Apo/Holo (40) | `top1_2A` | `v4b` (20.0%) | 17.5% | 20.0% / 20.0% | **20.0% / 20.0%** | 27.5% | 72.5% (29) | +0/-0 (p=1.0000) | **0.693** / 0.874 |
| Bank 2-40 Apo/Holo (40) | `pb_valid_2A` | `v4b` (17.5%) | 15.0% | 17.5% / 17.5% | **17.5% / 17.5%** | 25.0% | 75.0% (30) | +0/-0 (p=1.0000) | **0.647** / 0.873 |

## 4. Conformal Abstention ('Intractable Cases') on Blind PoseBusters (N = 227) & Bank 2-40 (N = 40)
| Cohort | Mode | Alpha | Cal Tau (`p_solv >= tau`) | Coverage (%) | Abstained (%) | Accepted All-Fail Leak (%) | Accepted Routed Success (%) | Abstained True All-Fail Precision (%) |
|---|---|---|---|---|---|---|---|---|
| PoseBusters (227) | `V7-Pre` | alpha_0.10 | 0.990 | 1.8% | 98.2% | 25.0 | 75.0 | 14.3 |
| PoseBusters (227) | `V7-Pre` | alpha_0.15 | 0.680 | 65.6% | 34.4% | 6.7 | 87.2 | 29.5 |
| PoseBusters (227) | `V7-Pre` | alpha_0.20 | 0.640 | 70.0% | 30.0% | 9.4 | 84.9 | 26.5 |
| PoseBusters (227) | `V7-Pre` | alpha_0.25 | 0.460 | 82.4% | 17.6% | 10.7 | 81.3 | 32.5 |
| PoseBusters (227) | `V7-Online` | alpha_0.10 | 0.990 | 0.0% | 100.0% | None | None | 14.5 |
| PoseBusters (227) | `V7-Online` | alpha_0.15 | 0.650 | 48.0% | 52.0% | 0.0 | 96.3 | 28.0 |
| PoseBusters (227) | `V7-Online` | alpha_0.20 | 0.640 | 50.2% | 49.8% | 0.9 | 95.6 | 28.3 |
| PoseBusters (227) | `V7-Online` | alpha_0.25 | 0.470 | 77.1% | 22.9% | 7.4 | 85.7 | 38.5 |
| Bank 2-40 (40) | `V7-Pre` | alpha_0.10 | 0.990 | 25.0% | 75.0% | 70.0 | 30.0 | 73.3 |
| Bank 2-40 (40) | `V7-Pre` | alpha_0.15 | 0.680 | 90.0% | 10.0% | 69.4 | 22.2 | 100.0 |
| Bank 2-40 (40) | `V7-Pre` | alpha_0.20 | 0.640 | 90.0% | 10.0% | 69.4 | 22.2 | 100.0 |
| Bank 2-40 (40) | `V7-Pre` | alpha_0.25 | 0.460 | 97.5% | 2.5% | 71.8 | 20.5 | 100.0 |
| Bank 2-40 (40) | `V7-Online` | alpha_0.10 | 0.990 | 0.0% | 100.0% | None | None | 72.5 |
| Bank 2-40 (40) | `V7-Online` | alpha_0.15 | 0.650 | 2.5% | 97.5% | 100.0 | 0.0 | 71.8 |
| Bank 2-40 (40) | `V7-Online` | alpha_0.20 | 0.640 | 2.5% | 97.5% | 100.0 | 0.0 | 71.8 |
| Bank 2-40 (40) | `V7-Online` | alpha_0.25 | 0.470 | 35.0% | 65.0% | 64.3 | 21.4 | 76.9 |

## 5. Solver Selection Breakdown (`V7-Pre` / `V7-Online` on Blind PoseBusters Top-1)
- **`V7-Pre`:** counts={'v0': 24, 'v4_s1': 130, 'v4b': 25, 'v6a': 5, 'v6b': 43}, median time=8836.5 ms (vs V0=8346 ms, V4-S1=6460 ms, V6a=17291 ms), median RMSD=0.892 A.
- **`V7-Online`:** counts={'v0': 12, 'v4_s1': 132, 'v4b': 40, 'v6a': 8, 'v6b': 35}, median time=9886.9 ms (vs V0=8346 ms, V4-S1=6460 ms, V6a=17291 ms), median RMSD=0.870 A.
