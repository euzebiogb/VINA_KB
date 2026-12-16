# V5 Conformal Risk Control & Atom-Specific UQ Report

- **Stage-1 Confidence Model (`LogisticRegression` on observable S1 features):** Trained strictly on Pre-2020 (`N = 158`, S1 Top-1 = `47.5%`).
- **Disjoint Calibration Bank (Bank 4):** `N = 50` complexes (`S1` Top-1 = `46.0%`, `3589 ms`; `S2` Top-1 = `48.0%`, `9633 ms`).
- **Unseen Out-of-Sample Evaluation:** Bank 1 (`N = 30`) and Bank 2 Cross-Docking (`N = 20`).

## 1. Compute-Adaptive Cascade (CARC / CRC vs Naive Selection)

| Target Risk alpha | Selector | Bank 4 Cal Policy tau | Bank 1 Early-Exit | Bank 1 Excess Miss Risk | Bank 1 Top-1 (S2 Ref) | Bank 1 Speedup | Bank 2 Early-Exit | Bank 2 Risk | Bank 2 Speedup |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.05 | **CARC (LTT-Binom, FWER<=0.10)** | `0.85` | 20.0% | 0.0333 | 50.0% (53.3%) | **0.93x** | 0.0% | 0.0000 | **0.74x** |
| 0.05 | **CRC (Angelopoulos 2024)** | `0.4` | 46.7% | 0.0333 | 50.0% (53.3%) | **1.17x** | 20.0% | 0.0500 | **0.89x** |
| 0.05 | **Naive Empirical (Uncalibrated)** | `0.25` | 53.3% | 0.0333 | 50.0% (53.3%) | **1.21x** | 45.0% | 0.0500 | **1.12x** |
| 0.10 | **CARC (LTT-Binom, FWER<=0.10)** | `0.4` | 46.7% | 0.0333 | 50.0% (53.3%) | **1.17x** | 20.0% | 0.0500 | **0.89x** |
| 0.10 | **CRC (Angelopoulos 2024)** | `0.0` | 100.0% | 0.0667 | 46.7% (53.3%) | **2.85x** | 100.0% | 0.1000 | **2.91x** |
| 0.10 | **Naive Empirical (Uncalibrated)** | `0.0` | 100.0% | 0.0667 | 46.7% (53.3%) | **2.85x** | 100.0% | 0.1000 | **2.91x** |
| 0.15 | **CARC (LTT-Binom, FWER<=0.10)** | `0.05` | 90.0% | 0.0667 | 46.7% (53.3%) | **2.04x** | 90.0% | 0.1000 | **2.25x** |
| 0.15 | **CRC (Angelopoulos 2024)** | `0.0` | 100.0% | 0.0667 | 46.7% (53.3%) | **2.85x** | 100.0% | 0.1000 | **2.91x** |
| 0.15 | **Naive Empirical (Uncalibrated)** | `0.0` | 100.0% | 0.0667 | 46.7% (53.3%) | **2.85x** | 100.0% | 0.1000 | **2.91x** |
| 0.20 | **CARC (LTT-Binom, FWER<=0.10)** | `0.0` | 100.0% | 0.0667 | 46.7% (53.3%) | **2.85x** | 100.0% | 0.1000 | **2.91x** |
| 0.20 | **CRC (Angelopoulos 2024)** | `0.0` | 100.0% | 0.0667 | 46.7% (53.3%) | **2.85x** | 100.0% | 0.1000 | **2.91x** |
| 0.20 | **Naive Empirical (Uncalibrated)** | `0.0` | 100.0% | 0.0667 | 46.7% (53.3%) | **2.85x** | 100.0% | 0.1000 | **2.91x** |

## 2. Pose-Set Conformal Risk Control (Mode Ensemble Size Control)

| Target Miss alpha | Calibrated lambda_hat (kcal/mol) | Bank 4 Mean Set Size | Bank 1 Mean Set Size | Bank 1 Cond. Miss | Bank 2 Mean Set Size | Bank 2 Cond. Miss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.60 | 6.26 | 5.77 | 0.0000 | 8.10 | 0.0000 |
| 0.10 | 0.30 | 3.94 | 3.73 | 0.0667 | 5.35 | 0.1000 |
| 0.15 | 0.30 | 3.94 | 3.73 | 0.0667 | 5.35 | 0.1000 |

## 3. ConfDock Atom-Specific Conformalized Quantile Regression (CQR)
- **Atoms Evaluated:** Train-Pre2020 `3828`, Cal Bank 4 `1175`, Test Bank 1 `741`, Test Bank 2 `463`.

| Target Coverage | Split | Method | Empirical Coverage | Mean Radius (A) | Width Reduction vs Split CP | Spearman rho(Q, err) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 80% | Bank 1 (Redock) | **Uniform Split CP** | 79.8% | 4.990 | +0.0% | 0.548 |
| 80% | Bank 1 (Redock) | **Global CQR** | 80.0% | 4.548 | +8.9% | 0.548 |
| 80% | Bank 1 (Redock) | **Local 3-Bin CQR** | 80.6% | 4.682 | +6.2% | 0.548 |
| 80% | Bank 2 (Cross-Dock) | **Uniform Split CP** | 74.9% | 4.990 | +0.0% | 0.251 |
| 80% | Bank 2 (Cross-Dock) | **Global CQR** | 79.9% | 6.072 | -21.7% | 0.251 |
| 80% | Bank 2 (Cross-Dock) | **Local 3-Bin CQR** | 81.2% | 6.149 | -23.2% | 0.251 |
| 90% | Bank 1 (Redock) | **Uniform Split CP** | 88.5% | 7.912 | +0.0% | 0.581 |
| 90% | Bank 1 (Redock) | **Global CQR** | 93.7% | 8.056 | -1.8% | 0.581 |
| 90% | Bank 1 (Redock) | **Local 3-Bin CQR** | 94.1% | 7.998 | -1.1% | 0.581 |
| 90% | Bank 2 (Cross-Dock) | **Uniform Split CP** | 94.2% | 7.912 | +0.0% | 0.204 |
| 90% | Bank 2 (Cross-Dock) | **Global CQR** | 94.8% | 8.774 | -10.9% | 0.204 |
| 90% | Bank 2 (Cross-Dock) | **Local 3-Bin CQR** | 94.6% | 8.580 | -8.4% | 0.204 |
