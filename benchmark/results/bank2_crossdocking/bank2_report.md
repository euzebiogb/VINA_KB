# Bank 2 Cross-Docking Report (20 True Apo-Holo Pairs)

## Overall Performance vs. Vanilla Vina (`V0_cross`) and Holo Upper Bound (`V0_holo`)

| Pipeline | Top-1 <= 2.0A | Top-3 <= 2.0A | Top-9 <= 2.0A | Top-1 <= 2.5A | Med RMSD | Clashing (<2A) Top-1 | Large Deform (>=1A) Top-1 | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0 (Holo Upper-Bound Redock)** | **40.0%** | 60.0% | 75.0% | 45.0% | **3.470 A** | 75.0% | 44.4% | 5460 |
| **V0 (Vanilla Vina 1.1.2 Cross-Dock)** | **10.0%** | 25.0% | 40.0% | 25.0% | **4.494 A** | 0.0% | 11.1% | 5577 |
| **V3a (C++ SVGD + MAP-Elites + CMA)** | **10.0%** | 20.0% | 35.0% | 25.0% | **5.185 A** | 0.0% | 11.1% | 8135 |
| **V3b (V3a + B-Factor DRO 0.35)** | **10.0%** | 25.0% | 35.0% | 25.0% | **4.746 A** | 0.0% | 11.1% | 8202 |
| **V3b-DRO0.6 (V3a + B-Factor DRO 0.60)** | **10.0%** | 25.0% | 35.0% | 25.0% | **5.181 A** | 0.0% | 11.1% | 8251 |
| **V4a (C++ V3b + V2.1 HF Rescore)** | **20.0%** | 40.0% | 45.0% | 30.0% | **4.151 A** | 0.0% | 22.2% | 8333 |
| **V4b (C++ V3b + V2.1 6D MF-RBF)** | **20.0%** | 40.0% | 45.0% | 30.0% | **4.167 A** | 0.0% | 22.2% | 8361 |
| **V4-S1 (Fast ex=4 + V2.1 Rescore)** | **10.0%** | 30.0% | 35.0% | 30.0% | **3.748 A** | 0.0% | 11.1% | 2868 |

## Head-to-Head (`V4b_cross` vs `V0_cross`)
- **Rescues (V0 > 2.0 A -> V4b <= 2.0 A):** 2 — `5JSV_vs_2OKO` (2.03 -> 1.65 A), `5OGH_vs_1DY5` (8.16 -> 1.89 A)
- **Regressions (V0 <= 2.0 A -> V4b > 2.0 A):** 0 — None
