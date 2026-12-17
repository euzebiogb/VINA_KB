# Vina-KB V8 Incremental Ladder Report (V8a -> V8b -> V8c)

## 1. Zero-Leakage Calibration & Evaluation Protocol
- **V8a (`Post-Docking 2-Stage Soft-Core -> MMFF94s`):** Parameters calibrated strictly on `Bank 4 (N=50)`: `{'k_tether': 10.0, 'w_rep': 50.0, 'mode': 'triggered'}` (`36.0% -> 46.0%` `PB-Valid & <= 2.0 A` on Bank 4).
- **V8b (`Native C++ Vinardo + --soft_repulsion`):** Policy calibrated strictly on `Bank 4 (N=50)`: `sel_a25_vinardo` (`tau=0.43`, triggered on `V7-Online` Intractable Cases).
- **V8c (`KORP-PL-Inspired Backbone 3D Potential + OpenMM 8.6 Flex-Pocket`):** Backbone potential trained strictly on `Train-Pre2020 (N=158)`; `(pool_mode=s1_only, w_bb=0.0)` selected strictly on `Bank 4 (N=50)`.

## 2. PoseBusters Blind Benchmark (N = 227)
| Stage | Top-1 <= 2.0 A | PB-Valid (%) | PB-Valid & <= 2.0 A | Med RMSD (A) | Med Time (ms) | Notes |
|---|---|---|---|---|---|---|
| **V0 (Vanilla Vina)** | 73.6% | 84.6% | **64.3%** | 0.893 | 8346.2 | Baseline Vina 1.1.2 (exh=8) |
| **V4-S1 (Fast Base)** | 77.5% | 84.6% | **68.7%** | 0.849 | 6460.5 | MAP-Elites+SVGD+CMA+V2.1 (exh=4) |
| **V8a (+SoftCore MMFF94s)** | 77.5% | 98.7% | **76.7%** | 0.849 | 6966.6 | 2-stage soft-core -> MMFF94s (264ms mean) |
| **V8b (+Vinardo Rescue)** | 77.5% | 98.7% | **76.2%** | 0.848 | 8023.7 | V7-Online a=0.25 (40 trig) -> vinardo + V8a |
| **V8c (+Backbone Pool)** | 77.5% | 98.7% | **76.7%** | 0.849 | 6548.6 | KORP-BB rescorer (mode=s1_only, w_bb=0.0) |
| **V8c (+OpenMM FlexPocket)** | 77.1% | 98.7% | **76.2%** | 0.853 | 7426.9 | OpenMM 2-stage flex (40/40 ok) |
- **Multi-Engine Top-20 Pool Oracle (`V4-S1 + Vinardo + Vinardo-Soft`):** **94.7%** (proving `+17.2 pp` ranking headroom above `77.5%`).
- **Key Statistical Test (`V8a` vs `V4-S1`):** `PB-Valid` `+32 / -0` ($p = 4.66e-10$); `PB-Valid & <= 2.0 A` `+18 / -0` (`68.7% -> 76.7%`, $p = 7.63e-06$); `Wilcoxon RMSD` $p = 0.0142$.
- **Standalone Vinardo vs V4-S1 (`PoseBusters`):** `Vinardo (+V8a)` = 72.2% Top-1 / 70.9% PB&2A; `Vinardo-Soft (+V8a)` = 52.4% Top-1.

## 3. Bank 2-40 Apo/Holo Blind Benchmark (N = 40)
| Stage | Top-1 <= 2.0 A | PB-Valid (%) | PB-Valid & <= 2.0 A | Med RMSD (A) | Med Time (ms) | Notes |
|---|---|---|---|---|---|---|
| **V0 (Vanilla Vina)** | 17.5% | 92.5% | **15.0%** | 3.995 | 5669.4 | Baseline Vina 1.1.2 (exh=8) |
| **V4-S1 (Fast Base)** | 17.5% | 77.5% | **15.0%** | 3.848 | 4933.6 | MAP-Elites+SVGD+CMA+V2.1 (exh=4) |
| **V8a (+SoftCore MMFF94s)** | 17.5% | 97.5% | **15.0%** | 3.848 | 4992.2 | 2-stage soft-core -> MMFF94s (269ms mean) |
| **V8b (+Vinardo Rescue)** | 7.5% | 97.5% | **5.0%** | 5.634 | 9973.7 | V7-Online a=0.25 (22 trig) -> vinardo + V8a |
| **V8c (+Backbone Pool)** | 17.5% | 97.5% | **15.0%** | 3.848 | 4937.9 | KORP-BB rescorer (mode=s1_only, w_bb=0.0) |
| **V8c (+OpenMM FlexPocket)** | 17.5% | 97.5% | **15.0%** | 3.883 | 6215.6 | OpenMM 2-stage flex (22/22 ok) |
- **Multi-Engine Top-20 Pool Oracle (`Bank 2-40`):** **52.5%** (vs `17.5%` Top-1, `+35.0 pp` ranking/Apo-rescue headroom).
- **V8a vs V4-S1 (`Bank 2-40`):** `PB-Valid` `77.5% -> 97.5%` (`+8 / -0`, $p = 0.0078$); `Wilcoxon RMSD` $p = 0.0077$.
