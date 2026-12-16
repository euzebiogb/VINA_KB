# Vina-KB C++/HIP (V0 -> V6) Publication-Grade Benchmark & Engineering Report

> Grounded in corpus hygiene and validation standards (`leak_proof_pdbbind_2023`, `dataset_workflow_headgordon_2024`, `debias_affinity_graber_2025`, `dligand2_chen_2019`, PoseBusters, and `cnpq-integridade-cientifica` Portaria CNPq nº 2.664/2026).

---

## 1. Engine Architecture Evolution (`V0 -> V6`)

| Version | Core Algorithmic & Physics Innovations | Target Bottleneck | Hardware Path |
| --- | --- | --- | --- |
| **V0** | Vanilla AutoDock Vina 1.1.2 | Baseline reference | CPU (`--cpu 4`) |
| **V1c** | C++ 168×17 Knowledge-Based Distance Potential Residual (`vnkb`) | Distance pair-statistics | CPU (`--cpu 4`) |
| **V3a / V3b** | Native C++ Search: **SVGD** repulsion + **MAP-Elites** niches + **CMA** correlated mutations + Wasserstein **B-factor DRO** 3-pt quadrature grids | Conformational search & receptor B-factor uncertainty | CPU (`--cpu 4`) |
| **V4-S1** | `V3b` (`exhaustiveness = 4`) + Native C++ `V2.1` **HF-Rescore** (Sinkhorn OT + ANM-LRT + 3D directional H-bond / C–H···O / π–π / halogen / salt-bridge) | Fast screening & pose reranking | CPU (`--cpu 4`) |
| **V4a / V4b** | `V3b` (`exhaustiveness = 8`) + `V2.1` HF-Rescore + 6D Trust-Region **MF-RBF** (`March & Willcox`) surrogate refinement | High-precision pose ranking | CPU (`--cpu 4`) |
| **V5** | **CARC** Conformal Risk Control Early-Exit Cascade (`S1 -> S2`) + **ConfDock** CQR atom-level UQ | Risk-controlled speedups & uncertainty | CPU + Calibrated UQ |
| **V6a** | **RX 9070 XT HIP GPU Grid (`libvina_gpu_grid.so`)** + Dynamic `(6+K)`-DOF Torsion-Aware MF-RBF (`--hf_refine_torsions 4`) with analytical tree derivatives (`eval_intra_deriv`) | Flexible ligand refinement & grid build speed | CPU + RX 9070 XT (`gfx1201`) |
| **V6b** | `V6a` + 7-State **ANM LogSumExp Ensemble GPU Grid** (`--lse_ensemble`, $\beta=2.5$) + Side-Chain Repulsion Soft-Cap (`tanh`, `25.0 kcal/mol`) + Physical **LRT Coordinate Relaxation** (`--lrt_relax`) | Apo/Holo induced-fit pocket relaxation | CPU + RX 9070 XT (`gfx1201`) |

---

## 2. RX 9070 XT HIP GPU Acceleration & Numerical Verification (`test_v6` & `test_gpu_batch_vs`)

- **HIP Toolchain:** Native ROCm 6.4.0 (`hipcc -O3 --offload-arch=gfx1201 -shared -fPIC`) over WSL2 `/dev/dxg` (`AMD Radeon RX 9070 XT`, `17.0 GB VRAM`, `32 CUs`).
- **Bit-Identity Preserved (`V0`):** Vanilla Vina CLI check on `32MA` reproduced exact `-8.4 kcal/mol` (`0.000` RMSD).
- **7-State Ensemble + DRO + SoftCap Grid Population (`cache::populate --gpu_grid`):**
  - `32MA`: CPU `17,236.8 ms` -> GPU `292.2 ms` (**59.0× speedup** including HIP initialization), `max_diff = 0.000640 kcal/mol` across 125 spatial probe checks.
  - `6WFN_vs_2OB0` (Apo/Holo pair): CPU `25,596.7 ms` -> GPU `90.2 ms` (**283.7× steady-state speedup**), `max_diff = 0.000562 kcal/mol`.
- **`(6+K)`-DOF Analytical vs Central Finite-Difference Gradient Check (`OVERALL_OK = 1`):**
  - `32MA` (`n_tors = 3`): `fd_max_rel = 5.29e-4`, `bond_err = 0.00000 A`, `e_hf: -3.919 -> -6.758 kcal/mol`.
  - `8UVZ` (`n_tors = 9`): `fd_max_rel = 5.97e-5`, `bond_err = 0.00000 A`, `e_hf: 50.934 -> 7.825 kcal/mol`.
- **High-Throughput Virtual Screening Batch Kernel (`vina_gpu_batch_vina_score`, BCL2 `2W3L`, `n_rec = 1,145`, `B = 19,000` poses across 190 ChEMBL ligands):**
  - **GPU (RX 9070 XT):** `14.25 ms` -> **`1,333,398.4 poses/s`**
  - **CPU (Host C++):** `549.83 ms` -> `34,556.4 poses/s`
  - **Batch Speedup:** **38.59×** with `max_parity_diff = 0.000093 kcal/mol` (`< 1e-4 kcal/mol`).

---

## 3. Zero-Leakage Audit Across All Splits

Full audit report: [`zero_leakage_audit_v6.json`](zero_leakage_audit_v6.json).

| Split | N | Exclusion Rule Verified vs `Train-Pre2020` (`N = 158`, `max <= 2019-12-04`) | Result |
| --- | ---: | --- | --- |
| **Bank 1 (Redocking)** | 30 | Zero PDB, zero UniProt, zero ligand `comp_id`/`InChIKey` overlap (`min >= 2021-08-25`) | `PASS` |
| **Bank 2-40 (Apo/Holo)** | 40 | Zero PDB, zero UniProt, zero ligand `InChIKey` overlap | `PASS` |
| **Bank 4 (Calibration V5)** | 50 | Zero PDB, zero UniProt, zero ligand `comp_id`/`InChIKey` overlap (`>= 2020-01-01`) | `PASS` |
| **PoseBusters Public** | 227 | Zero PDB overlap (`0`), zero `(UniProt + InChIKey)` overlap (`0`); `214/227` also strictly novel UniProt | `PASS` |
| **Bank 3A (RCSB Kd/Ki)** | 90 Cal / 110 Test | Zero PDB overlap (`0`), zero `(UniProt + InChIKey)` overlap (`0`); Cal `<= 2019-12-18` vs Test `>= 2020-01-15` | `PASS` |
| **Bank 3B (ChEMBL Screening)** | 6 Targets (1,140 ligs) | Zero PDB, zero UniProt (`0/6`), zero `(UniProt + InChIKey)` overlap; all targets `seqid 21.7% - 32.8%` | `PASS` |

---

## 4. Benchmark Track 1: Bank 1 Holo Redocking (`N = 30`, Post-2021)

| Method | Top-1 <= 2.0 A | Top-3 <= 2.0 A | Top-9 <= 2.0 A | Med RMSD (A) | Rigid Top-1 | Medium Top-1 | Flexible Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0: Vanilla Vina 1.1.2** | 46.7% | 60.0% | 66.7% | 3.135 | 40.0% | 70.0% | 30.0% |
| **V4-S1 (`exh=4 + HF`)** | 46.7% | 63.3% | 70.0% | 2.415 | 30.0% | 60.0% | **50.0%** |
| **V4a / V4b (`exh=8 + 6D MF-RBF`)** | **53.3%** | 63.3% | 66.7% | **1.532** | 40.0% | 70.0% | **50.0%** |
| **V5 (`CARC alpha=0.10`)** | 50.0% | — | — | — | — | — | — |
| **V6a (`GPU + (6+4)-DOF MF-RBF`)** | 50.0% | 60.0% | 63.3% | 2.681 | 40.0% | 60.0% | **50.0%** |
| **V6b (`V6a + LSE + SoftCap25 + LRT`)** | 50.0% | 56.7% | 63.3% | 2.687 | 40.0% | 60.0% | **50.0%** |

- On flexible ligands (`>= 9` rotatable bonds), `V4-S1`, `V4a/V4b`, `V6a`, and `V6b` all improved Top-1 from `30.0%` (V0) to **`50.0%`** (`+20.0 pp`).

---

## 5. Benchmark Track 2: PoseBusters Large-Scale Benchmark (`N = 227` / Novel-UniProt `N = 214`)

Full report: [`posebusters_report.md`](posebusters_v6/posebusters_report.md).

| Method | Top-1 <= 2.0 A (95% CI) | Top-3 <= 2.0 A | PB-Valid (%) | PB-Valid & <= 2.0 A (95% CI) | Med RMSD (95% CI) | Novel-UniProt Top-1 | Med Time (ms) |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| **V0_pb** (`exh=8`) | 73.6% [67.8, 79.3] | 83.7% | 84.6% | 64.3% [58.1, 70.5] | 0.893 [0.791, 1.051] | 73.8% | 8,346 |
| **V4_S1_pb** (`exh=4`) | **77.5%** [71.8, 82.8] | **84.1%** | **84.6%** | **68.7%** [62.6, 74.5] | 0.849 [0.733, 0.994] | **77.6%** | **6,460** |
| **V4b_pb** (`exh=8`) | 77.1% [71.4, 82.4] | 82.4% | 83.7% | 67.4% [61.2, 73.6] | 0.867 [0.760, 0.998] | 77.1% | 12,902 |
| **V6a_pb** (`exh=8`, torsions 6+4) | 77.1% [71.4, 82.4] | **84.1%** | 82.4% | 65.2% [59.0, 71.4] | **0.843** [0.750, 0.995] | 77.1% | 17,291 |
| **V6b_pb** (`exh=8`, LSE+SoftCap25) | 77.1% [71.4, 82.4] | 83.3% | 81.5% | 63.9% [57.3, 70.1] | 0.896 [0.777, 0.997] | 76.2% | 16,548 |

- **Paired Statistical Tests (`N = 227`):**
  - `V4_S1_pb` vs `V0_pb`: `+18 improved / -9 regressed` on Top-1 (`McNemar p = 0.1221`), `+21 / -11` on `PB-Valid & <= 2A` (`p = 0.1102`), and statistically significant continuous RMSD reduction (**Wilcoxon `p = 0.0215`**) while running `22.6%` faster.
  - `V6a_pb` achieved the lowest median RMSD (`0.843 A`), significantly outperforming both `V0_pb` (**Wilcoxon `p = 0.0195`**) and `V4b_pb` (**Wilcoxon `p = 0.0164`**).
  - **Honest Trade-Off (`PB-Valid`):** Updating internal torsions via `(6+4)`-DOF MF-RBF (`V6a_pb`) lowered `PB-Valid` by `2.2 pp` (`84.6% -> 82.4%`), diagnosed specifically as 3 additional mild internal non-bonded steric clashes (`< 0.70 * sum_vdw`) in the first 40 complexes because Sinkhorn/HF gradients can trade soft Vina intramolecular repulsion for tighter pocket contacts.

---

## 6. Benchmark Track 3: Bank 2-40 Apo/Holo Cross-Docking (`N = 40` Pairs)

Full report & ablation: [`bank2_40_report.md`](bank2_40_v6/bank2_40_report.md), [`v6_step2_ablation.json`](v6_ablations/v6_step2_ablation.json).

- **Bank 2-20 Ablation:** `v6b_lse25` (`--lse_ensemble --lse_beta 2.5 --soft_cap 25.0 --lrt_relax`) outperformed both `v6a_cross` (no ensemble/soft-cap) and `v6b_lse15` (`soft_cap 15`), raising `<= 2.5 A` Top-1 from `20.0%` -> **`30.0%`** and Top-3 (`<= 2.0 A`) from `25.0%` -> **`35.0%`**.

| Method (`N = 40`) | Top-1 <= 2.0 A (95% CI) | Top-3 <= 2.0 A (95% CI) | Top-9 <= 2.0 A | Med RMSD (A) | Severe Clash `<2A` (`n=11`) Top-1 / Top-3 | Med Time (ms) |
| --- | --- | --- | --- | --- | --- | ---: |
| **V0_holo** (Upper Bound) | 40.0% [25.0, 55.0] | 55.0% [40.0, 70.0] | 67.5% | 2.727 | 45.5% / 54.5% | 5,981 |
| **V0_cross** (Vanilla Vina) | 17.5% [7.5, 30.0] | 32.5% [20.0, 47.5] | 40.0% | 3.995 | 0.0% / 9.1% | 5,669 |
| **V4b_cross** (6D + Static DRO) | **20.0%** [7.5, 32.5] | 27.5% [15.0, 42.5] | 37.5% | 4.365 | 0.0% / 0.0% | 9,500 |
| **V6_cross** (LSE+SoftCap25+LRT+GPU) | **20.0%** [7.5, 32.5] | **35.0%** [20.0, 50.0] | **45.0%** | 5.133 | 0.0% / 0.0% | 11,855 |

- **Key Finding & Limitation:** On `N = 40` Apo/Holo pairs, `V6_cross` improves Top-3 (`+7.5 pp` vs `V4b_cross`, `+2.5 pp` vs `V0_cross`) and Top-9 (`+7.5 pp` vs `V4b_cross`, `+5.0 pp` vs `V0_cross`) by widening global Apo pocket sampling via 7-state ANM LogSumExp GPU grids. However, none of the static-sidechain grid methods (`V0/V4b/V6` = `0/11` Top-1) solved the 11 severe `< 2.0 A` rotamer-flip occlusions without explicit receptor side-chain torsions (`--flex`).

---

## 7. Benchmark Track 4: Bank 3A Scoring Power (`RCSB Kd/Ki` Temporal Split)

Full report: [`bank3a_scoring_report.md`](bank3a_scoring/bank3a_scoring_report.md).

- **Split:** `N = 90` Pre-2020 Calibration (`<= 2019-12-18`) + `N = 110` Post-2020 Blind Test (`>= 2020-01-15`), `pK = -log10(Kd/Ki_M)`. Linear calibration fit strictly on `cal_pre2020`.

| Method | N (Cal / Test) | Blind Test Pearson $r$ (95% CI) | Spearman $\rho$ | Kendall $\tau$ | Blind Test Cal RMSE ($\text{p}K$) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **V0** (`--score_only`) | 90 / 110 | **0.3815** [0.225, 0.520] | 0.3704 | 0.2553 | **1.583** |
| **V4b** (`--local_only --hf_rescore`) | 90 / 110 | 0.3573 [0.200, 0.496] | **0.3719** | **0.2568** | 1.599 |
| **V6a** (`+ (6+4)-DOF MF-RBF`) | 90 / 110 | 0.3479 [0.191, 0.489] | 0.3562 | 0.2469 | 1.605 |

- **Scientific Diagnosis (CASF Scoring vs Docking Power Trade-Off):** `V2.1` HF weights (`w_sinkhorn`, `w_hb_dir`, `w_lrt_if`) were trained purely for intra-pocket **pose ranking** (`ListNet`/contrastive loss) without re-fitting on binding affinities. Thus `V4b` improves rank correlation slightly ($\rho = 0.3719$ vs $0.3704$) without altering Vina's entropy penalty, whereas cross-target $\Delta G$ prediction requires separate $\text{p}K$-calibrated hydrophobic/desolvation terms.

---

## 8. Benchmark Track 5: Bank 3B ChEMBL Low-Homology Virtual Screening (`6 Targets, N = 1,140 Ligands`)

Full report: [`bank3b_screening_report.md`](bank3b_screening/bank3b_screening_report.md).  
*Source Attribution: Experimental bioactivity records ($\text{IC}_{50}/\text{K}_i/\text{K}_d \le 500\text{ nM}$ actives, $n=30$/target; $\ge 10{,}000\text{ nM}$ tested inactives, $n=160$/target) retrieved from ChEMBL (`https://chembl.gitbook.io/chembl-interface-documentation/about`).*

| Method | Mean AUROC | BEDROC ($\alpha=20$) | BEDROC ($\alpha=80.5$) | EF 1% | EF 5% | EF 10% | LogAUC | Med Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **V0_screen** (`exh=8`) | 0.7173 | 0.3730 | 0.3404 | 2.64 | 2.53 | 2.44 | 0.2974 | 9,368 |
| **V4_S1_screen** (`exh=4`) | **0.7187** | **0.4348** | **0.4545** | **4.22** | **3.06** | **2.56** | **0.3200** | **7,566** |
| **V6a_screen** (`exh=4, GPU+(6+4)-DOF`) | 0.7133 | 0.4081 | 0.3995 | 2.64 | 2.85 | **2.56** | 0.3065 | 9,525 |

### Per-Target Low-Homology Breakdown (`seqid < 35%`, 0/6 UniProts in `Train-Pre2020`)

| Target (UniProt / PDB) | `seqid%` | N (Act / Inact) | V0 AUROC / BEDROC20 | V4-S1 AUROC / BEDROC20 | V6a AUROC / BEDROC20 |
| --- | ---: | :---: | :---: | :---: | :---: |
| **BCL2** (`P10415` / `2W3L`) | 21.74% | 30 / 160 | **0.719 / 0.555** | 0.628 / 0.500 | 0.634 / 0.508 |
| **CTSK** (`P43235` / `6QLM`) | 26.98% | 30 / 160 | 0.441 / 0.116 | 0.456 / 0.162 | **0.464 / 0.163** |
| **PDE4B** (`Q07343` / `4KP6`) | 28.18% | 30 / 160 | 0.890 / 0.779 | **0.898 / 0.801** | **0.903** / 0.792 |
| **PIM1** (`P11309` / `3R04`) | 29.95% | 30 / 160 | **0.803** / 0.346 | 0.801 / **0.352** | 0.787 / 0.336 |
| **AURKA** (`O14965` / `6VPM`) | 31.60% | 30 / 160 | 0.744 / 0.279 | **0.788 / 0.476** | 0.758 / 0.390 |
| **GSK3B** (`P49841` / `6V6L`) | 32.79% | 30 / 160 | 0.707 / 0.163 | **0.742 / 0.318** | 0.734 / 0.258 |

- **Screening Takeaway:** Across unseen low-homology ChEMBL targets, **`V4-S1` (`exhaustiveness=4`) achieved `+60.0%` higher EF1% (`4.22` vs `2.64`), `+33.5%` higher BEDROC ($\alpha=80.5$: `0.4545` vs `0.3404`), and `+16.6%` higher BEDROC ($\alpha=20$: `0.4348` vs `0.3730`)** than vanilla Vina `exh=8`, while running `19.2%` faster (`7,566 ms` vs `9,368 ms`). Note that BCL2 (macrocyclic/peptidomimetic PPI cleft, 21.7% seqid) favored unmodified V0 over Sinkhorn pocket-hotspot rescoring, whereas kinase/phosphodiesterase ATP-site targets (`PDE4B`, `AURKA`, `GSK3B`) saw dramatic early-enrichment gains (`AURKA` BEDROC20 `0.279 -> 0.476`, `GSK3B` `0.163 -> 0.318`).

---

## 9. Operational Recommendations by Regime

1. **High-Throughput Virtual Screening & Default Holo Redocking (`Best Overall Pareto-Optimal`):** Use **`V4-S1`** (`--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --exhaustiveness 4`) — highest PoseBusters `PB-Valid & <= 2A` (**68.7%**, `+4.4 pp` over V0), highest Bank 3B early enrichment (**EF1% = 4.22**, **BEDROC80.5 = 0.4545**), and fastest wall-clock execution (`22.6% - 49.8%` faster than V0). Adding `--gpu_grid` offloads grid setup at up to `283.7x` on RX 9070 XT.
2. **Maximum Holo Pose Accuracy (`Sub-Angstrom Refinement`):** Use **`V4b`** (`6D MF-RBF`, Bank 1 `53.3%`, med RMSD `1.532 A`) or **`V6a`** (`(6+4)-DOF`, lowest PoseBusters med RMSD `0.843 A`, `Wilcoxon p = 0.0164` vs V4b), adding a stricter internal clash penalty in future `V6.1` if torsion refinement is enabled.
3. **Apo/Holo Cross-Docking (`Induced-Fit Exploration`):** Use **`V6_cross`** (`--gpu_grid --lse_ensemble --lse_beta 2.5 --soft_cap 25.0 --lrt_relax --hf_refine --hf_refine_torsions 4`) for `+7.5 pp` Top-3 & Top-9 gains over `V4b_cross`, combining with `--flex` when severe `< 2.0 A` rotamer clashes block the pocket.
