# Vina-KB Validation, Training & Speed Benchmark Protocol

> Grounded in corpus hygiene and leakage standards from:
> - `leak_proof_pdbbind_2023` (Li & Head-Gordon et al. — LP-PDBBind & BDB2020+)
> - `dataset_workflow_headgordon_2024` (Wang & Head-Gordon et al. — HiQBind-WF)
> - `debias_affinity_graber_2025` (Graber & Buller et al. — PDBbind CleanSplit)
> - `dligand2_chen_2019` (Chen et al. — CASF-2013, DUD-E & low-homology DEKOIS 2.0)

## 1. Non-Negotiable Data Hygiene Rules

1. **Zero train-test leakage:** Never train KB splines, Sobolev gradients, $\Delta$-ML terms, or lattice weights on any protein-ligand pair overlapping in sequence similarity (>30–35% identity) or Tanimoto chemical similarity with test benchmarks (`CleanSplit`, `LP-PDBBind` test, `BDB2020+`, low-homology `DEKOIS 2.0`).
2. **Co-complex hydrogen & clash curation:** Follow `HiQBind-WF` (`dataset_workflow_headgordon_2024`): reject covalent binders, uncommon elements outside the supported atom table, severe steric clashes, and protonate protein + ligand **simultaneously in complex**.
3. **Disjoint Conformal Calibration Split:** Reserve an independent calibration bank exclusively for *Learn-then-Test*, *Conformal Risk Control*, *Compute-Adaptive Risk Control*, and *ConfDock* uncertainty intervals. Never tune thresholds on the test set.

---

## 2. The Four Validation Banks

### Bank 1 — Speed & Redocking Micro-Bench (30–50 curated complexes)
Purpose: Fast daily iteration loop for redocking accuracy, gradient stability, and C++ runtime profiling.

- **Source:** Curated non-redundant subset from `HiQBind` / `LP-PDBBind` test split.
- **Stratification:**
  - Ligand flexibility: Rigid (`0–3` rotatable bonds), Medium (`4–8`), Flexible (`>= 9`).
  - Interaction regimes: H-bond rich, $\pi$-stacking / amide stacking, halogen-bond, and metal-coordinated pockets.
- **Mandatory Metrics:**
  - **Symmetry-corrected heavy-atom RMSD** (RDKit `GetBestRMS` / `CalcRMS` with symmetry mapping): Top-1 success rate (`RMSD <= 2.0 Å`) and Top-3 success rate.
  - **PoseBusters / physical validity checks:** zero severe intra/intermolecular clashes, preserved bond lengths/planarity.
  - **Native-pose gradient stability (Sobolev test):** local minimization starting directly from the crystal pose (`--local_only`). Measures RMSD drift (`Å`) and $\|\nabla_{\mathbf{x}} E(\mathbf{x}_{\text{native}})\|$ — verifies that the crystal structure sits in a smooth funnel minimum.
  - **Speed telemetry:** receptor grid-build time (`cache::populate`, ms), Monte Carlo search time (ms/ligand), BFGS refinement time (ms/ligand), and evaluations/sec.

### Bank 2 — Binding-Site Flexibility & Cross-Docking Bench (Apo/Holo & Ensemble Pairs)
Purpose: Stress-test pocket flexibility workarounds at near-rigid-docking speed (Linear Response Theory induced-fit, Wasserstein DRO soft-core, Wasserstein Barycenter / Soft-Min grids).

- **Source:** Paired crystal structures of the same target solved in **apo** vs. **holo**, or **holo-A** (bound to ligand A) vs. **holo-B** (bound to a structurally distinct ligand B causing loop/side-chain rearrangement, e.g., DFG-in/out or pocket breathing).
- **Task:** Cross-dock ligand B into the **apo** or **holo-A** receptor conformation and compare against the ground-truth **holo-B** pose.
- **Metrics:** Cross-docking Top-1/Top-3 `RMSD <= 2.0 Å`, rescue rate over rigid Vina 1.1.2, and runtime overhead ratio (`time_flex / time_rigid_vina`).

### Bank 3 — Leak-Proof Scoring, Ranking & Virtual Screening
Purpose: Unbiased generalization across affinity prediction, congeneric series ranking, and active/decoy enrichment.

- **Scoring & Ranking Power:**
  - `LP-PDBBind` clean test split + `BDB2020+` (post-2020 complexes).
  - `PDBbind CleanSplit` (`debias_affinity_graber_2025`).
  - Metrics: Pearson $r$, Spearman $\rho$, Kendall $\tau$, RMSE (kcal/mol / pKd).
- **Screening Power:**
  - Low-homology `DEKOIS 2.0` subset (55 targets with $<95\%$ DUD-E similarity, plus strict $<35\%$ subset matching `dligand2_chen_2019` `MOESM3`).
  - `LIT-PCBA` (experimental actives/inactives without DUD-E property-matching artifacts).
  - Metrics: `EF 1%`, `EF 5%`, `EF 10%`, `LogAUC`, `BEDROC`.

### Bank 4 — Conformal Calibration & Risk-Control Split
Purpose: Calibrate early-exit cascades and uncertainty quantification with finite-sample guarantees.

- **Calibration Targets:**
  - **Cascade Early-Exit (`compute_adaptive_risk_2026`):** false-negative rate of pruning true actives or losing a `< 2.0 Å` pose at Stage 1/Stage 2 $\le \alpha$ while maximizing average speedup.
  - **Uncertainty Intervals (`confdock_2026`, `conformal_risk_control_2024`):** empirical coverage $\ge 1 - \alpha$ on affinity error and/or per-atom pose deviation.

---

## 3. Incremental Ablation Matrix

Every modification to `autodock_vina_1_1_2` is benchmarked against the exact same Bank 1–4 splits:

| Version | Scoring (`E`) | Search Engine | Site Flexibility | Expected Gain |
| :--- | :--- | :--- | :--- | :--- |
| **V0 (Baseline)** | Vanilla Vina 1.1.2 (`weighted_terms`) | Standard `parallel_mc` + `bfgs` | Rigid | Reference baseline (`1.0x` speed) |
| **V1 (MVP)** | `167 x 18` DLIGAND2 + **SCAM** ($C^2$ P-splines) | Standard `parallel_mc` + `bfgs` | Rigid | Eliminates histogram noise; `+screening/scoring` at `~1.0x` speed |
| **V2 (+Sobolev)** | V1 + **Sobolev** native-force training | Standard `parallel_mc` + `bfgs` | Rigid | Fixes native drift (`local_only` RMSD) & funnel depth |
| **V3 (+MF)** | V2 ($f_{\text{low}}$) + **Lattice/Sinkhorn/$\Delta$-ML** ($f_{\text{high}}$) | `bfgs` + **March & Willcox RBF Trust-Region** | Rigid | Optimizes directional 3D & OT terms without $f_{\text{high}}$ gradients |
| **V4 (+Search/Flex)** | V3 | **SVGD** / **MAP-Elites** niches | **LRT** induced-fit + **DRO** atom soft-core / **LogSumExp** grid | Solves cross-docking & multi-modal pockets near `1x` runtime |
| **V5 (+Conformal)** | V4 | **Compute-Adaptive Cascade** | V4 | Statistically guaranteed speedup + uncertainty intervals |

---

## 4. C++ Build & Python Environment Notes

- **C++ Compilation Target:** WSL2 `Ubuntu-24.04` (`g++ 13.3.0`, `make` present; requires `libboost-program-options-dev`, `libboost-filesystem-dev`, `libboost-thread-dev`, `libboost-serialization-dev`, `libboost-system-dev` and minor modern C++14/Boost fixes to Vina 1.1.2).
- **Drive Staging:** Because Google Drive (`G:\`) is not auto-mounted under `/mnt/g` in WSL2 by default, build/benchmark inside a fast Linux WSL directory (e.g., `~/vina_kb_work`) or sync artifacts cleanly via Windows-accessible paths, keeping source/results mirrored in `G:\Meu Drive\DOCKING_scoring`.
- **Python Analysis:** Host Python 3.14.6 already has `numpy`, `scipy`, and `rdkit` for RMSD calculation, SCAM spline fitting, Sobolev training, and PDBQT/receptor prep; use `uv` for isolated runs if extra packages (`scikit-learn`, `torch`, `meeko`, `vina`) are needed.
