# Vina-KB: High-Fidelity Physics-Informed Docking, Soft-Core Post-Optimization & Conformal Screening Confidence

**Vina-KB** extends AutoDock Vina 1.1.2 (C++14 + optional AMD ROCm HIP GPU grid acceleration) with:
1. **Enhanced Global & Local Search (`V4-S1` / `V6`):** MAP-Elites niche archive, Stein Variational Gradient Descent (SVGD) multi-wave repulsion, correlated CMA crankshaft moves, and B-factor Wasserstein DRO grid smoothing.
2. **Knowledge-Based & Physical Rescoring (`V2.1 HF`):** Directional H-bonds, weak C–H···O/N bonds, $\pi$-stacking, $\sigma$-hole halogens, salt bridges, Sinkhorn Optimal Transport pocket–ligand matching, and Anisotropic Network Model (ANM) Linear Response Theory (LRT).
3. **2-Stage Soft-Core Repulsion $\rightarrow$ MMFF94s Post-Optimization (`V8a`):** Automatically relieves steric clashes and corrects bond/ring geometry in ~`264 ms` per complex without crystal coordinate leakage, lifting PoseBusters `PB-Valid & <= 2.0 Å` from **68.7% $\rightarrow$ 76.7%** (`PB-Valid` **98.7%**, McNemar $p = 4.66 \times 10^{-10}$).
4. **Conformal "Intractable-Case" Abstention Filter (`V7-Online`):** Predicts whether a protein–ligand pair is solvable (`<= 2.0 Å`) or an intractable **All-Fail** case (**AUROC = 0.871** on blind PoseBusters), reaching **95.7%** selective Top-1 accuracy at $\alpha = 0.15$ (`HIGH_CONFIDENCE` tier) and flagging unreliable hits before costly experimental follow-up.
5. **Native Orthogonal C++ Scoring (`Vinardo` + `--soft_repulsion`):** Built directly into the Vina C++ binary alongside the default Vina/Vina-KB engine.

---

## Blind Benchmark Highlights (`Zero-Leakage` Temporal & UniProt Split)

All weights and conformal thresholds were trained/calibrated **strictly pre-2020** (`Train-Pre2020`, $N=158$, later expanded to `Train_V10` $N=299$ for V10 router/rescorer experiments) and `Bank 4` ($N=50$).

> **Benchmark Role Note:** `PoseBusters-227` (`76.7%` `PB-Valid & <= 2.0 Å`) served as our longitudinal **development/regression benchmark** (`V6–V9.1`), whereas true prospective generalization on structurally unrelated targets (`SeqID < 30%` and `ECFP4 < 0.35`) is measured separately on the permanently sealed **`Prospective-2023+ (N = 120)`** blind exam below.

| Development / Regression Cohort ($N$) | Pipeline | Key Metric | Baseline (`V0` Vanilla Vina) | Vina-KB (`V9.1`: `V4-S1 + V8a`) | Gain / $p$-value |
|---|---|---|---|---|---|
| **PoseBusters** ($N=227$, dev/reg.) | Holo Docking + Geometry | `PB-Valid & <= 2.0 Å` | 64.3% (`PB-Valid` 84.6%) | **76.7%** (`PB-Valid` **98.7%**) | **+12.4 pp** (`+8.0 pp` over `V4-S1`, $p=7.6\times 10^{-6}$) |
| **PoseBusters** ($N=227$, dev/reg.) | Pose Accuracy & Speed | `Top-1 <= 2.0 Å` / Med RMSD / Time | 73.6% / 0.893 Å / 8.3 s | **77.5%** / **0.849 Å** / **7.0 s** | **+3.9 pp**, 16% faster |
| **PoseBusters** ($N=227$, dev/reg.) | `V7-Online` Selective (`alpha=0.15`, 51% cov) | Selective `Top-1 <= 2.0 Å` | — | **95.7%** (All-Fail leak **0.9%**) | **AUROC = 0.871** (All-Fail) |
| **LIT-PCBA Unbiased** ($N=2{,}400$, 8 HTS targets) | HTS Virtual Screening (`score_rank`) | Mean ROC AUC `[95% CI]` | **0.593** `[0.565, 0.622]` | 0.582 `[0.554, 0.613]` (`V4-S1`, `Null +cLogP=0.579`) | Honest HTS baseline; motivates `--rank_by score_rank` |
| **Bank 2-40** ($N=40$, *exploratory*) | Rigid Apo Cross-Docking | `PB-Valid` / `Top-1 <= 2.0 Å` | 92.5% / 17.5% | **97.5%** / 17.5% | `PB-Valid` $+20\text{ pp}$ vs `V4-S1` ($p=0.0078$) |

---

### Pre-Registered Single-Shot Prospective Exam: `Prospective-2023+` ($N = 120$, Permanently Sealed)

To test genuine out-of-distribution generalization without benchmark overfitting, we pre-registered ([`PROSPECTIVE_V10_PREREGISTRATION.md`](benchmark/results/v10_step4_prospective/PROSPECTIVE_V10_PREREGISTRATION.md)) and executed **once** a strictly blind cohort of **120 post-2023 X-ray complexes** (**120 distinct UniProts**, $\le 2.2\text{ \AA}$, **`max SeqID = 0.2899 < 0.30`** and **`max ECFP4 Tanimoto = 0.3488 < 0.35`** vs. all 349 training + calibration structures), initialized solely from 2D-derived `ETKDGv3 + MMFF94s` ligand conformers (`min raw start RMSD = 6.495 Å`).

| Method ($N = 120$) | **Primary Continuous:** `PB-Valid AUC_{0.5–5.0 Å}` `[95% CI]` | `PB-Valid` (%) | **Pre-Reg. Binary:** `Top-1 <= 2.0 Å` (`PB&<=2Å`) | Med. Runtime (`s`) | Tail Asymmetry `|dRMSD| >= 2.0 Å` |
|---|---|---|---|---|---|
| **`V0` (Vanilla Vina, `exh=8`)** | 37.50% `[30.38, 44.67]` | 90.0% (`108/120`) | 40.0% (38.3%) | 16.75 s | ref (`64/120` unsolved by `V0` & `V9.1`) |
| **`V4-S1 Raw` (Search + HF, no `V8a`)** | 40.64% (`Δ=+3.15 pp [-1.12, 7.65]`) | 89.2% (`107/120`) | 43.3% (40.0%) | 13.95 s | Drives lost-pose rediscovery (`-3.318 Å` med. shift) |
| **`V9.1` (`V4-S1 + V8a`, `--mode auto`)** | **42.45%** (`Δ=+4.95 pp [0.69, 9.49]`, $p=0.0275$) | **95.0%** (`114/120`, $+7/-0$, $p=0.0156$) | 43.3% (41.7%, McNemar $+8/-4$, $p=0.388$) | **13.96 s** (**118/120 faster**, 0 slower, $p=2.0\times 10^{-21}$) | **21 rescues vs 3 losses** (`7.0x`, $p=2.77\times 10^{-4}$, Net **+15.0 pp**) |
| **`V10-Adaptive` (`Router-6f @ τ=0.555`)** | 44.83% | 95.0% | 43.3% (42.5%) | 35.56 s (65.8% esc.) | Router generalizes (**AUROC = 0.765**); rescorer tied `V9.1` (`+4/-4`) |
| **`V10-AlwaysOn` (3-Engine Pool)** | 45.00% | 95.0% | 43.3% (41.7%) | 67.72 s (100% esc.) | Tied `V9.1` (`+6/-6`) due to *home-field scale bias* |

![Prospective-120 Cumulative Success & Paired RMSD](benchmark/results/v10_step4_prospective/v10_step4b_cumulative_and_paired_rmsd.png)

**Key Mechanistic & Scientific Takeaways from `Prospective-120`:**
1. **Lost-Pose Rediscovery (`V4-S1`) + Fast Geometry Repair (`V8a`):** `20/21` (`95.2%`) of `V9.1` large rescues (`ΔRMSD <= -2.0 Å`) came from complexes where Vanilla `V0` was $>5.0\text{ \AA}$ from the crystal pose (`9.55 → 4.97 → 4.95 Å` median across the 21 rescues; e.g., `8QYR` with `occ=1.0`, `RSCC=0.915`: `8.04 → 0.64 Å`). While `61/120` (`50.8%`) remained within `±0.05 Å`, among the `59` complexes that moved `V9.1` won **`44 vs 15` (`74.6%`, Wilcoxon $p = 1.44 \times 10^{-4}$)**, and `V8a` repaired `7` internal steric failures (`+7/-0`, $p = 0.0156$) in `12.5 ms` median time.
2. **Domain Shift & Honest Scope:** Development performance (`82.4%` on `PoseBusters-227`) does not transfer numerically to `<30% SeqID` targets (`43.3%`), matching out-of-fold training rates (`43.5%`). While binary `<= 2.0 Å` showed no statistically detectable gap (`+8/-4` on 12 discordant pairs, without ruling out ~3–5 pp), **`PB-Valid AUC_{0.5–5.0}`** and **compute speed** both decisively favor `V9.1` over Vanilla `V0`.
3. **Why `V10-CrossScoreOnly` Is NOT Deployed (`Home-Field Scale Bias`):** Although `V10-Router-6f` transferred cleanly (`AUROC = 0.765`, `73.2%` vs `27.8%` hit split) and multi-engine sampling raised the pool oracle to `60.0%`, [`V10_STEP4B_CONTINUOUS_RMSD_AND_BIAS_DIAGNOSTIC.md`](benchmark/results/v10_step4_prospective/V10_STEP4B_CONTINUOUS_RMSD_AND_BIAS_DIAGNOSTIC.md) proved that `vinardo_sc` scored its own poses more negatively than `v4_s1` poses (`-6.071` vs `-5.473 kcal/mol`, $p = 8.56 \times 10^{-20}$ in `117/120` complexes), biasing `80/120` picks to the weaker engine. Consequently, production [`vina_kb_screen.py`](vina_kb_screen.py) stays strictly on **`V9.1` (`--mode auto`)**, leaving `Prospective-120` permanently sealed ([Full Blind Report](benchmark/results/v10_step4_prospective/V10_STEP4_PROSPECTIVE_BLIND_REPORT.md) | [Quadrant Analysis](benchmark/results/v10_step4_prospective/v10_step4c_rescue_origin_quadrants.png)).

![Lost-Pose Rediscovery & Sub-Thermal Tie Quadrants](benchmark/results/v10_step4_prospective/v10_step4c_rescue_origin_quadrants.png)

> **Honest Scope Note:** Cross-docking against rigid Apo pockets with `< 2.0 Å` sidechain clashes (`Bank 2-40`, $N=40$, exploratory) remains limited (`72.5%` All-Fail), and `64/120` Tier-1 Hard-Novel targets fail `< 2.0 Å` under both `V0` and `V9.1`. Across the 3 large `V9.1` regressions (`8Q0T`, `8T68`, `27JO`), `2/2` where `V0` succeeded also had the native pose in `V4-S1` Mode 2 (`1.75 Å` and `0.83 Å`), overturned by sub-thermal `e_sink` ties (`0.017–0.018 kcal/mol`, ~`3%` of $kT$ at `300 K`). Additionally, `V2.2` HF weights optimize pose ranking rather than linear affinity correlation (`Bank 3A` $r = 0.357$ vs $0.382$).

---

## Installation (Linux / Windows WSL2 Ubuntu)

### 1. Create the Conda Environment
```bash
git clone <YOUR_GITHUB_REPO_URL>
cd DOCKING_scoring
conda env create -f environment.yml
conda activate vina-kb
```
*(Or install Python dependencies into an existing environment containing `openbabel`, `g++`, `make`, and `libboost`: `pip install -r requirements.txt`.)*

### 2. Compile the Native C++ Vina-KB Engine (No GPU Required!)
**No GPU (AMD or NVIDIA) is required.** By default, `make` builds a **pure CPU binary** with zero ROCm/CUDA dependencies (`V4-S1 + V8a + V7` runs 100% on CPU at ~3–7 s/ligand):

```bash
cd vina_src/build/linux/release
make -j8
cd ../../../..
```

*(Optional — AMD ROCm HIP GPU Grid Acceleration)*: If you have an AMD GPU with ROCm installed and want hardware-accelerated grid setup (`--gpu_grid`), build with `USE_ROCM=1`:
```bash
cd vina_src/build/linux/release
make clean && make USE_ROCM=1 ROCM_PATH=/opt/rocm GPU_ARCH=gfx1201 -j8
cd ../../../..
```
Even if `--gpu_grid` is passed on a CPU-only build, Vina-KB automatically falls back to CPU cleanly.
Verify the binary runs:
```bash
./vina_src/build/linux/release/vina --help_advanced | grep -E "hf_rescore|scoring|soft_repulsion"
```

---

## Quick Start: Virtual Screening (`vina_kb_screen.py`)

For routine **virtual screening** and **hit prioritization**, run the default `--mode best` pipeline (**`V4-S1` + `V8a` Soft-Core MMFF94s + `V7-Online` Conformal Confidence**).

### Run the Included 3-Ligand Demo (`5SAK`)
```bash
bash examples/5SAK_demo/run_demo.sh
```
Or invoke [`vina_kb_screen.py`](vina_kb_screen.py) directly on any receptor and ligand library (`.smi`, `.sdf`, or folder of `.sdf` files):

```bash
# Option A: Define the binding pocket automatically from a co-crystal reference ligand
python3 vina_kb_screen.py \
  --receptor examples/5SAK_demo/receptor.pdb \
  --ligands examples/5SAK_demo/ligands.smi \
  --ref_ligand examples/5SAK_demo/ref_ligand.sdf \
  --mode best \
  --out my_screen_results \
  --workers 4 --cpu 4

# Option B: Specify the binding pocket box manually (center + size in Angstroms)
python3 vina_kb_screen.py \
  --receptor target.pdb \
  --ligands library.sdf \
  --box_center "12.5,-4.2,28.1" \
  --box_size "22.0,22.0,22.0" \
  --mode best \
  --out my_screen_results \
  --workers 4 --cpu 4
```

### Understanding the Outputs (`my_screen_results/`)
1. **`screening_ranked.csv`** — Compounds sorted by `score_hf` (lowest = strongest predicted binding):
   - `rank`, `ligand_id`, `smiles`
   - `score_hf`: Vina-KB V2.1 high-fidelity score ($\text{kcal/mol}$ proxy)
   - `vina_score`: Base Vina score
   - `p_solvable`: Predicted probability ($\in [0,1]$) that docking recovers a reliable $\le 2.0\text{ \AA}$ binding mode (`V7-Online`)
   - `confidence_flag`:
     - **`HIGH_CONFIDENCE`** (`p_solvable >= 0.650`): Calibrated $\alpha=0.15$ tier (`95.7%` expected Top-1 accuracy on Holo pockets). Prioritize these hits first!
     - **`MEDIUM_CONFIDENCE`** (`0.430 <= p_solvable < 0.650`): Calibrated $\alpha=0.25$ tier (`85.6%` selective accuracy).
     - **`WARNING_INTRACTABLE`** (`p_solvable < 0.430`): High risk of rigid-pocket mismatch, weak funnel specificity, or poor fit — inspect visually or test flexible-receptor / co-folding methods before synthesis.
   - `pb_valid`: `1` if the pose passes PoseBusters physical checks (bond lengths, ring planarity, zero internal or protein steric clashes).
2. **`top_hits.sdf`** — Top `--top_n_export` (default 50) energy-minimized 3D poses with `score_hf`, `p_solvable`, `confidence_flag`, and `pb_valid` embedded as SDF tags (ready to load in PyMOL, ChimeraX, or RDKit).
3. **`screening_summary.json`** — Run metadata, pocket coordinates, confidence counts, `PB-Valid %`, and top 5 hits.

### Screening Modes (`--mode`) & Ranking (`--rank_by`)
- `--mode auto` *(recommended production pipeline, `V9.1`)*: Automatic receptor/ligand context detection (Metalloprotein, Nucleic Acid, Macrocycle OOD, Standard Holo) + `V4-S1` + `V8a` Soft-Core MMFF94s + `V7-Online` conformal confidence. Runs faster than Vanilla Vina while producing physically cleaner geometries.
- `--mode best`: Standard holo `V4-S1` + `V8a` Soft-Core MMFF94s + `V7-Online` conformal confidence (~3–7 s/ligand).
- `--mode fast`: `V4-S1` + `V7-Online` without MMFF94s post-optimization (~2–6 s/ligand).
- `--mode high_accuracy`: `V6a` (`--gpu_grid`, 6+4 DOF MF-RBF refinement, `exhaustiveness=8`) + `V8a` + `V7-Pre`.
- `--mode vinardo`: Native C++ **Vinardo** scoring (`--scoring vinardo`) + `V8a` + `V7-Pre`.
- `--rank_by score_rank|score_pose` *(default: `score_rank`)*: `score_rank = score_pose / N_heavy^(1/3)` normalizes size-correlated raw scores for unbiased inter-ligand virtual screening; use `score_pose` for raw energy comparison on same-sized analogs.

---

## Standalone C++ CLI Examples

You can also invoke the compiled `vina` binary directly:
```bash
# Vina-KB V4-S1
./vina_src/build/linux/release/vina \
  --receptor rec.pdbqt --ligand lig.pdbqt \
  --center_x 0 --center_y 0 --center_z 0 --size_x 20 --size_y 20 --size_z 20 \
  --exhaustiveness 4 --map_elites --svgd_search --cma_mutate \
  --dro_bfactor 1.0 --hf_rescore --hf_weights weights/v21_weights.txt --out out.pdbqt

# Native Vinardo with soft steric repulsion
./vina_src/build/linux/release/vina \
  --receptor rec.pdbqt --ligand lig.pdbqt \
  --center_x 0 --center_y 0 --center_z 0 --size_x 20 --size_y 20 --size_z 20 \
  --scoring vinardo --soft_repulsion 0.35 --exhaustiveness 8 --out out_vinardo.pdbqt
```

---

## Repository Structure
- [`vina_kb_screen.py`](vina_kb_screen.py) — Ready-to-use virtual screening CLI (recommended entry point).
- [`vina_src/`](vina_src/) — Modified C++14 / ROCm HIP AutoDock Vina engine (`hf_scorer`, `gpu_grid`, MAP-Elites, SVGD, CMA, DRO, native `vinardo`, `--soft_repulsion`).
- [`weights/v21_weights.txt`](weights/v21_weights.txt) — Pre-2020 trained V2.1 High-Fidelity scoring weights.
- [`vina_kb_v7/`](vina_kb_v7/) — V7 Pocket+Ligand+Stage-1 Meta-Router & Conformal "Intractable-Case" abstainer (`v7_router_model.joblib`, `extract_v7_features.py`, `meta_router.py`).
- [`vina_kb_v8/`](vina_kb_v8/) — V8a Soft-Core MMFF94s post-optimizer (`post_opt_softcore.py`), V8b Vinardo rescue (`run_v8b_vinardo_rescue.py`), and V8c backbone rescorer + OpenMM flex-pocket (`run_v8c_openmm_backbone.py`).
- [`benchmark/`](benchmark/) — Zero-leakage benchmark curation/evaluation scripts, markdown reports, and result summaries (`V0` $\rightarrow$ `V8c`).
- [`examples/5SAK_demo/`](examples/5SAK_demo/) — Self-contained 3-ligand virtual screening demo.

---

## References & Scientific Acknowledgments

Vina-KB integrates concepts, potentials, search operators, optimization routines, and benchmarks from the following works and open-source packages:

### 1. Docking Engines & Empirical Scoring
- Trott O, Olson AJ. *AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading.* J. Comput. Chem. **31**, 455–461 (2010). DOI: `10.1002/jcc.21334`.
- Quiroga R, Villarreal MA. *Vinardo: A Scoring Function Based on Autodock Vina Improves Scoring, Docking, and Virtual Screening.* PLoS ONE **11**(5): e0155183 (2016). DOI: `10.1371/journal.pone.0155183`.

### 2. Global Search & Diversity Exploration (`V3–V6`)
- Mouret J-B, Clune J. *Illuminating search spaces by mapping elites (MAP-Elites).* arXiv:1504.04909 (2015).
- Liu Q, Wang D. *Stein Variational Gradient Descent: A General Purpose Bayesian Inference Algorithm.* NeurIPS (2016), arXiv:1608.04471.
- Hansen N. *The CMA Evolution Strategy: A Tutorial.* arXiv:1604.00772 (2016).

### 3. Binding-Site Flexibility & Distributional Robustness (`V3–V6`)
- Ikeguchi M, Ueno J, Sato M, Kidera A. *Protein Structural Change Upon Ligand Binding: Linear Response Theory.* Phys. Rev. Lett. **94**, 078102 (2005).
- Mohajerin Esfahani P, Kuhn D. *Data-driven distributionally robust optimization using the Wasserstein metric: performance guarantees and tractable reformulations.* Math. Program. **171**, 115–166 (2018), arXiv:1505.05116.

### 4. Knowledge-Based Potentials, Optimal Transport & Directional Interactions (`V1–V2.1`, `V8c`)
- Cuturi M. *Sinkhorn Distances: Lightspeed Computation of Optimal Transportation Distances.* NeurIPS (2013).
- Cuturi M, Doucet A. *Fast Computation of Wasserstein Barycenters.* ICML (2014), arXiv:1310.4375.
- Chen P, Ke Y, Lu Y, Du Y, Li J, Yan H, Zhao H, Zhou Y. *DLIGAND2: an improved knowledge-based energy function for protein–ligand interactions using the distance-scaled, finite, ideal-gas reference state.* J. Cheminform. **11**:52 (2019). DOI: `10.1186/s13321-019-0373-4`.
- Ferreira de Freitas R, Schapira M. *A systematic analysis of atomic protein–ligand interactions in the PDB.* Med. Chem. Commun. **8**, 1970–1981 (2017). DOI: `10.1039/c7md00381a`.
- Nittinger E, Inhester T, Bietz S, Meyder A, Schomburg KT, Lange G, Klein R, Rarey M. *A Large-Scale Analysis of Hydrogen Bond Interaction Patterns in Protein-Ligand Interfaces.* J. Med. Chem. **60**(10), 4245–4257 (2017). DOI: `10.1021/acs.jmedchem.7b00101`.
- Yang C, Zhang Y. *Delta Machine Learning to Improve Scoring-Ranking-Screening Performances of Protein-Ligand Scoring Functions.* J. Chem. Inf. Model. **62**(11), 2696–2712 (2022). DOI: `10.1021/acs.jcim.2c00485`.
- Kadukova M, Machado KS, Chacón P, Grudinin S. *KORP-PL: a coarse-grained knowledge-based potential for protein–ligand interactions.* Bioinformatics **37**(7), 943–950 (2021). DOI: `10.1093/bioinformatics/btaa748`.

### 5. Multifidelity Optimization, Monotonicity & Score Matching (`V2–V6`)
- March A, Willcox K. *Provably Convergent Multifidelity Optimization Algorithm Not Requiring High-Fidelity Derivatives.* AIAA J. **50**(5), 1079–1089 (2012).
- Peherstorfer B, Willcox K, Gunzburger M. *Survey of Multifidelity Methods in Uncertainty Propagation, Inference, and Optimization.* SIAM Rev. **60**(3), 550–591 (2018).
- Pya N, Wood SN. *Shape constrained additive models.* Stat. Comput. **25**, 543–559 (2015). DOI: `10.1007/s11222-013-9448-7`.
- You S, Ding D, Canini K, Pfeifer J, Gupta M. *Deep Lattice Networks and Partial Monotonic Functions.* NeurIPS (2017), arXiv:1709.06680.
- Hyvärinen A. *Estimation of Non-Normalized Statistical Models by Score Matching.* J. Mach. Learn. Res. **6**, 695–709 (2005).
- Vincent P. *A Connection Between Score Matching and Denoising Autoencoders.* Neural Comput. **23**(7), 1661–1674 (2011).
- Czarnecki WM, Osindero S, Jaderberg M, Swirszcz G, Pascanu R. *Sobolev Training for Neural Networks.* NeurIPS (2017).

### 6. Conformal Risk Control, Uncertainty & Abstention (`V5`, `V7`, `V8b`)
- Angelopoulos AN, Bates S, Fisch A, Lei L, Schuster T. *Conformal Risk Control.* ICLR (2024).
- Angelopoulos AN, Bates S, Candès EJ, Jordan MI, Lei L. *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control.* arXiv:2110.01052 (2022).
- Jang S, Park S, Woo S, Lee A. *Compute-Adaptive Risk Control: A Finite-Sample Calibration Layer for Early-Exit and Cascade Inference.* IEEE Access (2026). DOI: `10.1109/ACCESS.2026.3735066`.
- Hao H, Elhendawy N, Wang Y, Cheng L. *ConfDock: Atom-specific Uncertainty Quantification for Molecular Docking via Conformal Prediction.* bioRxiv (2026). DOI: `10.64898/2026.06.29.735353`.

### 7. Post-Docking Physics, Force Fields & Software Toolkits (`V8a–V8c`, CLI & Showcase)
- Halgren TA. *Merck molecular force field (MMFF94 / MMFF94s).* J. Comput. Chem. **17**(5–6), 490–519 (1996); **20**(7), 720–729 (1999).
- Eastman P, Galvelis R, Peláez RP, Abreu CRA, Farr SE, Gallicchio E, Gorenko A, Henry MM, Hu F, Huang J, Kaplinsky S, Chodera JD, Markland TE, Pande VS. *OpenMM 8: Molecular Dynamics Simulation with Machine Learning Potentials.* J. Phys. Chem. B **128**(1), 109–116 (2024).
- Boothroyd S et al. *Development and Benchmarking of Open Force Field 2.0.0: The Sage Small Molecule Force Field.* J. Chem. Theory Comput. **19**(11), 3251–3275 (2023).
- Landrum G et al. *RDKit: Open-Source Cheminformatics.* [https://www.rdkit.org](https://www.rdkit.org).
- O'Boyle NM, Banck M, James CA, Morley C, Vandermeersch T, Hutchison GR. *Open Babel: An open chemical toolbox.* J. Cheminform. **3**:33 (2011).
- Schrödinger, LLC. *The PyMOL Molecular Graphics System* (Open-Source Build; see [`.licenses/pymol_LICENSE.txt`](.licenses/pymol_LICENSE.txt)).

### 8. Zero-Leakage Benchmarks, Data Hygiene & Databases
- Buttenschoen M, Morris GM, Deane CM. *PoseBusters: AI-based docking methods fail to generate physically valid poses or generalise to novel sequences.* Chem. Sci. **15**, 3130–3139 (2024).
- Li J, Guan X, Zhang O, Sun K, Wang Y, Bagni D, Head-Gordon T. *Leak Proof PDBBind: A Reorganized Dataset of Protein-Ligand Complexes for More Generalizable Binding Affinity Prediction.* (2023).
- Wang Y, Sun K, Li J, Guan X, Zhang O, Bagni D, Zhang Y, Carlson HA, Head-Gordon T. *A workflow to create a high-quality protein–ligand binding dataset for training, validation, and prediction tasks.* Digital Discovery **4**, 1209–1220 (2025). DOI: `10.1039/d4dd00357h`.
- Graber D, Stockinger P, Meyer F, Mishra S, Buller R et al. *Resolving data bias improves generalization in binding affinity prediction.* Nat. Mach. Intell. (2025). DOI: `10.1038/s42256-025-01124-5`.
- Berman HM et al. *The Protein Data Bank (RCSB PDB).* Nucleic Acids Res. **28**, 235–242 (2000) ([Usage Policy](.licenses/pdb_database_LICENSE.txt)).
- Zdrazil B et al. *The ChEMBL Database in 2023: a drug discovery platform spanning multiple bioactivity data types and time periods.* Nucleic Acids Res. **52**(D1), D1180–D1192 (2024) ([Terms of Use](.licenses/chembl_database_LICENSE.txt)).

---

## License
- **Code License:** [Apache License 2.0](LICENSE) (extending AutoDock Vina 1.1.2, The Scripps Research Institute).
- **Data & Tool Notices:** Usage notices for RCSB PDB, ChEMBL, and PyMOL are archived in [`.licenses/`](.licenses/).
