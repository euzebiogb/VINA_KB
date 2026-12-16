# Vina-KB: A Portable Physics-Informed Extension of AutoDock Vina with Soft-Core Post-Optimization and Conformal Failure Abstention — Open Benchmarks and Call for Community Forks

**[Author Name(s) to be completed before ChemRxiv submission]**  
[Department / Institution], [City, Country]  
*Corresponding Author:* [email@institution.edu] | *Code & Pre-trained Models:* https://github.com/euzebiogb/VINA_KB

> **Community Preprint & Open-Benchmark Invitation:** This preprint introduces **Vina-KB**, an open-source, Apache-2.0 extension of AutoDock Vina 1.1.2 built explicitly to be **tested, stress-tested, and forked by the computational chemistry community** (`git clone https://github.com/euzebiogb/VINA_KB`). To eliminate hardware barriers, the default C++ build compiles **100% CPU-only** with zero GPU vendor lock-in, while offering opt-in AMD ROCm HIP GPU grid acceleration (`USE_ROCM=1`). Section 6 outlines concrete fork opportunities where external neural rescorers (e.g., GNINA 3D-CNN, RTMScore), CUDA/Metal backends, and flexible-sidechain protocols can immediately unlock the `+17.2 pp` (`PoseBusters`) and `+35.0 pp` (`Apo/Holo`) Top-20 pool headroom empirically identified in this study.

---

## Abstract

Classical empirical molecular docking remains the workhorse of structure-based virtual screening, yet suffers from three coupled bottlenecks: isotropic grid potentials that miss directional interaction physics, post-docking steric clashes or distorted geometries failing modern PoseBusters validity audits, and lack of calibrated uncertainty estimates to flag intractable complexes ("all-fail" cases). Here we present **Vina-KB**, a C++14 and Python extension of AutoDock Vina 1.1.2 integrating: (i) enhanced multimodal global search (MAP-Elites behavioral archives, Stein Variational Gradient Descent particle repulsion, correlated CMA crankshaft moves, and B-factor Wasserstein distributionally robust optimization); (ii) directional hydrogen-bonding, weak C–H···O/N polarization, $\pi$-stacking, $\sigma$-hole halogen, salt-bridge, Sinkhorn Optimal Transport pocket matching, and Anisotropic Network Model Linear Response Theory (ANM-LRT) rescoring (`V2.1 HF`); (iii) a fast (`~264 ms`), zero-leakage two-stage soft-core repulsion $\rightarrow$ tethered MMFF94s post-optimization layer (`V8a`); (iv) native C++ `Vinardo` and `--soft_repulsion` support (`V8b`); and (v) a conformal risk-control failure abstainer (`V7-Online`) calibrated on pocket, ligand, and Stage-1 funnel descriptors. Strictly adhering to zero-leakage temporal and sequence-disjoint curation (`Train-Pre2020`, $N=158$; conformal calibration `Bank 4`, $N=50$), blind evaluation on the `PoseBusters` benchmark ($N=227$; 94.3% novel UniProt accessions) lifts physically valid hit recovery (`PB-Valid & <= 2.0 Å`) from **64.3%** (vanilla Vina 1.1.2) and **68.7%** (`V4-S1`) to **76.7%** (`V8a`, $+12.4\text{ pp}$ over vanilla Vina; `+18/-0` paired improvements over `V4-S1`, McNemar $p = 7.63 \times 10^{-6}$), while elevating total `PB-Valid` from **84.6% to 98.7%** ($p = 4.66 \times 10^{-10}$) at a median runtime of `7.0 s` versus `8.3 s` for vanilla Vina. On unseen low-homology ChEMBL virtual screening (`6` targets $<35\%$ sequence identity, $N=1{,}140$ ligands), `V4-S1` improves `EF 1%` by **+60.0%** (`4.22` vs. `2.64`) and `BEDROC(alpha=80.5)` by **+33.5%** (`0.4545` vs. `0.3404`). Furthermore, `V7-Online` detects all-fail complexes with **AUROC = 0.871** on blind `PoseBusters` (reaching **95.7%** selective Top-1 accuracy at $51.1\%$ coverage, `0.9%` all-fail leakage) and **AUROC = 0.860** on `Bank 1` ($N=30$). Crucially, we also report negative and diagnostic findings transparently: per-instance routing across intra-family Vina solvers does not outperform single-best `V4-S1` (`77.5%`), coarse backbone-only statistical rescoring and local OpenMM sidechain relaxation (`40/40` parameterized) cannot rescue wrong-basin Top-1 poses, and Apo pockets with severe $<2.0\text{ \AA}$ rotamer occlusions (`Bank 2-40`, $N=40$) remain hard (`17.5%` Top-1), even though the multi-engine Top-20 pool (`V4-S1 + Vinardo + Vinardo-Soft`) already contains a $\le 2.0\text{ \AA}$ pose in **94.7%** (`PoseBusters`) and **52.5%** (`Bank 2-40`) of cases. Full source code, trained conformal bundles, and a one-command virtual screening CLI (`vina_kb_screen.py`) are openly released at **https://github.com/euzebiogb/VINA_KB** for community benchmarking and forks.

---

## 1. Introduction

Structure-based virtual screening and pose prediction rely heavily on fast empirical docking engines such as AutoDock Vina [1] and its reparameterized successor Vinardo [2]. Despite widespread adoption in academic and industrial drug discovery pipelines, classical grid-based docking exhibits well-documented structural and statistical limitations. First, standard Vina relies on distance-only, spherically symmetric Gaussian and repulsion terms evaluated on precomputed 3D grids, neglecting three-dimensional directionality in hydrogen bonds, weak polarized C–H···O/N contacts [3, 4], $\pi$-$\pi$ stacking, halogen $\sigma$-holes, and global pocket-ligand shape complementarity. Second, standard stochastic Monte Carlo search with independent trajectories wastes computational budget re-exploring identical basins while struggling in rugged, high-torsion pockets. Third, as demonstrated rigorously by the **PoseBusters** validation suite [5], both deep-learning and classical docking protocols frequently produce poses with mild-to-moderate steric clashes or strained intramolecular geometries even when heavy-atom root-mean-square deviation (RMSD) falls below $2.0\text{ \AA}$.

Parallel methodological advances outside classical docking offer direct remedies. Quality-diversity search (**MAP-Elites**) [6], **Stein Variational Gradient Descent (SVGD)** [7], and correlated evolutionary moves (**CMA-ES**) [8] explicitly balance multimodal basin coverage with local trajectory diversity. In statistical mechanics and robust optimization, **Wasserstein distributionally robust optimization (DRO)** [9] provides principled tolerance to positional uncertainty reflected in crystallographic B-factors, **Linear Response Theory (LRT)** coupled to elastic network models [10] estimates induced-fit protein compliance analytically, and **Sinkhorn Optimal Transport** [11, 12] captures global soft correspondence between ligand pharmacophores and pocket hotspots. Meanwhile, empirical data-hygiene audits [13–15] have exposed severe protein-family and temporal leakage in legacy PDBbind evaluations, underscoring the necessity of strict pre-2020 versus post-2020 sequence- and ligand-disjoint splits. Finally, finite-sample **Conformal Risk Control (CRC)** [16–19] enables principled abstention and cascade inference when predictions are unreliable.

Here we synthesize these cross-disciplinary ideas into **Vina-KB**, an open-source extension of AutoDock Vina 1.1.2 designed as a clean, reproducible experimental testbed rather than a black-box commercial tool. Rather than reporting only cherry-picked improvements, this work systematically evaluates every architectural layer—from native C++ search and optional AMD ROCm HIP GPU grid acceleration (`V0`–`V6`), through conformal failure abstention (`V7`), to an incremental post-docking and orthogonal-engine rescue ladder (`V8a`–`V8c`)—strictly on zero-leakage post-2020 blind benchmarks. We publish all code, weights, benchmark scripts, and an accessible virtual screening CLI (`vina_kb_screen.py`) at https://github.com/euzebiogb/VINA_KB, explicitly inviting community testing, independent validation, and architectural forks.

---

## 2. Theory, Architecture, and Incremental Design (`V0` $\rightarrow$ `V8c`)

### 2.1 Search Space Diversity & Distributional Robustness (`V3–V4`)
To mitigate premature convergence in multimodal pockets without inflating exhaustiveness, Vina-KB augments Vina's iterated local search (`parallel_mc` / `monte_carlo`) with three native C++ mechanisms:
1. **Behavioral Niche Archive (MAP-Elites):** Conformational minima are discretized onto low-dimensional descriptors (centroid coordinates and molecular span/orientation), preserving top-scoring representatives across distinct spatial sub-pockets rather than collapsing the archive into a single cluster [6].
2. **SVGD Inter-Chain Repulsion:** Across Monte Carlo workers, candidate centers experience a repulsive RBF kernel gradient $\sum_j \nabla_{x_j} k(x_j, x_i)$ pushing walkers out of redundant local minima [7].
3. **Correlated Multi-DOF / Crankshaft Mutations (`CMA-Mutate`):** Alongside single-torsion perturbations, coupled rigid-body and multi-torsion crankshaft moves preserve internal anchoring while exploring ring/linker flips [8].
4. **B-Factor Wasserstein DRO Grid Smoothing (`--dro_bfactor`):** Crystallographic thermal B-factors $B_a$ of receptor atoms define local coordinate uncertainty $\sigma_a = \sqrt{B_a / (8\pi^2)}$. During `cache::populate`, each receptor atom contribution is integrated over a tractable 3-point Wasserstein ambiguity quadrature along principal displacement scales controlled by `--dro_bfactor`, softening brittle steric walls around mobile sidechains without blurring rigid core residues [9].

### 2.2 Native C++ High-Fidelity Rescoring (`V2.1 HF`) and Multifidelity Refinement (`V4–V6`)
Following global Monte Carlo search, candidate modes are re-evaluated and optionally locally refined using the native C++ `hf_scorer` module (`--hf_rescore`) parameterized by monotonic/regularized pre-2020 weights (`weights/v21_weights.txt`) over nine physically interpretable descriptors [3, 4, 10–12, 20–23]:
$$E_{\text{HF}}(x) = E_{\text{Vina}}(x) + w_{\text{hb}}\,E_{\text{hb\_dir}} + w_{\text{whb}}\,E_{\text{weak\_hb}} + w_{\pi}\,E_{\pi} + w_{\text{hal}}\,E_{\text{hal}} + w_{\text{sb}}\,E_{\text{sb}} + w_{\text{bp}}\,E_{\text{buried}} + w_{\text{ot}}\,E_{\text{Sinkhorn}} + w_{\text{lrt}}\,E_{\text{ANM-LRT}}$$
where:
- **3D Directional Terms:** $E_{\text{hb\_dir}}$ enforces donor–acceptor angular alignment; $E_{\text{weak\_hb}}$ models polarized C–H···O/N contacts with smooth `tanh` saturation [4]; $E_{\pi}$ scores ring-plane coplanarity and T-shaped/parallel-displaced offsets [3]; $E_{\text{hal}}$ captures $\sigma$-hole alignment for Cl/Br/I; and $E_{\text{sb}}$ scores formal charge-pair complementarity.
- **Sinkhorn Optimal Transport ($E_{\text{Sinkhorn}}$):** Computes entropically regularized Wasserstein transport [11] between ligand heavy atoms and pocket chemical/pharmacophoric receptor anchor densities, rewarding global pocket occupancy even under small coordinate shifts.
- **ANM Linear Response Theory ($E_{\text{ANM-LRT}}$):** Constructs an Anisotropic Network Model (ANM) Hessian over the closest $N_{\text{CA}} \le 55$ pocket $C_\alpha$ atoms ($10.0\text{ \AA}$ cutoff), diagonalizes low-frequency normal modes, and evaluates the linear response elastic energy $\Delta E_{\text{LRT}} \propto -\mathbf{f}^\top \mathbf{H}^+ \mathbf{f}$ under repulsive protein–ligand forces [10].

To accelerate exploration and enable `(6+K)`-DOF local surrogate refinement (`V6a`), we further implemented: (i) an optional **AMD ROCm HIP GPU kernel** (`gpu_grid.hip`, `libvina_gpu_grid.so`) supporting 7-state ANM LogSumExp Boltzmann ensemble grids (`--lse_ensemble`, $\beta = 2.5\text{ kcal/mol}^{-1}$), hyperbolic `tanh` repulsion soft-capping (`--soft_cap 25.0`), and batched scoring (`vina_gpu_batch_vina_score`); and (ii) derivative-free trust-region radial basis function optimization (**MF-RBF**) [24, 25] over rigid-body DOFs (`V4b`, 6D) or top-$K$ active ligand torsions (`V6a`, $6+K$ DOF). Crucially for community portability, all GPU entry points compile cleanly through a zero-dependency CPU fallback (`gpu_grid_stub.cpp`) when `USE_ROCM=0` (default).

### 2.3 Two-Stage Soft-Core Repulsion $\rightarrow$ MMFF94s Post-Optimization (`V8a`)
To resolve residual steric overlaps and subtle valence/ring distortions identified by PoseBusters checks—strictly without leaking reference crystal coordinates—we implemented a lightweight post-docking optimizer (`vina_kb_v8/post_opt_softcore.py`). Given the docked heavy-atom PDBQT pose $X_0 \in \mathbb{R}^{n_{\text{heavy}} \times 3}$, the ligand graph is sanitized from 2D topology, assigned $X_0$, and protonated via `Chem.AddHs(..., addCoords=True)`. Optimization runs only when triggered (`min(d_{rl} / (R_r + R_l)) < 0.74` or any PoseBusters check fails) in two analytical L-BFGS-B stages using RDKit MMFF94s [26] intramolecular forces plus external protein–ligand repulsion and harmonic heavy-atom tethering:
- **Stage 1A (Soft-Core Repulsion):**
  $$\phi_{\text{soft}}(d_{rl}; R_{rl}) = w_{\text{rep}} \frac{u_{rl}^2}{1 + 1.5\,u_{rl}^2}, \qquad u_{rl} = \max(0,\, 0.78\,R_{rl} - d_{rl})$$
  capping the repulsive gradient at high overlap so colliding ligand atoms slide smoothly out of receptor walls without numerical blow-up.
- **Stage 1B (Physical Steric Wall + Tethered MMFF94s):**
  $$E_{\text{total}}(X) = E_{\text{MMFF94s}}(X) + k_{\text{tether}} \sum_{l=1}^{n_{\text{heavy}}} \|x_l - x_{l,0}\|^2 + 1.5\,w_{\text{rep}} \sum_{r,l} \max(0,\, 0.76\,R_{rl} - d_{rl})^2$$
  where $(k_{\text{tether}} = 10.0,\; w_{\text{rep}} = 50.0,\; \text{mode}=\text{triggered})$ was selected solely on `Bank 4` ($N=50$).

### 2.4 Conformal Risk Control Failure Abstention ("Casos Omissos", `V7`)
Rather than treating every docked output as equally trustworthy, **V7** reframes reliability as an explicit selective prediction problem [16–19]:
- **`V7-Pre` (64 static descriptors, $<50\text{ ms}$):** Pocket geometry and 26-ray hemispherical burial/openness (`pkt_burial_ratio`, `pkt_heavy_density_10A`), local ANM eigenvalues ($\lambda_1, \lambda_3/\lambda_1$, compliance trace), normalized B-factors, pocket residue chemistry fractions, 2D RDKit ligand descriptors, and pocket–ligand coupling terms (zero crystal coordinates).
- **`V7-Online` (82 descriptors):** Augments `V7-Pre` with 18 observable Stage-1 (`V4-S1`) docking signals: Top-1 affinity, energy gaps (`s1_score_gap_1_2`, `s1_score_gap_1_3`), Top-5 score spread (`s1_score_spread_top5`), pose cluster RMSD spread, HF energy breakdown, and pose clash ratio.

On `Train-Pre2020` ($N=158$), 5-fold `StratifiedGroupKFold` grouped by `uniprot_id` selected regularized model families (`HistGB_d2` for `V7-Pre`; `ShallowRF` for `V7-Online`) predicting both per-solver success $\hat{p}_m(x)$ and direct solvability $\hat{p}_{\text{solv}}(x) = P(\exists m:\text{Top-1}_m \le 2.0\text{ \AA} \mid x)$. On frozen `Bank 4` ($N=50$), Conformal Risk Control (CRC) [16] selects the smallest threshold $\hat{\tau}(\alpha)$ guaranteeing finite-sample accepted all-fail rate $\le \alpha$ ($\alpha \in \{0.15, 0.20, 0.25\}$), flagging compounds with $\hat{p}_{\text{solv}}(x) < \hat{\tau}(\alpha)$ as `WARNING_CASO_OMISSO`.

### 2.5 Orthogonal Native C++ `Vinardo` (`V8b`) and Backbone/OpenMM Rescue (`V8c`)
To test whether flagging `Casos Omissos` via `V7-Online` can actively rescue failed complexes using orthogonal physics, we:
1. Implemented native **`--scoring vinardo`** [2] (Vinardo radii for `C=2.0`, `N=1.7`, `O=1.6`, 4 distance-additive terms + `num_tors_div`) and **`--soft_repulsion`** directly in C++ (`atom_constants.h`, `everything.cpp`, `main.cpp`) (`V8b`).
2. Trained a zero-leakage coarse backbone-frame (`N, CA, C`) 3D statistical potential inspired by `KORP-PL` [27] ($5 \times 5 \times 8 \times 3$ log-odds over $44{,}828$ native vs. $524{,}634$ decoy contacts on `Train-Pre2020`), and implemented 2-stage soft-core $\rightarrow$ full physical **OpenMM 8.6** [28] (`amber/ff14SB` + **OpenFF 2.1.0 Sage** [29] with RDKit MMFF94/Gasteiger preset charges; distant atoms frozen via `mass=0`, backbone tethered, pocket sidechains within $5.5\text{ \AA}$ free) (`V8c`).

---

## 3. Zero-Leakage Benchmark Cohorts and Statistical Protocol

Following recent leakage audits [13–15], every split was programmatically audited (`zero_leakage_audit_v6.json`) against `Train-Pre2020` ($N=158$, release dates $\le \text{2019-12-04}$) before blind evaluation (Table 1). Symmetry-corrected heavy-atom RMSD was computed in-place via RDKit graph automorphisms, PoseBusters physical validity (`sanitized_ok`, covalent bond lengths $0.95\text{–}2.30\text{ \AA}$, internal non-bonded clashes $\ge 0.70\,(R_i+R_j)$, aromatic ring planarity $\le 0.25\text{ \AA}$, protein–ligand clash $\ge 0.70\,(R_r+R_l)$) was evaluated identically across all solvers, paired binary differences were tested via two-sided exact McNemar tests, continuous RMSD shifts via Wilcoxon signed-rank tests, and 95% confidence intervals via $10{,}000$-resample bootstrap (2,000 for V7/V8 summary metrics).

**Table 1.** Zero-leakage audit summary across all training, calibration, and strictly blind evaluation cohorts.

| Split | Role | $N$ | Overlap vs. `Train-Pre2020` (PDB / UniProt / `UniProt+InChIKey`) | Audit |
|---|---|---:|---|---|
| **Train-Pre2020** | Weight fit (`V2.1`), `V7` CV/fit, `V8c` BB-potential | 158 | Reference (`<= 2019-12-04`) | — |
| **Bank 4** | `V5`/`V7` CRC calibration, `V8a`–`V8c` param selection | 50 | `0` / `0` / `0` (`>= 2020-01-01`) | `PASS` |
| **Bank 1** | Blind Holo redocking | 30 | `0` / `0` / `0` (`>= 2021-08-25`) | `PASS` |
| **PoseBusters Public** | Blind large-scale Holo + physical validity | 227 | `0` / `12` (`214` novel UniProt) / `0` | `PASS` |
| **Bank 2-40** | Blind Apo/Holo OOD cross-docking | 40 | `0` / `0` / `0` | `PASS` |
| **Bank 3A (`RCSB Kd/Ki`)** | Blind temporal affinity scoring power | 90 Cal / 110 Test | `0` / `5` (Test) / `0` (`Test >= 2020-01-15`) | `PASS` |
| **Bank 3B (`ChEMBL`)** | Blind low-homology VS (`6` targets, $21.7\text{–}32.8\%$ seqID) | 1,140 | `0` / `0` / `0` (`180` actives $\le 500\text{ nM}$, `960` inactives $\ge 10\,\mu\text{M}$) | `PASS` |

---

## 4. Results

### 4.1 Optional GPU Grid Acceleration and Numerical Parity (`test_v6`, `test_gpu_batch_vs`)
On an AMD Radeon RX 9070 XT (`gfx1201`, ROCm 6.4.0 via WSL2 `/dev/dxg`), the HIP grid kernel accelerated 7-state ANM LogSumExp + DRO + Soft-Cap grid population by **59.0×** cold-start on `32MA` (`17,236.8 ms` $\rightarrow$ `292.2 ms`, max diff $6.40\times 10^{-4}\text{ kcal/mol}$) and **283.7×** steady-state on `6WFN_vs_2OB0` (`25,596.7 ms` $\rightarrow$ `90.2 ms`, max diff $5.62\times 10^{-4}\text{ kcal/mol}$). Analytical `(6+K)`-DOF torsion gradients matched central finite differences within $5.97\times 10^{-5}$ relative error with $0.00000\text{ \AA}$ bond-length drift. On high-throughput batched Vina scoring across `19,000` conformations (`BCL2` `2W3L`, 190 ChEMBL ligands), the GPU kernel achieved **`1,333,398.4 poses/s`** (`14.25 ms` vs. `549.83 ms` C++ host, **38.59× speedup**, max parity diff $9.3\times 10^{-5}\text{ kcal/mol}$). Meanwhile, vanilla `--scoring vina` preserved bit-identical reproduction (`32MA = -8.4 kcal/mol`, `0.000 Å` RMSD), and the CPU-only default build compiles and runs with zero GPU libraries (`--gpu_grid` falls back cleanly to CPU).

### 4.2 Holo Redocking & the `V8a` Soft-Core Physical Validity Leap (`PoseBusters N=227`, `Bank 1 N=30`)

Table 2 details the blind progression across `PoseBusters` ($N=227$, Figure 1 and Figure 4). Moving from vanilla Vina (`V0`) to `V4-S1` (`exhaustiveness=4`) increased `Top-1 <= 2.0 Å` from **73.6%** to **77.5%** (`77.6%` on the 214 strictly novel UniProt complexes), significantly improved continuous RMSD (Wilcoxon $p = 0.0215$), and cut median runtime by **22.6%** (`8,346 ms` $\rightarrow$ `6,460 ms`). On `Bank 1` ($N=30$), `V4b` (`exhaustiveness=8 + 6D MF-RBF`) achieved **53.3%** Top-1 (`1.532 Å` median RMSD vs. `3.135 Å` `V0`), and all `V4/V6` variants improved flexible ligands ($\ge 9$ torsions) from `30.0%` (`V0`) to **50.0%**.

Crucially, `V4-S1` still left 20 of 176 sub-$2.0\text{ \AA}$ PoseBusters hits failing physical validity (`PB-Valid = 84.6%`, `PB-Valid & <= 2.0 Å = 68.7%`). Applying **`V8a` two-stage soft-core repulsion $\rightarrow$ tethered MMFF94s** (triggered on 39/227 borderline complexes; `264.2 ms` mean optimization time) lifted **`PB-Valid` from `84.6%` to `98.7%`** (`+32 / -0` paired rescues, McNemar $p = 4.66 \times 10^{-10}$) and **`PB-Valid & <= 2.0 Å` from `68.7%` to `76.7%`** (**+8.0 pp** over `V4-S1`, **+12.4 pp** over `V0`, `+18 / -0` paired improvements, McNemar $p = 7.63 \times 10^{-6}$), while also improving overall RMSD (Wilcoxon $p = 0.0142$) with **zero** Top-1 regressions (`77.5%`). Structural rescues across rigid, medium, and Apo pockets are visualized in Figure 2 (`6YYO_Q1K`: `9.803 Å` $\rightarrow$ `0.420 Å`; `7OFF_VCB`: `6.442 Å` $\rightarrow$ `0.285 Å` recovering 4 H-bonds; `7P5T_5YG`: `10.717 Å` $\rightarrow$ `1.083 Å`; `7TAB_vs_2GRC`: `2.771 Å` $\rightarrow$ `0.768 Å`).

**Table 2.** Blind `PoseBusters` ($N=227$) progression across `V0`–`V8c` and multi-engine Top-20 pool oracle.

| Method | Top-1 $\le 2.0\text{ \AA}$ [95% CI] | `PB-Valid` (%) | `PB-Valid & <= 2.0 Å` [95% CI] | Med RMSD ($\text{\AA}$) | Med Time (s) |
|---|---:|---:|---:|---:|---:|
| **V0 (Vanilla Vina 1.1.2, `exh=8`)** | 73.6% [67.8, 79.3] | 84.6% | 64.3% [58.1, 70.5] | 0.893 | 8.3 |
| **V4-S1 (`exh=4` + HF V2.1)** | **77.5%** [71.8, 82.8] | 84.6% | 68.7% [62.6, 74.5] | 0.849 | **6.5** |
| **V4b (`exh=8` + 6D MF-RBF)** | 77.1% [71.4, 82.4] | 83.7% | 67.4% [61.2, 73.6] | 0.867 | 12.9 |
| **V6a (`GPU + 6+4-DOF MF-RBF`)** | 77.1% [71.4, 82.4] | 82.4% | 65.2% [59.0, 71.4] | **0.843** | 17.3 |
| **V8a (`V4-S1 + Soft-Core MMFF94s`)** | **77.5%** [71.8, 82.8] | **98.7%** | **76.7%** [70.9, 81.9] | 0.849 | 7.0 |
| **V8b (`+ Selective Vinardo Rescue + V8a`)** | **77.5%** [71.8, 82.8] | **98.7%** | 76.2% [70.5, 81.5] | 0.848 | 8.0 |
| **V8c (`+ KORP-BB Pool`, `w_bb=0.0`)** | **77.5%** [71.8, 82.8] | **98.7%** | **76.7%** [70.9, 81.9] | 0.849 | 6.5 |
| **V8c (`+ OpenMM 2-Stage FlexPocket`)** | 77.1% [71.4, 82.4] | **98.7%** | 76.2% [70.5, 81.5] | 0.853 | 7.4 |
| *Standalone `Vinardo + V8a` (`exh=8`)* | 72.2% | — | 70.9% | 0.934 | 13.1 |
| *Diagnostic: Top-20 Pool Oracle* | **94.7%** | — | — | — | — |

### 4.3 Low-Homology Virtual Screening (`Bank 3B`) and Affinity Scoring Trade-Off (`Bank 3A`)

Across 1,140 experimentally tested ChEMBL ligands spanning 6 unseen targets ($21.7\text{–}32.8\%$ sequence identity to `Train-Pre2020`; 30 actives $\le 500\text{ nM}$ and 160 inactives $\ge 10\,\mu\text{M}$ per target), **`V4-S1` (`exhaustiveness=4`)** delivered substantial early-enrichment gains over vanilla Vina (`exhaustiveness=8`) while running **19.2% faster** (`7,566 ms` vs. `9,368 ms`, Table 3): **+60.0% EF 1%** (`4.22` vs. `2.64`), **+33.5% BEDROC($\alpha=80.5$)** (`0.4545` vs. `0.3404`), and **+16.6% BEDROC($\alpha=20$)** (`0.4348` vs. `0.3730`), driven by kinase/phosphodiesterase ATP-site gains (`AURKA` BEDROC20 `0.279` $\rightarrow$ `0.476`; `GSK3B` `0.163` $\rightarrow$ `0.318`; `PDE4B` AUROC `0.898`). Notably, on the macrocyclic PPI cleft `BCL2` ($21.74\%$ seqID), unmodified `V0` outperformed `V4-S1` (`AUROC 0.719` vs. `0.628`), demonstrating target-class sensitivity. On `Bank 3A` (`RCSB Kd/Ki` blind test $N=110$ post-2020), `V4b` slightly improved Spearman rank correlation ($\rho = 0.3719$ vs. $0.3704$ `V0`) without improving linear $\text{p}K$ Pearson $r$ (`0.3573` vs. `0.3815`), confirming that pose-ranking weights alone do not recalibrate absolute cross-target $\Delta G$ desolvation offsets.

**Table 3.** Blind ChEMBL low-homology virtual screening (`Bank 3B`, $N=1{,}140$) and `Bank 3A` ($N=110$) scoring power.

| Benchmark & Method | Mean AUROC | BEDROC ($\alpha=20$) | BEDROC ($\alpha=80.5$) | EF 1% | EF 5% | LogAUC | Med Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Bank 3B: V0_screen (`exh=8`)** | 0.7173 | 0.3730 | 0.3404 | 2.64 | 2.53 | 0.2974 | 9,368 |
| **Bank 3B: V4_S1_screen (`exh=4`)** | **0.7187** | **0.4348** | **0.4545** | **4.22** | **3.06** | **0.3200** | **7,566** |
| **Bank 3B: V6a_screen (`exh=4, (6+4)-DOF`)** | 0.7133 | 0.4081 | 0.3995 | 2.64 | 2.85 | 0.3065 | 9,525 |

### 4.4 Instance-Specific Routing vs. Conformal "Caso Omisso" Abstention (`V7`)

Testing our meta-router hypothesis (`V7`, Figure 3) revealed a sharp dichotomy:
1. **Intra-Vina Solver Routing Did Not Outperform `V4-S1`:** Across `PoseBusters` ($N=227$), 66.1% (`150/227`) of complexes pass on all five Vina-KB variants (`V0`, `V4-S1`, `V4b`, `V6a`, `V6b`) and 14.5% (`33/227`) fail on all five, leaving only 19.4% (`44/227`) borderline disagreements. Neither static `V7-Pre` (`76.7%`) nor `V7-Online` (`77.5%`, `+4/-4` vs. `V4-S1`, McNemar $p=1.000$) closed the gap toward the multi-solver oracle (`85.5%`), because variants sharing the same Monte Carlo engine exhibit tightly correlated residual noise.
2. **Conformal "Caso Omisso" Detection Succeeded Strongly:** Predicting whether *any* Vina-KB solver succeeds vs. fails (`All-Fail`) achieved **AUROC = 0.801** pre-docking (`V7-Pre`) and **AUROC = 0.871** (`AUPRC = 0.520` vs. `0.145` base) post Stage-1 (`V7-Online`) on blind `PoseBusters`, plus **AUROC = 0.860 / 0.873** on `Bank 1` and **AUROC = 0.696** (`AUPRC = 0.878`) on `Bank 2-40`. Key physical drivers were Stage-1 score landscape sharpness (`s1_score_spread_top5`, `s1_score_gap_1_3`, `s1_score_gap_1_2`) and pocket atomic packing density (`pkt_heavy_density_10A`). Applying `Bank 4` CRC thresholds on blind `PoseBusters` ($\alpha=0.15$, $\hat{\tau}=0.650$) yielded **95.7% selective Top-1 $\le 2.0\text{ \AA}$** at $51.1\%$ coverage (`0.9%` all-fail leakage); at $\alpha=0.25$ ($\hat{\tau}=0.430$, $82.4\%$ coverage), selective accuracy reached **85.6%** while isolating a rejected cohort enriched **3.1×** in true `All-Fail` complexes (`45.0%` vs. `14.5%` base).

### 4.5 Apo/Holo Cross-Docking (`Bank 2-40`) & Multi-Engine Pool Anatomy (`V8b–V8c`)

On blind `Bank 2-40` Apo/Holo pairs ($N=40$, `72.5%` rigid-receptor All-Fail), `V6_cross` improved Top-3 (`35.0%`) and Top-9 (`45.0%`) over `V0_cross` (`32.5%`/`40.0%`), and `V8a` raised `PB-Valid` from `77.5%` (`V4-S1`) to **97.5%** (`+8/-0`, McNemar $p=0.0078$; Wilcoxon RMSD $p=0.0077$). However, neither selective `Vinardo` replacement (`V8b`: `77.5%` PoseBusters, `7.5%` Bank 2-40), the coarse backbone log-odds potential (`w_bb=0.0` selected on `Bank 4`), nor 2-stage soft-core **OpenMM 8.6 + OpenFF Sage** flexible-sidechain minimization (`40/40` PoseBusters and `22/22` Bank 2-40 parameterized cleanly with zero fallbacks: `77.1%` PoseBusters, `17.5%` Bank 2-40) surpassed `V4-S1 + V8a` Top-1 (`77.5%` / `17.5%`). Crucially, diagnosing the multi-engine Top-20 pool (`V4-S1 + Vinardo + Vinardo-Soft`, Figure 4D) revealed why: **94.7%** of `PoseBusters` and **52.5%** of `Bank 2-40` complexes *already contain* a $\le 2.0\text{ \AA}$ native pose in the combined pool—demonstrating **+17.2 pp** (`PoseBusters`) and **+35.0 pp** (`Bank 2-40`) unrealized ranking headroom.

---

## 5. Discussion: Why Geometry Post-Optimization Works and Where Headroom Lives

Three concrete scientific lessons emerge from this end-to-end ladder:
1. **Post-docking soft-core $\rightarrow$ MMFF94s (`V8a`) solves geometry/clash failures cleanly:** Roughly 42% (`24/57`) of PoseBusters `PB-Valid & <= 2.0 Å` failures in classical Vina-family outputs stem from mild steric overlaps or strained ring/bond geometry despite correct pose placement. Two-stage soft-core repulsion prevents $1/r^{12}$ gradient blow-up and fixes nearly all of these (`98.7% PB-Valid`) in `~0.26 s` without compromising pose RMSD.
2. **Local minimization cannot jump across energy basins:** Even full Amber `ff14SB` + OpenFF `2.1.0` flexible-sidechain relaxation in OpenMM only shifts atoms by `~0.3–1.0 Å`. When a Top-1 pose lands in an incorrect pocket sub-site (`> 3.0 Å`), local minimization refines the wrong basin rather than jumping to the native mode. Similarly, coarse `N,CA,C` backbone-only histograms lack the fine sidechain steric specificity needed to outrank near-native decoys.
3. **Orthogonal rescoring and Apo sidechain flexibility *during* search are the true missing links:** Our `V7-Online` abstainer (`AUROC = 0.871`) already flags the exact ~18–25% `Casos Omissos` where Vina fails, and our `V8b` pool (`V4-S1 + Vinardo + Vinardo-Soft`) already samples the native pose in **94.7%** (`PoseBusters`) and **52.5%** (`Bank 2-40`) of cases. Routing *only* those flagged `Casos Omissos` to deep neural/graph rescorers (e.g., GNINA 3D-CNN [31] or RTMScore [32]) or explicit receptor sidechain sampling (`--flex`) is therefore far more promising than modifying empirical pair-weights further.

---

## 6. Open-Source Software, Quick Start & Call for Community Forks

**Repository:** **https://github.com/euzebiogb/VINA_KB** (Apache-2.0 License)

We explicitly designed **Vina-KB** so any computational chemist or ML researcher can compile, reproduce, benchmark, and fork it in minutes on a standard CPU workstation:
- **Zero-GPU Portable Default:** Compiling (`cd vina_src/build/linux/release && make -j8`) produces a pure CPU binary via `gpu_grid_stub.cpp` with zero ROCm/CUDA requirements. AMD GPU users can optionally enable HIP acceleration via `make USE_ROCM=1`.
- **One-Command Production Screening (`vina_kb_screen.py`):**

```bash
python3 vina_kb_screen.py \
  --receptor target.pdb \
  --ligands library.smi \
  --ref_ligand cocrystal_ligand.sdf \
  --mode best \
  --out screening_results \
  --workers 4 --cpu 4
```

Outputs include `screening_ranked.csv` (ranked by `score_hf`, annotated with `p_solvable`, `pb_valid`, and `HIGH_CONFIDENCE` / `MEDIUM_CONFIDENCE` / `WARNING_CASO_OMISSO`), `top_hits.sdf` (minimized 3D poses ready for PyMOL/ChimeraX), and `screening_summary.json`.

### High-Impact Fork Opportunities for the Community
We warmly invite forks, pull requests, and independent benchmark evaluations targeting six open challenges directly exposed by our results:

| Fork Opportunity | Concrete Entry Point in `VINA_KB` | Target Bottleneck / Expected Gain |
|---|---|---|
| **1. Neural Pool Rescoring on `Casos Omissos`** | Plug `GNINA` [31] or `RTMScore` [32] into `vina_kb_v8/run_v8b_vinardo_rescue.py` Top-20 pools **only** when `V7-Online` flags `WARNING_CASO_OMISSO` | Unlock the **94.7%** (`PoseBusters`) and **52.5%** (`Bank 2-40`) Pool Oracle without slowing routine hits |
| **2. CUDA / Apple Metal Port of `gpu_grid.h`** | Implement CUDA/Metal kernels matching the C ABI in `vina_src/src/lib/gpu_grid.h` | Extend `59–284×` grid speedups and `1.33M poses/s` batch scoring beyond AMD ROCm |
| **3. Conformal-Triggered Explicit `--flex` Docking** | Trigger Vina flexible sidechain docking automatically on top-ANM/B-factor residues when `V7` detects Apo clash risk | Rescue the `11/40` severe `< 2.0 Å` Apo rotamer occlusions (`Bank 2-40`) |
| **4. $\Delta G$-Calibrated Affinity Head** | Fit non-ranking desolvation/entropy terms on `Bank 3A` (`train/cal` split) atop `hf_scorer` features | Bridge intra-pocket pose ranking (`EF1% 4.22`) with cross-target $\text{p}K$ correlation (`Bank 3A`) |
| **5. Cofactor, Metal & Explicit Water Descriptors** | Extend `vina_kb_v7/extract_v7_features.py` and `hf_scorer.cpp` for conserved pocket waters & metalloenzymes | Address residual `25/33` hard rigid/medium `PoseBusters` search failures |
| **6. Broader Independent Benchmarks** | Test `vina_kb_screen.py` on LIT-PCBA, DEKOIS 2.0, Runs-N-Poses, and prospective medicinal chemistry campaigns | Stress-test `V4-S1 + V8a + V7` generalization beyond ChEMBL and PoseBusters |

---

## 7. Data Availability, Ethics & Generative AI Transparency

- **Code & Benchmarks:** All C++/HIP source code, `V2.1` weights, pre-trained `V7` conformal bundle (`v7_router_model.joblib`), `V8a`–`V8c` scripts, benchmark protocol manifests, and summary CSVs/JSONs are openly available at https://github.com/euzebiogb/VINA_KB under the Apache-2.0 License. Raw copyrighted literature PDFs and large intermediate coordinate archives are excluded via `.gitignore` and can be regenerated cleanly from public RCSB PDB [33] and ChEMBL [34] identifiers listed in `benchmark/BENCHMARK_PROTOCOL.md`.
- **Author Contributions (Template):** [A.B.] conceived the study, directed architecture and validation criteria, and verified all experimental benchmarks; [C.D.] ... *(to be finalized by human authors before submission)*.
- **Conflicts of Interest:** The authors declare no competing financial interests.
- **Generative AI Transparency Statement:** *During the preparation of this work, the authors used Google Antigravity (AI coding and research assistant) with the purpose of accelerating C++/HIP code refactoring, Python pipeline automation, statistical visualization, and manuscript drafting. After using this tool, the human authors independently reviewed, verified, and validated all code, benchmark executions, and scientific claims, and assume full responsibility for the integrity and accuracy of the published preprint.*

---

## References

1. Trott O, Olson AJ. *AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading.* J. Comput. Chem. **31**, 455–461 (2010). DOI: `10.1002/jcc.21334`.
2. Quiroga R, Villarreal MA. *Vinardo: A Scoring Function Based on Autodock Vina Improves Scoring, Docking, and Virtual Screening.* PLoS ONE **11**(5): e0155183 (2016). DOI: `10.1371/journal.pone.0155183`.
3. Ferreira de Freitas R, Schapira M. *A systematic analysis of atomic protein–ligand interactions in the PDB.* MedChemComm **8**, 1970–1981 (2017). DOI: `10.1039/c7md00381a`.
4. Nittinger E, Inhester T, Bietz S, Meyder A, Schomburg KT, Lange G, Klein R, Rarey M. *Large-Scale Analysis of Hydrogen Bond Interaction Patterns in Protein–Ligand Interfaces.* J. Med. Chem. **60**(10), 4245–4257 (2017). DOI: `10.1021/acs.jmedchem.7b00101`.
5. Buttenschoen M, Morris GM, Deane CM. *PoseBusters: AI-based docking methods fail to generate physically valid poses or generalise to novel sequences.* Chem. Sci. **15**, 3130–3139 (2024). DOI: `10.1039/D3SC04185A`.
6. Mouret J-B, Clune J. *Illuminating search spaces by mapping elites.* arXiv:1504.04909 (2015).
7. Liu Q, Wang D. *Stein Variational Gradient Descent: A General Purpose Bayesian Inference Algorithm.* NeurIPS (2016).
8. Hansen N. *The CMA Evolution Strategy: A Tutorial.* arXiv:1604.00772 (2016).
9. Mohajerin Esfahani P, Kuhn D. *Data-driven distributionally robust optimization using the Wasserstein metric: performance guarantees and tractable reformulations.* Math. Program. **171**, 115–166 (2018). DOI: `10.1007/s10107-017-1172-1`.
10. Ikeguchi M, Ueno J, Sato M, Kidera A. *Protein Structural Change Upon Ligand Binding: Linear Response Theory.* Phys. Rev. Lett. **94**, 078102 (2005). DOI: `10.1103/PhysRevLett.94.078102`.
11. Cuturi M. *Sinkhorn Distances: Lightspeed Computation of Optimal Transportation Distances.* NeurIPS (2013).
12. Cuturi M, Doucet A. *Fast Computation of Wasserstein Barycenters.* ICML (2014).
13. Li J, Guan X, Zhang O, Sun K, Wang Y, Bagni D, Head-Gordon T. *Leak Proof PDBBind: A Reorganized Dataset of Protein–Ligand Complexes for More Generalizable Binding Affinity Prediction.* bioRxiv (2023).
14. Wang Y, Sun K, Li J, Guan X, Zhang O, Bagni D, Zhang Y, Carlson HA, Head-Gordon T. *A workflow to create a high-quality protein–ligand binding dataset for training, validation, and prediction tasks.* Digital Discovery **4**, 1209–1220 (2025). DOI: `10.1039/d4dd00357h`.
15. Graber D, Stockinger P, Meyer F, Mishra S, Buller R. *Resolving data bias improves generalization in binding affinity prediction.* Nat. Mach. Intell. (2025). DOI: `10.1038/s42256-025-01124-5`.
16. Angelopoulos AN, Bates S, Fisch A, Lei L, Schuster T. *Conformal Risk Control.* ICLR (2024).
17. Angelopoulos AN, Bates S, Candès EJ, Jordan MI, Lei L. *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control.* arXiv:2110.01052 (2022).
18. Jang S, Park S, Woo S, Lee A. *Compute-Adaptive Risk Control: A Finite-Sample Calibration Layer for Early-Exit and Cascade Inference.* IEEE Access (2026). DOI: `10.1109/ACCESS.2026.3735066`.
19. Hao H, Elhendawy N, Wang Y, Cheng L. *ConfDock: Atom-specific Uncertainty Quantification for Molecular Docking via Conformal Prediction.* bioRxiv (2026). DOI: `10.64898/2026.06.29.735353`.
20. Chen P, Ke Y, Lu Y, Du Y, Li J, Yan H, Zhao H, Zhou Y. *DLIGAND2: an improved knowledge-based energy function for protein–ligand interactions using the distance-scaled, finite, ideal-gas reference state.* J. Cheminform. **11**:52 (2019). DOI: `10.1186/s13321-019-0373-4`.
21. Yang C, Zhang Y. *Delta Machine Learning to Improve Scoring-Ranking-Screening Performances of Protein–Ligand Scoring Functions.* J. Chem. Inf. Model. **62**(11), 2696–2712 (2022). DOI: `10.1021/acs.jcim.2c00485`.
22. Pya N, Wood SN. *Shape constrained additive models.* Stat. Comput. **25**, 543–559 (2015). DOI: `10.1007/s11222-013-9448-7`.
23. You S, Ding D, Canini K, Pfeifer J, Gupta M. *Deep Lattice Networks and Partial Monotonic Functions.* NeurIPS (2017).
24. March A, Willcox K. *Provably Convergent Multifidelity Optimization Algorithm Not Requiring High-Fidelity Derivatives.* AIAA J. **50**(5), 1079–1089 (2012). DOI: `10.2514/1.J051125`.
25. Peherstorfer B, Willcox K, Gunzburger M. *Survey of Multifidelity Methods in Uncertainty Propagation, Inference, and Optimization.* SIAM Rev. **60**(3), 550–591 (2018). DOI: `10.1137/16M1082469`.
26. Halgren TA. *Merck molecular force field. I. Basis, form, scope, parameterization, and performance of MMFF94.* J. Comput. Chem. **17**(5–6), 490–519 (1996).
27. Kadukova M, Machado KS, Chacón P, Grudinin S. *KORP-PL: a coarse-grained knowledge-based potential for protein–ligand interactions.* Bioinformatics **37**(7), 943–950 (2021). DOI: `10.1093/bioinformatics/btaa748`.
28. Eastman P et al. *OpenMM 8: Molecular Dynamics Simulation with Machine Learning Potentials.* J. Phys. Chem. B **128**(1), 109–116 (2024). DOI: `10.1021/acs.jpcb.3c06662`.
29. Boothroyd S et al. *Development and Benchmarking of Open Force Field 2.0.0: The Sage Small Molecule Force Field.* J. Chem. Theory Comput. **19**(11), 3251–3275 (2023). DOI: `10.1021/acs.jctc.3c00039`.
30. Hyvärinen A. *Estimation of Non-Normalized Statistical Models by Score Matching.* J. Mach. Learn. Res. **6**, 695–709 (2005); Vincent P. Neural Comput. **23**(7), 1661–1674 (2011); Czarnecki WM et al. NeurIPS (2017).
31. McNutt AT, Francoeur P, Aggarwal R, Masuda T, Meli R, Ragoza M, Sunseri J, Koes DR. *GNINA 1.0: molecular docking with deep learning.* J. Cheminform. **13**:43 (2021). DOI: `10.1186/s13321-021-00522-2`.
32. Shen C, Zhang X, Deng Y, Gao J, Wang D, Xu L, Pan P, Hou T, Kang Y. *Boosting Protein–Ligand Binding Pose Prediction and Virtual Screening Based on Residue–Atom Distance Likelihood Potential and Graph Transformer.* J. Med. Chem. **65**(15), 10691–10706 (2022). DOI: `10.1021/acs.jmedchem.2c00991`.
33. Berman HM et al. *The Protein Data Bank.* Nucleic Acids Res. **28**(1), 235–242 (2000). DOI: `10.1093/nar/28.1.235`.
34. Zdrazil B et al. *The ChEMBL Database in 2023: a drug discovery platform spanning multiple bioactivity data types and time periods.* Nucleic Acids Res. **52**(D1), D1180–D1192 (2024). DOI: `10.1093/nar/gkad1004`.
