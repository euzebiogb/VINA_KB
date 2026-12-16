# Vina-KB: A Portable Physics-Informed Extension of AutoDock Vina with Soft-Core Post-Optimization and Conformal Failure Abstention — Open Benchmarks and Call for Community Forks

**Euzébio Guimarães Barbosa**<sup>1,*</sup> ([ORCID: 0000-0002-7685-9618](https://orcid.org/0000-0002-7685-9618) | [Lattes CV: 3197108792266393](http://lattes.cnpq.br/3197108792266393))

<sup>1</sup> *Laboratório de Química Farmacêutica Computacional (LABQFC), Departamento de Farmácia (FAR), Universidade Federal do Rio Grande do Norte (UFRN), Natal, RN, Brazil*  
<sup>*</sup> *Corresponding Author:* [euzebio.guimaraes@ufrn.br](mailto:euzebio.guimaraes@ufrn.br) | *Repository & Pre-trained Models:* https://github.com/euzebiogb/VINA_KB (Apache-2.0)

> **Community Preprint & Open-Benchmark Invitation:** This preprint introduces **Vina-KB**, an open-source, Apache-2.0 derivative of AutoDock Vina 1.1.2 built explicitly to be **tested, benchmarked, and forked by the computational chemistry community** (`git clone https://github.com/euzebiogb/VINA_KB`). To remove hardware barriers, the default C++ build compiles **100% CPU-only** with zero GPU vendor lock-in, while offering opt-in AMD ROCm HIP acceleration (`USE_ROCM=1`). Section 6 details high-impact fork entry points—specifically plugging neural or graph rescorers (`GNINA 3D-CNN`, `RTMScore`) onto abstention-flagged intractable complexes, porting CUDA/Metal grid kernels, and triggering conformal `--flex` sidechains—to capture the `+17.2 pp` (`PoseBusters`) and `+35.0 pp` (`Apo/Holo`) Top-20 pool headroom identified in this study.

---

## Abstract

Classical empirical molecular docking remains the workhorse of structure-based virtual screening, yet suffers from three coupled bottlenecks: isotropic grid potentials that omit directional interaction physics, post-docking steric clashes or strained geometries failing modern PoseBusters validity checks, and an absence of calibrated uncertainty abstention to isolate intractable ("all-fail") complexes. We present **Vina-KB**, a C++14 and Python extension of AutoDock Vina 1.1.2 integrating: (i) enhanced multimodal search (MAP-Elites behavioral niches, Stein Variational Gradient Descent particle repulsion, correlated CMA crankshaft moves, B-factor Wasserstein distributionally robust optimization, and 7-state Anisotropic Network Model LogSumExp grids); (ii) 3D directional hydrogen-bonding, weak polarized C–H···O/N contacts, $\pi$-stacking, $\sigma$-hole halogens, salt bridges, buried polar balance, Sinkhorn Optimal Transport pocket matching, and ANM Linear Response Theory induced-fit rescoring (`V2.1 HF`); (iii) a fast (`~264 ms`), zero-leakage two-stage soft-core repulsion $\rightarrow$ tethered MMFF94s post-optimization layer (`V8a`); (iv) native C++ `Vinardo` and `--soft_repulsion` support (`V8b`); and (v) a conformal risk-control failure abstainer (`V7-Online`) calibrated over 82 pocket, ligand, and Stage-1 funnel descriptors. Under strict zero-leakage temporal and sequence-disjoint curation (`Train-Pre2020`, $N=158$; calibration `Bank 4`, $N=50$), blind evaluation on `PoseBusters` ($N=227$; 94.3% novel UniProts) lifts physically valid hit recovery (`PB-Valid & <= 2.0 Å`) from **64.3%** (vanilla Vina 1.1.2) and **68.7%** (`V4-S1`) to **76.7%** (`V8a`, $+12.4\text{ pp}$ over vanilla Vina; `+18/-0` paired improvements over `V4-S1`, McNemar $p = 7.63 \times 10^{-6}$) and increases total `PB-Valid` from **84.6% to 98.7%** ($p = 4.66 \times 10^{-10}$) at a median runtime of `7.0 s` versus `8.3 s` for vanilla Vina. On unseen low-homology ChEMBL virtual screening (`6` targets $<35\%$ sequence identity, $N=1{,}140$ ligands), `V4-S1` boosts `EF 1%` by **+60.0%** (`4.22` vs. `2.64`) and `BEDROC(alpha=80.5)` by **+33.5%** (`0.4545` vs. `0.3404`). Furthermore, `V7-Online` separates all-fail complexes with **AUROC = 0.871** on blind `PoseBusters` (reaching **95.7%** selective Top-1 accuracy at $51.1\%$ coverage) and **AUROC = 0.860** on `Bank 1` ($N=30$). We also report negative results transparently: intra-Vina solver routing ties `V4-S1`, coarse backbone-only rescoring and local OpenMM sidechain relaxation (`40/40` parameterized) do not improve Top-1 accuracy, and Apo pockets with $<2.0\text{ \AA}$ clashes (`Bank 2-40`, $N=40$) remain hard (`17.5%` Top-1), even though the multi-engine Top-20 pool (`V4-S1 + Vinardo + Vinardo-Soft`) already contains $\le 2.0\text{ \AA}$ poses in **94.7%** (`PoseBusters`) and **52.5%** (`Bank 2-40`) of complexes. Development and statistical auditing were conducted under human scientific leadership assisted by the generative AI coding system **Orchestrator Gemini 4 Neon** (Google Antigravity), documented in full accordance with `Portaria CAPES nº 494/2026` and `Portaria CNPq nº 2.664/2026`. Code, weights, and `vina_kb_screen.py` are openly hosted at **https://github.com/euzebiogb/VINA_KB**.

---

## 1. Introduction

Structure-based virtual screening and protein–ligand pose prediction rely extensively on fast empirical docking engines such as AutoDock Vina [1] and its reparameterized successor Vinardo [2]. Because empirical scoring grids can evaluate millions of candidate ligand orientations per hour on modest hardware, they remain foundational in early-stage hit discovery, scaffold hopping, and mechanism-of-action hypotheses across academic medicinal chemistry laboratories and industrial pipelines alike. Nevertheless, classical grid-based docking exhibits well-characterized physical, algorithmic, and epistemic limitations that have persisted for more than a decade.

First, standard Vina constructs precomputed 3D lookup tables exclusively from pairwise, spherically symmetric Gaussian steric attraction, quadratic repulsion, isotropic hydrophobic rewards, and non-directional hydrogen-bond distance envelopes. While computationally convenient, isotropic grids systematically omit the three-dimensional angular physics that govern real biomolecular recognition: donor–acceptor vector alignment in canonical hydrogen bonds, polarized weak $\text{C–H}\cdots\text{O/N}$ interactions that stabilize kinase hinge and aliphatic cores [3, 4], parallel-displaced versus T-shaped $\pi$-$\pi$ ring stacking geometry, anisotropic $\sigma$-hole halogen bonding along $\text{C–X}\cdots\text{O/N}$ axes, electrostatic salt-bridge complementarity, and global pocket-volume versus ligand-shape correspondence. As a direct consequence, true near-native poses are frequently sampled among suboptimal modes while an orientationally plausible decoy claims the Top-1 rank.

Second, classical rigid-receptor docking exhibits brittle coupling between global conformational sampling and local physical validity. Standard iterated local search launches independent Monte Carlo trajectories that frequently collapse onto identical energy basins in deep cavities while under-exploring alternative sub-pockets in rugged or solvent-exposed sites. At the same time, because discrete grid spacing and stiff pairwise repulsion walls do not enforce bonded valence force-field terms against explicit pocket neighbors, both classical and deep-learning docking pipelines frequently output poses carrying subtle ring puckering strain, bond-length distortions, or sub-van der Waals protein–ligand steric overlaps. As demonstrated systematically by the **PoseBusters** validation suite [5], measuring raw heavy-atom RMSD alone conceals a substantial fraction of physically invalid predictions (`~15%–40%` depending on method), undermining downstream medicinal chemistry optimization and free-energy perturbation (FEP) setups.

Third, predictive evaluation and user deployment in computational docking suffer from two widespread methodological blind spots: dataset leakage and silent failure. Empirical hygiene audits [13–15] have shown that random splits of legacy PDBbind benchmarks allow machine-learning and parameterized scoring functions to memorize homologous receptor families or recurring ligand scaffolds rather than learn transferable interaction physics. Simultaneously, even after leak-proof validation, virtually all mainstream docking binaries return a deterministic score for every molecule without any calibrated warning when the pocket–ligand pair lies outside the engine's solvable domain—leaving practitioners unable to distinguish trustworthy Top-1 predictions from intractable (all-fail) complexes.

To address these coupled bottlenecks without abandoning the speed and interpretability of empirical physics, we drew directly upon mathematical and algorithmic tools outside classical docking: quality-diversity archives (**MAP-Elites**) [6], particle-repulsive Bayesian transport (**Stein Variational Gradient Descent, SVGD**) [7], and correlated evolutionary crankshaft moves (**CMA-ES**) [8] to diversify multimodal exploration; **Wasserstein distributionally robust optimization (DRO)** [9] over crystallographic B-factors and **Anisotropic Network Model Linear Response Theory (ANM-LRT)** [10] to model receptor positional ambiguity and induced-fit compliance analytically; entropically regularized **Sinkhorn Optimal Transport** [11, 12] to score global pocket-to-ligand pharmacophore correspondence; derivative-free **multifidelity radial basis function (MF-RBF)** trust-region refinement [24, 25]; a two-stage **bounded soft-core repulsion $\rightarrow$ MMFF94s** geometry relaxation filter [26] to repair PoseBusters violations without target leakage; and finite-sample **Conformal Risk Control (CRC)** [16–19] to certify solvable predictions and abstain on unsolvable complexes. We synthesize these modules in **Vina-KB**, compiling cleanly on pure CPU by default (with opt-in AMD ROCm HIP acceleration), audit every module end-to-end along an incremental engineering ladder (`V0` $\rightarrow$ `V8c`) under strict pre/post-2020 zero-leakage benchmarks, report negative as well as positive outcomes transparently, and release the complete codebase at **https://github.com/euzebiogb/VINA_KB** to invite community validation and forks.

---

## 2. Methodology (`V0` $\rightarrow$ `V8c`) and AI-Assisted Engineering Traceability

All methodological hypotheses, scoring architectures, zero-leakage benchmark criteria, negative-result diagnostics, and scientific interpretations in this study were formulated, directed, and independently validated by the human author (**Euzébio Guimarães Barbosa**, UFRN/LABQFC). In full transparency with **Portaria CAPES nº 494/2026** [35] and **Portaria CNPq nº 2.664/2026** [36], generative AI assistance during software engineering, numerical kernel prototyping, automated benchmarking, statistical analysis, and manuscript preparation was performed using **Orchestrator Gemini 4 Neon** (operated within the Google Antigravity environment). To preserve complete methodological reproducibility, every subsection below specifies the exact mathematical formulation implemented in code alongside the explicit technical tasks executed with **Orchestrator Gemini 4 Neon** and verified by the author (summarized in Table 1).

### 2.1 Search Space Diversity, Wasserstein DRO, and Boltzmann LSE Grids (`V3–V6`)
Standard Vina executes independent Monte Carlo + BFGS local searches that repeatedly revisit deep local attractors while treating receptor atomic coordinates as infinitely stiff spikes. Vina-KB (`vina_src/src/lib/parallel_mc.cpp`, `monte_carlo.cpp`, `cache.cpp`, `gpu_grid.hip`) replaces or augments these steps with four native C++14/HIP mechanisms:

1. **Behavioral Niche Archive (MAP-Elites) [6] & Correlated Crankshaft Moves (CMA) [8]:** Conformational minima are binned onto low-dimensional behavioral descriptors (ligand centroid bins and molecular span descriptors) so multiple spatially distinct pocket basins persist rather than collapsing into a single global energy stack, while multi-torsion crankshaft perturbations explore coupled ring/linker motions.
2. **SVGD Inter-Chain Repulsion [7]:** Across $M$ parallel Monte Carlo trajectories, translational centers $\mathbf{x}_i \in \mathbb{R}^3$ incorporate repulsive RBF gradients $k(\mathbf{x}_j, \mathbf{x}_i) = \exp(-\|\mathbf{x}_j - \mathbf{x}_i\|^2 / h)$ to deter worker collapse onto previously sampled modes:
$$\mathbf{x}_i^{(t+1)} = \mathbf{x}_i^{(t)} + \eta\,\frac{1}{M}\sum_{j=1}^{M}\left[k(\mathbf{x}_j^{(t)}, \mathbf{x}_i^{(t)})\nabla_{\mathbf{x}_j}\log p(\mathbf{x}_j^{(t)}) + \nabla_{\mathbf{x}_j}k(\mathbf{x}_j^{(t)}, \mathbf{x}_i^{(t)})\right] \qquad (1)$$
3. **B-Factor Wasserstein DRO Quadrature & Sidechain Soft-Cap (`--dro_bfactor`, `--soft_cap`):** In `cache.cpp`, each receptor atom $k$ with crystallographic temperature factor $B_k$ is mapped to an empirical thermal displacement radius $\rho_k$ bounded at $0.75\text{ \AA}$, and its grid contribution $e(r_k)$ against probe distance $r_k$ is smoothed over a symmetric 3-point discrete Wasserstein quadrature [9] with optional hyperbolic sidechain repulsion capping (`soft_cap` $C_{\text{sc}} = 25.0\text{ kcal/mol}$):
$$\rho_k = \min\!\left(0.75,\; \lambda_{\text{DRO}}\sqrt{\frac{\max(0,\, B_k - 20.0)}{8\pi^2}}\right), \qquad g_{\text{sc}}(e) = \begin{cases} C_{\text{sc}}\tanh(e / C_{\text{sc}}), & e > 0 \\ e, & e \le 0 \end{cases} \qquad (2a)$$
$$\tilde{e}(r_k; \rho_k) = 0.25\,g_{\text{sc}}\!\big(e(\max(0, r_k - \rho_k))\big) + 0.50\,g_{\text{sc}}\big(e(r_k)\big) + 0.25\,g_{\text{sc}}\!\big(e(r_k + \rho_k)\big) \qquad (2b)$$
when $\rho_k > 0.02\text{ \AA}$. This blurs brittle repulsive spikes around mobile high-$B$ sidechains while preserving crisp core packing.
4. **7-State ANM Boltzmann LogSumExp Grids (`--lse_ensemble`):** Using the top 3 low-frequency pocket ANM eigenvectors (`build_anm_ensemble_states`), six deformed receptor conformations ($s=1,\dots,6$, $w_s = 0.10$) accompany the crystal structure ($s=0$, $w_0 = 0.40$). Voxel free energies $E_{\text{LSE}}(\mathbf{r})$ combine states via inverse temperature $\beta = 2.5\;\text{kcal}^{-1}\text{mol}$:
$$E_{\text{LSE}}(\mathbf{r}) = E_{\min}(\mathbf{r}) - \frac{1}{\beta}\ln\!\left(\sum_{s=0}^{6} w_s \exp\!\big[-\beta\big(E_s(\mathbf{r}) - E_{\min}(\mathbf{r})\big)\big]\right), \qquad E_{\min}(\mathbf{r}) = \min_{0 \le s \le 6} E_s(\mathbf{r}) \qquad (3)$$

- **Role of `Orchestrator Gemini 4 Neon` in Stage 2.1:** Assisted in implementing MAP-Elites grid-binning data structures, SVGD force updates, the 3-point B-factor DRO quadrature inside `cache.cpp`, the C++ ANM eigen-deformation generator, and the AMD ROCm HIP kernels (`gpu_grid.hip`) alongside the portable CPU-only link stub (`gpu_grid_stub.cpp`, `USE_ROCM=0` default). The author reviewed all physics constraints, validated strict bit-identical regression (`--scoring vina` without KB flags), and independently inspected GPU-vs-CPU parity checks (`max diff <= 6.40e-4 kcal/mol`).

### 2.2 Native C++ High-Fidelity Rescoring (`V2.1 HF`) and Multifidelity Refinement (`V4–V6`)
Post-search modes are rescored in C++ (`vina_src/src/lib/hf_scorer.cpp`) via a 9-term physics-informed linear composite whose weights (`weights/v21_weights.txt`) were learned solely on `Train-Pre2020` ($N=158$) under sign-constrained monotonic regularization [20–23]:
$$E_{\text{HF}}(\mathbf{x}) = E_{\text{Vina}}(\mathbf{x}) + w_{\text{hb}}E_{\text{hb\_dir}} + w_{\text{whb}}E_{\text{weak\_hb}} + w_\pi E_\pi + w_{\text{hal}}E_{\text{hal}} + w_{\text{sb}}E_{\text{sb}} + w_{\text{bp}}E_{\text{buried}} + w_{\text{ot}}E_{\text{Sinkhorn}} + w_{\text{lrt}}E_{\text{ANM-LRT}} \qquad (4)$$
with frozen weights $w_{\text{hb}}=0.0818$, $w_{\text{whb}}=0.0385$, $w_\pi=0.0732$, $w_{\text{cation-}\pi}=0.0$, $w_{\text{hal}}=0.0052$, $w_{\text{sb}}=0.0385$, $w_{\text{bp}}=0.0397$, $w_{\text{ot}}=0.3099$, and $w_{\text{lrt}}=0.1098$:

- **3D Directional H-Bonds, Weak $\text{C–H}\cdots\text{O/N}$ Polarization, and Salt Bridges [3, 4]:** For donor/acceptor heavy-atom pairs $(i,j)$ within $1.5 < d_{ij} \le 3.9\text{ \AA}$, $\mathrm{clip}_{[0,1]}(z)=\min(1,\max(0,z))$, and heavy-atom parent vector cosines $\cos\theta_i, \cos\theta_j$:
$$E_{\text{hb\_dir}} = -\sum_{(i,j)\in\mathcal{H}}\exp\!\left(-\frac{(d_{ij}-2.85)^2}{0.55^2}\right)\mathrm{clip}_{[0,1]}\!\left(\frac{3.9-d_{ij}}{0.5}\right)\mathrm{clip}_{[0,1]}\!\left(\frac{\cos\theta_i+0.15}{0.85}\right)\mathrm{clip}_{[0,1]}\!\left(\frac{\cos\theta_j+0.15}{0.85}\right) \qquad (5a)$$
$$E_{\text{weak\_hb}} = -3.0\,\tanh\!\left(\frac{1}{3.0}\sum_{(i,j)\in\mathcal{W}}\exp\!\left(-\frac{(d_{ij}-3.2)^2}{0.4^2}\right)\mathrm{clip}_{[0,1]}\!\left(\frac{\cos\theta_i-0.25}{0.75}\right)\mathrm{clip}_{[0,1]}\!\left(\frac{\cos\theta_j-0.25}{0.75}\right)\right) \qquad (5b)$$
$$E_{\text{sb}} = \sum_{d_{ij}\le 4.5,\, |q_i|>0.1,\, |q_j|>0.1} q_i q_j \exp\!\left(-\frac{(\max(d_{ij},2.5)-2.9)^2}{0.8^2}\right) \qquad (5c)$$
while $E_\pi$ rewards aromatic plane coplanarity and edge-to-face angles, $E_{\text{hal}}$ scores $\sigma$-hole linearity along $\text{C–X}\cdots\text{A}$ ($X\in\{\text{Cl, Br, I}\}$), and $E_{\text{buried}}$ penalizes unsatisfied buried polar ligand atoms.
- **Sinkhorn Entropic Optimal Transport ($E_{\text{Sinkhorn}}$) [11, 12]:** Evaluates soft global pharmacophore matching over 15 stabilized log-domain Sinkhorn iterations ($\varepsilon = 1.6$) between ligand heavy atoms $\mathbf{a}$ and pocket anchor densities $\mathbf{b}$:
$$E_{\text{Sinkhorn}} = \langle \mathbf{P}^*,\mathbf{C}\rangle, \qquad \mathbf{P}^* = \arg\min_{\mathbf{P}\in U(\mathbf{a},\mathbf{b})}\big[\langle\mathbf{P},\mathbf{C}\rangle - \varepsilon H(\mathbf{P})\big] \qquad (6)$$
- **ANM Linear Response Theory ($E_{\text{ANM-LRT}}$) [10]:** Builds the elastic network pseudoinverse $\mathbf{H}^+$ over the closest $N_{C_\alpha} \le 55$ pocket $C_\alpha$ atoms ($10.0\text{ \AA}$ cutoff), projects capped repulsive protein forces $\mathbf{f}_{C_\alpha}$ into bounded backbone shifts ($\|\Delta\mathbf{r}_c\| \le 1.2\text{ \AA}$) and local sidechain compliance ($\|\Delta\mathbf{r}_i^{\text{sc}}\| \le 0.65\text{ \AA}$), and accepts relaxation only if $E_{\text{Vina}}(\mathbf{r}+\Delta\mathbf{r}) + E_{\text{strain}} < E_{\text{Vina}}(\mathbf{r})$:
$$\Delta\mathbf{r}_{C_\alpha} = 0.08\,\mathbf{H}^+\,\mathbf{f}_{C_\alpha}, \qquad E_{\text{strain}} = \frac{1}{2}k_{C_\alpha}\sum_{c=1}^{N_{C_\alpha}}\|\Delta\mathbf{r}_c\|^2 + \frac{1}{2}k_{\text{sc}}\sum_{i\in\text{sc}}\|\Delta\mathbf{r}_i^{\text{sc}}\|^2 \qquad (7)$$

- **Multifidelity RBF Surrogate (`V4b`, `V6a`) [24, 25]:** Trust-region derivative-free refinement optimizing $E_{\text{HF}}$ over rigid-body 6-DOF (`V4b`) or `6+K` top active torsion DOFs (`V6a`).
- **Role of `Orchestrator Gemini 4 Neon` in Stage 2.2:** Assisted in porting prototype Python `hf_scorer` physics into native C++14 (`hf_scorer.cpp`), wiring log-domain Sinkhorn updates, implementing Jacobi/dense ANM covariance projection and C++ analytical torsion gradients, and writing the MF-RBF trust-region harness. The author defined the interaction terms, enforced pre-2020 weight freezing, and verified analytical-vs-finite-difference gradient parity (`5.97e-5` relative error, `0.00000 Å` bond drift).

### 2.3 Two-Stage Soft-Core Repulsion $\rightarrow$ Tethered MMFF94s Post-Optimization (`V8a`)
Because grid-docked heavy-atom poses often exhibit residual close receptor contacts or slight covalent/ring distortions, we implemented `vina_kb_v8/post_opt_softcore.py` using **exclusively docked heavy-atom coordinates** $\mathbf{X}_0 \in \mathbb{R}^{n_{\text{heavy}} \times 3}$ (zero crystal coordinates): after RDKit topological sanitization and `Chem.AddHs(..., addCoords=True)`, optimization triggers only when `pb_valid` fails or $\min_{r,l} d_{rl}/(R_r+R_l) < 0.74$, executing two analytical `L-BFGS-B` stages over intramolecular `MMFF94s` [26] + receptor repulsion + harmonic heavy-atom tethering:

- **Stage 1A (Bounded Soft-Core Repulsion, $\eta_A = 0.78$, $k_A = 0.5\,k_{\text{tether}}$):** Smoothly pushes interpenetrating ligand atoms out of receptor steric walls without $1/r^{12}$ gradient singularities:
$$\phi_{\text{soft}}(d_{rl}; R_{rl}) = w_{\text{rep}}\frac{u_{rl}^2}{1+1.5\,u_{rl}^2}, \quad u_{rl} = \max(0,\, \eta_A R_{rl} - d_{rl}), \quad \nabla_{\mathbf{x}_l}\phi_{\text{soft}} = -w_{\text{rep}}\frac{2\,u_{rl}}{(1+1.5\,u_{rl}^2)^2}\frac{\mathbf{x}_l - \mathbf{x}_r}{d_{rl}} \qquad (8a)$$
- **Stage 1B (Hard Physical Wall + Tethered MMFF94s, $\eta_B = 0.76$, $k_{\text{tether}}=10.0$, $w_{\text{rep}}=50.0$):** Hyperparameters fixed solely on `Bank 4` ($N=50$):
$$E_{\text{total}}(\mathbf{X}) = E_{\text{MMFF94s}}(\mathbf{X}) + k_{\text{tether}}\sum_{l=1}^{n_{\text{heavy}}}\|\mathbf{x}_l - \mathbf{x}_{l,0}\|^2 + 1.5\,w_{\text{rep}}\sum_{r,l}\max\!\big(0,\, \eta_B R_{rl} - d_{rl}\big)^2 \qquad (8b)$$
A non-degradation safety guard accepts refined coordinates only if all PoseBusters invariants remain satisfied or strictly improve.

- **Role of `Orchestrator Gemini 4 Neon` in Stage 2.3:** Authored the vectorized NumPy/SciPy `L-BFGS-B` objective + analytical soft-core gradient engine integrated with RDKit `MMFFGetMoleculeForceField` and automated the `Bank 4` grid search over `(k_tether, w_rep, mode)`. The author enforced zero-crystal-coordinate isolation and PoseBusters safety acceptance guards.

### 2.4 Conformal Risk Control Failure Abstention (`V7`)
In `vina_kb_v7/`, we replace uncalibrated heuristic confidence with distribution-free **Conformal Risk Control (CRC)** [16–19]:
- **`V7-Pre` (64 static descriptors, $<50\text{ ms}$):** 26-ray pocket burial/openness ratios (`pkt_burial_ratio`, `pkt_heavy_density_10A`), local ANM stiffness eigenvalues ($\lambda_1, \lambda_3/\lambda_1$), normalized pocket B-factors, residue chemistry fractions, 2D RDKit ligand descriptors, and receptor–ligand compatibility ratios.
- **`V7-Online` (82 descriptors):** Augments `V7-Pre` with 18 observable Stage-1 (`V4-S1`) landscape funnel features (`s1_score_gap_1_2`, `s1_score_gap_1_3`, `s1_score_spread_top5`, pose cluster RMSD diversity, HF sub-energies, and steric clash ratios).

On `Train-Pre2020` ($N=158$), 5-fold `StratifiedGroupKFold` grouped by `uniprot_id` selected `HistGB_d2` (`V7-Pre`) and `ShallowRF` (`V7-Online`) to output calibrated probability $\hat{p}_{\text{solv}}(x) = P(\exists m:\text{Top-1}_m \le 2.0\text{ \AA} \mid x)$. On frozen `Bank 4` ($n=50$), CRC selects threshold $\hat{\tau}(\alpha)$ bounding accepted false-confidence all-fail risk $L(\tau)$ below level $\alpha \in \{0.15, 0.20, 0.25\}$:
$$\hat{\tau}(\alpha) = \inf\!\left\{\tau \in [0, 1] : \frac{n}{n+1}\hat{R}_n(\tau) + \frac{1}{n+1} \le \alpha\right\} \quad \Longrightarrow \quad \mathbb{E}\big[L(\hat{\tau}(\alpha))\big] \le \alpha \qquad (9)$$
Complexes with $\hat{p}_{\text{solv}}(x) < \hat{\tau}(\alpha)$ are explicitly flagged as intractable-case abstentions (`WARNING_CASO_OMISSO` in the CLI output).

- **Role of `Orchestrator Gemini 4 Neon` in Stage 2.4:** Implemented the 82-feature extractor (`extract_v7_features.py`), the `UniProt`-grouped cross-validation pipeline preventing homology leakage across folds, the Bank-4 CRC threshold calibration routine (`meta_router.py`), and risk–coverage diagnostics. The author framed the intractable-case abstention hypothesis and verified strict train/calibration separation.

### 2.5 Orthogonal Native C++ `Vinardo` (`V8b`) and Backbone / OpenMM Rescue (`V8c`)
To probe whether orthogonal physics rescues abstention-flagged intractable complexes:
1. **`V8b` Native C++ `Vinardo` & `--soft_repulsion` (`everything.cpp`, `atom_constants.h`, `main.cpp`):** Implemented `Vinardo` [2] radii (`C=2.0`, `N=1.7`, `O=1.6`) and weighted terms normalized by conformational torsions $N_{\text{rot}}$ directly in C++:
$$E_{\text{Vinardo}}(\mathbf{x}) = \frac{1}{1 + 1.923\,N_{\text{rot}}}\sum_{i<j}\Big[-0.045\,e^{-(d_{ij}/0.8)^2} + 0.800\,\max(0, -d_{ij})^2 - 0.035\,f_{\text{hyd}}(d_{ij}) - 0.600\,f_{\text{hb}}(d_{ij})\Big] \qquad (10)$$
plus a `--soft_repulsion` grid mode and multi-engine Top-20 candidate pools (`V4-S1 + Vinardo + Vinardo-Soft`).
2. **`V8c` Coarse `KORP-BB` Potential & OpenMM 8.6 Flex-Pocket Rescue:** Trained a pre-2020 backbone (`N, CA, C`) $5 \times 5 \times 8 \times 3$ 3D log-odds tensor ($44{,}828$ native vs. $524{,}634$ decoy contacts) inspired by `KORP-PL` [27], and built a 2-stage soft-core $\rightarrow$ full **OpenMM 8.6** (`amber/ff14SB` + **OpenFF 2.1.0 Sage** [28, 29]) pocket sidechain relaxer ($5.5\text{ \AA}$ mobile shell around docked ligand; distant protein atoms immobilized via `mass=0`, backbone harmonically tethered).

- **Role of `Orchestrator Gemini 4 Neon` in Stage 2.5:** Coded native C++ `vinardo_mode` terms in `everything.cpp` / `atom_constants.h`, built the pre-2020 `KORP-BB` statistical counter, scripted the OpenMM + OpenFF 2.1.0 parameterization with custom soft-core repulsion `CustomNonbondedForce` (`40/40` PoseBusters and `22/22` Bank 2-40 clean parameterizations), and implemented the multi-engine Top-20 pool extractor.

**Table 1.** Complete traceability of **Orchestrator Gemini 4 Neon** (Google Antigravity) usage across Vina-KB methodological stages under human verification.

| Stage | Target Modules / Files | Tasks Assisted by `Orchestrator Gemini 4 Neon` | Human Scientific Control & Verification |
|---|---|---|---|
| **S1. C++/HIP Search & Grids** | `cache.cpp`, `parallel_mc.cpp`, `monte_carlo.cpp`, `gpu_grid.hip`, `gpu_grid_stub.cpp` | MAP-Elites bins, SVGD gradients (Eq. 1), B-factor DRO quadrature (Eq. 2), 7-state LSE grids (Eq. 3), ROCm HIP kernel & CPU stub | Hypothesis formulation, baseline parity (`32MA` `-8.4 kcal/mol`, `0.000 Å`), GPU parity check (`<=6.40e-4 kcal/mol`) |
| **S2. `V2.1 HF` & MF-RBF** | `hf_scorer.cpp`, `precalculate.h`, MF-RBF scripts | 3D H-bond/weak-HB/salt-bridge (Eq. 5), Sinkhorn OT (Eq. 6), ANM-LRT (Eq. 7), `(6+K)`-DOF analytical gradients & MF-RBF harness | Choice of physical terms, strict pre-2020 weight freezing (`weights/v21_weights.txt`), finite-difference check (`5.97e-5`) |
| **S3. Soft-Core Cleanup (`V8a`)** | `vina_kb_v8/post_opt_softcore.py` | Analytical two-stage soft-core + MMFF94s L-BFGS-B solver (Eq. 8) and `Bank 4` parameter sweep | Enforced zero crystal leakage, approved triggered `Bank 4` config `(10.0, 50.0)`, audited McNemar wins |
| **S4. Conformal Abstainer (`V7`)** | `vina_kb_v7/extract_v7_features.py`, `meta_router.py` | Extraction of 82 pocket/ANM/ligand/Stage-1 descriptors, UniProt-grouped CV, Bank-4 CRC thresholding (Eq. 9) | Conceived intractable-case abstention, verified zero label/fold leakage, interpreted `AUROC = 0.871` |
| **S5. Orthogonal Rescue (`V8b–c`)** | `everything.cpp`, `atom_constants.h`, `vina_kb_v8/*` | Native C++ `Vinardo` (Eq. 10), `KORP-BB` log-odds trainer, OpenMM 8.6 + OpenFF 2.1.0 flex-pocket pipeline, Top-20 pool oracle | Directed orthogonal engine tests, transparently approved negative results (`w_bb=0`, OpenMM flat Top-1) & oracle analysis |
| **S6. Audits, CLI & Manuscript** | `zero_leakage_audit_v6.json`, `vina_kb_screen.py`, `manuscript/*` | Leakage check scripts, McNemar/Wilcoxon/bootstrap stats, PyMOL 3D renders, CLI packaging, LaTeX/ReportLab manuscript drafting | Audited every script, number, figure, license notice, CAPES/CNPq disclosure, and final scientific claims |

---

## 3. Zero-Leakage Benchmark Cohorts and Statistical Protocol

Following modern leakage audits [13–15], every evaluation set was programmatically checked (`zero_leakage_audit_v6.json`) against `Train-Pre2020` ($N=158$, RCSB release dates $\le \text{2019-12-04}$) via PDB ID, canonical UniProt accession, and `(UniProt, InChIKey)` identity prior to blind execution (Table 2). Symmetry-corrected heavy-atom RMSD was evaluated in-memory via RDKit graph automorphisms; physical validity (`PoseBusters` criteria: `sanitized_ok`, covalent bonds $0.95\text{–}2.30\text{ \AA}$, internal non-bonded clashes $\ge 0.70\,(R_i+R_j)$, aromatic ring planarity $\le 0.25\text{ \AA}$, receptor–ligand clash $\ge 0.70\,(R_r+R_l)$) used identical parameters across every engine; binary outcomes were compared via two-sided exact McNemar tests; continuous RMSD shifts via two-sided Wilcoxon signed-rank tests; and 95% confidence intervals via $10{,}000$-resample bootstrap (`2,000` for V7/V8 summaries).

**Role of `Orchestrator Gemini 4 Neon` in Stage 3:** Scripted automated RCSB/ChEMBL data retrieval, programmatic overlap verification (`zero_leakage_audit_v6.json`), RDKit automorphism RMSD & PoseBusters evaluators, exact McNemar/Wilcoxon/bootstrap pipelines, and Open-Source PyMOL rendering scripts under human audit.

**Table 2.** Zero-leakage audit across training, conformal calibration, and strictly blind post-2020 test cohorts.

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

### 4.1 Optional GPU Grid Acceleration and Numerical Parity
On an AMD Radeon RX 9070 XT (`gfx1201`, ROCm 6.4.0 via WSL2 `/dev/dxg`), `gpu_grid.hip` accelerated 7-state ANM LogSumExp + DRO + Soft-Cap grid population by **59.0×** cold-start on `32MA` (`17,236.8 ms` $\rightarrow$ `292.2 ms`, max diff $6.40\times 10^{-4}\text{ kcal/mol}$) and **283.7×** steady-state on `6WFN_vs_2OB0` (`25,596.7 ms` $\rightarrow$ `90.2 ms`, max diff $5.62\times 10^{-4}\text{ kcal/mol}$). Analytical `(6+K)`-DOF torsion gradients matched central finite differences within $5.97\times 10^{-5}$ relative error with $0.00000\text{ \AA}$ bond-length drift. On high-throughput batched Vina scoring across `19,000` conformations (`BCL2` `2W3L`, 190 ChEMBL ligands), the GPU kernel achieved **`1,333,398.4 poses/s`** (`14.25 ms` vs. `549.83 ms` C++ host, **38.59× speedup**, max parity diff $9.3\times 10^{-5}\text{ kcal/mol}$). Meanwhile, vanilla `--scoring vina` preserved bit-identical reproduction (`32MA = -8.4 kcal/mol`, `0.000 Å` RMSD), and the CPU-only default build compiles cleanly on standard workstations.

### 4.2 Holo Redocking & the `V8a` Soft-Core Physical Validity Leap (`PoseBusters N=227`, `Bank 1 N=30`)
Table 3 summarizes blind progression across `PoseBusters` ($N=227$, Figures 1 and 4). Advancing from vanilla Vina (`V0`) to `V4-S1` (`exhaustiveness=4`) increased `Top-1 <= 2.0 Å` from **73.6%** to **77.5%** (`77.6%` on 214 strictly novel UniProt targets), improved continuous RMSD (Wilcoxon $p = 0.0215$), and reduced median runtime by **22.6%** (`8,346 ms` $\rightarrow$ `6,460 ms`). On `Bank 1` ($N=30$), `V4b` reached **53.3%** Top-1 (`1.532 Å` median RMSD vs. `3.135 Å` `V0`), and all `V4/V6` variants lifted highly flexible ligands ($\ge 9$ torsions) from `30.0%` (`V0`) to **50.0%**.

Crucially, `V4-S1` still left 20 of 176 sub-$2.0\text{ \AA}$ PoseBusters hits failing physical validity checks (`PB-Valid = 84.6%`, `PB-Valid & <= 2.0 Å = 68.7%`). Applying **`V8a` soft-core repulsion $\rightarrow$ MMFF94s** (triggered on 39/227 borderline complexes; `264.2 ms` mean optimization time) elevated **`PB-Valid` from `84.6%` to `98.7%`** (`+32 / -0` paired rescues, McNemar $p = 4.66 \times 10^{-10}$) and **`PB-Valid & <= 2.0 Å` from `68.7%` to `76.7%`** (**+8.0 pp** over `V4-S1`, **+12.4 pp** over `V0`, `+18 / -0` paired improvements, McNemar $p = 7.63 \times 10^{-6}$), while also improving continuous RMSD (Wilcoxon $p = 0.0142$) with **zero** Top-1 regressions (`77.5%`). Structural rescues across rigid, medium, and Apo cross-docking pockets are shown in Figure 2 (`6YYO_Q1K`: `9.803 Å` $\rightarrow$ `0.420 Å`; `7OFF_VCB`: `6.442 Å` $\rightarrow$ `0.285 Å` restoring 4 H-bonds; `7P5T_5YG`: `10.717 Å` $\rightarrow$ `1.083 Å`; `7TAB_vs_2GRC`: `2.771 Å` $\rightarrow$ `0.768 Å`).

**Table 3.** Blind `PoseBusters` ($N=227$) progression across `V0`–`V8c` and multi-engine Top-20 pool oracle.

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

### 4.3 Low-Homology Virtual Screening (`Bank 3B`) and Affinity Trade-Off (`Bank 3A`)
Across 1,140 experimentally tested ChEMBL ligands spanning 6 unseen targets ($21.7\text{–}32.8\%$ sequence identity to `Train-Pre2020`; 30 actives $\le 500\text{ nM}$ and 160 inactives $\ge 10\,\mu\text{M}$ per target), **`V4-S1` (`exhaustiveness=4`)** improved early enrichment over vanilla Vina (`exhaustiveness=8`) while running **19.2% faster** (`7,566 ms` vs. `9,368 ms`, Table 4): **+60.0% EF 1%** (`4.22` vs. `2.64`), **+33.5% BEDROC($\alpha=80.5$)** (`0.4545` vs. `0.3404`), and **+16.6% BEDROC($\alpha=20$)** (`0.4348` vs. `0.3730`), led by `AURKA` (`0.279` $\rightarrow$ `0.476` BEDROC20), `GSK3B` (`0.163` $\rightarrow$ `0.318`), and `PDE4B` (`AUROC 0.898`). On macrocyclic `BCL2` ($21.74\%$ seqID), unmodified `V0` outperformed `V4-S1` (`AUROC 0.719` vs. `0.628`), highlighting target-class variance. On `Bank 3A` (`RCSB Kd/Ki` blind test $N=110$), `V4b` marginally raised Spearman $\rho$ (`0.3719` vs. `0.3704`) without improving linear $\text{p}K$ Pearson $r$ (`0.3573` vs. `0.3815`).

**Table 4.** Blind ChEMBL low-homology virtual screening (`Bank 3B`, $N=1{,}140$) performance comparison.

| Benchmark & Method | Mean AUROC | BEDROC ($\alpha=20$) | BEDROC ($\alpha=80.5$) | EF 1% | EF 5% | LogAUC | Med Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Bank 3B: V0_screen (`exh=8`)** | 0.7173 | 0.3730 | 0.3404 | 2.64 | 2.53 | 0.2974 | 9,368 |
| **Bank 3B: V4_S1_screen (`exh=4`)** | **0.7187** | **0.4348** | **0.4545** | **4.22** | **3.06** | **0.3200** | **7,566** |
| **Bank 3B: V6a_screen (`exh=4, (6+4)-DOF`)** | 0.7133 | 0.4081 | 0.3995 | 2.64 | 2.85 | 0.3065 | 9,525 |

### 4.4 Instance-Specific Routing vs. Conformal Failure Abstention (`V7`)
Evaluating `V7` (Figure 3) exposed a decisive asymmetry:
1. **Intra-Vina Solver Routing Did Not Beat `V4-S1`:** On `PoseBusters`, `66.1%` (`150/227`) of complexes pass on every Vina-KB variant and `14.5%` (`33/227`) fail on all five, leaving `19.4%` (`44/227`) borderline splits. Neither `V7-Pre` (`76.7%`) nor `V7-Online` (`77.5%`, `+4/-4` vs. `V4-S1`, McNemar $p=1.000$) closed the gap to the solver oracle (`85.5%`).
2. **Conformal Intractable-Case Abstention Succeeded Strongly:** `All-Fail` detection achieved **AUROC = 0.801** pre-docking (`V7-Pre`) and **AUROC = 0.871** (`AUPRC = 0.520` vs. `0.145` base) post Stage-1 (`V7-Online`) on blind `PoseBusters`, plus **AUROC = 0.860 / 0.873** on `Bank 1` and **0.696** (`AUPRC = 0.878`) on `Bank 2-40`. Dominated by `s1_score_spread_top5`, `s1_score_gap_1_3`, `s1_score_gap_1_2`, and `pkt_heavy_density_10A`, applying `Bank 4` CRC thresholds on `PoseBusters` ($\alpha=0.15$, $\hat{\tau}=0.650$) yielded **95.7% selective Top-1 $\le 2.0\text{ \AA}$** at $51.1\%$ coverage (`0.9%` all-fail leakage); $\alpha=0.25$ ($\hat{\tau}=0.430$, $82.4\%$ coverage) achieved **85.6%** selective accuracy while isolating a rejected pool enriched **3.1×** in `All-Fail` complexes (`45.0%` vs. `14.5%` base).

### 4.5 Apo/Holo Cross-Docking (`Bank 2-40`) & Top-20 Multi-Engine Pool Anatomy (`V8b–V8c`)
On blind `Bank 2-40` Apo/Holo pairs ($N=40$, `72.5%` rigid `All-Fail`), `V6_cross` improved Top-3 (`35.0%`) and Top-9 (`45.0%`) over `V0_cross` (`32.5%`/`40.0%`), and `V8a` raised `PB-Valid` from `77.5%` to **97.5%** (`+8/-0`, McNemar $p=0.0078$; Wilcoxon RMSD $p=0.0077$). However, selective `Vinardo` replacement (`V8b`: `77.5%` PoseBusters, `7.5%` Bank 2-40), `KORP-BB` (`w_bb=0.0`), and OpenMM 8.6 flex-pocket minimization (`40/40` PoseBusters, `22/22` Bank 2-40 converged cleanly; `77.1%` / `17.5%` Top-1) did not improve Top-1 beyond `V4-S1 + V8a`. Inspecting the Top-20 multi-engine pool (`V4-S1 + Vinardo + Vinardo-Soft`, Figure 4D) revealed the exact structural cause: **94.7%** of `PoseBusters` and **52.5%** of `Bank 2-40` complexes *already contain* a $\le 2.0\text{ \AA}$ native pose inside Top-20 candidates (**+17.2 pp** and **+35.0 pp** ranking headroom).

---

## 5. Discussion: Why Geometry Cleanup Works and Where Headroom Lives

1. **Soft-core $\rightarrow$ MMFF94s (`V8a`) solves geometry/clash failures cleanly:** Roughly `42%` (`24/57`) of PoseBusters validity-adjusted failures in Vina outputs trace to small steric overlaps or bond/ring distortions alongside accurate pose placement. Replacing singular $1/r^{12}$ walls with Eq. (8a) resolves these cleanly (`98.7% PB-Valid`) in `~264 ms`.
2. **Local relaxation cannot escape misplaced energy basins:** Even Amber `ff14SB` + OpenFF `2.1.0` sidechain minimization shifts atoms by only `~0.3–1.0 Å`; misplaced Top-1 modes (`>3.0 Å`) stay trapped locally, while coarse `N,CA,C` potentials lack sidechain rotamer specificity.
3. **Rescoring abstention-flagged intractable complexes across the Top-20 pool is the decisive lever:** Combining `V7-Online` (`AUROC = 0.871`) with Top-20 multi-engine pools (`94.7% PoseBusters` / `52.5% Bank 2-40`) pinpoints a surgical fork architecture: keep fast `V4-S1 + V8a` for `HIGH_CONFIDENCE` hits, and route **only** abstention-flagged pools (`WARNING_CASO_OMISSO`) to neural rescorers (`GNINA` [31], `RTMScore` [32]) or explicit `--flex` rotamer sampling.

---

## 6. Open-Source Software, Quick Start & Call for Community Forks

**Repository:** **https://github.com/euzebiogb/VINA_KB** (Apache-2.0 License)

```bash
git clone https://github.com/euzebiogb/VINA_KB && cd VINA_KB
conda env create -f environment.yml && conda activate vina-kb
cd vina_src/build/linux/release && make -j8 && cd ../../../..
python3 vina_kb_screen.py --receptor target.pdb --ligands library.smi \
  --ref_ligand cocrystal_ligand.sdf --mode best --out screening_results --workers 4 --cpu 4
```
The default build uses `USE_ROCM=0` (`gpu_grid_stub.cpp`) so every CPU Linux/macOS/WSL2 workstation compiles out of the box, while AMD ROCm users pass `USE_ROCM=1`. Outputs comprise `screening_ranked.csv` (`score_hf`, `p_solvable`, `pb_valid`, `WARNING_CASO_OMISSO`), minimized `top_hits.sdf`, and `screening_summary.json`.

**Table 5.** High-impact community fork opportunities directly exposed by Vina-KB empirical findings.

| Fork Opportunity | Concrete Entry Point in `VINA_KB` | Target Bottleneck / Expected Gain |
|---|---|---|
| **1. Neural Pool Rescoring on Intractable Cases** | Plug `GNINA` [31] or `RTMScore` [32] into `vina_kb_v8/run_v8b_vinardo_rescue.py` Top-20 pools **only** on abstention-flagged complexes (`WARNING_CASO_OMISSO`) | Unlock **94.7%** (`PoseBusters`) and **52.5%** (`Bank 2-40`) Pool Oracle without slowing routine screens |
| **2. CUDA / Apple Metal Port of `gpu_grid.h`** | Implement CUDA/Metal kernels matching the C ABI in `vina_src/src/lib/gpu_grid.h` | Extend `59–284×` grid speedups and `1.33M poses/s` batch scoring beyond AMD ROCm |
| **3. Conformal-Triggered Explicit `--flex`** | Trigger flexible sidechains on top ANM/B-factor pocket residues when `V7` flags Apo clash risk | Rescue `11/40` severe `< 2.0 Å` Apo rotamer occlusions (`Bank 2-40`) |
| **4. $\Delta G$-Calibrated Affinity Head** | Calibrate desolvation/entropy terms on `Bank 3A` train split atop `hf_scorer` descriptors | Pair strong pose enrichment (`EF 1% = 4.22`) with cross-target $\text{p}K$ accuracy |
| **5. Cofactor & Water Descriptors** | Extend `vina_kb_v7/extract_v7_features.py` & `hf_scorer.cpp` for structural waters/metals | Address residual rigid/medium `PoseBusters` search failures (`25/33`) |
| **6. Independent External Stress-Tests** | Benchmark `vina_kb_screen.py` on LIT-PCBA, DEKOIS 2.0, Runs-N-Poses, and prospective hits | Validate `V4-S1 + V8a + V7` across novel chemical and structural regimes |

---

## 7. Declaration of Artificial Intelligence Use (CAPES & CNPq Normative Compliance)

In strict compliance with **Portaria CAPES nº 494, de 10 de dezembro de 2026** (DOU 14 dez. 2026, establishing operational guidelines for AI systems in *stricto sensu* graduate education, research, and evaluation grounded in **cognitive and epistemic sovereignty**) [35] and **Portaria CNPq nº 2.664, de 6 de março de 2026** (Política de Integridade na Atividade Científica do CNPq, Art. 9º, I, *c, d, f*) [36], the author provides the following complete disclosure:

1. **System and Model Identification:** Computational engineering, automation, and manuscript drafting support was assisted by **Google Antigravity** running the reasoning/coding model **Orchestrator Gemini 4 Neon** (December 2026).
2. **Exact Purpose and Stages of Application:** **Orchestrator Gemini 4 Neon** was applied strictly as a technical and productivity support tool across the operational stages itemized in Table 1: (i) translating human-specified mathematical formulations into C++14, AMD ROCm HIP, and Python/SciPy/OpenMM implementations; (ii) constructing automated zero-leakage cohort audit scripts, `StratifiedGroupKFold` / Conformal Risk Control calibration harnesses, and nonparametric test pipelines (`McNemar`, `Wilcoxon`, bootstrap); (iii) generating reproducible Matplotlib and Open-Source PyMOL visualizations; and (iv) assisting with LaTeX/ReportLab structural drafting and reference formatting in English.
3. **Preservation of Human Cognitive and Epistemic Sovereignty & Verification Protocol:** Every scientific hypothesis, mathematical assumption, zero-leakage boundary, physical validity criterion, negative-result retention decision, and bibliographic claim remained exclusively under human direction. Following every code generation or prose draft by **Orchestrator Gemini 4 Neon**, the human author (**Euzébio Guimarães Barbosa**) inspected and executed all test suites (`make`, GPU-vs-CPU parity checks, `zero_leakage_audit_v6.json`, blind benchmarks on `PoseBusters`, `Bank 1`, `Bank 2-40`, `Bank 3A`, `Bank 3B`, `V7`, and `V8a`–`V8c`), verified numerical outputs directly against raw logs/CSVs and primary literature DOIs, and reviewed/edited the entire manuscript text.
4. **Prohibition of AI Authorship and Integral Human Responsibility:** No AI system is listed or implied as an author or co-author of this work. In strict adherence to **Portaria CAPES nº 494/2026** and **Portaria CNPq nº 2.664/2026**, the human author assumes integral intellectual, technical, civil, and ethical responsibility for every equation, dataset split, figure, code module, and scientific conclusion presented in this preprint.

---

## 8. Acknowledgments and Mandatory Attributions

The author gratefully acknowledges the institutional support of the **Universidade Federal do Rio Grande do Norte (UFRN)**, the **Departamento de Farmácia (FAR)**, and the **Laboratório de Química Farmacêutica Computacional (LABQFC)**, as well as funding from the **Conselho Nacional de Desenvolvimento Científico e Tecnológico (CNPq)** through a Research Productivity Fellowship (*Bolsa de Produtividade em Pesquisa – PQ*, Chamada CNPq nº 23/2025, Process `304208/2026-4`).

In compliance with open-source licenses and database terms of use governing data and software dependencies in `VINA_KB`:
- **AutoDock Vina 1.1.2 (Apache License 2.0 Derivative Attribution):** **Vina-KB** is built directly upon and extends **AutoDock Vina 1.1.2** developed by Oleg Trott and Arthur J. Olson at **The Scripps Research Institute** [1]. Notice of all modifications across C++ scoring, search, GPU kernels, and grid smoothing is explicitly preserved in accordance with Section 4(b) of the Apache-2.0 `LICENSE`.
- **RCSB Protein Data Bank (PDB):** All crystallographic coordinates, B-factors, and experimental binding constants (`Train-Pre2020`, `Bank 4`, `Bank 1`, `Bank 2-40`, `Bank 3A`) were obtained from the **RCSB Protein Data Bank** (`https://www.rcsb.org/`) [33] under the RCSB PDB Usage Policy (`https://www.rcsb.org/pages/usage-policy`).
- **EMBL-EBI ChEMBL Database:** Low-homology virtual screening bioactivity data (`Bank 3B`, $N=1{,}140$ ligands across 6 targets) were retrieved via the **EMBL-EBI ChEMBL REST API** [34] in accordance with the ChEMBL Terms of Use (`https://chembl.gitbook.io/chembl-interface-documentation/about`).
- **PyMOL Open-Source:** Structural binding-site overlays and multi-pose ray-traced figures (Figure 2) were generated using **PyMOL Open-Source** (`https://www.pymol.org/`, Schrödinger, LLC), acknowledged under PyMOL Open-Source licensing terms.
- **Open Scientific Software Stack & AI Support:** We acknowledge the maintainers of **RDKit** (MMFF94s force field & cheminformatics), **OpenMM 8.6** [28], **Open Force Field 2.1.0 (Sage)** [29], **PoseBusters** [5], **Open Babel**, **scikit-learn**, **SciPy**, **NumPy**, **Matplotlib**, and **ReportLab**. Finally, we acknowledge technical software-engineering and manuscript-formatting assistance from **Orchestrator Gemini 4 Neon** (Google Antigravity) under the human oversight protocol detailed in Section 7.

---

## Data Availability, Author Contributions & Ethics

- **Code, Weights & Benchmark Summaries:** Released under Apache-2.0 at **https://github.com/euzebiogb/VINA_KB**. Large raw intermediate coordinate trajectories and third-party PDF corpora are excluded via `.gitignore`; all datasets reconstruct cleanly from public RCSB PDB [33], PoseBusters [5], and ChEMBL [34] accessions in `benchmark/BENCHMARK_PROTOCOL.md`.
- **Author Contributions:** **E.G.B.** conceived the project, directed all physical hypotheses and zero-leakage protocols, supervised computational development, verified all statistical analyses and primary citations, and wrote/approved the final manuscript.
- **Conflicts of Interest:** The author declares no competing financial interests.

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
35. Coordenação de Aperfeiçoamento de Pessoal de Nível Superior (CAPES). *Portaria CAPES nº 494, de 10 de dezembro de 2026: Diretrizes operacionais para o uso de sistemas e ferramentas de inteligência artificial na pós-graduação stricto sensu, nos processos de avaliação e nos projetos fomentados pela CAPES.* Diário Oficial da União (DOU), 14 dez. 2026.
36. Conselho Nacional de Desenvolvimento Científico e Tecnológico (CNPq). *Portaria CNPq nº 2.664, de 6 de março de 2026: Política de Integridade na Atividade Científica do CNPq.* Diário Oficial da União (DOU), mar. 2026.
