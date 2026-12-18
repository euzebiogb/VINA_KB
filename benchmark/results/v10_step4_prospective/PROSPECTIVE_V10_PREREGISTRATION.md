# Pre-Registration — Vina-KB V10 Single-Shot Prospective Blind Exam (`Prospective-2023+`, `N = 120`)

**Pre-Registration Timestamp:** `2026-12-18T07:20:00-03:00`  
**Status:** LOCKED BEFORE PROSPECTIVE CURATION OR DOCKING  
**Protocol Principle:** Freeze all models, weights, features, and escalation threshold first; curate 120 post-2023 Tier-1 Hard-Novel complexes once; dock and evaluate **EXACTLY ONCE**; report all primary and secondary outcomes unconditionally without post-hoc retuning or filtering.

---

## 1. Frozen Model Checksums (SHA-256)

Verified prior to prospective curation:
- `weights/v10_pool_rescorer.json`: `87632e9f806670c311e9ffb87c47cff2ca03b7001a60abef0503fafe7bc8c4fe`
  - Model: `V10-CrossScoreOnly` (L2=0.05 pairwise ranking logistic model trained on `Train_V10`, `N = 299` pre-2020 complexes; zero crystal poses in training).
  - Weights: `d_sinkhorn = +2.000000`, `d_salt_bridge = +0.980632`, `d_vinardo = +0.826532`, `eng_norm_rank = +0.570527`, `d_hb_dir = +0.207921`, `d_buried_polar = +0.121101`, `d_vina = +0.117854`.
- `vina_kb_v7/v10_compact_router.json`: `39e0716f99801ff4400d3684f9e86ea30b508810c5515b810f864104682af08a`
  - Parity vs `vina_kb_v7/v10_compact_router.joblib` (`22ee9f1a64a659bb78e91d83db9aa8d0065f24726171f6f1046240ded41247a3`): max `|Δp| = 1.110e-16` on `Bank 4`.
  - Features (`6`, zero crystal info): `lig_heavy_atoms`, `lig_rot_bonds`, `pkt_burial_ratio`, `s1_top1_score`, `s1_score_gap_1_2`, `s1_top3_rmsd_spread`.
- `weights/v22_weights.txt`: `f6b650fa599d74dceac80019f667e6e203f8bf3da68be7c8ef8614a7d49471b1`

---

## 2. Locked Escalation Threshold (`τ_esc`) Provenance

- **Locked Primary Operating Point:** **`τ_esc = 0.555`** (`alpha_taus["0.2"]` stored in `vina_kb_v7/v10_compact_router.json`).
- **Provenance (Zero PoseBusters / Zero Prospective Peeking):** Derived strictly via finite-sample Conformal Risk Control on the disjoint calibration bank **`Bank 4 (N = 50)`** at target error bound `α = 0.20`:
  $$\text{UB}(\tau) = \frac{\sum_{i: \hat{p}_i \ge \tau} \mathbb{I}[\text{RMSD}_{i, V4-S1} > 2.0\,\text{\AA}] + 1}{|\{i: \hat{p}_i \ge \tau\}| + 1} \le 0.20 \implies \tau_{\text{esc}} = 0.555$$
- **Pre-Blind Reference Calibration Behavior at `τ_esc = 0.555`:**
  - On `Bank 4 (N = 50)` (`AUROC = 0.8213`): non-escalated subset (`N = 14`, `28.0%`) achieves **`85.71%`** `V4-S1 Top-1 ≤ 2.0 Å` (`UB = 0.2000`); escalated subset (`72.0%`) has `30.56%` `V4-S1` baseline accuracy.
  - On `Train_V10 OOF (N = 299)` (`5×5 StratifiedGroupKFold AUROC = 0.8583 ± 0.0023`): non-escalated subset (`N = 97`, `32.44%`) achieves **`82.47%`** `V4-S1 Top-1 ≤ 2.0 Å`, vs `24.75%` in the escalated subset (`67.56%`).
- `V10-AlwaysOn` (unconditional 3-engine ensemble + cross-scoring + V8a) is pre-registered as a co-primary comparator to quantify the exact **compute-vs-accuracy trade-off** of `V10-Adaptive`.

---

## 3. Inclusion / Exclusion Criteria for `Prospective-2023+ (N = 120)`

1. **Temporal Cutoff:** RCSB `initial_release_date >= 2023-01-01`.
2. **Experimental Quality:** `X-RAY DIFFRACTION`, `resolution <= 2.2 Å`, single polymer entity (`polymer_entity_count == 1`), `nonpolymer_entity_count > 0`, non-covalent ligand (min heavy-atom protein–ligand distance `>= 1.85 Å`, single altloc), complete heavy atoms matching canonical/isomeric SMILES.
3. **Strict Domain Disjointness (100% Tier-1 Hard-Novel):**
   - Zero PDB ID or UniProt ID overlap with any prior corpus (`Train_158`, `Train_Extra 141`, `Bank 4`, `PoseBusters-227`, `Bank 2-40`, `Bank 1`, `Bank 3`, `OOD-47`, `Recent-2024-2025`).
   - **Maximum 1 complex per UniProt ID** (120 distinct proteins).
   - Global sequence identity **`max_seq_id < 0.30`** against ALL 349 `Train_V10 + Bank 4` receptor chains (`Bio.Align.PairwiseAligner`).
   - Ligand similarity **`max_ECFP4_Tanimoto < 0.35`** (2048-bit Morgan radius 2) against ALL 349 `Train_V10 + Bank 4` ligands.
   - Intra-set sequence diversity enforced (`max_seq_id < 0.30` within `Prospective-120` whenever supported by the query pool, or strictly unique UniProts with full pairwise logging).
4. **Chemical Validity & Zero Crystal-Geometry Leakage:**
   - Elements strictly in `{C, H, N, O, S, P, F, Cl, Br, I}` (AD4-compatible), single organic fragment, `12 <= heavy_atoms <= 45`, `150 <= MW <= 650`, `rot_bonds <= 12`, excluding solvents/buffers/ions/cofactors.
   - All docking runs start from freshly generated **RDKit `ETKDGv3 + MMFF94s`** 3D ligand conformers (`ligand_start.pdbqt`) inside a `22 × 22 × 22 Å` box centered on the pocket centroid. Crystal ligand coordinates are strictly reserved for post-docking RMSD evaluation.

---

## 4. Evaluated Methods & Pre-Specified Endpoints

- **Methods Compared (Single-Shot, `seed=42`, `num_modes=9`, `--cpu 1`):**
  1. `V0 (Vanilla Vina)`, `exh=8`
  2. `V9.1 (V4-S1 exh=4 + V8a Soft-Core MMFF94s)`
  3. `V10-Adaptive (V9.1 + Router-6f @ τ_esc=0.555 -> 3-Engine + CrossScore + V8a)`
  4. `V10-AlwaysOn (Unconditional 3-Engine + CrossScore + V8a)`
- **Primary Endpoints:**
  - `Top-1 ≤ 2.0 Å (%)` with exact Clopper–Pearson 95% CI
  - `PB-Valid & ≤ 2.0 Å (%)` with exact Clopper–Pearson 95% CI
  - Exact two-sided McNemar binomial test (`binomtest`) against `V0` and against `V9.1`
- **Secondary Endpoints:**
  - `PB-Valid (%)`, Median RMSD (Å) and IQR
  - Prospective `V10-Router-6f` AUROC (with bootstrap 95% CI), non-escalated precision vs escalated recovery, escalation rate `%`
  - Actual measured wall-clock runtime (ms) per complex and compute-vs-accuracy trade-off (`V10-Adaptive` vs `V10-AlwaysOn` vs `V0`)
  - Stratification by ligand flexibility (`rigid <=3`, `medium 4–7`, `flexible >=8`) and PDB release year (`2023`, `2024`, `2025+`)
