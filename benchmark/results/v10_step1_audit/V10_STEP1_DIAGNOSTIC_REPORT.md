# Vina-KB V10 — Passo 1: Auditoria Quantitativa de Controles Negativos, Oráculo Multi-Engine, Estabilidade V7 e Novidade Estrita

Este documento registra a execução integral do **Passo 1** do plano de evolução V10, auditando os bancos e modelos existentes de forma puramente empírica antes de qualquer retreino.

![Diagnóstico V10 Passo 1](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/v10_step1_diagnostic_audit.png)

---

## 1. Controles Negativos de Tamanho (`Bank 3B` & `Bank 3A`)

### 1.1 `Bank 3B` (`N = 1.140` ligantes em 6 alvos, bootstrap estratificado 1.000×)

| Método | AUROC Média (IC 95%) | BEDROC(α=20) Média (IC 95%) | LogAUC | EF1% | EF5% | ρ vs `n_heavy` |
|---|---|---|---:|---:|---:|---:|
| **Null: `-n_heavy` (sem estrutura 3D)** | **0,7313** `[0,700; 0,765]` | **0,4975** `[0,428; 0,569]` | **0,3477** | 3,167 | **3,483** | -1,000 |
| Null: `-MW` | 0,7210 `[0,692; 0,755]` | 0,3960 `[0,331; 0,474]` | 0,2968 | 1,583 | 2,533 | -0,977 |
| Vanilla Vina `V0` | 0,7173 `[0,684; 0,752]` | 0,3936 `[0,317; 0,461]` | 0,2979 | 2,639 | 2,533 | -0,344 |
| `V4-S1` Bruto (`score_hf`) | 0,7197 `[0,686; 0,756]` | 0,4310 `[0,350; 0,505]` | 0,3023 | **3,694** | 2,850 | -0,332 |
| `V4-S1` Residual *Out-of-Target* (LOO) | 0,6558 `[0,616; 0,695]` | 0,2874 `[0,214; 0,360]` | 0,2306 | 2,639 | 1,689 | **+0,011** |
| `V4-S1` Raiz Cúbica (`/ N_heavy^(1/3)`) | 0,6484 `[0,608; 0,688]` | 0,2876 `[0,209; 0,356]` | 0,2250 | 2,639 | 1,794 | **-0,058** |
| `V4-S1` Ligand Efficiency (`/ N_heavy`) | 0,4073 `[0,368; 0,444]` | 0,0876 `[0,044; 0,137]` | 0,1056 | 0,528 | 0,633 | +0,466 |

- **Diagnóstico:** Como os inativos do Bank 3B não foram pareados por propriedades físico-químicas, contar apenas átomos pesados (`-n_heavy`) bate o `V0` e o `V4-S1` bruto tanto em AUROC quanto em BEDROC(20). **É obrigatório** migrar o benchmark de triagem para decoys pareados ou ensaios experimentais sem viés (**DEKOIS 2.0 / LIT-PCBA / property-matched ChEMBL**) e separar `score_pose` de `score_rank` (normalizado por tamanho).

### 1.2 `Bank 3A` (Afinidade experimental `pKd/pKi`, `N = 200` total / `110` pós-2020)
- Aqui **não** há artefato de decoys: o controle nulo `-n_heavy` obtém apenas `r = 0,0957` (`N=200`) / `0,1474` (pós-2020).
- `V4b Raw` atinge **`r = 0,3738`, `ρ = 0,4008`** (`N=200`), enquanto **`V4b / N_heavy^(1/3)` melhora ambos para `r = 0,3771`, `ρ = 0,4153`** e reduz `ρ vs n_heavy` de `-0,429` para `-0,171` (e no split cego pós-2020 mantém `r = 0,3547` vs `0,3573`, cortando o viés para `-0,145`).

---

## 2. Decomposição do Gap de Oráculo Multi-Engine (`N = 317` complexos)

| Coorte | N | V4-S1 Top-1 ≤ 2 Å | Falha Ranking (mesmo engine `V4-S1`) | Falha Ranking (outro engine: `Vinardo/Soft/V0`) | Falha de Amostragem (nenhum ≤ 2 Å) | Oráculo Total Pool | Consenso Ingênuo RRF (`Consenso Cluster`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PoseBusters-227** | 227 | **77,5%** (176) | **+12,8 pp** (29) → 90,3% | **+4,8 pp** (11) → 95,2% | **4,8%** (11) | **95,2%** | 77,5% (73,6%) |
| **Bank 4** | 50 | **46,0%** (23) | **+12,0 pp** (6) → 58,0% | **+18,0 pp** (9) → 76,0% | **24,0%** (12) | **76,0%** | 46,0% (38,0%) |
| **Bank 2-40 Apo/Cross** | 40 | **17,5%** (7) | **+22,5 pp** (9) → 40,0% | **+15,0 pp** (6) → 55,0% | **45,0%** (18) | **55,0%** | 20,0% (20,0%) |

- **Conclusão decisiva:** Em **PoseBusters-227**, **`78,4%` das falhas (`40/51`) são puramente de ranqueamento** (`29` já estão dentro dos modos 2–9 do próprio `V4-S1`!). No entanto, **consenso ingênuo por votação de cluster derruba casos fáceis** (`77,5% → 73,6%` em PoseBusters; `46,0% → 38,0%` em Bank 4), ainda que ajude nos casos `flexible` (**`53,8% → 61,5%`** em PB flexível e **`16,7% → 50,0%`** em Bank 2-40 flexível). Isso comprova que o maior salto para V10 virá de **treinar um rescorer monotônico/linear com pares multi-engine + features de concordância de cluster** acionado de forma adaptativa pelo V7.

---

## 3. Estabilidade e Poda do Roteador V7 (`5×5 StratifiedGroupKFold` por UniProt)

| Conjunto de Features | # Features | Família Vencedora (5 seeds) | OOF AUROC (Média ± DP) | Bank 4 AUROC | PoseBusters AUROC | Bank 2-40 AUROC (OOD) |
|---|---:|---|---:|---:|---:|---:|
| `1-feat` (`s1_top1_score`) | 1 | `LogReg_L2` (4/5) | 0,7878 ± 0,0027 | 0,7464 | 0,7675 | 0,5671 |
| `3-feat Pre` (`atoms, rot, burial`) | 3 | `LogReg_L2` (5/5) | 0,7677 ± 0,0108 | 0,7907 | 0,6651 | 0,3939 |
| **`6-feat Online` (`Pre3 + Stage1_3`)** | **6** | `HistGB_d2`/`ShallowRF` | **0,8570 ± 0,0094** | 0,7907 | **0,8475** | **0,6147** |
| `12-feat Compact Online` | 12 | `HistGB_d2` (3/5) | 0,8487 ± 0,0141 | **0,8301** | 0,8422 | 0,5390 |
| `Full V7-Pre` | 73 | `LogReg_L2` (4/5) | 0,7903 ± 0,0117 | 0,8309 | 0,7559 | 0,3723 |
| `Full V7-Online` | 91 | `ShallowRF` (5/5) | 0,8632 ± 0,0047 | 0,8196 | 0,8466 | 0,5152 |

- **Achado crítico:** Reduzir o **V7-Online de 91 features para apenas 6 features físicas** (`lig_heavy_atoms`, `lig_rot_bonds`, `pkt_burial_ratio`, `s1_top1_score`, `s1_score_gap_1_2`, `s1_top3_rmsd_spread`) empata com o modelo completo no PoseBusters (**`0,8475` vs `0,8466`**) e ganha **`+0,100` de AUROC em Apo/Cross OOD (`0,6147` vs `0,5152`)**!

---

## 4. Auditoria de Novidade Estrita: Identidade de Sequência (`< 30%`) × ECFP4 (`< 0,35`) vs `Train-Pre2020 (N=158)`

| Coorte | Tier de Novidade | N (%) | V0 Top-1 ≤ 2 Å | V4-S1 Top-1 ≤ 2 Å | Δ (pp) |
|---|---|---:|---:|---:|---:|
| **PoseBusters-227** | **Tier 1 Hard-Novel** (`SeqID < 30%` & `ECFP4 < 0,35`) | **110 (48,5%)** | 78,2% | **81,8%** | **+3,6** |
| PoseBusters-227 | Tier 2 Semi-Novel (`SeqID < 30%` OU `ECFP4 < 0,35`) | 108 (47,6%) | 71,3% | 72,2% | +0,9 |
| PoseBusters-227 | Tier 3 Similar (`SeqID ≥ 30%` & `ECFP4 ≥ 0,35`) | 9 (4,0%) | 44,4% | 88,9% | +44,4 |
| **Bank 4-50** | **Tier 1 Hard-Novel** (`SeqID < 30%` & `ECFP4 < 0,35`) | **24 (48,0%)** | 45,8% | 45,8% | 0,0 |
| **Bank 2-40** | **Tier 1 Hard-Novel** (`SeqID < 30%` & `ECFP4 < 0,35`) | **29 (72,5%)** | 10,3% | **13,8%** | **+3,4** |

- **Conclusão:** Mesmo sob o filtro rigoroso `<30% SeqID & <0,35 Tanimoto`, quase metade do PoseBusters (`48,5%`) e `72,5%` do Bank 2-40 são completamente novos, e o ganho do `V4-S1` sobre o `V0` se sustenta intacto no **Tier 1 Hard-Novel (`81,8%` vs `78,2%`)**.

---

## Arquivos Gerados no Passo 1
- [v10_step1_diagnostic_audit.png](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/v10_step1_diagnostic_audit.png)
- [step1_bank3b_size_audit.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/step1_bank3b_size_audit.csv) e [step1_bank3a_scoring_audit.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/step1_bank3a_scoring_audit.csv)
- [step1_oracle_decomposition.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/step1_oracle_decomposition.csv) e [step1_oracle_by_stratum.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/step1_oracle_by_stratum.csv)
- [step1_v7_ablation_stability.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/step1_v7_ablation_stability.csv)
- [step1_novelty_tiers_leakage.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/step1_novelty_tiers_leakage.csv) e [step1_novelty_complex_level.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step1_audit/step1_novelty_complex_level.csv)
