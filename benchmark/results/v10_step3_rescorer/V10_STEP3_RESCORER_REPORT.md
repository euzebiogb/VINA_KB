# Vina-KB V10 — Passo 3: Rescorer Monotônico Multi-Engine (`V10-CrossScoreOnly`) + Roteador Compacto (`V10-Router-6f`)

Este documento reporta a construção e validação do novo motor de ranqueamento de poses e da cascata adaptativa **V10**, treinados **sem nenhuma pose cristalina no treino** e com **expansão estritamente disjunta (`SeqID < 30%`, `ECFP4 < 0,50`) do banco pré-2020 para `N = 299` complexos**.

![Resultados V10 Passo 3](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step3_rescorer/v10_step3_rescorer_and_router.png)

---

## 1. Expansão do Treino Pré-2020 e Extração Multi-Engine

- **Expansão `Train_V10` (`N = 299`):** `158` complexos `Train-Pre2020` originais + **`141` novos complexos pré-2020** curados no RCSB (resolução ≤ 2,0 Å, máx. 2 por UniProt, **zero overlap** com `Bank 4`, `PoseBusters-227`, `Bank 2-40`, `OOD-47` e `Recent 2024–2025`, e verificados a `<30%` de identidade de sequência global contra todos os conjuntos de teste).
- **Pool candidato (15 poses/complexo):** Top-5 modos de **3 motores ortogonais** (`V4-S1`, `Vinardo`, `Vinardo-soft`), totalizando **8.907 poses** avaliadas por *cross-scoring* C++ (`vina --score_only` + `vinardo --score_only`), termos HF relativos (`Δ`) e features de cluster em **616 complexos** (`Train_158`, `Train_Extra=141`, `Bank4_50`, `PoseBusters_227`, `Bank2_40`).

---

## 2. Ablação do Rescorer Monotônico (`Nested 5×5 StratifiedGroupKFold` por UniProt)

Treino exclusivamente pareado inter/intra-engine (`rmsd ≤ 2,0 Å` vs `≥ 2,5 Å`), **sem poses cristalinas**. Seleção do vencedor feita **estritamente pela média OOF (5×5 CV)**:

| Modelo | Nested OOF (`N=299`) | Bank 4 (`N=50`) | PoseBusters-227 (McNemar vs `V4-S1`) | Bank 2-40 Apo (`N=40`) |
|---|---:|---:|---|---:|
| `Baseline V4-S1` | — | 46,0% (`2,165 Å`) | 77,53% (`0,849 Å`) [ref] | 17,5% (`3,848 Å`) |
| `V10-SingleEngine` (`V4-S1` sem nativos) | 43,88 ± 0,33% | 38,0% | 76,65% (`+8/-10`, `p=0,815`) | 17,5% |
| `V10-ConsensusOnly` (cluster apenas) | 44,21 ± 0,54% | 50,0% | 76,65% (`+5/-7`, `p=0,774`) | 17,5% |
| `V10-Full` (Cross-Score + Cluster) | 50,37 ± 0,62% | **50,0%** | 81,50% (`+14/-5`, `p=0,064`) | 20,0% |
| **`V10-CrossScoreOnly` (Vencedor OOF)** | **51,04 ± 0,62%** | 46,0% | **82,38%** (`0,756 Å`, **`+18/-7`, `p=0,0433`**) | **27,5%** (`3,313 Å`, **`+5/-1`**) |

- **Descoberta-chave:** O filtro de consenso de cluster bruto (`cluster_rrf`) degrada o OOF (`51,04% → 50,37%`) e o `Bank 2-40` (`27,5% → 20,0%`). Já o ***cross-scoring* ortogonal `Vina + Vinardo` combinado com `Sinkhorn OT`, `Ponte Salina`, `H-Bond Direcional` e `Rank Normalizado`** explica o ganho real (`+7,16 pp` OOF sobre *single-engine*).
- **Pesos monotônicos exportados ([v10_pool_rescorer.json](file:///G:/Meu%20Drive/DOCKING_scoring/weights/v10_pool_rescorer.json)):** `d_sinkhorn = +2,000`, `d_salt_bridge = +0,981`, `d_vinardo = +0,827`, `eng_norm_rank = +0,571`, `d_hb_dir = +0,208`, `d_buried_polar = +0,121`, `d_vina = +0,118`.

---

## 3. Roteador Compacto (`V10-Router-6f`) + Refinamento `V8a MMFF94s`

- Poda de **91 features (`V7`) para 6 features físicas (`LogReg_L2`, `N=299`)** ([v10_compact_router.json](file:///G:/Meu%20Drive/DOCKING_scoring/vina_kb_v7/v10_compact_router.json)): **`OOF AUROC = 0,8583 ± 0,0023`**, `Bank 4 = 0,8213`, **`PoseBusters-227 = 0,8457`**, **`Bank 2-40 Apo = 0,5801`** (`+0,065` acima do V7 de 91 features). (`V10-Router-12f` com `HistGB_d2` atingiu `0,6234` no `Bank 2-40`).

### Comparação Final `V0` vs `V9.1` vs `V10-Adaptive` vs `V10-AlwaysOn`

| Coorte | Método | Top-1 ≤ 2 Å | PB-Valid | **PB-Valid & ≤ 2 Å** | Med. RMSD | **Tier-1 Hard-Novel** | McNemar vs V0 / V9.1 | Escalonado / Tempo Med. |
|---|---|---:|---:|---:|---:|---:|---|---|
| **PoseBusters-227** | `V0 (Vanilla)` | 73,6% | 84,6% | 64,3% | — | 78,2% | ref / — | 0% |
| `N=227` (`110` Hard-Novel) | `V9.1 (V4-S1+V8a)` | 77,5% | 98,7% | 76,7% | 0,849 Å | 81,8% | `+18/-9` (`p=0,122`) / ref | 0% / 7,0 s |
| | **`V10-Adaptive`** (`p<0,65`) | **82,4%** | **98,7%** | **81,1%** | **0,752 Å** | 84,5% | **`+25/-5` (`p=0,00033`)** / **`+15/-4` (`p=0,0192`)** | **46,3%** / **10,0 s** |
| | **`V10-AlwaysOn`** (3-Eng) | **82,4%** | **98,7%** | **81,1%** | 0,756 Å | **86,4%** | **`+26/-6` (`p=0,00054`)** / **`+18/-7` (`p=0,0433`)** | 100% / 13,2 s |
| **Bank 4** (`N=50`) | `V0` / `V9.1` | 48,0% / 46,0% | 94,0% / 100% | 44,0% / 46,0% | — / 2,165 Å | 45,8% / 45,8% | — | — |
| (`24` Hard-Novel) | **`V10-AlwaysOn`** | 46,0% | **100,0%** | 46,0% | 2,305 Å | **54,2%** | `+4/-5` / `+4/-4` | 100% / 8,8 s |
| **Bank 2-40 Apo** | `V0` / `V9.1` | 17,5% / 17,5% | 92,5% / 97,5% | 15,0% / 15,0% | — / 3,848 Å | 10,3% / 13,8% | — | 0% / 5,0 s |
| `N=40` (`29` Hard-Novel) | **`V10-Adaptive`** | 25,0% | **100,0%** | 25,0% | **3,313 Å** | 20,7% | `+4/-1` / `+4/-1` | 97,5% / 11,2 s |
| | **`V10-AlwaysOn`** | **27,5%** | **100,0%** | **27,5%** | **3,313 Å** | **24,1%** | `+5/-1` / `+5/-1` | 100% / 11,2 s |

---

## Arquivos Gerados no Passo 3
- [v10_step3_rescorer_and_router.png](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step3_rescorer/v10_step3_rescorer_and_router.png)
- [v10_pool_rescorer.json](file:///G:/Meu%20Drive/DOCKING_scoring/weights/v10_pool_rescorer.json) e [v10_compact_router.json](file:///G:/Meu%20Drive/DOCKING_scoring/vina_kb_v7/v10_compact_router.json)
- [step3_rescorer_ablation.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step3_rescorer/step3_rescorer_ablation.csv), [step3_v10_compact_router.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step3_rescorer/step3_v10_compact_router.csv), [step3_v10_final_comparison.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step3_rescorer/step3_v10_final_comparison.csv)
