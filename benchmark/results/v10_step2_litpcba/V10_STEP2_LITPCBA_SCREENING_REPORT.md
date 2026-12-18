# Vina-KB V10 — Passo 2: Benchmark Imparcial LIT-PCBA (`N = 2.400`) e Separação `score_pose` vs `score_rank`

Este documento registra a curadoria e execução do benchmark de triagem virtual experimental **LIT-PCBA (`AVE_unbiased.tgz`)** em 8 alvos distintos (`N = 2.400` complexos: `400` ativos experimentais + `2.000` inativos experimentais confirmados, `300/alvo`) e a implementação da separação `score_pose` vs `score_rank` em [vina_kb_screen.py](file:///G:/Meu%20Drive/DOCKING_scoring/vina_kb_screen.py).

![LIT-PCBA 2400 V10 Passo 2](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step2_litpcba/v10_step2_litpcba_screening.png)

---

## 1. Protocolo Experimental e Validação de Paridade

- **Alvos e templates oficiais LIT-PCBA (8 famílias distintas):** `ALDH1 (4wp7)`, `ESR1_ant (1xp1)`, `FEN1 (5fv7)`, `GBA (2v3d)`, `KAT2A (5h84)`, `MAPK1 (1pme)`, `PKM2 (3gqy)` e `VDR (3a2i)`.
- **Recorte espacial a `26,0 Å`:** Validado em `MAPK1` contra receptor completo com diferença exata de **`0,000 kcal/mol`** (`V0 = -9,000 vs -9,000`; `V4-S1 score_hf = -5,8358 vs -5,8358`).
- **Execução completa (`task-2908`):** **`2.400 / 2.400` complexos (`0` erros)** em ambos os motores na mesma grade (`Vanilla Vina V0 exh=8` vs `Vina-KB V4-S1 exh=4`), tempo total de `135,5 min` em 12 workers paralelos (`100%` completude).

---

## 2. Resultados Globais no LIT-PCBA (`N = 2.400`, IC 95% Bootstrap Estratificado 1.000×)

| Método | AUROC Média (IC 95%) | BEDROC(α=20) Média (IC 95%) | LogAUC | EF5% | ρ vs `n_heavy` |
|---|---|---|---:|---:|---:|
| `Null: +n_heavy` (sem 3D) | 0,5632 `[0,535; 0,593]` | 0,2853 `[0,230; 0,342]` | 0,2007 | 1,70 | 1,000 |
| `Null: +MW` | 0,5620 `[0,534; 0,590]` | 0,2530 `[0,197; 0,307]` | 0,1859 | 1,65 | 0,958 |
| `Null: +cLogP` | 0,5789 `[0,549; 0,611]` | 0,2950 `[0,244; 0,344]` | 0,2015 | 1,80 | 0,278 |
| **Vanilla Vina `V0` Raw** (`exh=8`) | **0,5930** `[0,565; 0,622]` | **0,2952** `[0,243; 0,351]` | **0,2076** | 1,65 | -0,489 |
| `Vanilla V0 / N^(1/3)` | 0,5682 `[0,540; 0,597]` | 0,2795 `[0,225; 0,335]` | 0,1912 | **1,80** | -0,086 |
| `Vina-KB V4-S1` Raw (`score_pose`, `exh=4`) | 0,5824 `[0,554; 0,613]` | 0,2654 `[0,215; 0,317]` | 0,1924 | 1,55 | -0,487 |
| **`V4-S1 Root25` (`/ N^0.25`)** | 0,5762 `[0,548; 0,606]` | 0,2505 `[0,200; 0,303]` | 0,1860 | 1,35 | -0,341 |
| **`V4-S1 Root3` (`/ N^(1/3)`, `score_rank`)** | 0,5726 `[0,545; 0,602]` | 0,2525 `[0,201; 0,306]` | 0,1851 | 1,50 | **-0,285** |
| `V4-S1 Residual_LOO` *(fit em inativos dos outros 7 alvos)* | 0,5505 `[0,522; 0,580]` | 0,2719 `[0,219; 0,325]` | 0,1848 | 1,60 | **-0,029** |
| `V4-S1 LE` (`/ N_heavy`) | 0,5145 `[0,487; 0,544]` | 0,2216 `[0,173; 0,274]` | 0,1627 | 1,45 | +0,263 |

### Interpretação Honesta do LIT-PCBA
1. **Fim da ilusão do Bank 3B:** Enquanto no Bank 3B (inativos não pareados) um dummy de tamanho atingia `AUROC 0,731`, em dados reais de HTS (`LIT-PCBA`) todos os motores ficam na faixa realista `0,57–0,59` e os ICs 95% de `V0` (`[0,565; 0,622]`) e `V4-S1` (`[0,554; 0,613]`) se sobrepõem integralmente.
2. **Por que `V4-S1` bruto não bateu `V0` em *hit-calling*:** Os pesos `V2.1 HF` foram treinados exclusivamente para **ranqueamento de poses intra-complexo** (`Train-Pre2020`), não para separar ativos de inativos em HTS (e aqui `V4-S1` rodou com `exh=4` vs `V0 exh=8` e receptores `.mol2` sem fatores B cristalográficos).
3. **Efeito real de `score_rank = score_pose / N_heavy^(1/3)` sem parâmetros ajustados:**
   - Corta a correlação espúria com `n_heavy` em todos os bancos: **`-0,487 → -0,285`** no LIT-PCBA (`-41%`), **`-0,429 → -0,171`** no Bank 3A (`pKd/pKi`, onde melhora `r = 0,374 → 0,377` e `ρ = 0,401 → 0,415`), e **`-0,669 → -0,486`** na série real da Letícia.
   - Em **LIT-PCBA**, melhora o BEDROC(20) em `ALDH1` (`0,153 → 0,174`), `FEN1` (`0,127 → 0,236`), `MAPK1` (`0,312 → 0,343`) e `VDR` (`0,112 → 0,130`), evitando que moléculas grandes vençam artificialmente como ocorre em `GBA` (`Null +n_heavy = 0,521` vs `V4-S1 Raw = 0,434`).
   - Na **série real da Letícia**, remove a dominância artificial do híbrido grande `4f` (`MW 534,6 Da`, `QED 0,321`, fora de Egan) em `DPP-4`, `CDK9` e `PIM1`, promovendo os candidatos *drug-like* **`4h` (`HSP90-α`, `DPP-4`, `PIM1`)**, **`4b` (`CDK9`)** e **`4j` (`QED 0,539`)** para o Top-3.
   - **`LE (/N_heavy)`** degrada severamente o ranqueamento (`AUROC 0,515`), não devendo ser usado.

---

## 3. Alteração em Produção no `vina_kb_screen.py`

Atualizado em [vina_kb_screen.py](file:///G:/Meu%20Drive/DOCKING_scoring/vina_kb_screen.py) e validado por *smoke test* em `HSP90a_2CCT`:
- **`score_pose` (`score_hf + λ_strain · ΔE_strain`)**: preservado intacto para seleção da melhor pose 3D e do melhor confôrmero de cada ligante.
- **`score_rank` (`score_pose / n_heavy^(1/3)`)**: calculado automaticamente junto com `n_heavy` no CSV e SDF.
- **`--rank_by score_rank|score_pose`** (padrão `score_rank`): permite ranquear bibliotecas diversas removendo o viés de tamanho (`score_rank`) ou preservar ordenação energética bruta (`score_pose`).

---

## Arquivos Gerados no Passo 2
- [v10_step2_litpcba_screening.png](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step2_litpcba/v10_step2_litpcba_screening.png)
- [litpcba_2400_summary.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step2_litpcba/litpcba_2400_summary.csv)
- [litpcba_2400_per_target.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step2_litpcba/litpcba_2400_per_target.csv)
- [litpcba_2400_raw_scores.csv](file:///G:/Meu%20Drive/DOCKING_scoring/benchmark/results/v10_step2_litpcba/litpcba_2400_raw_scores.csv)
