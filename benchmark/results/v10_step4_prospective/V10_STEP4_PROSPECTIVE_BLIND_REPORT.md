# Relatório do Exame Cego Prospectivo Pré-Registrado — `Prospective-2023+` (`N = 120`, Passo 4)

**Status:** Executado **UMA ÚNICA VEZ (single-shot)** conforme o pré-registro travado em [`PROSPECTIVE_V10_PREREGISTRATION.md`](PROSPECTIVE_V10_PREREGISTRATION.md), sem nenhum re-treino, reajuste de limiar ou filtragem post-hoc.  
**Data:** `2026-12-18`  
**Figura principal:** [`v10_step4_prospective_blind.png`](v10_step4_prospective_blind.png)

---

## 1. Sumário Executivo (Resultado Sem Filtro)

O exame cego prospectivo em 120 complexos inéditos pós-2023 (**100% Tier-1 Hard-Novel**: `SeqID < 30%` e `ECFP4 Tanimoto < 0,35` contra todos os 349 complexos de treino+calibração, partindo exclusivamente de confôrmeros `ETKDGv3 + MMFF94s` sem geometria cristalina) revelou **exatamente o que o revisor previu que poderia ocorrer se `PoseBusters-227` superestimasse a generalização prospectiva**:

1. **O salto de `82,4%` no PoseBusters-227 NÃO se repete em alvos realmente inéditos (`Prospective-120`):**  
   Todas as versões caíram cerca de **~34–39 pontos percentuais** frente ao `PoseBusters-227`, convergindo para o mesmo patamar já observado no `Train_V10 OOF` (`~43–51%`):
   - `V0 (Vanilla)`: **`40,0%`** Top-1 ≤ 2,0 Å (`38,3%` PB-Valid & ≤ 2,0 Å)
   - `V9.1 (V4-S1 + V8a)`: **`43,3%`** Top-1 ≤ 2,0 Å (`41,7%` PB-Valid & ≤ 2,0 Å), mais rápido que `V0` (`13,96 s` vs `16,75 s`)
   - `V10-Adaptive (τ_esc = 0,555)`: **`43,3%`** Top-1 ≤ 2,0 Å (**`42,5%`** PB-Valid & ≤ 2,0 Å, `35,56 s`)
   - `V10-AlwaysOn (3 motores)`: **`43,3%`** Top-1 ≤ 2,0 Å (`41,7%` PB-Valid & ≤ 2,0 Å, `67,72 s`)
2. **O re-ranqueador `V10-CrossScoreOnly` empatou em `0` de ganho líquido contra `V9.1` (`+4/-4`, `p = 1,0`)** no `Prospective-120`, embora houvesse espaço teórico no pool (`Oracle 15-poses = 60,0%`, `+16,7 pp`). Ele escolheu `vinardo` (`35,8%` raw) em `80/120` casos contra apenas `29/120` do `v4_s1` (`43,3%` raw).
3. **O roteador compacto `V10-Router-6f` e os ganhos físicos de `V9.1` transferiram bem cegamente:**  
   - Mesmo em 120 proteínas com `<30%` de identidade sequencial, `V10-Router-6f` atingiu **`AUROC = 0,7653` (IC 95%: `[0,6738, 0,8458]`)** — separando **`73,2%`** de acerto no subconjunto não escalonado (`34,2%` dos complexos) contra **`27,8%`** nos escalonados (`65,8%`).
   - `V9.1` reduziu a mediana de RMSD em **`-1,00 Å`** (`3,877 → 2,876 Å`), elevou **`PB-Valid`** (`90,0% → 95,0%`) e foi **mais rápido** que o `V0` (`13,96 s` vs `16,75 s` de mediana; `19,08 s` vs `25,84 s` de média).

---

## 2. Integridade, Cegamento e Auditoria do Conjunto (`Prospective-120`)

Todos os artefatos congelados mantiveram hashes SHA-256 idênticos antes e depois da execução:
- `weights/v10_pool_rescorer.json`: `87632e9f806670c311e9ffb87c47cff2ca03b7001a60abef0503fafe7bc8c4fe`
- `vina_kb_v7/v10_compact_router.json`: `39e0716f99801ff4400d3684f9e86ea30b508810c5515b810f864104682af08a`
- `weights/v22_weights.txt`: `f6b650fa599d74dceac80019f667e6e203f8bf3da68be7c8ef8614a7d49471b1`
- Paridade `v10_compact_router.json` vs `.joblib` nos 120 complexos prospectivos: **`max |Δp| = 5,551 × 10⁻¹⁷`**

Propriedades do manifesto congelado [`prospective_120_manifest.csv`](prospective_120_manifest.csv):
- **Total:** `N = 120` complexos de difração de raios-X (`resolução ≤ 2,2 Å`), **120 UniProts distintos**, `0` sobreposição de PDB ou UniProt com qualquer banco anterior (`Train_V10`, `Bank 1–4`, `PoseBusters-227`, `OOD-47`, `Recent-2024-2025`).
- **Distribuição temporal (`release_date ≥ 2023-01-01`):** `2023`: 54 | `2024`: 49 | `2025+`: 17.
- **Flexibilidade:** `rigid (≤3 rot)`: 54 | `medium (4–7 rot)`: 56 | `flexible (≥8 rot)`: 10.
- **Novidade estrita vs `Train_V10 + Bank 4 (N=349)`:** `max SeqID = 0,2899` (`< 0,30`), `max ECFP4 Tanimoto = 0,3488` (`< 0,35`).
- **Zero vazamento cristalino:** todas as entradas de docking usaram exclusivamente confôrmeros `ETKDGv3 + MMFF94s` (`min raw RMSD inicial = 6,495 Å`), gerados a partir do grafo 2D SMILES.

---

## 3. Tabela Principal Head-to-Head (`Prospective-120`, `N = 120`)

Fonte: [`prospective120_summary.csv`](prospective120_summary.csv) e [`prospective120_per_complex.csv`](prospective120_per_complex.csv).

| Método | Top-1 ≤ 2,0 Å [IC 95% CP] | PB-Valid (%) | PB-Valid & ≤ 2,0 Å [IC 95% CP] | Med. RMSD (IQR) Å | McNemar vs V0 (Top-1 / PB&2A) | McNemar vs V9.1 (Top-1 / PB&2A) | Escalonados (%) | Tempo Med. / Méd. (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0 (Vanilla)** | `40,0%` (`48/120`) `[31,2–49,3]` | `90,0%` | `38,3%` (`46/120`) `[29,6–47,6]` | `3,877` (`1,34–8,08`) | ref | ref | `0,0%` | `16,75 / 25,84` |
| **V9.1 (V4-S1 + V8a)** | `43,3%` (`52/120`) `[34,3–52,7]` | **`95,0%`** | `41,7%` (`50/120`) `[32,7–51,0]` | `2,876` (`1,11–6,97`) | `+8/-4` (`p=0,388`) / `+8/-4` (`p=0,388`) | ref | `0,0%` | **`13,96 / 19,08`** |
| **V10-Adaptive (τ=0,555)** | `43,3%` (`52/120`) `[34,3–52,7]` | **`95,0%`** | **`42,5%`** (`51/120`) `[33,5–51,9]` | **`2,798`** (`1,07–6,27`) | `+8/-4` (`p=0,388`) / `+8/-3` (`p=0,227`) | `+4/-4` (`p=1,0`) / `+4/-3` (`p=1,0`) | `65,8%` | `35,56 / 68,59` |
| **V10-AlwaysOn (3-Eng)** | `43,3%` (`52/120`) `[34,3–52,7]` | **`95,0%`** | `41,7%` (`50/120`) `[32,7–51,0]` | **`2,798`** (`1,14–6,18`) | `+10/-6` (`p=0,455`) / `+9/-5` (`p=0,424`) | `+6/-6` (`p=1,0`) / `+5/-5` (`p=1,0`) | `100,0%` | `67,72 / 94,80` |

*Observação diagnóstica:* No mesmo conjunto de 120 complexos, o **Oracle do pool de 15 poses** (`v4_s1`, `vinardo`, `vinardo_soft` top-5 cada) alcançou **`60,0%`** (`≤ 2,0 Å`), e os motores individuais pré-V8a obtiveram: `v4_s1 = 43,33%`, `vinardo = 35,83%`, `vinardo_soft = 30,83%`.

---

## 4. Estratificação por Flexibilidade, Ano e Desempenho do Roteador

Fonte: [`prospective120_stratified.csv`](prospective120_stratified.csv) e [`prospective120_router_audit.json`](prospective120_router_audit.json).

### 4.1 Estratificação (`Top-1 ≤ 2,0 Å` / `PB-Valid & ≤ 2,0 Å`)

| Dimensão | Subgrupo (`N`) | V0 | V9.1 | V10-Adaptive | V10-AlwaysOn | Escalonado (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Flexibilidade** | `rigid ≤3` (`54`) | `37,0% / 33,3%` | `38,9% / 35,2%` | `40,7% / 38,9%` | **`42,6%` / `38,9%`** | `66,7%` |
| **Flexibilidade** | `medium 4–7` (`56`) | `44,6% / 44,6%` | **`51,8% / 51,8%`** | `48,2% / 48,2%` | `48,2% / 48,2%` | `60,7%` |
| **Flexibilidade** | `flexible ≥8` (`10`) | `30,0% / 30,0%` | `20,0% / 20,0%` | **`30,0% / 30,0%`** | `20,0% / 20,0%` | `90,0%` |
| **Ano PDB** | `2023` (`54`) | `38,9% / 35,2%` | **`48,1% / 44,4%`** | `46,3% / 44,4%` | `46,3% / 42,6%` | `66,7%` |
| **Ano PDB** | `2024` (`49`) | **`38,8% / 38,8%`** | `36,7% / 36,7%` | `36,7% / 36,7%` | `36,7% / 36,7%` | `61,2%` |
| **Ano PDB** | `2025+` (`17`) | `47,1% / 47,1%` | `47,1% / 47,1%` | **`52,9% / 52,9%`** | **`52,9% / 52,9%`** | `76,5%` |

### 4.2 Auditoria do Roteador `V10-Router-6f` no Cego

- **AUROC prospectivo (`p_solv` vs `v4_s1 ≤ 2,0 Å`):** **`0,7653`** (IC 95% bootstrap: **`[0,6738, 0,8458]`**)
- **Subconjunto NÃO escalonado (`p_solv ≥ 0,555`, `N = 41 / 120 = 34,2%`):** **`73,2%`** `V4-S1 Top-1 ≤ 2,0 Å` (`73,2%` em `V9.1`)
- **Subconjunto ESCALONADO (`p_solv < 0,555`, `N = 79 / 120 = 65,8%`):** `27,8%` em `V9.1` e `27,8%` em `V10-AlwaysOn` (sem ganho líquido do re-ranqueador)
- **Economia computacional de `V10-Adaptive` vs `V10-AlwaysOn`:** **`-47,5%` de tempo mediano** (`35,56 s` vs `67,72 s`) e **`-27,6%` de tempo médio** (`68,59 s` vs `94,80 s`), mantendo exatamente a mesma taxa `Top-1 ≤ 2,0 Å` (`43,3%`).

---

## 5. Resposta Direta às 4 Ressalvas do Revisor + `Bank 2-40`

1. **Ressalva 1 (Gap OOF vs PoseBusters e superestimativa prospectiva):**  
   **Confirmado empiricamente.** O desempenho prospectivo real em estruturas pós-2023 inéditas (`SeqID < 30%`, `ECFP4 < 0,35`, partida `ETKDGv3`) ficou em `40,0%` (`V0`) e `43,3%` (`V9.1`/`V10`), praticamente idêntico à taxa base de `V4-S1` no `Train_V10 OOF` (`43,48%`) e quase 39 pontos abaixo de `PoseBusters-227` (`82,4%`). No manuscrito, `PoseBusters-227` deve ser reportado explicitamente como **benchmark de desenvolvimento/regressão**, nunca como estimativa prospectiva.
2. **Ressalva 2 (PoseBusters-227 não é cego; exigência de conjunto prospectivo congelado em tiro único):**  
   **Executado e selado.** `Prospective-120` foi pré-registrado e rodado uma única vez. O resultado expôs antes da submissão que o ganho de `+4,9 pp` (`77,5% → 82,4%`) visto pelo re-ranqueador multi-motor no `PoseBusters-227` **não se manteve** em alvos inéditos pós-2023 (`43,3% vs 43,3%`, `+4/-4`), porque o peso alto em `d_vinardo` (`+0,8265`) puxou `80/120` escolhas para um motor (`vinardo`, `35,8%`) inferior ao `v4_s1` (`43,3%`) fora da distribuição de desenvolvimento.
3. **Ressalva 3 (Proveniência do limiar de escalonamento `τ_esc`):**  
   **Resolvido de forma limpa.** Travamos `τ_esc = 0,555` antes de ver qualquer complexo prospectivo, derivado estritamente por *Conformal Risk Control* (`α = 0,20`) no banco independente `Bank 4 (N = 50)`. Embora no `Prospective-120` a taxa de falha no grupo não escalonado tenha sido `26,8%` (acima dos `20%` nominais de `Bank 4` pelo shift estrutural), o roteador manteve **`AUROC = 0,765`** e **`45,4 pp`** de separação real entre confiança alta (`73,2%`) e baixa (`27,8%`).
4. **Ressalva 4 (`V10-Adaptive` vs `V10-AlwaysOn` como trade-off computacional e `Bank 2-40`):**  
   Confirmado também: `V10-Adaptive` economizou **`47,5%` do tempo mediano** em relação ao `V10-AlwaysOn` sem perder acurácia (`43,3%` vs `43,3%`, `PB&2A` `42,5%` vs `41,7%`). E quanto ao **`Bank 2-40` (`N = 40`)**, no texto do artigo ele deve figurar estritamente como **evidência exploratória** de *apo* cross-docking, sem reivindicação confirmatória de ganho estatístico nem capacidade discriminativa do roteador (`AUROC = 0,5801` operando na prática como `AlwaysOn`).

---

## 6. Recomendações Práticas Antes de Alterar Código ou Submeter

1. **NÃO integrar `V10-CrossScoreOnly` como padrão em `vina_kb_screen.py` nesta forma:** no estado atual, ele gasta `2,5–4,8×` mais CPU que `V9.1` para empatar em `43,3%` no cego (`+4/-4`, `p = 1,0`). Manter **`V9.1` (`--mode auto`)** — que foi **mais rápido que o Vanilla (`13,96 s` vs `16,75 s`)**, reduziu RMSD mediano em `-1,0 Å`, e subiu `PB-Valid` para `95,0%` — é a escolha computacional e cientificamente defensável para o repositório de produção agora.
2. **NUNCA re-treinar ou ajustar limiares olhando o `Prospective-120`:** este conjunto deve permanecer permanentemente selado para preservar a integridade do benchmark.
3. **O que de fato vale publicar como achado honesto (ou melhorar antes de outro ciclo):**
   - `V9.1` melhora velocidade, validade física PoseBusters (`90% → 95%`) e RMSD mediano (`-1,0 Å`), e o roteador compacto de 6 descritores `V10-Router-6f` generaliza cegamente (`AUROC = 0,765` em `<30% SeqID`) para estimar confiabilidade *a priori* do docking.
   - A geração de poses multi-motor eleva o **teto Oracle de `43,3%` para `60,0%` (`+16,7 pp`)**, provando que o gargalo remanescente não é apenas amostragem, mas o **re-ranqueamento fora da distribuição** (*ranking failure*) — uma descoberta negativa/diagnóstica extremamente valiosa para a literatura quando acompanhada deste exame prospectivo cego pré-registrado.
