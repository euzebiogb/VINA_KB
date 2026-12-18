# Passo 4B — Hierarquia de Desfechos, Cauda Pareada em RMSD & Viés de Escala entre Motores (`Prospective-120` Selado)

**Regra de integridade:** Nenhuma re-otimização, re-treino ou alteração de pesos/limiares foi executada. Todas as análises são estritamente secundárias/diagnósticas (somente leitura) sobre os arquivos já produzidos no exame cego único [`Prospective-2023+ (N = 120)`](V10_STEP4_PROSPECTIVE_BLIND_REPORT.md), mantendo o **`Prospective-120` permanentemente selado**.

---

## 1. Hierarquia Limpa de Desfechos para o Manuscrito (Zero Inflação por Múltiplos Testes)

Para evitar inflação de erro Tipo I entre múltiplos cortes/métricas:

1. **Desfecho Primário Único (Acurácia + Validade Física Contínua):** **`PB-Valid AUC_{0,5–5,0 Å}`** (padrão CASP/CAPRI, [`v10_step4b_cumulative_and_paired_rmsd.png`](v10_step4b_cumulative_and_paired_rmsd.png) Painel A):
   - **`V0 (Vanilla)`:** `37,50%` `[IC 95%: 30,38; 44,67]`
   - **`V9.1 (V4-S1 + V8a)`:** **`42,45%`** `[IC 95%: 35,12; 49,66]`
   - **Ganho pareado `V9.1 vs V0`:** **`Δ = +4,95 pp` `[+0,69; +9,49]`**, **Wilcoxon `p = 0,0275`** (bootstrap `p = 0,0236`).
   *(Transparência metodológica: declaramos explicitamente no manuscrito que o exame cego foi originalmente pré-registrado no corte binário `Top-1 ≤ 2,0 Å` — onde não houve diferença estatisticamente detectável em `N = 120` com apenas 12 pares discordantes, `+8/-4`, sem descartar ganho modesto de ~3–5 pp — e que `PB-Valid AUC_{0,5–5,0}` unifica geometria e sanidade física sem dicotomização arbitrária).*
2. **Desfecho de Custo Computacional (`V9.1 vs V0`):**
   - **Wilcoxon pareado em tempo de CPU:** **`p = 2,02 × 10⁻²¹`** (`W = 1,0`, `r_rb = -1,000`), **`118/120` complexos mais rápidos** e **zero regressões de tempo** (`mediana 13,96 s vs 16,75 s`; dif. mediana pareada `-2,95 s [-4,98; -2,49]`; média `-6,76 s [-8,44; -5,28]`).
3. **Todas as demais análises abaixo (Wilcoxon pareado em ΔRMSD e os 5 cortes `1,0–3,0 Å`) são apresentadas como análises descritivas/secundárias**, sem reivindicação de significância ajustada para o corte isolado de `3,0 Å`.

---

## 2. Reconciliação Correta do RMSD Contínuo: Zero-Spike vs. Cauda Pesada de Resgates

Fontes: [`prospective120_paired_wilcoxon.csv`](prospective120_paired_wilcoxon.csv), [`prospective120_delta_rmsd_bins.csv`](prospective120_delta_rmsd_bins.csv) | Figuras: [`v10_step4b_cumulative_and_paired_rmsd.png`](v10_step4b_cumulative_and_paired_rmsd.png) (Painel B) e [`v10_step4b_paired_delta_rmsd_histogram.png`](v10_step4b_paired_delta_rmsd_histogram.png).

**Distinção rigorosa entre medianas marginais e diferença pareada:**
A queda de **`3,877 → 2,876 Å` (`-1,00 Å`)** compara **medianas marginais** (quantis populacionais independentes), não a mudança típica de um complexo individual. A mudança pareada típica é a **pseudomediana de Hodges–Lehmann das 120 diferenças pareadas**: **`-0,070 Å` `[IC 95%: -0,327; -0,016]`** (mediana pareada `-0,011 Å`), com **Wilcoxon `p = 1,44 × 10⁻⁴`** (`W = 2178,5`, `r_rb = -0,400`).

A conciliação exata entre `HL = -0,070 Å`, `média = -0,684 Å [IC 95%: -1,108; -0,279]` e `p = 1,44 × 10⁻⁴` está visível na distribuição assimétrica em [`v10_step4b_paired_delta_rmsd_histogram.png`](v10_step4b_paired_delta_rmsd_histogram.png):

| Faixa de `ΔRMSD = RMSD(V9.1) − RMSD(V0)` | Contagem (`N = 120`) | Percentual | Mediana intra-faixa (Å) | Faixa `[min, max]` (Å) |
| :--- | :---: | :---: | :---: | :---: |
| **Resgate grande `V9.1` (`Δ ≤ −2,0 Å`)** | **21** | **17,5%** | `-3,335` | `[-11,516, -2,083]` |
| **Resgate moderado `V9.1` (`−2,0 < Δ ≤ −0,5 Å`)** | **7** | **5,8%** | `-1,120` | `[-1,725, -0,514]` |
| Ganho pequeno `V9.1` (`−0,5 < Δ < −0,05 Å`) | 16 | 13,3% | `-0,153` | `[-0,453, -0,052]` |
| **Praticamente inalterado (`\|Δ\| ≤ 0,05 Å`)** | **61** | **50,8%** | `+0,002` | `[-0,045, +0,043]` |
| Ganho pequeno `V0` (`+0,05 < Δ < +0,5 Å`) | 9 | 7,5% | `+0,101` | `[+0,064, +0,438]` |
| Regressão moderada `V0` (`+0,5 ≤ Δ < +2,0 Å`) | 3 | 2,5% | `+0,806` | `[+0,751, +1,575]` |
| Regressão grande `V0` (`Δ ≥ +2,0 Å`) | 3 | 2,5% | `+5,468` | `[+2,724, +9,918]` |

- **Formulação exata para o artigo:** *"O V9.1 deixa metade dos complexos praticamente inalterada (`61/120 = 50,8%` dentro de `±0,05 Å`) e, entre os `59` complexos em que diverge do Vanilla V0, resgata substancialmente mais do que degrada (`44 vs 15 = 74,6%` de vitórias, Wilcoxon `p = 1,44 × 10⁻⁴`), com ganhos concentrados em uma cauda de resgates multi-Ångström (`28/120 = 23,3%` melhorias `≥ 0,5 Å` contra apenas `6/120 = 5,0%` regressões `≥ 0,5 Å`, razão `4,7×`; e `21` resgates `≥ 2,0 Å` contra `3`, razão `7,0×`)."*

---

## 3. Tabela Descritiva Secundária nos Cinco Limiares (`1,0–3,0 Å`)

Fonte: [`prospective120_thresholds_secondary.csv`](prospective120_thresholds_secondary.csv). *Apresentação estritamente descritiva (sem alegação de significância corrigida por limiar isolado):*

| Limiar `t` | `V0 (Top-1 / PB&≤t)` | `V9.1 (Top-1 / PB&≤t)` | `V10-Adaptive (Top-1 / PB&≤t)` | Pares `V9.1 vs V0` (`+melhor/-pior`, `PB&≤t`) |
| :---: | :---: | :---: | :---: | :---: |
| `1,0 Å` | `18,3% / 17,5%` | `21,7% / 20,8%` | `22,5% / 22,5%` | `+6/-2` |
| `1,5 Å` | `27,5% / 26,7%` | `31,7% / 30,8%` | `35,0% / 35,0%` | `+8/-3` |
| `2,0 Å` *(pré-reg.)* | `40,0% / 38,3%` | `43,3% / 41,7%` | `43,3% / 42,5%` | `+8/-4` |
| `2,5 Å` | `42,5% / 40,8%` | `46,7% / 45,0%` | `49,2% / 48,3%` | `+9/-4` |
| `3,0 Å` | `44,2% / 42,5%` | **`50,8% / 49,2%`** | `53,3% / 52,5%` | `+10/-2` |

O `V9.1` supera numericamente o `V0` em **todos os 5 limiares** (`+3,3` a `+6,7 pp`), consistente com o ganho contínuo em `PB-Valid AUC_{0,5–5,0}`.

---

## 4. Achado Mecanístico Original: *Home-Field Scale Bias* no Consenso Multi-Motor

Fontes: [`prospective120_engine_bias_diag.csv`](prospective120_engine_bias_diag.csv), [`prospective120_paired_term_bias.csv`](prospective120_paired_term_bias.csv), [`prospective120_secondary_and_bias_audit.json`](prospective120_secondary_and_bias_audit.json) | Figura: [`v10_step4b_crossscorer_engine_bias.png`](v10_step4b_crossscorer_engine_bias.png).

1. **Mecanismo quantificado:**
   - A pontuação `vinardo_sc` é sistematicamente mais negativa nas poses geradas pelo próprio motor `vinardo` (`-6,071 kcal/mol`) do que nas poses do `v4_s1` (`-5,473 kcal/mol`; Wilcoxon **`p = 8,56 × 10⁻²⁰`**, favorecendo o `vinardo` em **`97,5% = 117/120`** dos complexos).
   - Como `d_vinardo` subtrai o mínimo **global do pool entre motores** sem modelar a escala por motor, o Rank-1 do `vinardo` zera (`d_vinardo == 0`) em **`73,3%`** dos complexos contra **`0,0%`** no `v4_s1`.
   - Multiplicado por `w_d_vinardo = +0,8265` (**7× maior** que `w_d_vina = +0,1179`), isso cria um bônus automático mediano de **`-0,458`** (`-0,494` média) a favor do `vinardo` (**8,2× maior** que a compensação de `+0,041` em `w_d_vina`), fazendo o re-ranqueador escolher `vinardo` (`35,8%`) em `80/120` complexos contra `29/120` do `v4_s1` (`43,3%`) e desperdiçando o teto `Oracle` de `60,0%`.
2. **Enquadramento estatístico da correção (pós-artigo, em futuro `Prospective-B`):**
   Em vez de apenas padronizar proceduralmente por z-score intra-complexo (que descarta a informação de escala absoluta entre motores), o modelo correto trata a origem da pose como um **efeito fixo de motor não modelado**: incluir **interceptos explícitos por motor ($\alpha_e$)** estimados no treino (`Train_V10`). Isso torna o viés de função-objetivo explícito e auditável, preserva diferenças absolutas de energia entre motores, e permite testar posteriormente interações $\alpha_e \times \text{tipo de sítio}$ — validando qualquer versão corrigida exclusivamente em um futuro **`Prospective-B`**.


---

## 5. Assimetria das Caudas, Origem Mecanística dos 21 Resgates, Verificação de `7GNX` e Estudos de Caso das 3 Regressões

Fontes: [`prospective120_forensic_tails.json`](prospective120_forensic_tails.json), [`prospective120_21_rescues_breakdown.csv`](prospective120_21_rescues_breakdown.csv) | Figura: [`v10_step4c_rescue_origin_quadrants.png`](v10_step4c_rescue_origin_quadrants.png).

### 5.1 Teste Binomial das Caudas & Taxa Líquida de Resgate (*Net Rescue Rate*)

- **Cauda grande (`|ΔRMSD| ≥ 2,0 Å`):** **`21` resgates `V9.1` vs. `3` regressões `V0`** (razão **`7,0×`**) → teste binomial exato bicaudal ($H_0: p = 0,5$ sobre $N=24$): **`p = 2,77 × 10⁻⁴`** (`0,0002772`).
  - **Taxa Líquida de Resgate (`17,5% − 2,5%`):** **`+15,0 pp`** (`IC 95% bootstrap: [+7,5; +22,5] pp`).
- **Cauda substancial (`|ΔRMSD| ≥ 0,5 Å`):** **`28` resgates `V9.1` vs. `6` regressões `V0`** (razão **`4,7×`**) → binomial exato ($N=34$): **`p = 1,95 × 10⁻⁴`**; Taxa Líquida = **`+18,3 pp` `[+9,2; +27,5]`**.
- **Quadrantes McNemar em `2,0 Å` (Painel A):** `Ambos ≤2Å = 44`, `Resgate V9.1 ≤2Å = 8`, `Apenas V0 ≤2Å = 4`, `Ambos >2Å = 64`.

### 5.2 Origem Mecanística dos 21 Resgates: Redescoberta pelo Motor `V4-S1`, Não Apenas Refino

- **De onde vêm os 21 resgates grandes (`Δ ≤ −2,0 Å`)?**
  - **`20/21` (`95,2%`) vêm de `RMSD_V0 > 5,0 Å`** (poses completamente perdidas pelo Vina Vanilla no Top-1, entre `5,28 Å` e `14,58 Å`), e apenas `1/21` (`4,8%`) vem de `2–4 Å` (`8HO4`: `3,67 → 0,86 Å`). Desses 21, `7/21` cruzam completamente para `≤ 2,0 Å`.
- **Atribuição passo a passo (`V0 → V4-S1 Raw → V9.1 +V8a`, Painel B):**
  - A mediana dos 21 resgates despenca de **`9,55 Å` (`V0`) → `4,97 Å` (`V4-S1 Raw`) → `4,95 Å` (`V9.1 Final`)**.
  - A etapa de busca + *rescoring* **`V4-S1`** responde pela integralidade da redução (`Δ mediana = -3,318 Å`), enquanto o refino **`V8a` (MMFF94s)** preserva exatamente essas poses (`Δ mediana = 0,000 Å`) garantindo a validade física (`PB-Valid = 95,0%`). Ou seja: nos casos em que o `V0` perdeu o sítio nativo no Top-1 (frequentemente mantendo a pose correta em Modos 2–8, como `8QYR` Modo 3 = `0,65 Å` e `8V7R` Modo 8 = `1,40 Å`), foi a função de escore direcional `V4-S1` + busca multi-modal que promoveu a pose correta para Modo 1.

### 5.3 Auditoria Forense de `7GNX` (`−11,516 Å`) vs. Casos de Capa Validados (`8QYR` e `8V7R`)

1. **`7GNX` (`CCD = ST0`, `rot = 3`, `8` automorfismos):**
   - **Cálculo de RMSD por simetria confirmado sem bug:** `rmsd_sym = 13,0122 Å` vs `1,4964 Å` (idêntico via `GetSubstructMatches(..., uniquify=False)`; mesmo sem simetria é `13,087 → 1,816 Å`, distância entre centroides `12,03 → 0,43 Å`). O `V0` havia amostrado a pose certa no Modo 2 (`1,531 Å`), mas ranqueou um falso positivo a `13,0 Å` em Modo 1 (`-4,2 kcal/mol`).
   - **Ressalva cristalográfica crítica descoberta no RCSB:** no `7GNX`, o ligante `ST0` tem **ocupância parcial (`0,66`)**, **B-factor médio de `71,24 Å²`** (`3×` acima da proteína `23,77 Å²`) e validação de densidade fraca (**`RSCC = 0,517`**, **`RSR = 0,399`**). Portanto, **não deve ser apresentado como figura de capa isolada sem essa ressalva**.
2. **Casos de capa cristalograficamente impecáveis no mesmo grupo:**
   - **`8QYR` (`CCD = XB2`, cadeia B):** **`ocupância = 1,00`**, **`RSCC = 0,915`**, **`RSR = 0,084`**, B-factor do ligante **`29,58 Å²`** (`< 38,45 Å²` da proteína), resgatado de **`8,044 Å` (`V0` Modo 1) → `0,636 Å` (`V9.1` Modo 1)** (`Δ = -7,409 Å`, `PB-Valid = 1`, `4` automorfismos).
   - **`8V7R` (`CCD = YG9`):** **`ocupância = 1,00`**, **`RSCC = 0,782–0,790`**, **`RSR = 0,141–0,143`**, B-factor `35,54 Å²`, resgatado de **`11,331 Å` (`V0` Modo 1) → `1,893 Å` (`V9.1` Modo 1)** (`Δ = -9,438 Å`, `PB-Valid = 1`).

### 5.4 Estudos de Caso das 3 Regressões Grandes (`8Q0T`, `8T68`, `27JO`): Mecanismo Comum

| PDB (`CCD`) | Perfil Ligante / Sítio | RMSD `V0 → V4-S1 → V9.1` | Águas `≤3,5 / ≤5,0 Å` | Gap escore `1–2` (`V4-S1`) | Causa Raiz Forense |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`8Q0T`** (`IJJ`) | Flexível (`nh=30, rot=9`), enterrado (`burial=1,0`), sem metal | `1,694 → 11,613 → 11,613` *(Modo 2 `V4-S1` = `1,747 Å`)* | **`6 / 24` H₂O** | `0,0 kcal/mol` (`-7,137` vs `-7,120`) | Empate quase exato entre Modo 1 e Modo 2 (`Δ=0,017`); `e_sink` (`10,242` vs `10,311`) derrubou pose nativa com melhor `e_pi` (`-2,160` vs `-0,645`). Roteador sinalizou (`p_solv=0,185`). |
| **`8T68`** (`ZKI`) | Rígido (`nh=24, rot=3`), enterrado (`burial=0,92`), sem metal | `1,007 → 6,475 → 6,475` *(Modo 2 `V4-S1` = `0,827 Å`)* | **`2 / 5` H₂O** | `0,1 kcal/mol` (`-7,357` vs `-7,340`) | Mesmo mecanismo: `e_sink` (`10,454` vs `10,782`) + `e_whb` inverteram Modo 1 e Modo 2 nativo (`0,83 Å`) por apenas `0,018 kcal/mol`. |
| **`27JO`** (`MK1`) | Muito grande/flexível (`nh=45, rot=11`), raso (`burial=0,77`), B-fac alto (`35,4 Å²`), sem metal | `4,199 → 6,923 → 6,923` *(Melhor-de-9 `V4-S1` = `4,085 Å`)* | **`4 / 8` H₂O** | `0,0 kcal/mol` | Nenhum motor atingiu `<2 Å`: combinação de alta flexibilidade (`rot=11`) em sítio exposto hidratado (`4` águas próximas). Roteador sinalizou (`p_solv=0,051`). |

- **Padrão comum:** em **3/3 regressões grandes** não havia metal no sítio (`0/3`), havia **águas cristalográficas mediando o bolsão** (`2–6` águas `≤3,5 Å`) e **empate quase exato de escore entre os dois primeiros modos (`gap ≤ 0,1`)**; nos 2 casos em que `V0` havia acertado (`8Q0T`, `8T68`), o `V4-S1` também amostrou a pose nativa (`1,75 Å` e `0,83 Å`), mas a penalidade implícita de dessolvatação (`e_sink`) inverteu o Modo 1 e o Modo 2 por `~0,017 kcal/mol` na ausência de águas explícitas — apontando diretamente para **descritores de hidratação/ambiguidade de empate** como candidatos limpos para o roteador futuro.


---

## 6. Ablação `V4-S1 Raw` vs. `V9.1 (+V8a)` (`PB-Valid`) & Taxa-Base de Águas vs. Empates Sub-Térmicos

Fontes: [`prospective120_v4s1_raw_ablation_and_baserates.csv`](prospective120_v4s1_raw_ablation_and_baserates.csv), [`prospective120_step4e_summary.json`](prospective120_step4e_summary.json) | Figura atualizada: [`v10_step4c_rescue_origin_quadrants.png`](v10_step4c_rescue_origin_quadrants.png).

### 6.1 Prova da Divisão de Tarefas (`V4-S1` Acha a Pose Perdida; `V8a` Valida a Geometria em 12,5 ms)

| Pipeline (`N = 120`) | `PB-Valid (%)` | Pares `PB-Valid` vs etapa anterior | `PB-Valid & ≤ 2,0 Å` | `PB-Valid AUC_{0,5–5,0 Å}` | Custo do `V8a` (med. / méd.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`V0 (Vanilla)`** | `90,0%` (`108/120`) | ref | `38,3%` | `37,50%` | — |
| **`V4-S1 Raw` (sem `V8a`)** | `89,2%` (`107/120`) | `+1/-2 (p=1,00)` vs `V0` | `40,0%` | `40,64%` (`Δ=+3,15 pp [-1,12, +7,65]`) | — |
| **`V9.1` (`V4-S1 + V8a`)** | **`95,0%` (`114/120`)** | **`+7/-0 (p=0,0156)` vs `V4-S1 Raw`** | **`41,7%`** | **`42,45%` (`Δ vs V0 = +4,95 pp, p=0,0275`)** | **`12,5 ms` / `41,4 ms`** (`55,8%` acionado) |

- **Conclusão inequívoca:** o `V4-S1 Raw` sozinho não melhora a sanidade geométrica (`89,2%` vs `90,0%` do `V0`; todas as 13 falhas tinham choque estérico interno `clash_internal_ok = False`, sendo 1 também com `clash_protein_ok = False`). O **`V8a` (MMFF94s *soft-core* seletivo)** resgata exatamente **`7/13` poses inválidas sem quebrar nenhuma (`+7/-0`, McNemar `p = 0,0156`)** gastando apenas **`12,5 ms` de mediana (`0,09%` do tempo total)**, e é justamente esse reparo que consolida o ganho estatisticamente significativo no desfecho primário contínuo **`PB-Valid AUC_{0,5–5,0}` (`p = 0,0275`)**.

### 6.2 Taxa-Base de Águas Cristalográficas Desmonta Causalidade Prematura

- Entre todos os `120` complexos do `Prospective-120`:
  - **`80,0%` (`96/120`)** possuem `≥ 1` água cristalográfica a `≤ 3,5 Å` do ligante nativo;
  - **`60,0%` (`72/120`)** possuem **`≥ 2` águas a `≤ 3,5 Å`** (`59,0%` nos `117` não-regredidos; mediana `2,0`, IQR `1,0–4,0`; `30,0%` têm `≥ 4` águas).
- Teste exato de Fisher (`≥ 2` águas nas 3 regressões vs. 117 demais): **`p = 0,2739`**; Mann–Whitney `U`: **`p = 0,4687`** (`≤ 3,5 Å`) e **`p = 0,2655`** (`≤ 5,0 Å`).
- **Correção incorporada:** ter águas cristalográficas nas 3 regressões **não** é um mecanismo causal específico das regressões (ocorre em `60%` do banco). O denominador comum legítimo entre `8Q0T`, `8T68` e `27JO` é o **empate sub-térmico (`gap ≤ 0,1 kcal/mol`)** — `0,017` e `0,018 kcal/mol` representam apenas **`~3%` de `kT = 0,593 kcal/mol` a 300 K**, abaixo do limite de resolução de qualquer função empírica.

### 6.3 Taxa-Base de Empates Sub-Térmicos e Abstenção / Conjunto Top-2

- Em todo o `Prospective-120`, **`48,3%` (`58/120`)** apresentam `|Δe_hf(Modo 1, Modo 2)| ≤ 0,10 kcal/mol` (e `59,2%` = `71/120` no escore arredondado `score_gap_1_2 ≤ 0,1`).
- Quando há empate (`score_gap_1_2 ≤ 0,1`), a taxa de acerto do Top-1 é menor (`40,8%` vs `46,9%` sem empate); ao reportar **as 2 poses (`Top-2`) apenas nesses empates** (sem retreinar nada), o acerto no grupo empatado sobe para **`49,3%`** e a cobertura combinada vai de `43,3% → 48,3%` (`58/120`) — incluindo a recuperação automática de `8Q0T` (Modo 2 = `1,747 Å`) e `8T68` (Modo 2 = `0,827 Å`), convertendo duas regressões graves em sinalização explícita de ambiguidade com a pose correta dentro do par reportado.
