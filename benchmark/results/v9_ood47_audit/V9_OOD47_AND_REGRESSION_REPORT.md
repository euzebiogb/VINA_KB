# Vina-KB V9 / V9.1 — Multi-Domain Engineering, Zero-Leakage Calibration & Blind OOD-47 Audit

## 1. Resumo das Correções Estruturais (V9 → V9.1)
1. **Pocket-Relative DRO (`vina_src/src/lib/cache.cpp`, `gpu_grid.hip`):** Floor relativo à mediana do bolsão (`bf_floor = max(20.0, median_bf)`), teto conservador `0.30 Å` e clamp no poço atrativo (`0.50 * (e0 + ep)`), preservando paridade CPU/GPU (`-8.4 kcal/mol` em `32MA`).
2. **Termo de Coordenação Metálica (`everything.{h,cpp}`, `hf_scorer.{h,cpp}`, `main.cpp`):** Flag `--metal_coord_grid` e termo `e_metal_coord` (`e_met=` no `REMARK VINA-KB HF`), com peso único escalar `w_metal_coord = 0.25` em [`weights/v22_weights.txt`](../../../weights/v22_weights.txt).
3. **Suporte a Ácidos Nucleicos (`hf_scorer.cpp`, `extract_v7_features.py`):** Aromáticos de purinas/pirimidinas, cargas em fosfatos (`OP1/OP2/O1P/O2P = -0.5`), tipagem XS nucleica e fallback `CA -> C4' -> C4* -> P` na matriz ANM.
4. **Preparação & Validação Física Metais-Safe (`vina_kb_screen.py`, `run_posebusters_v6.py`, `stats_and_pb_eval.py`, `post_opt_softcore.py`):** Protonação `-p 7.4` sem `--partialcharge gasteiger`, mapeamento AD4 seguro de íons cristalográficos (`Sr/Ba -> Ca`, `Cu/Ni/Cd -> Zn`, `K/Na -> Mg`), restauração de B-factors no `.pdbqt`, correção `if not has_3d:`, e isenção física metal–`{N,O,S}` (`1.70–2.65 Å`) no `PB-Valid` e no potencial soft-core `V8a`.
5. **Amostragem Conformacional Context-Aware (`vina_kb_v8/conformer_ensemble.py`):**
   - Macrociclos `10–18m` / `>=19m`: `ETKDGv3(useMacrocycleTorsions=True)` + `MMFF94s`, ranqueados por `score_effective = score_hf + lambda_strain * delta_e_strain` (`lambda_strain = 0.075`).
   - **Correção V9.1 em Amidas de Prolina:** Corrigido o índice do átomo de nitrogênio `[#7;R]` na tupla SMARTS (`a3` no lugar de `a2`) e adicionada rotação explícita de `180°` + minimização MMFF94s quando o embedding inicial amostra apenas *cis* ou apenas *trans* (`K = 2` rotâmeros verificados em captopril e enalaprilato).
6. **Roteador V7 Portátil sem Trava de ABI (`vina_kb_v7/portable_v7.py`, `train_and_eval_v7.py`):**
   - **Correção V9.1 de `RobustScaler`:** Exportação correta de `center_` (`"sc"` / `"scaler"`), eliminando a saturação linear em `V7-Pre` (`LogReg_L2`) sobre complexos de DNA/RNA e atingindo paridade numérica `< 5e-5` contra `scikit-learn` em **todos os 4 submodelos** (`4.99e-05` top1/V7-Pre, `4.77e-05` top1/V7-Online, `4.98e-05` pb_valid/V7-Pre, `4.77e-05` pb_valid/V7-Online).
   - Guardas físicos determinísticos pré-docking (`pre_dock_warnings`: `MACROCYCLE_GE19_OOD`, `HYBRID_NA_METAL`, `BINUCLEAR_METAL`, `HEME_COFACTOR`, `NA_NO_EXPLICIT_WATER`, `HIGH_ROTATABLE_FLEX`, `HIGH_POCKET_BFACTOR`).

---

## 2. Calibração Estritamente Disjunta (`Zero Leakage`) & Não-Regressão `PoseBusters (N = 227)`
- **Conjunto de exclusão programático (`N = 590` PDBs):** 0% de sobreposição com `OOD-47`, `PoseBusters`, `Bank 1`, `Bank 2-40`, `Bank 4` e `Train-Pre2020`.
- **Coorte Disjunta RCSB (`N = 31`):** 15 Metaloproteínas + 10 DNA/RNA + 6 Macrociclos proteicos `10–18m`.
- **`PoseBusters (N = 227)` Cego ([`pb227_v9_regression.json`](./pb227_v9_regression.json)):**
  - **Top-1 ≤ 2.0 Å (`V4-S1 + V8a`, `v22_weights.txt`):** **78.0%** (vs `77.5%` V4/V8)
  - **PB-Valid:** **98.7%** | **PB-Valid & ≤ 2.0 Å:** **77.1%** (vs `76.7%`) | **Mediana RMSD:** **0.834 Å**
  - **`V7-Online` Intractable-Case AUROC:** **0.853** (`alpha=0.15` → `96.3%` de acerto nos aceitos, `0.0%` de vazamento)

---

## 3. Auditoria Cega `OOD-47` (`--mode auto`, SMILES Canônicos 2D)

### Tabela Sumária Antes vs V9.1 (todos os 47 complexos)
| Coorte | N | Antes `V0` ≤2Å | Antes `VKB best` ≤2Å | **V9.1 `auto` ≤2Å** | **V9.1 PB-Valid** | **V9.1 PB-Valid & ≤2Å** | Med. RMSD Antes (`VKB`) → **V9.1** | Sinalizados (`Intractable`/`Macro OOD`) | Aceitos `HIGH_CONF` (Acc%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ECA_7` | 7 | 0.0% | 0.0% | **85.7% (6/7)** | 100.0% | **85.7%** | 7.916 → **1.017 Å** | 1 | 1 (100.0%) |
| `Metals_10` | 10 | 40.0% | 40.0% | **60.0% (6/10)** | 100.0% | **60.0%** | 3.256 → **1.586 Å** | 5 | 5 (60.0%) |
| `DNA_10` | 10 | 0.0% | 0.0% | **10.0% (1/10)** | 100.0% | **10.0%** | 5.955 → 6.488 Å | **6** | 4 (25.0%) |
| `RNA_10` | 10 | 40.0% | 10.0% | **40.0% (4/10)** | 90.0% | **30.0%** | 5.659 → **3.439 Å** | **2** | 7 (42.9%) |
| `Macrocycles_10` | 10 | 20.0% | 20.0% | 20.0% (2/10) | 100.0% | 20.0% | 7.040 → **5.960 Å** | **7** | 1 (100.0%) |
| **`OOD-47 Total`** | **47** | **21.3%** | **14.9%** | **40.4% (19/47)** | **97.9%** | **38.3%** | **5.321 → 3.718 Å** | **21** | **18 (50.0%)** |

### Principais Achados na Reauditoria V9.1
- **Salto na ECA Humana (`0.0% → 85.7%`):** Com os rotâmeros explícitos *cis*/*trans* de amida de prolina, `1UZE_enalaprilat` caiu de `8.238 Å` para **`0.867 Å`** e `9QAN_ramiprilat` caiu de `7.916 Å` para **`0.958 Å`**, somando-se a `1O86` (`1.017 Å`), `1UZF` (`1.663 Å`), `4C2P` (`1.093 Å`) e `9SS9` (`0.869 Å`). Apenas `7Z70_fosinoprilat` (`10.705 Å`) permaneceu sem solução.
- **Restauração da Detecção de `Intractable Cases` em Ácidos Nucleicos:** Após a exportação correta do `RobustScaler` em `V7-Pre`, `DNA_10` passou de `0/10` para **`6/10`** casos difíceis sinalizados como `WARNING_INTRACTABLE` (ex.: `8BNA` `12.098 Å`, `121D` `6.013 Å`, `1D64` `6.963 Å`, `2DND` `12.491 Å`) e `RNA_10` passou para **`2/10`** (`1J7T`, `2GDI`).
- **Fronteiras em aberto:** `4EXS` (NDM-1 `2xZn`, `4.822 Å`), `1PHG` (P450 Heme `Fe`, `4.484 Å`), sulcos menores de DNA longos sem águas explícitas e macrociclos `>= 19m` (corretamente bloqueados por `WARNING_MACROCYCLE_OOD`).
