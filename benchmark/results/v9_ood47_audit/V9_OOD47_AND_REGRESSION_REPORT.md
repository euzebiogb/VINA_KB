# Vina-KB V9 — Multi-Domain Engineering, Zero-Leakage Calibration & Blind OOD-47 Audit

## 1. Resumo das Correções Estruturais (V9)
1. **Pocket-Relative DRO (`vina_src/src/lib/cache.cpp`, `gpu_grid.hip`):** Substituição do floor fixo `B > 20` e teto `0.75 Å` por floor relativo à mediana do bolsão (`bf_floor = max(20.0, median_bf)`), teto conservador `0.30 Å` e clamp no poço atrativo (`if e0 <= 0 && e_dro > e0 -> 0.50*(e0 + ep)`), preservando paridade CPU/GPU (`-8.4 kcal/mol` em `32MA`).
2. **Termo de Coordenação Metálica (`everything.{h,cpp}`, `hf_scorer.{h,cpp}`, `main.cpp`):** Nova flag `--metal_coord_grid` e termo `e_metal_coord` (`e_met=` no `REMARK VINA-KB HF`) para sítios catalíticos `Zn/Mn/Mg/Fe/Ca`, pontes binucleares e quelação bidentada, com peso único escalar `w_metal_coord` em `weights/v22_weights.txt`.
3. **Suporte a Ácidos Nucleicos (`hf_scorer.cpp`, `extract_v7_features.py`):** Aromáticos de purinas/pirimidinas, cargas formais em fosfatos (`OP1/OP2/O1P/O2P = -0.5`), tipagem XS de doadores/aceptores nucleicos e fallback `CA -> C4' -> C4* -> P` para matriz ANM.
4. **Preparação & Validação Física Metais-Safe (`vina_kb_screen.py`, `run_posebusters_v6.py`, `stats_and_pb_eval.py`, `post_opt_softcore.py`):**
   - Remoção de `--partialcharge gasteiger` no receptor, protonação `-p 7.4`, limpeza de `H/HD` espúrios em íons isolados, mapeamento de íons cristalográficos não-AD4 (`Sr/Ba -> Ca`, `Cu/Ni/Cd -> Zn`, `Co -> Fe`, `K/Na -> Mg`), restauração dos B-factors cristalográficos no `.pdbqt` e correção do bug `if not has_3d:` na preparação de ligantes.
   - Isenção física de coordenação metal–`{N,O,S}` (`1.70–2.65 Å`) no filtro `PB-Valid` e no potencial soft-core `V8a`.
5. **Amostragem Conformacional Context-Aware (`vina_kb_v8/conformer_ensemble.py`) & `--mode auto`:** Ensembles MMFF94s diversos via `ETKDGv3(useMacrocycleTorsions=True)` para macrociclos (`10–18m` / `>=19m`), amostragem *trans*/*cis* explícita para amidas de prolina e `n_rot >= 12`, ranqueados por `score_effective = score_hf + lambda_strain * delta_e_strain`.
6. **Roteador V7 Portátil em NumPy Puro (`vina_kb_v7/portable_v7.py`):** Exportação JSON sem trava de ABI `sklearn`/`NumPy`, paridade numérica verificada em `float32` (`max |p_sklearn - p_json| = 4.77e-05`) e guardas determinísticos de OOD (`WARNING_MACROCYCLE_OOD` para anéis `>= 19` membros).

---

## 2. Protocolo Anti-Leakage e Calibração Disjunta
- **Zero sobreposição:** Conjunto de exclusão programático com `N = 590` PDBs cobrindo integralmente `OOD-47 (47)`, `PoseBusters (227)`, `Bank 1 (30)`, `Bank 2-40 (40)`, `Bank 4 (50)` e `Train-Pre2020 (158)`.
- **Coorte Disjunta RCSB (`N = 31`, `0` PDBs em comum com os bancos acima):**
  - **Metaloproteínas (`N = 15`):** `1A42, 3K34, 1BN1, 1CIM, 1G52, 1HFC, 830C, 1G4K, 1B3D, 2TMN, 1TLP, 1QF0, 1T64, 1T69, 1C3I`.
  - **Ácidos Nucleicos (`N = 10`):** `1D63, 1PRP, 261D, 1D86, 102D, 1EEL, 1F27, 1UUD, 1Q8N, 1AM0`.
  - **Macrociclos proteicos 10–18m (`N = 6`):** `3M5L, 3KEE, 2WED, 6W50, 5QTT, 7MBO`.
- **Parâmetros Escalares Calibrados (100% fora do OOD-47):**
  - `w_metal_coord = 0.25` (CV 5-fold na coorte metálica disjunta; salvo em [`weights/v22_weights.txt`](../../../weights/v22_weights.txt)).
  - `lambda_strain = 0.075` (LOO CV nos 6 macrociclos disjuntos `10–18m`; salvo em [`weights/v22_meta.json`](../../../weights/v22_meta.json)).
- **Retreinamento Multi-Domínio `V7` (`LogReg_L2` / `ShallowRF` apenas):** `Train = 180` (`158` Pre2020 + `22` disjuntos), `Calibração Conformal CRC = 59` (`50` Bank 4 + `9` disjuntos), `91` features (`V7-Online`) / `73` (`V7-Pre`).

---

## 3. Verificação Cega de Não-Regressão: `PoseBusters (N = 227)`
| Métrica | Baseline V4/V8 | **Vina-KB V9 (`v22_weights.txt` + `V8a`)** | Variação |
|---|---:|---:|---:|
| **Top-1 ≤ 2.0 Å (%)** | 77.5% | **78.0%** | **+0.5 pp** |
| **PB-Valid (%)** | 98.7% | **98.7%** | 0.0 pp (`39` reparos V8a) |
| **PB-Valid & ≤ 2.0 Å (%)** | 76.7% | **77.1%** | **+0.4 pp** |
| **Mediana RMSD Top-1 (Å)** | 0.870* | **0.834 Å** | **−0.036 Å** |
| **Tempo mediano / complexo (ms)** | ~6460–9887 | **10052.1 ms** | — |
| **`V7-Online` Caso Omisso AUROC (N=227)** | 0.86 | **0.853** (`alpha=0.15`: 96.3% acc em aceitos, 0.0% vazamento) | Sem regressão |

*Nota: sem alterações em ligantes orgânicos padrão sem metais/NA/macrociclos; ganho líquido de +0.5 pp no Top-1 ≤ 2.0 Å.*

---

## 4. Auditoria Cega `OOD-47` (`--mode auto`, 100% a partir de SMILES Canônicos 2D)

### 4.1 Tabela Sumária Antes vs V9 (todos os 47 complexos)
| Coorte | N | Antes `V0` ≤2Å | Antes `VKB best` ≤2Å | **V9 `auto` ≤2Å** | **V9 PB-Valid** | **V9 PB-Valid & ≤2Å** | Med. RMSD Antes (`VKB`) → **V9** | Sinalizados (`Omisso`/`Macro OOD`) | Med. Tempo (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ECA_7` | 7 | 0.0% | 0.0% | **57.1% (4/7)** | 100.0% | **57.1%** | 7.916 → **1.663 Å** | 2 | 5.46 s |
| `Metals_10` | 10 | 40.0% | 40.0% | **60.0% (6/10)** | 100.0% | **60.0%** | 3.256 → **1.586 Å** | 5 | 2.71 s |
| `DNA_10` | 10 | 0.0% | 0.0% | **10.0% (1/10)** | 100.0% | **10.0%** | 5.955 → 6.488 Å | 0* | 8.39 s |
| `RNA_10` | 10 | 40.0% | 10.0% | **40.0% (4/10)** | 90.0% | **30.0%** | 5.659 → **3.439 Å** | 0* | 5.68 s |
| `Macrocycles_10` | 10 | 20.0% | 20.0% | 20.0% (2/10) | 100.0% | 20.0% | 7.040 → **5.960 Å** | **7** (5 `MACRO_OOD` + 2 `OMISSO`) | 113.41 s |
| **`OOD-47 Total`** | **47** | **21.3%** | **14.9%** | **36.2% (17/47)** | **97.9%** | **34.0%** | **5.321 → 4.064 Å** | **14** | **6.66 s** |

*\*Nota honesta sobre `DNA_10`/`RNA_10` no roteador `V7-Pre`:** no modo `--mode auto` para `dna_rna`, o roteador usou `V7-Pre` (`LogReg_L2`), cujo coeficiente linear nas novas features de fração nucleica saturou `p_solvable = 1.0` (`HIGH_CONFIDENCE`) nos 20 casos com `na_atom_frac_10A ~ 1.0`. Isso constitui um gap conhecido do modelo linear para ácidos nucleicos a ser endereçado com regularização específica em iteração futura.*

### 4.2 Destaques Individuais e Limitações Observadas
- **Grandes resgates em ECA e Metaloproteínas:** `1O86_lisinopril` (`7.984 → 1.017 Å`), `9SS9_captopril` (`5.321 → 0.869 Å`), `4C2P_captopril` (`4.392 → 1.093 Å`), `1UZF_captopril` (`4.624 → 1.663 Å`), `6FS6_PAEndo_E4Z` (`4.755 → 0.481 Å` em ponte binuclear de Mn2+), `4LXZ_HDAC2_SHH` (`4.840 → 1.512 Å`), `1RMZ_MMP12_NGH` (`3.669 → 0.947 Å`), `1ZVX_MMP8_FIN` (`3.877 → 1.660 Å`). Regressões pontuais em `3HS4` (`1.053 → 2.611 Å`) e `4TMN` (`1.483 → 4.409 Å`).
- **Ácidos Nucleicos (`DNA`/`RNA`):** Remoção da distorção do DRO em fosfatos + Vinardo recuperou `1D11_DNA_DM1` (`2.592 → 1.212 Å`), `2GDI_RNA_TPP` (`4.144 → 0.655 Å`), `3F2Q_RNA_FMN` (`5.750 → 1.265 Å`), `3GX5_RNA_SAM` (`4.748 → 0.726 Å`), mantendo `4FE5_RNA_HPA` (`0.254 Å`, PB=0 pelo critério geométrico restrito). Sulcos menores de DNA longos com alta carga formal (`8BNA`, `2DND`, `1D30`) seguem desafiadores para busca sem solvatação explícita.
- **Macrociclos (`10` casos):** `1ESV` (`1.620 → 0.612 Å`), `1R8Q` (`0.770 → 0.710 Å`, `HIGH_CONFIDENCE`), `1FKJ` (`10.300 → 3.487 Å`), `1FKB` (`7.140 → 5.492 Å`); todos os 5 anéis `>= 19` membros receberam corretamente `WARNING_MACROCYCLE_OOD` e `4CLI`/`5IGV` receberam `WARNING_CASO_OMISSO`.
