# Vina-KB V9.1 — Blind Benchmark em Estruturas Recentes 2024–2025 vs Vanilla Vina V0

## 1. Protocolo Zero-Leakage em Estruturas Modernas (`2024–2025`)
- **Exclusão programática:** **`N = 621` PDBs** excluídos (`Train-Pre2020`, `Bank 1`, `Bank 2-40`, `Bank 4`, `PoseBusters`, `OOD-47` e os `31` complexos da calibração disjunta V9). Nenhum parâmetro (`w_metal_coord = 0.25`, `lambda_strain = 0.075`, pesos `V7`) foi ajustado neste conjunto.
- **Critério temporal e diversidade:** Todos os complexos possuem `initial_release_date >= 2024-01-01` no RCSB PDB e foram desduplicados por acesso UniProt / título + código químico do ligante (`N = 18` complexos distintos cobrindo 5 domínios estruturais ativos; nenhum candidato `P450_Heme` dessa consulta estruturada satisfez simultaneamente não-covalência `>= 1.35 Å`, SMILES completo e `HEM` + metal dentro do bolsão de `8 Å`).
- **Comparação pareada justa:** Todos os ligantes partiram estritamente de **SMILES canônicos 2D** no mesmo receptor preparado (`.pdbqt` metal-safe com B-factors restaurados) e mesma caixa (`±4 Å` sobre o ligante de referência, mínimo `20 Å`), comparando **Vanilla Vina V0** (`--scoring vina --exhaustiveness 8`) contra **Vina-KB V9.1 (`--mode auto`)**.

---

## 2. Resultados Agregados: Vanilla Vina V0 vs Vina-KB V9.1 (`--mode auto`)

| Domínio (`2024–2025`) | N | Vanilla `V0` ≤2Å | **Vina-KB `V9.1` ≤2Å** | `V0` PB-2Å | **`V9.1` PB-2Å** | **`V9.1` PB-Valid** | Med. RMSD `V0` → **`V9.1`** | `HIGH_CONF` Acc (`N`) | `INTRACTABLE` Falhas Reais (`N`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Metallo_Binuc_Zn` | 3 | 66.7% | 66.7% | 66.7% | 66.7% | 100.0% | 0.995 → 1.107 Å | 100.0% (2) | — (0) |
| `Prot_DNA_Hybrid` | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 5.786 → 5.082 Å | — (0) | **100.0% (2)** |
| `RNA_Apt_Ribo` | 4 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 8.909 → 8.680 Å | 0.0% (1) | **100.0% (3)** |
| **`Macrocycle_2024`** | 4 | 0.0% | **100.0% (4/4)** | 0.0% | **100.0% (4/4)** | 100.0% | 6.576 → **1.459 Å** | **100.0% (2)** | — (0) |
| `Allosteric_Modern` | 5 | 40.0% | 40.0% | 40.0% | 40.0% | 100.0% | 2.491 → 4.002 Å | **100.0% (1)** | **100.0% (3)** |
| **`ALL_RECENT_2024_2025`** | **18** | **22.2% (4/18)** | **44.4% (8/18)** | **22.2%** | **44.4%** | **100.0%** | **6.129 → 3.156 Å** | **83.3% (5/6)** | **100.0% (8/8)** |

- **Ganho global:** A taxa de sucesso Top-1 ≤ 2.0 Å dobrou em relação ao Vanilla Vina V0 (**`22.2% → 44.4%`**, +5 vitórias contra 1 regressão pelo teste pareado de McNemar, `p = 0.219`), reduzindo a mediana de RMSD quase pela metade (**`6.129 → 3.156 Å`**, Wilcoxon `p = 0.0539`) com **`100.0%` de validade física PB-Valid**.
- **Autocrítica Conformal `V7` no conjunto recente:** Nos **6 casos** classificados como `HIGH_CONFIDENCE`, **5/6 (`83.3%`)** acertaram ≤ 2.0 Å; nos **8 casos** sinalizados como `WARNING_INTRACTABLE`, **8/8 (`100.0%`)** eram de fato falhas (nenhum alarme falso).

---

## 3. Resultados por Complexo & Achados Diagnósticos

Ver tabela completa em [`recent2425_results.csv`](./recent2425_results.csv):
1. **Resgate completo de macrociclos recentes `13–14m` (`0/4` no Vanilla → `4/4` na V9.1):**
   - `8V9F_YPB` (13m, `2024-12-18`): `7.023 → 1.730 Å`
   - `8QR7_WMI` (14m, `2025-04-16`): `6.129 → 1.492 Å` (`HIGH_CONFIDENCE`)
   - `8QRB_WLZ` (14m, `2025-04-16`): `6.129 → 1.426 Å` (`HIGH_CONFIDENCE`)
   - `9QB5_F7I` (14m, `2025-04-09`): `7.792 → 0.879 Å`
2. **Metaloproteínas mononucleares vs binucleares:**
   - Em sítios mononucleares recentes, a V9.1 venceu claramente em `8QH8_V8I` (`4.549 → 1.107 Å`, `HIGH_CONFIDENCE`) e manteve alta exatidão em `9GKY_DKA` (`0.995 → 0.982 Å`) e `8JB3_IMP` (`0.580 → 1.457 Å`).
   - **Achado crítico (`8P92_XB0`, binuclear `2xZn`, `V0 = 0.456 → V9 = 7.577 Å`):** Em conjunto com `4EXS` (`OOD-47`, `2xZn`, `4.822 Å`), ambos os sítios binucleares de zinco apresentaram `e_metal_coord < -4.0` (`-4.1031` em `8P92` e `-4.0170` em `4EXS`), mostrando que a recompensa aditiva bruta de ponte binuclear (`-0.45`) + termo de grid `1.0` favorece em excesso quelação simétrica aos dois zinco, invertendo ligantes cuja pose cristalográfica coordena assimetricamente ou depende do sub-bolsão hidrofóbico. Esse diagnóstico (`context = binuclear_metalloprotein`, `pre_dock_warnings = BINUCLEAR_METAL`) já é detectado antes do docking e aponta diretamente o próximo refinamento físico sem overfitting: normalizar/limitar o bônus máximo por átomo e por par metálico em sítios binucleares, além de exigir consistência entre pose sem grid metálico (`V0`) e com `--metal_coord_grid`.
3. **Interfaces Híbridas Proteína–DNA (`8V7G`, `9JL7`) e RNA (`8QMH`, `9OL2`, `9LKE`, `8KHH`):**
   - `8KHH_GMP` melhorou fortemente (`6.082 → 2.310 Å`), e os casos verdadeiramente intratáveis sem águas estruturais / solvatação explícita foram corretamente isolados pela V7 (`8V7G`, `9JL7`, `8QMH`, `9OL2`, `9LKE` todos marcados como `WARNING_INTRACTABLE`, com `p_solvable` entre `0.08` e `0.56`).
