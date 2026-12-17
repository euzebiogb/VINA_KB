#!/usr/bin/env python3
"""Strictly Blind OOD-47 Audit & Before-vs-After Benchmark for Vina-KB V9."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign

WORK_ROOT = Path("/home/euzebiogb/vina_kb_work")
if not (WORK_ROOT / "vina_kb_v7").exists():
    WORK_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(WORK_ROOT))
sys.path.insert(0, str(WORK_ROOT / "scripts"))
sys.path.insert(0, str(WORK_ROOT / "vina_kb_v7"))
sys.path.insert(0, str(WORK_ROOT / "vina_kb_v8"))

from run_posebusters_v6 import VDW_MAP, parse_rec_heavy  # noqa: E402
from stats_and_pb_eval import check_posebusters_validity  # noqa: E402


GROUP_DIRS = [
    ("01_eca_7", "ECA_7"),
    ("02_metaloproteinas_10", "Metals_10"),
    ("03_dna_rna_20", "NA_20"),
    ("04_macrociclos_10", "Macrocycles_10"),
]


def fetch_json(url: str, cache: Path) -> Any:
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "VinaKB-Eval/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


def resolve_smiles_from_rcsb_entry(pdb_id: str, target_heavy: int, chem_dir: Path) -> tuple[str | None, str | None]:
    """Query RCSB entry nonpolymer entities & match by heavy-atom count for clean canonical SMILES."""
    entry = fetch_json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}", chem_dir / f"entry_{pdb_id}.json")
    if not entry:
        return None, None
    cids = entry.get("rcsb_entry_container_identifiers", {}).get("non_polymer_entity_ids", [])
    best_match = (None, None, 999)
    for eid in cids:
        ent = fetch_json(f"https://data.rcsb.org/rest/v1/core/nonpolymer_entity/{pdb_id}/{eid}", chem_dir / f"ent_{pdb_id}_{eid}.json")
        if not ent:
            continue
        comp_id = ent.get("pdbx_entity_nonpoly", {}).get("comp_id")
        if not comp_id:
            continue
        cc = fetch_json(f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id}", chem_dir / f"{comp_id}.json")
        if not cc:
            continue
        descs = cc.get("rcsb_chem_comp_descriptor", {})
        smi = descs.get("SMILES_stereo") or descs.get("SMILES") or descs.get("smilesstereo") or descs.get("smiles")
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        nh = Chem.RemoveHs(mol).GetNumHeavyAtoms()
        diff = abs(nh - target_heavy)
        if diff == 0:
            return Chem.MolToSmiles(Chem.RemoveHs(mol)), comp_id
        if diff < best_match[2]:
            best_match = (Chem.MolToSmiles(Chem.RemoveHs(mol)), comp_id, diff)
    if best_match[2] <= 2:
        return best_match[0], best_match[1]
    return None, None


def obabel_pdb_to_smiles(pdb_block: str, tmp_dir: Path, obabel_bin: str) -> str | None:
    p = tmp_dir / "_tmp_lig.pdb"
    p.write_text(pdb_block, encoding="utf-8")
    proc = subprocess.run([obabel_bin, str(p), "-osmi"], capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip():
        tok = proc.stdout.strip().split()[0]
        m = Chem.MolFromSmiles(tok)
        if m is not None:
            return Chem.MolToSmiles(Chem.RemoveHs(m))
    return None


def compute_symmetry_rmsd(mol_ref: Chem.Mol, mol_probe: Chem.Mol) -> float:
    try:
        return float(rdMolAlign.CalcRMS(Chem.RemoveHs(mol_probe), Chem.RemoveHs(mol_ref)))
    except Exception:
        p1 = Chem.RemoveHs(mol_probe).GetConformer().GetPositions()
        p2 = Chem.RemoveHs(mol_ref).GetConformer().GetPositions()
        if p1.shape == p2.shape:
            return float(np.sqrt(np.mean(np.sum((p1 - p2) ** 2, axis=1))))
        return 99.9


def extract_and_prep_ood47(zip_path: Path, out_root: Path, obabel_bin: str) -> list[dict[str, Any]]:
    comp_dir = out_root / "complexes"
    chem_dir = out_root / "chem_cache"
    comp_dir.mkdir(parents=True, exist_ok=True)
    chem_dir.mkdir(parents=True, exist_ok=True)

    items: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(z.namelist())
        for gfolder, gname in GROUP_DIRS:
            prefix = f"pdbs_comparacao/{gfolder}/"
            pdb_entries = [n for n in names if n.startswith(prefix) and n.endswith("_comparacao.pdb")]
            for zentry in pdb_entries:
                fname = Path(zentry).name
                cid = fname.replace("_comparacao.pdb", "")
                pdb_id = cid[:4].upper()
                cdir = comp_dir / cid
                cdir.mkdir(parents=True, exist_ok=True)

                rec_pdb = cdir / "receptor.pdb"
                cryst_sdf = cdir / "ligand_crystal.sdf"
                smi_file = cdir / "ligand.smi"
                meta_file = cdir / "ood_meta.json"

                if meta_file.exists() and rec_pdb.exists() and cryst_sdf.exists() and smi_file.exists():
                    items.append(json.loads(meta_file.read_text(encoding="utf-8")))
                    continue

                raw_lines = z.read(zentry).decode("utf-8", errors="ignore").splitlines()
                rec_lines = []
                cry_lines = []
                for ln in raw_lines:
                    if ln.startswith(("ATOM  ", "HETATM")):
                        resn = ln[17:20].strip().upper()
                        aname = ln[12:16].strip()
                        elem = ln[76:78].strip() if len(ln) >= 78 else ""
                        if resn == "CRY":
                            if elem != "H" and not aname.startswith("H"):
                                cry_lines.append(ln)
                        elif resn in ("VKB", "VAN"):
                            continue
                        else:
                            rec_lines.append(ln)

                rec_pdb.write_text("\n".join(rec_lines) + "\nEND\n", encoding="utf-8")
                cry_block = "\n".join(cry_lines) + "\nEND\n"
                n_heavy_cry = len(cry_lines)

                smi_canon, comp_id = resolve_smiles_from_rcsb_entry(pdb_id, n_heavy_cry, chem_dir)
                if smi_canon is None:
                    smi_canon = obabel_pdb_to_smiles(cry_block, cdir, obabel_bin)

                mol_cry_raw = Chem.MolFromPDBBlock(cry_block, removeHs=True, sanitize=False)
                if mol_cry_raw is None:
                    raise RuntimeError(f"Could not parse CRY ligand from {zentry}")
                try:
                    Chem.SanitizeMol(mol_cry_raw)
                except Exception:
                    pass

                mol_cryst = None
                if smi_canon:
                    mol_tpl = Chem.RemoveHs(Chem.MolFromSmiles(smi_canon))
                    try:
                        mol_cryst = AllChem.AssignBondOrdersFromTemplate(mol_tpl, mol_cry_raw)
                    except Exception:
                        tpdb = cdir / "_tmp_cry.pdb"
                        tsdf = cdir / "_tmp_cry.sdf"
                        tpdb.write_text(cry_block, encoding="utf-8")
                        subprocess.run([obabel_bin, str(tpdb), "-O", str(tsdf)], capture_output=True, check=False)
                        if tsdf.exists() and tsdf.stat().st_size > 20:
                            m_ob = Chem.MolFromMolFile(str(tsdf), removeHs=True, sanitize=False)
                            if m_ob is not None:
                                try:
                                    mol_cryst = AllChem.AssignBondOrdersFromTemplate(mol_tpl, m_ob)
                                except Exception:
                                    mol_cryst = None
                if mol_cryst is None:
                    mol_cryst = mol_cry_raw
                    if not smi_canon:
                        smi_canon = Chem.MolToSmiles(mol_cryst)

                w = Chem.SDWriter(str(cryst_sdf))
                mol_cryst.SetProp("_Name", cid)
                w.write(mol_cryst)
                w.close()

                smi_file.write_text(f"{smi_canon}\t{cid}\n", encoding="utf-8")

                pts = mol_cryst.GetConformer().GetPositions()
                ctr = np.mean(pts, axis=0)
                spans = np.max(pts, axis=0) - np.min(pts, axis=0)
                bsz = np.maximum(20.0, spans + 8.0)
                box = {
                    "center_x": round(float(ctr[0]), 3),
                    "center_y": round(float(ctr[1]), 3),
                    "center_z": round(float(ctr[2]), 3),
                    "size_x": round(float(bsz[0]), 2),
                    "size_y": round(float(bsz[1]), 2),
                    "size_z": round(float(bsz[2]), 2),
                }

                # Detect NA subgroup DNA vs RNA for reporting
                subgroup = gname
                if gname == "NA_20":
                    subgroup = "DNA_10" if "_DNA_" in cid else "RNA_10"

                meta = {
                    "complex_id": cid,
                    "pdb_id": pdb_id,
                    "group": gname,
                    "subgroup": subgroup,
                    "comp_id": comp_id or "",
                    "smiles": smi_canon,
                    "cdir": str(cdir),
                    "rec_pdb": str(rec_pdb),
                    "cryst_sdf": str(cryst_sdf),
                    "smi_file": str(smi_file),
                    "box": box,
                }
                meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                items.append(meta)
    return items


def load_baseline_best_from_zip(zip_path: Path) -> dict[str, dict[str, Any]]:
    base: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(zip_path) as z:
        # 1. ECA-7: ace_redocking_trans_amide.csv (ph74, VINA_KB_best + Vanilla_Vina_V0)
        df_eca = pd.read_csv(z.open("tabelas_csv/ace_redocking_trans_amide.csv"))
        for sys_name, grp in df_eca[df_eca["state"] == "ph74"].groupby("system"):
            r_vk = grp[grp["method"] == "VINA_KB_best"].iloc[0]
            r_v0 = grp[grp["method"] == "Vanilla_Vina_V0"].iloc[0]
            base[str(sys_name)] = {"pre_vkb_top1": float(r_vk["top1_rmsd"]), "pre_v0_top1": float(r_v0["top1_rmsd"])}

        # 2. Metals-10
        df_met = pd.read_csv(z.open("tabelas_csv/metal10_results.csv"))
        for cid, grp in df_met.groupby("id"):
            r_vk = grp[grp["method"] == "VINA_KB_best"].iloc[0]
            r_v0 = grp[grp["method"] == "Vanilla_Vina_V0"].iloc[0]
            base[str(cid)] = {"pre_vkb_top1": float(r_vk["top1_rmsd"]), "pre_v0_top1": float(r_v0["top1_rmsd"])}

        # 3. NA-20 (dro1 baseline)
        df_na = pd.read_csv(z.open("tabelas_csv/na20_dro1_results.csv"))
        for cid, grp in df_na.groupby("id"):
            r_vk = grp[grp["method"] == "VINA_KB_best"].iloc[0]
            r_v0 = grp[grp["method"] == "Vanilla_Vina_V0"].iloc[0]
            base[str(cid)] = {"pre_vkb_top1": float(r_vk["top1_rmsd"]), "pre_v0_top1": float(r_v0["top1_rmsd"])}

        # 4. Macrocycles-10
        df_mc = pd.read_csv(z.open("tabelas_csv/macrocycle10_results.csv"))
        for _, r in df_mc.iterrows():
            base[str(r["id"])] = {"pre_vkb_top1": float(r["vk_1c_top1"]), "pre_v0_top1": float(r["v0_top1"])}
    return base


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip_path", default="/home/euzebiogb/vina_kb_work/ood47_audit.zip")
    parser.add_argument("--vina_bin", default="/home/euzebiogb/vina_kb_work/vina_src_v9/build/linux/release/vina_cpu")
    parser.add_argument("--weights_file", default="/home/euzebiogb/vina_kb_work/weights/v22_weights.txt")
    parser.add_argument("--v7_model", default="/home/euzebiogb/vina_kb_work/vina_kb_v7/v7_router_model.json")
    parser.add_argument("--out_dir", default="/home/euzebiogb/vina_kb_work/ood47_blind")
    parser.add_argument("--cpu", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    obabel_bin = shutil.which("obabel")
    if not obabel_bin:
        cand_ob = Path(sys.executable).resolve().parent / "obabel"
        obabel_bin = str(cand_ob) if cand_ob.exists() else "obabel"

    items = extract_and_prep_ood47(Path(args.zip_path), out_dir, obabel_bin)
    baselines = load_baseline_best_from_zip(Path(args.zip_path))
    print(f"[OOD-47 Blind Eval] Prepared {len(items)} complexes from {args.zip_path}", flush=True)

    rows = []
    for idx, it in enumerate(items, 1):
        cid = it["complex_id"]
        cdir = Path(it["cdir"])
        run_out = cdir / "v9_auto_run"
        box = it["box"]

        if not (run_out / "screening_ranked.csv").exists():
            cmd = [
                sys.executable,
                str(WORK_ROOT / "vina_kb_screen.py"),
                "--receptor", it["rec_pdb"],
                "--ligands", it["smi_file"],
                f"--box_center={box['center_x']},{box['center_y']},{box['center_z']}",
                f"--box_size={box['size_x']},{box['size_y']},{box['size_z']}",
                "--mode", "auto",
                "--vina_bin", args.vina_bin,
                "--weights_file", args.weights_file,
                "--v7_model", args.v7_model,
                "--workers", "1",
                "--cpu", str(args.cpu),
                "--out", str(run_out),
            ]
            subprocess.run(cmd, check=True)

        ranked_df = pd.read_csv(run_out / "screening_ranked.csv")
        r0 = ranked_df.iloc[0]

        sup_cry = Chem.MolFromMolFile(it["cryst_sdf"], removeHs=True, sanitize=True)
        sup_top = Chem.SDMolSupplier(str(run_out / "top_hits.sdf"), removeHs=True, sanitize=True)
        pose_v9 = sup_top[0]
        rmsd_v9 = compute_symmetry_rmsd(sup_cry, pose_v9)

        # Re-verify PB-Valid against crystal coords protein heavy atoms directly
        rec_xyz, rec_vdw = parse_rec_heavy(Path(it["rec_pdb"]))
        nh = pose_v9.GetNumHeavyAtoms()
        mol_nc = Chem.Mol(pose_v9)
        mol_nc.RemoveAllConformers()
        lig_vdw = np.array([VDW_MAP.get(mol_nc.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(nh)], dtype=float)
        pb_check = check_posebusters_validity(mol_nc, pose_v9.GetConformer().GetPositions(), rec_xyz, rec_vdw, lig_vdw)

        binfo = baselines.get(cid, {"pre_vkb_top1": float("nan"), "pre_v0_top1": float("nan")})
        rows.append({
            "complex_id": cid,
            "pdb_id": it["pdb_id"],
            "group": it["group"],
            "subgroup": it["subgroup"],
            "context": str(r0["context"]),
            "n_confs": int(r0["n_conformers_docked"]),
            "pre_v0_top1_rmsd": binfo["pre_v0_top1"],
            "pre_vkb_top1_rmsd": binfo["pre_vkb_top1"],
            "v9_top1_rmsd": round(rmsd_v9, 3),
            "v9_top1_le2A": int(rmsd_v9 <= 2.0),
            "pre_vkb_le2A": int(binfo["pre_vkb_top1"] <= 2.0),
            "v9_pb_valid": int(pb_check["pb_valid"]),
            "v9_pb_valid_2A": int(rmsd_v9 <= 2.0 and int(pb_check["pb_valid"]) == 1),
            "score_hf": float(r0["score_hf"]),
            "score_effective": float(r0["score_effective"]),
            "e_metal_coord": float(r0["e_metal_coord"]),
            "p_solvable": float(r0["p_solvable"]),
            "confidence_flag": str(r0["confidence_flag"]),
            "time_s": round(float(r0["total_time_ms"]) / 1000.0, 2),
        })
        print(
            f"  [{idx:02d}/{len(items)}] {cid:26s} | {it['subgroup']:14s} | "
            f"Before={binfo['pre_vkb_top1']:5.2f}A -> V9={rmsd_v9:5.2f}A | "
            f"PB={int(pb_check['pb_valid'])} | {r0['confidence_flag']} ({r0['total_time_ms']/1000:.1f}s)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    res_dir = WORK_ROOT / "results_ood47_v9"
    res_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(res_dir / "ood47_v9_results.csv", index=False)

    # Cohort summary table
    sum_rows = []
    for grp_col, grp_val in [
        ("subgroup", "ECA_7"),
        ("subgroup", "Metals_10"),
        ("subgroup", "DNA_10"),
        ("subgroup", "RNA_10"),
        ("subgroup", "Macrocycles_10"),
        ("ALL", "OOD-47_Total"),
    ]:
        sub = df if grp_col == "ALL" else df[df[grp_col] == grp_val]
        sum_rows.append({
            "cohort": grp_val,
            "n": len(sub),
            "pre_v0_le2A_pct": round(100.0 * float(np.mean(sub["pre_v0_top1_rmsd"] <= 2.0)), 1),
            "pre_vkb_le2A_pct": round(100.0 * float(np.mean(sub["pre_vkb_top1_rmsd"] <= 2.0)), 1),
            "v9_le2A_pct": round(100.0 * float(np.mean(sub["v9_top1_le2A"])), 1),
            "v9_pb_valid_pct": round(100.0 * float(np.mean(sub["v9_pb_valid"])), 1),
            "v9_pb_valid_2A_pct": round(100.0 * float(np.mean(sub["v9_pb_valid_2A"])), 1),
            "pre_vkb_med_rmsd": round(float(np.median(sub["pre_vkb_top1_rmsd"])), 3),
            "v9_med_rmsd": round(float(np.median(sub["v9_top1_rmsd"])), 3),
            "intractable_or_ood_flagged": int(sum(sub["confidence_flag"].isin(["WARNING_INTRACTABLE", "WARNING_MACROCYCLE_OOD"]))),
            "high_conf_n": int(sum(sub["confidence_flag"] == "HIGH_CONFIDENCE")),
            "high_conf_acc_pct": round(
                100.0 * float(np.mean(sub[sub["confidence_flag"] == "HIGH_CONFIDENCE"]["v9_top1_le2A"])), 1
            ) if int(sum(sub["confidence_flag"] == "HIGH_CONFIDENCE")) > 0 else None,
            "med_time_s": round(float(np.median(sub["time_s"])), 2),
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(res_dir / "ood47_before_after_summary.csv", index=False)
    print("\n=== OOD-47 BEFORE vs V9 SUMMARY ===", flush=True)
    print(sdf.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
