"""Curate Bank 3B: 6 Low-Homology (<45% seqid) Targets with Real Experimental ChEMBL Actives & Tested Inactives."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, inchi, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.curate_bank1 import (
    ALLOWED_ELEMENTS,
    EXCLUDE_COMP_IDS,
    analyze_smiles,
    extract_clean_receptor_and_ligand,
)
from benchmark.scripts.curate_posebusters import fetch_structure

CHEMBL_SCRIPT = r"C:\Users\Administrador\.gemini\config\plugins\chemistry\skills\chembl_database\scripts\chembl_api.py"
CHEMBL_DIR = r"C:\Users\Administrador\.gemini\config\plugins\chemistry\skills\chembl_database\scripts"
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

CANDIDATE_TARGETS = [
    ("BCL2", "P10415", 21.74),
    ("CTSK", "P43235", 26.98),
    ("CATL", "P07711", 27.12),
    ("PDE4B", "Q07343", 28.18),
    ("PIM1", "P11309", 29.95),
    ("AURKA", "O14965", 31.60),
    ("GSK3B", "P49841", 32.79),
    ("AURKB", "Q96GD4", 34.62),
    ("PDK1", "O15530", 38.93),
    ("TIE2", "Q02763", 42.14),
]


def run_chembl(args_list: list[str], out_json: Path) -> Any:
    if not out_json.exists() or out_json.stat().st_size < 10:
        cmd = ["uv", "run", "--directory", CHEMBL_DIR, CHEMBL_SCRIPT] + args_list + ["--output", str(out_json)]
        subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def find_best_holo_pdb(uniprot_id: str, forbidden_pdbs: set[str], raw_dir: Path) -> dict[str, Any] | None:
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "exact_match", "value": uniprot_id}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.3}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "greater_or_equal", "value": 220.0}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "less_or_equal", "value": 650.0}},
            ],
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 40}, "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}]},
    }
    req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(q).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ids = [x["identifier"] for x in (data.get("result_set") or []) if len(x.get("identifier", "")) == 4 and x["identifier"] not in forbidden_pdbs]
    if not ids:
        return None
    gql = (
        f"{{ entries(entry_ids: {json.dumps(ids[:25])}) {{ "
        "rcsb_id rcsb_entry_info { resolution_combined deposited_atom_count } "
        "nonpolymer_entities { nonpolymer_comp { chem_comp { id formula_weight } "
        "rcsb_chem_comp_descriptor { SMILES_stereo SMILES } } } "
        "} }"
    )
    req2 = urllib.request.Request("https://data.rcsb.org/graphql", data=json.dumps({"query": gql}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req2, timeout=60) as resp:
        entries = (json.loads(resp.read().decode("utf-8")).get("data") or {}).get("entries") or []

    for e in entries:
        pid = e.get("rcsb_id", "")
        if int((e.get("rcsb_entry_info") or {}).get("deposited_atom_count") or 0) > 12000:
            continue
        res_l = (e.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res = float(res_l[0]) if res_l else 99.0
        for npe in e.get("nonpolymer_entities") or []:
            nc = npe.get("nonpolymer_comp") or {}
            cid = ((nc.get("chem_comp") or {}).get("id") or "").strip().upper()
            if not cid or cid in EXCLUDE_COMP_IDS:
                continue
            desc = nc.get("rcsb_chem_comp_descriptor") or {}
            smi = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
            props = analyze_smiles(smi)
            if props is None:
                continue
            f_path = fetch_structure(pid, raw_dir)
            if f_path is None:
                continue
            cur = extract_clean_receptor_and_ligand(f_path, cid, props["smiles"])
            if cur is not None:
                return {"pdb_id": pid, "comp_id": cid, "resolution": round(res, 3), "cur": cur}
    return None


def mol_is_clean_ligand(smi: str) -> tuple[str, Chem.Mol, str, str] | None:
    if not smi or "." in smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    elems = {a.GetSymbol() for a in mol.GetAtoms()}
    if not elems.issubset(ALLOWED_ELEMENTS):
        return None
    hv = mol.GetNumHeavyAtoms()
    if not (12 <= hv <= 45):
        return None
    can = Chem.MolToSmiles(mol, isomericSmiles=True)
    ikey = inchi.MolToInchiKey(mol)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return can, mol, ikey, scaf


def build_3d_sdf(mol: Chem.Mol, cid: str, out_sdf: Path) -> bool:
    if out_sdf.exists() and out_sdf.stat().st_size > 100:
        return True
    m = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(m, params) != 0:
        if AllChem.EmbedMolecule(m, AllChem.ETKDG()) != 0:
            return False
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=200)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(m, maxIters=200)
        except Exception:
            pass
    m.SetProp("_Name", cid)
    w = Chem.SDWriter(str(out_sdf))
    w.write(m)
    w.close()
    return out_sdf.exists() and out_sdf.stat().st_size > 100


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--bank1-manifest", required=True)
    parser.add_argument("--bank4-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-targets", type=int, default=6)
    parser.add_argument("--n-actives", type=int, default=30)
    parser.add_argument("--n-inactives", type=int, default=160)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    cache_dir = out_dir / "chembl_cache"
    targets_dir = out_dir / "targets"
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)

    forbidden_pdbs: set[str] = set()
    forbidden_uniprots: set[str] = set()
    for p in [args.train_manifest, args.bank1_manifest, args.bank4_manifest]:
        for r in csv.DictReader(Path(p).open(encoding="utf-8")):
            forbidden_pdbs.add(r["pdb_id"])
            if r.get("uniprot_id"):
                forbidden_uniprots.add(r["uniprot_id"])

    target_rows: list[dict[str, Any]] = []
    lig_rows: list[dict[str, Any]] = []

    for name, uniprot, seqid in CANDIDATE_TARGETS:
        if len(target_rows) >= args.n_targets:
            break
        if uniprot in forbidden_uniprots:
            continue
        tgt_json = run_chembl(["target", "--filter", f"target_components__accession={uniprot}", "target_type=SINGLE PROTEIN", "--limit", "10"], cache_dir / f"{name}_target.json")
        tgts = tgt_json.get("targets") or []
        if not tgts:
            print(f"[Bank3B] Skipping {name}: no ChEMBL single-protein target.")
            continue
        t_chembl = tgts[0]["target_chembl_id"]

        # Query potent actives (<= 500 nM) and tested weak/inactives (>= 10000 nM)
        act_json = run_chembl(
            ["activity", "--filter", f"target_chembl_id={t_chembl}", "standard_units=nM", "standard_value__lte=500", "standard_relation==", "--normalize", "--limit", "1000"],
            cache_dir / f"{name}_actives.json",
        )
        inact_json = run_chembl(
            ["activity", "--filter", f"target_chembl_id={t_chembl}", "standard_units=nM", "standard_value__gte=10000", "--normalize", "--limit", "1000"],
            cache_dir / f"{name}_inactives.json",
        )

        actives_by_ik: dict[str, dict[str, Any]] = {}
        for rec in act_json.get("activities") or []:
            if rec.get("standard_type") not in ("IC50", "Ki", "Kd", "EC50"):
                continue
            val_nm = rec.get("normalized_value_nM") or rec.get("standard_value")
            if val_nm is None or float(val_nm) > 500.0 or float(val_nm) <= 0.0:
                continue
            cleaned = mol_is_clean_ligand(rec.get("canonical_smiles") or "")
            if cleaned is None:
                continue
            smi, mol, ikey, scaf = cleaned
            cid = rec.get("molecule_chembl_id") or ikey[:12]
            if ikey not in actives_by_ik:
                actives_by_ik[ikey] = {"chembl_id": cid, "smiles": smi, "mol": mol, "inchikey": ikey, "scaffold": scaf, "val_nm": float(val_nm), "label": 1}

        inact_by_ik: dict[str, dict[str, Any]] = {}
        for rec in inact_json.get("activities") or []:
            if rec.get("standard_type") not in ("IC50", "Ki", "Kd", "EC50"):
                continue
            rel = rec.get("standard_relation") or ""
            if rel not in ("=", ">", ">="):
                continue
            val_nm = rec.get("normalized_value_nM") or rec.get("standard_value")
            if val_nm is None or float(val_nm) < 10000.0:
                continue
            cleaned = mol_is_clean_ligand(rec.get("canonical_smiles") or "")
            if cleaned is None:
                continue
            smi, mol, ikey, scaf = cleaned
            if ikey in actives_by_ik:
                continue
            cid = rec.get("molecule_chembl_id") or ikey[:12]
            if ikey not in inact_by_ik:
                inact_by_ik[ikey] = {"chembl_id": cid, "smiles": smi, "mol": mol, "inchikey": ikey, "scaffold": scaf, "val_nm": float(val_nm), "label": 0}

        # Murcko scaffold-diverse selection of actives, then remaining if needed
        sel_act: list[dict[str, Any]] = []
        seen_scaf: set[str] = set()
        for a in sorted(actives_by_ik.values(), key=lambda x: x["val_nm"]):
            if a["scaffold"] not in seen_scaf:
                seen_scaf.add(a["scaffold"])
                sel_act.append(a)
            if len(sel_act) >= args.n_actives:
                break
        if len(sel_act) < args.n_actives:
            chosen_ik = {a["inchikey"] for a in sel_act}
            for a in sorted(actives_by_ik.values(), key=lambda x: x["val_nm"]):
                if a["inchikey"] not in chosen_ik:
                    sel_act.append(a)
                if len(sel_act) >= args.n_actives:
                    break

        sel_inact = sorted(inact_by_ik.values(), key=lambda x: -x["val_nm"])[: args.n_inactives]
        if len(sel_act) < 20 or len(sel_inact) < 80:
            print(f"[Bank3B] Skipping {name} ({t_chembl}): actives={len(sel_act)}, inactives={len(sel_inact)}")
            continue

        holo = find_best_holo_pdb(uniprot, forbidden_pdbs, raw_dir)
        if holo is None:
            print(f"[Bank3B] Skipping {name}: no clean Holo PDB found.")
            continue

        tdir = targets_dir / name
        ligs_dir = tdir / "ligands_sdf"
        tdir.mkdir(parents=True, exist_ok=True)
        ligs_dir.mkdir(parents=True, exist_ok=True)
        (tdir / "receptor.pdb").write_text(holo["cur"]["rec_pdb"], encoding="utf-8", newline="\n")
        (tdir / "box.json").write_text(json.dumps(holo["cur"]["box"], indent=2), encoding="utf-8", newline="\n")

        built_act, built_inact = 0, 0
        for item in sel_act + sel_inact:
            out_sdf = ligs_dir / f"{item['chembl_id']}.sdf"
            if build_3d_sdf(item["mol"], item["chembl_id"], out_sdf):
                if item["label"] == 1:
                    built_act += 1
                else:
                    built_inact += 1
                lig_rows.append({
                    "target": name,
                    "uniprot_id": uniprot,
                    "target_chembl_id": t_chembl,
                    "pdb_id": holo["pdb_id"],
                    "chembl_id": item["chembl_id"],
                    "label": item["label"],
                    "val_nm": item["val_nm"],
                    "inchikey": item["inchikey"],
                    "smiles": item["smiles"],
                })

        target_rows.append({
            "target": name,
            "uniprot_id": uniprot,
            "target_chembl_id": t_chembl,
            "seqid_pct": seqid,
            "pdb_id": holo["pdb_id"],
            "holo_comp_id": holo["comp_id"],
            "resolution": holo["resolution"],
            "n_actives": built_act,
            "n_inactives": built_inact,
        })
        print(f"[Bank3B Target {len(target_rows)}/{args.n_targets}] {name} (seqid={seqid}%, PDB={holo['pdb_id']}) | actives={built_act}, inactives={built_inact}")

    if target_rows:
        with (out_dir / "bank3b_targets.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(target_rows[0].keys()))
            w.writeheader()
            w.writerows(target_rows)
    if lig_rows:
        with (out_dir / "bank3b_ligands.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(lig_rows[0].keys()))
            w.writeheader()
            w.writerows(lig_rows)
    print(f"Bank 3B curated: {len(target_rows)} targets, {len(lig_rows)} ligands -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
