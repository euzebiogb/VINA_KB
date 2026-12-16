"""Curate Bank 4: Disjoint Conformal Calibration Split (N = 50 post-2021 complexes)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from rdkit import Chem

ROOT_DIR = Path(r"G:\Meu Drive\DOCKING_scoring")
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.curate_bank1 import (
    EXCLUDE_COMP_IDS,
    analyze_smiles,
    extract_clean_receptor_and_ligand,
    find_pdb_file,
)

PDB_SCRIPTS_DIR = Path(
    r"C:\Users\Administrador\.gemini\config\plugins\structural-biology\skills\pdb_database\scripts"
)


def run_pdb_tool(script_name: str, tool_args: list[str]) -> None:
    cmd = ["uv", "run", "--directory", str(PDB_SCRIPTS_DIR), script_name] + tool_args
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank1-manifest", required=True)
    parser.add_argument("--bank2-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-count", type=int, default=50)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    croot = out_dir / "complexes"
    raw_dir.mkdir(parents=True, exist_ok=True)
    croot.mkdir(parents=True, exist_ok=True)

    b1 = list(csv.DictReader(Path(args.bank1_manifest).open(encoding="utf-8")))
    b2 = list(csv.DictReader(Path(args.bank2_manifest).open(encoding="utf-8")))
    forbidden_uniprots = {r["uniprot_id"] for r in b1} | {r["uniprot_id"] for r in b2}
    forbidden_comps = (
        {r["comp_id"] for r in b1}
        | {r["comp_id"] for r in b2}
        | {r["alt_comp_id"] for r in b2 if r.get("alt_comp_id") and r["alt_comp_id"] != "APO"}
    )
    forbidden_pdbs = (
        {r["pdb_id"] for r in b1}
        | {r["holo_pdb"] for r in b2}
        | {r["alt_pdb"] for r in b2}
    )

    cand_file = out_dir / "rcsb_bank4_candidates_v2.json"
    if not cand_file.exists():
        all_ids_raw: list[str] = []
        for res_lo, res_hi in [(0.5, 1.75), (1.7501, 2.3)]:
            query = {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": "2020-01-01T00:00:00Z"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less_or_equal", "value": "2024-11-30T23:59:59Z"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "greater_or_equal", "value": res_lo}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": res_hi}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater_or_equal", "value": 1}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_atom_count", "operator": "less_or_equal", "value": 12000}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "greater_or_equal", "value": 200.0}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "less_or_equal", "value": 700.0}},
                ],
            }
            part_f = out_dir / f"rcsb_bank4_part_{res_lo}.json"
            run_pdb_tool(
                "search_pdb.py",
                [
                    "--query", json.dumps(query),
                    "--return_type", "entry",
                    "--sort_by", "rcsb_entry_info.resolution_combined",
                    "--sort_direction", "asc",
                    "--rows", "1500",
                    "--output", str(part_f),
                ],
            )
            all_ids_raw.extend(x["identifier"] for x in json.loads(part_f.read_text(encoding="utf-8"))["result_set"])
        cand_file.write_text(json.dumps({"result_set": [{"identifier": pid} for pid in dict.fromkeys(all_ids_raw)]}), encoding="utf-8")

    ids = [
        x["identifier"]
        for x in json.loads(cand_file.read_text(encoding="utf-8"))["result_set"]
        if len(x["identifier"]) == 4 and x["identifier"] not in forbidden_pdbs
    ]

    meta_file = out_dir / "rcsb_bank4_metadata_v2.json"
    if not meta_file.exists():
        entries: list[dict[str, Any]] = []
        for start in range(0, len(ids), 100):
            batch = ids[start : start + 100]
            gql = (
                f"{{ entries(entry_ids: {json.dumps(batch)}) {{ "
                "rcsb_id rcsb_entry_info { resolution_combined } rcsb_accession_info { initial_release_date } "
                "polymer_entities { rcsb_polymer_entity_container_identifiers { uniprot_ids } } "
                "nonpolymer_entities { nonpolymer_comp { chem_comp { id name formula_weight } rcsb_chem_comp_descriptor { SMILES_stereo SMILES } } } "
                "} }"
            )
            bf = out_dir / f"meta_v2_batch_{start}.json"
            run_pdb_tool("fetch_pdb_metadata.py", ["--query", gql, "--output", str(bf)])
            entries.extend((json.loads(bf.read_text(encoding="utf-8")).get("data") or {}).get("entries") or [])
        meta_file.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    else:
        entries = json.loads(meta_file.read_text(encoding="utf-8"))

    by_stratum: dict[str, list[dict[str, Any]]] = {"rigid": [], "medium": [], "flexible": []}
    seen_up = set(forbidden_uniprots)
    seen_comp = set(forbidden_comps)

    for entry in entries:
        pid = entry["rcsb_id"]
        if pid in forbidden_pdbs:
            continue
        res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res = float(res_list[0]) if res_list else 99.0
        rel = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
        ups = []
        for pe in entry.get("polymer_entities") or []:
            ups.extend((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
        up_key = ups[0] if ups else f"NOUP_{pid}"
        if up_key in seen_up:
            continue

        best_lig = None
        for npe in entry.get("nonpolymer_entities") or []:
            nc = npe.get("nonpolymer_comp") or {}
            cc = nc.get("chem_comp") or {}
            cid = (cc.get("id") or "").strip()
            if not cid or cid in EXCLUDE_COMP_IDS or cid in seen_comp:
                continue
            desc = nc.get("rcsb_chem_comp_descriptor") or {}
            smi = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
            props = analyze_smiles(smi)
            if props is None or props["rot_bonds"] < 1:
                continue
            if best_lig is None or props["heavy_atoms"] > best_lig["heavy_atoms"]:
                best_lig = {
                    "pdb_id": pid,
                    "comp_id": cid,
                    "lig_name": cc.get("name", ""),
                    "resolution": round(res, 3),
                    "release_date": rel,
                    "uniprot_id": up_key,
                    **props,
                }
        if best_lig is not None:
            seen_up.add(up_key)
            seen_comp.add(best_lig["comp_id"])
            by_stratum[best_lig["stratum"]].append(best_lig)

    print("Bank 4 pool by stratum:", {k: len(v) for k, v in by_stratum.items()})
    # Balanced buffer: up to 35 per stratum
    buffered: list[dict[str, Any]] = []
    for s in ("rigid", "medium", "flexible"):
        buffered.extend(by_stratum[s][:35])

    missing = [x["pdb_id"] for x in buffered if find_pdb_file(raw_dir, x["pdb_id"]) is None]
    if missing:
        for start in range(0, len(missing), 40):
            batch = missing[start : start + 40]
            run_pdb_tool("download_coordinate_files.py", ["--format", "pdb", "--ids", ",".join(batch), "--output_dir", str(raw_dir)])

    targets = {"rigid": 16, "medium": 17, "flexible": 17}
    kept: dict[str, list[dict[str, Any]]] = {"rigid": [], "medium": [], "flexible": []}
    for s in ("rigid", "medium", "flexible"):
        for item in by_stratum[s][:35]:
            if len(kept[s]) >= targets[s]:
                break
            pid = item["pdb_id"]
            pf = find_pdb_file(raw_dir, pid)
            if pf is None:
                continue
            cur = extract_clean_receptor_and_ligand(pf, item["comp_id"], item["smiles"])
            if cur is None:
                continue
            cdir = croot / pid
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "receptor.pdb").write_text(cur["rec_pdb"], encoding="utf-8", newline="\n")
            (cdir / "ligand_native.pdb").write_text(cur["lig_pdb"], encoding="utf-8", newline="\n")
            (cdir / "box.json").write_text(json.dumps(cur["box"], indent=2), encoding="utf-8", newline="\n")
            w = Chem.SDWriter(str(cdir / "ligand_native.sdf"))
            lig_mol = cur["lig_mol"]
            lig_mol.SetProp("_Name", f"{pid}_{item['comp_id']}")
            w.write(lig_mol)
            w.close()
            kept[s].append({
                **item,
                "chain": cur["chain"],
                "resseq": cur["resseq"],
                "min_rec_lig_dist": cur["min_dist"],
                "pocket_atoms_6A": cur["pocket_atoms_6A"],
                "pocket_bfactor_mean": cur["pocket_bfactor_mean"],
                "box_center": f"{cur['box']['center_x']},{cur['box']['center_y']},{cur['box']['center_z']}",
                "box_size": f"{cur['box']['size_x']},{cur['box']['size_y']},{cur['box']['size_z']}",
            })

    # If flexible was short, top up from medium/rigid to hit target_count=50
    all_rows = kept["rigid"] + kept["medium"] + kept["flexible"]
    if len(all_rows) < args.target_count:
        used_pids = {r["pdb_id"] for r in all_rows}
        for s in ("medium", "rigid", "flexible"):
            for item in by_stratum[s][35:]:
                if len(all_rows) >= args.target_count:
                    break
                if item["pdb_id"] in used_pids:
                    continue
                if find_pdb_file(raw_dir, item["pdb_id"]) is None:
                    run_pdb_tool("download_coordinate_files.py", ["--format", "pdb", "--ids", item["pdb_id"], "--output_dir", str(raw_dir)])
                pf = find_pdb_file(raw_dir, item["pdb_id"])
                if pf is None:
                    continue
                cur = extract_clean_receptor_and_ligand(pf, item["comp_id"], item["smiles"])
                if cur is None:
                    continue
                pid = item["pdb_id"]
                cdir = croot / pid
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "receptor.pdb").write_text(cur["rec_pdb"], encoding="utf-8", newline="\n")
                (cdir / "ligand_native.pdb").write_text(cur["lig_pdb"], encoding="utf-8", newline="\n")
                (cdir / "box.json").write_text(json.dumps(cur["box"], indent=2), encoding="utf-8", newline="\n")
                w = Chem.SDWriter(str(cdir / "ligand_native.sdf"))
                lig_mol = cur["lig_mol"]
                lig_mol.SetProp("_Name", f"{pid}_{item['comp_id']}")
                w.write(lig_mol)
                w.close()
                all_rows.append({
                    **item,
                    "chain": cur["chain"],
                    "resseq": cur["resseq"],
                    "min_rec_lig_dist": cur["min_dist"],
                    "pocket_atoms_6A": cur["pocket_atoms_6A"],
                    "pocket_bfactor_mean": cur["pocket_bfactor_mean"],
                    "box_center": f"{cur['box']['center_x']},{cur['box']['center_y']},{cur['box']['center_z']}",
                    "box_size": f"{cur['box']['size_x']},{cur['box']['size_y']},{cur['box']['size_z']}",
                })
                used_pids.add(pid)

    manifest_csv = out_dir / "bank4_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        wr.writeheader()
        wr.writerows(all_rows)
    print(f"Curated Bank 4: {len(all_rows)} complexes -> {manifest_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
