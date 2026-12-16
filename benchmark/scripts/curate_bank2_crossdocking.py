"""Curate Bank 2: Leak-proof Apo/Holo and Holo-A/Holo-B Cross-Docking Benchmark (N = 20)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator

ROOT_DIR = Path(r"G:\Meu Drive\DOCKING_scoring")
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.curate_bank1 import (
    EXCLUDE_COMP_IDS,
    PROTEIN_RESNAMES,
    analyze_smiles,
    extract_clean_receptor_and_ligand,
    find_pdb_file,
    parse_pdb_bfactor,
    parse_pdb_xyz,
    read_pdb_text,
)

PDB_SCRIPTS_DIR = Path(
    r"C:\Users\Administrador\.gemini\config\plugins\structural-biology\skills\pdb_database\scripts"
)
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def extract_clean_receptor_only(pdb_path: Path) -> dict[str, Any] | None:
    lines = read_pdb_text(pdb_path).splitlines()
    rec_lines: list[str] = []
    atoms: list[tuple[str, str, str, np.ndarray, float]] = []
    for ln in lines:
        rt = ln[:6].strip()
        if rt in ("MODEL", "ENDMDL") and rec_lines:
            break
        if rt == "ATOM":
            altloc = ln[16:17]
            if altloc not in (" ", "A", ""):
                continue
            elem = ln[76:78].strip() if len(ln) >= 78 else ""
            if elem in {"H", "D"}:
                continue
            resname = ln[17:20].strip()
            if resname not in PROTEIN_RESNAMES:
                continue
            clean_ln = ln[:16] + " " + ln[17:]
            aname = clean_ln[12:16].strip()
            resseq = clean_ln[22:27].strip()
            xyz = parse_pdb_xyz(clean_ln)
            bf = parse_pdb_bfactor(clean_ln)
            rec_lines.append(clean_ln)
            atoms.append((resseq, resname, aname, xyz, bf))
    if len(rec_lines) < 200:
        return None
    return {"lines": rec_lines, "atoms": atoms}


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find R (3,3) and t (3,) minimizing ||(P @ R.T + t) - Q||_F."""
    c_P = np.mean(P, axis=0)
    c_Q = np.mean(Q, axis=0)
    P0 = P - c_P
    Q0 = Q - c_Q
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    t = c_Q - (c_P @ R.T)
    return R, t


def format_pdb_line_xyz(ln: str, xyz: np.ndarray) -> str:
    return f"{ln[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{ln[54:]}"


def run_pdb_tool(script_name: str, tool_args: list[str]) -> None:
    cmd = ["uv", "run", "--directory", str(PDB_SCRIPTS_DIR), script_name] + tool_args
    subprocess.run(cmd, check=True)


def fetch_entries_metadata(ids: list[str], out_json: Path) -> list[dict[str, Any]]:
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    all_entries: list[dict[str, Any]] = []
    for start in range(0, len(ids), 100):
        batch = ids[start : start + 100]
        gql = (
            f"{{ entries(entry_ids: {json.dumps(batch)}) {{ "
            "rcsb_id rcsb_entry_info { resolution_combined nonpolymer_entity_count } "
            "rcsb_accession_info { initial_release_date } "
            "polymer_entities { rcsb_polymer_entity_container_identifiers { uniprot_ids } } "
            "nonpolymer_entities { nonpolymer_comp { chem_comp { id name formula_weight } "
            "rcsb_chem_comp_descriptor { SMILES_stereo SMILES } } } "
            "} }"
        )
        bf = out_json.parent / f"{out_json.stem}_batch_{start}.json"
        run_pdb_tool("fetch_pdb_metadata.py", ["--query", gql, "--output", str(bf)])
        data = json.loads(bf.read_text(encoding="utf-8"))
        all_entries.extend((data.get("data") or {}).get("entries") or [])
    out_json.write_text(json.dumps(all_entries, indent=2), encoding="utf-8")
    return all_entries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank1-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-count", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    pairs_dir = out_dir / "pairs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir.mkdir(parents=True, exist_ok=True)

    b1_rows = list(csv.DictReader(Path(args.bank1_manifest).open(encoding="utf-8")))
    forbidden_uniprots = {r["uniprot_id"] for r in b1_rows}
    forbidden_comps = {r["comp_id"] for r in b1_rows}
    forbidden_pdbs = {r["pdb_id"] for r in b1_rows}

    # Step 1: Query holo X-ray structures (2016..2024-11 for guaranteed .pdb.gz files)
    holo_cand_file = out_dir / "rcsb_holo_candidates_v2.json"
    if not holo_cand_file.exists():
        query = {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": "2016-01-01T00:00:00Z"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less_or_equal", "value": "2024-11-30T23:59:59Z"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.2}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_atom_count", "operator": "less_or_equal", "value": 12000}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "greater_or_equal", "value": 200.0}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "less_or_equal", "value": 650.0}},
            ],
        }
        run_pdb_tool(
            "search_pdb.py",
            [
                "--query", json.dumps(query),
                "--return_type", "entry",
                "--sort_by", "rcsb_entry_info.resolution_combined",
                "--sort_direction", "asc",
                "--rows", "2400",
                "--output", str(holo_cand_file),
            ],
        )

    holo_ids = [
        x["identifier"]
        for x in json.loads(holo_cand_file.read_text(encoding="utf-8"))["result_set"]
        if len(x["identifier"]) == 4 and x["identifier"] not in forbidden_pdbs
    ]
    holo_entries = fetch_entries_metadata(holo_ids, out_dir / "holo_metadata_v2.json")

    holo_by_uniprot: dict[str, dict[str, Any]] = {}
    for entry in holo_entries:
        pdb_id = entry["rcsb_id"]
        if pdb_id in forbidden_pdbs or len(pdb_id) != 4:
            continue
        ups = []
        for pe in entry.get("polymer_entities") or []:
            ups.extend((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
        if not ups:
            continue
        up = ups[0]
        if up in forbidden_uniprots or up in holo_by_uniprot:
            continue
        res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res = float(res_list[0]) if res_list else 99.0
        rel = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]

        best_lig = None
        for npe in entry.get("nonpolymer_entities") or []:
            nc = npe.get("nonpolymer_comp") or {}
            cc = nc.get("chem_comp") or {}
            cid = (cc.get("id") or "").strip()
            if not cid or cid in EXCLUDE_COMP_IDS or cid in forbidden_comps:
                continue
            desc = nc.get("rcsb_chem_comp_descriptor") or {}
            smi = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
            props = analyze_smiles(smi)
            if props is None or not (1 <= props["rot_bonds"] <= 14):
                continue
            mol_fp = MORGAN_GEN.GetFingerprint(Chem.MolFromSmiles(props["smiles"]))
            if best_lig is None or props["heavy_atoms"] > best_lig["heavy_atoms"]:
                best_lig = {
                    "pdb_id": pdb_id,
                    "comp_id": cid,
                    "lig_name": cc.get("name", ""),
                    "resolution": round(res, 3),
                    "release_date": rel,
                    "uniprot_id": up,
                    "fp": mol_fp,
                    **props,
                }
        if best_lig is not None:
            holo_by_uniprot[up] = best_lig

    cand_uniprots = list(holo_by_uniprot.keys())[:160]
    print(f"Found {len(holo_by_uniprot)} candidate Holo UniProts; querying paired structures for top {len(cand_uniprots)}...")

    # Step 2: Query all matching structures for these UniProts (in batches of 35 so URL stays short)
    partner_ids: list[str] = []
    partner_search_file = out_dir / "partner_ids_v2.json"
    if not partner_search_file.exists():
        for start in range(0, len(cand_uniprots), 35):
            batch_up = cand_uniprots[start : start + 35]
            q = {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "in", "value": batch_up}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.3}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_atom_count", "operator": "less_or_equal", "value": 12000}},
                ],
            }
            bf = out_dir / f"partner_search_v2_{start}.json"
            run_pdb_tool(
                "search_pdb.py",
                [
                    "--query", json.dumps(q),
                    "--return_type", "entry",
                    "--rows", "500",
                    "--output", str(bf),
                ],
            )
            res_set = json.loads(bf.read_text(encoding="utf-8")).get("result_set") or []
            partner_ids.extend([x["identifier"] for x in res_set if len(x["identifier"]) == 4])
        partner_ids = sorted(set(partner_ids) - forbidden_pdbs)
        partner_search_file.write_text(json.dumps(partner_ids, indent=2), encoding="utf-8")
    else:
        partner_ids = json.loads(partner_search_file.read_text(encoding="utf-8"))

    print(f"Found {len(partner_ids)} total partner entry IDs; fetching metadata...")
    partner_entries = fetch_entries_metadata(partner_ids[:1600], out_dir / "partner_metadata_v2.json")

    by_up_partners: dict[str, list[dict[str, Any]]] = {}
    for entry in partner_entries:
        pid = entry["rcsb_id"]
        if pid in forbidden_pdbs:
            continue
        ups = []
        for pe in entry.get("polymer_entities") or []:
            ups.extend((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
        if not ups:
            continue
        up = ups[0]
        if up not in holo_by_uniprot:
            continue
        by_up_partners.setdefault(up, []).append(entry)

    # Identify Apo vs Holo-Alt partners
    candidate_pairs: list[dict[str, Any]] = []
    for up, holo in holo_by_uniprot.items():
        partners = by_up_partners.get(up, [])
        apo_best = None
        alt_best = None
        for entry in partners:
            pid = entry["rcsb_id"]
            if pid == holo["pdb_id"]:
                continue
            res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
            res = float(res_list[0]) if res_list else 99.0
            rel = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
            nonpol_cids = []
            alt_lig_info = None
            for npe in entry.get("nonpolymer_entities") or []:
                nc = npe.get("nonpolymer_comp") or {}
                cc = nc.get("chem_comp") or {}
                cid = (cc.get("id") or "").strip()
                if cid:
                    nonpol_cids.append(cid)
                if cid and cid not in EXCLUDE_COMP_IDS and cid != holo["comp_id"] and cid not in forbidden_comps:
                    desc = nc.get("rcsb_chem_comp_descriptor") or {}
                    smi = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
                    props = analyze_smiles(smi)
                    if props is not None:
                        fp_alt = MORGAN_GEN.GetFingerprint(Chem.MolFromSmiles(props["smiles"]))
                        tan = float(DataStructs.TanimotoSimilarity(holo["fp"], fp_alt))
                        alt_lig_info = (cid, tan)

            is_true_apo = all(cid in EXCLUDE_COMP_IDS for cid in nonpol_cids)
            if is_true_apo:
                if apo_best is None or res < apo_best["alt_resolution"]:
                    apo_best = {
                        "pair_type": "apo",
                        "alt_pdb": pid,
                        "alt_comp_id": "APO",
                        "alt_resolution": round(res, 3),
                        "alt_release_date": rel,
                        "ligand_tanimoto": 0.0,
                    }
            elif alt_lig_info is not None and alt_lig_info[1] < 0.40:
                if alt_best is None or res < alt_best["alt_resolution"]:
                    alt_best = {
                        "pair_type": "holo_alt",
                        "alt_pdb": pid,
                        "alt_comp_id": alt_lig_info[0],
                        "alt_resolution": round(res, 3),
                        "alt_release_date": rel,
                        "ligand_tanimoto": round(alt_lig_info[1], 3),
                    }
        chosen = apo_best if apo_best is not None else alt_best
        if chosen is not None:
            holo_clean = {k: v for k, v in holo.items() if k != "fp"}
            candidate_pairs.append({**holo_clean, **chosen})

    # Prioritize true Apo pairs first, then low-Tanimoto Holo-Alt, capping buffer at 80 pairs
    candidate_pairs.sort(key=lambda x: (0 if x["pair_type"] == "apo" else 1, x["alt_resolution"] + x["resolution"]))
    buffer_pairs = candidate_pairs[:80]
    n_apo = sum(1 for p in buffer_pairs if p["pair_type"] == "apo")
    print(f"Identified {len(candidate_pairs)} candidate pairs ({n_apo} apo in top 80 buffer). Downloading coordinate files...")

    # Download missing PDB files
    need_ids = sorted({p["pdb_id"] for p in buffer_pairs} | {p["alt_pdb"] for p in buffer_pairs})
    missing_ids = [pid for pid in need_ids if find_pdb_file(raw_dir, pid) is None]
    if missing_ids:
        for start in range(0, len(missing_ids), 40):
            batch = missing_ids[start : start + 40]
            run_pdb_tool("download_coordinate_files.py", ["--format", "pdb", "--ids", ",".join(batch), "--output_dir", str(raw_dir)])

    # Step 3: Kabsch alignment, conformational deformation check, and curation
    kept_rows: list[dict[str, Any]] = []
    used_comps = set(forbidden_comps)
    used_pdbs = set(forbidden_pdbs)
    rejected: list[dict[str, str]] = []

    for item in buffer_pairs:
        if len(kept_rows) >= args.target_count:
            break
        holo_pdb = item["pdb_id"]
        alt_pdb = item["alt_pdb"]
        comp_id = item["comp_id"]
        if comp_id in used_comps or holo_pdb in used_pdbs or alt_pdb in used_pdbs:
            continue

        f_holo = find_pdb_file(raw_dir, holo_pdb)
        f_alt = find_pdb_file(raw_dir, alt_pdb)
        if f_holo is None or f_alt is None:
            rejected.append({"pair": f"{holo_pdb}_{alt_pdb}", "reason": "missing_pdb_file"})
            continue

        holo_cur = extract_clean_receptor_and_ligand(f_holo, comp_id, item["smiles"])
        alt_cur = extract_clean_receptor_only(f_alt)
        if holo_cur is None or alt_cur is None:
            rejected.append({"pair": f"{holo_pdb}_{alt_pdb}", "reason": "curation_failed"})
            continue

        # Parse holo receptor atoms for matching
        holo_atoms: list[tuple[str, str, str, np.ndarray]] = []
        holo_rec_lines = holo_cur["rec_pdb"].splitlines()
        for ln in holo_rec_lines:
            if ln.startswith("ATOM  "):
                holo_atoms.append((ln[22:27].strip(), ln[17:20].strip(), ln[12:16].strip(), parse_pdb_xyz(ln)))

        lig_xyz = holo_cur["lig_mol"].GetConformer().GetPositions()
        # Pocket residues within 10.0 A of holo ligand (chain-agnostic fallback to (resseq, resname))
        pocket_res_keys: set[tuple[str, str]] = set()
        for resseq, resname, aname, xyz in holo_atoms:
            if float(np.min(np.linalg.norm(lig_xyz - xyz[None, :], axis=1))) <= 10.0:
                pocket_res_keys.add((resseq, resname))

        holo_ca_map: dict[tuple[str, str], np.ndarray] = {}
        holo_atom_map: dict[tuple[str, str, str], np.ndarray] = {}
        for resseq, resname, aname, xyz in holo_atoms:
            if (resseq, resname) in pocket_res_keys:
                holo_atom_map[(resseq, resname, aname)] = xyz
                if aname == "CA":
                    holo_ca_map[(resseq, resname)] = xyz

        alt_ca_map: dict[tuple[str, str], np.ndarray] = {}
        alt_atom_map: dict[tuple[str, str, str], np.ndarray] = {}
        for resseq, resname, aname, xyz, bf in alt_cur["atoms"]:
            if (resseq, resname) in pocket_res_keys:
                if (resseq, resname, aname) not in alt_atom_map:
                    alt_atom_map[(resseq, resname, aname)] = xyz
                if aname == "CA" and (resseq, resname) not in alt_ca_map:
                    alt_ca_map[(resseq, resname)] = xyz

        common_ca = sorted(set(holo_ca_map.keys()) & set(alt_ca_map.keys()))
        if len(common_ca) < 15:
            rejected.append({"pair": f"{holo_pdb}_{alt_pdb}", "reason": f"few_common_pocket_ca_{len(common_ca)}"})
            continue

        P_ca = np.vstack([alt_ca_map[k] for k in common_ca])
        Q_ca = np.vstack([holo_ca_map[k] for k in common_ca])
        R, t = kabsch_align(P_ca, Q_ca)
        P_ca_al = P_ca @ R.T + t
        pocket_ca_rmsd = float(np.sqrt(np.mean(np.sum((P_ca_al - Q_ca) ** 2, axis=1))))
        if pocket_ca_rmsd > 2.5:
            rejected.append({"pair": f"{holo_pdb}_{alt_pdb}", "reason": f"ca_rmsd_{pocket_ca_rmsd:.2f}"})
            continue

        # Measure pocket heavy-atom deformation after CA superposition
        common_heavy = sorted(set(holo_atom_map.keys()) & set(alt_atom_map.keys()))
        if len(common_heavy) < 50:
            rejected.append({"pair": f"{holo_pdb}_{alt_pdb}", "reason": "few_common_pocket_heavy"})
            continue
        P_hv = np.vstack([alt_atom_map[k] for k in common_heavy]) @ R.T + t
        Q_hv = np.vstack([holo_atom_map[k] for k in common_heavy])
        hv_dists = np.linalg.norm(P_hv - Q_hv, axis=1)
        pocket_heavy_rmsd = float(np.sqrt(np.mean(hv_dists ** 2)))
        max_sidechain_shift = float(np.max(hv_dists))
        if pocket_heavy_rmsd < 0.45 and max_sidechain_shift < 1.2:
            rejected.append({"pair": f"{holo_pdb}_{alt_pdb}", "reason": f"too_rigid_{pocket_heavy_rmsd:.2f}_{max_sidechain_shift:.2f}"})
            continue

        # Transform entire alt receptor coordinates into aligned holo frame
        alt_aligned_lines: list[str] = []
        alt_all_xyz: list[np.ndarray] = []
        alt_all_bf: list[float] = []
        for ln, (_, _, _, xyz, bf) in zip(alt_cur["lines"], alt_cur["atoms"]):
            xyz_al = xyz @ R.T + t
            alt_aligned_lines.append(format_pdb_line_xyz(ln, xyz_al))
            alt_all_xyz.append(xyz_al)
            alt_all_bf.append(bf)
        alt_xyz_arr = np.vstack(alt_all_xyz)
        alt_bf_arr = np.array(alt_all_bf, dtype=float)

        dists_alt_lig = np.sqrt(np.sum((alt_xyz_arr[:, None, :] - lig_xyz[None, :, :]) ** 2, axis=2))
        native_alt_min_dist = float(np.min(dists_alt_lig))
        alt_pocket_mask = np.min(dists_alt_lig, axis=1) <= 6.0
        if int(np.sum(alt_pocket_mask)) < 8 or native_alt_min_dist < 0.70:
            rejected.append({"pair": f"{holo_pdb}_{alt_pdb}", "reason": f"extreme_clash_or_empty_{native_alt_min_dist:.2f}"})
            continue

        alt_bf_mean = float(np.mean(alt_bf_arr[alt_pocket_mask]))

        # Slightly padded box (+10 A, min 22 A) for cross-docking flexibility exploration
        ctr = np.mean(lig_xyz, axis=0)
        spans = np.max(lig_xyz, axis=0) - np.min(lig_xyz, axis=0)
        bsz = np.maximum(22.0, spans + 10.0)
        box = {
            "center_x": round(float(ctr[0]), 3),
            "center_y": round(float(ctr[1]), 3),
            "center_z": round(float(ctr[2]), 3),
            "size_x": round(float(bsz[0]), 2),
            "size_y": round(float(bsz[1]), 2),
            "size_z": round(float(bsz[2]), 2),
        }

        pair_id = f"{holo_pdb}_vs_{alt_pdb}"
        pdir = pairs_dir / pair_id
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "holo_receptor.pdb").write_text(holo_cur["rec_pdb"], encoding="utf-8", newline="\n")
        (pdir / "alt_receptor_aligned.pdb").write_text("\n".join(alt_aligned_lines) + "\nEND\n", encoding="utf-8", newline="\n")
        (pdir / "ligand_native.pdb").write_text(holo_cur["lig_pdb"], encoding="utf-8", newline="\n")
        (pdir / "box.json").write_text(json.dumps(box, indent=2), encoding="utf-8", newline="\n")

        writer = Chem.SDWriter(str(pdir / "ligand_native.sdf"))
        lig_mol = holo_cur["lig_mol"]
        lig_mol.SetProp("_Name", f"{pair_id}_{comp_id}")
        writer.write(lig_mol)
        writer.close()

        meta = {
            "pair_id": pair_id,
            "pair_type": item["pair_type"],
            "holo_pdb": holo_pdb,
            "alt_pdb": alt_pdb,
            "alt_comp_id": item["alt_comp_id"],
            "uniprot_id": item["uniprot_id"],
            "comp_id": comp_id,
            "stratum": item["stratum"],
            "rot_bonds": item["rot_bonds"],
            "heavy_atoms": item["heavy_atoms"],
            "holo_resolution": item["resolution"],
            "alt_resolution": item["alt_resolution"],
            "ligand_tanimoto": item["ligand_tanimoto"],
            "matched_pocket_ca": len(common_ca),
            "pocket_ca_rmsd": round(pocket_ca_rmsd, 3),
            "pocket_heavy_rmsd": round(pocket_heavy_rmsd, 3),
            "max_sidechain_shift": round(max_sidechain_shift, 3),
            "native_alt_min_dist": round(native_alt_min_dist, 3),
            "alt_pocket_bfactor_mean": round(alt_bf_mean, 2),
            "holo_pocket_bfactor_mean": holo_cur["pocket_bfactor_mean"],
            "box": box,
        }
        (pdir / "pair_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
        kept_rows.append({k: v for k, v in meta.items() if k != "box"})
        used_comps.add(comp_id)
        used_pdbs.add(holo_pdb)
        used_pdbs.add(alt_pdb)
        print(
            f"[Bank2 {len(kept_rows):02d}/{args.target_count}] {pair_id} ({item['pair_type']:8s}) | "
            f"CA_RMSD={pocket_ca_rmsd:.2f} | Hv_RMSD={pocket_heavy_rmsd:.2f} | "
            f"MaxShift={max_sidechain_shift:.2f} | AltMinD={native_alt_min_dist:.2f}"
        )

    manifest_csv = out_dir / "bank2_manifest.csv"
    if kept_rows:
        with manifest_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(kept_rows[0].keys()))
            w.writeheader()
            w.writerows(kept_rows)

    summary = {
        "total_pairs": len(kept_rows),
        "n_apo": sum(1 for r in kept_rows if r["pair_type"] == "apo"),
        "n_holo_alt": sum(1 for r in kept_rows if r["pair_type"] == "holo_alt"),
        "rejected_count": len(rejected),
        "rejected_sample": rejected[:25],
    }
    (out_dir / "bank2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Curated Bank 2: {summary['total_pairs']} pairs ({summary['n_apo']} apo, {summary['n_holo_alt']} holo_alt) -> {manifest_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
