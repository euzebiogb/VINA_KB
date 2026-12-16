"""Expand Bank 2 Apo/Holo Cross-Docking Benchmark from N=20 to N=40 strictly disjoint from Train-Pre2020, Bank 1, and Bank 4."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import sys
import urllib.request
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.curate_bank1 import (
    EXCLUDE_COMP_IDS,
    PROTEIN_RESNAMES,
    analyze_smiles,
    extract_clean_receptor_and_ligand,
    find_pdb_file,
    parse_pdb_bfactor,
    parse_pdb_xyz,
)
from benchmark.scripts.curate_bank2_crossdocking import (
    extract_clean_receptor_only,
    format_pdb_line_xyz,
    kabsch_align,
)

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def rcsb_search(query: dict[str, Any], rows: int = 1000, sort_by: str | None = None) -> list[str]:
    payload: dict[str, Any] = {
        "query": query,
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": rows}, "results_content_type": ["experimental"]},
    }
    if sort_by:
        payload["request_options"]["sort"] = [{"sort_by": sort_by, "direction": "asc"}]
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
        if not raw.strip():
            return []
        data = json.loads(raw)
    return [x["identifier"] for x in (data.get("result_set") or []) if len(x.get("identifier", "")) == 4]


def rcsb_graphql(ids: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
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
        req = urllib.request.Request(
            "https://data.rcsb.org/graphql",
            data=json.dumps({"query": gql}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out.extend((data.get("data") or {}).get("entries") or [])
    return out


def download_pdb_gz(pdb_id: str, raw_dir: Path) -> Path | None:
    p_plain = find_pdb_file(raw_dir, pdb_id)
    if p_plain is not None:
        return p_plain
    dst = raw_dir / f"{pdb_id}.pdb.gz"
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb.gz"
    try:
        urllib.request.urlretrieve(url, dst)
        if dst.exists() and dst.stat().st_size > 200:
            return dst
    except Exception:
        if dst.exists():
            dst.unlink()
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank2-20-dir", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--bank1-manifest", required=True)
    parser.add_argument("--bank4-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-count", type=int, default=40)
    args = parser.parse_args()

    b2_old = Path(args.bank2_20_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    pairs_dir = out_dir / "pairs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir.mkdir(parents=True, exist_ok=True)

    # Copy existing pairs first (supports resuming from bank2_crossdocking_40 if partially filled)
    src_man = (out_dir / "bank2_manifest.csv") if (out_dir / "bank2_manifest.csv").exists() else (b2_old / "bank2_manifest.csv")
    kept_rows = list(csv.DictReader(src_man.open(encoding="utf-8")))
    for r in kept_rows:
        pid = r["pair_id"]
        src_p = b2_old / "pairs" / pid
        dst_p = pairs_dir / pid
        if not dst_p.exists() and src_p.exists():
            shutil.copytree(src_p, dst_p)

    # Copy raw pdb cache from old bank2 raw if available
    if (b2_old / "raw").exists():
        for fp in (b2_old / "raw").glob("*.pdb*"):
            if not (raw_dir / fp.name).exists():
                shutil.copy2(fp, raw_dir / fp.name)

    # Build strict exclusion sets across Train-Pre2020, Bank 1, Bank 4, and already kept Bank 2-20
    forbidden_pdbs: set[str] = set()
    forbidden_uniprots: set[str] = set()
    forbidden_comps: set[str] = set()
    for mpath in [args.train_manifest, args.bank1_manifest, args.bank4_manifest]:
        for row in csv.DictReader(Path(mpath).open(encoding="utf-8")):
            forbidden_pdbs.add(row["pdb_id"])
            if row.get("uniprot_id"):
                forbidden_uniprots.add(row["uniprot_id"])
            if row.get("comp_id"):
                forbidden_comps.add(row["comp_id"])
    for row in kept_rows:
        forbidden_pdbs.add(row["holo_pdb"])
        forbidden_pdbs.add(row["alt_pdb"])
        if row.get("uniprot_id"):
            forbidden_uniprots.add(row["uniprot_id"])
        if row.get("comp_id"):
            forbidden_comps.add(row["comp_id"])
        if row.get("alt_comp_id") and row["alt_comp_id"] != "APO":
            forbidden_comps.add(row["alt_comp_id"])

    print(f"Loaded {len(kept_rows)} existing Bank 2 pairs; exclusions: {len(forbidden_pdbs)} PDBs, {len(forbidden_uniprots)} UniProts.")

    # Reuse cached holo_metadata_v2.json if present, plus expand search to resolution <= 2.4
    holo_meta_cache = b2_old / "holo_metadata_v2.json"
    holo_entries: list[dict[str, Any]] = []
    if holo_meta_cache.exists():
        holo_entries.extend(json.loads(holo_meta_cache.read_text(encoding="utf-8")))
    seen_holo = {e["rcsb_id"] for e in holo_entries if "rcsb_id" in e}

    if len(kept_rows) < args.target_count:
        extra_q = {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": "2012-01-01T00:00:00Z"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less_or_equal", "value": "2024-11-30T23:59:59Z"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.6}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_atom_count", "operator": "less_or_equal", "value": 14000}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "greater_or_equal", "value": 200.0}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "less_or_equal", "value": 650.0}},
            ],
        }
        extra_ids = [pid for pid in rcsb_search(extra_q, rows=3200, sort_by="rcsb_entry_info.resolution_combined") if pid not in seen_holo and pid not in forbidden_pdbs]
        if extra_ids:
            holo_entries.extend(rcsb_graphql(extra_ids[:2400]))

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
                    "pdb_id": pdb_id, "comp_id": cid, "lig_name": cc.get("name", ""),
                    "resolution": round(res, 3), "release_date": rel, "uniprot_id": up,
                    "fp": mol_fp, **props,
                }
        if best_lig is not None:
            holo_by_uniprot[up] = best_lig

    cand_uniprots = list(holo_by_uniprot.keys())[:450]
    print(f"Found {len(holo_by_uniprot)} new candidate Holo UniProts; querying paired structures for top {len(cand_uniprots)}...")

    partner_ids: list[str] = []
    for start in range(0, len(cand_uniprots), 35):
        batch_up = cand_uniprots[start : start + 35]
        q = {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "in", "value": batch_up}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.4}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_atom_count", "operator": "less_or_equal", "value": 14000}},
            ],
        }
        partner_ids.extend(rcsb_search(q, rows=500))

    partner_ids = sorted(set(partner_ids) - forbidden_pdbs)
    print(f"Fetching GraphQL metadata for {len(partner_ids[:2500])} partner entries...")
    partner_entries = rcsb_graphql(partner_ids[:2500])

    by_up_partners: dict[str, list[dict[str, Any]]] = {}
    for entry in partner_entries:
        pid = entry["rcsb_id"]
        if pid in forbidden_pdbs:
            continue
        ups = []
        for pe in entry.get("polymer_entities") or []:
            ups.extend((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
        if not ups or ups[0] not in holo_by_uniprot:
            continue
        by_up_partners.setdefault(ups[0], []).append(entry)

    candidate_pairs: list[dict[str, Any]] = []
    for up, holo in holo_by_uniprot.items():
        apo_best = None
        for entry in by_up_partners.get(up, []):
            pid = entry["rcsb_id"]
            if pid == holo["pdb_id"]:
                continue
            res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
            res = float(res_list[0]) if res_list else 99.0
            rel = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
            nonpol_cids = []
            for npe in entry.get("nonpolymer_entities") or []:
                cid = ((npe.get("nonpolymer_comp") or {}).get("chem_comp") or {}).get("id") or ""
                if cid.strip():
                    nonpol_cids.append(cid.strip())
            if all(cid in EXCLUDE_COMP_IDS for cid in nonpol_cids):
                if apo_best is None or res < apo_best["alt_resolution"]:
                    apo_best = {
                        "pair_type": "apo", "alt_pdb": pid, "alt_comp_id": "APO",
                        "alt_resolution": round(res, 3), "alt_release_date": rel, "ligand_tanimoto": 0.0,
                    }
        if apo_best is not None:
            holo_clean = {k: v for k, v in holo.items() if k != "fp"}
            candidate_pairs.append({**holo_clean, **apo_best})

    candidate_pairs.sort(key=lambda x: x["alt_resolution"] + x["resolution"])
    print(f"Identified {len(candidate_pairs)} new true Apo candidate pairs. Curating until target={args.target_count}...")

    for item in candidate_pairs:
        if len(kept_rows) >= args.target_count:
            break
        holo_pdb, alt_pdb, comp_id = item["pdb_id"], item["alt_pdb"], item["comp_id"]
        if comp_id in forbidden_comps or holo_pdb in forbidden_pdbs or alt_pdb in forbidden_pdbs or item["uniprot_id"] in forbidden_uniprots:
            continue
        f_holo = download_pdb_gz(holo_pdb, raw_dir)
        f_alt = download_pdb_gz(alt_pdb, raw_dir)
        if f_holo is None or f_alt is None:
            continue
        holo_cur = extract_clean_receptor_and_ligand(f_holo, comp_id, item["smiles"])
        alt_cur = extract_clean_receptor_only(f_alt)
        if holo_cur is None or alt_cur is None:
            continue

        holo_atoms = [
            (ln[22:27].strip(), ln[17:20].strip(), ln[12:16].strip(), parse_pdb_xyz(ln))
            for ln in holo_cur["rec_pdb"].splitlines() if ln.startswith("ATOM  ")
        ]
        lig_xyz = holo_cur["lig_mol"].GetConformer().GetPositions()
        pocket_res_keys = {
            (rseq, rnm) for rseq, rnm, anm, xyz in holo_atoms
            if float(np.min(np.linalg.norm(lig_xyz - xyz[None, :], axis=1))) <= 10.0
        }
        holo_ca_map, holo_atom_map = {}, {}
        for rseq, rnm, anm, xyz in holo_atoms:
            if (rseq, rnm) in pocket_res_keys:
                holo_atom_map[(rseq, rnm, anm)] = xyz
                if anm == "CA":
                    holo_ca_map[(rseq, rnm)] = xyz
        alt_ca_map, alt_atom_map = {}, {}
        for rseq, rnm, anm, xyz, _ in alt_cur["atoms"]:
            if (rseq, rnm) in pocket_res_keys:
                alt_atom_map.setdefault((rseq, rnm, anm), xyz)
                if anm == "CA":
                    alt_ca_map.setdefault((rseq, rnm), xyz)

        common_ca = sorted(set(holo_ca_map) & set(alt_ca_map))
        if len(common_ca) < 15:
            continue
        R, t = kabsch_align(np.vstack([alt_ca_map[k] for k in common_ca]), np.vstack([holo_ca_map[k] for k in common_ca]))
        P_ca_al = np.vstack([alt_ca_map[k] for k in common_ca]) @ R.T + t
        pocket_ca_rmsd = float(np.sqrt(np.mean(np.sum((P_ca_al - np.vstack([holo_ca_map[k] for k in common_ca])) ** 2, axis=1))))
        if pocket_ca_rmsd > 2.5:
            continue
        common_heavy = sorted(set(holo_atom_map) & set(alt_atom_map))
        if len(common_heavy) < 50:
            continue
        hv_dists = np.linalg.norm((np.vstack([alt_atom_map[k] for k in common_heavy]) @ R.T + t) - np.vstack([holo_atom_map[k] for k in common_heavy]), axis=1)
        pocket_heavy_rmsd = float(np.sqrt(np.mean(hv_dists ** 2)))
        max_sidechain_shift = float(np.max(hv_dists))
        if pocket_heavy_rmsd < 0.45 and max_sidechain_shift < 1.2:
            continue

        alt_aligned_lines, alt_all_xyz, alt_all_bf = [], [], []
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
            continue

        ctr = np.mean(lig_xyz, axis=0)
        bsz = np.maximum(22.0, (np.max(lig_xyz, axis=0) - np.min(lig_xyz, axis=0)) + 10.0)
        box = {
            "center_x": round(float(ctr[0]), 3), "center_y": round(float(ctr[1]), 3), "center_z": round(float(ctr[2]), 3),
            "size_x": round(float(bsz[0]), 2), "size_y": round(float(bsz[1]), 2), "size_z": round(float(bsz[2]), 2),
        }
        pair_id = f"{holo_pdb}_vs_{alt_pdb}"
        pdir = pairs_dir / pair_id
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "holo_receptor.pdb").write_text(holo_cur["rec_pdb"], encoding="utf-8", newline="\n")
        (pdir / "alt_receptor_aligned.pdb").write_text("\n".join(alt_aligned_lines) + "\nEND\n", encoding="utf-8", newline="\n")
        (pdir / "ligand_native.pdb").write_text(holo_cur["lig_pdb"], encoding="utf-8", newline="\n")
        (pdir / "box.json").write_text(json.dumps(box, indent=2), encoding="utf-8", newline="\n")
        w_sdf = Chem.SDWriter(str(pdir / "ligand_native.sdf"))
        lig_mol = holo_cur["lig_mol"]
        lig_mol.SetProp("_Name", f"{pair_id}_{comp_id}")
        w_sdf.write(lig_mol)
        w_sdf.close()

        meta = {
            "pair_id": pair_id, "pair_type": "apo", "holo_pdb": holo_pdb, "alt_pdb": alt_pdb,
            "alt_comp_id": "APO", "uniprot_id": item["uniprot_id"], "comp_id": comp_id,
            "stratum": item["stratum"], "rot_bonds": item["rot_bonds"], "heavy_atoms": item["heavy_atoms"],
            "holo_resolution": item["resolution"], "alt_resolution": item["alt_resolution"], "ligand_tanimoto": 0.0,
            "matched_pocket_ca": len(common_ca), "pocket_ca_rmsd": round(pocket_ca_rmsd, 3),
            "pocket_heavy_rmsd": round(pocket_heavy_rmsd, 3), "max_sidechain_shift": round(max_sidechain_shift, 3),
            "native_alt_min_dist": round(native_alt_min_dist, 3),
            "alt_pocket_bfactor_mean": round(float(np.mean(alt_bf_arr[alt_pocket_mask])), 2),
            "holo_pocket_bfactor_mean": holo_cur["pocket_bfactor_mean"],
        }
        (pdir / "pair_meta.json").write_text(json.dumps({**meta, "box": box}, indent=2), encoding="utf-8", newline="\n")
        kept_rows.append(meta)
        forbidden_comps.add(comp_id)
        forbidden_pdbs.update([holo_pdb, alt_pdb])
        forbidden_uniprots.add(item["uniprot_id"])
        print(f"[Bank2-40 {len(kept_rows):02d}/{args.target_count}] {pair_id} | Hv_RMSD={pocket_heavy_rmsd:.2f} | AltMinD={native_alt_min_dist:.2f}")

    manifest_csv = out_dir / "bank2_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kept_rows[0].keys()))
        w.writeheader()
        w.writerows(kept_rows)
    print(f"Done: {len(kept_rows)} Bank 2 pairs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
