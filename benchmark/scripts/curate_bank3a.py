"""Curate Bank 3A: Leak-proof RCSB Kd/Ki Temporal Affinity Scoring Split (Pre-2020 Cal N=90, Post-2020 Test N=110)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import urllib.request
from typing import Any

from rdkit import Chem
from rdkit.Chem import inchi

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.curate_bank1 import (
    EXCLUDE_COMP_IDS,
    analyze_smiles,
    extract_clean_receptor_and_ligand,
)
from benchmark.scripts.curate_posebusters import fetch_structure

UNIT_MULT_M = {
    "M": 1.0,
    "mM": 1e-3,
    "uM": 1e-6,
    "µM": 1e-6,
    "nM": 1e-9,
    "pM": 1e-12,
    "fM": 1e-15,
}


def rcsb_search(query: dict[str, Any], rows: int = 2000, sort_by: str | None = None) -> list[str]:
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
        data = json.loads(raw) if raw.strip() else {}
    return [x["identifier"] for x in (data.get("result_set") or []) if len(x.get("identifier", "")) == 4]


def rcsb_graphql_affinity(ids: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for start in range(0, len(ids), 100):
        batch = ids[start : start + 100]
        gql = (
            f"{{ entries(entry_ids: {json.dumps(batch)}) {{ "
            "rcsb_id rcsb_entry_info { resolution_combined deposited_atom_count } "
            "rcsb_accession_info { initial_release_date } "
            "rcsb_binding_affinity { type value unit comp_id } "
            "polymer_entities { rcsb_polymer_entity_container_identifiers { uniprot_ids } } "
            "nonpolymer_entities { nonpolymer_comp { chem_comp { id name formula_weight } "
            "rcsb_chem_comp_descriptor { SMILES_stereo SMILES InChIKey } } } "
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


def collect_split(
    entries: list[dict[str, Any]],
    target_n: int,
    split_name: str,
    forbidden_pdbs: set[str],
    forbidden_up_ikey: set[tuple[str, str]],
    raw_dir: Path,
    comp_dir: Path,
    used_pdbs: set[str],
    used_up_comp: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in entries:
        if len(rows) >= target_n:
            break
        pdb_id = entry.get("rcsb_id", "")
        if len(pdb_id) != 4 or pdb_id in forbidden_pdbs or pdb_id in used_pdbs:
            continue
        atom_cnt = int((entry.get("rcsb_entry_info") or {}).get("deposited_atom_count") or 0)
        if atom_cnt > 15000:
            continue
        res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res = float(res_list[0]) if res_list else 99.0
        rel_date = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
        ups = []
        for pe in entry.get("polymer_entities") or []:
            ups.extend((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
        if not ups:
            continue
        up = ups[0]

        lig_map: dict[str, dict[str, Any]] = {}
        for npe in entry.get("nonpolymer_entities") or []:
            nc = npe.get("nonpolymer_comp") or {}
            cc = nc.get("chem_comp") or {}
            cid = (cc.get("id") or "").strip().upper()
            if not cid or cid in EXCLUDE_COMP_IDS:
                continue
            desc = nc.get("rcsb_chem_comp_descriptor") or {}
            smi = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
            props = analyze_smiles(smi)
            if props is None:
                continue
            ikey = desc.get("InChIKey") or ""
            if not ikey:
                mol = Chem.MolFromSmiles(props["smiles"])
                ikey = inchi.MolToInchiKey(mol) if mol is not None else ""
            lig_map[cid] = {"comp_id": cid, "inchikey": ikey, **props}

        chosen_aff = None
        for aff in entry.get("rcsb_binding_affinity") or []:
            atype = aff.get("type")
            val = aff.get("value")
            unit = aff.get("unit")
            cid = (aff.get("comp_id") or "").strip().upper()
            if atype not in ("Kd", "Ki") or val is None or unit not in UNIT_MULT_M or cid not in lig_map:
                continue
            molar = float(val) * UNIT_MULT_M[unit]
            if not (1e-12 <= molar <= 1e-2):
                continue
            pk = -math.log10(molar)
            if not (2.0 <= pk <= 12.0):
                continue
            chosen_aff = (atype, float(val), unit, round(pk, 4), lig_map[cid])
            break
        if chosen_aff is None:
            continue
        atype, aval, aunit, pk, linfo = chosen_aff
        if (up, linfo["inchikey"]) in forbidden_up_ikey:
            continue
        # Cap at max 2 complexes per (UniProt, comp_id) across splits to preserve chemical diversity
        if (up, linfo["comp_id"]) in used_up_comp:
            continue

        f_path = fetch_structure(pdb_id, raw_dir)
        if f_path is None:
            continue
        cur = extract_clean_receptor_and_ligand(f_path, linfo["comp_id"], linfo["smiles"])
        if cur is None:
            continue

        cdir = comp_dir / f"{pdb_id}_{linfo['comp_id']}"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "receptor.pdb").write_text(cur["rec_pdb"], encoding="utf-8", newline="\n")
        (cdir / "ligand_native.pdb").write_text(cur["lig_pdb"], encoding="utf-8", newline="\n")
        (cdir / "box.json").write_text(json.dumps(cur["box"], indent=2), encoding="utf-8", newline="\n")
        w_sdf = Chem.SDWriter(str(cdir / "ligand_native.sdf"))
        mol = cur["lig_mol"]
        mol.SetProp("_Name", f"{pdb_id}_{linfo['comp_id']}")
        w_sdf.write(mol)
        w_sdf.close()

        used_pdbs.add(pdb_id)
        used_up_comp.add((up, linfo["comp_id"]))
        rows.append({
            "complex_id": f"{pdb_id}_{linfo['comp_id']}",
            "split": split_name,
            "pdb_id": pdb_id,
            "comp_id": linfo["comp_id"],
            "uniprot_id": up,
            "release_date": rel_date,
            "resolution": round(res, 3),
            "aff_type": atype,
            "aff_val": aval,
            "aff_unit": aunit,
            "pk_exp": pk,
            "inchikey": linfo["inchikey"],
            **{k: v for k, v in linfo.items() if k not in ("comp_id", "inchikey")},
        })
        if len(rows) % 20 == 0:
            print(f"[Bank3A {split_name}] {len(rows)}/{target_n} curated...")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--bank1-manifest", required=True)
    parser.add_argument("--bank4-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cal-n", type=int, default=90)
    parser.add_argument("--test-n", type=int, default=110)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    comp_dir = out_dir / "complexes"
    raw_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    forbidden_pdbs: set[str] = set()
    forbidden_up_ikey: set[tuple[str, str]] = set()
    for p in [args.train_manifest, args.bank1_manifest, args.bank4_manifest]:
        for r in csv.DictReader(Path(p).open(encoding="utf-8")):
            forbidden_pdbs.add(r["pdb_id"])
            up = r.get("uniprot_id", "")
            smi = r.get("smiles", "")
            mol = Chem.MolFromSmiles(smi) if smi else None
            if up and mol is not None:
                forbidden_up_ikey.add((up, inchi.MolToInchiKey(mol)))

    base_nodes = [
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_binding_affinity.type", "operator": "in", "value": ["Kd", "Ki"]}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.5}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_atom_count", "operator": "less_or_equal", "value": 15000}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "greater_or_equal", "value": 180.0}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "less_or_equal", "value": 600.0}},
    ]

    cal_q = {
        "type": "group", "logical_operator": "and",
        "nodes": base_nodes + [
            {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less", "value": "2020-01-01T00:00:00Z"}},
        ],
    }
    test_q = {
        "type": "group", "logical_operator": "and",
        "nodes": base_nodes + [
            {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": "2020-01-01T00:00:00Z"}},
        ],
    }

    cal_ids = [pid for pid in rcsb_search(cal_q, rows=900, sort_by="rcsb_entry_info.resolution_combined") if pid not in forbidden_pdbs]
    test_ids = [pid for pid in rcsb_search(test_q, rows=900, sort_by="rcsb_entry_info.resolution_combined") if pid not in forbidden_pdbs]
    print(f"RCSB affinity candidates: pre-2020={len(cal_ids)}, post-2020={len(test_ids)}")

    cal_entries = rcsb_graphql_affinity(cal_ids[:650])
    test_entries = rcsb_graphql_affinity(test_ids[:650])

    used_pdbs: set[str] = set()
    used_up_comp: set[tuple[str, str]] = set()
    cal_rows = collect_split(cal_entries, args.cal_n, "cal_pre2020", forbidden_pdbs, forbidden_up_ikey, raw_dir, comp_dir, used_pdbs, used_up_comp)
    test_rows = collect_split(test_entries, args.test_n, "test_post2020", forbidden_pdbs, forbidden_up_ikey, raw_dir, comp_dir, used_pdbs, used_up_comp)

    all_rows = cal_rows + test_rows
    manifest_csv = out_dir / "bank3a_manifest.csv"
    if all_rows:
        with manifest_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print(f"Bank 3A curated: cal_pre2020={len(cal_rows)}, test_post2020={len(test_rows)} -> {manifest_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
