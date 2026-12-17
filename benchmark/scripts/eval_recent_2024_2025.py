#!/usr/bin/env python3
"""Strictly Blind 2024-2025 Complex Structure Benchmark: Vina-KB V9.1 (--mode auto) vs Vanilla Vina V0.

Zero-leakage rules:
- Programmatically excludes ALL 621 PDBs used in Train-Pre2020, Bank 1, Bank 2-40, Bank 4, PoseBusters,
  Disjoint-Cal-31, and OOD-47.
- Verifies RCSB initial_release_date >= 2024-01-01 for every entry.
- Deduplicates by primary UniProt accession within each domain to prevent series inflation.
- Generates ALL starting ligand 3D structures strictly from canonical 2D SMILES.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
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
sys.path.insert(0, str(WORK_ROOT / "benchmark" / "scripts"))
sys.path.insert(0, str(WORK_ROOT / "vina_kb_v7"))
sys.path.insert(0, str(WORK_ROOT / "vina_kb_v8"))

from calibrate_v9_disjoint import (  # noqa: E402
    COFACTORS_KEEP,
    METALS_KEEP,
    SOLVENT_BUFFER_RES,
    load_forbidden_pdbs,
)
from conformer_ensemble import analyze_ligand_conformer_class  # noqa: E402
from extract_v7_features import extract_pocket_features  # noqa: E402
from run_benchmark_v0 import build_pdbqt_to_native_map, split_pdbqt_models  # noqa: E402
from run_posebusters_v6 import VDW_MAP, parse_pdbqt_heavy_coords, parse_rec_heavy  # noqa: E402
from stats_and_pb_eval import check_posebusters_validity, mcnemar_exact, wilcoxon_p  # noqa: E402
from vina_kb_screen import _postprocess_receptor_pdbqt, _sdf_to_pdbqt  # noqa: E402


DOMAIN_CANDIDATES: list[tuple[str, list[str], int]] = [
    (
        "P450_Heme",
        ["8Q5J", "8CKN", "8Q6Y", "9RXH", "9CJG", "8Q6Z", "8YHN", "9CV8", "8S4M", "8K1X", "9NJW"],
        5,
    ),
    (
        "Metallo_Binuc_Zn",
        ["8PGP", "8P92", "8PA3", "8PH3", "8PGN", "9GKY", "9EFR", "9EGF", "9DM6", "9CBK", "9GZ5", "8OKQ", "8QH8", "8ROW", "9GFW", "9CSX"],
        5,
    ),
    (
        "Prot_DNA_Hybrid",
        ["8CPG", "8VMS", "8PNA", "8VMP", "8XWC", "8Q9N", "9BS2", "8V7G", "9JL7", "8IJP", "8TFD", "8UUC", "9F7G", "9J89", "9QAM", "9BQ7"],
        5,
    ),
    (
        "RNA_Apt_Ribo",
        ["9EN6", "8PFQ", "8VJT", "8QMH", "8VAW", "8YNO", "8PFK", "9E5O", "9MDY", "9K8Z", "8VAX", "8TE0", "9E5I", "8FEQ", "8QMI", "9KKZ", "8TSV", "9OL2", "9LKE", "8KHH"],
        5,
    ),
    (
        "Macrocycle_2024",
        ["8V9F", "8V92", "9GPQ", "9GPU", "8QR7", "8QRB", "9GPM", "9GQJ", "9QD9", "8ZQ8", "9QB5", "9OXQ", "9DCW", "9DEK"],
        5,
    ),
    (
        "Allosteric_Modern",
        ["8QTG", "9OWB", "8YD9", "8P3E", "9EEY", "9DOL", "8JB3", "9DCX", "8P41", "8VQ3", "8X3M", "9CU3", "9YDQ", "8TK3", "9NYM", "9EJZ", "8T5B", "8XFD", "9GUC"],
        5,
    ),
]


def fetch_bytes(url: str, dest: Path | None = None, timeout: int = 25) -> bytes | None:
    if dest is not None and dest.exists() and dest.stat().st_size > 10:
        return dest.read_bytes()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "VinaKB-Recent2024/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if dest is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        return data
    except Exception:
        return None


def fetch_json(url: str, dest: Path, timeout: int = 20) -> Any:
    raw = fetch_bytes(url, dest, timeout=timeout)
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


def rcsb_search_2024(query_text: str, rows: int = 20) -> list[str]:
    payload = json.dumps({
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "full_text", "parameters": {"value": query_text}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": "2024-01-01"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.5}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater_or_equal", "value": 1}},
            ],
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": rows}},
    }).encode("utf-8")
    try:
        req = urllib.request.Request(
            "https://search.rcsb.org/rcsbsearch/v2/query",
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "VinaKB-Recent2024/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(x["identifier"]).upper() for x in data.get("result_set", [])]
    except Exception:
        return []


def get_entry_meta(pdb_id: str, cache_dir: Path) -> tuple[str, str, bool]:
    """Return (initial_release_date, primary_uniprot_or_title_key, has_uniprot)."""
    entry = fetch_json(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}", cache_dir / f"entry_{pdb_id}.json")
    if not entry:
        return "", "", False
    rel = str(entry.get("rcsb_accession_info", {}).get("initial_release_date", ""))[:10]
    poly = fetch_json(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/1", cache_dir / f"poly1_{pdb_id}.json")
    uid = ""
    has_up = False
    if poly:
        uids = poly.get("rcsb_polymer_entity_container_identifiers", {}).get("uniprot_ids", [])
        if uids:
            uid = str(uids[0])
            has_up = True
    if not uid:
        uid = str(entry.get("struct", {}).get("title", pdb_id)).strip().lower()[:80]
    return rel, uid, has_up


def get_chemcomp_smiles(resname: str, chem_dir: Path) -> str | None:
    info = fetch_json(f"https://data.rcsb.org/rest/v1/core/chemcomp/{resname}", chem_dir / f"{resname}.json")
    if not info:
        return None
    descs = info.get("rcsb_chem_comp_descriptor", {})
    for k in ("SMILES_stereo", "SMILES", "smilesstereo", "smiles"):
        if descs.get(k):
            return str(descs[k])
    return None


def parse_best_recent_ligand(pdb_path: Path, domain: str) -> tuple[str, str, str, list[str], list[str]] | None:
    lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    poly_lines: list[str] = []
    het_groups: dict[tuple[str, str, str], list[str]] = {}
    metal_cof_lines: list[str] = []
    always_cof = {"HEM", "HEC", "HEA", "NDP", "NAP", "NAD"}
    extra_cof = always_cof if domain == "RNA_Apt_Ribo" else (always_cof | COFACTORS_KEEP | {"FAD", "FMN", "GTP", "ATP", "GDP", "AMP"})

    for ln in lines:
        if ln.startswith("MODEL ") and poly_lines:
            continue
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith("ATOM  "):
            if ln[16] not in (" ", "A"):
                continue
            poly_lines.append(ln[:16] + " " + ln[17:])
        elif ln.startswith("HETATM"):
            if ln[16] not in (" ", "A"):
                continue
            rname = ln[17:20].strip().upper()
            chain = ln[21:22].strip()
            rseq = ln[22:26].strip()
            if rname in METALS_KEEP or rname in extra_cof:
                metal_cof_lines.append(ln[:16] + " " + ln[17:])
                continue
            if rname in SOLVENT_BUFFER_RES:
                continue
            elem = ln[76:78].strip() if len(ln) >= 78 else ""
            aname = ln[12:16].strip()
            if elem == "H" or aname.startswith("H"):
                continue
            het_groups.setdefault((rname, chain, rseq), []).append(ln[:16] + " " + ln[17:])

    if not het_groups or not poly_lines:
        return None

    # Exclude common cofactors/buffers only if another real drug-like HETATM exists; otherwise pick largest HETATM group
    best_key, best_lines = max(het_groups.items(), key=lambda kv: len(kv[1]))
    rname, chain, rseq = best_key
    if not (10 <= len(best_lines) <= 68):
        return None

    lig_xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in best_lines], dtype=float)
    ctr = np.mean(lig_xyz, axis=0)

    rec_heavy_xyz = np.array(
        [[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in poly_lines
         if (l[76:78].strip() if len(l) >= 78 else "") != "H" and not l[12:16].strip().startswith("H")],
        dtype=float,
    )
    if len(rec_heavy_xyz) == 0:
        return None
    dmat = np.sqrt(np.sum((lig_xyz[:, None, :] - rec_heavy_xyz[None, :, :]) ** 2, axis=2))
    if float(np.min(dmat)) < 1.35:
        return None

    kept_rec = list(poly_lines)
    for mc in metal_cof_lines:
        try:
            p = np.array([float(mc[30:38]), float(mc[38:46]), float(mc[46:54])], dtype=float)
            if float(np.linalg.norm(p - ctr)) <= 22.0:
                kept_rec.append(mc)
        except ValueError:
            pass
    return rname, chain, rseq, best_lines, kept_rec


def prepare_recent_complex(
    pdb_id: str,
    domain: str,
    rel_date: str,
    uid: str,
    out_root: Path,
    raw_dir: Path,
    chem_dir: Path,
    obabel_bin: str,
) -> dict[str, Any] | None:
    pdb_file = raw_dir / f"{pdb_id}.pdb"
    if fetch_bytes(f"https://files.rcsb.org/download/{pdb_id}.pdb", pdb_file) is None:
        return None

    parsed = parse_best_recent_ligand(pdb_file, domain)
    if parsed is None:
        return None
    rname, _, _, lig_lines, rec_lines = parsed

    smi_raw = get_chemcomp_smiles(rname, chem_dir)
    if not smi_raw:
        return None
    mol_tpl = Chem.MolFromSmiles(smi_raw)
    if mol_tpl is None:
        return None
    mol_tpl = Chem.RemoveHs(mol_tpl)
    smi_canon = Chem.MolToSmiles(mol_tpl)

    lig_block = "\n".join(lig_lines) + "\nEND\n"
    mol_raw = Chem.MolFromPDBBlock(lig_block, removeHs=True, sanitize=False)
    if mol_raw is None:
        return None
    try:
        Chem.SanitizeMol(mol_raw)
    except Exception:
        pass
    mol_cryst = None
    try:
        mol_cryst = AllChem.AssignBondOrdersFromTemplate(mol_tpl, mol_raw)
    except Exception:
        tpdb = raw_dir / f"_tmp_{pdb_id}_{rname}.pdb"
        tsdf = raw_dir / f"_tmp_{pdb_id}_{rname}.sdf"
        tpdb.write_text(lig_block, encoding="utf-8")
        subprocess.run([obabel_bin, str(tpdb), "-O", str(tsdf)], capture_output=True, check=False)
        if tsdf.exists() and tsdf.stat().st_size > 20:
            m_ob = Chem.MolFromMolFile(str(tsdf), removeHs=True, sanitize=False)
            if m_ob is not None:
                try:
                    mol_cryst = AllChem.AssignBondOrdersFromTemplate(mol_tpl, m_ob)
                except Exception:
                    rw = Chem.RWMol(m_ob)
                    for b in rw.GetBonds():
                        b.SetBondType(Chem.BondType.SINGLE)
                        b.SetIsAromatic(False)
                    for a in rw.GetAtoms():
                        a.SetIsAromatic(False)
                        a.SetFormalCharge(0)
                    try:
                        mol_cryst = AllChem.AssignBondOrdersFromTemplate(mol_tpl, rw.GetMol())
                    except Exception:
                        mol_cryst = None
    if mol_cryst is None or mol_cryst.GetNumHeavyAtoms() != mol_tpl.GetNumHeavyAtoms():
        return None

    cid = f"{pdb_id}_{rname}"
    cdir = out_root / "complexes" / cid
    cdir.mkdir(parents=True, exist_ok=True)
    rec_pdb = cdir / "receptor.pdb"
    rec_pdbqt = cdir / "receptor.pdbqt"
    rec_pdb.write_text("\n".join(rec_lines) + "\nEND\n", encoding="utf-8")
    if not rec_pdbqt.exists():
        proc = subprocess.run([obabel_bin, str(rec_pdb), "-xr", "-p", "7.4", "-O", str(rec_pdbqt)], capture_output=True, check=False)
        if proc.returncode != 0 or not rec_pdbqt.exists() or rec_pdbqt.stat().st_size < 100:
            subprocess.run([obabel_bin, str(rec_pdb), "-xr", "-O", str(rec_pdbqt)], check=True, capture_output=True)
        _postprocess_receptor_pdbqt(rec_pdbqt, rec_pdb)

    cryst_sdf = cdir / "ligand_crystal.sdf"
    w = Chem.SDWriter(str(cryst_sdf))
    mol_cryst.SetProp("_Name", cid)
    w.write(mol_cryst)
    w.close()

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

    pkt_feats = extract_pocket_features(rec_pdb, box)
    cls_info = analyze_ligand_conformer_class(mol_tpl)

    # Physical domain guards so each cohort evaluates real chemistry
    if domain == "P450_Heme" and (int(pkt_feats.get("has_cofactor_8A", 0)) < 1 or float(pkt_feats.get("n_metals_8A", 0.0)) < 1.0):
        return None
    if domain == "Metallo_Binuc_Zn" and float(pkt_feats.get("n_metals_8A", 0.0)) < 1.0:
        return None
    if domain == "Prot_DNA_Hybrid" and float(pkt_feats.get("na_atom_frac_10A", 0.0)) < 0.05:
        return None
    if domain == "Macrocycle_2024" and int(cls_info["max_ring_size"]) < 10:
        return None
    if domain == "RNA_Apt_Ribo" and float(pkt_feats.get("na_atom_frac_10A", 0.0)) < 0.25:
        return None

    smi_file = cdir / "ligand.smi"
    smi_file.write_text(f"{smi_canon}\t{cid}\n", encoding="utf-8")

    # Build a clean single SMILES-embedded ligand_v0.sdf/.pdbqt for Vanilla Vina V0 head-to-head
    mh = Chem.AddHs(Chem.MolFromSmiles(smi_canon))
    prm = AllChem.ETKDGv3()
    prm.randomSeed = 42
    if int(cls_info["max_ring_size"]) >= 10:
        prm.useMacrocycleTorsions = True
    if AllChem.EmbedMolecule(mh, prm) != 0:
        AllChem.EmbedMolecule(mh, useRandomCoords=True, randomSeed=42)
    try:
        AllChem.MMFFOptimizeMolecule(mh, mmffVariant="MMFF94s", maxIters=200)
    except Exception:
        pass
    m_v0 = Chem.RemoveHs(mh)
    v0_sdf = cdir / "ligand_v0.sdf"
    v0_pdbqt = cdir / "ligand_v0.pdbqt"
    wv0 = Chem.SDWriter(str(v0_sdf))
    m_v0.SetProp("_Name", cid)
    wv0.write(m_v0)
    wv0.close()
    _sdf_to_pdbqt(obabel_bin, v0_sdf, v0_pdbqt)

    meta = {
        "complex_id": cid,
        "pdb_id": pdb_id,
        "resname": rname,
        "domain": domain,
        "release_date": rel_date,
        "uniprot_or_title": uid,
        "smiles": smi_canon,
        "max_ring_size": int(cls_info["max_ring_size"]),
        "n_metals_8A": int(pkt_feats["n_metals_8A"]),
        "na_atom_frac_10A": float(pkt_feats["na_atom_frac_10A"]),
        "has_cofactor_8A": int(pkt_feats["has_cofactor_8A"]),
        "cdir": str(cdir),
        "rec_pdb": str(rec_pdb),
        "rec_pdbqt": str(rec_pdbqt),
        "cryst_sdf": str(cryst_sdf),
        "smi_file": str(smi_file),
        "v0_sdf": str(v0_sdf),
        "v0_pdbqt": str(v0_pdbqt),
        "box": box,
    }
    (cdir / "recent_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def compute_sym_rmsd_mol(mol_ref: Chem.Mol, mol_probe: Chem.Mol) -> float:
    try:
        return float(rdMolAlign.CalcRMS(Chem.RemoveHs(mol_probe), Chem.RemoveHs(mol_ref)))
    except Exception:
        p1 = Chem.RemoveHs(mol_probe).GetConformer().GetPositions()
        p2 = Chem.RemoveHs(mol_ref).GetConformer().GetPositions()
        if p1.shape == p2.shape:
            return float(np.sqrt(np.mean(np.sum((p1 - p2) ** 2, axis=1))))
        return 99.9


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vina_bin", default="/home/euzebiogb/vina_kb_work/vina_src_v9/build/linux/release/vina_cpu")
    parser.add_argument("--weights_file", default="/home/euzebiogb/vina_kb_work/weights/v22_weights.txt")
    parser.add_argument("--v7_model", default="/home/euzebiogb/vina_kb_work/vina_kb_v7/v7_router_model.json")
    parser.add_argument("--out_dir", default="/home/euzebiogb/vina_kb_work/recent_2024_2025")
    parser.add_argument("--res_dir", default="/home/euzebiogb/vina_kb_work/results_recent_2024_2025")
    parser.add_argument("--cpu", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    res_dir = Path(args.res_dir).resolve()
    raw_dir = out_dir / "raw_pdbs"
    chem_dir = out_dir / "chem_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    chem_dir.mkdir(parents=True, exist_ok=True)

    obabel_bin = shutil.which("obabel")
    if not obabel_bin:
        cand = Path(sys.executable).resolve().parent / "obabel"
        obabel_bin = str(cand) if cand.exists() else "obabel"

    forbidden = load_forbidden_pdbs(WORK_ROOT)
    disj_man = WORK_ROOT / "disjoint_v9" / "disjoint_manifest.json"
    if disj_man.exists():
        for m in json.loads(disj_man.read_text(encoding="utf-8")):
            forbidden.add(str(m["pdb_id"]).upper())
    print(f"[Recent-2024-2025] Exclusion set: N={len(forbidden)} PDBs (0 overlap enforced)", flush=True)

    man_path = out_dir / "recent_manifest.json"
    metas: list[dict[str, Any]] = []
    if man_path.exists():
        cached = json.loads(man_path.read_text(encoding="utf-8"))
        if len(cached) >= 20:
            for m in cached:
                assert m["pdb_id"].upper() not in forbidden
                assert m["release_date"] >= "2024-01-01"
            metas = cached
            print(f"[Recent-2024-2025] Loaded cached manifest: N={len(metas)}", flush=True)

    if not metas:
        used_pdbs: set[str] = set()
        for dom_name, cand_pool, target_n in DOMAIN_CANDIDATES:
            got = 0
            seen_keys: set[str] = set()
            for pdb_id in cand_pool:
                if got >= target_n:
                    break
                p_up = pdb_id.upper()
                if p_up in forbidden or p_up in used_pdbs:
                    continue
                rel_date, uid, has_up = get_entry_meta(p_up, chem_dir)
                if not rel_date or rel_date < "2024-01-01":
                    continue
                # Pre-filter deduplication for protein UniProt targets (macrocycles/RNA dedup after knowing rname)
                if has_up and dom_name != "Macrocycle_2024" and uid in seen_keys:
                    continue
                meta = prepare_recent_complex(p_up, dom_name, rel_date, uid, out_dir, raw_dir, chem_dir, obabel_bin)
                if meta is not None:
                    dedup_key = meta["resname"] if dom_name == "Macrocycle_2024" else (uid if has_up else f"{uid}::{meta['resname']}")
                    if dedup_key in seen_keys:
                        continue
                    metas.append(meta)
                    used_pdbs.add(p_up)
                    seen_keys.add(dedup_key)
                    got += 1
                    print(
                        f"  [{dom_name} {got}/{target_n}] {meta['complex_id']} ({rel_date}, key={dedup_key[:24]}, "
                        f"met={meta['n_metals_8A']}, cof={meta['has_cofactor_8A']}, na={meta['na_atom_frac_10A']:.2f}, ring={meta['max_ring_size']})",
                        flush=True,
                    )
        assert all(m["pdb_id"].upper() not in forbidden and m["release_date"] >= "2024-01-01" for m in metas)
        man_path.write_text(json.dumps(metas, indent=2), encoding="utf-8")

    print(f"[Recent-2024-2025] Benchmarking N={len(metas)} strictly 2024-2025 blind complexes vs Vanilla Vina V0", flush=True)
    rows = []
    for idx, it in enumerate(metas, 1):
        cid = it["complex_id"]
        cdir = Path(it["cdir"])
        box = it["box"]
        cryst_mol = Chem.MolFromMolFile(it["cryst_sdf"], removeHs=True, sanitize=True)
        rec_xyz, rec_vdw = parse_rec_heavy(Path(it["rec_pdb"]))

        # 1. Vanilla Vina V0 (--scoring vina --exhaustiveness 8)
        v0_out = cdir / "docked_vanilla_v0.pdbqt"
        v0_time_f = cdir / "time_vanilla_v0.json"
        if v0_out.exists() and v0_out.stat().st_size > 150 and v0_time_f.exists():
            v0_ms = float(json.loads(v0_time_f.read_text(encoding="utf-8"))["time_ms"])
        else:
            cmd_v0 = [
                args.vina_bin,
                "--receptor", it["rec_pdbqt"],
                "--ligand", it["v0_pdbqt"],
                "--center_x", str(box["center_x"]),
                "--center_y", str(box["center_y"]),
                "--center_z", str(box["center_z"]),
                "--size_x", str(box["size_x"]),
                "--size_y", str(box["size_y"]),
                "--size_z", str(box["size_z"]),
                "--scoring", "vina",
                "--exhaustiveness", "8",
                "--num_modes", "9",
                "--cpu", str(args.cpu),
                "--seed", "42",
                "--out", str(v0_out),
            ]
            t0 = time.perf_counter()
            subprocess.run(cmd_v0, check=True, capture_output=True)
            v0_ms = (time.perf_counter() - t0) * 1000.0
            v0_time_f.write_text(json.dumps({"time_ms": round(v0_ms, 1)}), encoding="utf-8")

        m_v0_sdf = Chem.MolFromMolFile(it["v0_sdf"], removeHs=True, sanitize=True)
        nh = m_v0_sdf.GetNumHeavyAtoms()
        p2n, _ = build_pdbqt_to_native_map(m_v0_sdf, Path(it["v0_pdbqt"]).read_text(encoding="utf-8"))
        v0_models = split_pdbqt_models(v0_out)
        v0_coords = parse_pdbqt_heavy_coords(v0_models[0][1].splitlines(), p2n, nh)
        m_v0_nc = Chem.Mol(m_v0_sdf)
        m_v0_nc.RemoveAllConformers()
        c_v0 = Chem.Conformer(nh)
        for i in range(nh):
            c_v0.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(v0_coords[i, 0]), float(v0_coords[i, 1]), float(v0_coords[i, 2])))
        m_v0_pose = Chem.Mol(m_v0_nc)
        m_v0_pose.AddConformer(c_v0, assignId=True)
        v0_rmsd = compute_sym_rmsd_mol(cryst_mol, m_v0_pose)
        lig_vdw = np.array([VDW_MAP.get(m_v0_nc.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(nh)], dtype=float)
        v0_pb = check_posebusters_validity(m_v0_nc, v0_coords, rec_xyz, rec_vdw, lig_vdw)

        # 2. Vina-KB V9.1 (--mode auto)
        v9_out = cdir / "v91_auto_run"
        if not (v9_out / "screening_ranked.csv").exists():
            cmd_v9 = [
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
                "--out", str(v9_out),
            ]
            subprocess.run(cmd_v9, check=True, capture_output=True)

        r0 = pd.read_csv(v9_out / "screening_ranked.csv").iloc[0]
        pose_v9 = Chem.SDMolSupplier(str(v9_out / "top_hits.sdf"), removeHs=True, sanitize=True)[0]
        v9_rmsd = compute_sym_rmsd_mol(cryst_mol, pose_v9)
        m9_nc = Chem.Mol(pose_v9)
        m9_nc.RemoveAllConformers()
        v9_vdw = np.array([VDW_MAP.get(m9_nc.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(pose_v9.GetNumHeavyAtoms())], dtype=float)
        v9_pb = check_posebusters_validity(m9_nc, pose_v9.GetConformer().GetPositions(), rec_xyz, rec_vdw, v9_vdw)

        rows.append({
            "complex_id": cid,
            "pdb_id": it["pdb_id"],
            "domain": it["domain"],
            "release_date": it["release_date"],
            "max_ring_size": it["max_ring_size"],
            "n_metals_8A": it["n_metals_8A"],
            "na_atom_frac_10A": round(it["na_atom_frac_10A"], 3),
            "context": str(r0["context"]),
            "pre_dock_warnings": str(r0.get("pre_dock_warnings", "NONE")),
            "n_confs": int(r0["n_conformers_docked"]),
            "v0_rmsd": round(v0_rmsd, 3),
            "v0_le2A": int(v0_rmsd <= 2.0),
            "v0_pb_valid": int(v0_pb["pb_valid"]),
            "v0_pb_2A": int(v0_rmsd <= 2.0 and int(v0_pb["pb_valid"]) == 1),
            "v0_time_s": round(v0_ms / 1000.0, 2),
            "v9_rmsd": round(v9_rmsd, 3),
            "v9_le2A": int(v9_rmsd <= 2.0),
            "v9_pb_valid": int(v9_pb["pb_valid"]),
            "v9_pb_2A": int(v9_rmsd <= 2.0 and int(v9_pb["pb_valid"]) == 1),
            "v9_time_s": round(float(r0["total_time_ms"]) / 1000.0, 2),
            "e_metal_coord": float(r0["e_metal_coord"]),
            "p_solvable": float(r0["p_solvable"]),
            "confidence_flag": str(r0["confidence_flag"]),
        })
        print(
            f"  [{idx:02d}/{len(metas)}] {cid:12s} ({it['domain']:18s}) | "
            f"V0={v0_rmsd:5.2f}A -> V9={v9_rmsd:5.2f}A | ctx={str(r0['context']):16s} | {r0['confidence_flag']} (p={r0['p_solvable']:.2f})",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(res_dir / "recent2425_results.csv", index=False)

    sum_rows = []
    for dom in [d[0] for d in DOMAIN_CANDIDATES] + ["ALL_RECENT_2024_2025"]:
        sub = df if dom == "ALL_RECENT_2024_2025" else df[df["domain"] == dom]
        if len(sub) == 0:
            continue
        mc = mcnemar_exact(sub["v0_le2A"].to_numpy(dtype=int), sub["v9_le2A"].to_numpy(dtype=int))
        wp = wilcoxon_p(sub["v0_rmsd"].to_numpy(dtype=float), sub["v9_rmsd"].to_numpy(dtype=float))
        hc = sub[sub["confidence_flag"] == "HIGH_CONFIDENCE"]
        ab = sub[sub["confidence_flag"].isin(["WARNING_CASO_OMISSO", "WARNING_MACROCYCLE_OOD"])]
        sum_rows.append({
            "domain": dom,
            "n": len(sub),
            "v0_le2A_pct": round(100.0 * float(np.mean(sub["v0_le2A"])), 1),
            "v9_le2A_pct": round(100.0 * float(np.mean(sub["v9_le2A"])), 1),
            "v0_pb_2A_pct": round(100.0 * float(np.mean(sub["v0_pb_2A"])), 1),
            "v9_pb_2A_pct": round(100.0 * float(np.mean(sub["v9_pb_2A"])), 1),
            "v9_pb_valid_pct": round(100.0 * float(np.mean(sub["v9_pb_valid"])), 1),
            "v0_med_rmsd": round(float(np.median(sub["v0_rmsd"])), 3),
            "v9_med_rmsd": round(float(np.median(sub["v9_rmsd"])), 3),
            "mcnemar_imp": mc["improved"],
            "mcnemar_reg": mc["regressed"],
            "mcnemar_p": mc["p_value"],
            "wilcoxon_rmsd_p": round(wp, 4),
            "high_conf_n": len(hc),
            "high_conf_acc_pct": round(100.0 * float(np.mean(hc["v9_le2A"])), 1) if len(hc) > 0 else None,
            "abstained_n": len(ab),
            "abstained_fail_pct": round(100.0 * float(np.mean(1 - ab["v9_le2A"])), 1) if len(ab) > 0 else None,
            "v0_med_s": round(float(np.median(sub["v0_time_s"])), 2),
            "v9_med_s": round(float(np.median(sub["v9_time_s"])), 2),
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(res_dir / "recent2425_domain_summary.csv", index=False)
    print("\n=== BLIND 2024-2025 BENCHMARK: VANILLA VINA V0 vs VINA-KB V9.1 ===", flush=True)
    print(sdf.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
