"""Curate PoseBusters Public Benchmark (N=150-250) strictly disjoint from Train-Pre2020."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import urllib.request
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import inchi

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.curate_bank1 import (
    PROTEIN_RESNAMES,
    analyze_smiles,
    extract_clean_receptor_and_ligand,
    find_pdb_file,
)
from benchmark.scripts.prep_pdbqt_banks import inject_bfactors_pair

POSEBUSTERS_URLS = [
    "https://raw.githubusercontent.com/degrado-lab/PoseBusters-Benchmark/main/posebuster_benchmark.txt",
    "https://raw.githubusercontent.com/maabuu/posebusters/main/posebusters/data/posebusters_benchmark_set_ids.txt",
]


def fetch_posebusters_ids(cache_txt: Path) -> list[tuple[str, str]]:
    if not cache_txt.exists():
        for url in POSEBUSTERS_URLS:
            try:
                urllib.request.urlretrieve(url, cache_txt)
                if cache_txt.exists() and cache_txt.stat().st_size > 200:
                    break
            except Exception:
                continue
    if not cache_txt.exists():
        raise RuntimeError("Could not download PoseBusters ID list from any mirror.")
    pairs: list[tuple[str, str]] = []
    text = cache_txt.read_text(encoding="utf-8", errors="replace")
    for pdb, ccd in re.findall(r"\b([0-9][0-9A-Za-z]{3})[_\s]+([0-9A-Za-z]{1,5})\b", text):
        pairs.append((pdb.upper(), ccd.upper()))
    # Deduplicate preserving order
    seen: set[tuple[str, str]] = set()
    uniq: list[tuple[str, str]] = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def rcsb_graphql(ids: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for start in range(0, len(ids), 100):
        batch = ids[start : start + 100]
        gql = (
            f"{{ entries(entry_ids: {json.dumps(batch)}) {{ "
            "rcsb_id rcsb_entry_info { resolution_combined deposited_atom_count } "
            "rcsb_accession_info { initial_release_date } "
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


def cif_gz_to_pdb_file(cif_gz_path: Path, out_pdb_path: Path) -> bool:
    """Minimal _atom_site mmCIF parser emitting clean PDB records (supports fallback when .pdb.gz 404s)."""
    cols: list[str] = []
    pdb_lines: list[str] = []
    in_atom_site = False
    reading_rows = False
    serial = 0

    with gzip.open(cif_gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if s.startswith("_atom_site."):
                in_atom_site = True
                cols.append(s)
                continue
            if in_atom_site and not s.startswith("_atom_site."):
                if not cols:
                    in_atom_site = False
                    continue
                if s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                    if reading_rows:
                        break
                    in_atom_site = False
                    continue
                if not s:
                    continue
                reading_rows = True
                toks = shlex.split(raw)
                if len(toks) < len(cols):
                    continue
                rec = dict(zip(cols, toks))
                model_num = rec.get("_atom_site.pdbx_PDB_model_num", "1")
                if model_num not in ("1", ".", "?"):
                    continue
                grp = rec.get("_atom_site.group_PDB", "ATOM")
                if grp not in ("ATOM", "HETATM"):
                    continue
                alt = rec.get("_atom_site.label_alt_id", ".")
                if alt not in (".", "?", "A"):
                    continue
                aname = rec.get("_atom_site.auth_atom_id") or rec.get("_atom_site.label_atom_id", "X")
                rname = rec.get("_atom_site.auth_comp_id") or rec.get("_atom_site.label_comp_id", "UNK")
                chain = (rec.get("_atom_site.auth_asym_id") or rec.get("_atom_site.label_asym_id", "A"))[:1]
                rseq = rec.get("_atom_site.auth_seq_id") or rec.get("_atom_site.label_seq_id", "1")
                elem = rec.get("_atom_site.type_symbol", "C")
                try:
                    x = float(rec["_atom_site.Cartn_x"])
                    y = float(rec["_atom_site.Cartn_y"])
                    z = float(rec["_atom_site.Cartn_z"])
                    occ = float(rec.get("_atom_site.occupancy", "1.0"))
                    bf = float(rec.get("_atom_site.B_iso_or_equiv", "20.0"))
                except ValueError:
                    continue
                if rseq in (".", "?"):
                    rseq = "1"
                serial = (serial + 1) % 99999 or 1
                aname_fmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
                pdb_lines.append(
                    f"{grp:<6s}{serial:5d} {aname_fmt:4s} {rname:>3s} {chain:1s}{int(rseq):4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bf:6.2f}          {elem:>2s}  "
                )
    if len(pdb_lines) < 50:
        return False
    out_pdb_path.write_text("\n".join(pdb_lines) + "\nEND\n", encoding="utf-8", newline="\n")
    return True


def fetch_structure(pdb_id: str, raw_dir: Path) -> Path | None:
    existing = find_pdb_file(raw_dir, pdb_id)
    if existing is not None:
        return existing
    pdb_gz = raw_dir / f"{pdb_id}.pdb.gz"
    try:
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.pdb.gz", pdb_gz)
        if pdb_gz.exists() and pdb_gz.stat().st_size > 200:
            return pdb_gz
    except Exception:
        if pdb_gz.exists():
            pdb_gz.unlink()
    cif_gz = raw_dir / f"{pdb_id}.cif.gz"
    pdb_out = raw_dir / f"{pdb_id}.pdb"
    try:
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", cif_gz)
        if cif_gz.exists() and cif_gz.stat().st_size > 200 and cif_gz_to_pdb_file(cif_gz, pdb_out):
            return pdb_out
    except Exception:
        if cif_gz.exists():
            cif_gz.unlink()
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--bank1-manifest", default="")
    parser.add_argument("--bank4-manifest", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-complexes", type=int, default=250)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    comp_dir = out_dir / "complexes"
    raw_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    pb_pairs = fetch_posebusters_ids(out_dir / "posebusters_ids.txt")
    print(f"Fetched {len(pb_pairs)} PoseBusters benchmark entries.")

    train_rows = list(csv.DictReader(Path(args.train_manifest).open(encoding="utf-8")))
    train_pdbs = {r["pdb_id"] for r in train_rows}
    train_up_inchi: set[tuple[str, str]] = set()
    train_uniprots: set[str] = set()
    for r in train_rows:
        up = r.get("uniprot_id", "")
        if up:
            train_uniprots.add(up)
        mol = Chem.MolFromSmiles(r.get("smiles", "")) if r.get("smiles") else None
        if mol is not None and up:
            train_up_inchi.add((up, inchi.MolToInchiKey(mol)))

    other_pdbs: set[str] = set()
    for p in [args.bank1_manifest, args.bank4_manifest]:
        if p and Path(p).exists():
            other_pdbs.update(r["pdb_id"] for r in csv.DictReader(Path(p).open(encoding="utf-8")))

    pb_filtered = [(pdb, ccd) for (pdb, ccd) in pb_pairs if pdb not in train_pdbs]
    meta_cache = out_dir / "pb_metadata.json"
    entries = json.loads(meta_cache.read_text(encoding="utf-8")) if meta_cache.exists() else []
    if len(entries) < 50:
        entries = rcsb_graphql([p[0] for p in pb_filtered])
        meta_cache.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    meta_by_pdb = {e["rcsb_id"]: e for e in entries if "rcsb_id" in e}

    kept_rows: list[dict[str, Any]] = []
    for pdb_id, comp_id in pb_filtered:
        if len(kept_rows) >= args.max_complexes:
            break
        entry = meta_by_pdb.get(pdb_id)
        if not entry:
            continue
        ups = []
        for pe in entry.get("polymer_entities") or []:
            ups.extend((pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or [])
        uniprot_id = ups[0] if ups else f"NOUP_{pdb_id}"
        res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res = float(res_list[0]) if res_list else 99.0
        rel_date = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
        atom_cnt = int((entry.get("rcsb_entry_info") or {}).get("deposited_atom_count") or 0)
        if atom_cnt > 25000:
            continue

        target_smi = ""
        target_ikey = ""
        for npe in entry.get("nonpolymer_entities") or []:
            nc = npe.get("nonpolymer_comp") or {}
            cc = nc.get("chem_comp") or {}
            if (cc.get("id") or "").strip().upper() == comp_id:
                desc = nc.get("rcsb_chem_comp_descriptor") or {}
                target_smi = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
                target_ikey = desc.get("InChIKey") or ""
                break
        props = analyze_smiles(target_smi)
        if props is None:
            continue
        mol = Chem.MolFromSmiles(props["smiles"])
        ikey = target_ikey or (inchi.MolToInchiKey(mol) if mol is not None else "")
        if (uniprot_id, ikey) in train_up_inchi:
            continue

        f_path = fetch_structure(pdb_id, raw_dir)
        if f_path is None:
            continue
        cur = extract_clean_receptor_and_ligand(f_path, comp_id, props["smiles"])
        if cur is None:
            continue

        cdir = comp_dir / f"{pdb_id}_{comp_id}"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "receptor.pdb").write_text(cur["rec_pdb"], encoding="utf-8", newline="\n")
        (cdir / "ligand_native.pdb").write_text(cur["lig_pdb"], encoding="utf-8", newline="\n")
        (cdir / "box.json").write_text(json.dumps(cur["box"], indent=2), encoding="utf-8", newline="\n")
        w_sdf = Chem.SDWriter(str(cdir / "ligand_native.sdf"))
        lig_mol = cur["lig_mol"]
        lig_mol.SetProp("_Name", f"{pdb_id}_{comp_id}")
        w_sdf.write(lig_mol)
        w_sdf.close()

        row = {
            "complex_id": f"{pdb_id}_{comp_id}",
            "pdb_id": pdb_id,
            "comp_id": comp_id,
            "resolution": round(res, 3),
            "release_date": rel_date,
            "uniprot_id": uniprot_id,
            "uniprot_novel_vs_train": uniprot_id not in train_uniprots,
            "in_bank1_or_bank4": pdb_id in other_pdbs,
            "inchikey": ikey,
            **props,
        }
        kept_rows.append(row)
        if len(kept_rows) % 25 == 0:
            print(f"[PoseBusters] Curated {len(kept_rows)} complexes...")

    manifest_csv = out_dir / "posebusters_manifest.csv"
    if kept_rows:
        with manifest_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(kept_rows[0].keys()))
            w.writeheader()
            w.writerows(kept_rows)
    print(f"Curated PoseBusters cohort: N={len(kept_rows)} -> {manifest_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
