"""Select, download-filter, and HiQBind-curate Bank 1 (30 stratified leak-proof complexes)."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors

EXCLUDE_COMP_IDS = {
    "HOH", "DOD", "SO4", "PO4", "GOL", "EDO", "DMS", "PEG", "PGE", "1PE", "P6G",
    "ACT", "ACY", "CL", "NA", "MG", "ZN", "CA", "K", "FE", "MN", "CU", "NI", "CO",
    "CIT", "FLC", "MES", "TRS", "MPD", "FMT", "ACE", "NAG", "MAN", "BMA", "FUC",
    "GAL", "GLC", "SIA", "EPE", "IMD", "BME", "DTT", "IPA", "EOH", "MOH", "BOG",
    "LMT", "OLA", "PLM", "MYR", "STE", "HEM", "HEC", "NAD", "NAP", "ATP", "ADP",
    "AMP", "GTP", "GDP", "GMP", "FAD", "FMN", "COA", "ACO", "BR", "IOD", "F",
    "NH4", "NO3", "CO3", "SCN", "AZI", "UNX", "UNL", "BCN", "PG4", "2PE", "PE4",
    "MRD", "NHE", "BEZ", "TAR", "MLA", "OXL", "SUC", "TRE", "BCT", "CA2", "MG2",
}

ALLOWED_ELEMENTS = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H"}

PROTEIN_RESNAMES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "HID", "HIE", "HIP", "CYX", "SEP", "TPO", "PTR",
}


def classify_stratum(rot_bonds: int) -> str:
    if rot_bonds <= 3:
        return "rigid"
    if rot_bonds <= 8:
        return "medium"
    return "flexible"


def analyze_smiles(smiles: str) -> dict[str, Any] | None:
    if not smiles or "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    elems = {a.GetSymbol() for a in mol.GetAtoms()}
    if not elems.issubset(ALLOWED_ELEMENTS):
        return None
    heavy = mol.GetNumHeavyAtoms()
    mw = Descriptors.MolWt(mol)
    if not (10 <= heavy <= 45 and 180.0 <= mw <= 600.0):
        return None
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    return {
        "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "heavy_atoms": int(heavy),
        "mw": round(float(mw), 2),
        "rot_bonds": int(rot),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
        "aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "halogens": sum(1 for a in mol.GetAtoms() if a.GetSymbol() in {"F", "Cl", "Br", "I"}),
        "stratum": classify_stratum(int(rot)),
    }


def cmd_select(args: argparse.Namespace) -> int:
    meta_path = Path(args.metadata).resolve()
    entries = json.loads(meta_path.read_text(encoding="utf-8"))

    by_stratum: dict[str, list[dict[str, Any]]] = {"rigid": [], "medium": [], "flexible": []}
    seen_uniprot: set[str] = set()
    seen_comp: set[str] = set()

    for entry in entries:
        pdb_id = entry["rcsb_id"]
        res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res = float(res_list[0]) if res_list else 99.0
        rel_date = (entry.get("rcsb_accession_info") or {}).get("initial_release_date", "")

        uniprots: list[str] = []
        for pe in entry.get("polymer_entities") or []:
            ids = (pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or []
            uniprots.extend(ids)
        uniprot_key = uniprots[0] if uniprots else f"NOUP_{pdb_id}"
        if uniprot_key in seen_uniprot:
            continue

        best_lig: dict[str, Any] | None = None
        for npe in entry.get("nonpolymer_entities") or []:
            nc = npe.get("nonpolymer_comp") or {}
            cc = nc.get("chem_comp") or {}
            comp_id = (cc.get("id") or "").strip()
            if not comp_id or comp_id in EXCLUDE_COMP_IDS or comp_id in seen_comp:
                continue
            desc = nc.get("rcsb_chem_comp_descriptor") or {}
            smi = desc.get("SMILES_stereo") or desc.get("SMILES") or ""
            props = analyze_smiles(smi)
            if props is None:
                continue
            if best_lig is None or props["heavy_atoms"] > best_lig["heavy_atoms"]:
                best_lig = {
                    "pdb_id": pdb_id,
                    "comp_id": comp_id,
                    "lig_name": cc.get("name", ""),
                    "resolution": round(res, 3),
                    "release_date": rel_date[:10],
                    "uniprot_id": uniprot_key,
                    **props,
                }

        if best_lig is not None:
            seen_uniprot.add(uniprot_key)
            seen_comp.add(best_lig["comp_id"])
            by_stratum[best_lig["stratum"]].append(best_lig)

    selected: list[dict[str, Any]] = []
    for stratum in ("rigid", "medium", "flexible"):
        pool = by_stratum[stratum]
        print(f"Available in stratum {stratum}: {len(pool)}")
        selected.extend(pool[: args.per_stratum_buffer])

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"counts": {k: len(v) for k, v in by_stratum.items()}, "selected": selected}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(selected)} buffered candidates to {out_path}")
    return 0


def parse_pdb_bfactor(line: str) -> float:
    try:
        return float(line[60:66].strip())
    except ValueError:
        return 0.0


def parse_pdb_xyz(line: str) -> np.ndarray:
    return np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)


def find_pdb_file(raw_dir: Path, pdb_id: str) -> Path | None:
    pid_lo = pdb_id.lower()
    pid_up = pdb_id.upper()
    candidates = [
        raw_dir / f"{pid_up}.pdb",
        raw_dir / f"{pid_lo}.pdb",
        raw_dir / f"{pid_up}.pdb.gz",
        raw_dir / f"{pid_lo}.pdb.gz",
        raw_dir / f"pdb_0000{pid_lo}.pdb.gz",
        raw_dir / f"pdb{pid_lo}.ent.gz",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def read_pdb_text(pdb_path: Path) -> str:
    if pdb_path.suffix == ".gz":
        with gzip.open(pdb_path, "rt", encoding="utf-8", errors="replace") as f:
            return f.read()
    return pdb_path.read_text(encoding="utf-8", errors="replace")


def extract_clean_receptor_and_ligand(pdb_path: Path, comp_id: str, smiles: str) -> dict[str, Any] | None:
    lines = read_pdb_text(pdb_path).splitlines()

    rec_lines: list[str] = []
    rec_coords: list[np.ndarray] = []
    rec_bfactors: list[float] = []
    lig_groups: dict[tuple[str, str], list[str]] = {}

    for ln in lines:
        rec_type = ln[:6].strip()
        if rec_type == "MODEL" and rec_lines:
            break
        if rec_type == "ENDMDL" and rec_lines:
            break
        if rec_type == "ATOM":
            altloc = ln[16:17]
            if altloc not in (" ", "A", ""):
                continue
            elem = ln[76:78].strip() if len(ln) >= 78 else ""
            if elem in {"H", "D"}:
                continue
            resname = ln[17:20].strip()
            if resname not in PROTEIN_RESNAMES:
                continue
            # Clean altloc char to space while preserving exact columns & B-factor
            clean_ln = ln[:16] + " " + ln[17:]
            rec_lines.append(clean_ln)
            rec_coords.append(parse_pdb_xyz(clean_ln))
            rec_bfactors.append(parse_pdb_bfactor(clean_ln))
        elif rec_type == "HETATM":
            resname = ln[17:20].strip()
            if resname != comp_id:
                continue
            altloc = ln[16:17]
            if altloc not in (" ", "A", ""):
                continue
            elem = ln[76:78].strip() if len(ln) >= 78 else ""
            if elem in {"H", "D"}:
                continue
            chain = ln[21:22]
            resseq = ln[22:27].strip()
            clean_ln = ln[:16] + " " + ln[17:]
            lig_groups.setdefault((chain, resseq), []).append(clean_ln)

    if not rec_lines or not lig_groups:
        return None

    template = Chem.MolFromSmiles(smiles)
    if template is None:
        return None
    template = Chem.RemoveHs(template)
    expected_heavy = template.GetNumHeavyAtoms()

    rec_xyz = np.vstack(rec_coords)
    rec_bf = np.array(rec_bfactors, dtype=float)

    best_instance: dict[str, Any] | None = None
    for (chain, resseq), lig_lines in sorted(lig_groups.items(), key=lambda kv: -len(kv[1])):
        if len(lig_lines) != expected_heavy:
            continue
        lig_pdb_block = "\n".join(lig_lines) + "\nEND\n"
        raw_lig = Chem.MolFromPDBBlock(lig_pdb_block, sanitize=False, removeHs=False)
        if raw_lig is None:
            continue
        try:
            lig_mol = AllChem.AssignBondOrdersFromTemplate(template, raw_lig)
            Chem.SanitizeMol(lig_mol)
        except Exception:
            continue

        lig_xyz = np.vstack([parse_pdb_xyz(ln) for ln in lig_lines])
        # Compute pairwise protein-ligand heavy-atom distances
        diffs = rec_xyz[:, None, :] - lig_xyz[None, :, :]
        dists = np.sqrt(np.sum(diffs * diffs, axis=2))
        min_dist = float(np.min(dists))
        if min_dist < 1.85:
            # Reject covalent binder or severe steric clash per HiQBind-WF
            continue

        # Pocket atoms within 6.0 A of any ligand heavy atom
        pocket_mask = np.min(dists, axis=1) <= 6.0
        pocket_count = int(np.sum(pocket_mask))
        if pocket_count < 10:
            continue
        pocket_bfs = rec_bf[pocket_mask]

        centroid = np.mean(lig_xyz, axis=0)
        spans = np.max(lig_xyz, axis=0) - np.min(lig_xyz, axis=0)
        box_size = np.maximum(20.0, spans + 8.0)

        best_instance = {
            "chain": chain,
            "resseq": resseq,
            "rec_pdb": "\n".join(rec_lines) + "\nEND\n",
            "lig_pdb": lig_pdb_block,
            "lig_mol": lig_mol,
            "min_dist": round(min_dist, 3),
            "pocket_atoms_6A": pocket_count,
            "pocket_bfactor_mean": round(float(np.mean(pocket_bfs)), 2),
            "pocket_bfactor_std": round(float(np.std(pocket_bfs)), 2),
            "pocket_bfactor_max": round(float(np.max(pocket_bfs)), 2),
            "box": {
                "center_x": round(float(centroid[0]), 3),
                "center_y": round(float(centroid[1]), 3),
                "center_z": round(float(centroid[2]), 3),
                "size_x": round(float(box_size[0]), 2),
                "size_y": round(float(box_size[1]), 2),
                "size_z": round(float(box_size[2]), 2),
            },
        }
        break

    return best_instance


def cmd_build(args: argparse.Namespace) -> int:
    sel_data = json.loads(Path(args.selected).read_text(encoding="utf-8"))
    candidates = sel_data["selected"]
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    complexes_dir = out_dir / "complexes"
    complexes_dir.mkdir(parents=True, exist_ok=True)

    kept_by_stratum: dict[str, list[dict[str, Any]]] = {"rigid": [], "medium": [], "flexible": []}
    rejected: list[dict[str, str]] = []

    for item in candidates:
        stratum = item["stratum"]
        if len(kept_by_stratum[stratum]) >= args.target_per_stratum:
            continue
        pdb_id = item["pdb_id"]
        pdb_file = find_pdb_file(raw_dir, pdb_id)
        if pdb_file is None:
            rejected.append({"pdb_id": pdb_id, "reason": "missing_pdb_file"})
            continue

        curated = extract_clean_receptor_and_ligand(pdb_file, item["comp_id"], item["smiles"])
        if curated is None:
            rejected.append({"pdb_id": pdb_id, "reason": "failed_hiqbind_curation_or_clash"})
            continue

        cdir = complexes_dir / pdb_id
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "receptor.pdb").write_text(curated["rec_pdb"], encoding="utf-8", newline="\n")
        (cdir / "ligand_native.pdb").write_text(curated["lig_pdb"], encoding="utf-8", newline="\n")
        (cdir / "box.json").write_text(json.dumps(curated["box"], indent=2), encoding="utf-8", newline="\n")

        writer = Chem.SDWriter(str(cdir / "ligand_native.sdf"))
        lig_mol = curated["lig_mol"]
        lig_mol.SetProp("_Name", f"{pdb_id}_{item['comp_id']}")
        writer.write(lig_mol)
        writer.close()

        row = {
            **item,
            "chain": curated["chain"],
            "resseq": curated["resseq"],
            "min_rec_lig_dist": curated["min_dist"],
            "pocket_atoms_6A": curated["pocket_atoms_6A"],
            "pocket_bfactor_mean": curated["pocket_bfactor_mean"],
            "pocket_bfactor_std": curated["pocket_bfactor_std"],
            "pocket_bfactor_max": curated["pocket_bfactor_max"],
            "box_center": f"{curated['box']['center_x']},{curated['box']['center_y']},{curated['box']['center_z']}",
            "box_size": f"{curated['box']['size_x']},{curated['box']['size_y']},{curated['box']['size_z']}",
        }
        kept_by_stratum[stratum].append(row)

    all_rows = kept_by_stratum["rigid"] + kept_by_stratum["medium"] + kept_by_stratum["flexible"]
    manifest_csv = out_dir / "bank1_manifest.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with manifest_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    summary = {
        "total_curated": len(all_rows),
        "counts_by_stratum": {k: len(v) for k, v in kept_by_stratum.items()},
        "rejected_count": len(rejected),
        "rejected": rejected,
    }
    (out_dir / "bank1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Curated {len(all_rows)} complexes -> {manifest_csv}")
    print("Strata:", summary["counts_by_stratum"], "| Rejected:", len(rejected))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select")
    p_sel.add_argument("--metadata", required=True)
    p_sel.add_argument("--output", required=True)
    p_sel.add_argument("--per-stratum-buffer", type=int, default=16)
    p_sel.set_defaults(func=cmd_select)

    p_bld = sub.add_parser("build")
    p_bld.add_argument("--selected", required=True)
    p_bld.add_argument("--raw-dir", required=True)
    p_bld.add_argument("--out-dir", required=True)
    p_bld.add_argument("--target-per-stratum", type=int, default=10)
    p_bld.set_defaults(func=cmd_build)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
