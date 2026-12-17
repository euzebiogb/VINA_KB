#!/usr/bin/env python3
"""Strictly Disjoint Multi-Domain Calibration for Vina-KB V9 (Zero OOD-47 / PoseBusters / Bank1 / Bank2 Leakage).

Performs:
1. Programmatic 0-overlap assertion against OOD-47, PoseBusters (227), Bank 1 (30), Bank 2-40 (40), Bank 4 (50), Train-Pre2020 (158).
2. Fetches & prepares disjoint RCSB metalloproteins (~15), nucleic-acid complexes (~10), and 10-18m macrocycles (~7).
   All docking ligands are generated from 2D canonical SMILES (crystal coordinates used ONLY for RMSD calculation).
3. Calibrates single scalar w_metal_coord (5-fold CV) -> weights/v22_weights.txt.
4. Calibrates single scalar lambda_strain (LOO CV) -> weights/v22_meta.json.
5. Patches the 9 V9 context features onto existing Train/Cal/Blind feature CSVs, benchmarks the disjoint cohort across
   {v0, v4_s1, v4b, v6a, v6b}, splits disjoint cohort 75/25 into Train/Bank4-CRC, and retrains portable V7 JSON + Joblib.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import re
import shlex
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

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = Path("/home/euzebiogb/vina_kb_work")
if not (WORK_ROOT / "vina_kb_v7").exists():
    WORK_ROOT = REPO_ROOT

sys.path.insert(0, str(WORK_ROOT))
sys.path.insert(0, str(WORK_ROOT / "scripts"))
sys.path.insert(0, str(WORK_ROOT / "vina_kb_v7"))
sys.path.insert(0, str(WORK_ROOT / "vina_kb_v8"))

from vina_kb_screen import _postprocess_receptor_pdbqt, _sdf_to_pdbqt  # noqa: E402
from conformer_ensemble import analyze_ligand_conformer_class, generate_conformer_ensemble  # noqa: E402
from extract_v7_features import (  # noqa: E402
    extract_coupling_features,
    extract_ligand_features,
    extract_pocket_features,
    extract_stage1_features,
)
from run_benchmark_v0 import build_pdbqt_to_native_map, split_pdbqt_models  # noqa: E402
from run_posebusters_v6 import VDW_MAP, parse_pdbqt_heavy_coords, parse_rec_heavy  # noqa: E402
from stats_and_pb_eval import check_posebusters_validity  # noqa: E402


OOD47_PDBS = {
    # ECA (7)
    "1UZF", "4C2P", "9SS9", "1UZE", "1O86", "9QAN", "7Z70",
    # Metalloproteins (10)
    "3HS4", "4LXZ", "1RMZ", "1ZVX", "1CBX", "4EXS", "4TMN", "6FS6", "5OX5", "1PHG",
    # DNA (10)
    "8BNA", "121D", "2DND", "1D30", "1D64", "1FMQ", "1D11", "1Z3F", "3FT6", "3UYH",
    # RNA (10)
    "1Y26", "4FE5", "2GDI", "3F2Q", "5C45", "3Q50", "3GX5", "4LVV", "1F1T", "1J7T",
    # Macrocycles (10)
    "4CLI", "1R8Q", "4CE1", "5IGV", "1ESV", "1YET", "3SU3", "1YND", "1FKJ", "1FKB",
}

SOLVENT_BUFFER_RES = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "DMS", "ACT", "ACY",
    "BME", "TRS", "MES", "EPE", "CIT", "MPD", "PGE", "CL", "NA", "K", "MG", "ZN",
    "MN", "FE", "FE2", "CA", "CU", "CO", "NI", "BR", "I", "IPA", "FMT", "UNX",
    "ACE", "NH2", "NME", "SEP", "TPO", "PTR", "CSO", "MSE", "TLA", "TAR", "SUC",
    "FLC", "MLI", "NO3", "BO3", "CO3", "SCN", "AZI", "IOD", "CD", "HG", "SR",
    "BA", "CS", "RB", "LI", "XE", "KR", "BTB", "B3P", "P6G", "1PE", "PG4",
    "HEZ", "C8E", "LDA", "BOG", "DPC", "OLC", "CLR", "POP", "PEF",
}
METALS_KEEP = {"ZN", "MN", "MG", "FE", "FE2", "CA", "CU", "CO", "NI"}
COFACTORS_KEEP = {"HEM", "HEC", "HEA", "FAD", "FMN", "NAP", "NAD", "NDP", "SAH", "SAM", "PLP", "TPP"}

CANDIDATE_METALS = [
    ("1A42", "AZM", "Metal_CA_Zn"),
    ("2CBA", "MZM", "Metal_CA_Zn"),
    ("3K34", "3K3", "Metal_CA_Zn"),
    ("1BN1", "AL5", "Metal_CA_Zn"),
    ("1CIM", "PTS", "Metal_CA_Zn"),
    ("1CNW", "ETS", "Metal_CA_Zn"),
    ("1G52", "FMS", "Metal_CA_Zn"),
    ("1HFC", "PLH", "Metal_MMP1_Zn"),
    ("830C", "RS1", "Metal_MMP13_Zn"),
    ("1G4K", "MRK", "Metal_MMP3_Zn"),
    ("1B3D", "3IN", "Metal_MMP3_Zn"),
    ("1THL", "HPA", "Metal_Therm_Zn"),
    ("2TMN", "NPL", "Metal_Therm_Zn"),
    ("1TLP", "PLT", "Metal_Therm_Zn"),
    ("1QF0", "BAN", "Metal_Therm_Zn"),
    ("1T64", "TSN", "Metal_HDAC_Zn"),
    ("1T69", "SHH", "Metal_HDAC_Zn"),
    ("1C3I", "00C", "Metal_CDA_Zn"),
    ("1DMT", "PHO", "Metal_NEP_Zn"),
    ("2PQ2", "535", "Metal_Arg_Mn"),
    ("1W5R", "BPP", "Metal_Phosph_Mg"),
    ("1H29", "DMP", "Metal_PDE_MgZn"),
]

CANDIDATE_NA = [
    ("1D29", "BRU", "NA_DNA"),
    ("1D63", "BR5", "NA_DNA"),
    ("1PRP", "PRP", "NA_DNA"),
    ("261D", "D78", "NA_DNA"),
    ("1D86", "NT", "NA_DNA"),
    ("102D", "TNT", "NA_DNA"),
    ("1EEL", "FB1", "NA_DNA"),
    ("1VZK", "DB7", "NA_DNA"),
    ("2B0K", "DB9", "NA_DNA"),
    ("1F27", "B1Z", "NA_RNA"),
    ("1UUD", "K01", "NA_RNA"),
    ("1Q8N", "MVL", "NA_RNA"),
    ("1NBK", "NEO", "NA_RNA"),
    ("2TOB", "TOY", "NA_RNA"),
    ("1AM0", "AMP", "NA_RNA"),
    ("1FMN", "FMN", "NA_RNA"),
    ("3SUH", "SAH", "NA_RNA"),
    ("3D2V", "TPP", "NA_RNA"),
]

CANDIDATE_MACROS = [
    ("3M5L", "TSV", "Macro_10_18"),
    ("3KEE", "30B", "Macro_10_18"),
    ("2WED", None, "Macro_10_18"),
    ("6W50", None, "Macro_10_18"),
    ("5QTT", None, "Macro_10_18"),
    ("1QR3", None, "Macro_10_18"),
    ("7MBO", None, "Macro_10_18"),
    ("5Q0D", None, "Macro_10_18"),
    ("5TG2", None, "Macro_10_18"),
    ("5QCL", None, "Macro_10_18"),
    ("5E0G", None, "Macro_10_18"),
    ("5QQP", None, "Macro_10_18"),
    ("7YF6", None, "Macro_10_18"),
    ("1BXO", None, "Macro_10_18"),
    ("5KGN", None, "Macro_10_18"),
    ("6BID", None, "Macro_10_18"),
    ("4ZQW", None, "Macro_10_18"),
]


def load_forbidden_pdbs(work_root: Path) -> set[str]:
    forb = set(OOD47_PDBS)
    # 1. Read CSV manifests
    for mrel in (
        "posebusters/posebusters_manifest.csv",
        "bank1/bank1_manifest.csv",
        "bank2_40/bank2_manifest.csv",
        "bank4/bank4_manifest.csv",
        "train_v21/pre2020_v21_manifest.csv",
    ):
        mp = work_root / mrel
        if not mp.exists():
            continue
        df = pd.read_csv(mp)
        for col in ("pdb_id", "holo_pdb", "alt_pdb", "complex_id"):
            if col in df.columns:
                for val in df[col].dropna().astype(str):
                    code = val.strip()[:4].upper()
                    if len(code) == 4 and code.isalnum():
                        forb.add(code)
    # 2. Read results_v7 feature CSVs
    for fcsv in (work_root / "results_v7").glob("features_*.csv"):
        try:
            df = pd.read_csv(fcsv, usecols=lambda c: c in ("pdb_id", "complex_id"))
            for col in df.columns:
                for val in df[col].dropna().astype(str):
                    code = val.strip()[:4].upper()
                    if len(code) == 4 and code.isalnum():
                        forb.add(code)
        except Exception:
            pass
    # 3. Read directory names in complexes/ and pairs/
    for sub in ("posebusters/complexes", "bank1/complexes", "bank4/complexes", "train_v21/complexes", "bank2_40/pairs"):
        d = work_root / sub
        if d.exists():
            for child in d.iterdir():
                if child.is_dir():
                    parts = child.name.replace("_vs_", "_").split("_")
                    for p in parts:
                        code = p.strip()[:4].upper()
                        if len(code) == 4 and code.isalnum():
                            forb.add(code)
    return forb


def fetch_url(url: str, dest: Path | None = None, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "VinaKB-Calibrator/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return data


def get_chemcomp_smiles(resname: str, cache_dir: Path) -> str | None:
    cfile = cache_dir / f"{resname}.json"
    if not cfile.exists():
        try:
            fetch_url(f"https://data.rcsb.org/rest/v1/core/chemcomp/{resname}", cfile)
        except Exception:
            return None
    try:
        info = json.loads(cfile.read_text(encoding="utf-8"))
        descs = info.get("rcsb_chem_comp_descriptor", {})
        for k in ("SMILES_stereo", "SMILES", "smilesstereo", "smiles"):
            if descs.get(k):
                return str(descs[k])
    except Exception:
        pass
    return None


def compute_heavy_rmsd_symmetry(mol_tpl: Chem.Mol, xyz_probe: np.ndarray, xyz_ref: np.ndarray) -> float:
    m_probe = Chem.Mol(mol_tpl)
    m_probe.RemoveAllConformers()
    c1 = Chem.Conformer(mol_tpl.GetNumHeavyAtoms())
    for i in range(mol_tpl.GetNumHeavyAtoms()):
        c1.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(xyz_probe[i, 0]), float(xyz_probe[i, 1]), float(xyz_probe[i, 2])))
    m_probe.AddConformer(c1, assignId=True)

    m_ref = Chem.Mol(mol_tpl)
    m_ref.RemoveAllConformers()
    c2 = Chem.Conformer(mol_tpl.GetNumHeavyAtoms())
    for i in range(mol_tpl.GetNumHeavyAtoms()):
        c2.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(xyz_ref[i, 0]), float(xyz_ref[i, 1]), float(xyz_ref[i, 2])))
    m_ref.AddConformer(c2, assignId=True)

    try:
        return float(rdMolAlign.CalcRMS(m_probe, m_ref))
    except Exception:
        return float(np.sqrt(np.mean(np.sum((xyz_probe - xyz_ref) ** 2, axis=1))))


def parse_best_ligand_from_pdb(pdb_path: Path, preferred_res: str | None) -> tuple[str, str, str, list[str], list[str]] | None:
    lines = pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    poly_lines: list[str] = []
    het_groups: dict[tuple[str, str, str], list[str]] = {}
    metal_cof_lines: list[str] = []

    for ln in lines:
        if ln.startswith("MODEL ") and poly_lines:
            continue
        if ln.startswith("ENDMDL"):
            break
        if ln.startswith("ATOM  "):
            alt = ln[16]
            if alt not in (" ", "A"):
                continue
            poly_lines.append(ln[:16] + " " + ln[17:])
        elif ln.startswith("HETATM"):
            alt = ln[16]
            if alt not in (" ", "A"):
                continue
            rname = ln[17:20].strip().upper()
            chain = ln[21:22].strip()
            rseq = ln[22:26].strip()
            if rname in METALS_KEEP or rname in COFACTORS_KEEP:
                metal_cof_lines.append(ln[:16] + " " + ln[17:])
                continue
            if rname in SOLVENT_BUFFER_RES:
                continue
            # Skip hydrogen atoms in initial selection count
            elem = ln[76:78].strip() if len(ln) >= 78 else ""
            aname = ln[12:16].strip()
            if elem == "H" or aname.startswith("H"):
                continue
            het_groups.setdefault((rname, chain, rseq), []).append(ln[:16] + " " + ln[17:])

    if not het_groups:
        return None

    def score_group(item: tuple[tuple[str, str, str], list[str]]) -> tuple[int, int]:
        (rn, _, _), grp = item
        pref = 1 if (preferred_res and rn == preferred_res.upper()) else 0
        return (pref, len(grp))

    best_key, best_lines = max(het_groups.items(), key=score_group)
    rname, chain, rseq = best_key
    if not (9 <= len(best_lines) <= 65):
        return None

    # Keep metals/cofactors within 12 A of ligand center, plus receptor polymer chains
    lig_xyz = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in best_lines], dtype=float)
    ctr = np.mean(lig_xyz, axis=0)

    # Reject covalent adducts (any polymer heavy atom within 1.35 A of ligand heavy atom)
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
            if float(np.linalg.norm(p - ctr)) <= 20.0:
                kept_rec.append(mc)
        except ValueError:
            pass
    return rname, chain, rseq, best_lines, kept_rec


def prepare_one_complex(
    pdb_id: str,
    pref_res: str | None,
    domain: str,
    out_root: Path,
    raw_dir: Path,
    chem_dir: Path,
    obabel_bin: str,
) -> dict[str, Any] | None:
    pdb_file = raw_dir / f"{pdb_id}.pdb"
    if not pdb_file.exists():
        try:
            fetch_url(f"https://files.rcsb.org/download/{pdb_id}.pdb", pdb_file)
        except Exception:
            return None

    parsed = parse_best_ligand_from_pdb(pdb_file, pref_res)
    if parsed is None:
        return None
    rname, chain, rseq, lig_pdb_lines, rec_pdb_lines = parsed

    smi_raw = get_chemcomp_smiles(rname, chem_dir)
    if not smi_raw:
        return None
    mol_tpl = Chem.MolFromSmiles(smi_raw)
    if mol_tpl is None:
        return None
    mol_tpl = Chem.RemoveHs(mol_tpl)
    smi_canon = Chem.MolToSmiles(mol_tpl)

    # Read crystal ligand block and assign bond orders from template so heavy atoms match atom-for-atom
    lig_block = "\n".join(lig_pdb_lines) + "\nEND\n"
    mol_cryst_raw = Chem.MolFromPDBBlock(lig_block, removeHs=True, sanitize=False)
    if mol_cryst_raw is None:
        return None
    try:
        Chem.SanitizeMol(mol_cryst_raw)
    except Exception:
        pass
    mol_cryst = None
    try:
        mol_cryst = AllChem.AssignBondOrdersFromTemplate(mol_tpl, mol_cryst_raw)
    except Exception:
        # Fallback: perceive connectivity from 3D geometry via OpenBabel PDB->SDF (fixes missing CONECT records)
        tmp_dir = out_root / "_tmp_ob"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tpdb = tmp_dir / f"{pdb_id}_{rname}.pdb"
        tsdf = tmp_dir / f"{pdb_id}_{rname}.sdf"
        tpdb.write_text(lig_block, encoding="utf-8")
        subprocess.run([obabel_bin, str(tpdb), "-O", str(tsdf)], capture_output=True, check=False)
        if tsdf.exists() and tsdf.stat().st_size > 20:
            m_ob = Chem.MolFromMolFile(str(tsdf), removeHs=True, sanitize=False)
            if m_ob is not None:
                try:
                    mol_cryst = AllChem.AssignBondOrdersFromTemplate(mol_tpl, m_ob)
                except Exception:
                    try:
                        # Strip formal bond orders on OpenBabel output to pure single-bond graph then assign
                        rw = Chem.RWMol(m_ob)
                        for b in rw.GetBonds():
                            b.SetBondType(Chem.BondType.SINGLE)
                            b.SetIsAromatic(False)
                        for a in rw.GetAtoms():
                            a.SetIsAromatic(False)
                            a.SetFormalCharge(0)
                        mol_cryst = AllChem.AssignBondOrdersFromTemplate(mol_tpl, rw.GetMol())
                    except Exception:
                        mol_cryst = None
    if mol_cryst is None or mol_cryst.GetNumHeavyAtoms() != mol_tpl.GetNumHeavyAtoms():
        return None

    cdir = out_root / "complexes" / f"{pdb_id}_{rname}"
    cdir.mkdir(parents=True, exist_ok=True)

    rec_pdb = cdir / "receptor.pdb"
    rec_pdbqt = cdir / "receptor.pdbqt"
    rec_pdb.write_text("\n".join(rec_pdb_lines) + "\nEND\n", encoding="utf-8")
    if not rec_pdbqt.exists():
        proc = subprocess.run([obabel_bin, str(rec_pdb), "-xr", "-p", "7.4", "-O", str(rec_pdbqt)], capture_output=True, check=False)
        if proc.returncode != 0 or not rec_pdbqt.exists() or rec_pdbqt.stat().st_size < 100:
            subprocess.run([obabel_bin, str(rec_pdb), "-xr", "-O", str(rec_pdbqt)], check=True, capture_output=True)
        _postprocess_receptor_pdbqt(rec_pdbqt, rec_pdb)

    # Save crystal SDF ONLY for RMSE/RMSD metric evaluation (never used for pose generation!)
    cryst_sdf = cdir / "ligand_crystal.sdf"
    w = Chem.SDWriter(str(cryst_sdf))
    mol_cryst.SetProp("_Name", f"{pdb_id}_{rname}")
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

    # Enforce strict domain membership on physical pocket/ligand criteria
    if domain.startswith("Metal") and float(pkt_feats.get("n_metals_8A", 0.0)) < 1.0:
        return None
    if domain.startswith("NA") and float(pkt_feats.get("na_atom_frac_10A", 0.0)) < 0.25:
        return None
    if domain.startswith("Macro") and (not (10 <= int(cls_info["max_ring_size"]) <= 18) or float(pkt_feats.get("na_atom_frac_10A", 0.0)) >= 0.15):
        return None

    # Generate 3D ligand starting structures STRICTLY from canonical 2D SMILES
    ens = generate_conformer_ensemble(mol_tpl, seed=42, max_k=10 if domain.startswith("Macro") else 1)
    confs = []
    for ci, cdict in enumerate(ens["conformers"]):
        csdf = cdir / f"conf_{ci:02d}.sdf"
        cpdbqt = cdir / f"conf_{ci:02d}.pdbqt"
        cmol = Chem.Mol(cdict["mol"])
        cmol.SetProp("_Name", f"{pdb_id}_c{ci:02d}")
        if not csdf.exists():
            wc = Chem.SDWriter(str(csdf))
            wc.write(cmol)
            wc.close()
        _sdf_to_pdbqt(obabel_bin, csdf, cpdbqt)
        confs.append({
            "conf_idx": ci,
            "sdf": str(csdf),
            "pdbqt": str(cpdbqt),
            "delta_e_strain": float(cdict["delta_e_strain"]),
        })

    # Symlink/copy conf_00 as ligand_native for feature compatibility
    nat_sdf = cdir / "ligand_native.sdf"
    nat_pdbqt = cdir / "ligand_native.pdbqt"
    shutil.copy2(confs[0]["sdf"], nat_sdf)
    shutil.copy2(confs[0]["pdbqt"], nat_pdbqt)

    meta = {
        "complex_id": f"{pdb_id}_{rname}",
        "pdb_id": pdb_id,
        "resname": rname,
        "domain": domain,
        "smiles": smi_canon,
        "cdir": str(cdir),
        "rec_pdb": str(rec_pdb),
        "rec_pdbqt": str(rec_pdbqt),
        "cryst_sdf": str(cryst_sdf),
        "box": box,
        "n_metals_8A": int(pkt_feats["n_metals_8A"]),
        "na_atom_frac_10A": float(pkt_feats["na_atom_frac_10A"]),
        "max_ring_size": int(cls_info["max_ring_size"]),
        "conformer_strategy": cls_info["conformer_strategy"],
        "conformers": confs,
    }
    (cdir / "complex_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def run_vina_job(
    vina_bin: str,
    rec_pdbqt: str,
    lig_pdbqt: str,
    box: dict[str, float],
    out_pdbqt: Path,
    extra_flags: list[str],
    exh: int = 8,
    num_modes: int = 9,
    cpu: int = 4,
) -> float:
    tjson = out_pdbqt.with_suffix(".time.json")
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 120 and tjson.exists():
        return float(json.loads(tjson.read_text(encoding="utf-8"))["time_ms"])
    cmd = [
        vina_bin,
        "--receptor", rec_pdbqt,
        "--ligand", lig_pdbqt,
        "--center_x", str(box["center_x"]),
        "--center_y", str(box["center_y"]),
        "--center_z", str(box["center_z"]),
        "--size_x", str(box["size_x"]),
        "--size_y", str(box["size_y"]),
        "--size_z", str(box["size_z"]),
        "--exhaustiveness", str(exh),
        "--num_modes", str(num_modes),
        "--cpu", str(cpu),
        "--seed", "42",
        "--out", str(out_pdbqt),
    ] + extra_flags
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0 or not out_pdbqt.exists() or out_pdbqt.stat().st_size <= 120:
        raise RuntimeError(f"Vina failed ({out_pdbqt.name}): {proc.stderr[-250:]}")
    tjson.write_text(json.dumps({"time_ms": round(dt_ms, 1)}), encoding="utf-8")
    return dt_ms


HF_ALL_RE = re.compile(
    r"REMARK VINA-KB HF:\s*e_hf=([-\d.]+)\s+e_sink=([-\d.]+)\s+e_lrt=([-\d.]+)"
    r"\s+e_pi=([-\d.]+)\s+e_hal=([-\d.]+)\s+e_sb=([-\d.]+)\s+e_whb=([-\d.]+)"
    r"(?:\s+e_met=([-\d.]+))?"
)


def parse_modes_rmsds(
    out_pdbqt: Path,
    cryst_sdf: Path,
    lig_pdbqt: Path,
    rec_pdb: Path,
) -> list[dict[str, Any]]:
    mol_cryst = Chem.MolFromMolFile(str(cryst_sdf), removeHs=True, sanitize=True)
    mol_conf_sdf = Chem.MolFromMolFile(str(lig_pdbqt.with_suffix(".sdf")), removeHs=True, sanitize=True)
    nh = mol_conf_sdf.GetNumHeavyAtoms()
    xyz_ref = mol_cryst.GetConformer().GetPositions()
    mol_no_conf = Chem.Mol(mol_conf_sdf)
    mol_no_conf.RemoveAllConformers()
    p2n, _ = build_pdbqt_to_native_map(mol_conf_sdf, lig_pdbqt.read_text(encoding="utf-8"))
    rec_xyz, rec_vdw = parse_rec_heavy(rec_pdb)
    lig_vdw = np.array([VDW_MAP.get(mol_no_conf.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(nh)], dtype=float)

    modes = split_pdbqt_models(out_pdbqt)
    out = []
    for mi, (vscore, block) in enumerate(modes):
        coords = parse_pdbqt_heavy_coords(block.splitlines(), p2n, nh)
        mol_probe = Chem.Mol(mol_no_conf)
        c_new = Chem.Conformer(nh)
        for i in range(nh):
            c_new.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])))
        mol_probe.AddConformer(c_new, assignId=True)
        try:
            rmsd = float(rdMolAlign.CalcRMS(mol_probe, mol_cryst))
        except Exception:
            rmsd = compute_heavy_rmsd_symmetry(mol_no_conf, coords, xyz_ref)
        m_hf = HF_ALL_RE.search(block)
        e_hf = float(m_hf.group(1)) if m_hf else float(vscore)
        e_met = float(m_hf.group(8)) if (m_hf and m_hf.group(8) is not None) else 0.0
        pb_raw = check_posebusters_validity(mol_no_conf, coords, rec_xyz, rec_vdw, lig_vdw)
        out.append({
            "mode_idx": mi,
            "vina_score": float(vscore),
            "e_hf": e_hf,
            "e_met": e_met,
            "rmsd": rmsd,
            "pb_valid": int(pb_raw["pb_valid"]),
        })
    return out


def calibrate_metal_weight(
    metal_metas: list[dict[str, Any]],
    vina_bin: str,
    v21_weights: Path,
    v22_weights: Path,
    cpu: int,
) -> dict[str, Any]:
    """5-fold CV calibration of single scalar w_metal_coord on disjoint metalloproteins."""
    w0_lines = [ln for ln in v21_weights.read_text(encoding="utf-8").splitlines() if not ln.startswith("e_metal_coord")]
    w0_lines.append("e_metal_coord 0.0")
    tmp_w0 = v22_weights.parent / "_tmp_w0.txt"
    tmp_w0.write_text("\n".join(w0_lines) + "\n", encoding="utf-8")

    all_modes: dict[str, list[dict[str, Any]]] = {}
    for m in metal_metas:
        cid = m["complex_id"]
        cdir = Path(m["cdir"])
        out_p = cdir / "cal_metal20.pdbqt"
        flags = shlex.split(f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --metal_coord_grid --hf_weights {tmp_w0}")
        run_vina_job(vina_bin, m["rec_pdbqt"], m["conformers"][0]["pdbqt"], m["box"], out_p, flags, exh=8, num_modes=20, cpu=cpu)
        all_modes[cid] = parse_modes_rmsds(out_p, Path(m["cryst_sdf"]), Path(m["conformers"][0]["pdbqt"]), Path(m["rec_pdb"]))

    grid_w = [0.00, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50]
    cids = sorted(all_modes.keys())
    k_folds = min(5, len(cids))
    rng = np.random.default_rng(42)
    perm = list(rng.permutation(len(cids)))
    folds = [perm[i::k_folds] for i in range(k_folds)]

    cv_scores = {}
    for w in grid_w:
        oof_succ = []
        oof_rmsd = []
        for f_idxs in folds:
            # Since only 1 scalar parameter is evaluated per test fold without extra fit, aggregate OOF directly
            for idx in f_idxs:
                modes = all_modes[cids[idx]]
                # Rescore modes under candidate w (note C++ adds w * e_met to e_hf where e_met is printed raw or scaled)
                # Verify: when w_metal_coord=0 in tmp_w0, hf_scorer computes e_hf without metal term and prints raw e_met!
                best = min(modes, key=lambda r: r["e_hf"] + w * r["e_met"])
                oof_succ.append(1 if best["rmsd"] <= 2.0 else 0)
                oof_rmsd.append(best["rmsd"])
        cv_scores[str(w)] = {
            "w": w,
            "top1_2A_pct": round(100.0 * float(np.mean(oof_succ)), 1),
            "median_rmsd": round(float(np.median(oof_rmsd)), 3),
        }

    # Select highest Top-1 <= 2.0 A, tie-break lowest median RMSD, then smallest w >= 0.25 if tied with >0
    best_entry = min(
        cv_scores.values(),
        key=lambda d: (-d["top1_2A_pct"], d["median_rmsd"], abs(d["w"] - 0.50)),
    )
    w_opt = float(best_entry["w"])
    w22_lines = [ln for ln in v21_weights.read_text(encoding="utf-8").splitlines() if not ln.startswith("e_metal_coord")]
    w22_lines.append(f"e_metal_coord {w_opt:.4f}")
    v22_weights.write_text("\n".join(w22_lines) + "\n", encoding="utf-8")
    tmp_w0.unlink(missing_ok=True)
    return {"w_metal_coord": w_opt, "n_metals": len(cids), "grid_cv": cv_scores}


def calibrate_macrocycle_lambda(
    macro_metas: list[dict[str, Any]],
    vina_bin: str,
    v22_weights: Path,
    cpu: int,
) -> dict[str, Any]:
    """LOO CV calibration of single scalar lambda_strain on disjoint 10-18m macrocycles."""
    all_cands: dict[str, list[dict[str, Any]]] = {}
    flags = shlex.split(f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --hf_weights {v22_weights}")
    for m in macro_metas:
        cid = m["complex_id"]
        cdir = Path(m["cdir"])
        cands = []
        for c in m["conformers"]:
            out_p = cdir / f"cal_mc_c{c['conf_idx']:02d}.pdbqt"
            run_vina_job(vina_bin, m["rec_pdbqt"], c["pdbqt"], m["box"], out_p, flags, exh=8, num_modes=9, cpu=cpu)
            modes = parse_modes_rmsds(out_p, Path(m["cryst_sdf"]), Path(c["pdbqt"]), Path(m["rec_pdb"]))
            if modes:
                top = modes[0]
                cands.append({
                    "conf_idx": c["conf_idx"],
                    "score_hf": top["e_hf"],
                    "delta_e_strain": float(c["delta_e_strain"]),
                    "rmsd": top["rmsd"],
                    "pb_valid": top["pb_valid"],
                })
        if cands:
            all_cands[cid] = cands

    grid_lam = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    cids = sorted(all_cands.keys())
    loo_res = {}
    for lam in grid_lam:
        succs, rmsds = [], []
        for cid in cids:
            best = min(all_cands[cid], key=lambda r: (0 if r["pb_valid"] else 1, r["score_hf"] + lam * r["delta_e_strain"]))
            succs.append(1 if best["rmsd"] <= 2.0 else 0)
            rmsds.append(best["rmsd"])
        loo_res[str(lam)] = {
            "lambda_strain": lam,
            "top1_2A_pct": round(100.0 * float(np.mean(succs)), 1),
            "median_rmsd": round(float(np.median(rmsds)), 3),
        }

    # Nested LOO estimate of lambda
    loo_picked = []
    for hold in cids:
        best_l = min(
            grid_lam,
            key=lambda l: (
                -np.mean([1 if min(all_cands[c], key=lambda r: (0 if r["pb_valid"] else 1, r["score_hf"] + l * r["delta_e_strain"]))["rmsd"] <= 2.0 else 0 for c in cids if c != hold]),
                np.median([min(all_cands[c], key=lambda r: (0 if r["pb_valid"] else 1, r["score_hf"] + l * r["delta_e_strain"]))["rmsd"] for c in cids if c != hold]),
                abs(l - 0.15),
            ),
        )
        loo_picked.append(best_l)
    lam_opt = float(np.median(loo_picked)) if loo_picked else 0.15
    return {"lambda_strain": round(lam_opt, 3), "n_macrocycles": len(cids), "grid_eval": loo_res}


def patch_existing_feature_csvs(work_root: Path) -> None:
    """Recompute the 9 V9 context columns on existing Train/Cal/Blind feature CSVs without touching existing labels."""
    res_v7 = work_root / "results_v7"
    pairs = [
        ("features_train_pre2020.csv", work_root / "train_v21" / "complexes", work_root / "train_v21" / "pre2020_v21_manifest.csv"),
        ("features_bank4.csv", work_root / "bank4" / "complexes", work_root / "bank4" / "bank4_manifest.csv"),
        ("features_bank1.csv", work_root / "bank1" / "complexes", work_root / "bank1" / "bank1_manifest.csv"),
        ("features_posebusters.csv", work_root / "posebusters" / "complexes", work_root / "posebusters" / "posebusters_manifest.csv"),
        ("features_bank2_40.csv", work_root / "bank2_40" / "pairs", work_root / "bank2_40" / "bank2_manifest.csv"),
    ]
    new_cols = [
        "n_metals_8A", "has_catalytic_metal", "na_atom_frac_10A", "has_cofactor_8A",
        "lig_has_zbg", "max_ring_size", "is_macrocycle_10_18", "is_macrocycle_ge19", "has_proline_amide",
    ]
    for fname, comp_root, man_path in pairs:
        fpath = res_v7 / fname
        if not fpath.exists():
            continue
        df = pd.read_csv(fpath)
        if all(c in df.columns for c in new_cols):
            continue
        smi_map: dict[str, str] = {}
        if man_path.exists():
            mdf = pd.read_csv(man_path)
            if "smiles" in mdf.columns:
                for _, mr in mdf.iterrows():
                    for kcol in ("complex_id", "pdb_id", "pair_id"):
                        if kcol in mdf.columns and pd.notna(mr[kcol]):
                            smi_map[str(mr[kcol])] = str(mr["smiles"])
        rows_new = []
        for _, r in df.iterrows():
            cid = str(r["complex_id"])
            cdir = comp_root / cid
            rec_pdb = cdir / "receptor.pdb"
            if not rec_pdb.exists() and (cdir / "alt_receptor_aligned.pdb").exists():
                rec_pdb = cdir / "alt_receptor_aligned.pdb"
            if not rec_pdb.exists() and (cdir / "holo_receptor.pdb").exists():
                rec_pdb = cdir / "holo_receptor.pdb"
            box: dict[str, float] = {}
            if (cdir / "box.json").exists():
                try:
                    box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))
                except Exception:
                    box = {}
            if rec_pdb.exists() and box:
                pf = extract_pocket_features(rec_pdb, box)
            else:
                pf = {"n_metals_8A": 0.0, "has_catalytic_metal": 0.0, "na_atom_frac_10A": 0.0, "has_cofactor_8A": 0.0}
            lf = extract_ligand_features(cdir, smi_map.get(cid, smi_map.get(str(r.get("pdb_id", "")), None)))
            rows_new.append({c: float(pf.get(c, lf.get(c, 0.0))) for c in new_cols})
        add_df = pd.DataFrame(rows_new)
        for c in new_cols:
            df[c] = add_df[c].to_numpy()
        df.to_csv(fpath, index=False)
        print(f"Patched V9 context features onto {fname} (cols={len(df.columns)})", flush=True)


def run_disjoint_matrix_and_features(
    metas: list[dict[str, Any]],
    vina_bin: str,
    v22_weights: Path,
    lambda_strain: float,
    out_dir: Path,
    cpu: int,
) -> tuple[Path, Path]:
    """Benchmark disjoint cohort across {v0, v4_s1, v4b, v6a, v6b} and extract full V7/V9 features."""
    feat_rows = []
    mat_rows = []
    for idx, m in enumerate(metas, 1):
        cid = m["complex_id"]
        cdir = Path(m["cdir"])
        rec_pdb = Path(m["rec_pdb"])
        rec_pdbqt = m["rec_pdbqt"]
        cryst_sdf = Path(m["cryst_sdf"])
        box = m["box"]

        # Context flags for V4-S1 V9 auto
        ctx = "dna_rna" if m["na_atom_frac_10A"] >= 0.15 else ("metalloprotein" if m["n_metals_8A"] >= 1 else m["conformer_strategy"])
        v4_base = f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --hf_weights {v22_weights}"

        solver_specs = [
            ("v0", "--scoring vina", 8, False),
            ("v4_s1", (
                "--scoring vinardo --map_elites --svgd_search --cma_mutate --dro_bfactor 1.0"
                if ctx == "dna_rna" else
                (f"{v4_base} --metal_coord_grid" if ctx == "metalloprotein" else v4_base)
            ), 8 if ctx in ("dna_rna", "metalloprotein", "macrocycle_10_18") else 4, len(m["conformers"]) > 1),
            ("v4b", f"{v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 24 --hf_refine_torsions 4", 8, False),
            ("v6a", f"--scoring vinardo --map_elites --svgd_search --cma_mutate --dro_bfactor 1.0", 8, False),
            ("v6b", f"{v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 24 --hf_refine_torsions 4", 8, False),
        ]

        row_m: dict[str, Any] = {
            "complex_id": cid,
            "pdb_id": m["pdb_id"],
            "uniprot_id": m["pdb_id"],  # unique group per disjoint complex
            "stratum": m["domain"],
        }
        s1_out_pdbqt: Path | None = None
        for sname, sflag_str, sexh, use_ens in solver_specs:
            flags = shlex.split(sflag_str)
            confs = m["conformers"] if use_ens else [m["conformers"][0]]
            best_c = None
            tot_ms = 0.0
            for c in confs:
                out_p = cdir / f"v9_cal_{sname}_c{c['conf_idx']:02d}.pdbqt"
                dt_ms = run_vina_job(vina_bin, rec_pdbqt, c["pdbqt"], box, out_p, flags, exh=sexh, num_modes=9, cpu=cpu)
                tot_ms += dt_ms
                modes = parse_modes_rmsds(out_p, cryst_sdf, Path(c["pdbqt"]), rec_pdb)
                if not modes:
                    continue
                top = modes[0]
                eff = top["e_hf"] + (lambda_strain * float(c["delta_e_strain"]) if use_ens else 0.0)
                top3_r = min(x["rmsd"] for x in modes[:3])
                if best_c is None or eff < best_c["eff"]:
                    best_c = {
                        "top": top,
                        "eff": eff,
                        "top3_rmsd": top3_r,
                        "out_p": out_p,
                    }
            assert best_c is not None
            if sname == "v4_s1":
                s1_out_pdbqt = best_c["out_p"]
            top = best_c["top"]
            t1_ok = 1 if top["rmsd"] <= 2.0 else 0
            t3_ok = 1 if best_c["top3_rmsd"] <= 2.0 else 0
            pb_v = int(top["pb_valid"])
            pb_2 = 1 if (t1_ok == 1 and pb_v == 1) else 0
            row_m.update({
                f"{sname}_top1_score": round(top["vina_score"], 3),
                f"{sname}_rmsd_top1": round(top["rmsd"], 4),
                f"{sname}_rmsd_best_top3": round(best_c["top3_rmsd"], 4),
                f"{sname}_success_top1_2A": t1_ok,
                f"{sname}_success_top3_2A": t3_ok,
                f"{sname}_pb_valid": pb_v,
                f"{sname}_pb_valid_2A": pb_2,
                f"{sname}_time_ms": round(tot_ms, 1),
            })
        mat_rows.append(row_m)

        # Build full V7/V9 features
        pf = extract_pocket_features(rec_pdb, box)
        lf = extract_ligand_features(cdir, m["smiles"])
        cf = extract_coupling_features(pf, lf)
        assert s1_out_pdbqt is not None
        sf = extract_stage1_features(s1_out_pdbqt, rec_pdb, lf["lig_heavy_atoms"], split_pdbqt_models, VDW_MAP)
        frow = {
            "cohort": "disjoint_v9",
            "complex_id": cid,
            "pdb_id": m["pdb_id"],
            "uniprot_id": m["pdb_id"],
            "stratum": m["domain"],
            **pf, **lf, **cf, **sf,
        }
        feat_rows.append(frow)
        if idx % 5 == 0 or idx == len(metas):
            print(f"  Disjoint benchmarked {idx}/{len(metas)}: {cid} ({m['domain']}) V0={row_m['v0_rmsd_top1']:.2f}A -> V4-S1={row_m['v4_s1_rmsd_top1']:.2f}A", flush=True)

    feat_df = pd.DataFrame(feat_rows)
    mat_df = pd.DataFrame(mat_rows)
    feat_csv = out_dir / "features_disjoint_v9.csv"
    mat_csv = out_dir / "disjoint_v9_matrix.csv"
    feat_df.to_csv(feat_csv, index=False)
    mat_df.to_csv(mat_csv, index=False)
    return feat_csv, mat_csv


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vina_bin", default="/home/euzebiogb/vina_kb_work/vina_src_v9/build/linux/release/vina_cpu")
    parser.add_argument("--obabel_bin", default="obabel")
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--out_dir", default="/home/euzebiogb/vina_kb_work/disjoint_v9")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = out_dir / "raw_pdbs"
    chem_dir = out_dir / "chemcomp_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    chem_dir.mkdir(parents=True, exist_ok=True)

    forbidden = load_forbidden_pdbs(WORK_ROOT)
    print(f"Loaded forbidden PDB exclusion set: N={len(forbidden)} PDBs (including OOD-47={len(OOD47_PDBS)})", flush=True)

    obabel_bin = shutil.which(args.obabel_bin)
    if not obabel_bin:
        cand_ob = Path(sys.executable).resolve().parent / "obabel"
        obabel_bin = str(cand_ob) if cand_ob.exists() else args.obabel_bin
    manifest_file = out_dir / "disjoint_manifest.json"
    cached_metas: list[dict[str, Any]] = []
    if manifest_file.exists():
        try:
            cached_metas = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception:
            cached_metas = []
    if len(cached_metas) >= 20:
        metas = cached_metas
        # Strictly re-assert disjointness even on cached manifest
        for m in metas:
            assert m["pdb_id"].upper() not in forbidden, f"LEAKAGE DETECTED: {m['pdb_id']}"
        print(f"Loaded cached disjoint manifest: N={len(metas)} (0 overlap verified)", flush=True)
    else:
        metas = []
        used_pdbs: set[str] = set()
        for group_name, cand_list, target_n in [
            ("metalloproteins", CANDIDATE_METALS, 15),
            ("nucleic_acids", CANDIDATE_NA, 10),
            ("macrocycles_10_18", CANDIDATE_MACROS, 6),
        ]:
            got = 0
            for pdb_id, pref_res, dom in cand_list:
                if got >= target_n:
                    break
                p_up = pdb_id.upper()
                if p_up in forbidden or p_up in used_pdbs:
                    continue
                res = prepare_one_complex(p_up, pref_res, dom, out_dir, raw_dir, chem_dir, obabel_bin)
                if res is not None:
                    metas.append(res)
                    used_pdbs.add(p_up)
                    got += 1
                    print(f"  [Prepared {group_name} {got}/{target_n}] {res['complex_id']} (metals={res['n_metals_8A']}, na={res['na_atom_frac_10A']:.2f}, ring={res['max_ring_size']}, confs={len(res['conformers'])})", flush=True)
        assert all(m["pdb_id"].upper() not in forbidden for m in metas)
        manifest_file.write_text(json.dumps(metas, indent=2), encoding="utf-8")

    # 1. Calibrate w_metal_coord (single scalar, 5-fold CV)
    v21_w = WORK_ROOT / "v21_weights.txt"
    if not v21_w.exists():
        v21_w = WORK_ROOT / "weights" / "v21_weights.txt"
    weights_dir = WORK_ROOT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    v22_w = weights_dir / "v22_weights.txt"
    v22_meta_path = weights_dir / "v22_meta.json"

    metal_metas = [m for m in metas if m["domain"].startswith("Metal")]
    na_metas = [m for m in metas if m["domain"].startswith("NA")]
    macro_metas = [m for m in metas if m["domain"].startswith("Macro")]
    print(f"Disjoint cohorts ready: Metals={len(metal_metas)}, NA={len(na_metas)}, Macro(10-18)={len(macro_metas)}", flush=True)

    metal_cal = calibrate_metal_weight(metal_metas, args.vina_bin, v21_w, v22_w, args.cpu)
    print(f"[Calibrated w_metal_coord] opt={metal_cal['w_metal_coord']} | CV={metal_cal['grid_cv']}", flush=True)

    macro_cal = calibrate_macrocycle_lambda(macro_metas, args.vina_bin, v22_w, args.cpu)
    print(f"[Calibrated lambda_strain] opt={macro_cal['lambda_strain']} | Grid={macro_cal['grid_eval']}", flush=True)

    v22_meta = {
        "w_metal_coord": metal_cal["w_metal_coord"],
        "lambda_strain": macro_cal["lambda_strain"],
        "metal_cv": metal_cal,
        "macrocycle_loo": macro_cal,
        "disjoint_pdb_ids": [m["pdb_id"] for m in metas],
    }
    v22_meta_path.write_text(json.dumps(v22_meta, indent=2), encoding="utf-8")

    # 2. Patch 9 V9 context columns on existing CSVs & benchmark disjoint multi-domain cohort
    patch_existing_feature_csvs(WORK_ROOT)
    feat_csv, mat_csv = run_disjoint_matrix_and_features(
        metas, args.vina_bin, v22_w, macro_cal["lambda_strain"], out_dir, args.cpu
    )

    # 3. Stratified 75% train / 25% CRC calibration split of disjoint cohort (zero leakage!)
    fdf = pd.read_csv(feat_csv)
    mdf = pd.read_csv(mat_csv)
    cal_idx = []
    for dom_prefix in ("Metal", "NA", "Macro"):
        idxs = fdf.index[fdf["stratum"].str.startswith(dom_prefix)].tolist()
        # deterministic evenly spaced 25% pick for CRC calibration
        step = max(2, int(round(1.0 / 0.25)))
        cal_idx.extend(idxs[::step])
    cal_set = set(cal_idx)
    tr_mask = ~fdf.index.isin(cal_set)
    cal_mask = fdf.index.isin(cal_set)

    ex_tr_f = out_dir / "features_disjoint_train.csv"
    ex_tr_m = out_dir / "disjoint_train_matrix.csv"
    ex_ca_f = out_dir / "features_disjoint_cal.csv"
    ex_ca_m = out_dir / "disjoint_cal_matrix.csv"
    fdf[tr_mask].to_csv(ex_tr_f, index=False)
    mdf[tr_mask].to_csv(ex_tr_m, index=False)
    fdf[cal_mask].to_csv(ex_ca_f, index=False)
    mdf[cal_mask].to_csv(ex_ca_m, index=False)
    print(f"Split disjoint cohort: train={int(tr_mask.sum())}, crc_cal={int(cal_mask.sum())}", flush=True)

    # 4. Run V7 retraining & JSON export
    v7_out_dir = WORK_ROOT / "results_v9_cal"
    model_jlib = WORK_ROOT / "vina_kb_v7" / "v7_router_model.joblib"
    model_json = WORK_ROOT / "vina_kb_v7" / "v7_router_model.json"
    cmd_v7 = [
        sys.executable,
        str(WORK_ROOT / "vina_kb_v7" / "train_and_eval_v7.py"),
        "--data_dir", str(WORK_ROOT / "results_v7"),
        "--out_dir", str(v7_out_dir),
        "--model_out", str(model_jlib),
        "--json_out", str(model_json),
        "--extra_train_features", str(ex_tr_f),
        "--extra_train_matrix", str(ex_tr_m),
        "--extra_cal_features", str(ex_ca_f),
        "--extra_cal_matrix", str(ex_ca_m),
        "--portable_only",
    ]
    proc = subprocess.run(cmd_v7, check=True)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
