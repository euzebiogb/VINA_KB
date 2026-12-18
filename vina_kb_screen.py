#!/usr/bin/env python3
"""Vina-KB Production Virtual Screening CLI (V4-S1 + V8a Soft-Core MMFF94s + V7 Conformal Confidence)."""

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
from typing import Any

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "benchmark" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "vina_kb_v7"))
sys.path.insert(0, str(REPO_ROOT / "vina_kb_v8"))

from run_benchmark_v0 import build_pdbqt_to_native_map, split_pdbqt_models  # noqa: E402
from run_posebusters_v6 import VDW_MAP, parse_pdbqt_heavy_coords, parse_rec_heavy  # noqa: E402
from stats_and_pb_eval import check_posebusters_validity  # noqa: E402
from extract_v7_features import (  # noqa: E402
    extract_coupling_features,
    extract_ligand_features,
    extract_pocket_features,
    extract_stage1_features,
)
from conformer_ensemble import analyze_ligand_conformer_class, generate_conformer_ensemble  # noqa: E402
from portable_v7 import load_v7_portable_bundle, predict_portable_instance  # noqa: E402
from post_opt_softcore import optimize_pose_softcore_mmff  # noqa: E402


HF_RE = re.compile(
    r"REMARK VINA-KB HF:\s*e_hf=([-\d.]+)\s+e_sink=([-\d.]+)\s+e_lrt=([-\d.]+)"
    r"\s+e_pi=([-\d.]+)\s+e_hal=([-\d.]+)\s+e_sb=([-\d.]+)\s+e_whb=([-\d.]+)"
    r"(?:\s+e_met=([-\d.]+))?"
)
ALPHA_TAU_ONLINE = {"0.15": 0.650, "0.20": 0.635, "0.25": 0.430}
ALPHA_TAU_PRE = {"0.15": 0.645, "0.20": 0.580, "0.25": 0.540}

METAL_AD4_TYPES = {
    "ZN": "Zn", "MN": "Mn", "MG": "Mg", "FE": "Fe", "FE2": "Fe", "CA": "Ca",
    "CU": "Zn", "CO": "Fe", "NI": "Zn", "CD": "Zn",
    "SR": "Ca", "BA": "Ca", "K": "Mg", "NA": "Mg", "RB": "Mg", "CS": "Mg", "LI": "Mg",
}
ISOLATED_IONS = set(METAL_AD4_TYPES.keys()) | {"HG", "TL", "PB", "CL", "BR", "I"}
VALID_AD4_TYPES = {
    "C", "A", "N", "NA", "NS", "OA", "OS", "SA", "S", "H", "HD", "HS",
    "P", "Br", "BR", "Cl", "CL", "F", "I", "Si", "Mg", "Zn", "Mn", "Ca", "Fe",
}


def resolve_vina_bin(user_bin: str | None) -> str:
    if user_bin:
        p = Path(user_bin)
        if p.exists():
            return str(p.resolve())
        found = shutil.which(user_bin)
        if found:
            return found
        raise FileNotFoundError(f"Vina binary not found: {user_bin}")
    for rel in (
        REPO_ROOT / "vina_src" / "build" / "linux" / "release" / "vina",
        REPO_ROOT / "vina_src_v9" / "build" / "linux" / "release" / "vina",
        REPO_ROOT / "vina_src" / "build" / "linux" / "release" / "vina_cpu",
        REPO_ROOT / "vina_src_v9" / "build" / "linux" / "release" / "vina_cpu",
    ):
        if rel.exists():
            return str(rel)
    found = shutil.which("vina")
    if found:
        return found
    local_bin = REPO_ROOT / "vina_src" / "build" / "linux" / "release" / "vina"
    raise FileNotFoundError(
        f"Compiled vina binary not found at {local_bin} or on PATH. "
        "Build it first via: cd vina_src/build/linux/release && make -j8"
    )


def resolve_obabel(user_obabel: str) -> str:
    found = shutil.which(user_obabel)
    if found:
        return found
    cand = Path(sys.executable).resolve().parent / user_obabel
    if cand.exists():
        return str(cand)
    raise FileNotFoundError(
        f"OpenBabel executable '{user_obabel}' not found. Install via conda/mamba (environment.yml)."
    )


def _parse_pdb_bfactors(rec_pdb: Path) -> tuple[dict[tuple[str, str, str, str], float], np.ndarray, np.ndarray]:
    """Extract crystallographic B-factors keyed by (atom, resname, chain, resseq) + coordinate fallback."""
    bf_map: dict[tuple[str, str, str, str], float] = {}
    coords: list[list[float]] = []
    bfs: list[float] = []
    for ln in rec_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        aname = ln[12:16].strip()
        rname = ln[17:20].strip()
        chain = ln[21:22].strip()
        rseq = ln[22:26].strip()
        try:
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            bf = float(ln[60:66]) if len(ln) >= 66 and ln[60:66].strip() else 0.0
        except ValueError:
            continue
        bf_map[(aname, rname, chain, rseq)] = bf
        coords.append([x, y, z])
        bfs.append(bf)
    xyz = np.asarray(coords, dtype=float) if coords else np.zeros((0, 3), dtype=float)
    bf_arr = np.asarray(bfs, dtype=float) if bfs else np.zeros((0,), dtype=float)
    return bf_map, xyz, bf_arr


def _postprocess_receptor_pdbqt(rec_pdbqt: Path, rec_pdb: Path) -> None:
    """Fix metal AD4 types, strip spurious ion H/HD atoms, and inject crystal B-factors."""
    bf_map, pdb_xyz, pdb_bfs = _parse_pdb_bfactors(rec_pdb)
    out_lines: list[str] = []
    for ln in rec_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")):
            out_lines.append(ln)
            continue
        padded = ln.ljust(79)
        aname = padded[12:16].strip()
        rname = padded[17:20].strip().upper()
        chain = padded[21:22].strip()
        rseq = padded[22:26].strip()
        ad4 = padded[77:79].strip()

        # Never leave OpenBabel-added H/HD attached to isolated metal/halide ions
        if rname in ISOLATED_IONS and (ad4 in ("H", "HD") or aname.startswith("H")):
            continue

        # Ensure genuine/crystallographic ions retain valid Vina AD4 types (avoid protein backbone CA!)
        if rname in METAL_AD4_TYPES and aname.upper() in METAL_AD4_TYPES:
            fixed_ad4 = METAL_AD4_TYPES[rname]
            padded = padded[:77] + f"{fixed_ad4:<2s}" + padded[79:]
            ad4 = fixed_ad4
        elif ad4 not in VALID_AD4_TYPES:
            fallback_ad4 = "S" if ad4.upper() == "SE" else ("Ca" if ad4.upper() in ("SR", "BA", "PB", "CD", "HG") else "C")
            padded = padded[:77] + f"{fallback_ad4:<2s}" + padded[79:]
            ad4 = fallback_ad4

        # Restore crystallographic B-factors for pocket-relative --dro_bfactor
        bf = bf_map.get((aname, rname, chain, rseq))
        if bf is None and len(pdb_xyz) > 0:
            try:
                p = np.array([float(padded[30:38]), float(padded[38:46]), float(padded[46:54])], dtype=float)
                d2 = np.sum((pdb_xyz - p) ** 2, axis=1)
                idx = int(np.argmin(d2))
                if d2[idx] < 0.04:
                    bf = float(pdb_bfs[idx])
            except ValueError:
                bf = None
        if bf is not None:
            padded = padded[:60] + f"{bf:6.2f}" + padded[66:]

        out_lines.append(padded.rstrip())
    rec_pdbqt.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def prepare_receptor(receptor_path: Path, work_dir: Path, obabel_bin: str) -> tuple[Path, Path]:
    rec_dir = work_dir / "receptor"
    rec_dir.mkdir(parents=True, exist_ok=True)
    suf = receptor_path.suffix.lower()
    if suf == ".pdb":
        rec_pdb = rec_dir / "receptor.pdb"
        shutil.copy2(receptor_path, rec_pdb)
        rec_pdbqt = rec_dir / "receptor.pdbqt"
        if not rec_pdbqt.exists():
            # Omit '--partialcharge gasteiger' which crashes on catalytic metals; use pH 7.4 polar Hs
            proc = subprocess.run(
                [obabel_bin, str(rec_pdb), "-xr", "-p", "7.4", "-O", str(rec_pdbqt)],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0 or not rec_pdbqt.exists() or rec_pdbqt.stat().st_size < 100:
                subprocess.run([obabel_bin, str(rec_pdb), "-xr", "-O", str(rec_pdbqt)], check=True, capture_output=True)
            _postprocess_receptor_pdbqt(rec_pdbqt, rec_pdb)
        return rec_pdb, rec_pdbqt
    elif suf == ".pdbqt":
        rec_pdbqt = rec_dir / "receptor.pdbqt"
        shutil.copy2(receptor_path, rec_pdbqt)
        rec_pdb = rec_dir / "receptor.pdb"
        if not rec_pdb.exists():
            subprocess.run([obabel_bin, str(rec_pdbqt), "-O", str(rec_pdb)], check=True, capture_output=True)
        return rec_pdb, rec_pdbqt
    else:
        raise ValueError(f"Unsupported receptor extension '{suf}' (use .pdb or .pdbqt)")


def compute_box(args: argparse.Namespace) -> dict[str, float]:
    if args.ref_ligand:
        ref = Path(args.ref_ligand).resolve()
        if ref.suffix.lower() == ".sdf":
            mol = Chem.MolFromMolFile(str(ref), removeHs=True, sanitize=True)
        elif ref.suffix.lower() == ".pdb":
            mol = Chem.MolFromPDBFile(str(ref), removeHs=True, sanitize=True)
        else:
            mol = Chem.MolFromMol2File(str(ref), removeHs=True, sanitize=True)
        if mol is None or mol.GetNumConformers() == 0:
            raise ValueError(f"Could not read 3D coordinates from --ref_ligand: {ref}")
        pts = mol.GetConformer().GetPositions()
        ctr = np.mean(pts, axis=0)
        spans = np.max(pts, axis=0) - np.min(pts, axis=0)
        bsz = np.maximum(20.0, spans + 8.0)
        return {
            "center_x": round(float(ctr[0]), 3),
            "center_y": round(float(ctr[1]), 3),
            "center_z": round(float(ctr[2]), 3),
            "size_x": round(float(bsz[0]), 2),
            "size_y": round(float(bsz[1]), 2),
            "size_z": round(float(bsz[2]), 2),
        }
    if not args.box_center:
        raise ValueError("Provide either --ref_ligand or --box_center 'x,y,z'")
    cx, cy, cz = [float(v.strip()) for v in args.box_center.split(",")]
    sx, sy, sz = [float(v.strip()) for v in args.box_size.split(",")]
    return {"center_x": cx, "center_y": cy, "center_z": cz, "size_x": sx, "size_y": sy, "size_z": sz}


def _safe_id(raw_id: str, idx: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id.strip())
    return cleaned if cleaned else f"lig_{idx:05d}"


def _sdf_to_pdbqt(obabel_bin: str, sdf_path: Path, pdbqt_path: Path) -> None:
    if pdbqt_path.exists() and pdbqt_path.stat().st_size >= 50:
        return
    proc = subprocess.run(
        [obabel_bin, str(sdf_path), "-O", str(pdbqt_path), "-p", "7.4"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0 or not pdbqt_path.exists() or pdbqt_path.stat().st_size < 50:
        subprocess.run([obabel_bin, str(sdf_path), "-O", str(pdbqt_path), "-xh"], check=True, capture_output=True)


def load_and_prepare_ligands(
    lig_input: Path,
    work_dir: Path,
    obabel_bin: str,
    enable_ensemble: bool = True,
) -> list[dict[str, Any]]:
    lig_root = work_dir / "ligands"
    lig_root.mkdir(parents=True, exist_ok=True)
    mols: list[tuple[str, Chem.Mol]] = []

    if lig_input.is_dir():
        for sdf in sorted(lig_input.glob("*.sdf")):
            sup = Chem.SDMolSupplier(str(sdf), removeHs=True, sanitize=True)
            for k, m in enumerate(sup):
                if m is not None:
                    name = m.GetProp("_Name") if m.HasProp("_Name") and m.GetProp("_Name").strip() else f"{sdf.stem}_{k}"
                    mols.append((name, m))
    elif lig_input.suffix.lower() in (".smi", ".smiles", ".ism", ".txt"):
        for idx, line in enumerate(lig_input.read_text(encoding="utf-8", errors="ignore").splitlines()):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = re.split(r"[\s,\t]+", s)
            smi = parts[0]
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue  # skips header lines gracefully
            name = parts[1] if len(parts) > 1 and parts[1].strip() else f"mol_{idx+1:05d}"
            mols.append((name, mol))
    elif lig_input.suffix.lower() in (".sdf", ".sd"):
        sup = Chem.SDMolSupplier(str(lig_input), removeHs=True, sanitize=True)
        for idx, m in enumerate(sup):
            if m is not None:
                name = m.GetProp("_Name") if m.HasProp("_Name") and m.GetProp("_Name").strip() else f"mol_{idx+1:05d}"
                mols.append((name, m))
    else:
        raise ValueError(f"Unsupported --ligands format: {lig_input} (use .smi, .sdf, or directory of .sdf)")

    if not mols:
        raise ValueError(f"No valid molecules parsed from {lig_input}")

    prepared: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, (raw_name, mol_no_h) in enumerate(mols):
        lid = _safe_id(raw_name, idx + 1)
        if lid in seen_ids:
            lid = f"{lid}_{idx+1}"
        seen_ids.add(lid)
        ldir = lig_root / lid
        ldir.mkdir(parents=True, exist_ok=True)
        sdf_path = ldir / "ligand_native.sdf"
        pdbqt_path = ldir / "ligand_native.pdbqt"

        has_3d = mol_no_h.GetNumConformers() > 0 and mol_no_h.GetConformer().Is3D()
        mol_2d_clean = Chem.MolFromSmiles(Chem.MolToSmiles(mol_no_h))
        cls_info = analyze_ligand_conformer_class(mol_no_h)
        strat = cls_info["conformer_strategy"]
        need_ensemble = enable_ensemble and strat != "standard"

        ens_confs: list[dict[str, Any]] = []
        ens_manifest_path = ldir / "conformer_ensemble.json"

        if need_ensemble:
            ens_res = generate_conformer_ensemble(mol_no_h, seed=42, max_k=10)
            for ci, cdict in enumerate(ens_res["conformers"]):
                csdf = ldir / f"conf_{ci:02d}.sdf"
                cpdbqt = ldir / f"conf_{ci:02d}.pdbqt"
                cmol = Chem.Mol(cdict["mol"])
                cmol.SetProp("_Name", f"{lid}_c{ci:02d}")
                if not csdf.exists():
                    w = Chem.SDWriter(str(csdf))
                    w.write(cmol)
                    w.close()
                _sdf_to_pdbqt(obabel_bin, csdf, cpdbqt)
                ens_confs.append({
                    "conf_idx": ci,
                    "sdf": csdf,
                    "pdbqt": cpdbqt,
                    "mol_no_h": cmol,
                    "delta_e_strain": float(cdict["delta_e_strain"]),
                })
            ens_manifest_path.write_text(
                json.dumps(
                    {
                        "conformer_strategy": strat,
                        "k": len(ens_confs),
                        "strains": [c["delta_e_strain"] for c in ens_confs],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        # Preserve explicit input 3D coordinates when provided; only embed from SMILES when 2D/SMILES
        if has_3d:
            mol3d = Chem.Mol(mol_no_h)
            mol3d.SetProp("_Name", lid)
            if not sdf_path.exists():
                w = Chem.SDWriter(str(sdf_path))
                w.write(mol3d)
                w.close()
        else:
            if ens_confs:
                mol3d = Chem.Mol(ens_confs[0]["mol_no_h"])
                mol3d.SetProp("_Name", lid)
                if not sdf_path.exists():
                    shutil.copy2(ens_confs[0]["sdf"], sdf_path)
            else:
                ens_one = generate_conformer_ensemble(mol_no_h, seed=42, max_k=1)
                mol3d = Chem.Mol(ens_one["conformers"][0]["mol"])
                mol3d.SetProp("_Name", lid)
                if not sdf_path.exists():
                    w = Chem.SDWriter(str(sdf_path))
                    w.write(mol3d)
                    w.close()

        _sdf_to_pdbqt(obabel_bin, sdf_path, pdbqt_path)
        if not ens_confs:
            ens_confs = [{
                "conf_idx": 0,
                "sdf": sdf_path,
                "pdbqt": pdbqt_path,
                "mol_no_h": mol3d,
                "delta_e_strain": 0.0,
            }]

        prepared.append({
            "ligand_id": lid,
            "smiles": Chem.MolToSmiles(mol_2d_clean if mol_2d_clean is not None else mol3d),
            "ldir": ldir,
            "sdf": sdf_path,
            "pdbqt": pdbqt_path,
            "mol_no_h": mol3d,
            "conformer_info": cls_info,
            "conformers": ens_confs,
        })
    return prepared


def detect_complex_context(pkt_feats: dict[str, float], cls_info: dict[str, Any]) -> str:
    na_frac = float(pkt_feats.get("na_atom_frac_10A", 0.0))
    n_met = float(pkt_feats.get("n_metals_8A", 0.0))
    has_cof = float(pkt_feats.get("has_cofactor_8A", 0.0))
    if na_frac >= 0.15 and n_met >= 1.0:
        return "hybrid_na_metal"
    if na_frac >= 0.15:
        return "dna_rna"
    if n_met >= 1.0 and has_cof >= 1.0:
        return "heme_metalloprotein"
    if n_met >= 2.0:
        return "binuclear_metalloprotein"
    if n_met >= 1.0:
        return "metalloprotein"
    strat = str(cls_info.get("conformer_strategy", "standard"))
    if strat != "standard":
        return strat
    return "standard_protein"


def build_pre_dock_warnings(pkt_feats: dict[str, float], cls_info: dict[str, Any]) -> list[str]:
    """Deterministic pre-docking physical risk diagnostics from pocket & ligand chemistry."""
    warns: list[str] = []
    if int(cls_info.get("max_ring_size", 0)) >= 19:
        warns.append("MACROCYCLE_GE19_OOD")
    if int(cls_info.get("n_rotatable_bonds", 0)) >= 12:
        warns.append("HIGH_ROTATABLE_FLEX")
    na_frac = float(pkt_feats.get("na_atom_frac_10A", 0.0))
    n_met = float(pkt_feats.get("n_metals_8A", 0.0))
    if na_frac >= 0.15:
        warns.append("NA_NO_EXPLICIT_WATER")
    if na_frac >= 0.15 and n_met >= 1.0:
        warns.append("HYBRID_NA_METAL")
    if n_met >= 2.0:
        warns.append("BINUCLEAR_METAL")
    if n_met >= 1.0 and float(pkt_feats.get("has_cofactor_8A", 0.0)) >= 1.0:
        warns.append("HEME_COFACTOR")
    if float(pkt_feats.get("pkt_bfac_mean_8A", 0.0)) >= 40.0:
        warns.append("HIGH_POCKET_BFACTOR")
    return warns


def build_dock_flags(
    mode: str,
    weights_file: Path,
    use_gpu_grid: bool,
    context: str = "standard_protein",
) -> tuple[list[str], int]:
    v4_base = f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --hf_weights {weights_file}"
    gpu_flag = "--gpu_grid " if use_gpu_grid else ""
    if mode == "auto":
        if context == "dna_rna":
            return shlex.split(f"{gpu_flag}--scoring vinardo --map_elites --svgd_search --cma_mutate --dro_bfactor 1.0"), 8
        if context in ("metalloprotein", "binuclear_metalloprotein", "heme_metalloprotein", "hybrid_na_metal"):
            return shlex.split(f"{gpu_flag}{v4_base} --metal_coord_grid"), 8
        if context in ("macrocycle_10_18", "macrocycle_ge19"):
            return shlex.split(f"{gpu_flag}{v4_base}"), 8
        return shlex.split(f"{gpu_flag}{v4_base}"), 4
    if mode in ("best", "fast"):
        return shlex.split(f"{gpu_flag}{v4_base}"), 4
    elif mode == "high_accuracy":
        return shlex.split(f"{gpu_flag}{v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 24 --hf_refine_torsions 4"), 8
    elif mode == "vinardo":
        return shlex.split(f"{gpu_flag}--scoring vinardo --map_elites --svgd_search --cma_mutate --dro_bfactor 1.0"), 8
    raise ValueError(mode)


def _dock_single_conformer(
    conf_item: dict[str, Any],
    conf_tag: str,
    lid: str,
    rec_pdb: Path,
    rec_pdbqt: Path,
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    box: dict[str, float],
    vina_bin: str,
    dock_flags: list[str],
    exhaustiveness: int,
    cpu: int,
    apply_v8a: bool,
    mode: str,
    lambda_strain: float,
    poses_dir: Path,
) -> dict[str, Any]:
    pdir = poses_dir / lid
    pdir.mkdir(parents=True, exist_ok=True)
    suffix = f"{mode}_{conf_tag}" if conf_tag else mode
    out_pdbqt = pdir / f"docked_{suffix}.pdbqt"
    time_json = pdir / f"time_{suffix}.json"
    log_path = pdir / f"docked_{suffix}.log"

    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 150 and time_json.exists():
        dt_ms = float(json.loads(time_json.read_text(encoding="utf-8"))["time_ms"])
    else:
        cmd = [
            vina_bin,
            "--receptor", str(rec_pdbqt),
            "--ligand", str(conf_item["pdbqt"]),
            "--center_x", str(box["center_x"]),
            "--center_y", str(box["center_y"]),
            "--center_z", str(box["center_z"]),
            "--size_x", str(box["size_x"]),
            "--size_y", str(box["size_y"]),
            "--size_z", str(box["size_z"]),
            "--exhaustiveness", str(exhaustiveness),
            "--num_modes", "9",
            "--cpu", str(cpu),
            "--seed", "42",
            "--out", str(out_pdbqt),
        ] + dock_flags
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        log_path.write_text(proc.stdout + ("\n[STDERR]\n" + proc.stderr if proc.stderr else ""), encoding="utf-8")
        if proc.returncode != 0 or not out_pdbqt.exists() or out_pdbqt.stat().st_size <= 150:
            raise RuntimeError(f"Docking failed for {lid} ({suffix}): {proc.stderr[-300:]}")
        time_json.write_text(json.dumps({"time_ms": round(dt_ms, 1)}), encoding="utf-8")

    models = split_pdbqt_models(out_pdbqt)
    if not models:
        raise RuntimeError(f"No docked poses found in {out_pdbqt}")
    top1_vina_score = float(models[0][0]) if models[0][0] is not None else float("nan")
    m_hf = HF_RE.search(models[0][1])
    score_hf = float(m_hf.group(1)) if m_hf else top1_vina_score
    e_met = float(m_hf.group(8)) if (m_hf and m_hf.group(8) is not None) else 0.0

    mol_ref = Chem.Mol(conf_item["mol_no_h"])
    nh = mol_ref.GetNumHeavyAtoms()
    lig_pdbqt_text = conf_item["pdbqt"].read_text(encoding="utf-8")
    p2n, _ = build_pdbqt_to_native_map(mol_ref, lig_pdbqt_text)
    coords0 = parse_pdbqt_heavy_coords(models[0][1].splitlines(), p2n, nh)
    lig_vdw = np.array([VDW_MAP.get(mol_ref.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(nh)], dtype=float)
    mol_no_conf = Chem.Mol(mol_ref)
    mol_no_conf.RemoveAllConformers()

    if apply_v8a:
        final_xyz, opt_ms, pb_dict, did_opt = optimize_pose_softcore_mmff(
            mol_no_conf, coords0, rec_xyz, rec_vdw, lig_vdw,
            check_posebusters_validity, k_tether=10.0, w_rep=50.0, mode="triggered",
        )
    else:
        t_pb = time.perf_counter()
        final_xyz = coords0
        pb_dict = check_posebusters_validity(mol_no_conf, final_xyz, rec_xyz, rec_vdw, lig_vdw)
        opt_ms = (time.perf_counter() - t_pb) * 1000.0
        did_opt = False

    de_strain = float(conf_item.get("delta_e_strain", 0.0))
    score_effective = float(score_hf + lambda_strain * de_strain)

    return {
        "conf_idx": int(conf_item.get("conf_idx", 0)),
        "out_pdbqt": out_pdbqt,
        "mol_no_conf": mol_no_conf,
        "final_xyz": final_xyz,
        "nh": nh,
        "pb_dict": pb_dict,
        "did_opt": did_opt,
        "dt_ms": dt_ms,
        "opt_ms": opt_ms,
        "top1_vina_score": top1_vina_score,
        "score_hf": score_hf,
        "e_met": e_met,
        "delta_e_strain": de_strain,
        "score_effective": score_effective,
    }


def screen_one_ligand(
    item: dict[str, Any],
    rec_pdb: Path,
    rec_pdbqt: Path,
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    pkt_feats: dict[str, float],
    box: dict[str, float],
    vina_bin: str,
    weights_file: Path,
    use_gpu_grid: bool,
    cpu: int,
    apply_v8a: bool,
    mode: str,
    alpha_key: str,
    lambda_strain: float,
    v7_bundle: dict[str, Any],
    v7_is_portable: bool,
    poses_dir: Path,
) -> dict[str, Any]:
    lid = item["ligand_id"]
    cls_info = item.get("conformer_info", analyze_ligand_conformer_class(item["mol_no_h"]))
    context = detect_complex_context(pkt_feats, cls_info) if mode == "auto" else mode
    pre_warns = build_pre_dock_warnings(pkt_feats, cls_info)
    dock_flags, exhaustiveness = build_dock_flags(mode, weights_file, use_gpu_grid, context=context)

    confs = item.get("conformers", [])
    if mode == "auto" and len(confs) > 1:
        cand_results = [
            _dock_single_conformer(
                c, f"c{c['conf_idx']:02d}", lid, rec_pdb, rec_pdbqt, rec_xyz, rec_vdw,
                box, vina_bin, dock_flags, exhaustiveness, cpu, apply_v8a, mode, lambda_strain, poses_dir,
            )
            for c in confs
        ]
        # Rank across conformers by effective score = score_hf + lambda_strain * delta_e_strain (PB-valid preferred on ties)
        best = min(cand_results, key=lambda r: (0 if r["pb_dict"]["pb_valid"] else 1, r["score_effective"], r["score_hf"]))
        dt_ms = sum(r["dt_ms"] for r in cand_results)
        opt_ms = sum(r["opt_ms"] for r in cand_results)
    else:
        single_conf = confs[0] if confs else {
            "conf_idx": 0, "pdbqt": item["pdbqt"], "mol_no_h": item["mol_no_h"], "delta_e_strain": 0.0,
        }
        best = _dock_single_conformer(
            single_conf, "", lid, rec_pdb, rec_pdbqt, rec_xyz, rec_vdw,
            box, vina_bin, dock_flags, exhaustiveness, cpu, apply_v8a, mode, lambda_strain, poses_dir,
        )
        dt_ms = best["dt_ms"]
        opt_ms = best["opt_ms"]

    out_pdbqt = best["out_pdbqt"]
    mol_no_conf = best["mol_no_conf"]
    final_xyz = best["final_xyz"]
    nh = best["nh"]
    pb_dict = best["pb_dict"]
    did_opt = best["did_opt"]
    score_hf = best["score_hf"]
    score_effective = best["score_effective"]
    top1_vina_score = best["top1_vina_score"]

    # Build V7 features (zero crystal coords) & compute V7 Conformal Solvability Confidence
    lig_feats = extract_ligand_features(item["ldir"], item["smiles"])
    lig_feats.update({
        "max_ring_size": float(cls_info.get("max_ring_size", lig_feats.get("max_ring_size", 0))),
        "is_macrocycle_10_18": float(1 if 10 <= int(cls_info.get("max_ring_size", 0)) <= 18 else 0),
        "is_macrocycle_ge19": float(1 if int(cls_info.get("max_ring_size", 0)) >= 19 else 0),
        "has_proline_amide": float(cls_info.get("has_proline_amide", 0)),
        "lig_has_zbg": float(cls_info.get("lig_has_zbg", lig_feats.get("lig_has_zbg", 0))),
    })
    cpl_feats = extract_coupling_features(pkt_feats, lig_feats)
    feats = {**pkt_feats, **lig_feats, **cpl_feats}

    use_online = (mode in ("best", "fast")) or (mode == "auto" and context != "dna_rna")
    v7_mode_used = "V7-Online" if use_online else "V7-Pre"
    if use_online:
        st1_feats = extract_stage1_features(out_pdbqt, rec_pdb, lig_feats["lig_heavy_atoms"], split_pdbqt_models, VDW_MAP)
        feats.update(st1_feats)

    if v7_is_portable:
        pred = predict_portable_instance(
            v7_bundle, feats, mode=v7_mode_used, target="top1_2A", alpha=f"alpha_{alpha_key}",
        )
        p_solv = float(pred["p_solvable"])
        conf_flag = str(pred["confidence_flag"])
    else:
        if use_online:
            spec = v7_bundle["top1_2A"]["V7-Online"]
            tau_high = ALPHA_TAU_ONLINE["0.15"]
            tau_med = ALPHA_TAU_ONLINE[alpha_key]
        else:
            spec = v7_bundle["top1_2A"]["V7-Pre"]
            tau_high = ALPHA_TAU_PRE["0.15"]
            tau_med = ALPHA_TAU_PRE[alpha_key]

        x_vec = np.array([[float(feats.get(c, np.nan)) for c in spec["feature_cols"]]], dtype=float)
        p_solvers = [float(spec["models"][s].predict_proba(x_vec)[0, 1]) for s in v7_bundle["solvers"]]
        p_dir = float(spec["models"]["solv_direct"].predict_proba(x_vec)[0, 1])
        p_solv = 0.5 * p_dir + 0.5 * max(p_solvers)

        if int(feats.get("max_ring_size", 0)) >= 19:
            conf_flag = "WARNING_MACROCYCLE_OOD"
        elif p_solv >= tau_high:
            conf_flag = "HIGH_CONFIDENCE"
        elif p_solv >= tau_med:
            conf_flag = "MEDIUM_CONFIDENCE"
        else:
            conf_flag = "WARNING_INTRACTABLE"

    score_pose = float(score_effective)
    score_rank = float(score_pose / (max(1, nh) ** (1.0 / 3.0)))

    # Build final 3D RDKit pose for SDF export
    pose_mol = Chem.Mol(mol_no_conf)
    conf = Chem.Conformer(nh)
    for i in range(nh):
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(final_xyz[i, 0]), float(final_xyz[i, 1]), float(final_xyz[i, 2])))
    pose_mol.AddConformer(conf, assignId=True)
    pose_mol.SetProp("_Name", lid)
    pose_mol.SetProp("context", context)
    pose_mol.SetProp("n_heavy", str(int(nh)))
    pose_mol.SetProp("score_hf", f"{score_hf:.4f}")
    pose_mol.SetProp("score_pose", f"{score_pose:.4f}")
    pose_mol.SetProp("score_rank", f"{score_rank:.4f}")
    pose_mol.SetProp("score_effective", f"{score_effective:.4f}")
    pose_mol.SetProp("vina_score", f"{top1_vina_score:.3f}")
    pose_mol.SetProp("e_metal_coord", f"{best['e_met']:.4f}")
    pose_mol.SetProp("delta_e_strain", f"{best['delta_e_strain']:.4f}")
    pose_mol.SetProp("p_solvable", f"{p_solv:.4f}")
    pose_mol.SetProp("confidence_flag", conf_flag)
    pose_mol.SetProp("pre_dock_warnings", ";".join(pre_warns) if pre_warns else "NONE")
    pose_mol.SetProp("pb_valid", str(int(pb_dict["pb_valid"])))

    return {
        "row": {
            "ligand_id": lid,
            "smiles": item["smiles"],
            "n_heavy": int(nh),
            "context": context,
            "pre_dock_warnings": ";".join(pre_warns) if pre_warns else "NONE",
            "n_conformers_docked": len(confs) if (mode == "auto" and len(confs) > 1) else 1,
            "best_conf_idx": best["conf_idx"],
            "delta_e_strain": round(best["delta_e_strain"], 3),
            "score_hf": round(score_hf, 4),
            "score_pose": round(score_pose, 4),
            "score_rank": round(score_rank, 4),
            "score_effective": round(score_effective, 4),
            "e_metal_coord": round(best["e_met"], 4),
            "vina_score": round(top1_vina_score, 3),
            "p_solvable": round(p_solv, 4),
            "confidence_flag": conf_flag,
            "v7_filter": v7_mode_used,
            "pb_valid": int(pb_dict["pb_valid"]),
            "v8a_opt_triggered": int(did_opt),
            "dock_time_ms": round(dt_ms, 1),
            "v8a_time_ms": round(opt_ms, 1),
            "total_time_ms": round(dt_ms + opt_ms, 1),
        },
        "pose_mol": pose_mol,
    }


def main() -> int:
    v22_w = REPO_ROOT / "weights" / "v22_weights.txt"
    v21_w = REPO_ROOT / "weights" / "v21_weights.txt"
    default_weights = str(v22_w if v22_w.exists() else v21_w)

    v7_json = REPO_ROOT / "vina_kb_v7" / "v7_router_model.json"
    v7_jlib = REPO_ROOT / "vina_kb_v7" / "v7_router_model.joblib"
    default_v7 = str(v7_json if v7_json.exists() else v7_jlib)

    parser = argparse.ArgumentParser(
        description="Vina-KB V9 Production Virtual Screening (Default 'auto': Context-Aware Metal/NA/Macrocycle + V4-S1 + V8a + Portable V7)"
    )
    parser.add_argument("--receptor", required=True, help="Receptor structure (.pdb or .pdbqt)")
    parser.add_argument("--ligands", required=True, help="Ligand library (.smi, .sdf, or directory of .sdf files)")
    parser.add_argument("--ref_ligand", default="", help="Reference bound ligand (.sdf/.pdb/.mol2) to auto-define binding box")
    parser.add_argument("--box_center", default="", help="Binding box center 'x,y,z' (required if --ref_ligand not set)")
    parser.add_argument("--box_size", default="20.0,20.0,20.0", help="Binding box size 'sx,sy,sz' in Angstroms")
    parser.add_argument("--mode", choices=["auto", "best", "fast", "high_accuracy", "vinardo"], default="auto")
    parser.add_argument(
        "--rank_by",
        choices=["score_rank", "score_pose"],
        default="score_rank",
        help="Inter-ligand ranking score: size-debiased 'score_rank' (default, score_pose/N_heavy^(1/3)) or unnormalized 'score_pose'",
    )
    parser.add_argument("--alpha", choices=["0.15", "0.20", "0.25"], default="0.25", help="Conformal Intractable-Case risk level (default 0.25)")
    parser.add_argument("--lambda_strain", type=float, default=None, help="Optional strain penalty weight for multi-conformer ranking")
    parser.add_argument("--gpu_grid", action="store_true", help="Enable AMD ROCm HIP GPU grid acceleration (if compiled)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--workers", type=int, default=4, help="Parallel ligand workers")
    parser.add_argument("--cpu", type=int, default=4, help="CPU threads per Vina job")
    parser.add_argument("--top_n_export", type=int, default=50, help="Number of top-ranked ligands to export in top_hits.sdf")
    parser.add_argument("--vina_bin", default="", help="Optional path to compiled Vina-KB executable")
    parser.add_argument("--obabel_bin", default="obabel", help="OpenBabel executable")
    parser.add_argument("--weights_file", default=default_weights)
    parser.add_argument("--v7_model", default=default_v7)
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    work_dir = out_dir / "_prep"
    poses_dir = out_dir / "poses"
    out_dir.mkdir(parents=True, exist_ok=True)

    vina_bin = resolve_vina_bin(args.vina_bin or None)
    obabel_bin = resolve_obabel(args.obabel_bin)
    weights_file = Path(args.weights_file).resolve()

    v7_path = Path(args.v7_model).resolve()
    if v7_path.suffix.lower() == ".json":
        v7_bundle = load_v7_portable_bundle(v7_path)
        v7_is_portable = True
    else:
        v7_bundle = joblib.load(v7_path)
        v7_is_portable = False

    lambda_strain = 0.15
    meta_path = weights_file.parent / "v22_meta.json"
    if meta_path.exists():
        try:
            lambda_strain = float(json.loads(meta_path.read_text(encoding="utf-8")).get("lambda_strain", 0.15))
        except Exception:
            lambda_strain = 0.15
    if args.lambda_strain is not None:
        lambda_strain = float(args.lambda_strain)

    rec_pdb, rec_pdbqt = prepare_receptor(Path(args.receptor).resolve(), work_dir, obabel_bin)
    box = compute_box(args)
    ligands = load_and_prepare_ligands(Path(args.ligands).resolve(), work_dir, obabel_bin, enable_ensemble=(args.mode == "auto"))

    rec_xyz, rec_vdw = parse_rec_heavy(rec_pdb)
    pkt_feats = extract_pocket_features(rec_pdb, box)
    apply_v8a = args.mode in ("auto", "best", "high_accuracy", "vinardo")

    print(
        f"[Vina-KB Screen] mode={args.mode} (V8a={apply_v8a}, lambda_strain={lambda_strain:.3f}) | N={len(ligands)} ligands | "
        f"metals={int(pkt_feats.get('n_metals_8A', 0))} | na_frac={pkt_feats.get('na_atom_frac_10A', 0.0):.2f} | "
        f"box=({box['center_x']},{box['center_y']},{box['center_z']}) size=({box['size_x']},{box['size_y']},{box['size_z']})",
        flush=True,
    )

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                screen_one_ligand,
                it, rec_pdb, rec_pdbqt, rec_xyz, rec_vdw, pkt_feats, box,
                vina_bin, weights_file, args.gpu_grid, args.cpu, apply_v8a,
                args.mode, args.alpha, lambda_strain, v7_bundle, v7_is_portable, poses_dir,
            )
            for it in ligands
        ]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 10 == 0 or idx == len(ligands):
                print(f"  Completed {idx}/{len(ligands)}", flush=True)

    if args.rank_by == "score_rank":
        results.sort(key=lambda r: (r["row"]["score_rank"], r["row"]["score_pose"], -r["row"]["p_solvable"]))
    else:
        results.sort(key=lambda r: (r["row"]["score_pose"], r["row"]["score_hf"], -r["row"]["p_solvable"]))
    rows = [r["row"] for r in results]
    for rank_i, row in enumerate(rows, 1):
        row["rank"] = rank_i
    ordered_cols = ["rank"] + [k for k in rows[0].keys() if k != "rank"]

    csv_path = out_dir / "screening_ranked.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ordered_cols)
        w.writeheader()
        w.writerows(rows)

    sdf_path = out_dir / "top_hits.sdf"
    sdw = Chem.SDWriter(str(sdf_path))
    for r in results[: args.top_n_export]:
        sdw.write(r["pose_mol"])
    sdw.close()

    n_tot = len(rows)
    n_high = sum(1 for r in rows if r["confidence_flag"] == "HIGH_CONFIDENCE")
    n_med = sum(1 for r in rows if r["confidence_flag"] == "MEDIUM_CONFIDENCE")
    n_om = sum(1 for r in rows if r["confidence_flag"] == "WARNING_INTRACTABLE")
    n_mc_ood = sum(1 for r in rows if r["confidence_flag"] == "WARNING_MACROCYCLE_OOD")
    summary = {
        "mode": args.mode,
        "rank_by": args.rank_by,
        "alpha": args.alpha,
        "lambda_strain": lambda_strain,
        "v8a_enabled": apply_v8a,
        "v7_portable": v7_is_portable,
        "n_ligands": n_tot,
        "box": box,
        "confidence_counts": {
            "HIGH_CONFIDENCE": n_high,
            "MEDIUM_CONFIDENCE": n_med,
            "WARNING_INTRACTABLE": n_om,
            "WARNING_MACROCYCLE_OOD": n_mc_ood,
        },
        "pb_valid_pct": round(100.0 * sum(r["pb_valid"] for r in rows) / n_tot, 1),
        "median_time_ms": round(float(np.median([r["total_time_ms"] for r in rows])), 1),
        "top_5_hits": rows[:5],
    }
    (out_dir / "screening_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Done] Ranked CSV -> {csv_path}\n[Done] Top SDF -> {sdf_path}\n[Summary] {json.dumps(summary['confidence_counts'])} | PB-Valid={summary['pb_valid_pct']}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
