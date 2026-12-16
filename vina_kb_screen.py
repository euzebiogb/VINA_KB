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
from post_opt_softcore import optimize_pose_softcore_mmff  # noqa: E402


HF_RE = re.compile(
    r"REMARK VINA-KB HF:\s*e_hf=([-\d.]+)\s+e_sink=([-\d.]+)\s+e_lrt=([-\d.]+)"
    r"\s+e_pi=([-\d.]+)\s+e_hal=([-\d.]+)\s+e_sb=([-\d.]+)\s+e_whb=([-\d.]+)"
)
ALPHA_TAU_ONLINE = {"0.15": 0.650, "0.20": 0.635, "0.25": 0.430}
ALPHA_TAU_PRE = {"0.15": 0.645, "0.20": 0.580, "0.25": 0.540}


def resolve_vina_bin(user_bin: str | None) -> str:
    if user_bin:
        p = Path(user_bin)
        if p.exists():
            return str(p.resolve())
        found = shutil.which(user_bin)
        if found:
            return found
        raise FileNotFoundError(f"Vina binary not found: {user_bin}")
    local_bin = REPO_ROOT / "vina_src" / "build" / "linux" / "release" / "vina"
    if local_bin.exists():
        return str(local_bin)
    found = shutil.which("vina")
    if found:
        return found
    raise FileNotFoundError(
        f"Compiled vina binary not found at {local_bin} or on PATH. "
        "Build it first via: cd vina_src/build/linux/release && make -j8"
    )


def resolve_obabel(user_obabel: str) -> str:
    found = shutil.which(user_obabel)
    if not found:
        raise FileNotFoundError(
            f"OpenBabel executable '{user_obabel}' not found. Install via conda/mamba (environment.yml)."
        )
    return found


def prepare_receptor(receptor_path: Path, work_dir: Path, obabel_bin: str) -> tuple[Path, Path]:
    rec_dir = work_dir / "receptor"
    rec_dir.mkdir(parents=True, exist_ok=True)
    suf = receptor_path.suffix.lower()
    if suf == ".pdb":
        rec_pdb = rec_dir / "receptor.pdb"
        shutil.copy2(receptor_path, rec_pdb)
        rec_pdbqt = rec_dir / "receptor.pdbqt"
        if not rec_pdbqt.exists():
            subprocess.run([obabel_bin, str(rec_pdb), "-xr", "-O", str(rec_pdbqt)], check=True, capture_output=True)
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


def load_and_prepare_ligands(lig_input: Path, work_dir: Path, obabel_bin: str) -> list[dict[str, Any]]:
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

        # Ensure clean 3D coordinates (ETKDGv3 + MMFF94s) if molecule has no 3D conformer
        has_3d = mol_no_h.GetNumConformers() > 0 and mol_no_h.GetConformer().Is3D()
        mol_2d_clean = Chem.MolFromSmiles(Chem.MolToSmiles(mol_no_h))
        if not has_3d or not sdf_path.exists():
            mh = Chem.AddHs(mol_no_h)
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            rc = AllChem.EmbedMolecule(mh, params)
            if rc != 0:
                AllChem.EmbedMolecule(mh, useRandomCoords=True, randomSeed=42)
            try:
                AllChem.MMFFOptimizeMolecule(mh, mmffVariant="MMFF94s", maxIters=200)
            except Exception:
                pass
            mol3d = Chem.RemoveHs(mh)
            mol3d.SetProp("_Name", lid)
            w = Chem.SDWriter(str(sdf_path))
            w.write(mol3d)
            w.close()
        else:
            mol3d = Chem.Mol(mol_no_h)
            mol3d.SetProp("_Name", lid)
            w = Chem.SDWriter(str(sdf_path))
            w.write(mol3d)
            w.close()

        if not pdbqt_path.exists() or pdbqt_path.stat().st_size < 50:
            # Add pH 7.4 polar/all Hs with OpenBabel into PDBQT
            subprocess.run([obabel_bin, str(sdf_path), "-O", str(pdbqt_path), "-xh"], check=True, capture_output=True)

        prepared.append({
            "ligand_id": lid,
            "smiles": Chem.MolToSmiles(mol_2d_clean if mol_2d_clean is not None else mol3d),
            "ldir": ldir,
            "sdf": sdf_path,
            "pdbqt": pdbqt_path,
            "mol_no_h": mol3d,
        })
    return prepared


def build_dock_flags(mode: str, weights_file: Path, use_gpu_grid: bool) -> tuple[list[str], int]:
    v4_base = f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --hf_weights {weights_file}"
    gpu_flag = "--gpu_grid " if use_gpu_grid else ""
    if mode in ("best", "fast"):
        return shlex.split(f"{gpu_flag}{v4_base}"), 4
    elif mode == "high_accuracy":
        return shlex.split(f"--gpu_grid {v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 24 --hf_refine_torsions 4"), 8
    elif mode == "vinardo":
        return shlex.split(f"{gpu_flag}--scoring vinardo --map_elites --svgd_search --cma_mutate --dro_bfactor 1.0"), 8
    raise ValueError(mode)


def screen_one_ligand(
    item: dict[str, Any],
    rec_pdb: Path,
    rec_pdbqt: Path,
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    pkt_feats: dict[str, float],
    box: dict[str, float],
    vina_bin: str,
    dock_flags: list[str],
    exhaustiveness: int,
    cpu: int,
    apply_v8a: bool,
    mode: str,
    alpha_key: str,
    v7_bundle: dict[str, Any],
    poses_dir: Path,
) -> dict[str, Any]:
    lid = item["ligand_id"]
    pdir = poses_dir / lid
    pdir.mkdir(parents=True, exist_ok=True)
    out_pdbqt = pdir / f"docked_{mode}.pdbqt"
    time_json = pdir / f"time_{mode}.json"
    log_path = pdir / f"docked_{mode}.log"

    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 150 and time_json.exists():
        dt_ms = float(json.loads(time_json.read_text(encoding="utf-8"))["time_ms"])
    else:
        cmd = [
            vina_bin,
            "--receptor", str(rec_pdbqt),
            "--ligand", str(item["pdbqt"]),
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
            raise RuntimeError(f"Docking failed for {lid}: {proc.stderr[-300:]}")
        time_json.write_text(json.dumps({"time_ms": round(dt_ms, 1)}), encoding="utf-8")

    models = split_pdbqt_models(out_pdbqt)
    if not models:
        raise RuntimeError(f"No docked poses found in {out_pdbqt}")
    top1_vina_score = float(models[0][0]) if models[0][0] is not None else float("nan")
    m_hf = HF_RE.search(models[0][1])
    score_hf = float(m_hf.group(1)) if m_hf else top1_vina_score

    mol_ref = Chem.Mol(item["mol_no_h"])
    nh = mol_ref.GetNumHeavyAtoms()
    lig_pdbqt_text = item["pdbqt"].read_text(encoding="utf-8")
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

    # Build V7 features (zero crystal coords) & compute V7 Conformal Solvability Confidence
    lig_feats = extract_ligand_features(item["ldir"], item["smiles"])
    cpl_feats = extract_coupling_features(pkt_feats, lig_feats)
    feats = {**pkt_feats, **lig_feats, **cpl_feats}

    if mode in ("best", "fast"):
        # V7-Online calibrated directly on V4-S1 Stage-1 probe
        st1_feats = extract_stage1_features(out_pdbqt, rec_pdb, lig_feats["lig_heavy_atoms"], split_pdbqt_models, VDW_MAP)
        feats.update(st1_feats)
        spec = v7_bundle["top1_2A"]["V7-Online"]
        tau_high = ALPHA_TAU_ONLINE["0.15"]
        tau_med = ALPHA_TAU_ONLINE[alpha_key]
        v7_mode_used = "V7-Online"
    else:
        spec = v7_bundle["top1_2A"]["V7-Pre"]
        tau_high = ALPHA_TAU_PRE["0.15"]
        tau_med = ALPHA_TAU_PRE[alpha_key]
        v7_mode_used = "V7-Pre"

    x_vec = np.array([[float(feats.get(c, np.nan)) for c in spec["feature_cols"]]], dtype=float)
    p_solvers = [float(spec["models"][s].predict_proba(x_vec)[0, 1]) for s in v7_bundle["solvers"]]
    p_dir = float(spec["models"]["solv_direct"].predict_proba(x_vec)[0, 1])
    p_solv = 0.5 * p_dir + 0.5 * max(p_solvers)

    if p_solv >= tau_high:
        conf_flag = "HIGH_CONFIDENCE"
    elif p_solv >= tau_med:
        conf_flag = "MEDIUM_CONFIDENCE"
    else:
        conf_flag = "WARNING_CASO_OMISSO"

    # Build final 3D RDKit pose for SDF export
    pose_mol = Chem.Mol(mol_no_conf)
    conf = Chem.Conformer(nh)
    for i in range(nh):
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(final_xyz[i, 0]), float(final_xyz[i, 1]), float(final_xyz[i, 2])))
    pose_mol.AddConformer(conf, assignId=True)
    pose_mol.SetProp("_Name", lid)
    pose_mol.SetProp("score_hf", f"{score_hf:.4f}")
    pose_mol.SetProp("vina_score", f"{top1_vina_score:.3f}")
    pose_mol.SetProp("p_solvable", f"{p_solv:.4f}")
    pose_mol.SetProp("confidence_flag", conf_flag)
    pose_mol.SetProp("pb_valid", str(int(pb_dict["pb_valid"])))

    return {
        "row": {
            "ligand_id": lid,
            "smiles": item["smiles"],
            "score_hf": round(score_hf, 4),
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
    parser = argparse.ArgumentParser(
        description="Vina-KB Production Virtual Screening (Default 'best': V4-S1 + V8a Soft-Core MMFF94s + V7 Conformal Confidence)"
    )
    parser.add_argument("--receptor", required=True, help="Receptor structure (.pdb or .pdbqt)")
    parser.add_argument("--ligands", required=True, help="Ligand library (.smi, .sdf, or directory of .sdf files)")
    parser.add_argument("--ref_ligand", default="", help="Reference bound ligand (.sdf/.pdb/.mol2) to auto-define binding box")
    parser.add_argument("--box_center", default="", help="Binding box center 'x,y,z' (required if --ref_ligand not set)")
    parser.add_argument("--box_size", default="20.0,20.0,20.0", help="Binding box size 'sx,sy,sz' in Angstroms")
    parser.add_argument("--mode", choices=["best", "fast", "high_accuracy", "vinardo"], default="best")
    parser.add_argument("--alpha", choices=["0.15", "0.20", "0.25"], default="0.25", help="Conformal Caso Omisso risk level (default 0.25)")
    parser.add_argument("--gpu_grid", action="store_true", help="Enable AMD ROCm HIP GPU grid acceleration (if compiled)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--workers", type=int, default=4, help="Parallel ligand workers")
    parser.add_argument("--cpu", type=int, default=4, help="CPU threads per Vina job")
    parser.add_argument("--top_n_export", type=int, default=50, help="Number of top-ranked ligands to export in top_hits.sdf")
    parser.add_argument("--vina_bin", default="", help="Optional path to compiled Vina-KB executable")
    parser.add_argument("--obabel_bin", default="obabel", help="OpenBabel executable")
    parser.add_argument("--weights_file", default=str(REPO_ROOT / "weights" / "v21_weights.txt"))
    parser.add_argument("--v7_model", default=str(REPO_ROOT / "vina_kb_v7" / "v7_router_model.joblib"))
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    work_dir = out_dir / "_prep"
    poses_dir = out_dir / "poses"
    out_dir.mkdir(parents=True, exist_ok=True)

    vina_bin = resolve_vina_bin(args.vina_bin or None)
    obabel_bin = resolve_obabel(args.obabel_bin)
    weights_file = Path(args.weights_file).resolve()
    v7_bundle = joblib.load(Path(args.v7_model).resolve())

    rec_pdb, rec_pdbqt = prepare_receptor(Path(args.receptor).resolve(), work_dir, obabel_bin)
    box = compute_box(args)
    ligands = load_and_prepare_ligands(Path(args.ligands).resolve(), work_dir, obabel_bin)

    rec_xyz, rec_vdw = parse_rec_heavy(rec_pdb)
    pkt_feats = extract_pocket_features(rec_pdb, box)
    dock_flags, exhaustiveness = build_dock_flags(args.mode, weights_file, args.gpu_grid)
    apply_v8a = args.mode in ("best", "high_accuracy", "vinardo")

    print(
        f"[Vina-KB Screen] mode={args.mode} (V8a={apply_v8a}) | N={len(ligands)} ligands | "
        f"box=({box['center_x']},{box['center_y']},{box['center_z']}) size=({box['size_x']},{box['size_y']},{box['size_z']})",
        flush=True,
    )

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                screen_one_ligand,
                it, rec_pdb, rec_pdbqt, rec_xyz, rec_vdw, pkt_feats, box,
                vina_bin, dock_flags, exhaustiveness, args.cpu, apply_v8a,
                args.mode, args.alpha, v7_bundle, poses_dir,
            )
            for it in ligands
        ]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 10 == 0 or idx == len(ligands):
                print(f"  Completed {idx}/{len(ligands)}", flush=True)

    results.sort(key=lambda r: (r["row"]["score_hf"], -r["row"]["p_solvable"]))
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
    n_om = sum(1 for r in rows if r["confidence_flag"] == "WARNING_CASO_OMISSO")
    summary = {
        "mode": args.mode,
        "alpha": args.alpha,
        "v8a_enabled": apply_v8a,
        "n_ligands": n_tot,
        "box": box,
        "confidence_counts": {"HIGH_CONFIDENCE": n_high, "MEDIUM_CONFIDENCE": n_med, "WARNING_CASO_OMISSO": n_om},
        "pb_valid_pct": round(100.0 * sum(r["pb_valid"] for r in rows) / n_tot, 1),
        "median_time_ms": round(float(np.median([r["total_time_ms"] for r in rows])), 1),
        "top_5_hits": rows[:5],
    }
    (out_dir / "screening_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Done] Ranked CSV -> {csv_path}\n[Done] Top SDF -> {sdf_path}\n[Summary] {json.dumps(summary['confidence_counts'])} | PB-Valid={summary['pb_valid_pct']}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
