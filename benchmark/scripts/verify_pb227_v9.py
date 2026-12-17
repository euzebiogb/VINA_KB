#!/usr/bin/env python3
"""Verify Zero Regression on Blind PoseBusters (N=227) for Vina-KB V9 (V4-S1 + V8a + v22_weights)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

import numpy as np
from rdkit import Chem

WORK_ROOT = Path("/home/euzebiogb/vina_kb_work")
if not (WORK_ROOT / "vina_kb_v8").exists():
    WORK_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(WORK_ROOT))
sys.path.insert(0, str(WORK_ROOT / "scripts"))
sys.path.insert(0, str(WORK_ROOT / "vina_kb_v8"))

from run_benchmark_v0 import build_pdbqt_to_native_map, get_symmetry_automorphisms, split_pdbqt_models  # noqa: E402
from run_posebusters_v6 import VDW_MAP, parse_pdbqt_heavy_coords, parse_rec_heavy  # noqa: E402
from stats_and_pb_eval import check_posebusters_validity  # noqa: E402
from post_opt_softcore import optimize_pose_softcore_mmff  # noqa: E402


def _sym_rmsd_coords(ref_xyz: np.ndarray, autos: list[tuple[int, ...]], probe_xyz: np.ndarray) -> float:
    best = 1e9
    for perm in autos:
        perm_xyz = probe_xyz[list(perm)]
        r = float(np.sqrt(np.mean(np.sum((ref_xyz - perm_xyz) ** 2, axis=1))))
        if r < best:
            best = r
    return best


def eval_one(
    vina_bin: str,
    weights_file: str,
    pb_dir: Path,
    out_dir: Path,
    row: dict[str, str],
    cpu: int,
) -> dict[str, Any]:
    cid = row["complex_id"]
    cdir = pb_dir / "complexes" / cid
    rec_pdbqt = cdir / "receptor.pdbqt"
    rec_pdb = cdir / "receptor.pdb"
    lig_pdbqt = cdir / "ligand_native.pdbqt"
    lig_sdf = cdir / "ligand_native.sdf"
    box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))

    pdir = out_dir / "poses" / cid
    pdir.mkdir(parents=True, exist_ok=True)
    docked_out = pdir / "docked_v9_s1.pdbqt"
    time_json = pdir / "time_v9_s1.json"

    flags = shlex.split(f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --hf_weights {weights_file}")
    if docked_out.exists() and docked_out.stat().st_size > 200 and time_json.exists():
        dt_ms = float(json.loads(time_json.read_text(encoding="utf-8")).get("ms", 0.0))
    else:
        cmd = [
            vina_bin,
            "--receptor", str(rec_pdbqt),
            "--ligand", str(lig_pdbqt),
            "--center_x", str(box["center_x"]),
            "--center_y", str(box["center_y"]),
            "--center_z", str(box["center_z"]),
            "--size_x", str(box["size_x"]),
            "--size_y", str(box["size_y"]),
            "--size_z", str(box["size_z"]),
            "--exhaustiveness", "4",
            "--num_modes", "9",
            "--cpu", str(cpu),
            "--seed", "42",
            "--out", str(docked_out),
        ] + flags
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not docked_out.exists() or docked_out.stat().st_size < 100:
            raise RuntimeError(f"PB V9 failed on {cid}: {proc.stderr}")
        time_json.write_text(json.dumps({"ms": round(dt_ms, 1)}), encoding="utf-8")

    nat = Chem.RemoveHs(Chem.SDMolSupplier(str(lig_sdf), sanitize=True, removeHs=False)[0])
    ref_xyz = nat.GetConformer().GetPositions()
    autos = get_symmetry_automorphisms(nat)
    p2n, _ = build_pdbqt_to_native_map(nat, lig_pdbqt.read_text(encoding="utf-8"))
    models = split_pdbqt_models(docked_out)
    top1_raw = parse_pdbqt_heavy_coords(models[0][1].splitlines(), p2n, nat.GetNumAtoms())

    rec_xyz, rec_vdw = parse_rec_heavy(rec_pdb)
    lig_vdw = np.array([VDW_MAP.get(a.GetAtomicNum(), 1.9) for a in nat.GetAtoms()], dtype=float)
    mol_nc = Chem.Mol(nat)
    mol_nc.RemoveAllConformers()

    final_xyz, opt_ms, pb_res, did_opt = optimize_pose_softcore_mmff(
        mol_nc, top1_raw, rec_xyz, rec_vdw, lig_vdw,
        check_posebusters_validity, k_tether=10.0, w_rep=50.0, mode="triggered",
    )
    r1_raw = _sym_rmsd_coords(ref_xyz, autos, top1_raw)
    r1_v8a = _sym_rmsd_coords(ref_xyz, autos, final_xyz)
    return {
        "complex_id": cid,
        "pdb_id": row["pdb_id"],
        "rmsd_raw": round(r1_raw, 4),
        "rmsd_v8a": round(r1_v8a, 4),
        "top1_2A_raw": int(r1_raw <= 2.0),
        "top1_2A_v8a": int(r1_v8a <= 2.0),
        "pb_valid": int(pb_res["pb_valid"]),
        "pb_valid_2A": int(pb_res["pb_valid"] and r1_v8a <= 2.0),
        "v8a_opt_triggered": int(did_opt),
        "time_ms": round(dt_ms + opt_ms, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pb_dir", default="/home/euzebiogb/vina_kb_work/posebusters")
    parser.add_argument("--vina_bin", default="/home/euzebiogb/vina_kb_work/vina_src_v9/build/linux/release/vina_cpu")
    parser.add_argument("--weights_file", default="/home/euzebiogb/vina_kb_work/weights/v22_weights.txt")
    parser.add_argument("--out_dir", default="/home/euzebiogb/vina_kb_work/results_pb227_v9")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()

    pb_dir = Path(args.pb_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((pb_dir / "posebusters_manifest.csv").open(encoding="utf-8")))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_one, args.vina_bin, args.weights_file, pb_dir, out_dir, r, args.cpu) for r in rows]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 25 == 0 or idx == len(rows):
                print(f"  PB227 V9 {idx}/{len(rows)}", flush=True)

    results.sort(key=lambda d: d["complex_id"])
    csv_out = out_dir / "pb227_v9_results.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    n = len(results)
    summary = {
        "n": n,
        "top1_2A_raw_pct": round(100.0 * sum(r["top1_2A_raw"] for r in results) / n, 1),
        "top1_2A_v8a_pct": round(100.0 * sum(r["top1_2A_v8a"] for r in results) / n, 1),
        "pb_valid_pct": round(100.0 * sum(r["pb_valid"] for r in results) / n, 1),
        "pb_valid_2A_pct": round(100.0 * sum(r["pb_valid_2A"] for r in results) / n, 1),
        "median_rmsd_v8a": round(float(np.median([r["rmsd_v8a"] for r in results])), 3),
        "median_time_ms": round(float(np.median([r["time_ms"] for r in results])), 1),
        "v8a_triggered_n": sum(r["v8a_opt_triggered"] for r in results),
    }
    res_dir = WORK_ROOT / "results_ood47_v9"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "pb227_v9_regression.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "pb227_v9_regression.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[PB227 V9 Regression] {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
