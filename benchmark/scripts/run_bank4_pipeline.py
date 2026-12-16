"""Run Vina variant on Bank 4 calibration complexes (sequential --cpu 4 for exact cascade timing)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shlex
import statistics
import sys
from typing import Any

from rdkit import Chem

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
if (ROOT_DIR.parent.parent / "benchmark" / "scripts").exists():
    sys.path.insert(0, str(ROOT_DIR.parent.parent))
    from benchmark.scripts.run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
        run_cmd,
        split_pdbqt_models,
    )
else:
    from run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
        run_cmd,
        split_pdbqt_models,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--bank-dir", required=True)
    parser.add_argument("--vina-bin", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--num-modes", type=int, default=9)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bank_dir = Path(args.bank_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(args.extra_args) if args.extra_args else []

    manifest_rows = list(csv.DictReader((bank_dir / "bank4_manifest.csv").open(encoding="utf-8")))
    results: list[dict[str, Any]] = []

    for idx, row in enumerate(manifest_rows, start=1):
        pid = row["pdb_id"]
        cdir = bank_dir / "complexes" / pid
        rec_pdbqt = cdir / "receptor.pdbqt"
        lig_pdbqt = cdir / "ligand_native.pdbqt"
        lig_sdf = cdir / "ligand_native.sdf"
        box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))

        nat = Chem.RemoveHs(Chem.SDMolSupplier(str(lig_sdf), sanitize=True, removeHs=False)[0])
        ref_xyz = nat.GetConformer().GetPositions()
        automorphisms = get_symmetry_automorphisms(nat)
        p2n, _ = build_pdbqt_to_native_map(nat, lig_pdbqt.read_text(encoding="utf-8"))

        pose_dir = out_dir / "poses" / pid
        pose_dir.mkdir(parents=True, exist_ok=True)
        docked_out = pose_dir / f"docked_{args.tag}.pdbqt"

        cmd = [
            args.vina_bin,
            "--receptor", str(rec_pdbqt),
            "--ligand", str(lig_pdbqt),
            "--center_x", str(box["center_x"]),
            "--center_y", str(box["center_y"]),
            "--center_z", str(box["center_z"]),
            "--size_x", str(box["size_x"]),
            "--size_y", str(box["size_y"]),
            "--size_z", str(box["size_z"]),
            "--exhaustiveness", str(args.exhaustiveness),
            "--num_modes", str(args.num_modes),
            "--cpu", str(args.cpu),
            "--seed", str(args.seed),
            "--out", str(docked_out),
        ] + extra

        rc, dt_ms, stdout_rd, stderr_rd = run_cmd(cmd)
        if rc != 0:
            raise RuntimeError(f"Bank 4 {args.tag} failed for {pid}: {stderr_rd}\n{stdout_rd}")

        models = split_pdbqt_models(docked_out)
        rmsds = [compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, p2n, blk) for _, blk in models]
        scores = [sc for sc, _ in models if sc is not None]
        rec = {
            "pdb_id": pid,
            "stratum": row["stratum"],
            "rot_bonds": int(row["rot_bonds"]),
            "top1_score": round(scores[0], 3) if scores else float("nan"),
            "rmsd_top1": round(rmsds[0], 3) if rmsds else 99.0,
            "rmsd_best_top3": round(min(rmsds[:3]), 3) if rmsds else 99.0,
            "rmsd_best_top9": round(min(rmsds), 3) if rmsds else 99.0,
            "success_top1_2A": int(bool(rmsds) and rmsds[0] <= 2.0),
            "redock_time_ms": round(dt_ms, 1),
        }
        results.append(rec)
        if idx % 10 == 0 or idx == len(manifest_rows):
            print(f"[{args.tag} {idx:02d}/{len(manifest_rows)}] {pid} Top1={rec['rmsd_top1']:.2f}A {rec['redock_time_ms']:.0f}ms", flush=True)

    with (out_dir / f"{args.tag}_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    n = len(results)
    top1 = [r["rmsd_top1"] for r in results]
    times = [r["redock_time_ms"] for r in results]
    summary = {
        "tag": args.tag,
        "n": n,
        "top1_2A_pct": round(100.0 * sum(1 for x in top1 if x <= 2.0) / n, 1),
        "top3_2A_pct": round(100.0 * sum(1 for r in results if r["rmsd_best_top3"] <= 2.0) / n, 1),
        "top9_2A_pct": round(100.0 * sum(1 for r in results if r["rmsd_best_top9"] <= 2.0) / n, 1),
        "rmsd_top1_median": round(statistics.median(top1), 3),
        "time_mean_ms": round(statistics.mean(times), 1),
    }
    (out_dir / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Finished {args.tag}:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
