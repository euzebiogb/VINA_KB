"""Run any Vina variant on Bank 1 and compare head-to-head against V0."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import time
from typing import Any

import numpy as np
from rdkit import Chem

from run_benchmark_v0 import (
    build_pdbqt_to_native_map,
    compute_inplace_symmetry_rmsd,
    get_symmetry_automorphisms,
    run_cmd,
    split_pdbqt_models,
    summarize_group,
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

    manifest_rows = list(csv.DictReader((bank_dir / "bank1_manifest.csv").open(encoding="utf-8")))
    results: list[dict[str, Any]] = []

    for idx, row in enumerate(manifest_rows, start=1):
        pdb_id = row["pdb_id"]
        cdir = bank_dir / "complexes" / pdb_id
        rec_pdbqt = cdir / "receptor.pdbqt"
        lig_pdbqt = cdir / "ligand_native.pdbqt"
        lig_sdf = cdir / "ligand_native.sdf"
        box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))

        native_mol = Chem.SDMolSupplier(str(lig_sdf), sanitize=True, removeHs=False)[0]
        native_heavy = Chem.RemoveHs(native_mol)
        ref_xyz = native_heavy.GetConformer().GetPositions()
        automorphisms = get_symmetry_automorphisms(native_heavy)
        lig_pdbqt_text = lig_pdbqt.read_text(encoding="utf-8")
        pdbqt_to_native, _ = build_pdbqt_to_native_map(native_heavy, lig_pdbqt_text)

        pose_dir = out_dir / "poses" / pdb_id
        pose_dir.mkdir(parents=True, exist_ok=True)
        docked_out = pose_dir / f"docked_{args.tag}.pdbqt"
        docked_log = pose_dir / f"redock_{args.tag}.log"
        local_out = pose_dir / f"local_{args.tag}.pdbqt"
        local_log = pose_dir / f"local_{args.tag}.log"

        base_vina_args = [
            args.vina_bin,
            "--receptor", str(rec_pdbqt),
            "--ligand", str(lig_pdbqt),
            "--center_x", str(box["center_x"]),
            "--center_y", str(box["center_y"]),
            "--center_z", str(box["center_z"]),
            "--size_x", str(box["size_x"]),
            "--size_y", str(box["size_y"]),
            "--size_z", str(box["size_z"]),
            "--seed", str(args.seed),
        ] + extra

        if docked_out.exists() and docked_out.stat().st_size > 200 and local_out.exists() and local_out.stat().st_size > 200:
            redock_ms = 0.0
            local_ms = 0.0
        else:
            rc, redock_ms, stdout_rd, stderr_rd = run_cmd(
                base_vina_args + [
                    "--exhaustiveness", str(args.exhaustiveness),
                    "--num_modes", str(args.num_modes),
                    "--cpu", str(args.cpu),
                    "--out", str(docked_out),
                    "--log", str(docked_log),
                ]
            )
            if rc != 0:
                raise RuntimeError(f"Vina redock ({args.tag}) failed for {pdb_id}: {stderr_rd}\n{stdout_rd}")

            rc_loc, local_ms, stdout_loc, stderr_loc = run_cmd(
                base_vina_args + [
                    "--local_only",
                    "--cpu", "1",
                    "--out", str(local_out),
                    "--log", str(local_log),
                ]
            )
            if rc_loc != 0:
                raise RuntimeError(f"Vina local_only ({args.tag}) failed for {pdb_id}: {stderr_loc}\n{stdout_loc}")

        docked_models = split_pdbqt_models(docked_out)
        mode_rmsds: list[float] = []
        mode_scores: list[float] = []
        for sc, blk in docked_models:
            mode_rmsds.append(compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, pdbqt_to_native, blk))
            if sc is not None:
                mode_scores.append(sc)

        local_models = split_pdbqt_models(local_out)
        local_score = local_models[0][0] if local_models and local_models[0][0] is not None else float("nan")
        local_drift = compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, pdbqt_to_native, local_models[0][1])

        rec = {
            "pdb_id": pdb_id,
            "comp_id": row["comp_id"],
            "stratum": row["stratum"],
            "rot_bonds": int(row["rot_bonds"]),
            "heavy_atoms": int(row["heavy_atoms"]),
            "halogens": int(row["halogens"]),
            "pocket_bfactor_mean": float(row["pocket_bfactor_mean"]),
            "top1_score": round(mode_scores[0], 3) if mode_scores else float("nan"),
            "rmsd_top1": round(mode_rmsds[0], 3),
            "rmsd_best_top3": round(min(mode_rmsds[:3]), 3),
            "rmsd_best_top9": round(min(mode_rmsds), 3),
            "success_top1_2A": int(mode_rmsds[0] <= 2.0),
            "success_top3_2A": int(min(mode_rmsds[:3]) <= 2.0),
            "local_only_score": round(local_score, 3),
            "local_drift_rmsd": round(local_drift, 3),
            "redock_time_ms": round(redock_ms, 1),
            "local_time_ms": round(local_ms, 1),
        }
        results.append(rec)
        print(
            f"[{args.tag} {idx:02d}/{len(manifest_rows)}] {pdb_id} ({row['stratum']:8s}) | "
            f"Top1={rec['rmsd_top1']:.2f} A | Best3={rec['rmsd_best_top3']:.2f} A | "
            f"Drift={rec['local_drift_rmsd']:.2f} A | {rec['redock_time_ms']:.0f} ms",
            flush=True,
        )

    csv_path = out_dir / f"{args.tag}_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    summary = {
        "tag": args.tag,
        "extra_args": args.extra_args,
        "overall": summarize_group(results),
        "by_stratum": {
            s: summarize_group([r for r in results if r["stratum"] == s])
            for s in ("rigid", "medium", "flexible")
        },
    }
    (out_dir / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Finished {args.tag}:", json.dumps(summary["overall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
