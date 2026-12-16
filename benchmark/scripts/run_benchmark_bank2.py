"""Run cross-docking benchmark on Bank 2 (Apo/Holo pairs) with any Vina variant."""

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


def summarize_bank2(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    top1 = [r["rmsd_top1"] for r in rows]
    top3 = [r["rmsd_best_top3"] for r in rows]
    top9 = [r["rmsd_best_top9"] for r in rows]
    times = [r["redock_time_ms"] for r in rows]
    n = len(rows)
    return {
        "n": n,
        "top1_2A_pct": round(100.0 * sum(1 for x in top1 if x <= 2.0) / n, 1),
        "top3_2A_pct": round(100.0 * sum(1 for x in top3 if x <= 2.0) / n, 1),
        "top9_2A_pct": round(100.0 * sum(1 for x in top9 if x <= 2.0) / n, 1),
        "top1_2_5A_pct": round(100.0 * sum(1 for x in top1 if x <= 2.5) / n, 1),
        "rmsd_top1_median": round(statistics.median(top1), 3),
        "rmsd_top1_mean": round(statistics.mean(top1), 3),
        "time_mean_ms": round(statistics.mean(times), 1),
        "time_median_ms": round(statistics.median(times), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--bank-dir", required=True)
    parser.add_argument("--vina-bin", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--holo-control", action="store_true")
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--num-modes", type=int, default=9)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bank_dir = Path(args.bank_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(args.extra_args) if args.extra_args else []

    manifest_rows = list(csv.DictReader((bank_dir / "bank2_manifest.csv").open(encoding="utf-8")))
    results: list[dict[str, Any]] = []

    for idx, row in enumerate(manifest_rows, start=1):
        pair_id = row["pair_id"]
        pdir = bank_dir / "pairs" / pair_id
        rec_pdbqt = pdir / ("holo_receptor.pdbqt" if args.holo_control else "alt_receptor_aligned.pdbqt")
        lig_pdbqt = pdir / "ligand_native.pdbqt"
        lig_sdf = pdir / "ligand_native.sdf"
        box = json.loads((pdir / "box.json").read_text(encoding="utf-8"))

        nat = Chem.RemoveHs(Chem.SDMolSupplier(str(lig_sdf), sanitize=True, removeHs=False)[0])
        ref_xyz = nat.GetConformer().GetPositions()
        automorphisms = get_symmetry_automorphisms(nat)
        p2n, _ = build_pdbqt_to_native_map(nat, lig_pdbqt.read_text(encoding="utf-8"))

        pose_dir = out_dir / "poses" / pair_id
        pose_dir.mkdir(parents=True, exist_ok=True)
        docked_out = pose_dir / f"docked_{args.tag}.pdbqt"
        docked_log = pose_dir / f"docked_{args.tag}.log"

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
            "--log", str(docked_log),
        ] + extra

        if docked_out.exists() and docked_out.stat().st_size > 200:
            dt_ms = 0.0
        else:
            rc, dt_ms, stdout_rd, stderr_rd = run_cmd(cmd)
            if rc != 0:
                raise RuntimeError(f"Bank 2 {args.tag} failed for {pair_id}: {stderr_rd}\n{stdout_rd}")

        models = split_pdbqt_models(docked_out)
        rmsds = [compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, p2n, blk) for _, blk in models]
        scores = [sc for sc, _ in models if sc is not None]

        rec = {
            "pair_id": pair_id,
            "pair_type": row["pair_type"],
            "stratum": row["stratum"],
            "rot_bonds": int(row["rot_bonds"]),
            "pocket_heavy_rmsd": float(row["pocket_heavy_rmsd"]),
            "native_alt_min_dist": float(row["native_alt_min_dist"]),
            "alt_pocket_bfactor_mean": float(row["alt_pocket_bfactor_mean"]),
            "top1_score": round(scores[0], 3) if scores else float("nan"),
            "rmsd_top1": round(rmsds[0], 3) if rmsds else 99.0,
            "rmsd_best_top3": round(min(rmsds[:3]), 3) if rmsds else 99.0,
            "rmsd_best_top9": round(min(rmsds), 3) if rmsds else 99.0,
            "success_top1_2A": int(bool(rmsds) and rmsds[0] <= 2.0),
            "success_top3_2A": int(bool(rmsds) and min(rmsds[:3]) <= 2.0),
            "success_top9_2A": int(bool(rmsds) and min(rmsds) <= 2.0),
            "redock_time_ms": round(dt_ms, 1),
        }
        results.append(rec)
        print(
            f"[{args.tag} {idx:02d}/{len(manifest_rows)}] {pair_id} ({row['pair_type']:4s} AltD={row['native_alt_min_dist']:>4s}) | "
            f"Top1={rec['rmsd_top1']:.2f} A | Best3={rec['rmsd_best_top3']:.2f} A | "
            f"Best9={rec['rmsd_best_top9']:.2f} A | {rec['redock_time_ms']:.0f} ms",
            flush=True,
        )

    with (out_dir / f"{args.tag}_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    summary = {
        "tag": args.tag,
        "extra_args": args.extra_args,
        "holo_control": args.holo_control,
        "overall": summarize_bank2(results),
        "by_clash": {
            "clashing_alt_lt_2_0A": summarize_bank2([r for r in results if r["native_alt_min_dist"] < 2.0]),
            "non_clashing_ge_2_0A": summarize_bank2([r for r in results if r["native_alt_min_dist"] >= 2.0]),
        },
        "by_deform": {
            "large_deform_ge_1_0A": summarize_bank2([r for r in results if r["pocket_heavy_rmsd"] >= 1.0]),
            "moderate_deform_lt_1_0A": summarize_bank2([r for r in results if r["pocket_heavy_rmsd"] < 1.0]),
        },
    }
    (out_dir / f"{args.tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Finished {args.tag}:", json.dumps(summary["overall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
