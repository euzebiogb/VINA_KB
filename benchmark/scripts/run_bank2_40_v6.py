"""Parallel checkpointed Bank 2 (N=40) Apo/Holo Cross-Docking runner + McNemar/Wilcoxon/Bootstrap summary."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
from rdkit import Chem

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
if (ROOT_DIR.parent.parent / "benchmark" / "scripts").exists():
    sys.path.insert(0, str(ROOT_DIR.parent.parent))
    from benchmark.scripts.prep_pdbqt_banks import convert_pair, inject_bfactors_pair
    from benchmark.scripts.run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
        split_pdbqt_models,
    )
    from benchmark.scripts.stats_and_pb_eval import bootstrap_ci, mcnemar_exact, wilcoxon_p
else:
    from prep_pdbqt_banks import convert_pair, inject_bfactors_pair
    from run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
        split_pdbqt_models,
    )
    from stats_and_pb_eval import bootstrap_ci, mcnemar_exact, wilcoxon_p


def prep_one(obabel: str, b2_dir: Path, row: dict[str, str]) -> str:
    pdir = b2_dir / "pairs" / row["pair_id"]
    for src, dst, is_rec in [
        ("holo_receptor.pdb", "holo_receptor.pdbqt", True),
        ("alt_receptor_aligned.pdb", "alt_receptor_aligned.pdbqt", True),
        ("ligand_native.sdf", "ligand_native.pdbqt", False),
    ]:
        sp, dp = pdir / src, pdir / dst
        if not dp.exists() or dp.stat().st_size < 100:
            convert_pair(obabel, sp, dp, is_rec)
            if is_rec:
                inject_bfactors_pair(sp, dp)
    return row["pair_id"]


def run_one(tag: str, holo_ctrl: bool, vina_bin: str, extra: list[str], cpu: int, b2_dir: Path, out_dir: Path, row: dict[str, str]) -> dict[str, Any]:
    pid = row["pair_id"]
    pdir = b2_dir / "pairs" / pid
    rec = pdir / ("holo_receptor.pdbqt" if holo_ctrl else "alt_receptor_aligned.pdbqt")
    lig = pdir / "ligand_native.pdbqt"
    sdf = pdir / "ligand_native.sdf"
    box = json.loads((pdir / "box.json").read_text(encoding="utf-8"))

    pose_dir = out_dir / "poses" / pid
    pose_dir.mkdir(parents=True, exist_ok=True)
    out_p = pose_dir / f"docked_{tag}.pdbqt"
    log_p = pose_dir / f"docked_{tag}.log"
    t_json = pose_dir / f"time_{tag}.json"

    if out_p.exists() and out_p.stat().st_size > 200 and t_json.exists():
        dt_ms = float(json.loads(t_json.read_text(encoding="utf-8")).get("ms", 0.0))
    else:
        cmd = [
            vina_bin, "--receptor", str(rec), "--ligand", str(lig),
            "--center_x", str(box["center_x"]), "--center_y", str(box["center_y"]), "--center_z", str(box["center_z"]),
            "--size_x", str(box["size_x"]), "--size_y", str(box["size_y"]), "--size_z", str(box["size_z"]),
            "--exhaustiveness", "8", "--num_modes", "9", "--cpu", str(cpu), "--seed", "42",
            "--out", str(out_p), "--log", str(log_p),
        ] + extra
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not out_p.exists():
            raise RuntimeError(f"Bank2-40 {tag} failed on {pid}: {proc.stderr}\n{proc.stdout}")
        t_json.write_text(json.dumps({"ms": round(dt_ms, 1)}), encoding="utf-8")

    nat = Chem.RemoveHs(Chem.SDMolSupplier(str(sdf), sanitize=True, removeHs=False)[0])
    ref_xyz = nat.GetConformer().GetPositions()
    autos = get_symmetry_automorphisms(nat)
    p2n, _ = build_pdbqt_to_native_map(nat, lig.read_text(encoding="utf-8"))
    models = split_pdbqt_models(out_p)
    rmsds = [compute_inplace_symmetry_rmsd(ref_xyz, autos, p2n, blk) for _, blk in models]
    r1 = float(rmsds[0]) if rmsds else 99.0
    r3 = float(min(rmsds[:3])) if rmsds else 99.0
    r9 = float(min(rmsds)) if rmsds else 99.0
    return {
        "pair_id": pid,
        "native_alt_min_dist": float(row["native_alt_min_dist"]),
        "pocket_heavy_rmsd": float(row["pocket_heavy_rmsd"]),
        "rmsd_top1": round(r1, 3),
        "rmsd_best_top3": round(r3, 3),
        "rmsd_best_top9": round(r9, 3),
        "success_top1_2A": int(r1 <= 2.0),
        "success_top3_2A": int(r3 <= 2.0),
        "success_top9_2A": int(r9 <= 2.0),
        "time_ms": round(dt_ms, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank2-dir", required=True)
    parser.add_argument("--vina-bin", required=True)
    parser.add_argument("--obabel-bin", default="obabel")
    parser.add_argument("--weights-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--v6-cross-flags", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()

    b2 = Path(args.bank2_dir).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((b2 / "bank2_manifest.csv").open(encoding="utf-8")))

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda r: prep_one(args.obabel_bin, b2, r), rows))

    w = args.weights_file
    v4b_flags = f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --hf_refine --hf_weights {w} --hf_refine_top 5 --hf_refine_evals 16"
    configs = [
        ("v0_holo", True, ""),
        ("v0_cross", False, ""),
        ("v4b_cross", False, v4b_flags),
        ("v6_cross", False, args.v6_cross_flags),
    ]

    all_res: dict[str, list[dict[str, Any]]] = {}
    for tag, hctrl, fstr in configs:
        extra = shlex.split(fstr) if fstr else []
        res = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, tag, hctrl, args.vina_bin, extra, args.cpu, b2, out, r) for r in rows]
            for fut in as_completed(futs):
                res.append(fut.result())
        res.sort(key=lambda x: x["pair_id"])
        all_res[tag] = res
        with (out / f"{tag}_results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(res[0].keys()))
            writer.writeheader()
            writer.writerows(res)

    summary: dict[str, Any] = {"n": len(rows), "methods": {}, "comparisons": {}}
    for tag, _, _ in configs:
        res = all_res[tag]
        t1, t1_lo, t1_hi = bootstrap_ci([100.0 * x["success_top1_2A"] for x in res])
        t3, t3_lo, t3_hi = bootstrap_ci([100.0 * x["success_top3_2A"] for x in res])
        rm, rm_lo, rm_hi = bootstrap_ci([x["rmsd_top1"] for x in res], stat_fn=np.median)
        clash = [x for x in res if x["native_alt_min_dist"] < 2.0]
        summary["methods"][tag] = {
            "n": len(res),
            "top1_2A_pct": round(t1, 1),
            "top1_ci95": [round(t1_lo, 1), round(t1_hi, 1)],
            "top3_2A_pct": round(t3, 1),
            "top3_ci95": [round(t3_lo, 1), round(t3_hi, 1)],
            "top9_2A_pct": round(100.0 * sum(x["success_top9_2A"] for x in res) / len(res), 1),
            "rmsd_median": round(rm, 3),
            "rmsd_median_ci95": [round(rm_lo, 3), round(rm_hi, 3)],
            "clash_lt2A_n": len(clash),
            "clash_lt2A_top1_pct": round(100.0 * sum(x["success_top1_2A"] for x in clash) / max(1, len(clash)), 1),
            "clash_lt2A_top3_pct": round(100.0 * sum(x["success_top3_2A"] for x in clash) / max(1, len(clash)), 1),
            "time_median_ms": round(statistics.median(x["time_ms"] for x in res), 1),
        }

    v0c = all_res["v0_cross"]
    v4c = all_res["v4b_cross"]
    for tag in ("v4b_cross", "v6_cross"):
        res = all_res[tag]
        summary["comparisons"][f"{tag}_vs_v0_cross"] = {
            "mcnemar_top1": mcnemar_exact([x["success_top1_2A"] for x in v0c], [x["success_top1_2A"] for x in res]),
            "mcnemar_top3": mcnemar_exact([x["success_top3_2A"] for x in v0c], [x["success_top3_2A"] for x in res]),
            "wilcoxon_rmsd_p": wilcoxon_p([x["rmsd_top1"] for x in v0c], [x["rmsd_top1"] for x in res]),
        }
    summary["comparisons"]["v6_cross_vs_v4b_cross"] = {
        "mcnemar_top1": mcnemar_exact([x["success_top1_2A"] for x in v4c], [x["success_top1_2A"] for x in all_res["v6_cross"]]),
        "wilcoxon_rmsd_p": wilcoxon_p([x["rmsd_top1"] for x in v4c], [x["rmsd_top1"] for x in all_res["v6_cross"]]),
    }

    (out / "bank2_40_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        f"# Bank 2 Expanded Apo/Holo Cross-Docking (N = {len(rows)})\n",
        "| Method | Top-1 <= 2A (95% CI) | Top-3 <= 2A (95% CI) | Top-9 <= 2A | Med RMSD | Clash <2A Top-1 / Top-3 | Med Time (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag, _, _ in configs:
        m = summary["methods"][tag]
        lines.append(
            f"| `{tag}` | {m['top1_2A_pct']:.1f}% [{m['top1_ci95'][0]:.1f}, {m['top1_ci95'][1]:.1f}] | "
            f"{m['top3_2A_pct']:.1f}% [{m['top3_ci95'][0]:.1f}, {m['top3_ci95'][1]:.1f}] | {m['top9_2A_pct']:.1f}% | "
            f"{m['rmsd_median']:.3f} | {m['clash_lt2A_top1_pct']:.1f}% / {m['clash_lt2A_top3_pct']:.1f}% (n={m['clash_lt2A_n']}) | {m['time_median_ms']:.0f} |"
        )
    lines.append("\n## Paired Statistical Tests\n")
    lines.append("| Comparison | Improved/Regressed (Top-1) | McNemar Top-1 p | McNemar Top-3 p | Wilcoxon RMSD p |")
    lines.append("|---|---|---|---|---|")
    for cname, cv in summary["comparisons"].items():
        mc1 = cv["mcnemar_top1"]
        mc3 = cv.get("mcnemar_top3", {})
        p3 = f"{mc3['p_value']:.4g}" if mc3 else "-"
        lines.append(f"| `{cname}` | +{mc1['improved']} / -{mc1['regressed']} | {mc1['p_value']:.4g} | {p3} | {cv['wilcoxon_rmsd_p']:.4g} |")
    (out / "bank2_40_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
