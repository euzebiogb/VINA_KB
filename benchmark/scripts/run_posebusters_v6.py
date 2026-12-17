"""Parallel checkpointed PoseBusters benchmark runner & evaluator (V0, V4_S1, V4b, V6a, V6b)."""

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
    from benchmark.scripts.stats_and_pb_eval import (
        bootstrap_ci,
        check_posebusters_validity,
        mcnemar_exact,
        wilcoxon_p,
    )
else:
    from prep_pdbqt_banks import convert_pair, inject_bfactors_pair
    from run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
        split_pdbqt_models,
    )
    from stats_and_pb_eval import (
        bootstrap_ci,
        check_posebusters_validity,
        mcnemar_exact,
        wilcoxon_p,
    )

VDW_MAP = {
    6: 1.9, 7: 1.8, 8: 1.7, 16: 2.0, 15: 2.1, 9: 1.5, 17: 1.8, 35: 2.0, 53: 2.2,
    12: 1.2, 20: 1.3, 25: 1.2, 26: 1.2, 27: 1.2, 28: 1.2, 29: 1.2, 30: 1.2,
}


def parse_rec_heavy(rec_pdb: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz, vdw = [], []
    elem_rad = {
        "C": 1.9, "N": 1.8, "O": 1.7, "S": 2.0, "P": 2.1, "F": 1.5, "CL": 1.8, "BR": 2.0, "I": 2.2,
        "ZN": 1.2, "MN": 1.2, "MG": 1.2, "FE": 1.2, "CA": 1.3, "CO": 1.2, "NI": 1.2, "CU": 1.2,
    }
    metal_res = {"ZN", "MN", "MG", "FE", "CA", "CO", "NI", "CU"}
    for ln in rec_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        rt = ln[:6].strip()
        resn = ln[17:20].strip().upper() if len(ln) >= 20 else ""
        if rt == "ATOM" or (rt == "HETATM" and resn in metal_res):
            el = ln[76:78].strip().upper() if len(ln) >= 78 else ""
            if not el:
                an = ln[12:16].strip().upper()
                el = resn if resn in metal_res else an[:1]
            if el in {"H", "D"}:
                continue
            xyz.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            vdw.append(elem_rad.get(el, 1.9))
    return np.array(xyz, dtype=float), np.array(vdw, dtype=float)


def parse_pdbqt_heavy_coords(block_lines: list[str], p2n: list[int], n_heavy: int) -> np.ndarray:
    coords = np.zeros((n_heavy, 3), dtype=float)
    p_idx = 0
    for ln in block_lines:
        if ln.startswith(("ATOM", "HETATM")):
            atype = ln[77:79].strip()
            if atype not in {"HD", "H"}:
                coords[p2n[p_idx]] = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
                p_idx += 1
    return coords


def prep_one(obabel: str, pb_dir: Path, row: dict[str, str]) -> dict[str, Any]:
    cid = row["complex_id"]
    cdir = pb_dir / "complexes" / cid
    rec_pdb = cdir / "receptor.pdb"
    rec_pdbqt = cdir / "receptor.pdbqt"
    lig_sdf = cdir / "ligand_native.sdf"
    lig_pdbqt = cdir / "ligand_native.pdbqt"
    if not rec_pdbqt.exists() or rec_pdbqt.stat().st_size < 200:
        convert_pair(obabel, rec_pdb, rec_pdbqt, True)
        inject_bfactors_pair(rec_pdb, rec_pdbqt)
    if not lig_pdbqt.exists() or lig_pdbqt.stat().st_size < 100:
        convert_pair(obabel, lig_sdf, lig_pdbqt, False)
    nat = Chem.RemoveHs(Chem.SDMolSupplier(str(lig_sdf), sanitize=True, removeHs=False)[0])
    ref_xyz = nat.GetConformer().GetPositions()
    autos = get_symmetry_automorphisms(nat)
    p2n, _ = build_pdbqt_to_native_map(nat, lig_pdbqt.read_text(encoding="utf-8"))
    self_rmsd = compute_inplace_symmetry_rmsd(ref_xyz, autos, p2n, lig_pdbqt.read_text(encoding="utf-8"))
    return {"complex_id": cid, "self_rmsd": self_rmsd, "ok": self_rmsd < 0.05}


def run_one_method_case(
    tag: str,
    vina_bin: str,
    extra_args: list[str],
    exhaustiveness: int,
    cpu: int,
    pb_dir: Path,
    out_dir: Path,
    row: dict[str, str],
) -> dict[str, Any]:
    cid = row["complex_id"]
    cdir = pb_dir / "complexes" / cid
    rec_pdbqt = cdir / "receptor.pdbqt"
    rec_pdb = cdir / "receptor.pdb"
    lig_pdbqt = cdir / "ligand_native.pdbqt"
    lig_sdf = cdir / "ligand_native.sdf"
    box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))

    pose_dir = out_dir / "poses" / cid
    pose_dir.mkdir(parents=True, exist_ok=True)
    docked_out = pose_dir / f"docked_{tag}.pdbqt"
    docked_log = pose_dir / f"docked_{tag}.log"
    time_json = pose_dir / f"time_{tag}.json"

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
            "--exhaustiveness", str(exhaustiveness),
            "--num_modes", "9",
            "--cpu", str(cpu),
            "--seed", "42",
            "--out", str(docked_out),
            "--log", str(docked_log),
        ] + extra_args
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not docked_out.exists() or docked_out.stat().st_size < 100:
            raise RuntimeError(f"PB {tag} failed on {cid}: {proc.stderr}\n{proc.stdout}")
        time_json.write_text(json.dumps({"ms": round(dt_ms, 1)}), encoding="utf-8")

    nat = Chem.RemoveHs(Chem.SDMolSupplier(str(lig_sdf), sanitize=True, removeHs=False)[0])
    ref_xyz = nat.GetConformer().GetPositions()
    autos = get_symmetry_automorphisms(nat)
    p2n, _ = build_pdbqt_to_native_map(nat, lig_pdbqt.read_text(encoding="utf-8"))
    models = split_pdbqt_models(docked_out)
    rmsds = [compute_inplace_symmetry_rmsd(ref_xyz, autos, p2n, blk) for _, blk in models]
    scores = [sc for sc, _ in models if sc is not None]

    # PoseBusters physical validity check on Top-1 pose
    rec_xyz, rec_vdw = parse_rec_heavy(rec_pdb)
    lig_vdw = np.array([VDW_MAP.get(a.GetAtomicNum(), 1.9) for a in nat.GetAtoms()], dtype=float)
    top1_coords = parse_pdbqt_heavy_coords(models[0][1].splitlines(), p2n, nat.GetNumAtoms()) if models else ref_xyz
    pb_res = check_posebusters_validity(nat, top1_coords, rec_xyz, rec_vdw, lig_vdw)

    r1 = float(rmsds[0]) if rmsds else 99.0
    r3 = float(min(rmsds[:3])) if rmsds else 99.0
    return {
        "complex_id": cid,
        "pdb_id": row["pdb_id"],
        "stratum": row["stratum"],
        "uniprot_novel_vs_train": str(row.get("uniprot_novel_vs_train", "")).lower() == "true",
        "top1_score": round(scores[0], 3) if scores else 0.0,
        "rmsd_top1": round(r1, 3),
        "rmsd_best_top3": round(r3, 3),
        "success_top1_2A": int(r1 <= 2.0),
        "success_top3_2A": int(r3 <= 2.0),
        "pb_valid": int(pb_res["pb_valid"]),
        "pb_valid_2A": int(pb_res["pb_valid"] and r1 <= 2.0),
        "time_ms": round(dt_ms, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pb-dir", required=True)
    parser.add_argument("--vina-bin", required=True)
    parser.add_argument("--obabel-bin", default="obabel")
    parser.add_argument("--weights-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--run-v6b", action="store_true")
    args = parser.parse_args()

    pb_dir = Path(args.pb_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((pb_dir / "posebusters_manifest.csv").open(encoding="utf-8")))

    print(f"Preparing PDBQTs for PoseBusters N={len(rows)}...")
    prep_ok = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(prep_one, args.obabel_bin, pb_dir, r) for r in rows]
        for f in as_completed(futs):
            res = f.result()
            if res["ok"]:
                prep_ok.append(res["complex_id"])
    ok_set = set(prep_ok)
    rows = [r for r in rows if r["complex_id"] in ok_set]
    rows.sort(key=lambda r: r["complex_id"])
    print(f"Verified self_rmsd < 0.05 A on N={len(rows)} complexes.")

    w = args.weights_file
    v4_base = f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --hf_weights {w}"
    v4b_flags = f"{v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 16"
    v6a_flags = f"--gpu_grid {v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 24 --hf_refine_torsions 4"
    v6b_flags = f"{v6a_flags} --lse_ensemble --lse_beta 2.5 --soft_cap 25.0 --lrt_relax"

    configs = [
        ("v0_pb", "", 8),
        ("v4_s1_pb", v4_base, 4),
        ("v4b_pb", v4b_flags, 8),
        ("v6a_pb", v6a_flags, 8),
    ]
    if args.run_v6b:
        configs.append(("v6b_pb", v6b_flags, 8))

    all_results: dict[str, list[dict[str, Any]]] = {}
    for tag, flag_str, exh in configs:
        print(f"=== Running {tag} (N={len(rows)}, exh={exh}, workers={args.workers}xcpu={args.cpu}) ===", flush=True)
        extra = shlex.split(flag_str) if flag_str else []
        res_list: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(run_one_method_case, tag, args.vina_bin, extra, exh, args.cpu, pb_dir, out_dir, r)
                for r in rows
            ]
            for idx, fut in enumerate(as_completed(futs), 1):
                res_list.append(fut.result())
                if idx % 25 == 0 or idx == len(rows):
                    cur_top1 = 100.0 * sum(x["success_top1_2A"] for x in res_list) / len(res_list)
                    cur_pbv = 100.0 * sum(x["pb_valid_2A"] for x in res_list) / len(res_list)
                    print(f"[{tag} {idx:03d}/{len(rows)}] Top1<=2A={cur_top1:.1f}% | PB-Valid&<=2A={cur_pbv:.1f}%", flush=True)
        res_list.sort(key=lambda x: x["complex_id"])
        all_results[tag] = res_list
        with (out_dir / f"{tag}_results.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(res_list[0].keys()))
            writer.writeheader()
            writer.writerows(res_list)

    # Summarize stats + comparisons vs v0_pb & v4b_pb
    summary: dict[str, Any] = {"n": len(rows), "methods": {}, "comparisons": {}}
    for tag, res in all_results.items():
        top1_v = [x["success_top1_2A"] for x in res]
        pb2_v = [x["pb_valid_2A"] for x in res]
        rmsd_v = [x["rmsd_top1"] for x in res]
        novel = [x for x in res if x["uniprot_novel_vs_train"]]
        t1_m, t1_lo, t1_hi = bootstrap_ci([100.0 * v for v in top1_v])
        pb_m, pb_lo, pb_hi = bootstrap_ci([100.0 * v for v in pb2_v])
        rm_m, rm_lo, rm_hi = bootstrap_ci(rmsd_v, stat_fn=np.median)
        summary["methods"][tag] = {
            "n": len(res),
            "top1_2A_pct": round(t1_m, 2),
            "top1_ci95": [round(t1_lo, 2), round(t1_hi, 2)],
            "top3_2A_pct": round(100.0 * sum(x["success_top3_2A"] for x in res) / len(res), 2),
            "pb_valid_pct": round(100.0 * sum(x["pb_valid"] for x in res) / len(res), 2),
            "pb_valid_2A_pct": round(pb_m, 2),
            "pb_valid_2A_ci95": [round(pb_lo, 2), round(pb_hi, 2)],
            "rmsd_median": round(rm_m, 3),
            "rmsd_median_ci95": [round(rm_lo, 3), round(rm_hi, 3)],
            "time_median_ms": round(statistics.median(x["time_ms"] for x in res), 1),
            "novel_uniprot_n": len(novel),
            "novel_top1_2A_pct": round(100.0 * sum(x["success_top1_2A"] for x in novel) / max(1, len(novel)), 2),
            "novel_pb_valid_2A_pct": round(100.0 * sum(x["pb_valid_2A"] for x in novel) / max(1, len(novel)), 2),
        }

    v0 = all_results["v0_pb"]
    v4b = all_results["v4b_pb"]
    for tag, res in all_results.items():
        if tag == "v0_pb":
            continue
        summary["comparisons"][f"{tag}_vs_v0_pb"] = {
            "mcnemar_top1": mcnemar_exact([x["success_top1_2A"] for x in v0], [x["success_top1_2A"] for x in res]),
            "mcnemar_pb_valid_2A": mcnemar_exact([x["pb_valid_2A"] for x in v0], [x["pb_valid_2A"] for x in res]),
            "wilcoxon_rmsd_p": wilcoxon_p([x["rmsd_top1"] for x in v0], [x["rmsd_top1"] for x in res]),
        }
        if tag != "v4b_pb":
            summary["comparisons"][f"{tag}_vs_v4b_pb"] = {
                "mcnemar_top1": mcnemar_exact([x["success_top1_2A"] for x in v4b], [x["success_top1_2A"] for x in res]),
                "wilcoxon_rmsd_p": wilcoxon_p([x["rmsd_top1"] for x in v4b], [x["rmsd_top1"] for x in res]),
            }

    (out_dir / "posebusters_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Emit Markdown report
    lines = [
        f"# PoseBusters Public Benchmark (N = {len(rows)}, Disjoint from Train-Pre2020)\n",
        "| Method | Top-1 <= 2.0A (95% CI) | Top-3 <= 2.0A | PB-Valid & <= 2.0A (95% CI) | Med RMSD (95% CI) | Novel-UniProt Top-1 | Med Time (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag, _, _ in configs:
        m = summary["methods"][tag]
        lines.append(
            f"| `{tag}` | {m['top1_2A_pct']:.1f}% [{m['top1_ci95'][0]:.1f}, {m['top1_ci95'][1]:.1f}] | "
            f"{m['top3_2A_pct']:.1f}% | {m['pb_valid_2A_pct']:.1f}% [{m['pb_valid_2A_ci95'][0]:.1f}, {m['pb_valid_2A_ci95'][1]:.1f}] | "
            f"{m['rmsd_median']:.3f} [{m['rmsd_median_ci95'][0]:.3f}, {m['rmsd_median_ci95'][1]:.3f}] | "
            f"{m['novel_top1_2A_pct']:.1f}% (n={m['novel_uniprot_n']}) | {m['time_median_ms']:.0f} |"
        )
    lines.append("\n## Paired Statistical Tests\n")
    lines.append("| Comparison | Improved / Regressed (Top-1) | McNemar Top-1 p | McNemar PB&<=2A p | Wilcoxon RMSD p |")
    lines.append("|---|---|---|---|---|")
    for cname, cv in summary["comparisons"].items():
        mc1 = cv["mcnemar_top1"]
        mc2 = cv.get("mcnemar_pb_valid_2A", {})
        p2 = f"{mc2['p_value']:.4g}" if mc2 else "-"
        lines.append(f"| `{cname}` | +{mc1['improved']} / -{mc1['regressed']} | {mc1['p_value']:.4g} | {p2} | {cv['wilcoxon_rmsd_p']:.4g} |")
    (out_dir / "posebusters_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
