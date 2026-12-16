"""Evaluate V2a (Rescore), V2b (March & Willcox MF-RBF Refine), and component ablations on Bank 1."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np
from rdkit import Chem

ROOT_DIR = Path(r"G:\Meu Drive\DOCKING_scoring")
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.run_benchmark_v0 import (
    build_pdbqt_to_native_map,
    get_symmetry_automorphisms,
    parse_pdbqt_heavy_xyz,
    split_pdbqt_models,
)
from vina_kb_v2.hf_scoring import (
    FEATURE_NAMES,
    build_ligand_topology,
    build_receptor_context,
    eval_vina_intermolecular,
    eval_vina_intermolecular_with_lig_grad,
    evaluate_hf_features,
    score_hf,
)
from vina_kb_v2.multifidelity_rbf import refine_pose_mf_rbf


def xyz_symmetry_rmsd(pred_xyz: np.ndarray, ref_xyz: np.ndarray, automorphisms: list[tuple[int, ...]]) -> float:
    n_atoms = len(ref_xyz)
    best_sq = float("inf")
    for aut in automorphisms:
        diff = pred_xyz - ref_xyz[list(aut)]
        sq = float(np.sum(diff * diff))
        if sq < best_sq:
            best_sq = sq
    return float(np.sqrt(best_sq / n_atoms))


def summarize(rows: list[dict[str, Any]], drift_key: str | None = None) -> dict[str, Any]:
    n = len(rows)
    t1 = [r["rmsd_top1"] for r in rows]
    t3 = [r["rmsd_best_top3"] for r in rows]
    t9 = [r["rmsd_best_top9"] for r in rows]
    tm = [r["added_time_ms"] for r in rows]
    out = {
        "n": n,
        "top1_success_2A_pct": round(100.0 * sum(1 for x in t1 if x <= 2.0) / n, 1),
        "top3_success_2A_pct": round(100.0 * sum(1 for x in t3 if x <= 2.0) / n, 1),
        "top9_success_2A_pct": round(100.0 * sum(1 for x in t9 if x <= 2.0) / n, 1),
        "rmsd_top1_median": round(statistics.median(t1), 3),
        "rmsd_top1_mean": round(statistics.mean(t1), 3),
        "added_time_mean_ms": round(statistics.mean(tm), 1),
    }
    if drift_key:
        dr = [r[drift_key] for r in rows]
        out["drift_median"] = round(statistics.median(dr), 3)
        out["drift_mean"] = round(statistics.mean(dr), 3)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank-dir", default=str(ROOT_DIR / "benchmark" / "bank1_redocking"))
    parser.add_argument("--v0-dir", default=str(ROOT_DIR / "benchmark" / "results" / "v0_vanilla_vina_1_1_2"))
    parser.add_argument("--pose-tag", default="v0")
    parser.add_argument("--weights", default=str(ROOT_DIR / "vina_kb_v2" / "v2_weights.json"))
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "benchmark" / "results" / "v2_multifidelity"))
    args = parser.parse_args()

    bank_dir = Path(args.bank_dir).resolve()
    v0_dir = Path(args.v0_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    w_data = json.loads(Path(args.weights).read_text(encoding="utf-8"))
    weights: dict[str, float] = w_data["weights"]
    print("Loaded V2 pre-2020 weights:", weights)

    manifest = list(csv.DictReader((bank_dir / "bank1_manifest.csv").open(encoding="utf-8")))
    res_csv = v0_dir / f"{args.pose_tag}_results.csv"
    v0_rows_map = {r["pdb_id"]: r for r in csv.DictReader(res_csv.open(encoding="utf-8"))}

    # Ablation definitions (subset of weights kept active)
    ablation_masks = {
        "v0_baseline": [],
        "v2_plus_hbonds": ["e_hb_dir", "e_weak_hb"],
        "v2_plus_pi_halogen": ["e_pi_stack", "e_cation_pi", "e_halogen"],
        "v2_plus_elec_desolv": ["e_salt_bridge", "e_buried_polar"],
        "v2_plus_sinkhorn": ["e_sinkhorn"],
        "v2_plus_lrt": ["e_lrt_if"],
        "v2a_full_rescore": list(FEATURE_NAMES),
    }
    ablation_hits = {k: 0 for k in ablation_masks}

    v2a_rows: list[dict[str, Any]] = []
    v2b_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(manifest, start=1):
        pid = row["pdb_id"]
        cdir = bank_dir / "complexes" / pid
        box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))
        t_prep0 = time.perf_counter()
        rec_ctx = build_receptor_context(cdir / "receptor.pdb", box)
        lig_topo = build_ligand_topology(cdir / "ligand_native.sdf")
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        nat_mol = Chem.RemoveHs(Chem.SDMolSupplier(str(cdir / "ligand_native.sdf"), removeHs=False)[0])
        ref_xyz = nat_mol.GetConformer().GetPositions()
        automorphisms = get_symmetry_automorphisms(nat_mol)
        lig_pdbqt_text = (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8")
        pdbqt_to_native, _ = build_pdbqt_to_native_map(nat_mol, lig_pdbqt_text)

        models = split_pdbqt_models(v0_dir / "poses" / pid / f"docked_{args.pose_tag}.pdbqt")
        pose_xyz_list = []
        pose_vina_scores = []
        pose_rmsds_v0 = []
        for sc, blk in models:
            raw = parse_pdbqt_heavy_xyz(blk)
            px = np.empty_like(ref_xyz)
            for p_i, n_i in enumerate(pdbqt_to_native):
                px[n_i] = raw[p_i]
            pose_xyz_list.append(px)
            pose_vina_scores.append(sc if sc is not None else 0.0)
            pose_rmsds_v0.append(xyz_symmetry_rmsd(px, ref_xyz, automorphisms))

        # --- V2a: Rescore all V0 modes ---
        t_rescore0 = time.perf_counter()
        pose_feats = []
        pose_base_vec = []
        for px, v_sc in zip(pose_xyz_list, pose_vina_scores):
            e_vec0, _ = eval_vina_intermolecular(rec_ctx, lig_topo.xs, px)
            feats = evaluate_hf_features(rec_ctx, lig_topo, px, vina_anchor=v_sc, vina_base_vec=e_vec0)
            pose_feats.append(feats)
            pose_base_vec.append(e_vec0)
        rescore_ms = prep_ms + (time.perf_counter() - t_rescore0) * 1000.0

        # Evaluate each component ablation
        for ab_name, active_keys in ablation_masks.items():
            sub_w = {k: (weights[k] if k in active_keys else 0.0) for k in FEATURE_NAMES}
            sc_list = [score_hf(f, sub_w) for f in pose_feats]
            best_i = int(np.argmin(sc_list))
            ablation_hits[ab_name] += int(pose_rmsds_v0[best_i] <= 2.0)

        v2a_scores = [score_hf(f, weights) for f in pose_feats]
        order_2a = np.argsort(v2a_scores)
        rmsds_2a = [pose_rmsds_v0[i] for i in order_2a]
        v2a_rows.append({
            "pdb_id": pid,
            "stratum": row["stratum"],
            "rot_bonds": int(row["rot_bonds"]),
            "rmsd_top1": round(rmsds_2a[0], 3),
            "rmsd_best_top3": round(min(rmsds_2a[:3]), 3),
            "rmsd_best_top9": round(min(rmsds_2a), 3),
            "v2a_top1_score": round(v2a_scores[order_2a[0]], 3),
            "added_time_ms": round(rescore_ms, 1),
        })

        # --- V2b: March & Willcox Multifidelity RBF Refinement on Top-5 V0 modes + Native Drift ---
        t_mf0 = time.perf_counter()
        top_k = min(5, len(pose_xyz_list))
        mf_scores = []
        mf_rmsds = []
        for m_i in range(top_k):
            px0 = pose_xyz_list[m_i]
            v_anc = pose_vina_scores[m_i]
            v_vec0 = pose_base_vec[m_i]
            opt = refine_pose_mf_rbf(
                px0,
                lambda x, va=v_anc, vv=v_vec0: va + (eval_vina_intermolecular(rec_ctx, lig_topo.xs, x)[0] - vv),
                lambda x, va=v_anc, vv=v_vec0: score_hf(
                    evaluate_hf_features(rec_ctx, lig_topo, x, vina_anchor=va, vina_base_vec=vv),
                    weights,
                ),
                eval_lf_with_grad=lambda x: eval_vina_intermolecular_with_lig_grad(rec_ctx, lig_topo.xs, x),
                max_hf_evals=14,
                delta_init=0.45,
            )
            mf_scores.append(opt["hf_opt"])
            mf_rmsds.append(xyz_symmetry_rmsd(opt["xyz_opt"], ref_xyz, automorphisms))

        # Keep remaining modes (6..9) unrefined at rescore value so Top-9 is comparable
        for m_i in range(top_k, len(pose_xyz_list)):
            mf_scores.append(v2a_scores[m_i])
            mf_rmsds.append(pose_rmsds_v0[m_i])
        mf_ms = prep_ms + (time.perf_counter() - t_mf0) * 1000.0

        # Native-pose MF-RBF drift
        nat_opt = refine_pose_mf_rbf(
            ref_xyz,
            lambda x: eval_vina_intermolecular(rec_ctx, lig_topo.xs, x)[0],
            lambda x: score_hf(evaluate_hf_features(rec_ctx, lig_topo, x), weights),
            eval_lf_with_grad=lambda x: eval_vina_intermolecular_with_lig_grad(rec_ctx, lig_topo.xs, x),
            max_hf_evals=14,
            delta_init=0.35,
        )
        v2_drift = xyz_symmetry_rmsd(nat_opt["xyz_opt"], ref_xyz, automorphisms)

        order_2b = np.argsort(mf_scores)
        rmsds_2b = [mf_rmsds[i] for i in order_2b]
        v2b_rows.append({
            "pdb_id": pid,
            "stratum": row["stratum"],
            "rot_bonds": int(row["rot_bonds"]),
            "rmsd_top1": round(rmsds_2b[0], 3),
            "rmsd_best_top3": round(min(rmsds_2b[:3]), 3),
            "rmsd_best_top9": round(min(rmsds_2b), 3),
            "v2b_top1_score": round(mf_scores[order_2b[0]], 3),
            "v2_drift_rmsd": round(v2_drift, 3),
            "added_time_ms": round(mf_ms, 1),
        })

        v0_r = float(v0_rows_map[pid]["rmsd_top1"])
        print(
            f"[{idx:02d}/30] {pid} ({row['stratum']:8s}) | V0={v0_r:.2f} A -> "
            f"V2a={rmsds_2a[0]:.2f} A ({rescore_ms:.0f} ms) | V2b={rmsds_2b[0]:.2f} A (drift={v2_drift:.2f} A, {mf_ms:.0f} ms)",
            flush=True,
        )

    for fn, rlist in [("v2a_results.csv", v2a_rows), ("v2b_results.csv", v2b_rows)]:
        with (out_dir / fn).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
            w.writeheader()
            w.writerows(rlist)

    v0_sum = json.loads((v0_dir / f"{args.pose_tag}_summary.json").read_text(encoding="utf-8"))
    summary = {
        "v0_overall": v0_sum["overall"],
        "v2a_overall": summarize(v2a_rows),
        "v2b_overall": summarize(v2b_rows, drift_key="v2_drift_rmsd"),
        "v2a_by_stratum": {s: summarize([r for r in v2a_rows if r["stratum"] == s]) for s in ("rigid", "medium", "flexible")},
        "v2b_by_stratum": {s: summarize([r for r in v2b_rows if r["stratum"] == s], drift_key="v2_drift_rmsd") for s in ("rigid", "medium", "flexible")},
        "component_ablation_top1_pct": {k: round(100.0 * v / len(manifest), 1) for k, v in ablation_hits.items()},
    }
    (out_dir / "v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    v0_ov = v0_sum["overall"]
    v2a_ov = summary["v2a_overall"]
    v2b_ov = summary["v2b_overall"]
    lines = [
        "# Comparison: V0 vs. V2a (Cross-Domain Rescore) vs. V2b (March & Willcox MF-RBF Refine)\n\n",
        "## Overall Summary (Bank 1 — 30 complexes)\n\n",
        "| Variant | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Median Top-1 RMSD | Median Native Drift | Total Time (ms/lig) |\n",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        f"| `v0_vanilla` | **{v0_ov['top1_success_2A_pct']}%** | {v0_ov['top3_success_2A_pct']}% | {v0_ov['top9_success_2A_pct']}% | {v0_ov['rmsd_top1_median']} A | {v0_ov['local_drift_median']} A | {v0_ov['redock_time_mean_ms']} |\n",
        f"| `v2a_rescore` | **{v2a_ov['top1_success_2A_pct']}%** | {v2a_ov['top3_success_2A_pct']}% | {v2a_ov['top9_success_2A_pct']}% | {v2a_ov['rmsd_top1_median']} A | — | {round(v0_ov['redock_time_mean_ms'] + v2a_ov['added_time_mean_ms'], 1)} (+{v2a_ov['added_time_mean_ms']}) |\n",
        f"| `v2b_mf_rbf` | **{v2b_ov['top1_success_2A_pct']}%** | {v2b_ov['top3_success_2A_pct']}% | {v2b_ov['top9_success_2A_pct']}% | {v2b_ov['rmsd_top1_median']} A | {v2b_ov['drift_median']} A | {round(v0_ov['redock_time_mean_ms'] + v2b_ov['added_time_mean_ms'], 1)} (+{v2b_ov['added_time_mean_ms']}) |\n\n",
        "## By Stratum (`Top-1 <= 2.0 A` / Median RMSD)\n\n",
        "| Variant | Rigid | Medium | Flexible |\n| --- | --- | --- | --- |\n",
        f"| `v0_vanilla` | {v0_sum['by_stratum']['rigid']['top1_success_2A_pct']}% ({v0_sum['by_stratum']['rigid']['rmsd_top1_median']} A) | {v0_sum['by_stratum']['medium']['top1_success_2A_pct']}% ({v0_sum['by_stratum']['medium']['rmsd_top1_median']} A) | {v0_sum['by_stratum']['flexible']['top1_success_2A_pct']}% ({v0_sum['by_stratum']['flexible']['rmsd_top1_median']} A) |\n",
        f"| `v2a_rescore` | {summary['v2a_by_stratum']['rigid']['top1_success_2A_pct']}% ({summary['v2a_by_stratum']['rigid']['rmsd_top1_median']} A) | {summary['v2a_by_stratum']['medium']['top1_success_2A_pct']}% ({summary['v2a_by_stratum']['medium']['rmsd_top1_median']} A) | {summary['v2a_by_stratum']['flexible']['top1_success_2A_pct']}% ({summary['v2a_by_stratum']['flexible']['rmsd_top1_median']} A) |\n",
        f"| `v2b_mf_rbf` | {summary['v2b_by_stratum']['rigid']['top1_success_2A_pct']}% ({summary['v2b_by_stratum']['rigid']['rmsd_top1_median']} A) | {summary['v2b_by_stratum']['medium']['top1_success_2A_pct']}% ({summary['v2b_by_stratum']['medium']['rmsd_top1_median']} A) | {summary['v2b_by_stratum']['flexible']['top1_success_2A_pct']}% ({summary['v2b_by_stratum']['flexible']['rmsd_top1_median']} A) |\n\n",
        "## Component Ablation (`V2a` Top-1 <= 2.0 A)\n\n",
        "| Component | Top-1 <= 2A |\n| --- | ---: |\n",
    ]
    for k, pct in summary["component_ablation_top1_pct"].items():
        lines.append(f"| `{k}` | {pct}% |\n")

    lines.append("\n## Per-Complex Trajectory (`V0` -> `V2a` -> `V2b`)\n\n")
    lines.append("| PDB | Stratum | V0 Top-1 | V2a Top-1 | V2b Top-1 | V0 Drift | V2b Drift |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n")
    for r2a, r2b in zip(v2a_rows, v2b_rows):
        pid = r2a["pdb_id"]
        r0 = v0_rows_map[pid]
        lines.append(
            f"| `{pid}` | `{r2a['stratum']}` | {r0['rmsd_top1']} A | {r2a['rmsd_top1']} A | {r2b['rmsd_top1']} A | "
            f"{r0['local_drift_rmsd']} A | {r2b['v2_drift_rmsd']} A |\n"
        )

    (out_dir / "v0_vs_v2_comparison.md").write_text("".join(lines), encoding="utf-8")
    print("Saved V2 comparison report:", out_dir / "v0_vs_v2_comparison.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
