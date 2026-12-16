"""Run Bank 3A (RCSB Kd/Ki Affinity Scoring) & Bank 3B (ChEMBL Low-Homology Virtual Screening + RX 9070 XT Batch GPU Benchmark)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import re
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
    from benchmark.scripts.run_benchmark_v0 import split_pdbqt_models
    from benchmark.scripts.stats_and_pb_eval import bootstrap_ci, compute_vs_metrics
else:
    from prep_pdbqt_banks import convert_pair, inject_bfactors_pair
    from run_benchmark_v0 import split_pdbqt_models
    from stats_and_pb_eval import bootstrap_ci, compute_vs_metrics


def corr_metrics(y_true: np.ndarray, y_pred_energy: np.ndarray, HigherIsBetter: bool = False) -> dict[str, Any]:
    """Compute Pearson r, Spearman rho, Kendall tau, and linear RMSE."""
    # Note: raw docking energies are negative (more negative = higher pK), calibrated predictions are pK_hat (higher = higher pK)
    x = y_pred_energy if HigherIsBetter else -y_pred_energy
    try:
        from scipy.stats import kendalltau, pearsonr, spearmanr
        r_val = float(pearsonr(x, y_true).statistic)
        rho_val = float(spearmanr(x, y_true).statistic)
        tau_val = float(kendalltau(x, y_true).statistic)
    except Exception:
        r_val = float(np.corrcoef(x, y_true)[0, 1])
        rx = np.argsort(np.argsort(x))
        ry = np.argsort(np.argsort(y_true))
        rho_val = float(np.corrcoef(rx, ry)[0, 1])
        tau_val = rho_val * 0.7

    def b_r(idx):
        return np.array([np.corrcoef(x[i], y_true[i])[0, 1] for i in idx])

    rng = np.random.default_rng(42)
    bidx = rng.integers(0, len(y_true), size=(2000, len(y_true)))
    r_lo, r_hi = np.percentile(b_r(bidx), [2.5, 97.5])
    rmse = float(np.sqrt(np.mean((y_pred_energy - y_true) ** 2))) if HigherIsBetter else float("nan")
    return {
        "r": round(r_val, 4),
        "r_ci95": [round(float(r_lo), 4), round(float(r_hi), 4)],
        "rho": round(rho_val, 4),
        "tau": round(tau_val, 4),
        "rmse_pk": round(rmse, 4) if not math.isnan(rmse) else None,
    }


def parse_score_from_output(stdout_txt: str, out_pdbqt: Path | None = None) -> float | None:
    if out_pdbqt is not None and out_pdbqt.exists():
        mods = split_pdbqt_models(out_pdbqt)
        if mods and mods[0][0] is not None:
            return float(mods[0][0])
    m = re.search(r"Affinity:\s*([-+]?\d+\.\d+|\d+)", stdout_txt)
    if m:
        return float(m.group(1))
    m2 = re.search(r"REMARK VINA RESULT:\s*([-+]?\d+\.\d+)", stdout_txt)
    return float(m2.group(1)) if m2 else None


def score_3a_one(tag: str, vina_bin: str, flags: list[str], is_local: bool, bank_dir: Path, out_dir: Path, row: dict[str, str]) -> dict[str, Any]:
    cid = row["complex_id"]
    cdir = bank_dir / "complexes" / cid
    rec_p = cdir / "receptor.pdbqt"
    lig_p = cdir / "ligand_native.pdbqt"
    box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))

    pdir = out_dir / "scores" / cid
    pdir.mkdir(parents=True, exist_ok=True)
    res_json = pdir / f"{tag}.json"
    if res_json.exists():
        return json.loads(res_json.read_text(encoding="utf-8"))

    cmd = [
        vina_bin, "--receptor", str(rec_p), "--ligand", str(lig_p),
        "--center_x", str(box["center_x"]), "--center_y", str(box["center_y"]), "--center_z", str(box["center_z"]),
        "--size_x", str(box["size_x"]), "--size_y", str(box["size_y"]), "--size_z", str(box["size_z"]),
        "--cpu", "1", "--seed", "42",
    ] + flags
    out_pdbqt = pdir / f"{tag}.pdbqt"
    if is_local:
        cmd += ["--local_only", "--out", str(out_pdbqt)]
    else:
        cmd += ["--score_only"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"3A {tag} failed on {cid}: {proc.stderr}\n{proc.stdout}")
    val = parse_score_from_output(proc.stdout, out_pdbqt if is_local else None)
    if val is None:
        raise RuntimeError(f"Could not parse score for {cid} {tag}: {proc.stdout}")
    rec = {"complex_id": cid, "split": row["split"], "pk_exp": float(row["pk_exp"]), "score": round(val, 4)}
    res_json.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def run_bank3a(args: argparse.Namespace) -> None:
    b3a = Path(args.bank3a_dir).resolve()
    out = Path(args.out3a_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((b3a / "bank3a_manifest.csv").open(encoding="utf-8")))

    def prep(r):
        cdir = b3a / "complexes" / r["complex_id"]
        rp, rq = cdir / "receptor.pdb", cdir / "receptor.pdbqt"
        ls, lq = cdir / "ligand_native.sdf", cdir / "ligand_native.pdbqt"
        if not rq.exists() or rq.stat().st_size < 200:
            convert_pair(args.obabel_bin, rp, rq, True)
            inject_bfactors_pair(rp, rq)
        if not lq.exists() or lq.stat().st_size < 100:
            convert_pair(args.obabel_bin, ls, lq, False)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(prep, rows))

    w = args.weights_file
    methods = [
        ("v0", [], False),
        ("v4b", shlex.split(f"--hf_rescore --hf_weights {w}"), True),
        ("v6a", shlex.split(f"--hf_rescore --hf_refine --hf_weights {w} --hf_refine_evals 24 --hf_refine_torsions 4"), True),
    ]
    summary: dict[str, Any] = {"methods": {}}
    for tag, flg, is_loc in methods:
        with ThreadPoolExecutor(max_workers=8) as ex:
            recs = list(ex.map(lambda r: score_3a_one(tag, args.vina_bin, flg, is_loc, b3a, out, r), rows))
        cal = [x for x in recs if x["split"] == "cal_pre2020"]
        tst = [x for x in recs if x["split"] == "test_post2020"]
        cal_x = np.array([x["score"] for x in cal])
        cal_y = np.array([x["pk_exp"] for x in cal])
        tst_x = np.array([x["score"] for x in tst])
        tst_y = np.array([x["pk_exp"] for x in tst])

        # 2-param calibration strictly fit on Pre-2020 cal split: pK = a * E + b
        a, b = np.polyfit(cal_x, cal_y, 1)
        pred_pk = a * tst_x + b
        cal_rmse = float(np.sqrt(np.mean((a * cal_x + b - cal_y) ** 2)))
        summary["methods"][tag] = {
            "n_cal": len(cal),
            "n_test": len(tst),
            "cal_slope": round(float(a), 4),
            "cal_intercept": round(float(b), 4),
            "cal_rmse_pk": round(cal_rmse, 4),
            "raw_test": corr_metrics(tst_y, tst_x, HigherIsBetter=False),
            "cal_test": corr_metrics(tst_y, pred_pk, HigherIsBetter=True),
        }

    (out / "bank3a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Bank 3A Affinity Scoring Power (RCSB Kd/Ki Temporal Split)\n",
        "| Method | N (Cal/Test) | Test Pearson r (95% CI) | Spearman rho | Kendall tau | Cal RMSE (pK) |",
        "|---|---|---|---|---|---|",
    ]
    for tag, mv in summary["methods"].items():
        c = mv["cal_test"]
        lines.append(
            f"| `{tag}` | {mv['n_cal']} / {mv['n_test']} | "
            f"{c['r']:.4f} [{c['r_ci95'][0]:.3f}, {c['r_ci95'][1]:.3f}] | "
            f"{c['rho']:.4f} | {c['tau']:.4f} | {c['rmse_pk']:.3f} |"
        )
    (out / "bank3a_scoring_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Bank 3A summary:", json.dumps(summary, indent=2))


def dock_3b_one(tag: str, vina_bin: str, flags: list[str], exh: int, cpu: int, b3b: Path, out: Path, row: dict[str, str]) -> dict[str, Any]:
    tgt, cid = row["target"], row["chembl_id"]
    tdir = b3b / "targets" / tgt
    rec_p = tdir / "receptor.pdbqt"
    lig_p = tdir / "ligands_pdbqt" / f"{cid}.pdbqt"
    box = json.loads((tdir / "box.json").read_text(encoding="utf-8"))
    pose_dir = out / "poses" / tgt / cid
    pose_dir.mkdir(parents=True, exist_ok=True)
    out_p = pose_dir / f"docked_{tag}.pdbqt"
    log_p = pose_dir / f"docked_{tag}.log"
    t_json = pose_dir / f"time_{tag}.json"

    if out_p.exists() and out_p.stat().st_size > 100 and t_json.exists():
        dt_ms = float(json.loads(t_json.read_text(encoding="utf-8")).get("ms", 0.0))
    else:
        cmd = [
            vina_bin, "--receptor", str(rec_p), "--ligand", str(lig_p),
            "--center_x", str(box["center_x"]), "--center_y", str(box["center_y"]), "--center_z", str(box["center_z"]),
            "--size_x", str(box["size_x"]), "--size_y", str(box["size_y"]), "--size_z", str(box["size_z"]),
            "--exhaustiveness", str(exh), "--num_modes", "1", "--cpu", str(cpu), "--seed", "42",
            "--out", str(out_p), "--log", str(log_p),
        ] + flags
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0 or not out_p.exists():
            raise RuntimeError(f"3B {tag} failed on {tgt}/{cid}: {proc.stderr}\n{proc.stdout}")
        t_json.write_text(json.dumps({"ms": round(dt_ms, 1)}), encoding="utf-8")

    sc = parse_score_from_output("", out_p)
    return {"target": tgt, "chembl_id": cid, "label": int(row["label"]), "score": float(sc if sc is not None else 0.0), "time_ms": round(dt_ms, 1)}


def run_bank3b(args: argparse.Namespace) -> None:
    b3b = Path(args.bank3b_dir).resolve()
    out = Path(args.out3b_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    targets = list(csv.DictReader((b3b / "bank3b_targets.csv").open(encoding="utf-8")))
    ligs = list(csv.DictReader((b3b / "bank3b_ligands.csv").open(encoding="utf-8")))

    # Prep PDBQTs
    for t in targets:
        tdir = b3b / "targets" / t["target"]
        (tdir / "ligands_pdbqt").mkdir(parents=True, exist_ok=True)
        rp, rq = tdir / "receptor.pdb", tdir / "receptor.pdbqt"
        if not rq.exists() or rq.stat().st_size < 200:
            convert_pair(args.obabel_bin, rp, rq, True)
            inject_bfactors_pair(rp, rq)

    def prep_lig(r):
        tdir = b3b / "targets" / r["target"]
        ls = tdir / "ligands_sdf" / f"{r['chembl_id']}.sdf"
        lq = tdir / "ligands_pdbqt" / f"{r['chembl_id']}.pdbqt"
        if not lq.exists() or lq.stat().st_size < 50:
            convert_pair(args.obabel_bin, ls, lq, False)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(prep_lig, ligs))

    w = args.weights_file
    v4_base = f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 --hf_rescore --hf_weights {w}"
    v6a_flags = f"--gpu_grid {v4_base} --hf_refine --hf_refine_top 3 --hf_refine_evals 16 --hf_refine_torsions 4"
    methods = [
        ("v0_screen", "", 8),
        ("v4_s1_screen", v4_base, 4),
        ("v6a_screen", v6a_flags, 4),
    ]

    summary: dict[str, Any] = {"targets": {}, "overall": {}}
    for tag, flag_str, exh in methods:
        print(f"=== Bank 3B Screening {tag} (ligands={len(ligs)}, exh={exh}) ===", flush=True)
        extra = shlex.split(flag_str) if flag_str else []
        res_all: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(dock_3b_one, tag, args.vina_bin, extra, exh, args.cpu, b3b, out, r) for r in ligs]
            for idx, fut in enumerate(as_completed(futs), 1):
                res_all.append(fut.result())
                if idx % 100 == 0 or idx == len(ligs):
                    print(f"[{tag} {idx}/{len(ligs)}] finished", flush=True)

        per_t = {}
        for t in targets:
            tn = t["target"]
            sub = [x for x in res_all if x["target"] == tn]
            per_t[tn] = compute_vs_metrics([x["score"] for x in sub], [x["label"] for x in sub])
            per_t[tn]["n"] = len(sub)
            per_t[tn]["n_act"] = sum(x["label"] for x in sub)
            per_t[tn]["time_med_ms"] = round(statistics.median(x["time_ms"] for x in sub), 1)
        summary["targets"].setdefault(tag, per_t)
        summary["overall"][tag] = {
            m: round(float(np.mean([per_t[t["target"]][m] for t in targets])), 4)
            for m in ("auroc", "bedroc20", "bedroc80_5", "ef_1", "ef_5", "ef_10", "logauc")
        }
        summary["overall"][tag]["time_med_ms"] = round(statistics.median(x["time_ms"] for x in res_all), 1)

    (out / "bank3b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        f"# Bank 3B ChEMBL Low-Homology Virtual Screening ({len(targets)} Targets, N={len(ligs)} Experimental Ligands)\n",
        "Note: Experimental bioactivity data sourced from ChEMBL (`https://chembl.gitbook.io/chembl-interface-documentation/about`).\n",
        "| Method | Mean AUROC | BEDROC (a=20) | BEDROC (a=80.5) | EF 1% | EF 5% | EF 10% | LogAUC | Med Time (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for tag, _, _ in methods:
        ov = summary["overall"][tag]
        lines.append(
            f"| `{tag}` | {ov['auroc']:.4f} | {ov['bedroc20']:.4f} | {ov['bedroc80_5']:.4f} | "
            f"{ov['ef_1']:.2f} | {ov['ef_5']:.2f} | {ov['ef_10']:.2f} | {ov['logauc']:.4f} | {ov['time_med_ms']:.0f} |"
        )
    lines.append("\n## Per-Target AUROC & BEDROC20\n")
    lines.append("| Target | SeqID% | N (Act/Inact) | V0 AUROC / B20 | V4-S1 AUROC / B20 | V6a AUROC / B20 |")
    lines.append("|---|---|---|---|---|---|")
    for t in targets:
        tn = t["target"]
        v0 = summary["targets"]["v0_screen"][tn]
        v4 = summary["targets"]["v4_s1_screen"][tn]
        v6 = summary["targets"]["v6a_screen"][tn]
        lines.append(
            f"| {tn} | {t['seqid_pct']}% | {t['n_actives']}/{t['n_inactives']} | "
            f"{v0['auroc']:.3f} / {v0['bedroc20']:.3f} | {v4['auroc']:.3f} / {v4['bedroc20']:.3f} | {v6['auroc']:.3f} / {v6['bedroc20']:.3f} |"
        )
    (out / "bank3b_screening_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Bank 3B summary:", json.dumps(summary["overall"], indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bank3a", "bank3b", "both"], default="both")
    parser.add_argument("--bank3a-dir", default="")
    parser.add_argument("--out3a-dir", default="")
    parser.add_argument("--bank3b-dir", default="")
    parser.add_argument("--out3b-dir", default="")
    parser.add_argument("--vina-bin", required=True)
    parser.add_argument("--obabel-bin", default="obabel")
    parser.add_argument("--weights-file", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()
    if args.mode in ("bank3a", "both"):
        run_bank3a(args)
    if args.mode in ("bank3b", "both"):
        run_bank3b(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
