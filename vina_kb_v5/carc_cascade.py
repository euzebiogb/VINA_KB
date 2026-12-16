"""V5 Track 3A: Compute-Adaptive Risk Control (CARC) & Conformal Risk Control (CRC) Docking Cascade."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
from rdkit import Chem
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.run_benchmark_v0 import (
    build_pdbqt_to_native_map,
    compute_inplace_symmetry_rmsd,
    get_symmetry_automorphisms,
    parse_pdbqt_heavy_xyz,
    split_pdbqt_models,
)

HF_REMARK_RE = re.compile(
    r"REMARK VINA-KB HF:\s+e_hf=([-+]?\d+\.\d+)\s+e_sink=([-+]?\d+\.\d+)\s+"
    r"e_lrt=([-+]?\d+\.\d+)\s+e_pi=([-+]?\d+\.\d+)\s+e_hal=([-+]?\d+\.\d+)\s+"
    r"e_sb=([-+]?\d+\.\d+)\s+e_whb=([-+]?\d+\.\d+)"
)


def parse_hf_remarks(pdbqt_path: Path) -> list[dict[str, float]]:
    text = pdbqt_path.read_text(encoding="utf-8", errors="replace")
    blocks = text.split("MODEL ")[1:] if "MODEL " in text else [text]
    out: list[dict[str, float]] = []
    for blk in blocks:
        m = HF_REMARK_RE.search(blk)
        if m:
            out.append({
                "e_hf": float(m.group(1)),
                "e_sink": float(m.group(2)),
                "e_lrt": float(m.group(3)),
                "e_pi": float(m.group(4)),
                "e_hal": float(m.group(5)),
                "e_sb": float(m.group(6)),
                "e_whb": float(m.group(7)),
            })
        else:
            out.append({"e_hf": 0.0, "e_sink": 0.0, "e_lrt": 0.0, "e_pi": 0.0, "e_hal": 0.0, "e_sb": 0.0, "e_whb": 0.0})
    return out


def symmetry_rmsd_between_xyz(xyz_a: np.ndarray, xyz_b: np.ndarray, automorphisms: list[tuple[int, ...]]) -> float:
    best = float("inf")
    for aut in automorphisms:
        d = xyz_a - xyz_b[list(aut)]
        sq = float(np.sum(d * d))
        if sq < best:
            best = sq
    return math.sqrt(best / len(xyz_a))


def extract_dataset_records(
    manifest_path: Path,
    complex_root: Path,
    s1_poses_dir: Path,
    s1_tag: str,
    s2_poses_dir: Path,
    s2_tag: str,
    s1_csv_path: Path,
    s2_csv_path: Path,
    is_bank2: bool = False,
) -> list[dict[str, Any]]:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    s1_times = {r.get("pdb_id") or r.get("pair_id"): float(r["redock_time_ms"]) for r in csv.DictReader(s1_csv_path.open(encoding="utf-8"))}
    s2_times = {r.get("pdb_id") or r.get("pair_id"): float(r["redock_time_ms"]) for r in csv.DictReader(s2_csv_path.open(encoding="utf-8"))}

    records: list[dict[str, Any]] = []
    for row in rows:
        cid = row.get("pair_id") if is_bank2 else row["pdb_id"]
        cdir = (complex_root / cid) if is_bank2 else (complex_root / cid)
        s1_file = s1_poses_dir / cid / f"docked_{s1_tag}.pdbqt"
        s2_file = s2_poses_dir / cid / f"docked_{s2_tag}.pdbqt"
        if not s1_file.exists() or not s2_file.exists():
            continue

        nat = Chem.RemoveHs(Chem.SDMolSupplier(str(cdir / "ligand_native.sdf"), sanitize=True, removeHs=False)[0])
        ref_xyz = nat.GetConformer().GetPositions()
        automorphisms = get_symmetry_automorphisms(nat)
        p2n, _ = build_pdbqt_to_native_map(nat, (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8"))

        def eval_models(pf: Path):
            mods = split_pdbqt_models(pf)
            hfs = parse_hf_remarks(pf)
            rmsds, xyzs, es = [], [], []
            for (sc, blk), hf in zip(mods, hfs):
                raw = parse_pdbqt_heavy_xyz(blk)
                xyz = np.empty_like(ref_xyz)
                for pi, ni in enumerate(p2n):
                    xyz[ni] = raw[pi]
                rmsds.append(compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, p2n, blk))
                xyzs.append(xyz)
                es.append(sc if sc is not None else hf["e_hf"])
            return rmsds, xyzs, es, hfs

        r1, xyz1, e1, hf1 = eval_models(s1_file)
        r2, _, e2, _ = eval_models(s2_file)
        if not r1 or not r2:
            continue

        # Strictly observable Stage-1 features (NO ground truth!)
        top1_xyz = xyz1[0]
        de12 = 3.5
        n_near = 1
        top5 = min(5, len(xyz1))
        for k in range(1, len(xyz1)):
            rk = symmetry_rmsd_between_xyz(top1_xyz, xyz1[k], automorphisms)
            if rk > 2.0 and de12 == 3.5:
                de12 = e1[k] - e1[0]
            if k < top5 and rk <= 2.0:
                n_near += 1
        consensus_5 = n_near / float(top5)
        e_spread = (e1[top5 - 1] - e1[0]) if top5 > 1 else 0.0
        rot_bonds = float(row["rot_bonds"])
        feat = np.array([
            de12,
            consensus_5,
            e_spread,
            e1[0],
            hf1[0]["e_sink"],
            hf1[0]["e_lrt"],
            rot_bonds,
            float(len(e1)),
        ], dtype=np.float64)

        records.append({
            "id": cid,
            "rot_bonds": int(row["rot_bonds"]),
            "feat": feat,
            "rmsd_s1": float(r1[0]),
            "rmsd_s2": float(r2[0]),
            "rmsds_s2_all": r2,
            "energies_s2_all": e2,
            "time_s1_ms": s1_times.get(cid, 3000.0),
            "time_s2_ms": s2_times.get(cid, 10000.0),
        })
    return records


def hb_pvalue(k_err: int, n: int, alpha: float) -> float:
    """Exact binomial tail p-value for binary {0,1} losses (and Hoeffding upper bound reference)."""
    return float(binom.cdf(k_err, n, alpha))


def eval_cascade(recs: list[dict[str, Any]], scores: np.ndarray, tau: float) -> dict[str, float]:
    n = len(recs)
    exit_mask = scores >= tau
    losses = [
        1.0 if (exit_mask[i] and recs[i]["rmsd_s1"] > 2.0 and recs[i]["rmsd_s2"] <= 2.0) else 0.0
        for i in range(n)
    ]
    top1_hits = [
        1.0 if ((recs[i]["rmsd_s1"] if exit_mask[i] else recs[i]["rmsd_s2"]) <= 2.0) else 0.0
        for i in range(n)
    ]
    times = [
        recs[i]["time_s1_ms"] if exit_mask[i] else (recs[i]["time_s1_ms"] + recs[i]["time_s2_ms"])
        for i in range(n)
    ]
    s2_times = [recs[i]["time_s2_ms"] for i in range(n)]
    return {
        "early_exit_pct": round(100.0 * float(np.mean(exit_mask)), 1),
        "cascade_risk": round(float(np.mean(losses)), 4),
        "n_excess_misses": int(sum(losses)),
        "top1_2A_pct": round(100.0 * float(np.mean(top1_hits)), 1),
        "s2_top1_2A_pct": round(100.0 * sum(1 for r in recs if r["rmsd_s2"] <= 2.0) / n, 1),
        "mean_ms": round(float(np.mean(times)), 1),
        "s2_mean_ms": round(float(np.mean(s2_times)), 1),
        "speedup_vs_s2": round(float(np.mean(s2_times)) / max(1.0, float(np.mean(times))), 2),
    }


def eval_pose_set(recs: list[dict[str, Any]], lam: float) -> dict[str, float]:
    misses, sizes, hits = [], [], []
    for r in recs:
        es = r["energies_s2_all"]
        rs = r["rmsds_s2_all"]
        e0 = es[0]
        sel = [j for j, e in enumerate(es) if (e - e0) <= lam + 1e-9]
        if not sel:
            sel = [0]
        best_sel = min(rs[j] for j in sel)
        best_all = min(rs)
        misses.append(1.0 if (best_sel > 2.0 and best_all <= 2.0) else 0.0)
        hits.append(1.0 if best_sel <= 2.0 else 0.0)
        sizes.append(len(sel))
    return {
        "lambda": round(lam, 2),
        "cond_miss_risk": round(float(np.mean(misses)), 4),
        "set_top_recovery_pct": round(100.0 * float(np.mean(hits)), 1),
        "mean_set_size": round(float(np.mean(sizes)), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--train-complexes", required=True)
    parser.add_argument("--train-s1-poses", required=True)
    parser.add_argument("--train-s1-csv", required=True)
    parser.add_argument("--cal-manifest", required=True)
    parser.add_argument("--cal-complexes", required=True)
    parser.add_argument("--cal-s1-poses", required=True)
    parser.add_argument("--cal-s1-csv", required=True)
    parser.add_argument("--cal-s2-poses", required=True)
    parser.add_argument("--cal-s2-csv", required=True)
    parser.add_argument("--b1-manifest", required=True)
    parser.add_argument("--b1-complexes", required=True)
    parser.add_argument("--b1-s1-poses", required=True)
    parser.add_argument("--b1-s1-csv", required=True)
    parser.add_argument("--b1-s2-poses", required=True)
    parser.add_argument("--b1-s2-csv", required=True)
    parser.add_argument("--b2-manifest", required=True)
    parser.add_argument("--b2-pairs", required=True)
    parser.add_argument("--b2-s1-poses", required=True)
    parser.add_argument("--b2-s1-csv", required=True)
    parser.add_argument("--b2-s2-poses", required=True)
    parser.add_argument("--b2-s2-csv", required=True)
    parser.add_argument("--train-s1-tag", default="S1_pre2020")
    parser.add_argument("--cal-s1-tag", default="S1_bank4")
    parser.add_argument("--cal-s2-tag", default="S2_bank4")
    parser.add_argument("--b1-s1-tag", default="V4_fast_s1")
    parser.add_argument("--b1-s2-tag", default="V4b_cpp")
    parser.add_argument("--b2-s1-tag", default="V4_fast_s1_cross")
    parser.add_argument("--b2-s2-tag", default="V4b_cross")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    # 1. Fit Stage-1 confidence predictor strictly on Train-Pre2020
    tr_recs = extract_dataset_records(
        Path(args.train_manifest), Path(args.train_complexes),
        Path(args.train_s1_poses), args.train_s1_tag,
        Path(args.train_s1_poses), args.train_s1_tag,  # placeholder s2 for train S1 fit
        Path(args.train_s1_csv), Path(args.train_s1_csv), is_bank2=False,
    )
    X_tr = np.vstack([r["feat"] for r in tr_recs])
    y_tr = np.array([1 if r["rmsd_s1"] <= 2.0 else 0 for r in tr_recs], dtype=int)
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=0.5, max_iter=1000).fit(scaler.transform(X_tr), y_tr)

    cal_recs = extract_dataset_records(
        Path(args.cal_manifest), Path(args.cal_complexes),
        Path(args.cal_s1_poses), args.cal_s1_tag,
        Path(args.cal_s2_poses), args.cal_s2_tag,
        Path(args.cal_s1_csv), Path(args.cal_s2_csv), is_bank2=False,
    )
    b1_recs = extract_dataset_records(
        Path(args.b1_manifest), Path(args.b1_complexes),
        Path(args.b1_s1_poses), args.b1_s1_tag,
        Path(args.b1_s2_poses), args.b1_s2_tag,
        Path(args.b1_s1_csv), Path(args.b1_s2_csv), is_bank2=False,
    )
    b2_recs = extract_dataset_records(
        Path(args.b2_manifest), Path(args.b2_pairs),
        Path(args.b2_s1_poses), args.b2_s1_tag,
        Path(args.b2_s2_poses), args.b2_s2_tag,
        Path(args.b2_s1_csv), Path(args.b2_s2_csv), is_bank2=True,
    )

    s_cal = clf.predict_proba(scaler.transform(np.vstack([r["feat"] for r in cal_recs])))[:, 1]
    s_b1 = clf.predict_proba(scaler.transform(np.vstack([r["feat"] for r in b1_recs])))[:, 1]
    s_b2 = clf.predict_proba(scaler.transform(np.vstack([r["feat"] for r in b2_recs])))[:, 1]

    # Calibration threshold chain from strict (1+ = 1.01) down to 0.00
    taus = [1.01] + [round(1.0 - 0.05 * k, 2) for k in range(1, 21)]
    n_cal = len(cal_recs)
    delta = 0.10

    cascade_summary = {}
    for alpha in (0.05, 0.10, 0.15, 0.20):
        # CARC fixed-sequence testing (exact Binomial finite-sample test, FWER <= delta=0.10)
        tau_carc = 1.01
        for tau in taus[1:]:
            ev = eval_cascade(cal_recs, s_cal, tau)
            pval = hb_pvalue(ev["n_excess_misses"], n_cal, alpha)
            if pval <= delta:
                tau_carc = tau
            else:
                break
        carc_certified = (tau_carc <= 1.0)

        # Angelopoulos Conformal Risk Control: (n/(n+1)) * R_hat + 1/(n+1) <= alpha
        tau_crc = 1.01
        for tau in taus[1:]:
            ev = eval_cascade(cal_recs, s_cal, tau)
            crc_ub = (n_cal * ev["cascade_risk"] + 1.0) / (n_cal + 1.0)
            if crc_ub <= alpha:
                tau_crc = tau

        # Naive empirical baseline (uncorrected R_hat <= alpha)
        tau_naive = 1.01
        for tau in taus[1:]:
            ev = eval_cascade(cal_recs, s_cal, tau)
            if ev["cascade_risk"] <= alpha:
                tau_naive = tau

        cascade_summary[f"alpha_{alpha:.2f}"] = {
            "carc": {
                "certified": carc_certified,
                "tau": "NO_CERTIFIED_POLICY" if not carc_certified else tau_carc,
                "cal_bank4": eval_cascade(cal_recs, s_cal, tau_carc),
                "bank1": eval_cascade(b1_recs, s_b1, tau_carc),
                "bank2": eval_cascade(b2_recs, s_b2, tau_carc),
            },
            "crc": {
                "tau": "FALLBACK_S2" if tau_crc > 1.0 else tau_crc,
                "cal_bank4": eval_cascade(cal_recs, s_cal, tau_crc),
                "bank1": eval_cascade(b1_recs, s_b1, tau_crc),
                "bank2": eval_cascade(b2_recs, s_b2, tau_crc),
            },
            "naive_uncalibrated": {
                "tau": tau_naive,
                "cal_bank4": eval_cascade(cal_recs, s_cal, tau_naive),
                "bank1": eval_cascade(b1_recs, s_b1, tau_naive),
                "bank2": eval_cascade(b2_recs, s_b2, tau_naive),
            },
        }

    # Pose-Set Conformal Risk Control (C_lambda = {modes m: E_m - E_1 <= lambda})
    pose_set_summary = {}
    lambdas = [round(3.0 - 0.1 * k, 2) for k in range(31)]  # 3.0 -> 0.0 (smallest valid)
    for alpha in (0.05, 0.10, 0.15):
        best_lam = 3.0
        for lam in reversed(lambdas):  # 0.0 -> 3.0
            ev = eval_pose_set(cal_recs, lam)
            crc_ub = (n_cal * ev["cond_miss_risk"] + 1.0) / (n_cal + 1.0)
            if crc_ub <= alpha:
                best_lam = lam
                break
        pose_set_summary[f"alpha_{alpha:.2f}"] = {
            "lambda_hat_kcal": best_lam,
            "cal_bank4": eval_pose_set(cal_recs, best_lam),
            "bank1": eval_pose_set(b1_recs, best_lam),
            "bank2": eval_pose_set(b2_recs, best_lam),
        }

    out = {
        "n_train": len(tr_recs),
        "n_cal_bank4": len(cal_recs),
        "n_bank1": len(b1_recs),
        "n_bank2": len(b2_recs),
        "stage1_train_top1_pct": round(100.0 * float(np.mean(y_tr)), 1),
        "cascade": cascade_summary,
        "pose_set_crc": pose_set_summary,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("CARC + CRC Summary:", json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
