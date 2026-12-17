"""V8b: Native C++ Orthogonal Engine (Vinardo + --soft_repulsion) triggered selectively on V7-Online 'Intractable Cases'."""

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

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem

from post_opt_softcore import compute_rmsd_coords, optimize_pose_softcore_mmff


def run_vina_cached(
    vina_bin: str,
    rec_pdbqt: Path,
    lig_pdbqt: Path,
    box: dict[str, Any],
    extra_flags: list[str],
    cpu: int,
    out_pdbqt: Path,
    time_json: Path,
    log_path: Path,
) -> float:
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 200 and time_json.exists():
        try:
            return float(json.loads(time_json.read_text(encoding="utf-8"))["time_ms"])
        except Exception:
            pass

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
        "--exhaustiveness", "8",
        "--num_modes", "20",
        "--cpu", str(cpu),
        "--seed", "42",
        "--out", str(out_pdbqt),
    ] + extra_flags

    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    log_path.write_text(p.stdout + ("\n[STDERR]\n" + p.stderr if p.stderr else ""), encoding="utf-8")
    if p.returncode != 0 or not out_pdbqt.exists() or out_pdbqt.stat().st_size <= 200:
        raise RuntimeError(f"Vina Vinardo failed ({p.returncode}) for {out_pdbqt}: {p.stderr[-400:]}")
    time_json.write_text(json.dumps({"time_ms": round(dt_ms, 1)}), encoding="utf-8")
    return dt_ms


def load_v7_solv_scores(bundle: dict[str, Any], feat_csv: Path) -> dict[str, float]:
    df = pd.read_csv(feat_csv)
    spec = bundle["top1_2A"]["V7-Online"]
    fcols = spec["feature_cols"]
    X = df[fcols].to_numpy(dtype=float)
    P_mat = np.column_stack([spec["models"][s].predict_proba(X)[:, 1] for s in bundle["solvers"]])
    p_dir = spec["models"]["solv_direct"].predict_proba(X)[:, 1]
    p_solv = 0.5 * p_dir + 0.5 * np.max(P_mat, axis=1)
    return {str(cid): float(ps) for cid, ps in zip(df["complex_id"], p_solv)}


def run_cohort_docking(
    cohort: str,
    work_dir: Path,
    vina_bin: str,
    workers: int,
    cpu: int,
) -> list[dict[str, Any]]:
    configs = {
        "vinardo": shlex.split("--scoring vinardo --map_elites --svgd_search --cma_mutate --dro_bfactor 1.0"),
        "vinardo_soft": shlex.split("--scoring vinardo --soft_repulsion 0.35 --map_elites --svgd_search --cma_mutate --dro_bfactor 1.0"),
    }
    items = []
    if cohort == "bank4":
        rows = list(csv.DictReader((work_dir / "bank4" / "bank4_manifest.csv").open(encoding="utf-8")))
        t_s1 = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((work_dir / "results_bank4" / "S1_bank4_results.csv").open(encoding="utf-8"))}
        for r in rows:
            cid = r["pdb_id"]
            cdir = work_dir / "bank4" / "complexes" / cid
            items.append({
                "cid": cid, "stratum": r["stratum"], "cdir": cdir,
                "rec_pdb": cdir / "receptor.pdb", "rec_pdbqt": cdir / "receptor.pdbqt",
                "s1_pose": work_dir / "results_bank4" / "poses" / cid / "docked_S1_bank4.pdbqt",
                "s1_time": t_s1[cid],
                "out_dir": work_dir / "results_v8" / "poses_b4" / cid,
            })
    elif cohort == "posebusters":
        rows = list(csv.DictReader((work_dir / "posebusters" / "posebusters_manifest.csv").open(encoding="utf-8")))
        t_s1 = {r["complex_id"]: float(r["time_ms"]) for r in csv.DictReader((work_dir / "results_posebusters" / "v4_s1_pb_results.csv").open(encoding="utf-8"))}
        for r in rows:
            cid = r["complex_id"]
            cdir = work_dir / "posebusters" / "complexes" / cid
            items.append({
                "cid": cid, "stratum": r["stratum"], "cdir": cdir,
                "rec_pdb": cdir / "receptor.pdb", "rec_pdbqt": cdir / "receptor.pdbqt",
                "s1_pose": work_dir / "results_posebusters" / "poses" / cid / "docked_v4_s1_pb.pdbqt",
                "s1_time": t_s1[cid],
                "out_dir": work_dir / "results_v8" / "poses_pb" / cid,
            })
    elif cohort == "bank2_40":
        rows = list(csv.DictReader((work_dir / "bank2_40" / "bank2_manifest.csv").open(encoding="utf-8")))
        for r in rows:
            cid = r["pair_id"]
            cdir = work_dir / "bank2_40" / "pairs" / cid
            pdir = work_dir / "results_bank2_40" / "poses" / cid
            t_s1 = float(json.loads((pdir / "time_v4_s1_cross.json").read_text(encoding="utf-8"))["time_ms"])
            items.append({
                "cid": cid, "stratum": r["stratum"], "cdir": cdir,
                "rec_pdb": cdir / "alt_receptor_aligned.pdb", "rec_pdbqt": cdir / "alt_receptor_aligned.pdbqt",
                "s1_pose": pdir / "docked_v4_s1_cross.pdbqt",
                "s1_time": t_s1,
                "out_dir": work_dir / "results_v8" / "poses_b2" / cid,
            })
    else:
        raise ValueError(cohort)

    print(f"[V8b Docking | {cohort}] Running vinardo & vinardo_soft across N={len(items)}...", flush=True)
    for tag, flags in configs.items():
        def _dock(it: dict[str, Any]) -> tuple[str, float]:
            box = json.loads((it["cdir"] / "box.json").read_text(encoding="utf-8"))
            dt = run_vina_cached(
                vina_bin, it["rec_pdbqt"], it["cdir"] / "ligand_native.pdbqt", box,
                flags, cpu, it["out_dir"] / f"docked_{tag}.pdbqt",
                it["out_dir"] / f"time_{tag}.json", it["out_dir"] / f"docked_{tag}.log",
            )
            return it["cid"], dt

        done = 0
        tmap: dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_dock, it) for it in items]
            for fut in as_completed(futs):
                cid, dt = fut.result()
                tmap[cid] = dt
                done += 1
                if done % 25 == 0 or done == len(items):
                    print(f"  [{cohort} {tag}] {done}/{len(items)}", flush=True)
        for it in items:
            it[f"{tag}_pose"] = it["out_dir"] / f"docked_{tag}.pdbqt"
            it[f"{tag}_time"] = tmap[it["cid"]]
    return items


def consensus_select_pose(
    pools: dict[str, list[tuple[float, np.ndarray]]],
    sigma: float = 1.5,
    rank_pen: float = 0.12,
) -> tuple[np.ndarray, str, float]:
    """Label-free spatial consensus + rank scoring across orthogonal engines ('v4_s1', 'vinardo', 'vinardo_soft')."""
    best_score = -1e9
    best_coords = pools["vinardo"][0][1]
    best_src = "vinardo"
    engines = list(pools.keys())
    for e_i in engines:
        for r_i, (_, xyz_i) in enumerate(pools[e_i][:9]):
            supp = 0.0
            for e_j in engines:
                if e_j == e_i or not pools[e_j]:
                    continue
                min_d = min(
                    float(np.sqrt(np.mean(np.sum((xyz_i - xyz_j) ** 2, axis=1))))
                    for _, xyz_j in pools[e_j][:9]
                )
                supp += float(np.exp(-(min_d * min_d) / (2.0 * sigma * sigma)))
            # Slight orthogonal diversity preference for vinardo_soft / vinardo on Intractable Cases
            bonus = 0.05 if e_i != "v4_s1" else 0.0
            sc = supp - rank_pen * r_i + bonus
            if sc > best_score:
                best_score = sc
                best_coords = xyz_i
                best_src = f"{e_i}#rank{r_i+1}"
    return best_coords, best_src, best_score


def eval_cohort_v8b(
    cohort: str,
    items: list[dict[str, Any]],
    p_solv_map: dict[str, float],
    v8a_params: dict[str, Any],
    helpers: dict[str, Any],
    policies: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Precompute all engine poses & V8a refined poses, then score every candidate policy cleanly."""
    def _prep(it: dict[str, Any]) -> dict[str, Any]:
        cdir = it["cdir"]
        nat = Chem.MolFromMolFile(str(cdir / "ligand_native.sdf"), removeHs=True, sanitize=True)
        if nat is None:
            nat = Chem.MolFromPDBFile(str(cdir / "ligand_native.pdb"), removeHs=True, sanitize=True)
        conf = nat.GetConformer()
        n_heavy = nat.GetNumHeavyAtoms()
        ref_xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_heavy)], dtype=float)
        autos = helpers["get_symmetry_automorphisms"](nat)
        p2n, _ = helpers["build_pdbqt_to_native_map"](nat, (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8"))
        rec_xyz, rec_vdw = helpers["parse_rec_heavy"](it["rec_pdb"])
        lig_vdw = np.array([helpers["VDW_MAP"].get(nat.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(n_heavy)], dtype=float)
        nat_no_conf = Chem.Mol(nat)
        nat_no_conf.RemoveAllConformers()

        pools: dict[str, list[tuple[float, np.ndarray]]] = {}
        for tag in ("v4_s1", "vinardo", "vinardo_soft"):
            ppath = it["s1_pose"] if tag == "v4_s1" else it[f"{tag}_pose"]
            mods = helpers["split_pdbqt_models"](ppath)
            pools[tag] = [
                (float(sc) if sc is not None else 0.0, helpers["parse_pdbqt_heavy_coords"](blk.splitlines(), p2n, n_heavy))
                for sc, blk in mods[:20]
            ]

        cons_xyz, cons_src, _ = consensus_select_pose(pools)
        cand_raw = {
            "v4_s1": pools["v4_s1"][0][1],
            "vinardo": pools["vinardo"][0][1],
            "vinardo_soft": pools["vinardo_soft"][0][1],
            "consensus": cons_xyz,
        }

        eval_cands = {}
        for k, raw_xyz in cand_raw.items():
            opt_xyz, opt_ms, opt_pb, _ = optimize_pose_softcore_mmff(
                nat_no_conf, raw_xyz, rec_xyz, rec_vdw, lig_vdw,
                helpers["check_posebusters_validity"],
                k_tether=v8a_params["k_tether"], w_rep=v8a_params["w_rep"], mode=v8a_params["mode"],
            )
            r_raw = compute_rmsd_coords(ref_xyz, autos, raw_xyz)
            pb_raw = helpers["check_posebusters_validity"](nat_no_conf, raw_xyz, rec_xyz, rec_vdw, lig_vdw)["pb_valid"]
            r_opt = compute_rmsd_coords(ref_xyz, autos, opt_xyz)
            pb_opt = opt_pb["pb_valid"]
            eval_cands[k] = {
                "raw": {"rmsd": r_raw, "t1": int(r_raw <= 2.0), "pb": int(pb_raw), "pb2": int(r_raw <= 2.0 and pb_raw)},
                "opt": {"rmsd": r_opt, "t1": int(r_opt <= 2.0), "pb": int(pb_opt), "pb2": int(r_opt <= 2.0 and pb_opt), "opt_ms": opt_ms},
            }

        # Top-20 pool oracle check (diagnostic only)
        all_pool_rmsds = [compute_rmsd_coords(ref_xyz, autos, xyz) for tag in ("v4_s1", "vinardo", "vinardo_soft") for _, xyz in pools[tag]]
        return {
            "cid": it["cid"],
            "stratum": it["stratum"],
            "p_solv": p_solv_map[it["cid"]],
            "s1_time": it["s1_time"],
            "vin_time": it["vinardo_time"],
            "vsf_time": it["vinardo_soft_time"],
            "cons_src": cons_src,
            "cands": eval_cands,
            "pool_oracle_2A": int(min(all_pool_rmsds) <= 2.0),
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        prepped = list(ex.map(_prep, items))

    out: dict[str, Any] = {
        "n": len(prepped),
        "pool_top20_oracle_pct": round(100.0 * sum(p["pool_oracle_2A"] for p in prepped) / len(prepped), 1),
        "standalone": {},
        "policies": {},
    }
    base_t1 = [p["cands"]["v4_s1"]["raw"]["t1"] for p in prepped]
    base_pb2 = [p["cands"]["v4_s1"]["opt"]["pb2"] for p in prepped]  # V8a baseline!
    base_rm = [p["cands"]["v4_s1"]["opt"]["rmsd"] for p in prepped]

    for k in ("v4_s1", "vinardo", "vinardo_soft", "consensus"):
        for stage in ("raw", "opt"):
            t1 = [p["cands"][k][stage]["t1"] for p in prepped]
            pb = [p["cands"][k][stage]["pb"] for p in prepped]
            pb2 = [p["cands"][k][stage]["pb2"] for p in prepped]
            rm = [p["cands"][k][stage]["rmsd"] for p in prepped]
            if k == "v4_s1":
                tm = [p["s1_time"] + (p["cands"][k][stage].get("opt_ms", 0.0)) for p in prepped]
            elif k == "vinardo":
                tm = [p["vin_time"] + (p["cands"][k][stage].get("opt_ms", 0.0)) for p in prepped]
            elif k == "vinardo_soft":
                tm = [p["vsf_time"] + (p["cands"][k][stage].get("opt_ms", 0.0)) for p in prepped]
            else:
                tm = [p["s1_time"] + p["vin_time"] + p["vsf_time"] + (p["cands"][k][stage].get("opt_ms", 0.0)) for p in prepped]
            out["standalone"][f"{k}_{stage}"] = {
                "top1_2A_pct": round(100.0 * np.mean(t1), 1),
                "pb_valid_pct": round(100.0 * np.mean(pb), 1),
                "pb_valid_2A_pct": round(100.0 * np.mean(pb2), 1),
                "rmsd_median": round(float(np.median(rm)), 3),
                "time_median_ms": round(float(np.median(tm)), 1),
            }

    for pol in policies:
        pname = pol["name"]
        tau = pol["tau"]
        rescue_src = pol["rescue"]
        use_opt = pol.get("use_v8a", True)
        stage = "opt" if use_opt else "raw"

        t1_arr, pb_arr, pb2_arr, rm_arr, tm_arr, triggered = [], [], [], [], [], []
        csv_rows = []
        for p in prepped:
            is_intractable = (p["p_solv"] < tau)
            triggered.append(int(is_intractable))
            chosen_k = rescue_src if is_intractable else "v4_s1"
            d = p["cands"][chosen_k][stage]
            t1_arr.append(d["t1"])
            pb_arr.append(d["pb"])
            pb2_arr.append(d["pb2"])
            rm_arr.append(d["rmsd"])
            t_total = p["s1_time"] + d.get("opt_ms", 0.0)
            if is_intractable:
                if rescue_src == "vinardo":
                    t_total += p["vin_time"]
                elif rescue_src == "vinardo_soft":
                    t_total += p["vsf_time"]
                elif rescue_src == "consensus":
                    t_total += p["vin_time"] + p["vsf_time"]
            tm_arr.append(t_total)
            csv_rows.append({
                "complex_id": p["cid"], "stratum": p["stratum"], "p_solv": round(p["p_solv"], 4),
                "intractable_triggered": int(is_intractable), "chosen_engine": chosen_k, "cons_src": p["cons_src"],
                "rmsd_top1": round(d["rmsd"], 3), "top1_2A": d["t1"], "pb_valid": d["pb"], "pb_valid_2A": d["pb2"],
                "total_time_ms": round(t_total, 1),
            })

        t1_m, t1_lo, t1_hi = helpers["bootstrap_ci"]([100.0 * x for x in t1_arr])
        p2_m, p2_lo, p2_hi = helpers["bootstrap_ci"]([100.0 * x for x in pb2_arr])
        rm_m, _, _ = helpers["bootstrap_ci"](rm_arr, stat_fn=np.median)
        out["policies"][pname] = {
            "tau": tau,
            "rescue_engine": rescue_src,
            "triggered_n": sum(triggered),
            "triggered_pct": round(100.0 * np.mean(triggered), 1),
            "top1_2A_pct": round(t1_m, 1),
            "top1_ci95": [round(t1_lo, 1), round(t1_hi, 1)],
            "pb_valid_pct": round(100.0 * np.mean(pb_arr), 1),
            "pb_valid_2A_pct": round(p2_m, 1),
            "pb_valid_2A_ci95": [round(p2_lo, 1), round(p2_hi, 1)],
            "rmsd_median": round(rm_m, 3),
            "time_median_ms": round(float(np.median(tm_arr)), 1),
            "time_mean_ms": round(float(np.mean(tm_arr)), 1),
            "vs_v4_s1_top1": helpers["mcnemar_exact"](base_t1, t1_arr),
            "vs_v8a_pb_valid_2A": helpers["mcnemar_exact"](base_pb2, pb2_arr),
            "wilcoxon_rmsd_vs_v8a": round(helpers["wilcoxon_p"](base_rm, rm_arr), 6),
        }
        if pol.get("save_csv", False):
            cpath = out_dir / f"v8b_{cohort}_{pname}.csv"
            with cpath.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                w.writeheader()
                w.writerows(csv_rows)

    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/home/euzebiogb/vina_kb_work")
    parser.add_argument("--out_dir", default="/home/euzebiogb/vina_kb_work/results_v8")
    parser.add_argument("--v7_dir", default="/home/euzebiogb/vina_kb_work/results_v7")
    parser.add_argument("--v7_model", default="/home/euzebiogb/vina_kb_work/v7/v7_router_model.joblib")
    parser.add_argument("--vina_bin", default="/home/euzebiogb/vina_kb_work/vina_src/build/linux/release/vina")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    v7_dir = Path(args.v7_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_dir / "scripts"))
    from run_benchmark_v0 import build_pdbqt_to_native_map, get_symmetry_automorphisms, split_pdbqt_models
    from run_posebusters_v6 import VDW_MAP, parse_pdbqt_heavy_coords, parse_rec_heavy
    from stats_and_pb_eval import bootstrap_ci, check_posebusters_validity, mcnemar_exact, wilcoxon_p

    helpers = {
        "build_pdbqt_to_native_map": build_pdbqt_to_native_map,
        "get_symmetry_automorphisms": get_symmetry_automorphisms,
        "split_pdbqt_models": split_pdbqt_models,
        "VDW_MAP": VDW_MAP,
        "parse_pdbqt_heavy_coords": parse_pdbqt_heavy_coords,
        "parse_rec_heavy": parse_rec_heavy,
        "bootstrap_ci": bootstrap_ci,
        "check_posebusters_validity": check_posebusters_validity,
        "mcnemar_exact": mcnemar_exact,
        "wilcoxon_p": wilcoxon_p,
    }

    v7_bundle = joblib.load(args.v7_model)
    v8a_sum = json.loads((out_dir / "v8a_summary.json").read_text(encoding="utf-8"))
    v8a_params = v8a_sum["selected_params"]

    ps_b4 = load_v7_solv_scores(v7_bundle, v7_dir / "features_bank4.csv")
    ps_pb = load_v7_solv_scores(v7_bundle, v7_dir / "features_posebusters.csv")
    ps_b2 = load_v7_solv_scores(v7_bundle, v7_dir / "features_bank2_40.csv")

    b4_items = run_cohort_docking("bank4", work_dir, args.vina_bin, args.workers, args.cpu)
    b2_items = run_cohort_docking("bank2_40", work_dir, args.vina_bin, args.workers, args.cpu)
    pb_items = run_cohort_docking("posebusters", work_dir, args.vina_bin, args.workers, args.cpu)

    # Candidate rescue policies calibrated on Bank 4 ONLY
    policies = [
        {"name": "sel_a25_vinardo", "tau": 0.430, "rescue": "vinardo", "save_csv": True},
        {"name": "sel_a25_vinardo_soft", "tau": 0.430, "rescue": "vinardo_soft", "save_csv": True},
        {"name": "sel_a25_consensus", "tau": 0.430, "rescue": "consensus", "save_csv": True},
        {"name": "sel_a20_vinardo", "tau": 0.635, "rescue": "vinardo", "save_csv": False},
        {"name": "sel_a20_consensus", "tau": 0.635, "rescue": "consensus", "save_csv": True},
    ]

    b4_res = eval_cohort_v8b("bank4", b4_items, ps_b4, v8a_params, helpers, policies, out_dir)
    # Select best rescue policy strictly on Bank 4
    best_pol_name = max(
        b4_res["policies"].keys(),
        key=lambda k: (b4_res["policies"][k]["pb_valid_2A_pct"], b4_res["policies"][k]["top1_2A_pct"], -b4_res["policies"][k]["time_median_ms"]),
    )
    print(f"[V8b Calibrated on Bank 4] Selected best policy: {best_pol_name} -> {b4_res['policies'][best_pol_name]}", flush=True)

    pb_res = eval_cohort_v8b("posebusters", pb_items, ps_pb, v8a_params, helpers, policies, out_dir)
    b2_res = eval_cohort_v8b("bank2_40", b2_items, ps_b2, v8a_params, helpers, policies, out_dir)

    summary = {
        "stage": "V8b (Native Vinardo + --soft_repulsion + Consensus Rescue + V8a MMFF94s)",
        "calibrated_best_policy": best_pol_name,
        "bank4_calibration": b4_res,
        "posebusters_blind": pb_res,
        "bank2_40_blind": b2_res,
    }
    (out_dir / "v8b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("V8B_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
