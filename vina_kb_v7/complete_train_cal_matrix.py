"""Complete 5-solver pose matrices (V0, V4_S1, V4b, V6a, V6b) across Train-Pre2020, Bank 4, Bank 1, PoseBusters, and Bank 2-40."""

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


SOLVERS = ["v0", "v4_s1", "v4b", "v6a", "v6b"]


def build_solver_configs(weights_file: str) -> dict[str, tuple[list[str], int]]:
    v4_base = (
        f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 "
        f"--hf_rescore --hf_weights {weights_file}"
    )
    v4b_flags = f"{v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 16"
    v6a_flags = f"--gpu_grid {v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 24 --hf_refine_torsions 4"
    v6b_flags = f"{v6a_flags} --lse_ensemble --lse_beta 2.5 --soft_cap 25.0 --lrt_relax"
    return {
        "v0": ([], 8),
        "v4_s1": (shlex.split(v4_base), 4),
        "v4b": (shlex.split(v4b_flags), 8),
        "v6a": (shlex.split(v6a_flags), 8),
        "v6b": (shlex.split(v6b_flags), 8),
    }


def run_vina_cached(
    vina_bin: str,
    rec_pdbqt: Path,
    lig_pdbqt: Path,
    box: dict[str, Any],
    extra_flags: list[str],
    exhaustiveness: int,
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

    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 200 and not time_json.exists():
        # Legacy pose already computed; do not rerun docking, return NaN timing unless timing CSV overrides it
        return float("nan")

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
        "--out", str(out_pdbqt),
    ] + extra_flags

    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    log_path.write_text(p.stdout + ("\n[STDERR]\n" + p.stderr if p.stderr else ""), encoding="utf-8")
    if p.returncode != 0 or not out_pdbqt.exists() or out_pdbqt.stat().st_size <= 200:
        raise RuntimeError(f"Vina failed ({p.returncode}) for {out_pdbqt}: {p.stderr[-500:]}")
    time_json.write_text(json.dumps({"time_ms": round(dt_ms, 1)}), encoding="utf-8")
    return dt_ms


def eval_pose_file(
    pose_path: Path,
    time_ms: float,
    nat_mol: Chem.Mol,
    ref_xyz: np.ndarray,
    automorphisms: list[tuple[int, ...]],
    p2n: list[int],
    n_heavy: int,
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    lig_vdw: np.ndarray,
    helpers: dict[str, Any],
) -> dict[str, Any]:
    models = helpers["split_pdbqt_models"](pose_path)
    if not models:
        return {
            "top1_score": float("nan"),
            "rmsd_top1": 99.0,
            "rmsd_best_top3": 99.0,
            "success_top1_2A": 0,
            "success_top3_2A": 0,
            "pb_valid": 0,
            "pb_valid_2A": 0,
            "time_ms": round(time_ms, 1) if np.isfinite(time_ms) else float("nan"),
        }
    rmsds = [helpers["compute_inplace_symmetry_rmsd"](ref_xyz, automorphisms, p2n, blk) for _, blk in models]
    top1_sc = models[0][0] if models[0][0] is not None else float("nan")
    coords1 = helpers["parse_pdbqt_heavy_coords"](models[0][1].splitlines(), p2n, n_heavy)
    pb_ok = int(helpers["check_posebusters_validity"](nat_mol, coords1, rec_xyz, rec_vdw, lig_vdw)["pb_valid"])
    t1_ok = int(rmsds[0] <= 2.0)
    t3_ok = int(min(rmsds[:3]) <= 2.0)
    return {
        "top1_score": round(float(top1_sc), 3) if np.isfinite(top1_sc) else float("nan"),
        "rmsd_top1": round(float(rmsds[0]), 3),
        "rmsd_best_top3": round(float(min(rmsds[:3])), 3),
        "success_top1_2A": t1_ok,
        "success_top3_2A": t3_ok,
        "pb_valid": pb_ok,
        "pb_valid_2A": int(t1_ok and pb_ok),
        "time_ms": round(time_ms, 1) if np.isfinite(time_ms) else float("nan"),
    }


def load_complex_geom(cdir: Path, rec_name: str, helpers: dict[str, Any]) -> tuple[Any, ...]:
    nat = Chem.MolFromMolFile(str(cdir / "ligand_native.sdf"), removeHs=True, sanitize=True)
    if nat is None:
        nat = Chem.MolFromPDBFile(str(cdir / "ligand_native.pdb"), removeHs=True, sanitize=True)
    conf = nat.GetConformer()
    n_heavy = nat.GetNumHeavyAtoms()
    ref_xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_heavy)], dtype=float)
    autos = helpers["get_symmetry_automorphisms"](nat)
    lig_pdbqt_text = (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8")
    p2n, _ = helpers["build_pdbqt_to_native_map"](nat, lig_pdbqt_text)
    rec_xyz, rec_vdw = helpers["parse_rec_heavy"](cdir / rec_name)
    vdw_map = helpers["VDW_MAP"]
    lig_vdw = np.array([vdw_map.get(nat.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(n_heavy)], dtype=float)
    return nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw


def complete_train_pre2020(
    work_dir: Path,
    out_dir: Path,
    vina_bin: str,
    configs: dict[str, tuple[list[str], int]],
    workers: int,
    cpu: int,
    helpers: dict[str, Any],
) -> None:
    tdir = work_dir / "train_v21"
    rows = list(csv.DictReader((tdir / "pre2020_v21_manifest.csv").open(encoding="utf-8")))
    print(f"[Train-Pre2020] Completing v6a and v6b across N={len(rows)} complexes...", flush=True)

    for tag in ("v6a", "v6b"):
        flags, exh = configs[tag]
        pdir_root = tdir / f"poses_{tag}"
        def _run(row: dict[str, str]) -> tuple[str, float]:
            pid = row["pdb_id"]
            cdir = tdir / "complexes" / pid
            box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))
            pdir = pdir_root / pid
            dt = run_vina_cached(
                vina_bin, cdir / "receptor.pdbqt", cdir / "ligand_native.pdbqt",
                box, flags, exh, cpu,
                pdir / f"docked_{tag}.pdbqt", pdir / f"time_{tag}.json", pdir / f"docked_{tag}.log"
            )
            return pid, dt

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run, r) for r in rows]
            for fut in as_completed(futs):
                fut.result()
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == len(rows):
                    print(f"  [Train-Pre2020 {tag}] {done_cnt}/{len(rows)}", flush=True)

    # Evaluate unified 5-solver matrix
    def _eval_row(row: dict[str, str]) -> dict[str, Any]:
        pid = row["pdb_id"]
        cdir = tdir / "complexes" / pid
        geom = load_complex_geom(cdir, "receptor.pdb", helpers)
        nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw = geom
        out_row: dict[str, Any] = {
            "complex_id": pid,
            "pdb_id": pid,
            "uniprot_id": row["uniprot_id"],
            "stratum": row["stratum"],
        }
        pose_map = {
            "v0": (tdir / "poses_v0" / pid / "docked_pre2020_v0.pdbqt", None),
            "v4_s1": (tdir / "poses_s1" / pid / "docked_S1_pre2020.pdbqt", None),
            "v4b": (tdir / "poses_s2" / pid / "docked_S2_pre2020.pdbqt", None),
            "v6a": (tdir / "poses_v6a" / pid / "docked_v6a.pdbqt", tdir / "poses_v6a" / pid / "time_v6a.json"),
            "v6b": (tdir / "poses_v6b" / pid / "docked_v6b.pdbqt", tdir / "poses_v6b" / pid / "time_v6b.json"),
        }
        for s in SOLVERS:
            ppath, tpath = pose_map[s]
            tms = float("nan")
            if tpath is not None and tpath.exists():
                tms = float(json.loads(tpath.read_text(encoding="utf-8"))["time_ms"])
            res = eval_pose_file(ppath, tms, nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw, helpers)
            for k, v in res.items():
                out_row[f"{s}_{k}"] = v
        return out_row

    mat_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_eval_row, rows):
            mat_rows.append(res)

    out_csv = out_dir / "train_pre2020_matrix.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mat_rows[0].keys()))
        w.writeheader()
        w.writerows(mat_rows)
    print(f"[Train-Pre2020] Saved matrix -> {out_csv} (N={len(mat_rows)})", flush=True)


def complete_bank4(
    work_dir: Path,
    out_dir: Path,
    vina_bin: str,
    configs: dict[str, tuple[list[str], int]],
    workers: int,
    cpu: int,
    helpers: dict[str, Any],
) -> None:
    bdir = work_dir / "bank4"
    rdir = work_dir / "results_bank4"
    rows = list(csv.DictReader((bdir / "bank4_manifest.csv").open(encoding="utf-8")))
    s1_timings = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((rdir / "S1_bank4_results.csv").open(encoding="utf-8"))}
    s2_timings = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((rdir / "S2_bank4_results.csv").open(encoding="utf-8"))}
    print(f"[Bank 4] Completing v0, v6a, v6b across N={len(rows)} complexes...", flush=True)

    for tag in ("v0", "v6a", "v6b"):
        flags, exh = configs[tag]
        def _run(row: dict[str, str]) -> tuple[str, float]:
            pid = row["pdb_id"]
            cdir = bdir / "complexes" / pid
            box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))
            pdir = rdir / "poses" / pid
            dt = run_vina_cached(
                vina_bin, cdir / "receptor.pdbqt", cdir / "ligand_native.pdbqt",
                box, flags, exh, cpu,
                pdir / f"docked_{tag}_bank4.pdbqt", pdir / f"time_{tag}_bank4.json", pdir / f"docked_{tag}_bank4.log"
            )
            return pid, dt

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run, r) for r in rows]
            for fut in as_completed(futs):
                fut.result()
                done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == len(rows):
                    print(f"  [Bank 4 {tag}] {done_cnt}/{len(rows)}", flush=True)

    def _eval_row(row: dict[str, str]) -> dict[str, Any]:
        pid = row["pdb_id"]
        cdir = bdir / "complexes" / pid
        nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw = load_complex_geom(cdir, "receptor.pdb", helpers)
        out_row: dict[str, Any] = {
            "complex_id": pid,
            "pdb_id": pid,
            "uniprot_id": row["uniprot_id"],
            "stratum": row["stratum"],
        }
        pdir = rdir / "poses" / pid
        pose_map = {
            "v0": (pdir / "docked_v0_bank4.pdbqt", pdir / "time_v0_bank4.json", None),
            "v4_s1": (pdir / "docked_S1_bank4.pdbqt", None, s1_timings.get(pid, float("nan"))),
            "v4b": (pdir / "docked_S2_bank4.pdbqt", None, s2_timings.get(pid, float("nan"))),
            "v6a": (pdir / "docked_v6a_bank4.pdbqt", pdir / "time_v6a_bank4.json", None),
            "v6b": (pdir / "docked_v6b_bank4.pdbqt", pdir / "time_v6b_bank4.json", None),
        }
        for s in SOLVERS:
            ppath, tpath, fixed_t = pose_map[s]
            tms = fixed_t if fixed_t is not None else float("nan")
            if tpath is not None and tpath.exists():
                tms = float(json.loads(tpath.read_text(encoding="utf-8"))["time_ms"])
            res = eval_pose_file(ppath, tms, nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw, helpers)
            for k, v in res.items():
                out_row[f"{s}_{k}"] = v
        return out_row

    mat_rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_eval_row, rows):
            mat_rows.append(res)

    out_csv = out_dir / "bank4_matrix.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mat_rows[0].keys()))
        w.writeheader()
        w.writerows(mat_rows)
    print(f"[Bank 4] Saved matrix -> {out_csv} (N={len(mat_rows)})", flush=True)


def evaluate_bank1(work_dir: Path, out_dir: Path, helpers: dict[str, Any]) -> None:
    bdir = work_dir / "bank1"
    rows = list(csv.DictReader((bdir / "bank1_manifest.csv").open(encoding="utf-8")))
    t_v0 = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((work_dir / "results_v0" / "v0_results.csv").open(encoding="utf-8"))}
    t_s1 = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((work_dir / "results_v4_bank1" / "V4_fast_s1_results.csv").open(encoding="utf-8"))}
    t_v4b = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((work_dir / "results_v4_bank1" / "V4b_cpp_results.csv").open(encoding="utf-8"))}
    t_v6a = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((work_dir / "results_v6_b1" / "v6a" / "v6a_results.csv").open(encoding="utf-8"))}
    t_v6b = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((work_dir / "results_v6_b1" / "v6b" / "v6b_results.csv").open(encoding="utf-8"))}

    def _eval_row(row: dict[str, str]) -> dict[str, Any]:
        pid = row["pdb_id"]
        cdir = bdir / "complexes" / pid
        nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw = load_complex_geom(cdir, "receptor.pdb", helpers)
        out_row: dict[str, Any] = {
            "complex_id": pid,
            "pdb_id": pid,
            "uniprot_id": row["uniprot_id"],
            "stratum": row["stratum"],
        }
        pose_map = {
            "v0": (work_dir / "results_v0" / "poses" / pid / "docked_v0.pdbqt", t_v0.get(pid, float("nan"))),
            "v4_s1": (work_dir / "results_v4_bank1" / "poses" / pid / "docked_V4_fast_s1.pdbqt", t_s1.get(pid, float("nan"))),
            "v4b": (work_dir / "results_v4_bank1" / "poses" / pid / "docked_V4b_cpp.pdbqt", t_v4b.get(pid, float("nan"))),
            "v6a": (work_dir / "results_v6_b1" / "v6a" / "poses" / pid / "docked_v6a.pdbqt", t_v6a.get(pid, float("nan"))),
            "v6b": (work_dir / "results_v6_b1" / "v6b" / "poses" / pid / "docked_v6b.pdbqt", t_v6b.get(pid, float("nan"))),
        }
        for s in SOLVERS:
            ppath, tms = pose_map[s]
            res = eval_pose_file(ppath, tms, nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw, helpers)
            for k, v in res.items():
                out_row[f"{s}_{k}"] = v
        return out_row

    mat_rows = [_eval_row(r) for r in rows]
    out_csv = out_dir / "bank1_matrix.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mat_rows[0].keys()))
        w.writeheader()
        w.writerows(mat_rows)
    print(f"[Bank 1] Saved matrix -> {out_csv} (N={len(mat_rows)})", flush=True)


def consolidate_posebusters(work_dir: Path, out_dir: Path) -> None:
    pb_dir = work_dir / "posebusters"
    res_dir = work_dir / "results_posebusters"
    manifest = list(csv.DictReader((pb_dir / "posebusters_manifest.csv").open(encoding="utf-8")))
    per_solver = {
        s: {r["complex_id"]: r for r in csv.DictReader((res_dir / f"{s}_pb_results.csv").open(encoding="utf-8"))}
        for s in SOLVERS
    }
    mat_rows = []
    for m in manifest:
        cid = m["complex_id"]
        out_row: dict[str, Any] = {
            "complex_id": cid,
            "pdb_id": m["pdb_id"],
            "uniprot_id": m["uniprot_id"],
            "stratum": m["stratum"],
            "uniprot_novel_vs_train": m["uniprot_novel_vs_train"],
        }
        for s in SOLVERS:
            r = per_solver[s][cid]
            for k in ("top1_score", "rmsd_top1", "rmsd_best_top3", "success_top1_2A", "success_top3_2A", "pb_valid", "pb_valid_2A", "time_ms"):
                out_row[f"{s}_{k}"] = r[k]
        mat_rows.append(out_row)

    out_csv = out_dir / "posebusters_matrix.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mat_rows[0].keys()))
        w.writeheader()
        w.writerows(mat_rows)
    print(f"[PoseBusters] Saved matrix -> {out_csv} (N={len(mat_rows)})", flush=True)


def complete_bank2_40(
    work_dir: Path,
    out_dir: Path,
    vina_bin: str,
    configs: dict[str, tuple[list[str], int]],
    workers: int,
    cpu: int,
    helpers: dict[str, Any],
) -> None:
    b2_dir = work_dir / "bank2_40"
    r_dir = work_dir / "results_bank2_40"
    rows = list(csv.DictReader((b2_dir / "bank2_manifest.csv").open(encoding="utf-8")))
    print(f"[Bank 2-40] Completing v4_s1_cross Stage-1 probe across N={len(rows)} Apo/Holo pairs...", flush=True)

    flags_s1, exh_s1 = configs["v4_s1"]
    def _run_s1(row: dict[str, str]) -> tuple[str, float]:
        pid = row["pair_id"]
        cdir = b2_dir / "pairs" / pid
        box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))
        pdir = r_dir / "poses" / pid
        dt = run_vina_cached(
            vina_bin, cdir / "alt_receptor_aligned.pdbqt", cdir / "ligand_native.pdbqt",
            box, flags_s1, exh_s1, cpu,
            pdir / "docked_v4_s1_cross.pdbqt", pdir / "time_v4_s1_cross.json", pdir / "docked_v4_s1_cross.log"
        )
        return pid, dt

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_s1, r) for r in rows]
        for fut in as_completed(futs):
            fut.result()

    prev = {
        "v0_cross": {r["pair_id"]: r for r in csv.DictReader((r_dir / "v0_cross_results.csv").open(encoding="utf-8"))},
        "v4b_cross": {r["pair_id"]: r for r in csv.DictReader((r_dir / "v4b_cross_results.csv").open(encoding="utf-8"))},
        "v6_cross": {r["pair_id"]: r for r in csv.DictReader((r_dir / "v6_cross_results.csv").open(encoding="utf-8"))},
    }

    mat_rows = []
    for row in rows:
        pid = row["pair_id"]
        cdir = b2_dir / "pairs" / pid
        nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw = load_complex_geom(cdir, "alt_receptor_aligned.pdb", helpers)
        pdir = r_dir / "poses" / pid
        out_row: dict[str, Any] = {
            "complex_id": pid,
            "pdb_id": row["alt_pdb"],
            "holo_pdb": row["holo_pdb"],
            "uniprot_id": row["uniprot_id"],
            "stratum": row["stratum"],
            "pair_type": row["pair_type"],
            "native_alt_min_dist": row["native_alt_min_dist"],
            "pocket_heavy_rmsd": row["pocket_heavy_rmsd"],
        }
        pose_files = {
            "v0": (pdir / "docked_v0_cross.pdbqt", float(prev["v0_cross"][pid]["time_ms"])),
            "v4_s1": (pdir / "docked_v4_s1_cross.pdbqt", float(json.loads((pdir / "time_v4_s1_cross.json").read_text(encoding="utf-8"))["time_ms"])),
            "v4b": (pdir / "docked_v4b_cross.pdbqt", float(prev["v4b_cross"][pid]["time_ms"])),
            "v6_cross": (pdir / "docked_v6_cross.pdbqt", float(prev["v6_cross"][pid]["time_ms"])),
        }
        for s, (ppath, tms) in pose_files.items():
            res = eval_pose_file(ppath, tms, nat, ref_xyz, autos, p2n, n_heavy, rec_xyz, rec_vdw, lig_vdw, helpers)
            for k, v in res.items():
                out_row[f"{s}_{k}"] = v
        mat_rows.append(out_row)

    out_csv = out_dir / "bank2_40_matrix.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mat_rows[0].keys()))
        w.writeheader()
        w.writerows(mat_rows)
    print(f"[Bank 2-40] Saved matrix -> {out_csv} (N={len(mat_rows)})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/home/euzebiogb/vina_kb_work")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--vina_bin", default="/home/euzebiogb/vina_kb_work/vina_src/build/linux/release/vina")
    parser.add_argument("--weights_file", default="/home/euzebiogb/vina_kb_work/v21_weights.txt")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_dir / "scripts"))
    from run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
        split_pdbqt_models,
    )
    from run_posebusters_v6 import VDW_MAP, parse_pdbqt_heavy_coords, parse_rec_heavy
    from stats_and_pb_eval import check_posebusters_validity

    helpers = {
        "build_pdbqt_to_native_map": build_pdbqt_to_native_map,
        "compute_inplace_symmetry_rmsd": compute_inplace_symmetry_rmsd,
        "get_symmetry_automorphisms": get_symmetry_automorphisms,
        "split_pdbqt_models": split_pdbqt_models,
        "VDW_MAP": VDW_MAP,
        "parse_pdbqt_heavy_coords": parse_pdbqt_heavy_coords,
        "parse_rec_heavy": parse_rec_heavy,
        "check_posebusters_validity": check_posebusters_validity,
    }
    configs = build_solver_configs(args.weights_file)

    complete_train_pre2020(work_dir, out_dir, args.vina_bin, configs, args.workers, args.cpu, helpers)
    complete_bank4(work_dir, out_dir, args.vina_bin, configs, args.workers, args.cpu, helpers)
    evaluate_bank1(work_dir, out_dir, helpers)
    consolidate_posebusters(work_dir, out_dir)
    complete_bank2_40(work_dir, out_dir, args.vina_bin, configs, args.workers, args.cpu, helpers)
    print("ALL_5_MATRICES_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
