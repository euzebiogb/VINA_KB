"""V8a: Fast 2-Stage Soft-Core Repulsion -> MMFF94s Post-Docking Geometry Optimization (Zero Crystal Leakage)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize


def build_template_with_docked_coords(sdf_or_pdb: Path, docked_heavy_xyz: np.ndarray) -> tuple[Chem.Mol, np.ndarray]:
    """Build sanitized RDKit molecule with H atoms placed solely from docked heavy coordinates (zero crystal leakage)."""
    raw = Chem.MolFromMolFile(str(sdf_or_pdb), removeHs=True, sanitize=True)
    if raw is None:
        raw = Chem.MolFromPDBFile(str(sdf_or_pdb), removeHs=True, sanitize=True)
    if raw is None:
        raise ValueError(f"Failed to parse ligand {sdf_or_pdb}")

    n_heavy = raw.GetNumHeavyAtoms()
    assert len(docked_heavy_xyz) == n_heavy, f"Heavy atom count mismatch: {len(docked_heavy_xyz)} vs {n_heavy}"

    mol = Chem.Mol(raw)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(n_heavy)
    for i in range(n_heavy):
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(docked_heavy_xyz[i, 0]), float(docked_heavy_xyz[i, 1]), float(docked_heavy_xyz[i, 2])))
    mol.AddConformer(conf, assignId=True)
    mol_h = Chem.AddHs(mol, addCoords=True)
    heavy_idx = np.array([a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1], dtype=int)
    return mol_h, heavy_idx


def _make_forcefield(mol_h: Chem.Mol) -> Any:
    for var in ("MMFF94s", "MMFF94"):
        try:
            mp = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant=var)
            if mp is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol_h, mp, nonBondedThresh=10.0)
                if ff is not None:
                    return ff
        except Exception:
            pass
    return AllChem.UFFGetMoleculeForceField(mol_h)


def optimize_pose_softcore_mmff(
    mol_ref_no_h: Chem.Mol,
    coords_heavy_init: np.ndarray,
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    lig_vdw: np.ndarray,
    check_pb_fn: Any,
    k_tether: float = 5.0,
    w_rep: float = 40.0,
    mode: str = "triggered",
) -> tuple[np.ndarray, float, dict[str, bool], bool]:
    """Optimize docked pose via 2-stage soft-core repulsion + tethered MMFF94s. Returns (new_coords_heavy, dt_ms, pb_dict, did_opt)."""
    t0 = time.perf_counter()
    pre_pb = check_pb_fn(mol_ref_no_h, coords_heavy_init, rec_xyz, rec_vdw, lig_vdw)

    # Check margin to protein clash even if currently valid (exempt physical metal coordination >= 1.70 A)
    dmat0 = np.sqrt(np.sum((rec_xyz[:, None, :] - coords_heavy_init[None, :, :]) ** 2, axis=2)) if len(rec_xyz) else np.zeros((0, len(coords_heavy_init)))
    rsum0 = (rec_vdw[:, None] + lig_vdw[None, :]) if len(rec_xyz) else np.ones((0, len(coords_heavy_init)))
    if len(rec_xyz):
        lig_zbg = np.array([mol_ref_no_h.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 16) for i in range(len(coords_heavy_init))], dtype=bool)
        rec_met0 = rec_vdw <= 1.35
        coord_ok0 = rec_met0[:, None] & lig_zbg[None, :] & (dmat0 >= 1.70) & (dmat0 <= 2.65)
        rat0 = np.where(coord_ok0, 0.85, dmat0 / np.maximum(rsum0, 1e-6))
        min_ratio0 = float(np.min(rat0))
    else:
        min_ratio0 = 2.0

    needs_rescue = (not pre_pb["pb_valid"]) or (min_ratio0 < 0.74)
    if mode == "triggered" and not needs_rescue:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return coords_heavy_init.copy(), dt_ms, pre_pb, False

    mol = Chem.Mol(mol_ref_no_h)
    mol.RemoveAllConformers()
    n_heavy = len(coords_heavy_init)
    conf = Chem.Conformer(n_heavy)
    for i in range(n_heavy):
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(coords_heavy_init[i, 0]), float(coords_heavy_init[i, 1]), float(coords_heavy_init[i, 2])))
    mol.AddConformer(conf, assignId=True)
    mol_h = Chem.AddHs(mol, addCoords=True)
    heavy_idx = np.array([a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1], dtype=int)

    ff = _make_forcefield(mol_h)
    if ff is None:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return coords_heavy_init.copy(), dt_ms, pre_pb, False

    x0_all = mol_h.GetConformer().GetPositions().astype(float)
    x0_heavy = x0_all[heavy_idx].copy()

    # Slice receptor heavy atoms within 10 A of initial pose center/atoms for fast gradients
    lig_ctr = np.mean(x0_heavy, axis=0)
    near_mask = np.linalg.norm(rec_xyz - lig_ctr[None, :], axis=1) <= (float(np.max(np.linalg.norm(x0_heavy - lig_ctr[None, :], axis=1))) + 8.0)
    sub_rec_xyz = rec_xyz[near_mask]
    sub_rsum = rec_vdw[near_mask, None] + lig_vdw[None, :]
    sub_rec_met = rec_vdw[near_mask] <= 1.35
    lig_zbg_mask = np.array([mol_ref_no_h.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 16) for i in range(n_heavy)], dtype=bool)
    # Replace vdW threshold for metal-ZBG pairs with physical coordination hard wall (1.70 A) so V8a doesn't push chelators off metals
    coord_pair_mask = sub_rec_met[:, None] & lig_zbg_mask[None, :]

    def run_stage(x_start: np.ndarray, soft_core: bool, eta: float, k_t: float, w_r: float, maxiter: int) -> np.ndarray:
        def obj_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
            pts_list = x_flat.tolist()
            e_mmff = float(ff.CalcEnergy(pts_list))
            g_mmff = np.asarray(ff.CalcGrad(pts_list), dtype=float).reshape(-1, 3)

            x3 = x_flat.reshape(-1, 3)
            xh = x3[heavy_idx]
            diff_t = xh - x0_heavy
            e_teth = float(k_t * np.sum(diff_t * diff_t))
            g_heavy = g_mmff[heavy_idx] + (2.0 * k_t) * diff_t

            e_ext = 0.0
            if len(sub_rec_xyz) > 0:
                delta = xh[None, :, :] - sub_rec_xyz[:, None, :]  # (R, L, 3)
                dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-10)
                thresh = np.where(coord_pair_mask, 1.70, eta * sub_rsum)
                u = np.maximum(0.0, thresh - dist)
                active = u > 0.0
                if np.any(active):
                    if soft_core:
                        denom = 1.0 + 1.5 * u * u
                        e_ext = float(w_r * np.sum((u * u) / denom))
                        dphi_du = w_r * (2.0 * u) / (denom * denom)
                    else:
                        e_ext = float(w_r * np.sum(u * u))
                        dphi_du = w_r * (2.0 * u)
                    inv_d = np.where(active, -dphi_du / dist, 0.0)
                    g_ext = np.sum(inv_d[:, :, None] * delta, axis=0)
                    g_heavy = g_heavy + g_ext

            g_mmff[heavy_idx] = g_heavy
            return e_mmff + e_teth + e_ext, g_mmff.ravel()

        res = minimize(obj_and_grad, x_start.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-6})
        return res.x.reshape(-1, 3)

    if needs_rescue:
        # Stage 1A: Soft-Core Repulsion allows safe escape from severe overlaps
        x1 = run_stage(x0_all, soft_core=True, eta=0.78, k_t=0.5 * k_tether, w_r=w_rep, maxiter=80)
        # Stage 1B: Hard quadratic steric boundary + MMFF94s + full tether
        x2 = run_stage(x1, soft_core=False, eta=0.76, k_t=k_tether, w_r=1.5 * w_rep, maxiter=100)
    else:
        # Light tethered MMFF94s polish
        x2 = run_stage(x0_all, soft_core=False, eta=0.75, k_t=max(k_tether, 8.0), w_r=w_rep, maxiter=45)

    new_heavy = x2[heavy_idx]
    post_pb = check_pb_fn(mol_ref_no_h, new_heavy, rec_xyz, rec_vdw, lig_vdw)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    # Safety guard: only accept modification if PB-Valid improved or remained equal with finite coordinates
    if not np.all(np.isfinite(new_heavy)):
        return coords_heavy_init.copy(), dt_ms, pre_pb, True
    if pre_pb["pb_valid"] and not post_pb["pb_valid"]:
        return coords_heavy_init.copy(), dt_ms, pre_pb, True
    return new_heavy, dt_ms, post_pb, True


def compute_rmsd_coords(ref_xyz: np.ndarray, automorphisms: list[tuple[int, ...]], pred_xyz: np.ndarray) -> float:
    n_atoms = len(ref_xyz)
    best_sq = float("inf")
    for aut in automorphisms:
        diff = pred_xyz - ref_xyz[list(aut)]
        sq = float(np.sum(diff * diff))
        if sq < best_sq:
            best_sq = sq
    return float(np.sqrt(best_sq / n_atoms))


def load_cohort_items(
    cohort: str,
    work_dir: Path,
    helpers: dict[str, Any],
) -> list[dict[str, Any]]:
    items = []
    if cohort == "bank4":
        rows = list(csv.DictReader((work_dir / "bank4" / "bank4_manifest.csv").open(encoding="utf-8")))
        t_csv = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((work_dir / "results_bank4" / "S1_bank4_results.csv").open(encoding="utf-8"))}
        for r in rows:
            pid = r["pdb_id"]
            cdir = work_dir / "bank4" / "complexes" / pid
            ppath = work_dir / "results_bank4" / "poses" / pid / "docked_S1_bank4.pdbqt"
            items.append({"cid": pid, "cdir": cdir, "rec_name": "receptor.pdb", "pose_path": ppath, "base_time_ms": t_csv[pid], "stratum": r["stratum"]})
    elif cohort == "posebusters":
        rows = list(csv.DictReader((work_dir / "posebusters" / "posebusters_manifest.csv").open(encoding="utf-8")))
        t_csv = {r["complex_id"]: float(r["time_ms"]) for r in csv.DictReader((work_dir / "results_posebusters" / "v4_s1_pb_results.csv").open(encoding="utf-8"))}
        for r in rows:
            cid = r["complex_id"]
            cdir = work_dir / "posebusters" / "complexes" / cid
            ppath = work_dir / "results_posebusters" / "poses" / cid / "docked_v4_s1_pb.pdbqt"
            items.append({"cid": cid, "cdir": cdir, "rec_name": "receptor.pdb", "pose_path": ppath, "base_time_ms": t_csv[cid], "stratum": r["stratum"]})
    elif cohort == "bank2_40":
        rows = list(csv.DictReader((work_dir / "bank2_40" / "bank2_manifest.csv").open(encoding="utf-8")))
        for r in rows:
            cid = r["pair_id"]
            cdir = work_dir / "bank2_40" / "pairs" / cid
            pdir = work_dir / "results_bank2_40" / "poses" / cid
            tms = float(json.loads((pdir / "time_v4_s1_cross.json").read_text(encoding="utf-8"))["time_ms"])
            items.append({"cid": cid, "cdir": cdir, "rec_name": "alt_receptor_aligned.pdb", "pose_path": pdir / "docked_v4_s1_cross.pdbqt", "base_time_ms": tms, "stratum": r["stratum"]})
    else:
        raise ValueError(cohort)

    loaded = []
    for it in items:
        cdir = it["cdir"]
        nat = Chem.MolFromMolFile(str(cdir / "ligand_native.sdf"), removeHs=True, sanitize=True)
        if nat is None:
            nat = Chem.MolFromPDBFile(str(cdir / "ligand_native.pdb"), removeHs=True, sanitize=True)
        conf = nat.GetConformer()
        n_heavy = nat.GetNumHeavyAtoms()
        ref_xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_heavy)], dtype=float)
        autos = helpers["get_symmetry_automorphisms"](nat)
        p2n, _ = helpers["build_pdbqt_to_native_map"](nat, (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8"))
        rec_xyz, rec_vdw = helpers["parse_rec_heavy"](cdir / it["rec_name"])
        lig_vdw = np.array([helpers["VDW_MAP"].get(nat.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(n_heavy)], dtype=float)
        models = helpers["split_pdbqt_models"](it["pose_path"])
        coords0 = helpers["parse_pdbqt_heavy_coords"](models[0][1].splitlines(), p2n, n_heavy)
        rmsd0 = compute_rmsd_coords(ref_xyz, autos, coords0)
        pb0 = helpers["check_posebusters_validity"](nat, coords0, rec_xyz, rec_vdw, lig_vdw)
        # Strip conformer before optimization to guarantee zero reference leakage
        nat_no_conf = Chem.Mol(nat)
        nat_no_conf.RemoveAllConformers()
        loaded.append({
            **it,
            "nat": nat_no_conf,
            "ref_xyz": ref_xyz,
            "autos": autos,
            "rec_xyz": rec_xyz,
            "rec_vdw": rec_vdw,
            "lig_vdw": lig_vdw,
            "coords0": coords0,
            "rmsd0": rmsd0,
            "pb0": pb0,
        })
    return loaded


def eval_config_on_loaded(
    loaded: list[dict[str, Any]],
    k_tether: float,
    w_rep: float,
    mode: str,
    helpers: dict[str, Any],
    out_csv: Path | None = None,
) -> dict[str, Any]:
    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        new_xyz, dt_ms, post_pb, did_opt = optimize_pose_softcore_mmff(
            item["nat"], item["coords0"], item["rec_xyz"], item["rec_vdw"], item["lig_vdw"],
            helpers["check_posebusters_validity"], k_tether=k_tether, w_rep=w_rep, mode=mode,
        )
        new_rmsd = compute_rmsd_coords(item["ref_xyz"], item["autos"], new_xyz)
        t1_0 = int(item["rmsd0"] <= 2.0)
        t1_1 = int(new_rmsd <= 2.0)
        pb0_ok = int(item["pb0"]["pb_valid"])
        pb1_ok = int(post_pb["pb_valid"])
        return {
            "complex_id": item["cid"],
            "stratum": item["stratum"],
            "did_opt": int(did_opt),
            "v4_s1_rmsd": round(item["rmsd0"], 3),
            "v8a_rmsd": round(new_rmsd, 3),
            "v4_s1_top1_2A": t1_0,
            "v8a_top1_2A": t1_1,
            "v4_s1_pb_valid": pb0_ok,
            "v8a_pb_valid": pb1_ok,
            "v4_s1_pb_valid_2A": int(t1_0 and pb0_ok),
            "v8a_pb_valid_2A": int(t1_1 and pb1_ok),
            "opt_time_ms": round(dt_ms, 2),
            "total_time_ms": round(item["base_time_ms"] + dt_ms, 1),
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_run_one, loaded))

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    n = len(rows)
    b_t1 = [r["v4_s1_top1_2A"] for r in rows]
    a_t1 = [r["v8a_top1_2A"] for r in rows]
    b_pb = [r["v4_s1_pb_valid"] for r in rows]
    a_pb = [r["v8a_pb_valid"] for r in rows]
    b_p2 = [r["v4_s1_pb_valid_2A"] for r in rows]
    a_p2 = [r["v8a_pb_valid_2A"] for r in rows]
    b_rm = [r["v4_s1_rmsd"] for r in rows]
    a_rm = [r["v8a_rmsd"] for r in rows]

    t1_m, t1_lo, t1_hi = helpers["bootstrap_ci"]([100.0 * x for x in a_t1])
    p2_m, p2_lo, p2_hi = helpers["bootstrap_ci"]([100.0 * x for x in a_p2])
    rm_m, rm_lo, rm_hi = helpers["bootstrap_ci"](a_rm, stat_fn=np.median)
    return {
        "n": n,
        "params": {"k_tether": k_tether, "w_rep": w_rep, "mode": mode},
        "v4_s1_top1_2A_pct": round(100.0 * sum(b_t1) / n, 1),
        "v8a_top1_2A_pct": round(t1_m, 1),
        "v8a_top1_ci95": [round(t1_lo, 1), round(t1_hi, 1)],
        "v4_s1_pb_valid_pct": round(100.0 * sum(b_pb) / n, 1),
        "v8a_pb_valid_pct": round(100.0 * sum(a_pb) / n, 1),
        "v4_s1_pb_valid_2A_pct": round(100.0 * sum(b_p2) / n, 1),
        "v8a_pb_valid_2A_pct": round(p2_m, 1),
        "v8a_pb_valid_2A_ci95": [round(p2_lo, 1), round(p2_hi, 1)],
        "v4_s1_rmsd_median": round(float(np.median(b_rm)), 3),
        "v8a_rmsd_median": round(rm_m, 3),
        "v8a_rmsd_ci95": [round(rm_lo, 3), round(rm_hi, 3)],
        "opt_triggered_n": sum(r["did_opt"] for r in rows),
        "opt_time_mean_ms": round(float(np.mean([r["opt_time_ms"] for r in rows])), 2),
        "total_time_median_ms": round(float(np.median([r["total_time_ms"] for r in rows])), 1),
        "mcnemar_top1": helpers["mcnemar_exact"](b_t1, a_t1),
        "mcnemar_pb_valid": helpers["mcnemar_exact"](b_pb, a_pb),
        "mcnemar_pb_valid_2A": helpers["mcnemar_exact"](b_p2, a_p2),
        "wilcoxon_rmsd_p": round(helpers["wilcoxon_p"](b_rm, a_rm), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/home/euzebiogb/vina_kb_work")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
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

    print("[V8a Calibration] Loading Bank 4 (N=50)...", flush=True)
    bank4_items = load_cohort_items("bank4", work_dir, helpers)
    grid = [
        (5.0, 40.0, "triggered"),
        (10.0, 50.0, "triggered"),
        (3.0, 40.0, "triggered"),
        (8.0, 40.0, "polish_all"),
        (12.0, 60.0, "polish_all"),
    ]
    cal_results = []
    for kt, wr, md in grid:
        r = eval_config_on_loaded(bank4_items, kt, wr, md, helpers)
        cal_results.append(r)
        print(f"  Bank4 (k={kt}, w={wr}, mode={md}): PB_2A={r['v4_s1_pb_valid_2A_pct']}->{r['v8a_pb_valid_2A_pct']}%, Top1={r['v4_s1_top1_2A_pct']}->{r['v8a_top1_2A_pct']}%, opt_ms={r['opt_time_mean_ms']}", flush=True)

    # Select best strictly on Bank 4: max PB-Valid&2A, then Top1, then PB-Valid, then lowest opt time
    best_cal = max(
        cal_results,
        key=lambda x: (x["v8a_pb_valid_2A_pct"], x["v8a_top1_2A_pct"], x["v8a_pb_valid_pct"], -x["opt_time_mean_ms"]),
    )
    bp = best_cal["params"]
    print(f"[V8a Selected on Bank 4] {bp}", flush=True)

    # Frozen blind evaluation on PoseBusters (227) and Bank 2-40 (40)
    pb_items = load_cohort_items("posebusters", work_dir, helpers)
    pb_res = eval_config_on_loaded(pb_items, bp["k_tether"], bp["w_rep"], bp["mode"], helpers, out_dir / "v8a_posebusters.csv")

    b2_items = load_cohort_items("bank2_40", work_dir, helpers)
    b2_res = eval_config_on_loaded(b2_items, bp["k_tether"], bp["w_rep"], bp["mode"], helpers, out_dir / "v8a_bank2_40.csv")

    # Also write Bank 4 best CSV for completeness
    eval_config_on_loaded(bank4_items, bp["k_tether"], bp["w_rep"], bp["mode"], helpers, out_dir / "v8a_bank4.csv")

    summary = {
        "stage": "V8a (Post-Docking 2-Stage Soft-Core -> MMFF94s)",
        "bank4_calibration_grid": cal_results,
        "selected_params": bp,
        "bank4_best": best_cal,
        "posebusters_blind": pb_res,
        "bank2_40_blind": b2_res,
    }
    (out_dir / "v8a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[V8a Blind PoseBusters]", json.dumps(pb_res, indent=2), flush=True)
    print("[V8a Blind Bank 2-40]", json.dumps(b2_res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
