"""V5 Track 3B: ConfDock Atom-Specific Conformalized Quantile Regression (CQR) for Molecular Docking."""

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
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from benchmark.scripts.curate_bank1 import parse_pdb_bfactor, parse_pdb_xyz
from benchmark.scripts.run_benchmark_v0 import (
    build_pdbqt_to_native_map,
    get_symmetry_automorphisms,
    parse_pdbqt_heavy_xyz,
    split_pdbqt_models,
)
from vina_kb_v2.hf_scoring import (
    DONOR_XS,
    ACCEPTOR_XS,
    HYDROPHOBIC_XS,
    XS_VDW_RADII,
    build_ligand_topology,
    build_receptor_context,
    evaluate_hf_features,
)


def parse_pdb_heavy_with_bf(rec_pdb: Path) -> tuple[np.ndarray, np.ndarray]:
    coords, bfs = [], []
    for ln in rec_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ATOM  "):
            coords.append(parse_pdb_xyz(ln))
            bfs.append(parse_pdb_bfactor(ln))
    return np.vstack(coords), np.array(bfs, dtype=np.float64)


def best_automorphism_errors(
    pred_xyz: np.ndarray, ref_xyz: np.ndarray, automorphisms: list[tuple[int, ...]]
) -> np.ndarray:
    best_sq = float("inf")
    best_aut = automorphisms[0]
    for aut in automorphisms:
        sq = float(np.sum((pred_xyz - ref_xyz[list(aut)]) ** 2))
        if sq < best_sq:
            best_sq = sq
            best_aut = aut
    return np.linalg.norm(pred_xyz - ref_xyz[list(best_aut)], axis=1)


def extract_atom_features_for_split(
    manifest_path: Path,
    complex_root: Path,
    poses_dir: Path,
    pose_tag: str,
    is_bank2: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    feats_all, errs_all, sys_ids = [], [], []

    for s_idx, row in enumerate(rows):
        cid = row["pair_id"] if is_bank2 else row["pdb_id"]
        cdir = complex_root / cid
        pose_file = poses_dir / cid / f"docked_{pose_tag}.pdbqt"
        if not pose_file.exists():
            continue

        box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))
        rec_pdb = cdir / ("alt_receptor_aligned.pdb" if is_bank2 else "receptor.pdb")
        rec_ctx = build_receptor_context(rec_pdb, box)
        rec_all_xyz, rec_all_bf = parse_pdb_heavy_with_bf(rec_pdb)

        nat_mol = Chem.RemoveHs(Chem.SDMolSupplier(str(cdir / "ligand_native.sdf"), sanitize=True, removeHs=False)[0])
        ref_xyz = nat_mol.GetConformer().GetPositions()
        automorphisms = get_symmetry_automorphisms(nat_mol)
        p2n, _ = build_pdbqt_to_native_map(nat_mol, (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8"))
        lig_topo = build_ligand_topology(cdir / "ligand_native.sdf")

        models = split_pdbqt_models(pose_file)
        if not models:
            continue
        pose_xyzs = []
        pose_es = []
        for sc, blk in models:
            raw = parse_pdbqt_heavy_xyz(blk)
            xyz = np.empty_like(ref_xyz)
            for pi, ni in enumerate(p2n):
                xyz[ni] = raw[pi]
            pose_xyzs.append(xyz)
            pose_es.append(sc if sc is not None else 0.0)

        top1_xyz = pose_xyzs[0]
        errs = best_automorphism_errors(top1_xyz, ref_xyz, automorphisms)

        # Global features
        de12 = (pose_es[1] - pose_es[0]) if len(pose_es) > 1 else 2.0
        rot_bonds = float(row["rot_bonds"])
        hf_top1 = evaluate_hf_features(rec_ctx, lig_topo, top1_xyz)
        e_sink = hf_top1["e_sinkhorn"]

        # Ensemble Top-5 atom RMSF (aligned cleanly without assuming atom reordering needed)
        k_ens = min(5, len(pose_xyzs))
        if k_ens > 1:
            stack = np.stack(pose_xyzs[:k_ens], axis=0)
            rmsf = np.sqrt(np.mean(np.sum((stack - np.mean(stack, axis=0, keepdims=True)) ** 2, axis=2), axis=0))
        else:
            rmsf = np.zeros(len(top1_xyz))

        # Per-atom Vina energetic terms & contacts
        diff_rec = top1_xyz[None, :, :] - rec_ctx.xyz[:, None, :]
        dmat_rec = np.sqrt(np.sum(diff_rec * diff_rec, axis=2))
        diff_bf = top1_xyz[None, :, :] - rec_all_xyz[:, None, :]
        dmat_bf = np.sqrt(np.sum(diff_bf * diff_bf, axis=2))

        ctr = np.mean(top1_xyz, axis=0, keepdims=True)
        rad_g = max(1.0, float(np.sqrt(np.mean(np.sum((top1_xyz - ctr) ** 2, axis=1)))))
        dist_ctr = np.linalg.norm(top1_xyz - ctr, axis=1) / rad_g

        for v in range(nat_mol.GetNumAtoms()):
            atom = nat_mol.GetAtomWithIdx(v)
            sym = atom.GetSymbol()
            is_c = 1.0 if sym == "C" else 0.0
            is_n = 1.0 if sym == "N" else 0.0
            is_o = 1.0 if sym == "O" else 0.0
            is_sp = 1.0 if sym in ("S", "P") else 0.0
            is_hal = 1.0 if sym in ("F", "Cl", "Br", "I") else 0.0
            hdeg = float(atom.GetDegree())
            is_arom = 1.0 if atom.GetIsAromatic() else 0.0
            rot_adj = float(sum(1 for b in atom.GetBonds() if not b.IsInRing() and b.GetBondTypeAsDouble() == 1.0 and b.GetOtherAtom(atom).GetDegree() > 1))

            dv = dmat_rec[:, v]
            c4 = float(np.sum(dv <= 4.0))
            c6 = float(np.sum(dv <= 6.0))
            dmin = float(np.min(dv)) if len(dv) else 10.0

            # Per-atom Vina E and repulsion
            mask8 = (dv > 0.1) & (dv < 8.0)
            ev_atom, rep_atom = 0.0, 0.0
            if np.any(mask8):
                ri = dv[mask8]
                t1 = rec_ctx.xs[mask8]
                t2 = lig_topo.xs[v]
                d = ri - (XS_VDW_RADII[t1] + XS_VDW_RADII[t2])
                g1 = np.exp(-((d / 0.5) ** 2))
                g2 = np.exp(-(((d - 3.0) / 2.0) ** 2))
                rep = np.where(d < 0.0, d * d, 0.0)
                hyd = np.where(HYDROPHOBIC_XS[t1] & HYDROPHOBIC_XS[t2], np.clip(1.5 - d, 0.0, 1.0), 0.0)
                hb = np.where((DONOR_XS[t1] & ACCEPTOR_XS[t2]) | (DONOR_XS[t2] & ACCEPTOR_XS[t1]), np.clip(-d / 0.7, 0.0, 1.0), 0.0)
                ev_atom = float(np.sum(-0.035579 * g1 - 0.005156 * g2 + 0.840245 * rep - 0.035069 * hyd - 0.587439 * hb))
                rep_atom = float(np.sum(rep))

            bf_mask = dmat_bf[:, v] <= 6.0
            local_bf = float(np.mean(rec_all_bf[bf_mask])) if np.any(bf_mask) else 25.0

            fvec = [
                is_c, is_n, is_o, is_sp, is_hal, hdeg, is_arom, rot_adj,
                float(dist_ctr[v]), c4, c6, dmin, ev_atom, rep_atom, local_bf,
                float(rmsf[v]), de12, rot_bonds, e_sink,
            ]
            feats_all.append(fvec)
            errs_all.append(float(errs[v]))
            sys_ids.append(s_idx)

    return np.array(feats_all, dtype=np.float64), np.array(errs_all, dtype=np.float64), np.array(sys_ids, dtype=np.int32)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    lvl = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, lvl, method="higher"))


def system_cluster_quantile(scores: np.ndarray, sys_ids: np.ndarray, alpha: float) -> float:
    """Cluster-aware system-level conservative quantile (randomly/max-pooled per system for strict system exchangeability)."""
    uniq = np.unique(sys_ids)
    sys_means = np.array([np.quantile(scores[sys_ids == u], min(1.0, 1.0 - alpha * 0.5)) for u in uniq])
    return conformal_quantile(sys_means, alpha)


def eval_uq_split(
    errs: np.ndarray, q_raw: np.ndarray, eta_split: float, eta_cqr: float,
    edges: tuple[float, float], bin_etas: list[float],
) -> dict[str, Any]:
    cov_split = float(np.mean(errs <= eta_split))
    w_split = eta_split

    r_cqr = np.maximum(0.05, q_raw + eta_cqr)
    cov_cqr = float(np.mean(errs <= r_cqr))
    w_cqr = float(np.mean(r_cqr))

    # Bin-wise local CQR
    b_idx = np.digitize(q_raw, list(edges))
    r_local = np.array([max(0.05, q_raw[i] + bin_etas[b_idx[i]]) for i in range(len(q_raw))])
    cov_local = float(np.mean(errs <= r_local))
    w_local = float(np.mean(r_local))

    rho = float(spearmanr(q_raw, errs).statistic)
    return {
        "n_atoms": int(len(errs)),
        "spearman_q_vs_err": round(rho, 3),
        "uniform_split_cp": {
            "coverage_pct": round(100.0 * cov_split, 1),
            "mean_radius_A": round(w_split, 3),
        },
        "global_cqr": {
            "coverage_pct": round(100.0 * cov_cqr, 1),
            "mean_radius_A": round(w_cqr, 3),
            "width_reduction_vs_split_pct": round(100.0 * (w_split - w_cqr) / max(1e-6, w_split), 1),
        },
        "local_3bin_cqr": {
            "coverage_pct": round(100.0 * cov_local, 1),
            "mean_radius_A": round(w_local, 3),
            "width_reduction_vs_split_pct": round(100.0 * (w_split - w_local) / max(1e-6, w_split), 1),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--train-complexes", required=True)
    parser.add_argument("--train-poses", required=True)
    parser.add_argument("--train-tag", required=True)
    parser.add_argument("--cal-manifest", required=True)
    parser.add_argument("--cal-complexes", required=True)
    parser.add_argument("--cal-poses", required=True)
    parser.add_argument("--cal-tag", required=True)
    parser.add_argument("--b1-manifest", required=True)
    parser.add_argument("--b1-complexes", required=True)
    parser.add_argument("--b1-poses", required=True)
    parser.add_argument("--b1-tag", required=True)
    parser.add_argument("--b2-manifest", required=True)
    parser.add_argument("--b2-pairs", required=True)
    parser.add_argument("--b2-poses", required=True)
    parser.add_argument("--b2-tag", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    X_tr, e_tr, s_tr = extract_atom_features_for_split(
        Path(args.train_manifest), Path(args.train_complexes), Path(args.train_poses), args.train_tag, is_bank2=False
    )
    X_cal, e_cal, s_cal = extract_atom_features_for_split(
        Path(args.cal_manifest), Path(args.cal_complexes), Path(args.cal_poses), args.cal_tag, is_bank2=False
    )
    X_b1, e_b1, _ = extract_atom_features_for_split(
        Path(args.b1_manifest), Path(args.b1_complexes), Path(args.b1_poses), args.b1_tag, is_bank2=False
    )
    X_b2, e_b2, _ = extract_atom_features_for_split(
        Path(args.b2_manifest), Path(args.b2_pairs), Path(args.b2_poses), args.b2_tag, is_bank2=True
    )

    out_summary = {
        "n_train_atoms": int(len(e_tr)),
        "n_cal_atoms": int(len(e_cal)),
        "n_b1_atoms": int(len(e_b1)),
        "n_b2_atoms": int(len(e_b2)),
        "levels": {},
    }

    for alpha in (0.20, 0.10):
        mdl = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=1.0 - alpha,
            max_depth=4,
            max_iter=200,
            min_samples_leaf=25,
            l2_regularization=1.0,
            random_state=42,
        )
        mdl.fit(X_tr, e_tr)
        q_cal = np.maximum(0.05, mdl.predict(X_cal))
        q_b1 = np.maximum(0.05, mdl.predict(X_b1))
        q_b2 = np.maximum(0.05, mdl.predict(X_b2))

        eta_split = conformal_quantile(e_cal, alpha)
        nc_cqr = e_cal - q_cal
        eta_cqr = conformal_quantile(nc_cqr, alpha)

        # 3-bin width-stratified local calibration
        e1, e2 = float(np.quantile(q_cal, 1.0 / 3.0)), float(np.quantile(q_cal, 2.0 / 3.0))
        b_cal = np.digitize(q_cal, [e1, e2])
        bin_etas = [
            conformal_quantile(nc_cqr[b_cal == b], alpha) if int(np.sum(b_cal == b)) >= 10 else eta_cqr
            for b in range(3)
        ]

        out_summary["levels"][f"coverage_{int(100*(1-alpha))}pct"] = {
            "cal_eta_split_A": round(eta_split, 3),
            "cal_eta_global_cqr_A": round(eta_cqr, 3),
            "cal_bin_edges_A": [round(e1, 3), round(e2, 3)],
            "cal_bin_etas_A": [round(x, 3) for x in bin_etas],
            "bank4_cal": eval_uq_split(e_cal, q_cal, eta_split, eta_cqr, (e1, e2), bin_etas),
            "bank1_test": eval_uq_split(e_b1, q_b1, eta_split, eta_cqr, (e1, e2), bin_etas),
            "bank2_crossdock_test": eval_uq_split(e_b2, q_b2, eta_split, eta_cqr, (e1, e2), bin_etas),
        }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print("ConfDock UQ Summary:", json.dumps(out_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
