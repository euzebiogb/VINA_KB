"""Prepare 45 pre-2020 complexes, generate V0 decoy poses in WSL2, and train monotonic V2 weights."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize

ROOT_DIR = Path(__file__).resolve().parents[1]
if (ROOT_DIR / "benchmark" / "scripts").exists():
    sys.path.insert(0, str(ROOT_DIR))
    from benchmark.scripts.curate_bank1 import PROTEIN_RESNAMES, find_pdb_file, parse_pdb_xyz, read_pdb_text
    from benchmark.scripts.run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
        parse_pdbqt_heavy_xyz,
        split_pdbqt_models,
    )
    from vina_kb_v2.hf_scoring import (
        FEATURE_NAMES,
        build_ligand_topology,
        build_receptor_context,
        evaluate_hf_features,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
        parse_pdbqt_heavy_xyz,
        split_pdbqt_models,
    )
    from hf_scoring import (
        FEATURE_NAMES,
        build_ligand_topology,
        build_receptor_context,
        evaluate_hf_features,
    )


def cmd_prepare(args: argparse.Namespace) -> int:
    manifest = list(csv.DictReader(Path(args.train_manifest).open(encoding="utf-8")))
    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.work_dir).resolve()
    croot = out_dir / "complexes"
    croot.mkdir(parents=True, exist_ok=True)

    kept_rows = []
    for item in manifest:
        if len(kept_rows) >= args.max_complexes:
            break
        pdb_id = item["pdb_id"]
        pf = find_pdb_file(raw_dir, pdb_id)
        if pf is None:
            continue
        lines = read_pdb_text(pf).splitlines()
        rec_lines, lig_groups = [], {}
        for ln in lines:
            rt = ln[:6].strip()
            if rt in ("MODEL", "ENDMDL") and rec_lines:
                break
            if rt == "ATOM" and ln[16:17] in (" ", "A", ""):
                elem = ln[76:78].strip() if len(ln) >= 78 else ""
                if elem in {"H", "D"}:
                    continue
                if ln[17:20].strip() not in PROTEIN_RESNAMES:
                    continue
                rec_lines.append(ln[:16] + " " + ln[17:])
            elif rt == "HETATM" and ln[17:20].strip() == item["comp_id"] and ln[16:17] in (" ", "A", ""):
                elem = ln[76:78].strip() if len(ln) >= 78 else ""
                if elem in {"H", "D"}:
                    continue
                lig_groups.setdefault((ln[21:22], ln[22:27].strip()), []).append(ln[:16] + " " + ln[17:])

        if not rec_lines or not lig_groups:
            continue
        tmpl = Chem.RemoveHs(Chem.MolFromSmiles(item["smiles"]))
        exp_h = tmpl.GetNumHeavyAtoms()
        rec_arr = np.vstack([parse_pdb_xyz(l) for l in rec_lines])
        for _, llines in sorted(lig_groups.items(), key=lambda kv: -len(kv[1])):
            if len(llines) != exp_h:
                continue
            raw_lig = Chem.MolFromPDBBlock("\n".join(llines) + "\nEND\n", sanitize=False, removeHs=False)
            if raw_lig is None:
                continue
            try:
                lig_mol = AllChem.AssignBondOrdersFromTemplate(tmpl, raw_lig)
                Chem.SanitizeMol(lig_mol)
            except Exception:
                continue
            l_arr = np.vstack([parse_pdb_xyz(l) for l in llines])
            if float(np.min(np.sqrt(np.sum((rec_arr[:, None, :] - l_arr[None, :, :]) ** 2, axis=2)))) < 1.85:
                continue
            ctr = np.mean(l_arr, axis=0)
            spans = np.max(l_arr, axis=0) - np.min(l_arr, axis=0)
            bsz = np.maximum(20.0, spans + 8.0)

            cdir = croot / pdb_id
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "receptor.pdb").write_text("\n".join(rec_lines) + "\nEND\n", encoding="utf-8")
            w = Chem.SDWriter(str(cdir / "ligand_native.sdf"))
            lig_mol.SetProp("_Name", f"{pdb_id}_{item['comp_id']}")
            w.write(lig_mol)
            w.close()
            box = {
                "center_x": round(float(ctr[0]), 3),
                "center_y": round(float(ctr[1]), 3),
                "center_z": round(float(ctr[2]), 3),
                "size_x": round(float(bsz[0]), 2),
                "size_y": round(float(bsz[1]), 2),
                "size_z": round(float(bsz[2]), 2),
            }
            (cdir / "box.json").write_text(json.dumps(box, indent=2), encoding="utf-8")
            kept_rows.append(item)
            break

    with (out_dir / "pre2020_v2_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(kept_rows[0].keys()))
        wr.writeheader()
        wr.writerows(kept_rows)
    print(f"Prepared {len(kept_rows)} pre-2020 complexes in {out_dir}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir).resolve()
    poses_dir = Path(args.poses_dir).resolve()
    manifest_path = Path(args.manifest) if args.manifest else (work_dir / "pre2020_v2_manifest.csv")
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))

    # Collect per-complex feature matrices: X_c (N_poses, 10) [e_vina, 9 feats], rmsd_c (N_poses,)
    complex_records = []
    for row in rows:
        pdb_id = row["pdb_id"]
        cdir = work_dir / "complexes" / pdb_id
        docked_pdbqt = poses_dir / pdb_id / f"docked_{args.pose_tag}.pdbqt"
        if not docked_pdbqt.exists():
            continue
        box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))
        rec_ctx = build_receptor_context(cdir / "receptor.pdb", box)
        lig_topo = build_ligand_topology(cdir / "ligand_native.sdf")
        nat_mol = Chem.RemoveHs(Chem.SDMolSupplier(str(cdir / "ligand_native.sdf"), removeHs=False)[0])
        ref_xyz = nat_mol.GetConformer().GetPositions()
        automorphisms = get_symmetry_automorphisms(nat_mol)
        lig_pdbqt_text = (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8")
        pdbqt_to_native, _ = build_pdbqt_to_native_map(nat_mol, lig_pdbqt_text)

        models = split_pdbqt_models(docked_pdbqt)
        if len(models) < 2:
            continue

        feats_list = []
        rmsds_list = []
        # Include crystal native pose + docked poses
        f_nat = evaluate_hf_features(rec_ctx, lig_topo, ref_xyz)
        feats_list.append([f_nat["e_vina"]] + [f_nat[k] for k in FEATURE_NAMES])
        rmsds_list.append(0.0)

        for sc, blk in models:
            pred_raw = parse_pdbqt_heavy_xyz(blk)
            pred_xyz = np.empty_like(ref_xyz)
            for p_idx, n_idx in enumerate(pdbqt_to_native):
                pred_xyz[n_idx] = pred_raw[p_idx]
            rmsd_val = compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, pdbqt_to_native, blk)
            # Evaluate features anchoring e_vina at Vina's score if desired, or consistent e_vina_vec
            f_pose = evaluate_hf_features(rec_ctx, lig_topo, pred_xyz)
            if sc is not None:
                f_pose["e_vina"] = sc
            feats_list.append([f_pose["e_vina"]] + [f_pose[k] for k in FEATURE_NAMES])
            rmsds_list.append(rmsd_val)

        complex_records.append({
            "pdb_id": pdb_id,
            "X": np.array(feats_list, dtype=np.float64),
            "rmsd": np.array(rmsds_list, dtype=np.float64),
        })

    print(f"Extracted V2 features for {len(complex_records)} pre-2020 complexes")

    # Build pairwise ranking tuples (good pose <= 2.0 A vs bad decoy >= 2.5 A) per complex
    def eval_cv(l2_reg: float):
        n_c = len(complex_records)
        folds = 5
        fold_top1_hits = 0
        fold_top3_hits = 0
        fold_rmsds = []
        fold_total = 0
        v0_hits = 0
        bounds = [
            (0.0, 0.0) if (args.drop_weak_hb and n == "e_weak_hb")
            else ((0.0, 0.25) if n == "e_weak_hb" else (0.0, 2.0))
            for n in FEATURE_NAMES
        ]
        for fold in range(folds):
            val_mask = [i % folds == fold for i in range(n_c)]
            train_recs = [c for i, c in enumerate(complex_records) if not val_mask[i]]
            val_recs = [c for i, c in enumerate(complex_records) if val_mask[i]]

            pairs = []
            for c in train_recs:
                X, rmsd = c["X"], c["rmsd"]
                goods = np.where(rmsd <= 2.0)[0]
                bads = np.where(rmsd >= 2.5)[0]
                for gi in goods:
                    for bi in bads:
                        # Weight crystal-vs-decoy slightly lower than docked-good-vs-decoy
                        w_pair = 0.5 if gi == 0 else 1.5
                        pairs.append((X[bi] - X[gi], w_pair))

            if not pairs:
                continue
            D = np.vstack([p[0] for p in pairs])  # (P, 10): bad - good
            W_p = np.array([p[1] for p in pairs], dtype=np.float64)
            W_p /= np.sum(W_p)

            def loss_and_grad(w: np.ndarray):
                # score = e_vina + sum w_k * feat_k  =>  margin = (e_vina_bad - e_vina_good) + (D[:, 1:] @ w)
                margin = D[:, 0] + D[:, 1:] @ w
                # Logistic ranking loss: log(1 + exp(-margin / tau)) with tau=1.0
                z = np.clip(-margin, -30.0, 30.0)
                ez = np.exp(z)
                loss = float(np.sum(W_p * np.log1p(ez))) + l2_reg * float(np.sum(w * w))
                prob = ez / (1.0 + ez)
                grad = -(D[:, 1:].T @ (W_p * prob)) + 2.0 * l2_reg * w
                return loss, grad

            res = minimize(
                loss_and_grad,
                np.full(len(FEATURE_NAMES), 0.15),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
            )
            w_fold = res.x
            for vc in val_recs:
                # Docked poses only (exclude index 0 native crystal!)
                Xd = vc["X"][1:]
                rd = vc["rmsd"][1:]
                scores = Xd[:, 0] + Xd[:, 1:] @ w_fold
                order = np.argsort(scores)
                fold_top1_hits += int(rd[order[0]] <= 2.0)
                fold_top3_hits += int(np.min(rd[order[:3]]) <= 2.0)
                fold_rmsds.append(float(rd[order[0]]))
                v0_hits += int(rd[0] <= 2.0)  # Vina mode 1 is index 0
                fold_total += 1
        med_rmsd = float(np.median(fold_rmsds)) if fold_rmsds else 99.0
        return (
            fold_top1_hits / max(1, fold_total),
            fold_top3_hits / max(1, fold_total),
            med_rmsd,
            v0_hits / max(1, fold_total),
        )

    best_reg, best_key = 0.05, (-1.0, -1.0, -99.0)
    best_cv, best_top3, best_med = 0.0, 0.0, 99.0
    for reg in (0.005, 0.02, 0.05, 0.15, 0.4, 1.0):
        cv_acc, cv_top3, cv_med, v0_acc = eval_cv(reg)
        print(
            f"  5-fold pre-2020 CV (l2={reg}): V2_Top1={100*cv_acc:.1f}% | "
            f"Top3={100*cv_top3:.1f}% | Med={cv_med:.3f}A vs V0_Top1={100*v0_acc:.1f}%"
        )
        key = (round(cv_acc, 6), round(cv_top3, 6), -cv_med)
        if key > best_key:
            best_key = key
            best_cv, best_top3, best_med = cv_acc, cv_top3, cv_med
            best_reg = reg

    # Final fit on all pre-2020 training complexes using best_reg
    pairs = []
    for c in complex_records:
        X, rmsd = c["X"], c["rmsd"]
        goods = np.where(rmsd <= 2.0)[0]
        bads = np.where(rmsd >= 2.5)[0]
        for gi in goods:
            for bi in bads:
                w_pair = 0.5 if gi == 0 else 1.5
                pairs.append((X[bi] - X[gi], w_pair))
    D = np.vstack([p[0] for p in pairs])
    W_p = np.array([p[1] for p in pairs], dtype=np.float64)
    W_p /= np.sum(W_p)

    def final_obj(w: np.ndarray):
        margin = D[:, 0] + D[:, 1:] @ w
        z = np.clip(-margin, -30.0, 30.0)
        ez = np.exp(z)
        loss = float(np.sum(W_p * np.log1p(ez))) + best_reg * float(np.sum(w * w))
        prob = ez / (1.0 + ez)
        grad = -(D[:, 1:].T @ (W_p * prob)) + 2.0 * best_reg * w
        return loss, grad

    bounds = [
        (0.0, 0.0) if (args.drop_weak_hb and n == "e_weak_hb")
        else ((0.0, 0.25) if n == "e_weak_hb" else (0.0, 2.0))
        for n in FEATURE_NAMES
    ]
    res = minimize(final_obj, np.full(len(FEATURE_NAMES), 0.15), jac=True, method="L-BFGS-B", bounds=bounds)
    weights_dict = {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, res.x)}
    out_obj = {
        "n_pre2020_complexes": len(complex_records),
        "best_l2_reg": best_reg,
        "cv_top1_pct": round(100.0 * best_cv, 1),
        "cv_top3_pct": round(100.0 * best_top3, 1),
        "cv_med_rmsd": round(best_med, 3),
        "weights": weights_dict,
    }
    Path(args.out_weights).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    if args.out_txt:
        txt_lines = [f"{k} {v}" for k, v in weights_dict.items()]
        Path(args.out_txt).write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    print("Saved V2 monotonic weights:", json.dumps(out_obj, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare")
    p1.add_argument("--train-manifest", required=True)
    p1.add_argument("--raw-dir", required=True)
    p1.add_argument("--work-dir", required=True)
    p1.add_argument("--max-complexes", type=int, default=45)
    p1.set_defaults(func=cmd_prepare)

    p2 = sub.add_parser("train")
    p2.add_argument("--work-dir", required=True)
    p2.add_argument("--poses-dir", required=True)
    p2.add_argument("--manifest", default="")
    p2.add_argument("--pose-tag", default="pre2020_v0")
    p2.add_argument("--out-weights", required=True)
    p2.add_argument("--out-txt", default="")
    p2.add_argument("--drop-weak-hb", action="store_true")
    p2.set_defaults(func=cmd_train)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
