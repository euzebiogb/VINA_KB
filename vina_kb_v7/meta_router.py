"""Production V7 Instance-Specific Algorithm Selector & 'Intractable-Case' Conformal Abstainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

import joblib
import numpy as np

from extract_v7_features import (
    extract_coupling_features,
    extract_ligand_features,
    extract_pocket_features,
    extract_stage1_features,
)


DEFAULT_MODEL = Path(__file__).resolve().parent / "v7_router_model.joblib"


def build_solver_cli_flags(weights_file: str) -> dict[str, tuple[list[str], int]]:
    v4_base = (
        f"--map_elites --svgd_search --cma_mutate --dro_bfactor 1.0 "
        f"--hf_rescore --hf_weights {weights_file}"
    )
    return {
        "v0": ([], 8),
        "v4_s1": (shlex.split(v4_base), 4),
        "v4b": (shlex.split(f"{v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 16"), 8),
        "v6a": (shlex.split(f"--gpu_grid {v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 24 --hf_refine_torsions 4"), 8),
        "v6b": (shlex.split(f"--gpu_grid {v4_base} --hf_refine --hf_refine_top 5 --hf_refine_evals 24 --hf_refine_torsions 4 --lse_ensemble --lse_beta 2.5 --soft_cap 25.0 --lrt_relax"), 8),
    }


def predict_instance(
    bundle: dict[str, Any],
    features: dict[str, float],
    mode: str = "V7-Pre",
    target: str = "top1_2A",
    alpha: str = "alpha_0.15",
    lambda_time: float | None = None,
) -> dict[str, Any]:
    spec = bundle[target][mode]
    fcols: list[str] = spec["feature_cols"]
    x = np.array([[float(features.get(c, np.nan)) for c in fcols]], dtype=float)
    solvers: list[str] = bundle["solvers"]
    norm_t: dict[str, float] = bundle["norm_time"]
    lam = spec["lambda_time"] if lambda_time is None else float(lambda_time)

    probs = {s: float(spec["models"][s].predict_proba(x)[0, 1]) for s in solvers}
    p_solv_dir = float(spec["models"]["solv_direct"].predict_proba(x)[0, 1])
    p_solv = 0.5 * p_solv_dir + 0.5 * max(probs.values())

    cal = spec["crc_cal"].get(alpha)
    tau = float(cal["tau_solv"]) if cal else 0.50
    abstained = bool(p_solv < tau)

    utilities = {s: probs[s] - lam * norm_t[s] for s in solvers}
    chosen = max(solvers, key=lambda s: utilities[s])

    return {
        "mode": mode,
        "target": target,
        "alpha": alpha,
        "tau_solv": tau,
        "p_solvable": round(p_solv, 4),
        "intractable_risk": round(1.0 - p_solv, 4),
        "abstained_caso_intractable": abstained,
        "decision": "ABSTAIN_INTRACTABLE" if abstained else f"ROUTE_{chosen.upper()}",
        "chosen_solver": chosen,
        "per_solver_prob": {s: round(probs[s], 4) for s in solvers},
        "per_solver_utility": {s: round(utilities[s], 4) for s in solvers},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Route a receptor/ligand pair via Vina-KB V7 Meta-Router.")
    parser.add_argument("--complex_dir", required=True, help="Directory with receptor.pdb, receptor.pdbqt, ligand_native.sdf/pdb, ligand_native.pdbqt, box.json")
    parser.add_argument("--mode", choices=["pre", "online"], default="pre")
    parser.add_argument("--target", choices=["top1_2A", "pb_valid_2A"], default="top1_2A")
    parser.add_argument("--alpha", default="alpha_0.15", help="Calibrated CRC level (alpha_0.10..alpha_0.25)")
    parser.add_argument("--model_path", default=str(DEFAULT_MODEL))
    parser.add_argument("--s1_pose", default="", help="Optional existing V4_S1 pose PDBQT for online mode")
    parser.add_argument("--execute", action="store_true", help="Actually execute Vina for the routed solver (if not abstained)")
    parser.add_argument("--vina_bin", default="/home/euzebiogb/vina_kb_work/vina_src/build/linux/release/vina")
    parser.add_argument("--weights_file", default="/home/euzebiogb/vina_kb_work/v21_weights.txt")
    parser.add_argument("--out_pose", default="", help="Output pose path when --execute is set")
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()

    cdir = Path(args.complex_dir).resolve()
    rec_pdb = cdir / ("alt_receptor_aligned.pdb" if (cdir / "alt_receptor_aligned.pdb").exists() else "receptor.pdb")
    rec_pdbqt = cdir / ("alt_receptor_aligned.pdbqt" if (cdir / "alt_receptor_aligned.pdbqt").exists() else "receptor.pdbqt")
    box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))

    pkt = extract_pocket_features(rec_pdb, box)
    lig = extract_ligand_features(cdir)
    feats = {}
    feats.update(pkt)
    feats.update(lig)
    feats.update(extract_coupling_features(pkt, lig))

    mode_key = "V7-Pre"
    if args.mode == "online":
        mode_key = "V7-Online"
        s1_path = Path(args.s1_pose).resolve() if args.s1_pose else (cdir / "docked_v4_s1.pdbqt")
        if not s1_path.exists():
            # Run fast Stage-1 V4_S1 probe automatically
            flags, exh = build_solver_cli_flags(args.weights_file)["v4_s1"]
            cmd = [
                args.vina_bin, "--receptor", str(rec_pdbqt), "--ligand", str(cdir / "ligand_native.pdbqt"),
                "--center_x", str(box["center_x"]), "--center_y", str(box["center_y"]), "--center_z", str(box["center_z"]),
                "--size_x", str(box["size_x"]), "--size_y", str(box["size_y"]), "--size_z", str(box["size_z"]),
                "--exhaustiveness", str(exh), "--num_modes", "9", "--cpu", str(args.cpu), "--seed", "42",
                "--out", str(s1_path),
            ] + flags
            subprocess.run(cmd, check=True)
        # Lazy import to share model parser & VdW map
        sys.path.insert(0, "/home/euzebiogb/vina_kb_work/scripts")
        from run_benchmark_v0 import split_pdbqt_models
        from run_posebusters_v6 import VDW_MAP
        feats.update(extract_stage1_features(s1_path, rec_pdb, lig["lig_heavy_atoms"], split_pdbqt_models, VDW_MAP))

    bundle = joblib.load(args.model_path)
    res = predict_instance(bundle, feats, mode=mode_key, target=args.target, alpha=args.alpha)

    if args.execute and not res["abstained_caso_intractable"]:
        chosen = res["chosen_solver"]
        out_pose = Path(args.out_pose).resolve() if args.out_pose else (cdir / f"docked_v7_{chosen}.pdbqt")
        if args.mode == "online" and chosen == "v4_s1" and args.s1_pose:
            res["executed_pose"] = str(args.s1_pose)
        else:
            flags, exh = build_solver_cli_flags(args.weights_file)[chosen]
            cmd = [
                args.vina_bin, "--receptor", str(rec_pdbqt), "--ligand", str(cdir / "ligand_native.pdbqt"),
                "--center_x", str(box["center_x"]), "--center_y", str(box["center_y"]), "--center_z", str(box["center_z"]),
                "--size_x", str(box["size_x"]), "--size_y", str(box["size_y"]), "--size_z", str(box["size_z"]),
                "--exhaustiveness", str(exh), "--num_modes", "9", "--cpu", str(args.cpu), "--seed", "42",
                "--out", str(out_pose),
            ] + flags
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True)
            res["executed_pose"] = str(out_pose)
            res["execution_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
