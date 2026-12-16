"""Prepare PDBQT inputs and run Vanilla AutoDock Vina 1.1.2 (V0) Bank 1 benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
from typing import Any

import numpy as np
from rdkit import Chem

SCORE_LINE_RE = re.compile(r"REMARK VINA RESULT:\s+([-+]?\d+(?:\.\d+)?)\s+")


def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, float, str, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, dt_ms, proc.stdout, proc.stderr


def split_pdbqt_models(pdbqt_path: Path) -> list[tuple[float | None, str]]:
    text = pdbqt_path.read_text(encoding="utf-8", errors="replace")
    models: list[tuple[float | None, str]] = []
    if "MODEL " in text:
        blocks = text.split("MODEL ")
        for blk in blocks[1:]:
            end_idx = blk.find("ENDMDL")
            body = blk[:end_idx] if end_idx != -1 else blk
            lines = body.splitlines()
            body_no_num = "\n".join(lines[1:]) + "\n"
            m = SCORE_LINE_RE.search(body_no_num)
            score = float(m.group(1)) if m else None
            models.append((score, body_no_num))
    else:
        m = SCORE_LINE_RE.search(text)
        score = float(m.group(1)) if m else None
        models.append((score, text))
    return models


def parse_pdbqt_heavy_xyz(pdbqt_text: str) -> np.ndarray:
    coords: list[list[float]] = []
    for ln in pdbqt_text.splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            ad_type = ln[77:79].strip()
            elem = ln[76:78].strip() if len(ln) >= 78 else ""
            atom_name = ln[12:16].strip()
            if ad_type in {"H", "HD"} or elem in {"H", "D"} or atom_name.startswith("H"):
                continue
            coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return np.array(coords, dtype=float)


def build_pdbqt_to_native_map(native_heavy: Chem.Mol, native_pdbqt_text: str) -> tuple[list[int], float]:
    """Establish exact 1-to-1 atom index bijection between PDBQT heavy atoms and native SDF heavy atoms."""
    ref_xyz = native_heavy.GetConformer().GetPositions()
    pdbqt_xyz = parse_pdbqt_heavy_xyz(native_pdbqt_text)
    if len(pdbqt_xyz) != len(ref_xyz):
        raise RuntimeError(f"Heavy atom count mismatch: native={len(ref_xyz)} vs pdbqt={len(pdbqt_xyz)}")

    dists = np.sqrt(np.sum((pdbqt_xyz[:, None, :] - ref_xyz[None, :, :]) ** 2, axis=2))
    mapping = dists.argmin(axis=1).tolist()
    if len(set(mapping)) != len(ref_xyz):
        raise RuntimeError("Non-bijective coordinate mapping between native PDBQT and native SDF")
    max_err = float(np.max(dists[np.arange(len(mapping)), mapping]))
    return mapping, max_err


def get_symmetry_automorphisms(native_heavy: Chem.Mol) -> list[tuple[int, ...]]:
    """Compute heavy-atom graph automorphisms including resonance-equivalent terminal oxygens (COO-/NO2/SO2)."""
    rw = Chem.RWMol(native_heavy)
    # Normalize resonance oxygens (degree-1 O with 0 total Hs attached to C/N/S/P with another degree-1 O)
    for atom in rw.GetAtoms():
        oxy_neighbors = [
            nbr for nbr in atom.GetNeighbors()
            if nbr.GetSymbol() == "O" and nbr.GetDegree() == 1 and nbr.GetTotalNumHs() == 0
        ]
        if len(oxy_neighbors) >= 2:
            for o_atom in oxy_neighbors:
                o_atom.SetFormalCharge(0)
                b = rw.GetBondBetweenAtoms(atom.GetIdx(), o_atom.GetIdx())
                if b is not None:
                    b.SetBondType(Chem.BondType.AROMATIC)
    norm_mol = rw.GetMol()
    matches = norm_mol.GetSubstructMatches(norm_mol, uniquify=False)
    return list(matches) if matches else [tuple(range(native_heavy.GetNumAtoms()))]


def compute_inplace_symmetry_rmsd(
    ref_xyz: np.ndarray,
    automorphisms: list[tuple[int, ...]],
    pdbqt_to_native: list[int],
    pred_pdbqt_block: str,
) -> float:
    """Compute exact symmetry-corrected heavy-atom RMSD without coordinate alignment."""
    pred_xyz_raw = parse_pdbqt_heavy_xyz(pred_pdbqt_block)
    n_atoms = len(ref_xyz)
    if len(pred_xyz_raw) != n_atoms:
        raise RuntimeError(f"Pose atom count mismatch: expected {n_atoms}, got {len(pred_xyz_raw)}")

    # Reorder pred_xyz into native atom order
    pred_xyz = np.empty_like(ref_xyz)
    for p_idx, n_idx in enumerate(pdbqt_to_native):
        pred_xyz[n_idx] = pred_xyz_raw[p_idx]

    best_sq = float("inf")
    for aut in automorphisms:
        diff = pred_xyz - ref_xyz[list(aut)]
        sq = float(np.sum(diff * diff))
        if sq < best_sq:
            best_sq = sq
    return float(np.sqrt(best_sq / n_atoms))


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    top1 = [r["rmsd_top1"] for r in rows]
    top3 = [r["rmsd_best_top3"] for r in rows]
    top9 = [r["rmsd_best_top9"] for r in rows]
    drifts = [r["local_drift_rmsd"] for r in rows]
    t_redock = [r["redock_time_ms"] for r in rows]
    t_local = [r["local_time_ms"] for r in rows]
    n = len(rows)
    return {
        "n": n,
        "top1_success_2A_pct": round(100.0 * sum(1 for x in top1 if x <= 2.0) / n, 1),
        "top3_success_2A_pct": round(100.0 * sum(1 for x in top3 if x <= 2.0) / n, 1),
        "top9_success_2A_pct": round(100.0 * sum(1 for x in top9 if x <= 2.0) / n, 1),
        "rmsd_top1_median": round(statistics.median(top1), 3),
        "rmsd_top1_mean": round(statistics.mean(top1), 3),
        "local_drift_median": round(statistics.median(drifts), 3),
        "local_drift_mean": round(statistics.mean(drifts), 3),
        "redock_time_mean_ms": round(statistics.mean(t_redock), 1),
        "redock_time_median_ms": round(statistics.median(t_redock), 1),
        "local_time_mean_ms": round(statistics.mean(t_local), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank-dir", required=True)
    parser.add_argument("--vina-bin", required=True)
    parser.add_argument("--obabel-bin", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--exhaustiveness", type=int, default=8)
    parser.add_argument("--num-modes", type=int, default=9)
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bank_dir = Path(args.bank_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = list(csv.DictReader((bank_dir / "bank1_manifest.csv").open(encoding="utf-8")))
    results: list[dict[str, Any]] = []

    for idx, row in enumerate(manifest_rows, start=1):
        pdb_id = row["pdb_id"]
        cdir = bank_dir / "complexes" / pdb_id
        rec_pdb = cdir / "receptor.pdb"
        lig_sdf = cdir / "ligand_native.sdf"
        box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))

        rec_pdbqt = cdir / "receptor.pdbqt"
        lig_pdbqt = cdir / "ligand_native.pdbqt"

        if not rec_pdbqt.exists():
            rc, _, _, err = run_cmd(
                [args.obabel_bin, "-ipdb", str(rec_pdb), "-opdbqt", "-O", str(rec_pdbqt), "-xr", "-p", "7.4", "--partialcharge", "gasteiger"]
            )
            if rc != 0 or not rec_pdbqt.exists():
                raise RuntimeError(f"Receptor PDBQT failed for {pdb_id}: {err}")

        if not lig_pdbqt.exists():
            rc, _, _, err = run_cmd(
                [args.obabel_bin, "-isdf", str(lig_sdf), "-opdbqt", "-O", str(lig_pdbqt), "-p", "7.4", "--partialcharge", "gasteiger"]
            )
            if rc != 0 or not lig_pdbqt.exists():
                raise RuntimeError(f"Ligand PDBQT failed for {pdb_id}: {err}")

        native_mol = Chem.SDMolSupplier(str(lig_sdf), sanitize=True, removeHs=False)[0]
        native_heavy = Chem.RemoveHs(native_mol)
        ref_xyz = native_heavy.GetConformer().GetPositions()
        automorphisms = get_symmetry_automorphisms(native_heavy)
        lig_pdbqt_text = lig_pdbqt.read_text(encoding="utf-8")
        pdbqt_to_native, max_map_err = build_pdbqt_to_native_map(native_heavy, lig_pdbqt_text)
        if max_map_err > 0.02:
            raise RuntimeError(f"Coordinate mapping drift too high for {pdb_id}: {max_map_err:.4f} A")

        self_rmsd = compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, pdbqt_to_native, lig_pdbqt_text)
        if self_rmsd > 0.01:
            raise RuntimeError(f"Sanity self-RMSD too high for {pdb_id}: {self_rmsd:.4f} A")

        pose_dir = out_dir / "poses" / pdb_id
        pose_dir.mkdir(parents=True, exist_ok=True)
        docked_out = pose_dir / "docked_v0.pdbqt"
        docked_log = pose_dir / "redock_v0.log"
        local_out = pose_dir / "local_v0.pdbqt"
        local_log = pose_dir / "local_v0.log"

        base_vina_args = [
            args.vina_bin,
            "--receptor", str(rec_pdbqt),
            "--ligand", str(lig_pdbqt),
            "--center_x", str(box["center_x"]),
            "--center_y", str(box["center_y"]),
            "--center_z", str(box["center_z"]),
            "--size_x", str(box["size_x"]),
            "--size_y", str(box["size_y"]),
            "--size_z", str(box["size_z"]),
            "--seed", str(args.seed),
        ]

        rc, redock_ms, stdout_rd, stderr_rd = run_cmd(
            base_vina_args + [
                "--exhaustiveness", str(args.exhaustiveness),
                "--num_modes", str(args.num_modes),
                "--cpu", str(args.cpu),
                "--out", str(docked_out),
                "--log", str(docked_log),
            ]
        )
        if rc != 0:
            raise RuntimeError(f"Vina redock failed for {pdb_id}: {stderr_rd}\n{stdout_rd}")

        rc_loc, local_ms, stdout_loc, stderr_loc = run_cmd(
            base_vina_args + [
                "--local_only",
                "--cpu", "1",
                "--out", str(local_out),
                "--log", str(local_log),
            ]
        )
        if rc_loc != 0:
            raise RuntimeError(f"Vina local_only failed for {pdb_id}: {stderr_loc}\n{stdout_loc}")

        docked_models = split_pdbqt_models(docked_out)
        mode_rmsds: list[float] = []
        mode_scores: list[float] = []
        for sc, blk in docked_models:
            rmsd_val = compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, pdbqt_to_native, blk)
            mode_rmsds.append(rmsd_val)
            if sc is not None:
                mode_scores.append(sc)

        local_models = split_pdbqt_models(local_out)
        local_score = local_models[0][0] if local_models and local_models[0][0] is not None else float("nan")
        local_drift = compute_inplace_symmetry_rmsd(ref_xyz, automorphisms, pdbqt_to_native, local_models[0][1])

        rec = {
            "pdb_id": pdb_id,
            "comp_id": row["comp_id"],
            "stratum": row["stratum"],
            "rot_bonds": int(row["rot_bonds"]),
            "heavy_atoms": int(row["heavy_atoms"]),
            "halogens": int(row["halogens"]),
            "resolution": float(row["resolution"]),
            "pocket_bfactor_mean": float(row["pocket_bfactor_mean"]),
            "self_rmsd_check": round(self_rmsd, 5),
            "vina_top1_score": round(mode_scores[0], 3) if mode_scores else float("nan"),
            "rmsd_top1": round(mode_rmsds[0], 3),
            "rmsd_best_top3": round(min(mode_rmsds[:3]), 3),
            "rmsd_best_top9": round(min(mode_rmsds), 3),
            "success_top1_2A": int(mode_rmsds[0] <= 2.0),
            "success_top3_2A": int(min(mode_rmsds[:3]) <= 2.0),
            "local_only_score": round(local_score, 3),
            "local_drift_rmsd": round(local_drift, 3),
            "redock_time_ms": round(redock_ms, 1),
            "local_time_ms": round(local_ms, 1),
        }
        results.append(rec)
        print(
            f"[{idx:02d}/{len(manifest_rows)}] {pdb_id} ({row['stratum']:8s}, rot={row['rot_bonds']:2s}) | "
            f"Top1={rec['rmsd_top1']:.2f} A | Best3={rec['rmsd_best_top3']:.2f} A | "
            f"Drift={rec['local_drift_rmsd']:.2f} A | Score={rec['vina_top1_score']:.1f} | {rec['redock_time_ms']:.0f} ms",
            flush=True,
        )

    csv_path = out_dir / "v0_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    summary = {
        "engine": "AutoDock Vina 1.1.2 (V0 Vanilla Baseline)",
        "exhaustiveness": args.exhaustiveness,
        "num_modes": args.num_modes,
        "cpu_per_ligand": args.cpu,
        "seed": args.seed,
        "overall": summarize_group(results),
        "by_stratum": {
            s: summarize_group([r for r in results if r["stratum"] == s])
            for s in ("rigid", "medium", "flexible")
        },
    }
    (out_dir / "v0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ov = summary["overall"]
    lines = [
        "# Benchmark V0 — Vanilla AutoDock Vina 1.1.2 Baseline (Bank 1)\n\n",
        f"- **Complexes:** {ov['n']} (10 rigid, 10 medium, 10 flexible; all post-2021 RCSB)\n",
        f"- **Settings:** `exhaustiveness={args.exhaustiveness}`, `num_modes={args.num_modes}`, `cpu={args.cpu}`, `seed={args.seed}`\n",
        f"- **Top-1 Success (RMSD <= 2.0 A):** **{ov['top1_success_2A_pct']}%**\n",
        f"- **Top-3 Success (RMSD <= 2.0 A):** **{ov['top3_success_2A_pct']}%**\n",
        f"- **Top-9 Success (RMSD <= 2.0 A):** **{ov['top9_success_2A_pct']}%**\n",
        f"- **Top-1 RMSD:** median `{ov['rmsd_top1_median']} A`, mean `{ov['rmsd_top1_mean']} A`\n",
        f"- **Native-Pose Drift (`--local_only`):** median `{ov['local_drift_median']} A`, mean `{ov['local_drift_mean']} A`\n",
        f"- **Runtime:** mean `{ov['redock_time_mean_ms']} ms/lig`, median `{ov['redock_time_median_ms']} ms/lig` (`--local_only`: `{ov['local_time_mean_ms']} ms`)\n\n",
        "## Stratified Summary\n\n",
        "| Stratum | N | Top-1 <= 2A | Top-3 <= 2A | Top-9 <= 2A | Median Top-1 RMSD | Median Native Drift | Mean Time (ms) |\n",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    ]
    for s in ("rigid", "medium", "flexible"):
        st = summary["by_stratum"][s]
        lines.append(
            f"| `{s}` | {st['n']} | {st['top1_success_2A_pct']}% | {st['top3_success_2A_pct']}% | "
            f"{st['top9_success_2A_pct']}% | {st['rmsd_top1_median']} A | {st['local_drift_median']} A | {st['redock_time_mean_ms']} |\n"
        )

    lines.extend([
        "\n## Per-Complex Results\n\n",
        "| PDB | Lig | Stratum | RotB | Hal | B-fac | Top-1 Score | Top-1 RMSD | Top-3 RMSD | Drift RMSD | Time (ms) |\n",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    ])
    for r in results:
        lines.append(
            f"| `{r['pdb_id']}` | `{r['comp_id']}` | `{r['stratum']}` | {r['rot_bonds']} | {r['halogens']} | "
            f"{r['pocket_bfactor_mean']} | {r['vina_top1_score']} | {r['rmsd_top1']} A | "
            f"{r['rmsd_best_top3']} A | {r['local_drift_rmsd']} A | {r['redock_time_ms']} |\n"
        )

    (out_dir / "v0_report.md").write_text("".join(lines), encoding="utf-8")
    print("Saved V0 report to:", out_dir / "v0_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
