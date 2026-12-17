"""V8c: Backbone-Anchored 3D Statistical Rescorer (KORP-PL inspired, Zero-Leakage) + OpenMM 2-Stage Soft-Core Flex-Pocket Relaxation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem

from post_opt_softcore import compute_rmsd_coords, optimize_pose_softcore_mmff


RES_GROUP = {
    "ALA": 0, "VAL": 0, "LEU": 0, "ILE": 0, "MET": 0, "PRO": 0,  # Hydrophobic
    "PHE": 1, "TYR": 1, "TRP": 1, "HIS": 1,                        # Aromatic
    "SER": 2, "THR": 2, "ASN": 2, "GLN": 2, "CYS": 2, "GLY": 2,    # Polar/Small
    "ARG": 3, "LYS": 3,                                            # Pos
    "ASP": 4, "GLU": 4,                                            # Neg
}
LIG_SYM_GROUP = {"C": 0, "N": 1, "O": 2, "S": 3, "P": 3, "F": 4, "CL": 4, "BR": 4, "I": 4}
BACKBONE_SET = {"N", "CA", "C", "O", "OXT"}


def parse_backbone_frames(rec_pdb: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (ca_xyz [R,3], e2_vec [R,3], res_group [R]) strictly from protein N, CA, C backbone atoms."""
    res_atoms: dict[tuple[str, str, str], dict[str, np.ndarray]] = defaultdict(dict)
    for ln in rec_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith("ATOM"):
            continue
        an = ln[12:16].strip().upper()
        if an not in ("N", "CA", "C"):
            continue
        rn = ln[17:20].strip().upper()
        ch = ln[21:22]
        rs = ln[22:27].strip()
        try:
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
        except ValueError:
            continue
        res_atoms[(ch, rs, rn)][an] = xyz

    cas, e2s, groups = [], [], []
    for (_, _, rn), adict in res_atoms.items():
        if "N" not in adict or "CA" not in adict or "C" not in adict:
            continue
        n_xyz, ca_xyz, c_xyz = adict["N"], adict["CA"], adict["C"]
        v1 = ca_xyz - n_xyz
        n1 = np.linalg.norm(v1)
        v2 = c_xyz - ca_xyz
        e1 = v1 / max(n1, 1e-6)
        e3_raw = np.cross(e1, v2)
        n3 = np.linalg.norm(e3_raw)
        if n3 < 1e-6:
            e2 = np.array([0.0, 1.0, 0.0], dtype=float)
        else:
            e3 = e3_raw / n3
            e2 = np.cross(e3, e1)
        cas.append(ca_xyz)
        e2s.append(e2)
        groups.append(RES_GROUP.get(rn, 2))
    return np.asarray(cas, dtype=float), np.asarray(e2s, dtype=float), np.asarray(groups, dtype=int)


def lig_atom_groups(nat: Chem.Mol) -> np.ndarray:
    return np.array([LIG_SYM_GROUP.get(a.GetSymbol().upper(), 0) for a in nat.GetAtoms()], dtype=int)


def train_backbone_potential(work_dir: Path, helpers: dict[str, Any]) -> np.ndarray:
    """Train KORP-PL-inspired backbone-frame 3D log-odds tensor [5_res x 5_lig x 8_dist x 3_ang] on Train-Pre2020 ONLY."""
    tdir = work_dir / "train_v21"
    rows = list(csv.DictReader((tdir / "pre2020_v21_manifest.csv").open(encoding="utf-8")))
    nat_counts = np.zeros((5, 5, 8, 3), dtype=float)
    dec_counts = np.zeros((5, 5, 8, 3), dtype=float)

    def _accum(counts: np.ndarray, ca_xyz: np.ndarray, e2s: np.ndarray, rg: np.ndarray, lxyz: np.ndarray, lg: np.ndarray) -> None:
        if len(ca_xyz) == 0 or len(lxyz) == 0:
            return
        delta = lxyz[None, :, :] - ca_xyz[:, None, :]  # (R, L, 3)
        dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-10)
        mask = (dist >= 2.5) & (dist < 9.0)
        ri, li = np.where(mask)
        if len(ri) == 0:
            return
        d_val = dist[ri, li]
        dbin = np.clip(((d_val - 2.5) / (6.5 / 8.0)).astype(int), 0, 7)
        cos_t = np.sum((delta[ri, li] / d_val[:, None]) * e2s[ri], axis=1)
        abin = np.where(cos_t < -0.2, 0, np.where(cos_t < 0.3, 1, 2))
        np.add.at(counts, (rg[ri], lg[li], dbin, abin), 1.0)

    for r in rows:
        pid = r["pdb_id"]
        cdir = tdir / "complexes" / pid
        nat = Chem.MolFromMolFile(str(cdir / "ligand_native.sdf"), removeHs=True, sanitize=True)
        if nat is None:
            continue
        conf = nat.GetConformer()
        nh = nat.GetNumHeavyAtoms()
        ref_xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(nh)], dtype=float)
        lg = lig_atom_groups(nat)
        ca_xyz, e2s, rg = parse_backbone_frames(cdir / "receptor.pdb")
        _accum(nat_counts, ca_xyz, e2s, rg, ref_xyz, lg)

        # Decoys from V0 and V4_S1 on Train-Pre2020 with RMSD > 3.0 A
        autos = helpers["get_symmetry_automorphisms"](nat)
        p2n, _ = helpers["build_pdbqt_to_native_map"](nat, (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8"))
        for ppath in [
            tdir / "poses_v0" / pid / "docked_pre2020_v0.pdbqt",
            tdir / "poses_s1" / pid / "docked_S1_pre2020.pdbqt",
        ]:
            if not ppath.exists():
                continue
            for _, blk in helpers["split_pdbqt_models"](ppath):
                d_xyz = helpers["parse_pdbqt_heavy_coords"](blk.splitlines(), p2n, nh)
                if compute_rmsd_coords(ref_xyz, autos, d_xyz) > 3.0:
                    _accum(dec_counts, ca_xyz, e2s, rg, d_xyz, lg)

    p_nat = (nat_counts + 1.0) / (np.sum(nat_counts) + nat_counts.size)
    p_dec = (dec_counts + 1.0) / (np.sum(dec_counts) + dec_counts.size)
    E_bb = -np.log(p_nat / p_dec)
    print(f"[Train-Pre2020] Trained Backbone-Anchored 3D Potential: nat_contacts={int(nat_counts.sum())}, dec_contacts={int(dec_counts.sum())}", flush=True)
    return E_bb


def score_backbone_pose(E_bb: np.ndarray, ca_xyz: np.ndarray, e2s: np.ndarray, rg: np.ndarray, lxyz: np.ndarray, lg: np.ndarray) -> float:
    if len(ca_xyz) == 0 or len(lxyz) == 0:
        return 0.0
    delta = lxyz[None, :, :] - ca_xyz[:, None, :]
    dist = np.sqrt(np.sum(delta * delta, axis=2) + 1e-10)
    mask = (dist >= 2.5) & (dist < 9.0)
    ri, li = np.where(mask)
    if len(ri) == 0:
        return 0.0
    d_val = dist[ri, li]
    dbin = np.clip(((d_val - 2.5) / (6.5 / 8.0)).astype(int), 0, 7)
    cos_t = np.sum((delta[ri, li] / d_val[:, None]) * e2s[ri], axis=1)
    abin = np.where(cos_t < -0.2, 0, np.where(cos_t < 0.3, 1, 2))
    return float(np.sum(E_bb[rg[ri], lg[li], dbin, abin]))


def select_with_backbone_pool(
    pools: dict[str, list[tuple[float, np.ndarray]]],
    E_bb: np.ndarray,
    ca_xyz: np.ndarray,
    e2s: np.ndarray,
    rg: np.ndarray,
    lg: np.ndarray,
    w_bb: float,
    pool_mode: str = "multi_pool",
    w_cons: float = 1.0,
    w_rank: float = 0.12,
    sigma: float = 1.5,
) -> tuple[np.ndarray, str]:
    prior = {"v4_s1": 0.25, "vinardo": 0.10, "vinardo_soft": 0.0}
    engines = ["v4_s1"] if pool_mode == "s1_only" else list(pools.keys())
    cands = []
    for e_i in engines:
        for r_i, (_, xyz_i) in enumerate(pools[e_i][:12]):
            supp = 0.0
            if pool_mode == "multi_pool":
                for e_j in engines:
                    if e_j == e_i or not pools[e_j]:
                        continue
                    min_d = min(float(np.sqrt(np.mean(np.sum((xyz_i - xyz_j) ** 2, axis=1)))) for _, xyz_j in pools[e_j][:12])
                    supp += float(np.exp(-(min_d * min_d) / (2.0 * sigma * sigma)))
            eb = score_backbone_pose(E_bb, ca_xyz, e2s, rg, xyz_i, lg)
            cands.append((xyz_i, f"{e_i}#r{r_i+1}", supp, float(r_i), eb, prior.get(e_i, 0.0)))
    eb_vals = np.array([c[4] for c in cands], dtype=float)
    eb_std = max(float(np.std(eb_vals)), 1.0)
    eb_mean = float(np.mean(eb_vals))
    best_sc = -1e9
    best_xyz, best_src = cands[0][0], cands[0][1]
    for xyz, src, supp, rank_i, eb, pr in cands:
        z_eb = (eb - eb_mean) / eb_std  # more negative = better!
        sc = (w_cons * supp if pool_mode == "multi_pool" else 0.0) - w_rank * rank_i - w_bb * z_eb + pr
        if sc > best_sc:
            best_sc = sc
            best_xyz = xyz
            best_src = src
    return best_xyz, best_src


def openmm_softcore_flex_relax(
    rec_pdb: Path,
    nat_no_conf: Chem.Mol,
    docked_heavy_xyz: np.ndarray,
    vdw_map: dict[Any, float],
    check_pb_fn: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, bool], float, bool]:
    """OpenMM 8.6.0 2-Stage Soft-Core -> Physical Amber ff14SB + OpenFF 2.1.0 flex-pocket relaxation.
    Returns (new_lig_heavy_xyz, new_rec_heavy_xyz, new_rec_vdw, pb_dict, dt_ms, openmm_ok).
    """
    t0 = time.perf_counter()
    try:
        import openmm as mm
        import openmm.app as app
        import openmm.unit as unit
        from openmmforcefields.generators import SystemGenerator
        from openff.toolkit.topology import Molecule
        from pdbfixer import PDBFixer

        n_heavy = nat_no_conf.GetNumHeavyAtoms()
        mol = Chem.Mol(nat_no_conf)
        mol.RemoveAllConformers()
        conf = Chem.Conformer(n_heavy)
        for i in range(n_heavy):
            conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(docked_heavy_xyz[i, 0]), float(docked_heavy_xyz[i, 1]), float(docked_heavy_xyz[i, 2])))
        mol.AddConformer(conf, assignId=True)
        mol_h = Chem.AddHs(mol, addCoords=True)
        heavy_idx_rd = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]

        off_mol = Molecule.from_rdkit(mol_h, allow_undefined_stereo=True)
        try:
            off_mol.assign_partial_charges(partial_charge_method="mmff94")
        except Exception:
            off_mol.assign_partial_charges(partial_charge_method="gasteiger")

        fixer = PDBFixer(filename=str(rec_pdb))
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.4)

        sys_gen = SystemGenerator(
            forcefields=["amber/ff14SB.xml"],
            small_molecule_forcefield="openff-2.1.0",
            molecules=[off_mol],
            forcefield_kwargs={"constraints": None},
            nonperiodic_forcefield_kwargs={"nonbondedMethod": app.CutoffNonPeriodic, "nonbondedCutoff": 1.0 * unit.nanometer},
        )
        modeller = app.Modeller(fixer.topology, fixer.positions)
        n_rec_atoms = modeller.topology.getNumAtoms()
        modeller.add(off_mol.to_topology().to_openmm(), off_mol.conformers[0].to_openmm())
        system = sys_gen.create_system(modeller.topology)

        pos_nm = np.array([[float(p[0]), float(p[1]), float(p[2])] for p in modeller.positions.value_in_unit(unit.nanometer)], dtype=float)
        lig_start = n_rec_atoms
        lig_xyz_nm = pos_nm[lig_start:]
        rec_xyz_nm = pos_nm[:n_rec_atoms]

        # Pocket sidechains within 5.5 A (0.55 nm) of docked pose stay FREE; backbone tethered; distant atoms FROZEN (mass=0)
        dmat_nm = np.sqrt(np.sum((rec_xyz_nm[:, None, :] - lig_xyz_nm[None, :, :]) ** 2, axis=2))
        min_d_nm = np.min(dmat_nm, axis=1)
        near_res_ids = set()
        atoms_list = list(modeller.topology.atoms())
        for idx_a in np.where(min_d_nm <= 0.55)[0]:
            near_res_ids.add(atoms_list[idx_a].residue.index)

        restraint_bb = mm.CustomExternalForce("k_bb*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint_bb.addGlobalParameter("k_bb", 2500.0)
        restraint_bb.addPerParticleParameter("x0")
        restraint_bb.addPerParticleParameter("y0")
        restraint_bb.addPerParticleParameter("z0")

        restraint_lig = mm.CustomExternalForce("k_lig*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint_lig.addGlobalParameter("k_lig", 800.0)
        restraint_lig.addPerParticleParameter("x0")
        restraint_lig.addPerParticleParameter("y0")
        restraint_lig.addPerParticleParameter("z0")

        lig_indices_set = set(range(lig_start, modeller.topology.getNumAtoms()))
        orig_nb_params = {}
        nb_force = None
        for f in system.getForces():
            if isinstance(f, mm.NonbondedForce):
                nb_force = f
                break

        for i in range(n_rec_atoms):
            a = atoms_list[i]
            if a.residue.index not in near_res_ids:
                system.setParticleMass(i, 0.0)
            elif a.name in BACKBONE_SET:
                restraint_bb.addParticle(i, [pos_nm[i, 0], pos_nm[i, 1], pos_nm[i, 2]])
            elif nb_force is not None:
                q, sig, eps = nb_force.getParticleParameters(i)
                orig_nb_params[i] = (q, sig, eps)

        for i in lig_indices_set:
            if nb_force is not None:
                q, sig, eps = nb_force.getParticleParameters(i)
                orig_nb_params[i] = (q, sig, eps)
            restraint_lig.addParticle(i, [pos_nm[i, 0], pos_nm[i, 1], pos_nm[i, 2]])
        system.addForce(restraint_bb)
        system.addForce(restraint_lig)

        platform = mm.Platform.getPlatformByName("CPU")
        integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
        context = mm.Context(system, integrator, platform)
        context.setPositions(modeller.positions)

        # Stage 1: Soft-Core Clash Relief (dampen ligand charge & LJ epsilon to 0.15, pocket sidechain epsilon to 0.4)
        if nb_force is not None:
            for idx_p, (q, sig, eps) in orig_nb_params.items():
                scale = 0.15 if idx_p >= lig_start else 0.40
                nb_force.setParticleParameters(idx_p, q * scale, sig, eps * scale)
            nb_force.updateParametersInContext(context)
        context.setParameter("k_bb", 2500.0)
        context.setParameter("k_lig", 800.0)
        mm.LocalEnergyMinimizer.minimize(context, tolerance=10.0 * unit.kilojoules_per_mole / unit.nanometer, maxIterations=150)

        # Stage 2: Full physical Amber ff14SB + OpenFF 2.1.0 relaxation (backbone stays tethered at 2500, ligand tether released to 50)
        if nb_force is not None:
            for idx_p, (q, sig, eps) in orig_nb_params.items():
                nb_force.setParticleParameters(idx_p, q, sig, eps)
            nb_force.updateParametersInContext(context)
        context.setParameter("k_bb", 2500.0)
        context.setParameter("k_lig", 50.0)
        mm.LocalEnergyMinimizer.minimize(context, tolerance=5.0 * unit.kilojoules_per_mole / unit.nanometer, maxIterations=250)

        final_A = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        new_lig_heavy = final_A[lig_start:][heavy_idx_rd]
        rec_heavy_idx = [i for i in range(n_rec_atoms) if atoms_list[i].element is not None and atoms_list[i].element.atomic_number > 1]
        new_rec_heavy = final_A[rec_heavy_idx]
        new_rec_vdw = np.array([vdw_map.get(atoms_list[i].element.atomic_number, 1.70) for i in rec_heavy_idx], dtype=float)
        lig_vdw = np.array([vdw_map.get(nat_no_conf.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(n_heavy)], dtype=float)

        pb_dict = check_pb_fn(nat_no_conf, new_lig_heavy, new_rec_heavy, new_rec_vdw, lig_vdw)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not np.all(np.isfinite(new_lig_heavy)):
            raise ValueError("Non-finite coordinates from OpenMM")
        return new_lig_heavy, new_rec_heavy, new_rec_vdw, pb_dict, dt_ms, True
    except Exception as ex:
        print(f"  [OpenMM fallback {rec_pdb.parent.name}]: {type(ex).__name__}: {str(ex)[:120]}", flush=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return docked_heavy_xyz.copy(), np.empty((0, 3)), np.empty((0,)), {"pb_valid": False}, dt_ms, False


def process_cohort_v8c(
    cohort: str,
    work_dir: Path,
    v8_dir: Path,
    v7_dir: Path,
    v7_bundle: dict[str, Any],
    v8a_params: dict[str, Any],
    E_bb: np.ndarray,
    helpers: dict[str, Any],
    w_bb_opt: float | None = None,
    pool_mode_opt: str | None = None,
) -> dict[str, Any]:
    df_feat = pd.read_csv(v7_dir / f"features_{cohort}.csv")
    spec = v7_bundle["top1_2A"]["V7-Online"]
    X = df_feat[spec["feature_cols"]].to_numpy(dtype=float)
    P_mat = np.column_stack([spec["models"][s].predict_proba(X)[:, 1] for s in v7_bundle["solvers"]])
    p_solv_arr = 0.5 * spec["models"]["solv_direct"].predict_proba(X)[:, 1] + 0.5 * np.max(P_mat, axis=1)
    ps_map = {str(cid): float(ps) for cid, ps in zip(df_feat["complex_id"], p_solv_arr)}

    items = []
    if cohort == "bank4":
        rows = list(csv.DictReader((work_dir / "bank4" / "bank4_manifest.csv").open(encoding="utf-8")))
        t_s1 = {r["pdb_id"]: float(r["redock_time_ms"]) for r in csv.DictReader((work_dir / "results_bank4" / "S1_bank4_results.csv").open(encoding="utf-8"))}
        for r in rows:
            cid = r["pdb_id"]
            cdir = work_dir / "bank4" / "complexes" / cid
            p8 = v8_dir / "poses_b4" / cid
            items.append({
                "cid": cid, "stratum": r["stratum"], "cdir": cdir, "rec_pdb": cdir / "receptor.pdb",
                "s1_pose": work_dir / "results_bank4" / "poses" / cid / "docked_S1_bank4.pdbqt", "s1_time": t_s1[cid],
                "vin_pose": p8 / "docked_vinardo.pdbqt", "vin_time": float(json.loads((p8 / "time_vinardo.json").read_text())["time_ms"]),
                "vsf_pose": p8 / "docked_vinardo_soft.pdbqt", "vsf_time": float(json.loads((p8 / "time_vinardo_soft.json").read_text())["time_ms"]),
            })
    elif cohort == "posebusters":
        rows = list(csv.DictReader((work_dir / "posebusters" / "posebusters_manifest.csv").open(encoding="utf-8")))
        t_s1 = {r["complex_id"]: float(r["time_ms"]) for r in csv.DictReader((work_dir / "results_posebusters" / "v4_s1_pb_results.csv").open(encoding="utf-8"))}
        for r in rows:
            cid = r["complex_id"]
            cdir = work_dir / "posebusters" / "complexes" / cid
            p8 = v8_dir / "poses_pb" / cid
            items.append({
                "cid": cid, "stratum": r["stratum"], "cdir": cdir, "rec_pdb": cdir / "receptor.pdb",
                "s1_pose": work_dir / "results_posebusters" / "poses" / cid / "docked_v4_s1_pb.pdbqt", "s1_time": t_s1[cid],
                "vin_pose": p8 / "docked_vinardo.pdbqt", "vin_time": float(json.loads((p8 / "time_vinardo.json").read_text())["time_ms"]),
                "vsf_pose": p8 / "docked_vinardo_soft.pdbqt", "vsf_time": float(json.loads((p8 / "time_vinardo_soft.json").read_text())["time_ms"]),
            })
    elif cohort == "bank2_40":
        rows = list(csv.DictReader((work_dir / "bank2_40" / "bank2_manifest.csv").open(encoding="utf-8")))
        for r in rows:
            cid = r["pair_id"]
            cdir = work_dir / "bank2_40" / "pairs" / cid
            pdir = work_dir / "results_bank2_40" / "poses" / cid
            p8 = v8_dir / "poses_b2" / cid
            items.append({
                "cid": cid, "stratum": r["stratum"], "cdir": cdir, "rec_pdb": cdir / "alt_receptor_aligned.pdb",
                "s1_pose": pdir / "docked_v4_s1_cross.pdbqt", "s1_time": float(json.loads((pdir / "time_v4_s1_cross.json").read_text())["time_ms"]),
                "vin_pose": p8 / "docked_vinardo.pdbqt", "vin_time": float(json.loads((p8 / "time_vinardo.json").read_text())["time_ms"]),
                "vsf_pose": p8 / "docked_vinardo_soft.pdbqt", "vsf_time": float(json.loads((p8 / "time_vinardo_soft.json").read_text())["time_ms"]),
            })
    else:
        raise ValueError(cohort)

    # Preload pools + backbone frames
    loaded = []
    for it in items:
        cdir = it["cdir"]
        nat = Chem.MolFromMolFile(str(cdir / "ligand_native.sdf"), removeHs=True, sanitize=True)
        if nat is None:
            nat = Chem.MolFromPDBFile(str(cdir / "ligand_native.pdb"), removeHs=True, sanitize=True)
        conf = nat.GetConformer()
        nh = nat.GetNumHeavyAtoms()
        ref_xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(nh)], dtype=float)
        autos = helpers["get_symmetry_automorphisms"](nat)
        p2n, _ = helpers["build_pdbqt_to_native_map"](nat, (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8"))
        rec_xyz, rec_vdw = helpers["parse_rec_heavy"](it["rec_pdb"])
        lig_vdw = np.array([helpers["VDW_MAP"].get(nat.GetAtomWithIdx(i).GetAtomicNum(), 1.9) for i in range(nh)], dtype=float)
        ca_xyz, e2s, rg = parse_backbone_frames(it["rec_pdb"])
        lg = lig_atom_groups(nat)
        nat_no_conf = Chem.Mol(nat)
        nat_no_conf.RemoveAllConformers()
        pools = {}
        for tag, pp in [("v4_s1", it["s1_pose"]), ("vinardo", it["vin_pose"]), ("vinardo_soft", it["vsf_pose"])]:
            mods = helpers["split_pdbqt_models"](pp)
            pools[tag] = [(float(sc) if sc is not None else 0.0, helpers["parse_pdbqt_heavy_coords"](blk.splitlines(), p2n, nh)) for sc, blk in mods[:12]]
        loaded.append({
            **it, "p_solv": ps_map[it["cid"]], "nat": nat_no_conf, "ref_xyz": ref_xyz, "autos": autos,
            "rec_xyz": rec_xyz, "rec_vdw": rec_vdw, "lig_vdw": lig_vdw,
            "ca_xyz": ca_xyz, "e2s": e2s, "rg": rg, "lg": lg, "pools": pools,
        })

    # Calibrate (pool_mode, w_bb) ONLY on Bank 4 if w_bb_opt is None
    tau = 0.430  # calibrated alpha_0.25 Intractable-Case threshold from V7
    if w_bb_opt is None or pool_mode_opt is None:
        best_cfg, best_sc = ("s1_only", 0.0), (-1.0, -1.0, -1.0)
        for pmode in ("s1_only", "multi_pool"):
            for w_bb in (0.0, 0.25, 0.50, 0.80, 1.20):
                t1s = []
                for ld in loaded:
                    if ld["p_solv"] < tau:
                        sel_xyz, _ = select_with_backbone_pool(ld["pools"], E_bb, ld["ca_xyz"], ld["e2s"], ld["rg"], ld["lg"], w_bb=w_bb, pool_mode=pmode)
                    else:
                        sel_xyz = ld["pools"]["v4_s1"][0][1]
                    t1s.append(int(compute_rmsd_coords(ld["ref_xyz"], ld["autos"], sel_xyz) <= 2.0))
                # Tie-break: prefer s1_only over multi_pool (lower runtime), then smaller w_bb
                sc = (float(np.mean(t1s)), 1.0 if pmode == "s1_only" else 0.0, -w_bb)
                print(f"  [Bank 4 Backbone Rescorer Cal] mode={pmode}, w_bb={w_bb}: Top1={100.0*sc[0]:.1f}%", flush=True)
                if sc > best_sc:
                    best_sc = sc
                    best_cfg = (pmode, w_bb)
        pool_mode_opt, w_bb_opt = best_cfg
        print(f"[V8c Selected on Bank 4] pool_mode={pool_mode_opt}, w_bb={w_bb_opt}", flush=True)

    # Evaluate V8c_Rescore (backbone + consensus on Intractable Cases + V8a) AND V8c_OpenMM (OpenMM 2-stage flex-pocket on Intractable Cases!)
    rows_out = []
    intractable_openmm_ok = 0
    intractable_total = 0

    for ld in loaded:
        is_intractable = (ld["p_solv"] < tau)
        # V4-S1 base
        s1_xyz = ld["pools"]["v4_s1"][0][1]
        s1_opt_xyz, s1_opt_ms, s1_opt_pb, _ = optimize_pose_softcore_mmff(
            ld["nat"], s1_xyz, ld["rec_xyz"], ld["rec_vdw"], ld["lig_vdw"], helpers["check_posebusters_validity"],
            k_tether=v8a_params["k_tether"], w_rep=v8a_params["w_rep"], mode=v8a_params["mode"],
        )

        t_bb_start = time.perf_counter()
        if is_intractable:
            intractable_total += 1
            sel_xyz, sel_src = select_with_backbone_pool(ld["pools"], E_bb, ld["ca_xyz"], ld["e2s"], ld["rg"], ld["lg"], w_bb=w_bb_opt, pool_mode=pool_mode_opt)
            bb_opt_xyz, bb_opt_ms, bb_opt_pb, _ = optimize_pose_softcore_mmff(
                ld["nat"], sel_xyz, ld["rec_xyz"], ld["rec_vdw"], ld["lig_vdw"], helpers["check_posebusters_validity"],
                k_tether=v8a_params["k_tether"], w_rep=v8a_params["w_rep"], mode=v8a_params["mode"],
            )
            bb_dt = (time.perf_counter() - t_bb_start) * 1000.0

            # OpenMM 2-stage soft-core flex-pocket relaxation on flagged Intractable Cases
            omm_xyz, omm_rec_xyz, omm_rec_vdw, omm_pb, omm_ms, omm_ok = openmm_softcore_flex_relax(
                ld["rec_pdb"], ld["nat"], bb_opt_xyz, helpers["VDW_MAP"], helpers["check_posebusters_validity"]
            )
            if omm_ok:
                intractable_openmm_ok += 1
                final_xyz = omm_xyz
                final_pb = omm_pb["pb_valid"]
            else:
                final_xyz = bb_opt_xyz
                final_pb = bb_opt_pb["pb_valid"]

            extra_dock = (ld["vin_time"] + ld["vsf_time"]) if pool_mode_opt == "multi_pool" else 0.0
            t_rescore = ld["s1_time"] + extra_dock + bb_dt
            t_openmm = t_rescore + omm_ms
        else:
            sel_src = "v4_s1"
            bb_opt_xyz, bb_opt_pb = s1_opt_xyz, s1_opt_pb
            final_xyz, final_pb = s1_opt_xyz, s1_opt_pb["pb_valid"]
            omm_ok, omm_ms = False, 0.0
            t_rescore = ld["s1_time"] + s1_opt_ms
            t_openmm = t_rescore

        r_bb = compute_rmsd_coords(ld["ref_xyz"], ld["autos"], bb_opt_xyz)
        r_omm = compute_rmsd_coords(ld["ref_xyz"], ld["autos"], final_xyz)
        r_s1 = compute_rmsd_coords(ld["ref_xyz"], ld["autos"], s1_opt_xyz)
        rows_out.append({
            "complex_id": ld["cid"], "stratum": ld["stratum"], "p_solv": round(ld["p_solv"], 4),
            "intractable_triggered": int(is_intractable), "src": sel_src, "openmm_ok": int(omm_ok),
            "v8a_rmsd": round(r_s1, 3), "v8a_t1": int(r_s1 <= 2.0), "v8a_pb2": int(r_s1 <= 2.0 and s1_opt_pb["pb_valid"]),
            "v8c_bb_rmsd": round(r_bb, 3), "v8c_bb_t1": int(r_bb <= 2.0), "v8c_bb_pb": int(bb_opt_pb["pb_valid"]), "v8c_bb_pb2": int(r_bb <= 2.0 and bb_opt_pb["pb_valid"]),
            "v8c_omm_rmsd": round(r_omm, 3), "v8c_omm_t1": int(r_omm <= 2.0), "v8c_omm_pb": int(final_pb), "v8c_omm_pb2": int(r_omm <= 2.0 and final_pb),
            "time_rescore_ms": round(t_rescore, 1), "time_openmm_ms": round(t_openmm, 1), "openmm_relax_ms": round(omm_ms, 1),
        })

    cpath = v8_dir / f"v8c_{cohort}.csv"
    with cpath.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    def _agg(sfx: str, tcol: str) -> dict[str, Any]:
        t1 = [r[f"{sfx}_t1"] for r in rows_out]
        pb = [r[f"{sfx}_pb"] for r in rows_out]
        pb2 = [r[f"{sfx}_pb2"] for r in rows_out]
        rm = [r[f"{sfx}_rmsd"] for r in rows_out]
        tm = [r[tcol] for r in rows_out]
        t1_m, t1_lo, t1_hi = helpers["bootstrap_ci"]([100.0 * x for x in t1])
        p2_m, p2_lo, p2_hi = helpers["bootstrap_ci"]([100.0 * x for x in pb2])
        rm_m, _, _ = helpers["bootstrap_ci"](rm, stat_fn=np.median)
        return {
            "top1_2A_pct": round(t1_m, 1), "top1_ci95": [round(t1_lo, 1), round(t1_hi, 1)],
            "pb_valid_pct": round(100.0 * np.mean(pb), 1),
            "pb_valid_2A_pct": round(p2_m, 1), "pb_valid_2A_ci95": [round(p2_lo, 1), round(p2_hi, 1)],
            "rmsd_median": round(rm_m, 3),
            "time_median_ms": round(float(np.median(tm)), 1),
            "time_mean_ms": round(float(np.mean(tm)), 1),
            "vs_v8a_t1": helpers["mcnemar_exact"]([r["v8a_t1"] for r in rows_out], t1),
            "vs_v8a_pb2": helpers["mcnemar_exact"]([r["v8a_pb2"] for r in rows_out], pb2),
            "wilcoxon_vs_v8a": round(helpers["wilcoxon_p"]([r["v8a_rmsd"] for r in rows_out], rm), 6),
        }

    return {
        "n": len(rows_out),
        "pool_mode": pool_mode_opt,
        "w_bb": w_bb_opt,
        "intractable_triggered_n": intractable_total,
        "openmm_success_n": intractable_openmm_ok,
        "openmm_fallback_n": intractable_total - intractable_openmm_ok,
        "v8c_backbone_pool": _agg("v8c_bb", "time_rescore_ms"),
        "v8c_openmm_flex": _agg("v8c_omm", "time_openmm_ms"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/home/euzebiogb/vina_kb_work")
    parser.add_argument("--v8_dir", default="/home/euzebiogb/vina_kb_work/results_v8")
    parser.add_argument("--v7_dir", default="/home/euzebiogb/vina_kb_work/results_v7")
    parser.add_argument("--v7_model", default="/home/euzebiogb/vina_kb_work/v7/v7_router_model.joblib")
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    v8_dir = Path(args.v8_dir).resolve()
    v7_dir = Path(args.v7_dir).resolve()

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

    E_bb = train_backbone_potential(work_dir, helpers)
    v7_bundle = joblib.load(args.v7_model)
    v8a_params = json.loads((v8_dir / "v8a_summary.json").read_text(encoding="utf-8"))["selected_params"]

    b4_res = process_cohort_v8c("bank4", work_dir, v8_dir, v7_dir, v7_bundle, v8a_params, E_bb, helpers, w_bb_opt=None, pool_mode_opt=None)
    w_bb_sel = b4_res["w_bb"]
    pmode_sel = b4_res["pool_mode"]
    pb_res = process_cohort_v8c("posebusters", work_dir, v8_dir, v7_dir, v7_bundle, v8a_params, E_bb, helpers, w_bb_opt=w_bb_sel, pool_mode_opt=pmode_sel)
    b2_res = process_cohort_v8c("bank2_40", work_dir, v8_dir, v7_dir, v7_bundle, v8a_params, E_bb, helpers, w_bb_opt=w_bb_sel, pool_mode_opt=pmode_sel)

    summary = {
        "stage": "V8c (Backbone-Anchored 3D KORP-PL-inspired Rescorer + OpenMM 2-Stage Soft-Core Flex-Pocket)",
        "selected_pool_mode": pmode_sel,
        "selected_w_bb": w_bb_sel,
        "bank4_calibration": b4_res,
        "posebusters_blind": pb_res,
        "bank2_40_blind": b2_res,
    }
    (v8_dir / "v8c_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[V8c PoseBusters]", json.dumps(pb_res, indent=2), flush=True)
    print("[V8c Bank 2-40]", json.dumps(b2_res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
