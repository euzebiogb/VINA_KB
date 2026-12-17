"""Extract strictly zero-leakage V7-Pre (Pocket + Ligand + Coupling) and V7-Online (+ Stage-1 V4_S1) features."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED, rdMolDescriptors


HYDROPHOBIC_RES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"}
AROMATIC_RES = {"PHE", "TYR", "TRP", "HIS"}
POLAR_RES = {"SER", "THR", "ASN", "GLN", "TYR", "CYS"}
POS_RES = {"ARG", "LYS", "HIS"}
NEG_RES = {"ASP", "GLU"}
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
NA_RES = {"DA", "DT", "DG", "DC", "A", "U", "G", "C", "DU", "ADE", "GUA", "CYT", "THY", "URA"}
METAL_RES = {"ZN", "MN", "MG", "FE", "CA", "CO", "NI", "CU"}
COF_RES = {"HEM", "HEC", "NAD", "NAP", "FAD", "FMN", "ATP", "GTP", "SAM", "SAH", "TPP"}

PRO_AMIDE_PAT = Chem.MolFromSmarts("[#6;X4,X3]-[#6](=[#8])-[#7;R]")
ZBG_PATS = [
    Chem.MolFromSmarts("[#16X2H1,#16X1-]"),
    Chem.MolFromSmarts("[#6](=[#8])-[#7]-[#8]"),
    Chem.MolFromSmarts("[#6](=[#8])-[#8X2H1,#8X1-]"),
    Chem.MolFromSmarts("[#16](=[#8])(=[#8])-[#7]"),
    Chem.MolFromSmarts("[#15](=[#8])([#8X2H1,#8X1-])"),
    Chem.MolFromSmarts("[nX2H0;r5,r6]"),
]

HF_RE = re.compile(
    r"REMARK VINA-KB HF:\s*e_hf=([-\d.]+)\s+e_sink=([-\d.]+)\s+e_lrt=([-\d.]+)"
    r"\s+e_pi=([-\d.]+)\s+e_hal=([-\d.]+)\s+e_sb=([-\d.]+)\s+e_whb=([-\d.]+)"
    r"(?:\s+e_met=([-\d.]+))?"
)

# 26 evenly spaced unit rays (+/- axes, face diagonals, body diagonals)
_RAYS = []
for dx in (-1.0, 0.0, 1.0):
    for dy in (-1.0, 0.0, 1.0):
        for dz in (-1.0, 0.0, 1.0):
            if dx == 0.0 and dy == 0.0 and dz == 0.0:
                continue
            v = np.array([dx, dy, dz], dtype=float)
            _RAYS.append(v / np.linalg.norm(v))
UNIT_RAYS = np.vstack(_RAYS)


def parse_receptor_atoms(rec_pdb: Path) -> dict[str, Any]:
    xyz, vdw, bfac, is_ca, is_na, is_metal, is_cof = [], [], [], [], [], [], []
    resname, aname, reskey = [], [], []
    # Standard VdW radii (including catalytic metals)
    vdw_map = {
        "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
        "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98,
        "ZN": 1.20, "MN": 1.20, "MG": 1.20, "FE": 1.20, "CA": 1.30, "CO": 1.20, "NI": 1.20, "CU": 1.20,
    }
    for ln in rec_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        rt = ln[:6].strip()
        if rt not in ("ATOM", "HETATM"):
            continue
        an = ln[12:16].strip().upper()
        rn = ln[17:20].strip().upper()
        elem = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if not elem:
            elem = rn if rn in METAL_RES else an[0].upper()
        if elem in ("H", "D"):
            continue
        try:
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
            bf = float(ln[60:66]) if len(ln) >= 66 and ln[60:66].strip() else 20.0
        except ValueError:
            continue
        chain = ln[21:22]
        rseq = ln[22:27].strip()
        xyz.append([x, y, z])
        vdw.append(vdw_map.get(elem, 1.70))
        bfac.append(bf)
        is_backbone_node = (an == "CA" and rt == "ATOM") or (rn in NA_RES and an in ("C4'", "C4*"))
        is_ca.append(is_backbone_node)
        is_na.append(rn in NA_RES)
        is_metal.append((rn in METAL_RES or elem in METAL_RES) and not (rn == "CA" and an == "CA"))
        is_cof.append(rn in COF_RES)
        resname.append(rn)
        aname.append(an)
        reskey.append(f"{chain}:{rseq}:{rn}")

    return {
        "xyz": np.asarray(xyz, dtype=float),
        "vdw": np.asarray(vdw, dtype=float),
        "bfac": np.asarray(bfac, dtype=float),
        "is_ca": np.asarray(is_ca, dtype=bool),
        "is_na": np.asarray(is_na, dtype=bool),
        "is_metal": np.asarray(is_metal, dtype=bool),
        "is_cof": np.asarray(is_cof, dtype=bool),
        "resname": resname,
        "aname": aname,
        "reskey": reskey,
    }


def compute_anm_features(rec: dict[str, Any], box_center: np.ndarray) -> dict[str, float]:
    ca_mask = rec["is_ca"]
    if not np.any(ca_mask):
        return {
            "pkt_ca_cnt_12A": 0.0,
            "anm_lambda1": 0.5,
            "anm_lambda_ratio_3_1": 1.0,
            "anm_inv_lambda_sum5": 5.0,
            "anm_trace_inv_8A": 0.0,
        }
    ca_xyz = rec["xyz"][ca_mask]
    d_ctr = np.linalg.norm(ca_xyz - box_center[None, :], axis=1)
    pkt_ca_cnt_12A = float(np.sum(d_ctr <= 12.0))
    order = np.argsort(d_ctr)[:55]
    sub_xyz = ca_xyz[order]
    sub_d = d_ctr[order]
    n = len(sub_xyz)
    if n < 6:
        return {
            "pkt_ca_cnt_12A": pkt_ca_cnt_12A,
            "anm_lambda1": 0.5,
            "anm_lambda_ratio_3_1": 1.0,
            "anm_inv_lambda_sum5": 5.0,
            "anm_trace_inv_8A": 0.0,
        }

    # Exact hf_scorer.cpp ANM Hessian (cutoff = 10.0 A, gamma = 1.0)
    diff = sub_xyz[:, None, :] - sub_xyz[None, :, :]  # (n, n, 3)
    dist2 = np.sum(diff * diff, axis=2)
    mask = (dist2 > 1e-6) & (dist2 <= 100.0)
    inv_d2 = np.where(mask, 1.0 / np.maximum(dist2, 1e-6), 0.0)
    H = np.zeros((3 * n, 3 * n), dtype=float)
    # Off-diagonal 3x3 blocks: -diff_a * diff_b / d^2
    for a in range(3):
        for b in range(3):
            blk = -diff[:, :, a] * diff[:, :, b] * inv_d2
            H[a::3, b::3] = blk
            np.fill_diagonal(H[a::3, b::3], -np.sum(blk, axis=1))

    evals, evecs = np.linalg.eigh(H)
    # Skip 6 rigid-body zero modes (evals > 1e-4)
    nz = np.where(evals > 1e-4)[0]
    if len(nz) < 3:
        return {
            "pkt_ca_cnt_12A": pkt_ca_cnt_12A,
            "anm_lambda1": 0.5,
            "anm_lambda_ratio_3_1": 1.0,
            "anm_inv_lambda_sum5": 5.0,
            "anm_trace_inv_8A": 0.0,
        }
    k_nz = nz[:10]
    lam = evals[k_nz]
    l1 = float(lam[0])
    l3 = float(lam[2]) if len(lam) >= 3 else l1
    inv_sum5 = float(np.sum(1.0 / np.maximum(lam[:5], 1e-3)))

    close_idx = np.where(sub_d <= 8.0)[0]
    if len(close_idx) == 0:
        close_idx = np.arange(min(6, n))
    trace_inv = 0.0
    for idx_m, ev_idx in enumerate(k_nz[:6]):
        v = evecs[:, ev_idx].reshape(n, 3)
        msf_local = np.mean(np.sum(v[close_idx] ** 2, axis=1))
        trace_inv += float(msf_local / max(evals[ev_idx], 1e-3))

    return {
        "pkt_ca_cnt_12A": pkt_ca_cnt_12A,
        "anm_lambda1": l1,
        "anm_lambda_ratio_3_1": float(l3 / max(l1, 1e-5)),
        "anm_inv_lambda_sum5": inv_sum5,
        "anm_trace_inv_8A": trace_inv,
    }


def extract_pocket_features(rec_pdb: Path, box: dict[str, Any]) -> dict[str, float]:
    rec = parse_receptor_atoms(rec_pdb)
    ctr = np.array([float(box["center_x"]), float(box["center_y"]), float(box["center_z"])], dtype=float)
    bsz = np.array([float(box["size_x"]), float(box["size_y"]), float(box["size_z"])], dtype=float)
    xyz = rec["xyz"]
    d_ctr = np.linalg.norm(xyz - ctr[None, :], axis=1)

    m6 = d_ctr <= 6.0
    m8 = d_ctr <= 8.0
    m10 = d_ctr <= 10.0
    m12 = d_ctr <= 12.0

    cnt6 = float(np.sum(m6))
    cnt10 = float(np.sum(m10))
    dens10 = cnt10 / ((4.0 / 3.0) * math.pi * (10.0 ** 3))

    rec_bf_med = float(np.median(rec["bfac"])) if len(rec["bfac"]) else 20.0
    bf8 = rec["bfac"][m8] if np.any(m8) else rec["bfac"][m12]
    if len(bf8) == 0:
        bf8 = np.array([rec_bf_med])
    bf_mean8 = float(np.mean(bf8))
    bf_std8 = float(np.std(bf8))
    bf_max8 = float(np.max(bf8))
    bf_iqr8 = float(np.percentile(bf8, 75) - np.percentile(bf8, 25))
    bf_norm = bf_mean8 / max(rec_bf_med, 1.0)

    # Geometric shape + burial ray casting around box_center (ZERO crystal coordinates)
    xyz10 = xyz[m10]
    if len(xyz10) >= 4:
        cshift = float(np.linalg.norm(np.mean(xyz10, axis=0) - ctr))
        cov = np.cov((xyz10 - np.mean(xyz10, axis=0)).T)
        eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
        pca_l1 = float(eigvals[2])
        pca_l3 = float(eigvals[0])
        pca_aniso = float(pca_l1 / max(pca_l3, 1e-4))
    else:
        cshift, pca_l1, pca_l3, pca_aniso = 0.0, 1.0, 1.0, 1.0

    xyz12 = xyz[m12]
    if len(xyz12) > 0:
        vecs = xyz12 - ctr[None, :]
        norms = np.linalg.norm(vecs, axis=1)
        min_d_ctr = float(np.min(norms))
        p10_d10 = float(np.percentile(norms, 10))
        valid = norms > 1.0
        if np.any(valid):
            uvecs = vecs[valid] / norms[valid, None]
            # cos(35 deg) = 0.819
            dots = UNIT_RAYS @ uvecs.T
            burial_ratio = float(np.mean(np.max(dots, axis=1) >= 0.819))
        else:
            burial_ratio = 0.0
    else:
        min_d_ctr, p10_d10, burial_ratio = 12.0, 12.0, 0.0

    # Pocket chemical composition within 10 A
    idx10 = np.where(m10)[0]
    n_p = max(len(idx10), 1)
    n_hydro = n_arom = n_polar = n_pos = n_neg = n_hbd = n_hba = n_bb_polar = n_cys_met_his = 0
    pos_res_set, neg_res_set = set(), set()
    for i in idx10:
        rn = rec["resname"][i]
        an = rec["aname"][i]
        rk = rec["reskey"][i]
        if rn in HYDROPHOBIC_RES:
            n_hydro += 1
        if rn in AROMATIC_RES:
            n_arom += 1
        if rn in POLAR_RES:
            n_polar += 1
        if rn in POS_RES:
            n_pos += 1
            pos_res_set.add(rk)
        if rn in NEG_RES:
            n_neg += 1
            neg_res_set.add(rk)
        if rn in ("CYS", "MET", "HIS"):
            n_cys_met_his += 1
        elem = an[0]
        if elem in ("N", "O"):
            if elem == "N":
                n_hbd += 1
            elif elem == "O":
                n_hba += 1
                if an == "O" or rn in ("SER", "THR", "TYR"):
                    n_hbd += 1
            if an in BACKBONE_ATOMS:
                n_bb_polar += 1
            if rn in ("HIS", "ASN", "GLN"):
                n_hba += 1

    anm_feats = compute_anm_features(rec, ctr)
    n_polar_tot = max(n_hbd + n_hba, 1)

    feats = {
        "box_vol": float(np.prod(bsz)),
        "box_max_dim": float(np.max(bsz)),
        "box_anisotropy": float(np.max(bsz) / max(float(np.min(bsz)), 1.0)),
        "pkt_atom_cnt_6A": cnt6,
        "pkt_atom_cnt_10A": cnt10,
        "pkt_heavy_density_10A": dens10,
        "pkt_centroid_shift": cshift,
        "pkt_pca_lambda1": pca_l1,
        "pkt_pca_lambda3": pca_l3,
        "pkt_pca_anisotropy": pca_aniso,
        "pkt_burial_ratio": burial_ratio,
        "pkt_openness": 1.0 - burial_ratio,
        "pkt_min_dist_to_center": min_d_ctr,
        "pkt_dist_p10_10A": p10_d10,
        "pkt_bfac_mean_8A": bf_mean8,
        "pkt_bfac_std_8A": bf_std8,
        "pkt_bfac_max_8A": bf_max8,
        "pkt_bfac_iqr_8A": bf_iqr8,
        "pkt_bfac_norm_ratio": bf_norm,
        "pkt_frac_hydrophobic": n_hydro / n_p,
        "pkt_frac_aromatic": n_arom / n_p,
        "pkt_frac_polar": n_polar / n_p,
        "pkt_frac_charged_pos": n_pos / n_p,
        "pkt_frac_charged_neg": n_neg / n_p,
        "pkt_net_charge_proxy": float(len(pos_res_set) - len(neg_res_set)),
        "pkt_hbd_cnt_10A": float(n_hbd),
        "pkt_hba_cnt_10A": float(n_hba),
        "pkt_backbone_polar_frac": n_bb_polar / n_polar_tot,
        "pkt_cys_met_his_frac": n_cys_met_his / n_p,
        "n_metals_8A": float(np.sum(rec["is_metal"] & m8)),
        "has_catalytic_metal": float(np.any(rec["is_metal"] & m8)),
        "na_atom_frac_10A": float(np.sum(rec["is_na"] & m10)) / n_p,
        "has_cofactor_8A": float(np.any(rec["is_cof"] & m8)),
    }
    feats.update(anm_feats)
    return feats


def extract_ligand_features(cdir: Path, smiles_hint: str | None = None) -> dict[str, float]:
    # Strictly 2D/graph features (rebuild 2D SMILES mol so ZERO 3D crystal coordinates enter!)
    mol = None
    if smiles_hint:
        mol = Chem.MolFromSmiles(smiles_hint)
    if mol is None and (cdir / "ligand_native.sdf").exists():
        raw = Chem.MolFromMolFile(str(cdir / "ligand_native.sdf"), removeHs=True, sanitize=True)
        if raw is not None:
            mol = Chem.MolFromSmiles(Chem.MolToSmiles(raw))
    if mol is None and (cdir / "ligand_native.pdb").exists():
        raw = Chem.MolFromPDBFile(str(cdir / "ligand_native.pdb"), removeHs=True, sanitize=True)
        if raw is not None:
            mol = Chem.MolFromSmiles(Chem.MolToSmiles(raw))
    if mol is None:
        raise ValueError(f"Could not parse 2D ligand graph in {cdir}")

    n_heavy = float(mol.GetNumHeavyAtoms())
    rot = float(Lipinski.NumRotatableBonds(mol))
    hbd = float(Lipinski.NumHDonors(mol))
    hba = float(Lipinski.NumHAcceptors(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    logp = float(Descriptors.MolLogP(mol))
    qed_val = float(QED.qed(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    arom = float(Lipinski.NumAromaticRings(mol))
    aliph = float(Lipinski.NumAliphaticRings(mol))
    rings = float(rdMolDescriptors.CalcNumRings(mol))
    fcharge = float(Chem.GetFormalCharge(mol))
    bertz = float(Descriptors.BertzCT(mol))
    hk_alpha = float(Descriptors.HallKierAlpha(mol))

    syms = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    n_hal = sum(1 for s in syms if s in ("F", "CL", "BR", "I"))
    n_heavy_hal = sum(1 for s in syms if s in ("CL", "BR", "I"))
    n_p_or_s = sum(1 for s in syms if s in ("P", "S"))

    pdbqt_tors = rot
    pdbqt_path = cdir / "ligand_native.pdbqt"
    if pdbqt_path.exists():
        m = re.search(r"REMARK\s+(\d+)\s+active torsions", pdbqt_path.read_text(encoding="utf-8", errors="ignore"))
        if m:
            pdbqt_tors = float(int(m.group(1)))

    atom_rings = mol.GetRingInfo().AtomRings()
    max_ring_sz = float(max((len(r) for r in atom_rings), default=0))
    lig_zbg = 1.0 if any(p is not None and mol.HasSubstructMatch(p) for p in ZBG_PATS) else 0.0
    has_pro = 1.0 if (PRO_AMIDE_PAT is not None and mol.HasSubstructMatch(PRO_AMIDE_PAT)) else 0.0

    return {
        "lig_heavy_atoms": n_heavy,
        "lig_mw": float(Descriptors.MolWt(mol)),
        "lig_rot_bonds": rot,
        "lig_pdbqt_torsions": pdbqt_tors,
        "lig_flex_density": rot / max(n_heavy, 1.0),
        "lig_hbd": hbd,
        "lig_hba": hba,
        "lig_tpsa": tpsa,
        "lig_logp": logp,
        "lig_qed": qed_val,
        "lig_fsp3": fsp3,
        "lig_arom_rings": arom,
        "lig_aliph_rings": aliph,
        "lig_num_rings": rings,
        "lig_formal_charge": fcharge,
        "lig_abs_charge": abs(fcharge),
        "lig_halogens": float(n_hal),
        "lig_heavy_halogens": float(n_heavy_hal),
        "lig_p_s_count": float(n_p_or_s),
        "lig_bertz_ct": bertz,
        "lig_hall_kier_alpha": hk_alpha,
        "lig_has_zbg": lig_zbg,
        "max_ring_size": max_ring_sz,
        "is_macrocycle_10_18": 1.0 if (10.0 <= max_ring_sz <= 18.0) else 0.0,
        "is_macrocycle_ge19": 1.0 if (max_ring_sz >= 19.0) else 0.0,
        "has_proline_amide": has_pro,
    }


def extract_coupling_features(pkt: dict[str, float], lig: dict[str, float]) -> dict[str, float]:
    return {
        "cpl_hbd_x_rec_hba": lig["lig_hbd"] * pkt["pkt_hba_cnt_10A"] / 20.0,
        "cpl_hba_x_rec_hbd": lig["lig_hba"] * pkt["pkt_hbd_cnt_10A"] / 20.0,
        "cpl_arom_product": lig["lig_arom_rings"] * pkt["pkt_frac_aromatic"],
        "cpl_charge_complement": lig["lig_formal_charge"] * pkt["pkt_net_charge_proxy"],
        "cpl_size_to_box_ratio": lig["lig_heavy_atoms"] / max(pkt["box_vol"] ** (1.0 / 3.0), 1.0),
        "cpl_size_to_pkt_ratio": lig["lig_heavy_atoms"] / max(pkt["pkt_atom_cnt_10A"], 1.0),
        "cpl_rot_x_bfac": lig["lig_rot_bonds"] * pkt["pkt_bfac_mean_8A"] / 25.0,
        "cpl_rot_x_anm_soft": lig["lig_rot_bonds"] * pkt["anm_inv_lambda_sum5"],
        "cpl_burial_x_rot": pkt["pkt_burial_ratio"] * lig["lig_rot_bonds"],
    }


def extract_stage1_features(
    s1_pose_path: Path,
    rec_pdb: Path,
    lig_heavy_atoms: float,
    split_pdbqt_models_fn: Any,
    vdw_map: dict[str, float],
) -> dict[str, float]:
    rec = parse_receptor_atoms(rec_pdb)
    models = split_pdbqt_models_fn(s1_pose_path)
    if not models:
        return {
            "s1_top1_score": 0.0,
            "s1_score_per_heavy": 0.0,
            "s1_score_gap_1_2": 0.0,
            "s1_score_gap_1_3": 0.0,
            "s1_score_spread_top5": 0.0,
            "s1_top3_rmsd_spread": 5.0,
            "s1_top5_rmsd_spread": 5.0,
            "s1_hf_e_hf": 0.0,
            "s1_hf_e_sink": 0.0,
            "s1_hf_e_lrt": 0.0,
            "s1_hf_e_pi": 0.0,
            "s1_hf_e_hal": 0.0,
            "s1_hf_e_sb": 0.0,
            "s1_hf_e_whb": 0.0,
            "s1_hf_minus_vina": 0.0,
            "s1_pose_min_rec_dist": 1.0,
            "s1_pose_clash_ratio": 0.5,
            "s1_pose_num_modes": 0.0,
        }

    scores = [float(sc) if sc is not None else 0.0 for sc, _ in models]
    sc1 = scores[0]
    gap12 = (scores[1] - sc1) if len(scores) >= 2 else 2.0
    gap13 = (scores[2] - sc1) if len(scores) >= 3 else gap12
    spread5 = float(np.std(scores[:5])) if len(scores) >= 2 else 0.0

    # Parse HF breakdown from Mode 1 REMARK
    m_hf = HF_RE.search(models[0][1])
    if m_hf:
        grps = m_hf.groups()
        e_hf, e_sink, e_lrt, e_pi, e_hal, e_sb, e_whb = [float(g) for g in grps[:7]]
    else:
        e_hf, e_sink, e_lrt, e_pi, e_hal, e_sb, e_whb = sc1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # Extract heavy-atom coordinates from each PDBQT model block in-order (shared across models of same file!)
    def _parse_heavy_xyz_vdw(blk: str) -> tuple[np.ndarray, np.ndarray]:
        pts, r_vdw = [], []
        for ln in blk.splitlines():
            if not (ln.startswith("ATOM") or ln.startswith("HETATM")):
                continue
            atype = ln[77:79].strip().upper() if len(ln) >= 79 else ""
            if atype in ("H", "HD", "HS"):
                continue
            try:
                pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            except ValueError:
                continue
            r_vdw.append(vdw_map.get(atype, vdw_map.get(atype[:1], 1.75)))
        return np.asarray(pts, dtype=float), np.asarray(r_vdw, dtype=float)

    pose_coords = [_parse_heavy_xyz_vdw(blk) for _, blk in models[:5]]
    c1, c1_vdw = pose_coords[0]
    rmsds_to_1 = []
    for ck, _ in pose_coords[1:]:
        if len(ck) == len(c1) and len(c1) > 0:
            rmsds_to_1.append(float(np.sqrt(np.mean(np.sum((c1 - ck) ** 2, axis=1)))))
    top3_spread = float(np.mean(rmsds_to_1[:2])) if rmsds_to_1[:2] else 0.0
    top5_spread = float(np.mean(rmsds_to_1)) if rmsds_to_1 else 0.0

    if len(c1) > 0 and len(rec["xyz"]) > 0:
        dmat = np.sqrt(np.sum((rec["xyz"][:, None, :] - c1[None, :, :]) ** 2, axis=2))
        min_d = float(np.min(dmat))
        sum_vdw = rec["vdw"][:, None] + c1_vdw[None, :]
        min_clash_ratio = float(np.min(dmat / np.maximum(sum_vdw, 1.0)))
    else:
        min_d, min_clash_ratio = 1.0, 0.5

    return {
        "s1_top1_score": sc1,
        "s1_score_per_heavy": sc1 / max(lig_heavy_atoms, 1.0),
        "s1_score_gap_1_2": float(gap12),
        "s1_score_gap_1_3": float(gap13),
        "s1_score_spread_top5": spread5,
        "s1_top3_rmsd_spread": top3_spread,
        "s1_top5_rmsd_spread": top5_spread,
        "s1_hf_e_hf": e_hf,
        "s1_hf_e_sink": e_sink,
        "s1_hf_e_lrt": e_lrt,
        "s1_hf_e_pi": e_pi,
        "s1_hf_e_hal": e_hal,
        "s1_hf_e_sb": e_sb,
        "s1_hf_e_whb": e_whb,
        "s1_hf_minus_vina": e_hf - sc1,
        "s1_pose_min_rec_dist": min_d,
        "s1_pose_clash_ratio": min_clash_ratio,
        "s1_pose_num_modes": len(models) / 9.0,
    }


def process_cohort(
    cohort_name: str,
    manifest_rows: list[dict[str, str]],
    work_dir: Path,
    out_dir: Path,
    split_pdbqt_models_fn: Any,
    vdw_map: dict[str, float],
) -> None:
    def _feat_one(row: dict[str, str]) -> dict[str, Any]:
        if cohort_name == "train_pre2020":
            cid = row["pdb_id"]
            cdir = work_dir / "train_v21" / "complexes" / cid
            rec_pdb = cdir / "receptor.pdb"
            s1_pose = work_dir / "train_v21" / "poses_s1" / cid / "docked_S1_pre2020.pdbqt"
            smiles_hint = row.get("smiles")
        elif cohort_name == "bank4":
            cid = row["pdb_id"]
            cdir = work_dir / "bank4" / "complexes" / cid
            rec_pdb = cdir / "receptor.pdb"
            s1_pose = work_dir / "results_bank4" / "poses" / cid / "docked_S1_bank4.pdbqt"
            smiles_hint = row.get("smiles")
        elif cohort_name == "bank1":
            cid = row["pdb_id"]
            cdir = work_dir / "bank1" / "complexes" / cid
            rec_pdb = cdir / "receptor.pdb"
            s1_pose = work_dir / "results_v4_bank1" / "poses" / cid / "docked_V4_fast_s1.pdbqt"
            smiles_hint = row.get("smiles")
        elif cohort_name == "posebusters":
            cid = row["complex_id"]
            cdir = work_dir / "posebusters" / "complexes" / cid
            rec_pdb = cdir / "receptor.pdb"
            s1_pose = work_dir / "results_posebusters" / "poses" / cid / "docked_v4_s1_pb.pdbqt"
            smiles_hint = row.get("smiles")
        elif cohort_name == "bank2_40":
            cid = row["pair_id"]
            cdir = work_dir / "bank2_40" / "pairs" / cid
            rec_pdb = cdir / "alt_receptor_aligned.pdb"
            s1_pose = work_dir / "results_bank2_40" / "poses" / cid / "docked_v4_s1_cross.pdbqt"
            smiles_hint = None
        else:
            raise ValueError(cohort_name)

        box = json.loads((cdir / "box.json").read_text(encoding="utf-8"))
        pkt = extract_pocket_features(rec_pdb, box)
        lig = extract_ligand_features(cdir, smiles_hint)
        cpl = extract_coupling_features(pkt, lig)
        st1 = extract_stage1_features(s1_pose, rec_pdb, lig["lig_heavy_atoms"], split_pdbqt_models_fn, vdw_map)

        out = {
            "cohort": cohort_name,
            "complex_id": cid,
            "pdb_id": row.get("pdb_id", row.get("alt_pdb", cid)),
            "uniprot_id": row.get("uniprot_id", ""),
            "stratum": row.get("stratum", ""),
        }
        out.update({k: round(float(v), 5) for k, v in pkt.items()})
        out.update({k: round(float(v), 5) for k, v in lig.items()})
        out.update({k: round(float(v), 5) for k, v in cpl.items()})
        out.update({k: round(float(v), 5) for k, v in st1.items()})
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        feat_rows = list(ex.map(_feat_one, manifest_rows))

    out_csv = out_dir / f"features_{cohort_name}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(feat_rows[0].keys()))
        w.writeheader()
        w.writerows(feat_rows)
    print(f"[{cohort_name}] Saved {len(feat_rows)} rows, {len(feat_rows[0]) - 5} features -> {out_csv}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", default="/home/euzebiogb/vina_kb_work")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_dir / "scripts"))
    from run_benchmark_v0 import split_pdbqt_models
    from run_posebusters_v6 import VDW_MAP

    cohorts = {
        "train_pre2020": work_dir / "train_v21" / "pre2020_v21_manifest.csv",
        "bank4": work_dir / "bank4" / "bank4_manifest.csv",
        "bank1": work_dir / "bank1" / "bank1_manifest.csv",
        "posebusters": work_dir / "posebusters" / "posebusters_manifest.csv",
        "bank2_40": work_dir / "bank2_40" / "bank2_manifest.csv",
    }
    for name, mpath in cohorts.items():
        rows = list(csv.DictReader(mpath.open(encoding="utf-8")))
        process_cohort(name, rows, work_dir, out_dir, split_pdbqt_models, VDW_MAP)

    print("ALL_5_FEATURE_TABLES_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
