"""High-fidelity scoring modules for V2: Directional 3D KB, Desolvation, Sinkhorn OT, and LRT Induced-Fit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rdkit import Chem

# Vina XS radii (atom_constants.h:209-227)
XS_VDW_RADII = np.array([
    1.9, 1.9, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7, 1.7, 1.7,
    2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 1.2
], dtype=np.float64)

HYDROPHOBIC_XS = np.array([True if i in {0, 12, 13, 14, 15} else False for i in range(17)])
DONOR_XS = np.array([True if i in {3, 5, 7, 9, 16} else False for i in range(17)])
ACCEPTOR_XS = np.array([True if i in {4, 5, 8, 9} else False for i in range(17)])

AROMATIC_RES_ATOMS: dict[str, tuple[str, ...]] = {
    "PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TRP": ("CG", "CD1", "NE1", "CE2", "CD2", "CE3", "CZ2", "CZ3", "CH2"),
    "HIS": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "HID": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "HIE": ("CG", "ND1", "CD2", "CE1", "NE2"),
    "HIP": ("CG", "ND1", "CD2", "CE1", "NE2"),
}

REC_CHARGE_MAP: dict[tuple[str, str], float] = {
    ("ASP", "OD1"): -0.5, ("ASP", "OD2"): -0.5,
    ("GLU", "OE1"): -0.5, ("GLU", "OE2"): -0.5,
    ("ARG", "NH1"): 0.5,  ("ARG", "NH2"): 0.5, ("ARG", "NE"): 0.3,
    ("LYS", "NZ"): 1.0,
    ("HIP", "ND1"): 0.5,  ("HIP", "NE2"): 0.5,
}

# Approximate covalent parent atom name inside each amino acid for directional donor/acceptor axis
REC_PARENT_ATOM: dict[str, str] = {
    "N": "CA", "O": "C",
    "OG": "CB", "OG1": "CB", "OH": "CZ",
    "OD1": "CG", "OD2": "CG", "ND2": "CG",
    "OE1": "CD", "OE2": "CD", "NE2": "CD",
    "ND1": "CG", "NE1": "CD1", "NZ": "CE",
    "NE": "CD", "NH1": "CZ", "NH2": "CZ",
    "SG": "CB", "SD": "CG",
}


def _safe_norm(v: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def _fit_plane_normal(pts: np.ndarray) -> np.ndarray:
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return vt[-1]


def _assign_rdkit_xs(mol_heavy: Chem.Mol) -> np.ndarray:
    xs_list = []
    for atom in mol_heavy.GetAtoms():
        sym = atom.GetSymbol()
        if sym == "C":
            has_het = any(nbr.GetSymbol() not in {"C", "H"} for nbr in atom.GetNeighbors())
            xs_list.append(1 if has_het else 0)
        elif sym == "N":
            donor = atom.GetTotalNumHs() > 0
            is_amide_or_pos = atom.GetFormalCharge() > 0 or any(
                nbr.GetSymbol() == "C" and any(
                    b.GetBondTypeAsDouble() >= 2.0 and b.GetOtherAtom(nbr).GetSymbol() in {"O", "S"}
                    for b in nbr.GetBonds()
                )
                for nbr in atom.GetNeighbors()
            )
            acceptor = not is_amide_or_pos
            if acceptor and donor:
                xs_list.append(5)
            elif acceptor:
                xs_list.append(4)
            elif donor:
                xs_list.append(3)
            else:
                xs_list.append(2)
        elif sym == "O":
            xs_list.append(9 if atom.GetTotalNumHs() > 0 else 8)
        elif sym == "S":
            xs_list.append(10)
        elif sym == "P":
            xs_list.append(11)
        elif sym == "F":
            xs_list.append(12)
        elif sym == "Cl":
            xs_list.append(13)
        elif sym == "Br":
            xs_list.append(14)
        elif sym == "I":
            xs_list.append(15)
        else:
            xs_list.append(16)
    return np.array(xs_list, dtype=np.int32)


def _assign_rec_xs(res: str, aname: str) -> int:
    if aname == "N":
        return 3 if res != "PRO" else 2
    if aname in ("CA", "C"):
        return 1
    if aname == "O":
        return 8
    elem = aname[0]
    if elem == "C":
        polar_c = {
            ("ARG", "CZ"), ("ARG", "CD"), ("ASN", "CG"), ("ASP", "CG"),
            ("GLN", "CD"), ("GLU", "CD"), ("HIS", "CG"), ("HIS", "CD2"), ("HIS", "CE1"),
            ("LYS", "CE"), ("SER", "CB"), ("THR", "CB"), ("TRP", "CD1"), ("TRP", "CE2"),
            ("TYR", "CZ"), ("CYS", "CB"),
        }
        return 1 if (res, aname) in polar_c else 0
    if elem == "N":
        if res == "LYS" and aname == "NZ":
            return 3
        if res in {"HIS", "HID", "HIE", "HIP"}:
            return 5
        if res in {"ASN", "GLN", "ARG", "TRP"}:
            return 3
        return 2
    if elem == "O":
        return 9 if (res, aname) in {("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")} else 8
    if elem == "S":
        return 10
    return 1


@dataclass
class ReceptorContext:
    xyz: np.ndarray               # (N_p, 3) pocket heavy atoms within box+8 A
    xs: np.ndarray                # (N_p,)
    charges: np.ndarray           # (N_p,)
    parent_dir: np.ndarray        # (N_p, 3) outward unit vector from parent -> atom (for directional H-bond)
    has_parent: np.ndarray        # (N_p,) bool
    ring_centers: np.ndarray      # (N_ring, 3)
    ring_normals: np.ndarray      # (N_ring, 3)
    ring_is_amide: np.ndarray     # (N_ring,) bool
    hotspot_xyz: np.ndarray       # (N_hs, 3) Sinkhorn pocket hotspot cloud
    hotspot_types: np.ndarray     # (N_hs,) 0=donor-target(acc), 1=acc-target(don), 2=arom, 3=hydrophobic
    hotspot_weights: np.ndarray   # (N_hs,) sums to 1
    ca_xyz: np.ndarray            # (N_ca, 3) pocket CA nodes for ANM LRT
    atom_to_ca: np.ndarray        # (N_p,) nearest pocket CA index
    anm_cov: np.ndarray           # (3*N_ca, 3*N_ca) truncated ANM covariance matrix C_pocket


@dataclass
class LigandTopology:
    n_atoms: int
    xs: np.ndarray                # (N_l,)
    charges: np.ndarray           # (N_l,)
    parent_idx: np.ndarray        # (N_l,) index of heavy-atom parent (-1 if none)
    aromatic_rings: list[np.ndarray]  # list of atom index arrays
    halogens: list[tuple[int, int, float]]  # (hal_idx, c_parent_idx, r_vdw_hal)
    is_polar_no: np.ndarray       # (N_l,) bool for N/O desolvation check
    pharma_types: np.ndarray      # (N_l,) 0=donor, 1=acceptor, 2=aromatic, 3=hydrophobic, -1=neutral/ignore


def build_receptor_context(receptor_pdb_path: str | Any, box: dict[str, float]) -> ReceptorContext:
    cx, cy, cz = box["center_x"], box["center_y"], box["center_z"]
    sx, sy, sz = box["size_x"], box["size_y"], box["size_z"]
    half = np.array([sx / 2.0 + 9.0, sy / 2.0 + 9.0, sz / 2.0 + 9.0], dtype=np.float64)
    center = np.array([cx, cy, cz], dtype=np.float64)

    # Parse all atoms grouped by (chain, resseq)
    residues: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    all_atoms: list[tuple[str, str, str, str, np.ndarray]] = []
    with open(receptor_pdb_path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if not ln.startswith("ATOM  "):
                continue
            aname = ln[12:16].strip()
            res = ln[17:20].strip()
            chain = ln[21:22]
            resseq = ln[22:27].strip()
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
            key = (chain, resseq, res)
            residues.setdefault(key, {})[aname] = xyz
            all_atoms.append((chain, resseq, res, aname, xyz))

    # Filter atoms near binding box
    p_xyz, p_xs, p_chg, p_pdir, p_hasp = [], [], [], [], []
    p_res_keys: list[tuple[str, str, str]] = []
    for chain, resseq, res, aname, xyz in all_atoms:
        if np.any(np.abs(xyz - center) > half):
            continue
        p_xyz.append(xyz)
        p_xs.append(_assign_rec_xs(res, aname))
        p_chg.append(REC_CHARGE_MAP.get((res, aname), 0.0))
        p_res_keys.append((chain, resseq, res))
        pname = REC_PARENT_ATOM.get(aname)
        res_dict = residues[(chain, resseq, res)]
        if pname and pname in res_dict:
            p_pdir.append(_safe_norm(xyz - res_dict[pname]))
            p_hasp.append(True)
        else:
            p_pdir.append(np.array([1.0, 0.0, 0.0]))
            p_hasp.append(False)

    xyz_arr = np.vstack(p_xyz) if p_xyz else np.zeros((0, 3))
    xs_arr = np.array(p_xs, dtype=np.int32)
    chg_arr = np.array(p_chg, dtype=np.float64)
    pdir_arr = np.vstack(p_pdir) if p_pdir else np.zeros((0, 3))
    hasp_arr = np.array(p_hasp, dtype=bool)

    # Aromatic rings & backbone amide planes inside box+8 A
    ring_centers, ring_normals, ring_amide = [], [], []
    ca_list: list[np.ndarray] = []
    for (chain, resseq, res), rmap in residues.items():
        if "CA" in rmap:
            ca_xyz = rmap["CA"]
            if np.all(np.abs(ca_xyz - center) <= half + 3.0):
                ca_list.append(ca_xyz)
        if res in AROMATIC_RES_ATOMS:
            pts = [rmap[a] for a in AROMATIC_RES_ATOMS[res] if a in rmap]
            if len(pts) >= 5:
                pts_a = np.vstack(pts)
                ctr = np.mean(pts_a, axis=0)
                if np.all(np.abs(ctr - center) <= half):
                    ring_centers.append(ctr)
                    ring_normals.append(_fit_plane_normal(pts_a))
                    ring_amide.append(False)
        if all(k in rmap for k in ("C", "O", "CA")):
            pts_a = np.vstack([rmap["CA"], rmap["C"], rmap["O"]])
            ctr = np.mean(pts_a, axis=0)
            if np.all(np.abs(ctr - center) <= half):
                ring_centers.append(ctr)
                ring_normals.append(_fit_plane_normal(pts_a))
                ring_amide.append(True)

    rc_arr = np.vstack(ring_centers) if ring_centers else np.zeros((0, 3))
    rn_arr = np.vstack(ring_normals) if ring_normals else np.zeros((0, 3))
    ra_arr = np.array(ring_amide, dtype=bool)

    # Build Sinkhorn pocket pharmacophore hotspot cloud inside tight box (center +/- size/2)
    box_half = np.array([sx / 2.0, sy / 2.0, sz / 2.0], dtype=np.float64)
    hs_pts, hs_types = [], []
    for i in range(len(xyz_arr)):
        # Only project from atoms facing/near inner box
        if np.any(np.abs(xyz_arr[i] - center) > box_half + 4.0):
            continue
        xi = xs_arr[i]
        if DONOR_XS[xi] and hasp_arr[i]:
            proj = xyz_arr[i] + 2.85 * pdir_arr[i]
            if np.all(np.abs(proj - center) <= box_half):
                hs_pts.append(proj)
                hs_types.append(1)  # expects ligand acceptor (type 1)
        if ACCEPTOR_XS[xi] and hasp_arr[i]:
            proj = xyz_arr[i] + 2.85 * pdir_arr[i]
            if np.all(np.abs(proj - center) <= box_half):
                hs_pts.append(proj)
                hs_types.append(0)  # expects ligand donor (type 0)
        if HYDROPHOBIC_XS[xi]:
            proj = xyz_arr[i] + 3.6 * _safe_norm(center - xyz_arr[i])
            if np.all(np.abs(proj - center) <= box_half):
                hs_pts.append(proj)
                hs_types.append(3)  # hydrophobic pocket complement
    for j in range(len(rc_arr)):
        if not ra_arr[j]:
            for sign in (1.0, -1.0):
                proj = rc_arr[j] + sign * 3.7 * rn_arr[j]
                if np.all(np.abs(proj - center) <= box_half):
                    hs_pts.append(proj)
                    hs_types.append(2)  # aromatic stacking complement

    if hs_pts:
        hs_xyz = np.vstack(hs_pts)
        hs_t = np.array(hs_types, dtype=np.int32)
        hs_w = np.full(len(hs_xyz), 1.0 / len(hs_xyz), dtype=np.float64)
    else:
        hs_xyz = center.reshape(1, 3).copy()
        hs_t = np.array([3], dtype=np.int32)
        hs_w = np.array([1.0], dtype=np.float64)

    # Build pocket ANM Hessian & truncated covariance C_pocket (Ikeguchi PRL 2005)
    if len(ca_list) >= 4:
        ca_arr = np.vstack(ca_list)
        # Keep closest 55 pocket CAs for fast O(1) runtime
        if len(ca_arr) > 55:
            d_c = np.linalg.norm(ca_arr - center, axis=1)
            ca_arr = ca_arr[np.argsort(d_c)[:55]]
        n_ca = len(ca_arr)
        diff_ca = ca_arr[:, None, :] - ca_arr[None, :, :]
        d2_ca = np.sum(diff_ca * diff_ca, axis=2)
        rc_anm = 10.0
        H = np.zeros((3 * n_ca, 3 * n_ca), dtype=np.float64)
        ii, jj = np.where((d2_ca > 0.1) & (d2_ca <= rc_anm * rc_anm))
        for a, b in zip(ii, jj):
            if a >= b:
                continue
            r_ab = diff_ca[a, b]
            block = -np.outer(r_ab, r_ab) / d2_ca[a, b]
            H[3*a:3*a+3, 3*b:3*b+3] = block
            H[3*b:3*b+3, 3*a:3*a+3] = block
            H[3*a:3*a+3, 3*a:3*a+3] -= block
            H[3*b:3*b+3, 3*b:3*b+3] -= block
        # Pseudoinverse excluding 6 rigid-body zero modes (keep top compliant modes 6..min(3N, 36))
        eigvals, eigvecs = np.linalg.eigh(H)
        keep = (eigvals > 1e-4)
        idx_keep = np.where(keep)[0][:30]
        if len(idx_keep) > 0:
            V = eigvecs[:, idx_keep]
            inv_l = 1.0 / eigvals[idx_keep]
            anm_cov = (V * inv_l[None, :]) @ V.T
        else:
            anm_cov = np.zeros((3 * n_ca, 3 * n_ca), dtype=np.float64)
        atom_to_ca = np.argmin(np.sum((xyz_arr[:, None, :] - ca_arr[None, :, :]) ** 2, axis=2), axis=1)
    else:
        ca_arr = np.zeros((0, 3))
        atom_to_ca = np.zeros(len(xyz_arr), dtype=np.int32)
        anm_cov = np.zeros((0, 0))

    return ReceptorContext(
        xyz=xyz_arr, xs=xs_arr, charges=chg_arr, parent_dir=pdir_arr, has_parent=hasp_arr,
        ring_centers=rc_arr, ring_normals=rn_arr, ring_is_amide=ra_arr,
        hotspot_xyz=hs_xyz, hotspot_types=hs_t, hotspot_weights=hs_w,
        ca_xyz=ca_arr, atom_to_ca=atom_to_ca, anm_cov=anm_cov,
    )


def build_ligand_topology(lig_sdf_path: str | Any) -> LigandTopology:
    mol = Chem.SDMolSupplier(str(lig_sdf_path), sanitize=True, removeHs=False)[0]
    mol_h = Chem.RemoveHs(mol)
    n = mol_h.GetNumAtoms()
    xs = _assign_rdkit_xs(mol_h)

    charges = np.zeros(n, dtype=np.float64)
    parent_idx = np.full(n, -1, dtype=np.int32)
    halogens: list[tuple[int, int, float]] = []
    hal_vdw = {"Cl": 1.75, "Br": 1.85, "I": 1.98}
    is_polar_no = np.zeros(n, dtype=bool)
    pharma_types = np.full(n, -1, dtype=np.int32)

    for atom in mol_h.GetAtoms():
        i = atom.GetIdx()
        sym = atom.GetSymbol()
        nbrs = list(atom.GetNeighbors())
        if nbrs:
            parent_idx[i] = nbrs[0].GetIdx()
        fc = float(atom.GetFormalCharge())
        charges[i] = fc
        # Detect ionizable carboxylate oxygen at pH 7.4 (C(=O)OH or C(=O)[O-])
        if sym == "O" and atom.GetDegree() == 1 and nbrs and nbrs[0].GetSymbol() == "C":
            c_nbr = nbrs[0]
            oxy_s = [x for x in c_nbr.GetNeighbors() if x.GetSymbol() == "O" and x.GetDegree() == 1]
            if len(oxy_s) == 2:
                charges[i] = -0.5
        # Basic aliphatic amine (sp3 N, 0 carbonyl neighbors)
        if sym == "N" and fc == 0 and not atom.GetIsAromatic():
            has_ewg = any(nb.GetSymbol() != "C" or any(b.GetBondTypeAsDouble() >= 2.0 for b in nb.GetBonds()) for nb in nbrs)
            if not has_ewg and len(nbrs) <= 3:
                charges[i] = 0.6  # partially protonated at pH 7.4

        if sym in hal_vdw and nbrs and nbrs[0].GetSymbol() == "C":
            halogens.append((i, nbrs[0].GetIdx(), hal_vdw[sym]))
        if sym in {"N", "O"}:
            is_polar_no[i] = True

        if DONOR_XS[xs[i]]:
            pharma_types[i] = 0
        elif ACCEPTOR_XS[xs[i]]:
            pharma_types[i] = 1
        elif atom.GetIsAromatic():
            pharma_types[i] = 2
        elif HYDROPHOBIC_XS[xs[i]]:
            pharma_types[i] = 3

    ri = mol_h.GetRingInfo()
    arom_rings = [np.array(r, dtype=np.int32) for r in ri.AtomRings() if all(mol_h.GetAtomWithIdx(idx).GetIsAromatic() for idx in r)]
    return LigandTopology(
        n_atoms=n, xs=xs, charges=charges, parent_idx=parent_idx,
        aromatic_rings=arom_rings, halogens=halogens, is_polar_no=is_polar_no, pharma_types=pharma_types,
    )


def eval_vina_intermolecular(rec_ctx: ReceptorContext, lig_xs: np.ndarray, lig_xyz: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact vectorized Vanilla Vina 1.1.2 intermolecular energy and receptor-side contact forces."""
    diff = lig_xyz[None, :, :] - rec_ctx.xyz[:, None, :]  # (N_p, N_l, 3)
    r2 = np.sum(diff * diff, axis=2)
    ii, jj = np.where((r2 > 0.01) & (r2 < 64.0))
    if len(ii) == 0:
        return 0.0, np.zeros_like(rec_ctx.xyz)

    rij = np.sqrt(r2[ii, jj])
    t1 = rec_ctx.xs[ii]
    t2 = lig_xs[jj]
    d0 = XS_VDW_RADII[t1] + XS_VDW_RADII[t2]
    d = rij - d0

    g1 = np.exp(-((d / 0.5) ** 2))
    dg1 = g1 * (-2.0 * d / 0.25)

    d3 = d - 3.0
    g2 = np.exp(-((d3 / 2.0) ** 2))
    dg2 = g2 * (-2.0 * d3 / 4.0)

    rep = np.where(d < 0.0, d * d, 0.0)
    drep = np.where(d < 0.0, 2.0 * d, 0.0)

    is_hyd = HYDROPHOBIC_XS[t1] & HYDROPHOBIC_XS[t2]
    hyd = np.where(is_hyd, np.clip(1.5 - d, 0.0, 1.0), 0.0)
    dhyd = np.where(is_hyd & (d > 0.5) & (d < 1.5), -1.0, 0.0)

    is_hb = (DONOR_XS[t1] & ACCEPTOR_XS[t2]) | (DONOR_XS[t2] & ACCEPTOR_XS[t1])
    hb = np.where(is_hb, np.clip(-d / 0.7, 0.0, 1.0), 0.0)
    dhb = np.where(is_hb & (d > -0.7) & (d < 0.0), -1.0 / 0.7, 0.0)

    e_pair = -0.035579 * g1 - 0.005156 * g2 + 0.840245 * rep - 0.035069 * hyd - 0.587439 * hb
    de_pair = -0.035579 * dg1 - 0.005156 * dg2 + 0.840245 * drep - 0.035069 * dhyd - 0.587439 * dhb

    # Force exerted BY ligand ON receptor atom i: F_i = +dE/dr * (l - r)/r
    uvec = diff[ii, jj] / rij[:, None]
    f_pair = de_pair[:, None] * uvec
    f_rec = np.zeros_like(rec_ctx.xyz)
    np.add.at(f_rec, ii, f_pair)
    return float(np.sum(e_pair)), f_rec


def eval_vina_intermolecular_with_lig_grad(rec_ctx: ReceptorContext, lig_xs: np.ndarray, lig_xyz: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact vectorized Vanilla Vina 1.1.2 energy and dE/d(lig_xyz) gradient (N_l, 3)."""
    diff = lig_xyz[None, :, :] - rec_ctx.xyz[:, None, :]  # (N_p, N_l, 3)
    r2 = np.sum(diff * diff, axis=2)
    ii, jj = np.where((r2 > 0.01) & (r2 < 64.0))
    if len(ii) == 0:
        return 0.0, np.zeros_like(lig_xyz)

    rij = np.sqrt(r2[ii, jj])
    t1 = rec_ctx.xs[ii]
    t2 = lig_xs[jj]
    d0 = XS_VDW_RADII[t1] + XS_VDW_RADII[t2]
    d = rij - d0

    g1 = np.exp(-((d / 0.5) ** 2))
    dg1 = g1 * (-2.0 * d / 0.25)

    d3 = d - 3.0
    g2 = np.exp(-((d3 / 2.0) ** 2))
    dg2 = g2 * (-2.0 * d3 / 4.0)

    rep = np.where(d < 0.0, d * d, 0.0)
    drep = np.where(d < 0.0, 2.0 * d, 0.0)

    is_hyd = HYDROPHOBIC_XS[t1] & HYDROPHOBIC_XS[t2]
    hyd = np.where(is_hyd, np.clip(1.5 - d, 0.0, 1.0), 0.0)
    dhyd = np.where(is_hyd & (d > 0.5) & (d < 1.5), -1.0, 0.0)

    is_hb = (DONOR_XS[t1] & ACCEPTOR_XS[t2]) | (DONOR_XS[t2] & ACCEPTOR_XS[t1])
    hb = np.where(is_hb, np.clip(-d / 0.7, 0.0, 1.0), 0.0)
    dhb = np.where(is_hb & (d > -0.7) & (d < 0.0), -1.0 / 0.7, 0.0)

    e_pair = -0.035579 * g1 - 0.005156 * g2 + 0.840245 * rep - 0.035069 * hyd - 0.587439 * hb
    de_pair = -0.035579 * dg1 - 0.005156 * dg2 + 0.840245 * drep - 0.035069 * dhyd - 0.587439 * dhb

    uvec = diff[ii, jj] / rij[:, None]  # d(r)/d(lig_xyz)
    g_pair = de_pair[:, None] * uvec
    g_lig = np.zeros_like(lig_xyz)
    np.add.at(g_lig, jj, g_pair)
    return float(np.sum(e_pair)), g_lig


def sinkhorn_log_distance(C: np.ndarray, a: np.ndarray, b: np.ndarray, reg: float = 1.5, n_iter: int = 18) -> float:
    """Log-stabilized Sinkhorn optimal transport cost (Cuturi 2013) -> >= 0."""
    log_a = np.log(np.maximum(a, 1e-12))
    log_b = np.log(np.maximum(b, 1e-12))
    K = -C / reg
    u = np.zeros_like(log_a)
    v = np.zeros_like(log_b)
    for _ in range(n_iter):
        # log-sum-exp along rows/cols
        m_u = np.max(K + v[None, :], axis=1)
        u = log_a - (m_u + np.log(np.sum(np.exp((K + v[None, :]) - m_u[:, None]), axis=1)))
        m_v = np.max(K + u[:, None], axis=0)
        v = log_b - (m_v + np.log(np.sum(np.exp((K + u[:, None]) - m_v[None, :]), axis=0)))
    P = np.exp(K + u[:, None] + v[None, :])
    return float(np.sum(P * C))


FEATURE_NAMES = [
    "e_hb_dir",
    "e_weak_hb",
    "e_pi_stack",
    "e_cation_pi",
    "e_halogen",
    "e_salt_bridge",
    "e_buried_polar",
    "e_sinkhorn",
    "e_lrt_if",
]


def evaluate_hf_features(
    rec_ctx: ReceptorContext,
    lig_topo: LigandTopology,
    lig_xyz: np.ndarray,
    vina_anchor: float | None = None,
    vina_base_vec: float | None = None,
) -> dict[str, float]:
    """Compute E_vina + 9 cross-domain high-fidelity interaction/OT/LRT features."""
    e_vina_vec, f_rec = eval_vina_intermolecular(rec_ctx, lig_topo.xs, lig_xyz)
    if vina_anchor is not None and vina_base_vec is not None:
        e_vina = vina_anchor + (e_vina_vec - vina_base_vec)
    else:
        e_vina = e_vina_vec

    diff = lig_xyz[None, :, :] - rec_ctx.xyz[:, None, :]  # rec->lig (N_p, N_l, 3)
    dmat = np.sqrt(np.sum(diff * diff, axis=2))

    # Ligand parent directions (parent -> atom)
    lig_pdir = np.zeros_like(lig_xyz)
    valid_lp = lig_topo.parent_idx >= 0
    if np.any(valid_lp):
        lig_pdir[valid_lp] = _safe_norm(lig_xyz[valid_lp] - lig_xyz[lig_topo.parent_idx[valid_lp]])

    # 1. Directional H-bond (Schapira 2017: d <= 3.9 A, angle > 90 deg)
    e_hb_dir = 0.0
    ii, jj = np.where((dmat > 1.5) & (dmat <= 3.9))
    lig_has_hb = np.zeros(lig_topo.n_atoms, dtype=bool)
    if len(ii) > 0:
        t1 = rec_ctx.xs[ii]
        t2 = lig_topo.xs[jj]
        hb_mask = (DONOR_XS[t1] & ACCEPTOR_XS[t2]) | (DONOR_XS[t2] & ACCEPTOR_XS[t1])
        if np.any(hb_mask):
            hi, hj = ii[hb_mask], jj[hb_mask]
            hd = dmat[hi, hj]
            u_rl = diff[hi, hj] / hd[:, None]  # unit rec -> lig
            # Check angle at receptor atom (parent_rec -> rec vs rec -> lig) and at ligand atom
            cos_rec = np.where(rec_ctx.has_parent[hi], np.sum(rec_ctx.parent_dir[hi] * u_rl, axis=1), 0.7)
            cos_lig = np.where(valid_lp[hj], np.sum(lig_pdir[hj] * (-u_rl), axis=1), 0.7)
            # Optimal donor/acceptor heavy-atom angle ~ 110-180 deg => cos(parent->atom, atom->partner) in [0, 1]
            ang_rec = np.clip((cos_rec + 0.15) / 0.85, 0.0, 1.0)
            ang_lig = np.clip((cos_lig + 0.15) / 0.85, 0.0, 1.0)
            dist_score = np.exp(-((hd - 2.85) / 0.55) ** 2) * np.clip((3.9 - hd) / 0.5, 0.0, 1.0)
            pair_hb = dist_score * ang_rec * ang_lig
            e_hb_dir = -float(np.sum(pair_hb))
            lig_has_hb[hj[pair_hb > 0.15]] = True

    # 2. Weak C_polar-H...O hydrogen bonds (Schapira 2017: polarized C only XS==1, d <= 3.6 A)
    e_weak_hb = 0.0
    ii_w, jj_w = np.where((dmat > 2.2) & (dmat <= 3.6))
    if len(ii_w) > 0:
        t1w = rec_ctx.xs[ii_w]
        t2w = lig_topo.xs[jj_w]
        is_c_rec_o_lig = (t1w == 1) & np.isin(t2w, [8, 9])
        is_o_rec_c_lig = np.isin(t1w, [8, 9]) & (t2w == 1)
        wmask = is_c_rec_o_lig | is_o_rec_c_lig
        if np.any(wmask):
            wi, wj = ii_w[wmask], jj_w[wmask]
            wd = dmat[wi, wj]
            u_rl = diff[wi, wj] / wd[:, None]
            cos_rec = np.where(rec_ctx.has_parent[wi], np.sum(rec_ctx.parent_dir[wi] * u_rl, axis=1), 0.5)
            cos_lig = np.where(valid_lp[wj], np.sum(lig_pdir[wj] * (-u_rl), axis=1), 0.5)
            ang_w = np.clip((cos_rec - 0.25) / 0.75, 0.0, 1.0) * np.clip((cos_lig - 0.25) / 0.75, 0.0, 1.0)
            raw_weak = float(np.sum(np.exp(-((wd - 3.2) / 0.4) ** 2) * ang_w))
            e_weak_hb = -float(3.0 * np.tanh(raw_weak / 3.0))

    # 3. Directional pi-pi & amide-pi stacking (Schapira 2017: centroid <= 5.2 A, face-to-face or T-shaped)
    e_pi_stack = 0.0
    if len(rec_ctx.ring_centers) > 0 and len(lig_topo.aromatic_rings) > 0:
        l_rc = np.vstack([np.mean(lig_xyz[r], axis=0) for r in lig_topo.aromatic_rings])
        l_rn = np.vstack([_fit_plane_normal(lig_xyz[r]) for r in lig_topo.aromatic_rings])
        cdiff = l_rc[None, :, :] - rec_ctx.ring_centers[:, None, :]
        cdist = np.sqrt(np.sum(cdiff * cdiff, axis=2))
        ri, rj = np.where(cdist <= 5.2)
        for a, b in zip(ri, rj):
            d_c = cdist[a, b]
            cos_th = abs(float(np.dot(rec_ctx.ring_normals[a], l_rn[b])))
            # Face-to-face (cos >= 0.86, theta<=30) or edge-to-face T-shaped (cos <= 0.5, 60<=theta<=120)
            face_w = float(np.clip((cos_th - 0.70) / 0.25, 0.0, 1.0)) * float(np.exp(-((d_c - 3.85) / 0.6) ** 2))
            edge_w = float(np.clip((0.55 - cos_th) / 0.35, 0.0, 1.0)) * float(np.exp(-((d_c - 4.75) / 0.55) ** 2))
            mult = 0.65 if rec_ctx.ring_is_amide[a] else 1.0
            e_pi_stack -= mult * max(face_w, 0.8 * edge_w)

    # 4. Cation-pi interactions (d <= 4.5 A between charged cation and aromatic ring)
    e_cation_pi = 0.0
    pos_rec = np.where(rec_ctx.charges > 0.2)[0]
    if len(pos_rec) > 0 and len(lig_topo.aromatic_rings) > 0:
        l_rc = np.vstack([np.mean(lig_xyz[r], axis=0) for r in lig_topo.aromatic_rings])
        dc = np.sqrt(np.sum((l_rc[None, :, :] - rec_ctx.xyz[pos_rec, None, :]) ** 2, axis=2))
        e_cation_pi -= float(np.sum(np.exp(-((dc - 3.8) / 0.6) ** 2) * (dc <= 4.6)))
    pos_lig = np.where(lig_topo.charges > 0.2)[0]
    arom_rec = np.where(~rec_ctx.ring_is_amide)[0] if len(rec_ctx.ring_is_amide) > 0 else np.zeros(0, dtype=int)
    if len(pos_lig) > 0 and len(arom_rec) > 0:
        dc2 = np.sqrt(np.sum((lig_xyz[pos_lig, None, :] - rec_ctx.ring_centers[None, arom_rec, :]) ** 2, axis=2))
        e_cation_pi -= float(np.sum(np.exp(-((dc2 - 3.8) / 0.6) ** 2) * (dc2 <= 4.6)))

    # 5. Directional sigma-hole halogen bonds (Schapira 2017: 130 <= alpha1 <= 180)
    e_halogen = 0.0
    for h_idx, c_idx, r_hal in lig_topo.halogens:
        cx_vec = _safe_norm(lig_xyz[h_idx] - lig_xyz[c_idx])
        d_vec = rec_ctx.xyz - lig_xyz[h_idx]
        d_h = np.sqrt(np.sum(d_vec * d_vec, axis=1))
        acc_mask = ACCEPTOR_XS[rec_ctx.xs] & (d_h > 2.2) & (d_h <= r_hal + 1.7 + 0.35)
        if np.any(acc_mask):
            u_xa = d_vec[acc_mask] / d_h[acc_mask, None]
            cos_a1 = np.sum(u_xa * cx_vec[None, :], axis=1)  # cos(180 - alpha1) -> >= cos(50 deg)=0.642
            ang_score = np.clip((cos_a1 - 0.64) / 0.32, 0.0, 1.0)
            e_halogen -= float(np.sum(ang_score * np.clip((r_hal + 1.9 - d_h[acc_mask]) / 0.5, 0.0, 1.0)))

    # 6. Salt bridges & same-charge electrostatic clash
    e_salt_bridge = 0.0
    rec_chg_idx = np.where(np.abs(rec_ctx.charges) > 0.1)[0]
    lig_chg_idx = np.where(np.abs(lig_topo.charges) > 0.1)[0]
    if len(rec_chg_idx) > 0 and len(lig_chg_idx) > 0:
        d_chg = dmat[np.ix_(rec_chg_idx, lig_chg_idx)]
        q_prod = rec_ctx.charges[rec_chg_idx, None] * lig_topo.charges[None, lig_chg_idx]
        mask_sb = d_chg <= 4.5
        if np.any(mask_sb):
            # q_prod < 0 => stabilizing (-); q_prod > 0 => destabilizing (+)
            sb_term = q_prod * np.exp(-((np.maximum(d_chg, 2.5) - 2.9) / 0.8) ** 2) * mask_sb
            e_salt_bridge = float(np.sum(sb_term))
            # Mark ligands in salt bridge as satisfied H-bond/polar
            _, lj_sb = np.where(mask_sb & (q_prod < 0))
            if len(lj_sb) > 0:
                lig_has_hb[lig_chg_idx[lj_sb]] = True

    # 7. Buried unsatisfied polar desolvation penalty (>= 0)
    n_rec_neighbors = np.sum(dmat <= 4.5, axis=0)
    unsat_buried = lig_topo.is_polar_no & (~lig_has_hb) & (n_rec_neighbors >= 8)
    e_buried_polar = float(np.sum(unsat_buried * np.clip((n_rec_neighbors - 7) / 6.0, 0.0, 1.0)))

    # 8. Sinkhorn Optimal Transport distance between pocket hotspots and ligand pharmacophore cloud (>= 0)
    l_ph_idx = np.where(lig_topo.pharma_types >= 0)[0]
    if len(l_ph_idx) > 0:
        l_pts = lig_xyz[l_ph_idx]
        l_t = lig_topo.pharma_types[l_ph_idx]
        l_w = np.full(len(l_pts), 1.0 / len(l_pts), dtype=np.float64)
        C_geom = np.sqrt(np.sum((rec_ctx.hotspot_xyz[:, None, :] - l_pts[None, :, :]) ** 2, axis=2))
        type_mismatch = (rec_ctx.hotspot_types[:, None] != l_t[None, :]).astype(np.float64)
        C_ot = C_geom + 2.5 * type_mismatch
        e_sinkhorn = sinkhorn_log_distance(C_ot, rec_ctx.hotspot_weights, l_w, reg=1.6, n_iter=15)
    else:
        e_sinkhorn = 0.0

    # 9. Linear Response Theory Induced-Fit relaxation (Ikeguchi PRL 2005) -> <= 0
    # Guard against clash exploit: cap per-atom force norm at 3.0 kcal/(mol*A) and penalize clashes
    e_lrt_if = 0.0
    if len(rec_ctx.ca_xyz) >= 4:
        f_norms = np.linalg.norm(f_rec, axis=1, keepdims=True)
        f_capped = f_rec * np.minimum(1.0, 3.0 / np.maximum(f_norms, 1e-8))
        n_ca = len(rec_ctx.ca_xyz)
        f_ca = np.zeros((n_ca, 3), dtype=np.float64)
        np.add.at(f_ca, rec_ctx.atom_to_ca, f_capped)
        f_flat = f_ca.reshape(-1)
        relax = 0.5 * float(f_flat @ (rec_ctx.anm_cov @ f_flat))
        # Saturate smoothly via tanh so extreme clashes can't blow up relaxation
        e_lrt_if = -float(2.5 * np.tanh(relax / 10.0))

    return {
        "e_vina": e_vina,
        "e_hb_dir": e_hb_dir,
        "e_weak_hb": e_weak_hb,
        "e_pi_stack": e_pi_stack,
        "e_cation_pi": e_cation_pi,
        "e_halogen": e_halogen,
        "e_salt_bridge": e_salt_bridge,
        "e_buried_polar": e_buried_polar,
        "e_sinkhorn": e_sinkhorn,
        "e_lrt_if": e_lrt_if,
    }


def score_hf(features: dict[str, float], weights: dict[str, float]) -> float:
    s = features["e_vina"]
    for k in FEATURE_NAMES:
        s += weights.get(k, 0.0) * features[k]
    return float(s)
