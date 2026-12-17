"""Context-aware 3D conformer ensemble generator & MMFF94s strain evaluator for Vina-KB."""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Lipinski, rdMolAlign, rdMolTransforms


PROLINE_AMIDE_SMARTS = Chem.MolFromSmarts("[#6;X4,X3]-[#6](=[#8])-[#7;R]")
ZBG_SMARTS = [
    ("thiol", Chem.MolFromSmarts("[#16X2H1,#16X1-]")),
    ("hydroxamate", Chem.MolFromSmarts("[#6](=[#8])-[#7]-[#8]")),
    ("carboxylate", Chem.MolFromSmarts("[#6](=[#8])-[#8X2H1,#8X1-]")),
    ("sulfonamide", Chem.MolFromSmarts("[#16](=[#8])(=[#8])-[#7]")),
    ("phosphinate", Chem.MolFromSmarts("[#15](=[#8])([#8X2H1,#8X1-])")),
    ("aromatic_n_donor", Chem.MolFromSmarts("[nX2H0;r5,r6]")),
]


def compute_max_ring_size(mol: Chem.Mol) -> int:
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    if not atom_rings:
        return 0
    return int(max(len(r) for r in atom_rings))


def ligand_has_zbg(mol: Chem.Mol) -> int:
    for _, pat in ZBG_SMARTS:
        if pat is not None and mol.HasSubstructMatch(pat):
            return 1
    return 0


def analyze_ligand_conformer_class(mol: Chem.Mol) -> dict[str, Any]:
    max_ring = compute_max_ring_size(mol)
    has_pro_amide = bool(PROLINE_AMIDE_SMARTS is not None and mol.HasSubstructMatch(PROLINE_AMIDE_SMARTS))
    n_rot = int(Lipinski.NumRotatableBonds(mol))
    n_heavy = int(mol.GetNumHeavyAtoms())
    has_zbg = bool(ligand_has_zbg(mol))

    if max_ring >= 19:
        strat = "macrocycle_ge19"
    elif 10 <= max_ring <= 18:
        strat = "macrocycle_10_18"
    elif has_pro_amide:
        strat = "proline_amide"
    elif n_rot >= 12:
        strat = "high_rotatable"
    else:
        strat = "standard"

    return {
        "max_ring_size": max_ring,
        "has_proline_amide": int(has_pro_amide),
        "n_rotatable_bonds": n_rot,
        "n_heavy": n_heavy,
        "lig_has_zbg": int(has_zbg),
        "conformer_strategy": strat,
    }


def _mmff_energies(mh: Chem.Mol) -> list[float]:
    energies = []
    res = AllChem.MMFFOptimizeMoleculeConfs(mh, numThreads=0, maxIters=250, mmffVariant="MMFF94s")
    for _, e in res:
        if np.isfinite(e):
            energies.append(float(e))
        else:
            energies.append(1e6)
    return energies


def _diverse_pick(mh_no_h: Chem.Mol, energies: list[float], max_k: int, rmsd_thresh: float = 0.60) -> list[int]:
    order = sorted(range(mh_no_h.GetNumConformers()), key=lambda idx: energies[idx])
    if not order:
        return []
    chosen = [order[0]]
    for cid in order[1:]:
        if len(chosen) >= max_k:
            break
        ok = True
        for prev in chosen:
            try:
                r = rdMolAlign.GetBestRMS(mh_no_h, mh_no_h, cid, prev)
            except Exception:
                r = rdMolAlign.AlignMol(mh_no_h, mh_no_h, cid, prev)
            if r < rmsd_thresh:
                ok = False
                break
        if ok:
            chosen.append(cid)
    return chosen


def generate_conformer_ensemble(
    mol_no_h: Chem.Mol,
    seed: int = 42,
    max_k: int = 10,
) -> dict[str, Any]:
    """Generate clean MMFF94s-minimized 3D conformers from 2D graph according to ligand class."""
    info = analyze_ligand_conformer_class(mol_no_h)
    strat = info["conformer_strategy"]

    mol_clean = Chem.MolFromSmiles(Chem.MolToSmiles(mol_no_h))
    if mol_clean is None:
        mol_clean = Chem.Mol(mol_no_h)
        mol_clean.RemoveAllConformers()
    mh = Chem.AddHs(mol_clean)

    use_mc = strat in ("macrocycle_10_18", "macrocycle_ge19")
    if use_mc:
        n_trials = 50
        k_keep = max_k
    elif strat == "proline_amide":
        n_trials = 50
        k_keep = 2
    elif strat == "high_rotatable":
        n_trials = 25
        k_keep = 3
    else:
        n_trials = 10
        k_keep = 1

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if use_mc:
        params.useMacrocycleTorsions = True
        if info["n_heavy"] >= 45 or strat == "macrocycle_ge19":
            params.useRandomCoords = True

    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=n_trials, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=max(10, n_trials // 2), params=params))
    if not cids:
        rc = AllChem.EmbedMolecule(mh, useRandomCoords=True, randomSeed=int(seed))
        if rc != 0:
            raise ValueError("RDKit failed to embed 3D coordinates for ligand")

    energies = _mmff_energies(mh)
    e_min = min(energies) if energies else 0.0
    mh_heavy = Chem.RemoveHs(mh)

    out_confs = []
    if strat == "proline_amide":
        matches = mol_clean.GetSubstructMatches(PROLINE_AMIDE_SMARTS)
        best_trans: tuple[int, float] | None = None
        best_cis: tuple[int, float] | None = None
        for cid in range(mh_heavy.GetNumConformers()):
            conf = mh_heavy.GetConformer(cid)
            is_trans = True
            for a0, a1, _, a3 in matches:
                n_atom = mol_clean.GetAtomWithIdx(a3)
                # Prefer the proline ring C-alpha neighbor (higher heavy-atom degree) to match IUPAC omega
                n_nbrs = sorted(
                    [nb.GetIdx() for nb in n_atom.GetNeighbors() if nb.GetIdx() != a1],
                    key=lambda idx: mol_clean.GetAtomWithIdx(idx).GetDegree(),
                    reverse=True,
                )
                if not n_nbrs:
                    continue
                try:
                    om = abs(rdMolTransforms.GetDihedralDeg(conf, a0, a1, a3, n_nbrs[0]))
                    if om < 120.0:
                        is_trans = False
                except Exception:
                    pass
            de = energies[cid] - e_min
            if is_trans:
                if best_trans is None or de < best_trans[1]:
                    best_trans = (cid, de)
            else:
                if best_cis is None or de < best_cis[1]:
                    best_cis = (cid, de)

        # Build explicit complementary rotamer (cis <-> trans) if ETKDGv3 sampled only one state
        extra_confs: list[tuple[Chem.Mol, float, int]] = []
        base_pick = best_trans if best_trans is not None else best_cis
        if (best_cis is None or best_trans is None) and base_pick is not None and matches:
            a0, a1, _, a3 = matches[0]
            n_nbrs = sorted(
                [nb.GetIdx() for nb in mol_clean.GetAtomWithIdx(a3).GetNeighbors() if nb.GetIdx() != a1],
                key=lambda idx: mol_clean.GetAtomWithIdx(idx).GetDegree(),
                reverse=True,
            )
            if n_nbrs:
                want_cis = (best_cis is None)
                target_deg = 0.0 if want_cis else 180.0
                flip_mh = Chem.Mol(mh)
                base_conf = mh.GetConformer(base_pick[0])
                flip_mh.RemoveAllConformers()
                c_tmp = Chem.Conformer(flip_mh.GetNumAtoms())
                for i in range(flip_mh.GetNumAtoms()):
                    c_tmp.SetAtomPosition(i, base_conf.GetAtomPosition(i))
                flip_mh.AddConformer(c_tmp, assignId=True)
                try:
                    rdMolTransforms.SetDihedralDeg(flip_mh.GetConformer(0), a0, a1, a3, n_nbrs[0], target_deg)
                    res_flip = AllChem.MMFFOptimizeMoleculeConfs(flip_mh, numThreads=0, maxIters=250, mmffVariant="MMFF94s")
                    e_flip = float(res_flip[0][1]) if (res_flip and np.isfinite(res_flip[0][1])) else (e_min + 2.5)
                    # Verify dihedral stayed on target side after minimization
                    flip_heavy = Chem.RemoveHs(flip_mh)
                    om_after = abs(rdMolTransforms.GetDihedralDeg(flip_heavy.GetConformer(0), a0, a1, a3, n_nbrs[0]))
                    if (want_cis and om_after < 90.0) or ((not want_cis) and om_after >= 90.0):
                        e_ref_min = min(e_min, e_flip)
                        extra_confs.append((flip_heavy, max(0.0, e_flip - e_ref_min), mh_heavy.GetNumConformers()))
                except Exception:
                    pass

        for cid_pick in [x for x in (best_trans, best_cis) if x is not None]:
            sub = Chem.Mol(mh_heavy)
            conf_src = mh_heavy.GetConformer(cid_pick[0])
            sub.RemoveAllConformers()
            c_new = Chem.Conformer(sub.GetNumAtoms())
            for i in range(sub.GetNumAtoms()):
                c_new.SetAtomPosition(i, conf_src.GetAtomPosition(i))
            sub.AddConformer(c_new, assignId=True)
            out_confs.append({
                "mol": sub,
                "delta_e_strain": round(float(max(0.0, cid_pick[1])), 4),
                "conf_id": int(cid_pick[0]),
            })
        for ex_mol, ex_de, ex_cid in extra_confs:
            out_confs.append({
                "mol": ex_mol,
                "delta_e_strain": round(float(max(0.0, ex_de)), 4),
                "conf_id": int(ex_cid),
            })
        if not out_confs:
            c_idxs = _diverse_pick(mh_heavy, energies, k_keep, 0.5)
            for c in c_idxs:
                sub = Chem.Mol(mh_heavy)
                conf_src = mh_heavy.GetConformer(c)
                sub.RemoveAllConformers()
                c_new = Chem.Conformer(sub.GetNumAtoms())
                for i in range(sub.GetNumAtoms()):
                    c_new.SetAtomPosition(i, conf_src.GetAtomPosition(i))
                sub.AddConformer(c_new, assignId=True)
                out_confs.append({
                    "mol": sub,
                    "delta_e_strain": round(float(max(0.0, energies[c] - e_min)), 4),
                    "conf_id": int(c),
                })
    else:
        rmsd_thr = 0.75 if use_mc else 0.60
        c_idxs = _diverse_pick(mh_heavy, energies, k_keep, rmsd_thr)
        for cid in c_idxs:
            sub = Chem.Mol(mh_heavy)
            conf_src = mh_heavy.GetConformer(cid)
            sub.RemoveAllConformers()
            c_new = Chem.Conformer(sub.GetNumAtoms())
            for i in range(sub.GetNumAtoms()):
                c_new.SetAtomPosition(i, conf_src.GetAtomPosition(i))
            sub.AddConformer(c_new, assignId=True)
            out_confs.append({
                "mol": sub,
                "delta_e_strain": round(float(max(0.0, energies[cid] - e_min)), 4),
                "conf_id": int(cid),
            })

    return {
        **info,
        "conformers": out_confs,
        "e_mmff_min": round(float(e_min), 4),
    }
