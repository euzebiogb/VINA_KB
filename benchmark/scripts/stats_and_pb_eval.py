"""Statistical helpers (McNemar exact, Wilcoxon signed-rank, 10k bootstrap CI, PoseBusters validity, VS metrics)."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def mcnemar_exact(succ_a: Sequence[int], succ_b: Sequence[int]) -> dict[str, float | int]:
    """Two-sided exact binomial McNemar test comparing binary success indicators B vs A."""
    a = np.asarray(succ_a, dtype=int)
    b = np.asarray(succ_b, dtype=int)
    n01 = int(np.sum((a == 0) & (b == 1)))  # improved: B right, A wrong
    n10 = int(np.sum((a == 1) & (b == 0)))  # regressed: A right, B wrong
    n = n01 + n10
    if n == 0:
        return {"improved": 0, "regressed": 0, "p_value": 1.0}
    k = min(n01, n10)
    # Two-sided binomial p = 2 * sum_{i=0}^k C(n, i) * 0.5^n
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {"improved": n01, "regressed": n10, "p_value": float(min(1.0, p))}


def wilcoxon_p(vals_a: Sequence[float], vals_b: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank test p-value (using scipy when present, else normal approx)."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diff = b - a
    nz = diff[np.abs(diff) > 1e-9]
    if len(nz) < 3:
        return 1.0
    try:
        from scipy.stats import wilcoxon
        res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return float(res.pvalue)
    except Exception:
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
        w_pos = float(np.sum(ranks[nz > 0]))
        n = len(nz)
        mean = n * (n + 1) / 4.0
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        z = (w_pos - mean) / max(1e-9, sd)
        return float(math.erfc(abs(z) / math.sqrt(2.0)))


def bootstrap_ci(vals: Sequence[float], stat_fn=np.mean, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = stat_fn(arr[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(stat_fn(arr)), float(lo), float(hi)


def compute_vs_metrics(scores_asc: Sequence[float], labels: Sequence[int]) -> dict[str, float]:
    """Lower energy score = better predicted binder."""
    s = np.asarray(scores_asc, dtype=float)
    y = np.asarray(labels, dtype=int)
    order = np.argsort(s, kind="mergesort")
    y_sorted = y[order]
    n_tot = len(y_sorted)
    n_act = int(np.sum(y_sorted))
    if n_act == 0 or n_act == n_tot:
        return {"auroc": 0.5, "bedroc20": 0.0, "bedroc80_5": 0.0, "ef_1": 0.0, "ef_5": 0.0, "ef_10": 0.0, "logauc": 0.0}

    # Exact ROC AUC via Mann-Whitney U
    ranks = np.arange(1, n_tot + 1, dtype=float)
    # Handle ties via average rank of sorted scores
    s_ord = s[order]
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and abs(s_ord[j] - s_ord[i]) < 1e-12:
            j += 1
        if j - i > 1:
            ranks[i:j] = float(np.mean(ranks[i:j]))
        i = j
    # Note rank 1 is lowest energy (best), so higher rank = worse -> invert for positive class
    n_inact = n_tot - n_act
    r_act = np.sum((n_tot + 1.0) - ranks[y_sorted == 1])
    auroc = float((r_act - n_act * (n_act + 1) / 2.0) / (n_act * n_inact))

    def bedroc(alpha: float) -> float:
        ra = float(n_act) / n_tot
        act_pos = np.where(y_sorted == 1)[0] + 1.0
        rel_x = act_pos / n_tot
        s_sum = float(np.sum(np.exp(-alpha * rel_x)))
        rie = (s_sum / n_act) * (alpha / (1.0 - math.exp(-alpha)))
        # Approximate Rie_max and Rie_min normalization (Truchon & Bayly 2007)
        factor = ra * math.sinh(alpha / 2.0) / (math.cosh(alpha / 2.0) - math.cosh(alpha / 2.0 - alpha * ra))
        rie_max = (1.0 - math.exp(-alpha * ra)) / (ra * (1.0 - math.exp(-alpha)))
        rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha)))
        denom = max(1e-12, rie_max - rie_min)
        _ = factor
        return float(max(0.0, min(1.0, (rie - rie_min) / denom)))

    def ef(frac: float) -> float:
        k = max(1, int(math.ceil(frac * n_tot)))
        hits = int(np.sum(y_sorted[:k]))
        return float((hits / k) / (n_act / n_tot))

    # Adjusted LogAUC over [0.001, 1.0]
    lam = 0.001
    fprs = np.linspace(lam, 1.0, 400)
    tprs = []
    cum_act = np.cumsum(y_sorted)
    cum_dec = np.cumsum(1 - y_sorted)
    for fp in fprs:
        idx_f = int(np.searchsorted(cum_dec / n_inact, fp, side="left"))
        idx_f = min(idx_f, n_tot - 1)
        tprs.append(float(cum_act[idx_f]) / n_act)
    log_x = np.log10(fprs)
    logauc = float(np.trapezoid(tprs, log_x) / (0.0 - math.log10(lam)))

    return {
        "auroc": round(auroc, 4),
        "bedroc20": round(bedroc(20.0), 4),
        "bedroc80_5": round(bedroc(80.5), 4),
        "ef_1": round(ef(0.01), 3),
        "ef_5": round(ef(0.05), 3),
        "ef_10": round(ef(0.10), 3),
        "logauc": round(logauc, 4),
    }


def check_posebusters_validity(
    mol_3d_ref: Chem.Mol,
    coords_heavy: np.ndarray,
    rec_xyz: np.ndarray,
    rec_vdw: np.ndarray,
    lig_vdw: np.ndarray,
) -> dict[str, bool]:
    """Verify PoseBusters physical chemistry & steric validity checks on a docked pose."""
    mol = Chem.Mol(mol_3d_ref)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for idx in range(mol.GetNumAtoms()):
        x, y, z = float(coords_heavy[idx, 0]), float(coords_heavy[idx, 1]), float(coords_heavy[idx, 2])
        conf.SetAtomPosition(idx, Chem.rdGeometry.Point3D(x, y, z))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)

    # 1. RDKit sanitization & connected single component
    sanitized_ok = True
    try:
        Chem.SanitizeMol(Chem.Mol(mol))
        if len(Chem.GetMolFrags(mol)) != 1:
            sanitized_ok = False
    except Exception:
        sanitized_ok = False

    # 2. Bond lengths & non-bonded internal steric clashes (distance >= 0.70 * sum_vdw)
    bond_ok = True
    clash_internal_ok = True
    bonded_set: set[tuple[int, int]] = set()
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonded_set.add((min(i, j), max(i, j)))
        d = float(np.linalg.norm(coords_heavy[i] - coords_heavy[j]))
        # Expected covalent heavy-heavy bond length ~1.10 to 2.05 A (with S/P/Br/I)
        if not (0.95 <= d <= 2.30):
            bond_ok = False
    n = mol.GetNumAtoms()
    # 1-3 exclusion for internal non-bonded clash check
    excl: set[tuple[int, int]] = set(bonded_set)
    for a in range(n):
        nbrs = [nb.GetIdx() for nb in mol.GetAtomWithIdx(a).GetNeighbors()]
        for u in range(len(nbrs)):
            for v in range(u + 1, len(nbrs)):
                excl.add((min(nbrs[u], nbrs[v]), max(nbrs[u], nbrs[v])))
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in excl:
                continue
            d = float(np.linalg.norm(coords_heavy[i] - coords_heavy[j]))
            if d < 0.70 * (lig_vdw[i] + lig_vdw[j]):
                clash_internal_ok = False
                break

    # 3. Aromatic ring planarity (max out-of-plane deviation <= 0.25 A)
    flat_ok = True
    for ring in Chem.GetSymmSSSR(mol):
        if len(ring) >= 5 and all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            pts = coords_heavy[list(ring)]
            pts0 = pts - np.mean(pts, axis=0)
            _, _, vt = np.linalg.svd(pts0)
            dev = float(np.max(np.abs(pts0 @ vt[-1])))
            if dev > 0.25:
                flat_ok = False
                break

    # 4. Protein-ligand steric clash check (all pairs d >= 0.70 * (r_rec + r_lig)),
    #    exempting physical metal coordination bonds (rec_vdw <= 1.35 and lig donor N/O/S in 1.70..2.65 A)
    dmat = np.sqrt(np.sum((rec_xyz[:, None, :] - coords_heavy[None, :, :]) ** 2, axis=2))
    rsum = rec_vdw[:, None] + lig_vdw[None, :]
    ratios = dmat / np.maximum(rsum, 1e-6)
    if len(rec_xyz) > 0:
        lig_zbg = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 16) for i in range(n)], dtype=bool)
        rec_met = rec_vdw <= 1.35
        coord_ok = rec_met[:, None] & lig_zbg[None, :] & (dmat >= 1.70) & (dmat <= 2.65)
        ratios = np.where(coord_ok, np.maximum(ratios, 0.75), ratios)
    clash_protein_ok = bool(np.min(ratios) >= 0.70) if len(rec_xyz) > 0 else True

    pb_valid = sanitized_ok and bond_ok and clash_internal_ok and flat_ok and clash_protein_ok
    return {
        "sanitized_ok": sanitized_ok,
        "bond_ok": bond_ok,
        "clash_internal_ok": clash_internal_ok,
        "flat_ok": flat_ok,
        "clash_protein_ok": clash_protein_ok,
        "pb_valid": pb_valid,
    }
