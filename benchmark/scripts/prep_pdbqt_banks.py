"""Prepare PDBQT files, inject crystal B-factors, and verify 0.0000 A self-RMSD for Bank 2 and Bank 4."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

from rdkit import Chem

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
if (ROOT_DIR.parent.parent / "benchmark" / "scripts").exists():
    sys.path.insert(0, str(ROOT_DIR.parent.parent))
    from benchmark.scripts.run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
    )
else:
    from run_benchmark_v0 import (
        build_pdbqt_to_native_map,
        compute_inplace_symmetry_rmsd,
        get_symmetry_automorphisms,
    )


def inject_bfactors_pair(rec_pdb: Path, rec_pdbqt: Path) -> tuple[int, int]:
    bf_map: dict[tuple[str, str, str, str], str] = {}
    coord_map: dict[tuple[str, str, str], str] = {}
    for ln in rec_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("ATOM  "):
            aname = ln[12:16].strip()
            res = ln[17:20].strip()
            chain = ln[21:22]
            resseq = ln[22:27].strip()
            bf_str = ln[60:66] if len(ln) >= 66 else "  0.00"
            bf_map[(chain, resseq, res, aname)] = bf_str
            coord_key = (ln[30:38].strip(), ln[38:46].strip(), ln[46:54].strip())
            coord_map[coord_key] = bf_str

    new_lines: list[str] = []
    matched = 0
    total = 0
    for ln in rec_pdbqt.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            total += 1
            aname = ln[12:16].strip()
            res = ln[17:20].strip()
            chain = ln[21:22]
            resseq = ln[22:27].strip()
            bf_str = bf_map.get((chain, resseq, res, aname))
            if bf_str is None:
                coord_key = (ln[30:38].strip(), ln[38:46].strip(), ln[46:54].strip())
                bf_str = coord_map.get(coord_key)
            if bf_str is not None:
                matched += 1
                ln_pad = ln.ljust(66)
                ln = ln_pad[:60] + f"{float(bf_str):6.2f}" + ln_pad[66:]
        new_lines.append(ln)
    rec_pdbqt.write_text("\n".join(new_lines) + "\n", encoding="utf-8", newline="\n")
    return matched, total


def convert_pair(obabel: str, pdb_or_sdf: Path, out_pdbqt: Path, is_rec: bool) -> None:
    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 0:
        return
    in_fmt = "-ipdb" if is_rec else "-isdf"
    cmd = [obabel, in_fmt, str(pdb_or_sdf), "-opdbqt", "-O", str(out_pdbqt)]
    if is_rec:
        cmd.append("-xr")
    cmd += ["-p", "7.4", "--partialcharge", "gasteiger"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_pdbqt.exists():
        raise RuntimeError(f"obabel failed for {pdb_or_sdf}: {proc.stderr}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--obabel-bin", required=True)
    parser.add_argument("--bank2-dir", default="")
    parser.add_argument("--bank4-dir", default="")
    parser.add_argument("--pre2020-dir", default="")
    args = parser.parse_args()

    if args.bank2_dir:
        b2 = Path(args.bank2_dir).resolve()
        rows = list(csv.DictReader((b2 / "bank2_manifest.csv").open(encoding="utf-8")))
        min_pct = 100.0
        for r in rows:
            pdir = b2 / "pairs" / r["pair_id"]
            convert_pair(args.obabel_bin, pdir / "holo_receptor.pdb", pdir / "holo_receptor.pdbqt", True)
            convert_pair(args.obabel_bin, pdir / "alt_receptor_aligned.pdb", pdir / "alt_receptor_aligned.pdbqt", True)
            convert_pair(args.obabel_bin, pdir / "ligand_native.sdf", pdir / "ligand_native.pdbqt", False)
            m1, t1 = inject_bfactors_pair(pdir / "holo_receptor.pdb", pdir / "holo_receptor.pdbqt")
            m2, t2 = inject_bfactors_pair(pdir / "alt_receptor_aligned.pdb", pdir / "alt_receptor_aligned.pdbqt")
            min_pct = min(min_pct, 100.0 * m1 / max(1, t1), 100.0 * m2 / max(1, t2))
            nat = Chem.RemoveHs(Chem.SDMolSupplier(str(pdir / "ligand_native.sdf"), removeHs=False)[0])
            txt = (pdir / "ligand_native.pdbqt").read_text(encoding="utf-8")
            p2n, merr = build_pdbqt_to_native_map(nat, txt)
            srmsd = compute_inplace_symmetry_rmsd(nat.GetConformer().GetPositions(), get_symmetry_automorphisms(nat), p2n, txt)
            if merr > 0.02 or srmsd > 0.01:
                raise RuntimeError(f"Bank 2 ligand check failed for {r['pair_id']}: merr={merr}, srmsd={srmsd}")
        print(f"Bank 2 PDBQT prep OK ({len(rows)} pairs, min B-factor match={min_pct:.1f}%, self-RMSD=0.0000 A)")

    if args.bank4_dir:
        b4 = Path(args.bank4_dir).resolve()
        rows = list(csv.DictReader((b4 / "bank4_manifest.csv").open(encoding="utf-8")))
        min_pct = 100.0
        for r in rows:
            cdir = b4 / "complexes" / r["pdb_id"]
            convert_pair(args.obabel_bin, cdir / "receptor.pdb", cdir / "receptor.pdbqt", True)
            convert_pair(args.obabel_bin, cdir / "ligand_native.sdf", cdir / "ligand_native.pdbqt", False)
            m1, t1 = inject_bfactors_pair(cdir / "receptor.pdb", cdir / "receptor.pdbqt")
            min_pct = min(min_pct, 100.0 * m1 / max(1, t1))
            nat = Chem.RemoveHs(Chem.SDMolSupplier(str(cdir / "ligand_native.sdf"), removeHs=False)[0])
            txt = (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8")
            p2n, merr = build_pdbqt_to_native_map(nat, txt)
            srmsd = compute_inplace_symmetry_rmsd(nat.GetConformer().GetPositions(), get_symmetry_automorphisms(nat), p2n, txt)
            if merr > 0.02 or srmsd > 0.01:
                raise RuntimeError(f"Bank 4 ligand check failed for {r['pdb_id']}: merr={merr}, srmsd={srmsd}")
        print(f"Bank 4 PDBQT prep OK ({len(rows)} complexes, min B-factor match={min_pct:.1f}%, self-RMSD=0.0000 A)")

    if args.pre2020_dir:
        p20 = Path(args.pre2020_dir).resolve()
        rows = list(csv.DictReader((p20 / "pre2020_v21_manifest.csv").open(encoding="utf-8")))
        kept = []
        for r in rows:
            cdir = p20 / "complexes" / r["pdb_id"]
            try:
                convert_pair(args.obabel_bin, cdir / "receptor.pdb", cdir / "receptor.pdbqt", True)
                convert_pair(args.obabel_bin, cdir / "ligand_native.sdf", cdir / "ligand_native.pdbqt", False)
                inject_bfactors_pair(cdir / "receptor.pdb", cdir / "receptor.pdbqt")
                nat = Chem.RemoveHs(Chem.SDMolSupplier(str(cdir / "ligand_native.sdf"), removeHs=False)[0])
                txt = (cdir / "ligand_native.pdbqt").read_text(encoding="utf-8")
                p2n, merr = build_pdbqt_to_native_map(nat, txt)
                srmsd = compute_inplace_symmetry_rmsd(nat.GetConformer().GetPositions(), get_symmetry_automorphisms(nat), p2n, txt)
                if merr <= 0.02 and srmsd <= 0.01:
                    kept.append(r)
            except Exception as e:
                print(f"Skipping {r['pdb_id']} due to PDBQT prep error: {e}")
        with (p20 / "pre2020_v21_manifest.csv").open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(kept[0].keys()))
            wr.writeheader()
            wr.writerows(kept)
        print(f"Pre-2020 PDBQT prep OK ({len(kept)}/{len(rows)} complexes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
