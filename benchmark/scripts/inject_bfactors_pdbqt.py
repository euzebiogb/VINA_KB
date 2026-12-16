"""Inject crystallographic B-factors from receptor.pdb into receptor.pdbqt cols 61-66."""

from __future__ import annotations

import csv
from pathlib import Path


def inject_complex(cdir: Path) -> tuple[int, int]:
    rec_pdb = cdir / "receptor.pdb"
    rec_pdbqt = cdir / "receptor.pdbqt"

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


def main() -> int:
    bank_dir = Path(r"G:\Meu Drive\DOCKING_scoring\benchmark\bank1_redocking")
    rows = list(csv.DictReader((bank_dir / "bank1_manifest.csv").open(encoding="utf-8")))
    min_pct = 100.0
    for r in rows:
        pid = r["pdb_id"]
        m, tot = inject_complex(bank_dir / "complexes" / pid)
        pct = 100.0 * m / max(1, tot)
        min_pct = min(min_pct, pct)
    print(f"Injected crystal B-factors across {len(rows)} Bank 1 receptor.pdbqt files (min match rate: {min_pct:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
