"""Comprehensive Zero-Leakage Audit across Train-Pre2020 and all V0..V6 evaluation splits."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import inchi


def load_rows(p: str) -> list[dict[str, str]]:
    if not p or not Path(p).exists():
        return []
    return list(csv.DictReader(Path(p).open(encoding="utf-8")))


def key_sets(rows: list[dict[str, str]], holo_alt: bool = False) -> dict[str, set]:
    pdbs, ups, comps, up_ik = set(), set(), set(), set()
    for r in rows:
        if holo_alt:
            pdbs.add(r["holo_pdb"])
            pdbs.add(r["alt_pdb"])
            if r.get("alt_comp_id") and r["alt_comp_id"] != "APO":
                comps.add(r["alt_comp_id"])
        else:
            pdbs.add(r["pdb_id"])
        up = r.get("uniprot_id", "")
        if up:
            ups.add(up)
        cid = r.get("comp_id", "")
        if cid:
            comps.add(cid)
        ik = r.get("inchikey", "")
        if not ik and r.get("smiles"):
            m = Chem.MolFromSmiles(r["smiles"])
            if m is not None:
                ik = inchi.MolToInchiKey(m)
        if up and ik:
            up_ik.add((up, ik))
    return {"pdbs": pdbs, "uniprots": ups, "comps": comps, "up_ik": up_ik}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--bank1", required=True)
    parser.add_argument("--bank2", required=True)
    parser.add_argument("--bank4", required=True)
    parser.add_argument("--posebusters", default="")
    parser.add_argument("--bank3a", default="")
    parser.add_argument("--bank3b-targets", default="")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    tr = load_rows(args.train)
    b1 = load_rows(args.bank1)
    b2 = load_rows(args.bank2)
    b4 = load_rows(args.bank4)
    pb = load_rows(args.posebusters)
    b3a = load_rows(args.bank3a)
    b3b_t = load_rows(args.bank3b_targets)

    tr_s = key_sets(tr)
    b1_s = key_sets(b1)
    b2_s = key_sets(b2, holo_alt=True)
    b4_s = key_sets(b4)
    pb_s = key_sets(pb)
    b3a_cal_s = key_sets([r for r in b3a if r.get("split") == "cal_pre2020"])
    b3a_test_s = key_sets([r for r in b3a if r.get("split") == "test_post2020"])
    b3b_s = key_sets(b3b_t)

    checks = {}
    all_pass = True
    for name, s, strict_uniprot in [
        ("bank1", b1_s, True),
        ("bank2_40", b2_s, True),
        ("bank4", b4_s, True),
        ("posebusters", pb_s, False),
        ("bank3a_cal", b3a_cal_s, False),
        ("bank3a_test", b3a_test_s, False),
        ("bank3b_targets", b3b_s, True),
    ]:
        o_pdb = sorted(tr_s["pdbs"] & s["pdbs"])
        o_up = sorted(tr_s["uniprots"] & s["uniprots"])
        o_up_ik = sorted(list(tr_s["up_ik"] & s["up_ik"]))
        ok = (len(o_pdb) == 0) and (len(o_up_ik) == 0) and ((len(o_up) == 0) if strict_uniprot else True)
        if not ok:
            all_pass = False
        checks[f"train_pre2020_vs_{name}"] = {
            "pdb_overlap": o_pdb,
            "uniprot_overlap_count": len(o_up),
            "uniprot_overlap_forbidden": strict_uniprot,
            "uniprot_inchikey_overlap_count": len(o_up_ik),
            "passed": ok,
        }

    # Verify Bank 3A Cal vs Test temporal + PDB disjointness
    if b3a:
        cal_dates = [r["release_date"] for r in b3a if r.get("split") == "cal_pre2020"]
        test_dates = [r["release_date"] for r in b3a if r.get("split") == "test_post2020"]
        o_b3a_pdb = sorted(b3a_cal_s["pdbs"] & b3a_test_s["pdbs"])
        b3a_ok = (not cal_dates or max(cal_dates) < "2020-01-01") and (not test_dates or min(test_dates) >= "2020-01-01") and (len(o_b3a_pdb) == 0)
        if not b3a_ok:
            all_pass = False
        checks["bank3a_temporal_split"] = {
            "cal_max_date": max(cal_dates) if cal_dates else "",
            "test_min_date": min(test_dates) if test_dates else "",
            "pdb_overlap": o_b3a_pdb,
            "passed": b3a_ok,
        }

    report = {
        "zero_leakage_verified": all_pass,
        "counts": {
            "train_pre2020": len(tr),
            "bank1": len(b1),
            "bank2_40": len(b2),
            "bank4": len(b4),
            "posebusters": len(pb),
            "bank3a_cal": sum(1 for r in b3a if r.get("split") == "cal_pre2020"),
            "bank3a_test": sum(1 for r in b3a if r.get("split") == "test_post2020"),
            "bank3b_targets": len(b3b_t),
        },
        "checks": checks,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
