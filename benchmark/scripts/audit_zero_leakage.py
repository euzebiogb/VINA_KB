"""Programmatic zero-leakage verification across Train-Pre2020, Bank 1, Bank 2, and Bank 4."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--bank1", required=True)
    parser.add_argument("--bank2", required=True)
    parser.add_argument("--bank4", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    tr = list(csv.DictReader(Path(args.train).open(encoding="utf-8")))
    b1 = list(csv.DictReader(Path(args.bank1).open(encoding="utf-8")))
    b2 = list(csv.DictReader(Path(args.bank2).open(encoding="utf-8")))
    b4 = list(csv.DictReader(Path(args.bank4).open(encoding="utf-8")))

    splits = {
        "train_pre2020": {
            "pdbs": {r["pdb_id"] for r in tr},
            "uniprots": {r["uniprot_id"] for r in tr},
            "comps": {r["comp_id"] for r in tr},
            "max_date": max(r["release_date"] for r in tr),
            "n": len(tr),
        },
        "bank1": {
            "pdbs": {r["pdb_id"] for r in b1},
            "uniprots": {r["uniprot_id"] for r in b1},
            "comps": {r["comp_id"] for r in b1},
            "min_date": min(r["release_date"] for r in b1),
            "n": len(b1),
        },
        "bank2": {
            "pdbs": {r["holo_pdb"] for r in b2} | {r["alt_pdb"] for r in b2},
            "uniprots": {r["uniprot_id"] for r in b2},
            "comps": {r["comp_id"] for r in b2} | {r["alt_comp_id"] for r in b2 if r.get("alt_comp_id") and r["alt_comp_id"] != "APO"},
            "n": len(b2),
        },
        "bank4": {
            "pdbs": {r["pdb_id"] for r in b4},
            "uniprots": {r["uniprot_id"] for r in b4},
            "comps": {r["comp_id"] for r in b4},
            "min_date": min(r["release_date"] for r in b4),
            "n": len(b4),
        },
    }

    names = list(splits.keys())
    overlaps = {}
    all_zero = True
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            o_pdb = sorted(splits[a]["pdbs"] & splits[b]["pdbs"])
            o_up = sorted(splits[a]["uniprots"] & splits[b]["uniprots"])
            o_cmp = sorted(splits[a]["comps"] & splits[b]["comps"])
            if o_pdb or o_up or o_cmp:
                all_zero = False
            overlaps[f"{a}_vs_{b}"] = {"pdb": o_pdb, "uniprot": o_up, "comp_id": o_cmp}

    report = {
        "zero_leakage_verified": all_zero,
        "counts": {k: splits[k]["n"] for k in names},
        "dates": {
            "train_max_date": splits["train_pre2020"]["max_date"],
            "bank1_min_date": splits["bank1"]["min_date"],
            "bank4_min_date": splits["bank4"]["min_date"],
        },
        "overlaps": overlaps,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    assert all_zero, f"Leakage detected: {overlaps}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
