"""Summarize Bank 2 Apo/Holo Cross-Docking benchmark into bank2_report.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path

RES_DIR = Path(r"G:\Meu Drive\DOCKING_scoring\benchmark\results\bank2_crossdocking")
TAGS = [
    ("V0_holo", "V0 (Holo Upper-Bound Redock)"),
    ("V0_cross", "V0 (Vanilla Vina 1.1.2 Cross-Dock)"),
    ("V3a_cross", "V3a (C++ SVGD + MAP-Elites + CMA)"),
    ("V3b_cross", "V3b (V3a + B-Factor DRO 0.35)"),
    ("V3b_dro06_cross", "V3b-DRO0.6 (V3a + B-Factor DRO 0.60)"),
    ("V4a_cross", "V4a (C++ V3b + V2.1 HF Rescore)"),
    ("V4b_cross", "V4b (C++ V3b + V2.1 6D MF-RBF)"),
    ("V4_fast_s1_cross", "V4-S1 (Fast ex=4 + V2.1 Rescore)"),
]


def main() -> int:
    summaries = {}
    csv_by_tag = {}
    for tag, _ in TAGS:
        sf = RES_DIR / f"{tag}_summary.json"
        cf = RES_DIR / f"{tag}_results.csv"
        if sf.exists() and cf.exists():
            summaries[tag] = json.loads(sf.read_text(encoding="utf-8"))
            csv_by_tag[tag] = {r["pair_id"]: r for r in csv.DictReader(cf.open(encoding="utf-8"))}

    lines = [
        "# Bank 2 Cross-Docking Report (20 True Apo-Holo Pairs)",
        "",
        "## Overall Performance vs. Vanilla Vina (`V0_cross`) and Holo Upper Bound (`V0_holo`)",
        "",
        "| Pipeline | Top-1 <= 2.0A | Top-3 <= 2.0A | Top-9 <= 2.0A | Top-1 <= 2.5A | Med RMSD | Clashing (<2A) Top-1 | Large Deform (>=1A) Top-1 | Time (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, label in TAGS:
        if tag not in summaries:
            continue
        s = summaries[tag]
        ov = s["overall"]
        cl = s["by_clash"]["clashing_alt_lt_2_0A"]
        df = s["by_deform"]["large_deform_ge_1_0A"]
        lines.append(
            f"| **{label}** | **{ov['top1_2A_pct']:.1f}%** | {ov['top3_2A_pct']:.1f}% | {ov['top9_2A_pct']:.1f}% | "
            f"{ov['top1_2_5A_pct']:.1f}% | **{ov['rmsd_top1_median']:.3f} A** | "
            f"{cl.get('top1_2A_pct', 0):.1f}% | {df.get('top1_2A_pct', 0):.1f}% | {ov['time_mean_ms']:.0f} |"
        )

    if "V0_cross" in csv_by_tag and "V4b_cross" in csv_by_tag:
        v0 = csv_by_tag["V0_cross"]
        v4 = csv_by_tag["V4b_cross"]
        rescues, losses = [], []
        for pid in sorted(v0.keys()):
            r0, r4 = float(v0[pid]["rmsd_top1"]), float(v4[pid]["rmsd_top1"])
            if r0 > 2.0 and r4 <= 2.0:
                rescues.append(f"`{pid}` ({r0:.2f} -> {r4:.2f} A)")
            elif r0 <= 2.0 and r4 > 2.0:
                losses.append(f"`{pid}` ({r0:.2f} -> {r4:.2f} A)")
        lines += [
            "",
            "## Head-to-Head (`V4b_cross` vs `V0_cross`)",
            f"- **Rescues (V0 > 2.0 A -> V4b <= 2.0 A):** {len(rescues)} — {', '.join(rescues) if rescues else 'None'}",
            f"- **Regressions (V0 <= 2.0 A -> V4b > 2.0 A):** {len(losses)} — {', '.join(losses) if losses else 'None'}",
        ]

    out_md = RES_DIR / "bank2_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
