"""Render 2x2 summary benchmark chart from verified JSON results (V0 -> V6)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"G:\Meu Drive\DOCKING_scoring")
RES = ROOT / "benchmark" / "results"
FIG_DIR = RES / "figures"
ART_FIG = Path(r"C:\Users\Administrador\.gemini\antigravity\brain\d1466ed5-829e-4c74-9d23-caead94d7478\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_FIG.mkdir(parents=True, exist_ok=True)

pb = json.loads((RES / "posebusters_v6" / "posebusters_summary.json").read_text(encoding="utf-8"))["methods"]
b2 = json.loads((RES / "bank2_40_v6" / "bank2_40_summary.json").read_text(encoding="utf-8"))["methods"]
b3b = json.loads((RES / "bank3b_screening" / "bank3b_summary.json").read_text(encoding="utf-8"))["overall"]
gpu_b = json.loads((RES / "bank3b_screening" / "gpu_batch_vs_bcl2.json").read_text(encoding="utf-8"))

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
fig.suptitle("Vina-KB Evolution (V0 -> V6) + AMD RX 9070 XT GPU: Verified Real Gains", fontsize=14, fontweight="bold", y=0.98)

# Panel A: PoseBusters N=227
ax = axes[0, 0]
pb_keys = ["v0_pb", "v4_s1_pb", "v4b_pb", "v6a_pb", "v6b_pb"]
pb_lbls = ["V0\n(exh=8)", "V4-S1\n(exh=4)", "V4b\n(6D RBF)", "V6a\n((6+4)D)", "V6b\n(LSE+LRT)"]
x = np.arange(len(pb_keys))
w = 0.36
top1 = [pb[k]["top1_2A_pct"] for k in pb_keys]
pbv = [pb[k]["pb_valid_2A_pct"] for k in pb_keys]
b1 = ax.bar(x - w/2, top1, w, label="Top-1 <= 2.0 A", color="#0284c7")
b2b = ax.bar(x + w/2, pbv, w, label="PB-Valid & <= 2.0 A", color="#16a34a")
ax.bar_label(b1, fmt="%.1f%%", fontsize=8, padding=2)
ax.bar_label(b2b, fmt="%.1f%%", fontsize=8, padding=2)
ax.set_xticks(x, pb_lbls)
ax.set_ylim(50, 88)
ax.set_ylabel("Success Rate (%)")
ax.set_title("A. PoseBusters Public Benchmark (N = 227)", fontweight="bold")
ax.legend(loc="lower right", frameon=True, fontsize=8)

# Panel B: Bank 2-40 Apo/Holo Cross-Docking
ax = axes[0, 1]
b2_keys = ["v0_cross", "v4b_cross", "v6_cross", "v0_holo"]
b2_lbls = ["V0 Cross\n(Apo)", "V4b Cross\n(Apo)", "V6 Cross\n(LSE+SoftCap)", "V0 Holo\n(Upper Bound)"]
x2 = np.arange(len(b2_keys))
w2 = 0.26
t1_b2 = [b2[k]["top1_2A_pct"] for k in b2_keys]
t3_b2 = [b2[k]["top3_2A_pct"] for k in b2_keys]
t9_b2 = [b2[k]["top9_2A_pct"] for k in b2_keys]
r1 = ax.bar(x2 - w2, t1_b2, w2, label="Top-1 <= 2.0 A", color="#6366f1")
r2 = ax.bar(x2, t3_b2, w2, label="Top-3 <= 2.0 A", color="#06b6d4")
r3 = ax.bar(x2 + w2, t9_b2, w2, label="Top-9 <= 2.0 A", color="#0d9488")
ax.bar_label(r1, fmt="%.1f%%", fontsize=7.5, padding=2)
ax.bar_label(r2, fmt="%.1f%%", fontsize=7.5, padding=2)
ax.bar_label(r3, fmt="%.1f%%", fontsize=7.5, padding=2)
ax.set_xticks(x2, b2_lbls)
ax.set_ylim(0, 78)
ax.set_ylabel("Success Rate (%)")
ax.set_title("B. Bank 2 Expanded Apo/Holo Cross-Docking (N = 40)", fontweight="bold")
ax.legend(loc="upper left", frameon=True, fontsize=8)

# Panel C: Bank 3B Low-Homology Virtual Screening (N=1,140 ChEMBL)
ax = axes[1, 0]
vs_keys = ["v0_screen", "v4_s1_screen", "v6a_screen"]
vs_lbls = ["V0 (exh=8)", "V4-S1 (exh=4)", "V6a (exh=4)"]
x3 = np.arange(len(vs_keys))
w3 = 0.25
ef1 = [b3b[k]["ef_1"] for k in vs_keys]
b20 = [b3b[k]["bedroc20"] * 10.0 for k in vs_keys]
b80 = [b3b[k]["bedroc80_5"] * 10.0 for k in vs_keys]
s1 = ax.bar(x3 - w3, ef1, w3, label="EF 1% (raw)", color="#f59e0b")
s2 = ax.bar(x3, b20, w3, label="BEDROC(20) x10", color="#ea580c")
s3 = ax.bar(x3 + w3, b80, w3, label="BEDROC(80.5) x10", color="#dc2626")
ax.bar_label(s1, fmt="%.2f", fontsize=8, padding=2)
ax.bar_label(s2, fmt="%.2f", fontsize=8, padding=2)
ax.bar_label(s3, fmt="%.2f", fontsize=8, padding=2)
ax.set_xticks(x3, vs_lbls)
ax.set_ylim(0, 5.4)
ax.set_ylabel("Enrichment / Scaled BEDROC")
ax.set_title("C. Bank 3B ChEMBL Low-Homology Screening (6 Targets, N=1,140)", fontweight="bold")
ax.legend(loc="upper right", frameon=True, fontsize=8)

# Panel D: RX 9070 XT GPU Speedups (verified test_v6 & test_gpu_batch_vs)
ax = axes[1, 1]
bench_lbls = ["32MA 7-State\nGrid Build", "6WFN_vs_2OB0\n7-State Grid Build", "BCL2 19k-Pose\nBatch Scoring"]
speedups = [17236.8 / 292.2, 25596.7 / 90.2, gpu_b["speedup"]]
cols = ["#9333ea", "#7c3aed", "#ec4899"]
bars = ax.bar(np.arange(3), speedups, width=0.52, color=cols)
ax.bar_label(bars, fmt="%.1fx", fontsize=9.5, fontweight="bold", padding=3)
ax.set_xticks(np.arange(3), bench_lbls)
ax.set_ylim(0, 330)
ax.set_ylabel("Speedup vs Host CPU (x)")
ax.set_title("D. AMD RX 9070 XT (HIP gfx1201) Verified Speedups", fontweight="bold")
ax.text(2, gpu_b["speedup"] + 28, f"{gpu_b['gpu_poses_per_sec']/1e6:.2f}M poses/s\nmax diff 9.3e-5 kcal/mol", ha="center", fontsize=8, color="#831843")

plt.tight_layout(rect=[0, 0, 1, 0.95])
out_p = FIG_DIR / "benchmark_gains_v0_to_v6.png"
fig.savefig(out_p, dpi=160)
shutil.copy2(out_p, ART_FIG / "benchmark_gains_v0_to_v6.png")
print(f"Saved {out_p}")
