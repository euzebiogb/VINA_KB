#!/usr/bin/env python3
"""Generate publication-grade English GitHub figures for Vina-KB V9.1:
1. vina_kb_v91_master_benchmark.png (4-panel comprehensive validation & zero-leakage benchmark)
2. vina_kb_v91_pipeline_architecture.png (didactic chronological pipeline architecture & --mode auto flowchart)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd


def plot_master_benchmark(
    ood_csv: Path,
    recent_csv: Path,
    pb_json: Path,
    out_png: Path,
) -> None:
    ood_df = pd.read_csv(ood_csv).set_index("cohort")
    rec_df = pd.read_csv(recent_csv).set_index("domain")
    pb = json.loads(pb_json.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.885, bottom=0.075, wspace=0.19, hspace=0.35)

    fig.suptitle(
        "Vina-KB V9.1: Blind Multi-Domain Docking Benchmarks & Conformal Self-Critique",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    fig.text(
        0.5,
        0.924,
        "Zero-leakage validation: w_metal_coord=0.25 & lambda_strain=0.075 calibrated on 31 disjoint RCSB PDBs (0 overlap with 621 train/test PDBs; SMILES -> 3D ligands)",
        ha="center",
        fontsize=10.0,
        color="#475569",
    )

    c_v0 = "#64748B"      # Slate gray: Vanilla Vina V0
    c_prev = "#F59E0B"    # Amber: Prior Vina-KB V4/V8
    c_v9 = "#0F766E"      # Deep teal: Vina-KB V9.1
    c_blue = "#1D4ED8"    # Royal blue: High-Confidence
    c_red = "#DC2626"     # Crimson: Intractable-Case / OOD

    # ------------------------------------------------------------------
    # PANEL A: PoseBusters (N=227) & Bank 3B Screening Enrichment
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor("#F8FAFC")
    metrics_a = ["Top-1 <= 2.0 A\n(PoseBusters)", "PB-Valid & <= 2.0 A\n(PoseBusters)", "Physical Validity\n(PB-Valid)"]
    v0_a = [73.6, 64.3, 84.6]
    v8_a = [77.5, 76.7, 98.7]
    v9_a = [float(pb["top1_2A_v8a_pct"]), float(pb["pb_valid_2A_pct"]), float(pb["pb_valid_pct"])]

    x = np.arange(len(metrics_a))
    w = 0.25
    b1 = ax.bar(x - w, v0_a, w, label="Vanilla Vina V0", color=c_v0, edgecolor="#1E293B", linewidth=0.5)
    b2 = ax.bar(x, v8_a, w, label="Prior Vina-KB (V4-S1 + V8a)", color=c_prev, edgecolor="#1E293B", linewidth=0.5)
    b3 = ax.bar(x + w, v9_a, w, label="Vina-KB V9.1 (v22 + V8a)", color=c_v9, edgecolor="#1E293B", linewidth=0.5)

    for bars, col in [(b1, "#334155"), (b2, "#92400E"), (b3, "#0F766E")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    ax.set_ylim(0, 132)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_a, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Success / Validity (%)", fontweight="bold", color="#1E293B")
    ax.set_title("A. Standard Protein Non-Regression: PoseBusters (N = 227) & Bank 3B", loc="left", pad=10, color="#0F172A")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    ax.text(
        0.985, 0.965,
        f"V9.1 Med. RMSD: {pb['median_rmsd_v8a']:.3f} A\nBank 3B EF1% (N=1,140): 2.64 -> 4.22 (+60%)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#0F766E", linewidth=0.9),
    )

    # ------------------------------------------------------------------
    # PANEL B: Hard Multi-Domain OOD-47 Audit (SMILES -> 3D)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor("#F8FAFC")
    order_b = [
        ("ECA_7", "ACE\n(N=7)"),
        ("Metals_10", "Metals\n(N=10)"),
        ("RNA_10", "RNA\n(N=10)"),
        ("DNA_10", "DNA\n(N=10)"),
        ("Macrocycles_10", "Macro\n(N=10)"),
        ("OOD-47_Total", "OOD-47\nTotal"),
    ]
    labels_b = [lbl for _, lbl in order_b]
    v0_b = [float(ood_df.loc[k, "pre_v0_le2A_pct"]) for k, _ in order_b]
    pkb_b = [float(ood_df.loc[k, "pre_vkb_le2A_pct"]) for k, _ in order_b]
    v9_b = [float(ood_df.loc[k, "v9_le2A_pct"]) for k, _ in order_b]

    x = np.arange(len(order_b))
    w = 0.26
    b1 = ax.bar(x - w, v0_b, w, label="Vanilla Vina V0", color=c_v0, edgecolor="#1E293B", linewidth=0.5)
    b2 = ax.bar(x, pkb_b, w, label="Prior Vina-KB (best)", color=c_prev, edgecolor="#1E293B", linewidth=0.5)
    b3 = ax.bar(x + w, v9_b, w, label="Vina-KB V9.1 (--mode auto)", color=c_v9, edgecolor="#1E293B", linewidth=0.5)

    for bars, col, fw in [(b1, "#475569", "normal"), (b2, "#B45309", "normal"), (b3, "#0F766E", "bold")]:
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.0f}%" if abs(h - round(h)) < 0.05 else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, txt, ha="center", va="bottom", fontsize=7.5, fontweight=fw, color=col)

    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Top-1 <= 2.0 A (%)", fontweight="bold", color="#1E293B")
    ax.set_title("B. Hard Out-of-Distribution Audit: OOD-47 (SMILES -> 3D)", loc="left", pad=10, color="#0F172A")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    ax.text(
        0.37, 0.965,
        "OOD-47 Med. RMSD: 5.32 -> 3.72 A\nACE: 7.92 -> 1.02 A | PB-Valid: 97.9%",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#0F766E", linewidth=0.85),
    )

    # ------------------------------------------------------------------
    # PANEL C: Strictly Blind 2024-2025 RCSB Benchmark vs Vanilla V0
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor("#F8FAFC")
    order_c = [
        ("Macrocycle_2024", "Macrocycles\n13-14m (N=4)"),
        ("Metallo_Binuc_Zn", "Metallo Zn\n(N=3)"),
        ("Allosteric_Modern", "Allosteric &\nTargets (N=5)"),
        ("Prot_DNA_Hybrid", "Prot-DNA\n(N=2)"),
        ("RNA_Apt_Ribo", "RNA Apt/Ribo\n(N=4)"),
        ("ALL_RECENT_2024_2025", "ALL 2024-2025\n(N=18)"),
    ]
    labels_c = [lbl for _, lbl in order_c]
    v0_c = [float(rec_df.loc[k, "v0_le2A_pct"]) for k, _ in order_c]
    v9_c = [float(rec_df.loc[k, "v9_le2A_pct"]) for k, _ in order_c]

    x = np.arange(len(order_c))
    w = 0.34
    b1 = ax.bar(x - w / 2, v0_c, w, label="Vanilla Vina V0 (exh=8)", color=c_v0, edgecolor="#1E293B", linewidth=0.5)
    b2 = ax.bar(x + w / 2, v9_c, w, label="Vina-KB V9.1 (--mode auto)", color=c_v9, edgecolor="#1E293B", linewidth=0.5)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.02, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#475569")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.02, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#0F766E")

    ax.set_ylim(0, 126)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c, fontsize=8.4, fontweight="bold")
    ax.set_ylabel("Top-1 <= 2.0 A (%)", fontweight="bold", color="#1E293B")
    ax.set_title("C. Brand-New 2024-2025 RCSB Structures vs Vanilla V0 (0 Overlap w/ 621 PDBs)", loc="left", pad=10, color="#0F172A")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    all_rec = rec_df.loc["ALL_RECENT_2024_2025"]
    ax.text(
        0.41, 0.965,
        f"Overall Med. RMSD: {all_rec['v0_med_rmsd']:.2f} -> {all_rec['v9_med_rmsd']:.2f} A (p=0.054)\n"
        f"Macrocycles: 6.58 -> 1.46 A | PB-Valid: 100.0%",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=0.85),
    )

    # ------------------------------------------------------------------
    # PANEL D: Portable V7 Conformal Self-Critique & Abstention Value
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor("#F8FAFC")
    cohorts_d = [
        "PoseBusters (N=227)\nV7-Online (alpha=0.15)",
        "Recent 2024-2025 (N=18)\nV9.1 Auto (alpha=0.25)",
        "OOD-47 Hard (N=47)\nV9.1 Auto (alpha=0.25)",
    ]
    overall_acc = [77.5, 44.4, 40.4]
    high_conf_acc = [96.3, 83.3, 50.0]

    ood_res_csv = ood_csv.parent / "ood47_v9_results.csv"
    ood_full = pd.read_csv(ood_res_csv)
    ood_ab = ood_full[ood_full["confidence_flag"].isin(["WARNING_INTRACTABLE", "WARNING_MACROCYCLE_OOD"])]
    ood_ab_fail_n = int(sum(1 - ood_ab["v9_top1_le2A"]))
    ood_ab_fail_pct = 100.0 * ood_ab_fail_n / max(len(ood_ab), 1)
    rec_ab_fail_pct = float(rec_df.loc["ALL_RECENT_2024_2025", "abstained_fail_pct"])

    x = np.arange(3)
    w = 0.25
    b_all = ax.bar(x - w, overall_acc, w, label="All Complexes Top-1 <= 2.0 A", color=c_v0, edgecolor="#1E293B", linewidth=0.5)
    b_hc = ax.bar(x, high_conf_acc, w, label="HIGH_CONFIDENCE Accepted Acc (%)", color=c_blue, edgecolor="#1E293B", linewidth=0.5)
    b_ab = ax.bar([1 + w, 2 + w], [rec_ab_fail_pct, ood_ab_fail_pct], w, label="Flagged Intractable / OOD True Fails (>2 A %)", color=c_red, edgecolor="#1E293B", linewidth=0.5)

    for bar in b_all:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#475569")
    for bar, extra in zip(b_hc, ["(0% leak)", "(5/6)", "(9/18)"]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%\n{extra}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=c_blue)
    for bar, lbl in zip(b_ab, ["100.0%\n(8/8 fail)", f"{ood_ab_fail_pct:.1f}%\n({ood_ab_fail_n}/{len(ood_ab)} fail)"]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=c_red)

    ax.text(
        0.0 + w + 0.02, 58.0,
        "Intractable AUROC\n0.853\nJSON parity\n< 5e-5",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor=c_red, linewidth=0.8),
    )

    ax.set_ylim(0, 144)
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts_d, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Accuracy / Failure Detection (%)", fontweight="bold", color="#1E293B")
    ax.set_title("D. Portable V7 Conformal Self-Critique & 'Intractable-Case' Filtering", loc="left", pad=10, color="#0F172A")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    face: str,
    edge: str,
    title_size: float = 9.2,
    body_size: float = 7.6,
) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.015",
        facecolor=face,
        edgecolor=edge,
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(box)
    hdr_h = min(0.048, h * 0.30)
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=edge,
        edgecolor=edge,
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center", color="white", fontsize=title_size, fontweight="bold", zorder=5)
    ax.text(x + w / 2, y + (h - hdr_h) / 2, body, ha="center", va="center", color="#0F172A", fontsize=body_size, linespacing=1.36, zorder=5)


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, col: str = "#334155") -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=col,
        linewidth=1.55,
        zorder=2,
    )
    ax.add_patch(arr)


def plot_pipeline_architecture(out_png: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(16.8, 9.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.962, "Vina-KB V9.1: Context-Aware Docking & Conformal Self-Critique Architecture", ha="center", va="center", fontsize=16.0, fontweight="bold", color="#0F172A")
    ax.text(0.50, 0.928, "Didactic end-to-end flow: Chemistry-safe setup -> Pre-docking X-ray routing -> Context physics -> HF V2.2 rescoring -> V8a cleanup -> V7 confidence", ha="center", va="center", fontsize=10.0, color="#475569")

    # ------------------------------------------------------------------
    # ROW 1 (Top): Stage 1 Preparation -> Stage 2 Pocket X-Ray & Risk Flags
    # ------------------------------------------------------------------
    _draw_box(
        ax, 0.025, 0.67, 0.305, 0.205,
        "1. Chemistry-Safe Preparation",
        "Inputs: Receptor (.pdb/.pdbqt) + Ligands (.smi/.sdf)\n"
        "- Protonates receptor at pH 7.4 (no Gasteiger crash)\n"
        "- Preserves Zn/Mn/Mg/Fe/Ca & strips spurious ion H/HD\n"
        "- Maps non-AD4 ions (Sr/Ba->Ca, Cu/Ni->Zn, K/Na->Mg)\n"
        "- Restores crystal B-factors; embeds 2D SMILES -> 3D",
        face="#F0F9FF", edge="#0284C7", title_size=9.2, body_size=7.7,
    )

    _draw_box(
        ax, 0.365, 0.67, 0.325, 0.205,
        "2. Pocket X-Ray & --mode auto Router",
        "Extracts pre-docking chemical & geometric descriptors:\n"
        "- Pocket: n_metals_8A, na_atom_frac_10A, heme/cofactor, B-fac\n"
        "- Ligand: max_ring_size, proline amide, rotatable bonds, ZBG\n"
        "Routes each target-ligand pair automatically to the matching\n"
        "physics search & scoring lane (Standard / Metal / NA / Macro)",
        face="#EEF2FF", edge="#4338CA", title_size=9.2, body_size=7.7,
    )

    _draw_box(
        ax, 0.725, 0.67, 0.250, 0.205,
        "Pre-Docking Risk Diagnostics",
        "Transparent pre_dock_warnings\n"
        "logged before trusting scores:\n"
        "- MACROCYCLE_GE19_OOD\n"
        "- BINUCLEAR_METAL / HEME_COFACTOR\n"
        "- HYBRID_NA_METAL / NA_NO_WATER\n"
        "- HIGH_ROTATABLE / HIGH_BFACTOR",
        face="#FFF7ED", edge="#EA580C", title_size=9.0, body_size=7.6,
    )

    _draw_arrow(ax, 0.338, 0.772, 0.358, 0.772, "#0284C7")
    _draw_arrow(ax, 0.698, 0.772, 0.718, 0.772, "#4338CA")

    # ------------------------------------------------------------------
    # ROW 2 (Middle): 4 Parallel Search & Physics Lanes (with clear horizontal gap)
    # ------------------------------------------------------------------
    lanes = [
        (
            0.025, 0.37, 0.214, 0.215,
            "Lane A: Standard Protein",
            "Protein pocket, standard ligand\n"
            "- Vina-KB V4-S1 (exh=4, K=1)\n"
            "- MAP-Elites + SVGD + CMA\n"
            "- Pocket-relative DRO smoothing\n"
            "PoseBusters: 78.0% <= 2 A",
            "#ECFDF5", "#0F766E",
        ),
        (
            0.270, 0.37, 0.214, 0.215,
            "Lane B: Metal & Hybrid NA",
            "n_metals>=1 or Protein-NA-Metal\n"
            "- V4-S1 + --metal_coord_grid (exh=8)\n"
            "- Directional Zn/Mn/Mg/Fe/Ca grid,\n"
            "  ZBG, bidentate & bridge motifs\n"
            "ACE-7: 0%->85.7% | Metals: 60%",
            "#FFFBEB", "#D97706",
        ),
        (
            0.515, 0.37, 0.214, 0.215,
            "Lane C: Pure DNA & RNA",
            "na_frac>=0.15 & n_metals==0\n"
            "- Vinardo + SVGD + CMA (exh=8)\n"
            "- Pocket-relative DRO (bf>=median,\n"
            "  0.30 A cap) protects PO4-\n"
            "- Purine/pyrimidine & C4' ANM",
            "#FDF2F8", "#BE185D",
        ),
        (
            0.760, 0.37, 0.215, 0.215,
            "Lane D: Macro & Proline",
            "ring>=10 or proline tertiary amide\n"
            "- ETKDGv3(macro) + MMFF94s (K<=10)\n"
            "- Explicit 180-deg cis/trans flip\n"
            "- Rank: score_hf + 0.075 * dE_strain\n"
            "2024 Macro (13-14m): 0% -> 100%",
            "#F5F3FF", "#6D28D9",
        ),
    ]
    for lx, ly, lw, lh, ltitle, lbody, lface, ledge in lanes:
        _draw_box(ax, lx, ly, lw, lh, ltitle, lbody, face=lface, edge=ledge, title_size=8.6, body_size=7.4)
        _draw_arrow(ax, 0.525, 0.662, lx + lw / 2, ly + lh + 0.009, "#4338CA")

    # ------------------------------------------------------------------
    # ROW 3 (Bottom): Chronological Stages 3 -> 4 -> 5 -> Outputs
    # ------------------------------------------------------------------
    _draw_box(
        ax, 0.025, 0.08, 0.220, 0.205,
        "3. HF V2.2 Physics Rescoring",
        "Directional H-bonds + Weak HB\n"
        "+ Pi-Stacking + Halogens + Salt Br.\n"
        "+ Sinkhorn OT + ANM-LRT (C4')\n"
        "+ e_metal_coord (w = 0.25)\n"
        "(Vinardo native mode for pure NA)",
        face="#F8FAFC", edge="#334155", title_size=8.7, body_size=7.4,
    )

    _draw_box(
        ax, 0.275, 0.08, 0.220, 0.205,
        "4. V8a Geometry Surgeon",
        "Auto-triggered on clash / strain:\n"
        "- Stage 1: Soft-core L-BFGS-B (~260 ms)\n"
        "- Stage 2: Constrained MMFF94s\n"
        "- Exempts valid metal-{N,O,S} bonds\n"
        "Delivers 97.9% - 100% PB-Valid",
        face="#F0FDF4", edge="#15803D", title_size=8.7, body_size=7.4,
    )

    _draw_box(
        ax, 0.525, 0.08, 0.225, 0.205,
        "5. Portable V7 Risk Filter",
        "Pure-NumPy JSON (91 features):\n"
        "- LogReg_L2 (RobustScaler) + RF\n"
        "- Sklearn parity < 5e-5 (0 ABI lock)\n"
        "- Conformal p_solvable + guard\n"
        "  for macrocycles >= 19 members",
        face="#EFF6FF", edge="#1D4ED8", title_size=8.7, body_size=7.4,
    )

    _draw_box(
        ax, 0.780, 0.08, 0.195, 0.205,
        "6. Ranked Outputs",
        "[HIGH_CONF] 83%-96% <=2A\n"
        "[MED_CONF] Moderate risk\n"
        "[INTRACTABLE] Likely fail\n"
        "  (8/8 recent fails caught)\n"
        "[MACRO_OOD] Ring >= 19m",
        face="#FEF2F2", edge="#B91C1C", title_size=8.7, body_size=7.4,
    )

    # Arrows: All 4 Lanes converge smoothly to Stage 3 (left-bottom) -> Stage 4 -> Stage 5 -> Stage 6
    for idx_l, (lx, ly, lw, lh, *_rest) in enumerate(lanes):
        target_x = 0.06 + idx_l * 0.045
        _draw_arrow(ax, lx + lw / 2, ly - 0.008, target_x, 0.293, "#475569")

    _draw_arrow(ax, 0.252, 0.182, 0.268, 0.182, "#334155")
    _draw_arrow(ax, 0.502, 0.182, 0.518, 0.182, "#15803D")
    _draw_arrow(ax, 0.757, 0.182, 0.773, 0.182, "#1D4ED8")

    ax.text(
        0.50, 0.025,
        "Default build: portable CPU (no GPU required)  |  Optional --gpu_grid: AMD ROCm HIP acceleration  |  CLI: python vina_kb_screen.py --mode auto",
        ha="center", va="center", fontsize=8.9, color="#475569", style="italic",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ood_csv", required=True)
    parser.add_argument("--recent_csv", required=True)
    parser.add_argument("--pb_json", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_master_benchmark(
        Path(args.ood_csv),
        Path(args.recent_csv),
        Path(args.pb_json),
        out_dir / "vina_kb_v91_master_benchmark.png",
    )
    plot_pipeline_architecture(out_dir / "vina_kb_v91_pipeline_architecture.png")
    print("Generated both V9.1 GitHub figures successfully in", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
