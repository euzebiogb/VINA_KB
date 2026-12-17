"""Assemble manuscript figures, Computer Modern equations, and render ChemRxiv PDF via ReportLab."""

from __future__ import annotations

from pathlib import Path
import json
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "cm"
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
MAN_DIR = Path(__file__).resolve().parent
FIG_OUT = MAN_DIR / "figures"


def prepare_figures() -> dict[str, Path]:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    res_fig = REPO_ROOT / "benchmark" / "results" / "figures"

    f1 = FIG_OUT / "Fig1_benchmark_overview.png"
    shutil.copy2(res_fig / "benchmark_gains_v0_to_v6.png", f1)

    f2 = FIG_OUT / "Fig2_structural_showcase.png"
    panels = [
        (res_fig / "6YYO_Q1K_binding_site.png", "A. 6YYO (Q1K, Rigid): V0 9.803 A -> V4-S1 0.420 A"),
        (res_fig / "7OFF_VCB_binding_site.png", "B. 7OFF (VCB, Medium): V0 6.442 A -> V4-S1 0.285 A"),
        (res_fig / "7P5T_5YG_binding_site.png", "C. 7P5T (5YG, Medium): V0 10.717 A -> V4-S1 1.083 A"),
        (res_fig / "7TAB_vs_2GRC_binding_site.png", "D. 7TAB vs Apo 2GRC: V0 2.771 A -> V6_cross 0.768 A"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), dpi=180)
    for ax, (p, title) in zip(axes.ravel(), panels):
        im = Image.open(p)
        ax.imshow(im)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    plt.savefig(f2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    f3 = FIG_OUT / "Fig3_v7_conformal_abstention.png"
    sum_candidates = [
        REPO_ROOT / "benchmark" / "results" / "v7_meta_router" / "v7_meta_router_summary.json",
        MAN_DIR / "v7_meta_router_summary.json",
    ]
    sum_path = next((p for p in sum_candidates if p.exists()), None)
    if sum_path is not None:
        _plot_fig3_english(json.loads(sum_path.read_text(encoding="utf-8")), f3)
    else:
        shutil.copy2(REPO_ROOT / "benchmark" / "results" / "v7_meta_router" / "v7_meta_router_results.png", f3)

    f4 = FIG_OUT / "Fig4_v8_ladder_progression.png"
    shutil.copy2(REPO_ROOT / "benchmark" / "results" / "v8_ladder" / "v8_ladder_progression.png", f4)

    return {"fig1": f1, "fig2": f2, "fig3": f3, "fig4": f4}


def _plot_fig3_english(summary: dict, out_png: Path) -> None:
    """Regenerate Figure 3 in idiomatic English labels directly from V7 summary JSON."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=200)
    pb_top1 = summary["cohorts"]["posebusters"]["top1_2A"]
    pb_pbv = summary["cohorts"]["posebusters"]["pb_valid_2A"]

    ax = axes[0, 0]
    labels = ["V0\n(Vanilla)", "V4-S1\n(SBS)", "V4b", "V6a", "V6b", "V7-Pre\n(Static)", "V7-Online\n(S1+Feat)", "Oracle\n(VBS)"]
    keys = ["v0", "v4_s1", "v4b", "v6a", "v6b"]
    t1_vals = [pb_top1["V7-Pre"]["solvers"][k]["success_pct"] for k in keys] + [
        pb_top1["V7-Pre"]["routed_tradeoff"]["success_pct"],
        pb_top1["V7-Online"]["routed_tradeoff"]["success_pct"],
        pb_top1["V7-Pre"]["vbs_oracle_pct"],
    ]
    pb_vals = [pb_pbv["V7-Pre"]["solvers"][k]["pb_valid_2A_pct"] for k in keys] + [
        pb_pbv["V7-Pre"]["routed_tradeoff"]["pb_valid_2A_pct"],
        pb_pbv["V7-Online"]["routed_tradeoff"]["pb_valid_2A_pct"],
        pb_pbv["V7-Pre"]["vbs_oracle_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, t1_vals, width=w, color=["#7f8c8d"] * 5 + ["#2980b9", "#16a085", "#2c3e50"], label="Top-1 <= 2.0 A")
    ax.bar(x + w / 2, pb_vals, width=w, color=["#bdc3c7"] * 5 + ["#85c1e9", "#76d7c4", "#7f8c8d"], label="PB-Valid & <= 2.0 A")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(50, 95)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("A. PoseBusters Blind Test (N = 227): Routed V7 vs Solvers & Oracle", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    for mode, col, ls in [("V7-Pre", "#2980b9", "--"), ("V7-Online", "#16a085", "-")]:
        rc_pb = pb_top1[mode]["risk_coverage_curve"]
        ax.plot(rc_pb["coverage_pct"], rc_pb["accepted_success_pct"], color=col, linestyle=ls, lw=2.2, label=f"PoseBusters {mode}")
        rc_b2 = summary["cohorts"]["bank2_40"]["top1_2A"][mode]["risk_coverage_curve"]
        ax.plot(rc_b2["coverage_pct"], rc_b2["accepted_success_pct"], color=col, linestyle=ls, lw=1.6, alpha=0.65, marker="o", markevery=6, markersize=3.5, label=f"Bank 2-40 {mode}")
    ax.axhline(pb_top1["V7-Pre"]["solvers"]["v4_s1"]["success_pct"], color="#7f8c8d", ls=":", lw=1.2, label="PoseBusters SBS (77.5%)")
    ax.set_xlabel("Coverage (% Accepted Complexes after Abstention)")
    ax.set_ylabel("Selective Top-1 <= 2.0 A (%)")
    ax.set_title("B. Selective Risk-Coverage (Rejecting Intractable Cases)", fontweight="bold", fontsize=10.6)
    ax.set_xlim(20, 102)
    ax.set_ylim(15, 100)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    ax = axes[1, 0]
    cohorts_order = ["bank1", "posebusters", "bank2_40"]
    c_names = ["Bank 1\n(N=30 Holo)", "PoseBusters\n(N=227 Holo)", "Bank 2-40\n(N=40 Apo/Holo)"]
    sbs_rates = [summary["cohorts"][c]["top1_2A"]["V7-Pre"]["solvers"][summary["cohorts"][c]["top1_2A"]["V7-Pre"]["sbs_name"]]["success_pct"] for c in cohorts_order]
    pre_rates = [summary["cohorts"][c]["top1_2A"]["V7-Pre"]["routed_tradeoff"]["success_pct"] for c in cohorts_order]
    onl_rates = [summary["cohorts"][c]["top1_2A"]["V7-Online"]["routed_tradeoff"]["success_pct"] for c in cohorts_order]
    vbs_rates = [summary["cohorts"][c]["top1_2A"]["V7-Pre"]["vbs_oracle_pct"] for c in cohorts_order]
    xc = np.arange(len(c_names))
    wc = 0.20
    for idx_b, (vals, lbl, clr) in enumerate([
        (sbs_rates, "Best Single Solver", "#7f8c8d"),
        (pre_rates, "V7-Pre (Static)", "#2980b9"),
        (onl_rates, "V7-Online (S1+Feat)", "#16a085"),
        (vbs_rates, "Oracle (VBS)", "#2c3e50"),
    ]):
        bars = ax.bar(xc + (idx_b - 1.5) * wc, vals, width=wc, color=clr, label=lbl)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_names)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Top-1 <= 2.0 A (%)")
    ax.set_title("C. Generalization Across 3 Disjoint Blind Cohorts", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    imp_onl = summary["models"]["top1_2A"]["V7-Online"]["top_features"]["solv_direct"][:8]
    f_names = [f for f, _ in imp_onl][::-1]
    f_vals = [v for _, v in imp_onl][::-1]
    is_signed = any(v < 0 for v in f_vals)
    clrs = [("#16a085" if v >= 0 else "#c0392b") for v in f_vals]
    ax.barh(range(len(f_names)), np.abs(f_vals), color=clrs)
    ax.set_yticks(range(len(f_names)))
    ax.set_yticklabels(f_names, fontsize=8.5)
    for i, v in enumerate(f_vals):
        lbl_txt = f"{v:+.3f} {'(+Solvable)' if v >= 0 else '(-All-Fail)'}" if is_signed else f"{v:.4f}"
        ax.text(abs(v) + 0.002, i, lbl_txt, va="center", fontsize=7.5)
    ax.set_xlabel("|Model Weight / Importance| on Train-Pre2020 (N=158)")
    ax.set_title(
        f"D. Key Pocket/Ligand/Stage-1 Drivers of Solvability\n(V7-Online PoseBusters All-Fail AUROC={pb_top1['V7-Online']['intractable_detection']['auroc']:.3f} vs V7-Pre={pb_top1['V7-Pre']['intractable_detection']['auroc']:.3f})",
        fontweight="bold", fontsize=10.2,
    )
    ax.set_xlim(0, max(abs(v) for v in f_vals) * 1.45 if f_vals else 1.0)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)


def render_eq_png(
    eq_lines: list[str],
    eq_label: str,
    out_path: Path,
    fontsize: float = 9.4,
    fig_w_in: float = 6.65,
) -> RLImage:
    """Render clean Computer Modern mathtext equation PNG with right-aligned equation number."""
    n_lines = len(eq_lines)
    if n_lines == 1:
        fig_h_in = 0.44
        ys = [0.50]
    elif n_lines == 2:
        fig_h_in = 0.96
        ys = [0.73, 0.27]
    else:
        fig_h_in = 0.50 * n_lines + 0.12
        ys = [0.80 - i * 0.60 / (n_lines - 1) for i in range(n_lines)]
    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=300, facecolor="#f8fafc")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    ax.set_facecolor("#f8fafc")

    for y, tex in zip(ys, eq_lines):
        ax.text(0.455, y, f"${tex}$", ha="center", va="center", fontsize=fontsize, color="#12263a")

    if eq_label:
        ax.text(0.985, 0.50, eq_label, ha="right", va="center", fontsize=8.8, color="#334155")

    fig.savefig(out_path, dpi=300, facecolor="#f8fafc")
    plt.close(fig)
    target_w = 16.9 * cm
    target_h = target_w * (fig_h_in / fig_w_in)
    return RLImage(str(out_path), width=target_w, height=target_h)


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2.0 * cm, A4[1] - 1.3 * cm, "Preprint | Vina-KB: Physics-Informed AutoDock Vina Extension & Conformal Screening")
    canvas.drawRightString(A4[0] - 2.0 * cm, A4[1] - 1.3 * cm, "github.com/euzebiogb/VINA_KB")
    canvas.drawCentredString(A4[0] / 2.0, 1.15 * cm, f"Page {doc.page}")
    canvas.restoreState()


def scaled_image(path: Path, max_w: float, max_h: float) -> RLImage:
    with Image.open(path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    return RLImage(str(path), width=w * ratio, height=h * ratio)


def styled_table(data: list[list], col_widths: list[float], font_size: float = 7.6, align_left_all: bool = False) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a52")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2.3),
        ("ALIGN", (0, 0), (-1, -1), "LEFT" if align_left_all else "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7f9")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cccccc")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    t.setStyle(TableStyle(cmds))
    return t


def build_pdf(figs: dict[str, Path], out_pdf: Path) -> None:
    eq_dir = Path(tempfile.gettempdir()) / "vina_kb_eq"
    eq_dir.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=15.0, leading=18.8, alignment=TA_LEFT, textColor=colors.HexColor("#12263a"), spaceAfter=7)
    s_author = ParagraphStyle("Author", parent=styles["Normal"], fontSize=9.1, leading=12.6, textColor=colors.HexColor("#222222"), spaceAfter=9)
    s_h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=11.6, leading=14.6, textColor=colors.HexColor("#1f3a52"), spaceBefore=11, spaceAfter=4, keepWithNext=True)
    s_h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.0, leading=13.0, textColor=colors.HexColor("#2c5270"), spaceBefore=7, spaceAfter=3, keepWithNext=True)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.2, leading=13.1, alignment=TA_JUSTIFY, spaceAfter=5.5)
    s_cap = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8.3, leading=11.2, textColor=colors.HexColor("#333333"), spaceBefore=3, spaceAfter=8)
    s_callout = ParagraphStyle("Callout", parent=styles["Normal"], fontSize=8.7, leading=12.0, textColor=colors.HexColor("#12263a"))
    s_code = ParagraphStyle("Code", fontName="Courier", fontSize=8.0, leading=10.6, backColor=colors.HexColor("#f2f4f7"), leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=7)
    s_ref = ParagraphStyle("Ref", parent=styles["Normal"], fontSize=8.0, leading=10.6, leftIndent=14, firstLineIndent=-14, spaceAfter=2.5)
    s_tbl_h = ParagraphStyle("TblHead", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.4, leading=9.5, textColor=colors.white)
    s_tbl = ParagraphStyle("TblCell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.2, leading=9.4, textColor=colors.HexColor("#111111"))

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=1.9 * cm,
        bottomMargin=1.75 * cm,
        title="Vina-KB ChemRxiv Preprint",
    )
    W = A4[0] - 4.0 * cm
    story = []

    story.append(Paragraph(
        "Vina-KB: A Portable Physics-Informed Extension of AutoDock Vina with Soft-Core Post-Optimization and Conformal Failure Abstention — Open Benchmarks and Call for Community Forks",
        s_title,
    ))
    story.append(Paragraph(
        "<b>Euzébio Guimarães Barbosa</b><sup>1,*</sup> &nbsp;|&nbsp; "
        "ORCID: <font color='#0e6251'>0000-0002-7685-9618</font> &nbsp;|&nbsp; "
        "Lattes CV: <font color='#0e6251'>lattes.cnpq.br/3197108792266393</font><br/>"
        "<sup>1</sup><i>Laboratório de Química Farmacêutica Computacional (LABQFC), Departamento de Farmácia (FAR), "
        "Universidade Federal do Rio Grande do Norte (UFRN), Natal, RN, Brazil</i><br/>"
        "<sup>*</sup>Corresponding Author: <font color='#0e6251'>euzebio.guimaraes@ufrn.br</font> &nbsp;|&nbsp; "
        "<b>Code &amp; Pre-Trained Models:</b> <font color='#0e6251'>https://github.com/euzebiogb/VINA_KB</font> (Apache-2.0)",
        s_author,
    ))

    call_tbl = Table([[Paragraph(
        "<b>Community Invitation &amp; Forkable Architecture:</b> Vina-KB builds cleanly as a <b>100% CPU-only binary by default</b> (opt-in AMD ROCm HIP GPU acceleration via <font face='Courier'>USE_ROCM=1</font>) and ships a one-command screening CLI (<font face='Courier'>vina_kb_screen.py</font>). We explicitly invite computational chemists and ML researchers to benchmark and fork <font color='#0e6251'><b>https://github.com/euzebiogb/VINA_KB</b></font> to capture the <b>94.7%</b> (PoseBusters) / <b>52.5%</b> (Apo/Holo) Top-20 pool oracle headroom.",
        s_callout,
    )]], colWidths=[W])
    call_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eaf4f4")),
        ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#16a085")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(call_tbl)
    story.append(Spacer(1, 7))

    story.append(Paragraph("Abstract", s_h1))
    story.append(Paragraph(
        "Classical empirical molecular docking remains central to structure-based virtual screening, yet suffers from three coupled bottlenecks: isotropic grids omitting directional interaction physics, post-docking steric clashes or strained geometries failing modern PoseBusters validity audits, and lack of calibrated abstention on intractable (\"all-fail\") complexes. We present <b>Vina-KB</b>, a C++14 and Python derivative of AutoDock Vina 1.1.2 integrating: (i) multimodal global search (MAP-Elites behavioral archives, SVGD repulsion, CMA crankshaft moves, B-factor Wasserstein DRO quadrature, and 7-state ANM LogSumExp grids); (ii) 3D directional hydrogen-bonding, weak C–H···O/N polarization, pi-stacking, halogen sigma-holes, salt bridges, buried polar balance, Sinkhorn Optimal Transport pocket matching, and ANM Linear Response Theory rescoring (<b>V2.1 HF</b>); (iii) a fast (~264 ms), zero-leakage two-stage soft-core repulsion to tethered MMFF94s post-optimization layer (<b>V8a</b>); (iv) native C++ <b>Vinardo</b> and <font face='Courier'>--soft_repulsion</font> support (<b>V8b</b>); and (v) a conformal risk-control failure abstainer (<b>V7-Online</b>) across 82 pocket, ligand, and Stage-1 funnel descriptors. Under strict zero-leakage pre/post-2020 splits (Train-Pre2020 <i>N</i>=158; Bank 4 calibration <i>N</i>=50), blind evaluation on <b>PoseBusters</b> (<i>N</i>=227; 94.3% novel UniProts) raises physically valid hit recovery (<font face='Courier'>PB-Valid &amp; &lt;= 2.0 A</font>) from <b>64.3%</b> (vanilla Vina) and <b>68.7%</b> (V4-S1) to <b>76.7%</b> (V8a, +12.4 pp over V0; +18/-0 over V4-S1, McNemar <i>p</i>=7.63e-6) and lifts total <font face='Courier'>PB-Valid</font> from <b>84.6% to 98.7%</b> (<i>p</i>=4.66e-10) at 7.0 s median runtime vs. 8.3 s for vanilla Vina. On unseen low-homology ChEMBL virtual screening (6 targets &lt;35% seqID, <i>N</i>=1,140 ligands), V4-S1 boosts EF 1% by <b>+60.0%</b> (4.22 vs. 2.64) and BEDROC(alpha=80.5) by <b>+33.5%</b> (0.4545 vs. 0.3404). Furthermore, V7-Online isolates all-fail complexes with <b>AUROC = 0.871</b> on blind PoseBusters (<b>95.7%</b> selective Top-1 accuracy at 51.1% coverage). Negative results are reported openly: intra-Vina routing ties V4-S1, coarse backbone-only rescoring and local OpenMM sidechain relaxation (40/40 parameterized) do not improve Top-1 accuracy, and rigid Apo pockets with &lt;2.0 A clashes remain hard (17.5% on Bank 2-40) even though the multi-engine Top-20 pool contains &lt;=2.0 A poses in <b>94.7%</b> (PoseBusters) and <b>52.5%</b> (Bank 2-40) of cases. All engineering was directed under human scientific leadership assisted by <b>Orchestrator Gemini 4 Neon</b> (Google Antigravity), documented per Portaria CAPES nº 494/2026 and Portaria CNPq nº 2.664/2026.",
        s_body,
    ))

    story.append(Paragraph("1. Introduction", s_h1))
    story.append(Paragraph(
        "Structure-based virtual screening and protein–ligand pose prediction rely extensively on fast empirical docking engines such as AutoDock Vina [1] and Vinardo [2]. Because precomputed 3D interaction maps score thousands of candidate orientations per second on commodity hardware, empirical docking remains indispensable for early-stage hit identification, scaffold hopping, and mechanism-of-action hypotheses. Nevertheless, classical grid-based docking continues to suffer from three deeply coupled physical, algorithmic, and epistemic weaknesses.",
        s_body,
    ))
    story.append(Paragraph(
        "First, standard Vina builds receptor grids solely from pairwise, spherically symmetric Gaussian attractions, quadratic steric walls, isotropic hydrophobic terms, and non-directional hydrogen-bond envelopes. While computationally compact, isotropic potentials omit the three-dimensional angular constraints governing biomolecular recognition: donor–acceptor vector alignment in canonical H-bonds, weak polarized C–H···O/N interactions stabilizing kinase hinges and aliphatic cores [3, 4], coplanar versus T-shaped pi-stacking geometry, anisotropic halogen sigma-holes along C–X···A axes, electrostatic salt bridges, and global shape complementarity across the pocket. As a direct consequence, correct near-native modes often appear among suboptimal candidates while a decoy claims rank Top-1.",
        s_body,
    ))
    story.append(Paragraph(
        "Second, rigid-receptor iterated local search couples search redundancy with physical invalidity. Independent Monte Carlo trajectories repeatedly collapse into deep local basins while under-exploring secondary sub-pockets. Moreover, discrete grid spacing lacks explicit intramolecular bonded force-field coupling against explicit pocket neighbors, routinely emitting poses with strained bond angles, distorted aromatic rings, or sub-van der Waals protein–ligand clashes. As shown systematically by the <b>PoseBusters</b> benchmark [5], measuring heavy-atom RMSD alone conceals a large fraction of physically invalid predictions (~15–40% across docking pipelines), degrading downstream free-energy perturbation and medicinal chemistry workflows.",
        s_body,
    ))
    story.append(Paragraph(
        "Third, empirical evaluation and deployment suffer from dataset leakage and silent failure. Independent hygiene audits [13–15] demonstrated that random splits of legacy benchmarks allow parameterized and machine-learning scoring functions to memorize homologous protein families rather than learn transferable binding physics, making strict pre/post-2020 and low-homology splits mandatory. Even after leak-proof validation, deterministic engines score every ligand without uncertainty abstention, leaving practitioners blind to intractable (all-fail) complexes.",
        s_body,
    ))
    story.append(Paragraph(
        "To resolve these bottlenecks without sacrificing interpretability or speed, we synthesize cross-disciplinary mathematical frameworks inside <b>Vina-KB</b>: quality-diversity <b>MAP-Elites</b> archives [6], <b>Stein Variational Gradient Descent (SVGD)</b> repulsion [7], and correlated <b>CMA</b> crankshaft moves [8]; <b>Wasserstein distributionally robust optimization (DRO)</b> over B-factors [9] and <b>ANM Linear Response Theory (LRT)</b> induced-fit compliance [10]; entropic <b>Sinkhorn Optimal Transport</b> [11, 12]; derivative-free <b>multifidelity RBF</b> refinement [24, 25]; a two-stage bounded <b>soft-core repulsion to MMFF94s</b> cleaner [26]; and distribution-free <b>Conformal Risk Control</b> [16–19]. Compiled CPU-only by default (opt-in AMD ROCm HIP GPU kernels), audited end-to-end along an honest negative-and-positive ladder (<font face='Courier'>V0 -> V8c</font>), and open-sourced at <font color='#0e6251'>https://github.com/euzebiogb/VINA_KB</font>, Vina-KB provides an immediate launchpad for community forks.",
        s_body,
    ))

    story.append(Paragraph("2. Methodology (V0 -> V8c) & AI-Assisted Engineering Traceability", s_h1))
    story.append(Paragraph(
        "All hypotheses, physical equations, zero-leakage criteria, negative-result decisions, and interpretations were conceived, directed, and independently validated by the human author (<b>Euzébio Guimarães Barbosa</b>, UFRN/LABQFC). In full compliance with <b>Portaria CAPES nº 494/2026</b> [35] and <b>Portaria CNPq nº 2.664/2026</b> [36], generative AI coding and manuscript formatting assistance was provided by <b>Orchestrator Gemini 4 Neon</b> (Google Antigravity). Every subsection below documents both the exact code-verified mathematical formulation (Equations 1–10) and the specific technical tasks assisted by <b>Orchestrator Gemini 4 Neon</b> (summarized in Table 1).",
        s_body,
    ))

    story.append(Paragraph("2.1 Search Space Diversity, Wasserstein DRO, and LSE Ensemble Grids (V3–V6)", s_h2))
    story.append(Paragraph(
        "To prevent premature convergence in multimodal pockets, Monte Carlo workers combine MAP-Elites centroid/span niche archives [6], coupled CMA crankshaft torsion moves [8], and inter-chain SVGD gradient repulsion [7] using an RBF kernel <i>k</i>(<b>x</b><sub>j</sub>, <b>x</b><sub>i</sub>) = exp(-||<b>x</b><sub>j</sub> - <b>x</b><sub>i</sub>||<sup>2</sup> / <i>h</i>):",
        s_body,
    ))
    story.append(render_eq_png(
        [r"\mathbf{x}_i^{(t+1)} = \mathbf{x}_i^{(t)} + \eta\,\frac{1}{M}\sum_{j=1}^{M}\left[k(\mathbf{x}_j^{(t)},\mathbf{x}_i^{(t)})\nabla_{\mathbf{x}_j}\log p(\mathbf{x}_j^{(t)}) + \nabla_{\mathbf{x}_j}k(\mathbf{x}_j^{(t)},\mathbf{x}_i^{(t)})\right]"],
        "(1)", eq_dir / "eq1.png",
    ))
    story.append(Paragraph(
        "During grid population (<font face='Courier'>cache.cpp</font>, <font face='Courier'>gpu_grid.hip</font>), each receptor atom <i>k</i> with crystallographic B-factor <i>B<sub>k</sub></i> defines a thermal ambiguity radius <i>rho<sub>k</sub></i> (<font face='Courier'>--dro_bfactor</font>) integrated over a 3-point Wasserstein DRO quadrature [9] with sidechain hyperbolic soft-capping (<font face='Courier'>C_sc = 25.0 kcal/mol</font>) when <i>rho<sub>k</sub></i> &gt; 0.02 A:",
        s_body,
    ))
    story.append(render_eq_png(
        [
            r"\rho_k = \min\left(0.75,\; \lambda_{\mathrm{DRO}}\sqrt{\frac{\max(0,\, B_k - 20.0)}{8\pi^2}}\right),\quad g_{\mathrm{sc}}(e) = C_{\mathrm{sc}}\tanh\left(\frac{e}{C_{\mathrm{sc}}}\right)\;(e>0),\;\; e\;(e\leq 0)",
            r"\tilde{e}(r_k;\rho_k) = 0.25\,g_{\mathrm{sc}}(e(\max(0,r_k-\rho_k))) + 0.50\,g_{\mathrm{sc}}(e(r_k)) + 0.25\,g_{\mathrm{sc}}(e(r_k+\rho_k))",
        ],
        "(2)", eq_dir / "eq2.png", fontsize=8.8,
    ))
    story.append(Paragraph(
        "For ensemble grids (<font face='Courier'>--lse_ensemble</font>), 7 receptor conformations (<i>s</i>=0 crystal with <i>w</i><sub>0</sub>=0.40; <i>s</i>=1..6 top-3 ANM eigen-displacements with <i>w<sub>s</sub></i>=0.10) aggregate via Boltzmann LogSumExp free energy with beta = 2.5 kcal<sup>-1</sup>mol:",
        s_body,
    ))
    story.append(render_eq_png(
        [r"E_{\mathrm{LSE}}(\mathbf{r}) = E_{\min}(\mathbf{r}) - \frac{1}{\beta}\ln\left(\sum_{s=0}^{6} w_s \exp\left[-\beta\left(E_s(\mathbf{r}) - E_{\min}(\mathbf{r})\right)\right]\right),\quad E_{\min}(\mathbf{r})=\min_{0\leq s\leq 6}E_s(\mathbf{r})"],
        "(3)", eq_dir / "eq3.png", fontsize=8.9,
    ))
    story.append(Paragraph(
        "<i>Role of <b>Orchestrator Gemini 4 Neon</b> (Stage 2.1):</i> Assisted in coding C++ MAP-Elites archiving, SVGD updates, the 3-point DRO quadrature in <font face='Courier'>cache.cpp</font>, ANM eigen-mode deformations, AMD ROCm HIP kernels (<font face='Courier'>gpu_grid.hip</font>), and the CPU fallback stub (<font face='Courier'>gpu_grid_stub.cpp</font>), audited by the author for exact baseline parity and GPU-vs-CPU tolerances (&lt;= 6.40e-4 kcal/mol).",
        s_body,
    ))

    story.append(Paragraph("2.2 Native C++ High-Fidelity Rescoring (V2.1 HF) & MF-RBF Refinement (V4–V6)", s_h2))
    story.append(Paragraph(
        "Candidate modes are rescored natively in C++ (<font face='Courier'>hf_scorer.cpp</font>) via pre-2020 frozen weights (<font face='Courier'>weights/v21_weights.txt</font>: <i>w</i><sub>hb</sub>=0.0818, <i>w</i><sub>whb</sub>=0.0385, <i>w</i><sub>pi</sub>=0.0732, <i>w</i><sub>hal</sub>=0.0052, <i>w</i><sub>sb</sub>=0.0385, <i>w</i><sub>bp</sub>=0.0397, <i>w</i><sub>ot</sub>=0.3099, <i>w</i><sub>lrt</sub>=0.1098, <i>w</i><sub>cat-pi</sub>=0.0) [20–23]:",
        s_body,
    ))
    story.append(render_eq_png(
        [r"E_{\mathrm{HF}}(\mathbf{x}) = E_{\mathrm{Vina}}(\mathbf{x}) + w_{\mathrm{hb}}E_{\mathrm{hb}} + w_{\mathrm{whb}}E_{\mathrm{whb}} + w_{\pi}E_{\pi} + w_{\mathrm{hal}}E_{\mathrm{hal}} + w_{\mathrm{sb}}E_{\mathrm{sb}} + w_{\mathrm{bp}}E_{\mathrm{bp}} + w_{\mathrm{ot}}E_{\mathrm{OT}} + w_{\mathrm{lrt}}E_{\mathrm{LRT}}"],
        "(4)", eq_dir / "eq4.png", fontsize=8.8,
    ))
    story.append(Paragraph(
        "Directional H-bonds (Eq. 5a), saturated weak C–H···O/N polarization (Eq. 5b), and electrostatic salt bridges (Eq. 5c) enforce donor/acceptor geometry [3, 4]:",
        s_body,
    ))
    story.append(render_eq_png(
        [
            r"E_{\mathrm{hb}} = -\sum_{(i,j)\in\mathcal{H}}\exp\left(-\frac{(d_{ij}-2.85)^2}{0.55^2}\right)\mathrm{clip}_{[0,1]}\left(\frac{3.9-d_{ij}}{0.5}\right)\mathrm{clip}_{[0,1]}\left(\frac{\cos\theta_i+0.15}{0.85}\right)\mathrm{clip}_{[0,1]}\left(\frac{\cos\theta_j+0.15}{0.85}\right)",
            r"E_{\mathrm{whb}} = -3.0\,\tanh\left(\frac{1}{3.0}\sum_{(i,j)\in\mathcal{W}}\exp\left(-\frac{(d_{ij}-3.2)^2}{0.4^2}\right)\prod_{u\in\{i,j\}}\mathrm{clip}_{[0,1]}\left(\frac{\cos\theta_u-0.25}{0.75}\right)\right)",
            r"E_{\mathrm{sb}} = \sum_{d_{ij}\leq 4.5,\;|q_i|,|q_j|>0.1} q_i q_j \exp\left(-\frac{(\max(d_{ij},2.5)-2.9)^2}{0.8^2}\right)",
        ],
        "(5)", eq_dir / "eq5.png", fontsize=8.2,
    ))
    story.append(Paragraph(
        "Global pocket–ligand pharmacophore matching uses stabilized log-domain Sinkhorn Optimal Transport (15 iterations, eps=1.6) [11], while ANM Linear Response Theory projects capped repulsive protein forces onto pocket C-alpha modes (&lt;=55 atoms, 10.0 A cutoff) with elastic strain penalty [10]:",
        s_body,
    ))
    story.append(render_eq_png(
        [r"E_{\mathrm{OT}} = \langle \mathbf{P}^*,\mathbf{C}\rangle,\quad \mathbf{P}^* = \mathrm{arg\,min}_{\mathbf{P}\in U(\mathbf{a},\mathbf{b})}\left[\langle\mathbf{P},\mathbf{C}\rangle - \varepsilon H(\mathbf{P})\right]"],
        "(6)", eq_dir / "eq6.png", fontsize=9.0,
    ))
    story.append(render_eq_png(
        [r"\Delta\mathbf{r}_{C_\alpha} = 0.08\,\mathbf{H}^+\,\mathbf{f}_{C_\alpha}\;\;(||\Delta\mathbf{r}_c||\leq 1.2\ \mathrm{\mathring{A}}),\qquad E_{\mathrm{strain}} = \frac{1}{2}k_{C_\alpha}\sum_{c}||\Delta\mathbf{r}_c||^2 + \frac{1}{2}k_{\mathrm{sc}}\sum_{i\in\mathrm{sc}}||\Delta\mathbf{r}_i^{\mathrm{sc}}||^2"],
        "(7)", eq_dir / "eq7.png", fontsize=8.6,
    ))
    story.append(Paragraph(
        "<i>Role of <b>Orchestrator Gemini 4 Neon</b> (Stage 2.2):</i> Assisted in porting prototype scoring to C++14 (<font face='Courier'>hf_scorer.cpp</font>), implementing log-domain Sinkhorn iterations, ANM covariance solves, C++ analytical (6+<i>K</i>)-DOF torsion gradients, and the MF-RBF trust-region optimizer [24, 25], verified against finite differences (relative error 5.97e-5, 0.00000 A bond drift).",
        s_body,
    ))

    story.append(Paragraph("2.3 Two-Stage Soft-Core -> Tethered MMFF94s Cleanup (V8a) & Conformal Abstention (V7)", s_h2))
    story.append(Paragraph(
        "Using strictly docked heavy-atom coordinates <b>X</b><sub>0</sub> (zero crystal leakage), <font face='Courier'>post_opt_softcore.py</font> triggers on PoseBusters violations or close receptor contacts (min <i>d<sub>rl</sub></i>/(<i>R<sub>r</sub></i>+<i>R<sub>l</sub></i>) &lt; 0.74), solving analytical <font face='Courier'>L-BFGS-B</font> minimization over Stage 1A bounded soft-core repulsion (eta<sub>A</sub>=0.78, <i>k</i><sub>A</sub>=0.5 <i>k</i><sub>tether</sub>) and Stage 1B physical wall + MMFF94s [26] (eta<sub>B</sub>=0.76, <i>k</i><sub>tether</sub>=10.0, <i>w</i><sub>rep</sub>=50.0 calibrated on Bank 4):",
        s_body,
    ))
    story.append(render_eq_png(
        [
            r"\phi_{\mathrm{soft}}(d_{rl};R_{rl}) = w_{\mathrm{rep}}\frac{u_{rl}^2}{1+1.5\,u_{rl}^2},\;\; u_{rl}=\max(0,\,0.78 R_{rl}-d_{rl}),\;\; \nabla_{\mathbf{x}_l}\phi_{\mathrm{soft}}=-w_{\mathrm{rep}}\frac{2u_{rl}}{(1+1.5u_{rl}^2)^2}\frac{\mathbf{x}_l-\mathbf{x}_r}{d_{rl}}",
            r"E_{\mathrm{total}}(\mathbf{X}) = E_{\mathrm{MMFF94s}}(\mathbf{X}) + k_{\mathrm{tether}}\sum_{l=1}^{n_{\mathrm{heavy}}}||\mathbf{x}_l-\mathbf{x}_{l,0}||^2 + 1.5\,w_{\mathrm{rep}}\sum_{r,l}\max(0,\,0.76 R_{rl}-d_{rl})^2",
        ],
        "(8)", eq_dir / "eq8.png", fontsize=7.9,
    ))
    story.append(Paragraph(
        "Concurrently, <b>V7-Pre</b> (64 static descriptors) and <b>V7-Online</b> (82 descriptors adding 18 Stage-1 funnel terms, <font face='Courier'>ShallowRF</font> selected via UniProt-grouped CV on Train-Pre2020) predict solvability <i>p<sub>solv</sub></i>(<i>x</i>), while Conformal Risk Control (CRC) [16] on Bank 4 (<i>n</i>=50) selects cutoff <i>tau</i>(alpha) flagging intractable complexes (<font face='Courier'>WARNING_INTRACTABLE</font> in CLI output):",
        s_body,
    ))
    story.append(render_eq_png(
        [r"\hat{\tau}(\alpha) = \inf\left\{\tau\in[0,1] : \frac{n}{n+1}\hat{R}_n(\tau) + \frac{1}{n+1} \leq \alpha\right\} \quad \Longrightarrow \quad \mathbf{E}[L(\hat{\tau}(\alpha))] \leq \alpha"],
        "(9)", eq_dir / "eq9.png", fontsize=9.0,
    ))

    story.append(Paragraph("2.4 Orthogonal Native C++ Vinardo (V8b) and Backbone / OpenMM Rescue (V8c)", s_h2))
    story.append(Paragraph(
        "To evaluate active rescue mechanisms on flagged complexes, we implemented native C++ <font face='Courier'>--scoring vinardo</font> [2] (radii C=2.0, N=1.7, O=1.6) and <font face='Courier'>--soft_repulsion</font> in <font face='Courier'>everything.cpp</font>, alongside a pre-2020 coarse backbone <b>KORP-BB</b> log-odds tensor [27] and 2-stage soft-core OpenMM 8.6 (amber/ff14SB + OpenFF 2.1.0 Sage) flex-pocket relaxation [28, 29]:",
        s_body,
    ))
    story.append(render_eq_png(
        [r"E_{\mathrm{Vinardo}}(\mathbf{x}) = \frac{1}{1+1.923\,N_{\mathrm{rot}}}\sum_{i<j}\left[-0.045\,e^{-(d_{ij}/0.8)^2} + 0.800\,\max(0,-d_{ij})^2 - 0.035\,f_{\mathrm{hyd}}(d_{ij}) - 0.600\,f_{\mathrm{hb}}(d_{ij})\right]"],
        "(10)", eq_dir / "eq10.png", fontsize=8.5,
    ))
    story.append(Paragraph(
        "<i>Role of <b>Orchestrator Gemini 4 Neon</b> (Stages 2.3–2.4 &amp; Section 3):</i> Implemented the vectorized NumPy/SciPy <font face='Courier'>L-BFGS-B</font> V8a objective, the 82-feature extractor and CRC calibrator (<font face='Courier'>vina_kb_v7/</font>), C++ <font face='Courier'>vinardo_mode</font> and <font face='Courier'>KORP-BB</font>, OpenMM/OpenFF soft-core driver, programmatic zero-leakage cohort audit scripts, McNemar/Wilcoxon/bootstrap evaluators, and PyMOL visualization pipelines under human verification (Table 1).",
        s_body,
    ))

    t1_ai = [
        ("S1. Search & GPU Grids", "cache.cpp, parallel_mc.cpp,<br/>gpu_grid.hip, gpu_grid_stub.cpp", "MAP-Elites, SVGD (Eq. 1), DRO quadrature (Eq. 2), 7-state LSE (Eq. 3), ROCm HIP kernel & CPU stub", "Exact 32MA baseline parity & GPU parity (<=6.4e-4 kcal/mol)"),
        ("S2. V2.1 HF & MF-RBF", "hf_scorer.cpp,<br/>precalculate.h, MF-RBF scripts", "Directional terms (Eq. 5), Sinkhorn OT (Eq. 6), ANM-LRT (Eq. 7), torsion gradients", "Pre-2020 weight freeze & finite-diff check (5.97e-5)"),
        ("S3. V8a Soft-Core Cleanup", "vina_kb_v8/<br/>post_opt_softcore.py", "Analytical L-BFGS-B + MMFF94s solver (Eq. 8) & Bank 4 parameter sweep", "Zero crystal leakage guard & PB non-regression check"),
        ("S4. V7 Conformal Abstainer", "vina_kb_v7/<br/>extract_v7_features.py,<br/>meta_router.py", "82 pocket/ANM/ligand/Stage-1 descriptors, UniProt CV, Bank-4 CRC (Eq. 9)", "Conceived intractable-case abstention & verified zero fold/test leakage"),
        ("S5. V8b–V8c Rescue", "everything.cpp, atom_constants.h,<br/>vina_kb_v8/*", "C++ Vinardo (Eq. 10), KORP-BB potential, OpenMM+OpenFF flex-pocket & Top-20 pool", "Transparent negative-result retention & oracle diagnosis"),
        ("S6. Audits, CLI & Preprint", "zero_leakage_audit_v6.json,<br/>vina_kb_screen.py, manuscript/*", "Leakage checks, McNemar/Wilcoxon stats, PyMOL figures, LaTeX/ReportLab manuscript", "Full human audit of raw CSVs, DOIs & CAPES/CNPq compliance"),
    ]
    t1_table_data = [
        [Paragraph("Stage", s_tbl_h), Paragraph("Modules / Files", s_tbl_h), Paragraph("Assisted Tasks (Orchestrator Gemini 4 Neon)", s_tbl_h), Paragraph("Human Scientific Control & Verification", s_tbl_h)],
    ] + [
        [Paragraph(f"<b>{a}</b>", s_tbl), Paragraph(f"<font face='Courier' size='6.7'>{b}</font>", s_tbl), Paragraph(c, s_tbl), Paragraph(d, s_tbl)]
        for a, b, c, d in t1_ai
    ]
    story.append(KeepTogether([
        Paragraph("<b>Table 1.</b> Traceability matrix of <b>Orchestrator Gemini 4 Neon</b> (Google Antigravity) assistance across Vina-KB methodological stages.", s_cap),
        styled_table(t1_table_data, [2.6 * cm, 4.1 * cm, 5.4 * cm, 4.9 * cm], font_size=7.2, align_left_all=True),
    ]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("3. Zero-Leakage Benchmarks and Statistical Protocol", s_h1))
    t2_data = [
        ["Split", "Role", "N", "Overlap vs Train-Pre2020 (PDB / UniProt / Key)", "Audit"],
        ["Train-Pre2020", "Weights V2.1, V7 CV, KORP-BB", "158", "Reference (<= 2019-12-04)", "-"],
        ["Bank 4", "CRC calibration & V8 params", "50", "0 / 0 / 0 (>= 2020-01-01)", "PASS"],
        ["Bank 1", "Blind Holo redocking", "30", "0 / 0 / 0 (>= 2021-08-25)", "PASS"],
        ["PoseBusters", "Blind Holo + PB-Valid", "227", "0 / 12 (214 novel UniProt) / 0", "PASS"],
        ["Bank 2-40", "Blind Apo/Holo OOD", "40", "0 / 0 / 0", "PASS"],
        ["Bank 3A (Kd/Ki)", "Blind temporal scoring", "90/110", "0 / 5 / 0 (Test >= 2020-01-15)", "PASS"],
        ["Bank 3B (ChEMBL)", "Blind VS (6 targets <35% ID)", "1,140", "0 / 0 / 0 (180 act / 960 inact)", "PASS"],
    ]
    story.append(KeepTogether([
        Paragraph("<b>Table 2.</b> Zero-leakage audit summary across training, conformal calibration, and strictly blind post-2020 cohorts.", s_cap),
        styled_table(t2_data, [3.1 * cm, 4.1 * cm, 1.3 * cm, 6.8 * cm, 1.7 * cm], font_size=7.5),
    ]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("4. Results", s_h1))
    story.append(Paragraph(
        "<b>GPU Speedups &amp; Numerical Parity:</b> On an AMD Radeon RX 9070 XT (gfx1201), <font face='Courier'>gpu_grid.hip</font> achieved 59.0x cold-start (32MA) and 283.7x steady-state (6WFN_vs_2OB0) 7-state LSE grid speedups (max diff &lt;= 6.40e-4 kcal/mol), while batched Vina scoring reached <b>1,333,398.4 poses/s</b> (38.59x vs host C++, parity diff 9.3e-5 kcal/mol). Default CPU-only compilation links zero GPU libraries and runs out of the box.",
        s_body,
    ))

    t3_data = [
        ["Method (PoseBusters Blind, N=227)", "Top-1 <= 2A [95% CI]", "PB-Valid (%)", "PB-Valid & <= 2A [95% CI]", "Med RMSD", "Time (s)"],
        ["V0 (Vanilla Vina 1.1.2, exh=8)", "73.6% [67.8, 79.3]", "84.6%", "64.3% [58.1, 70.5]", "0.893 A", "8.3 s"],
        ["V4-S1 (exh=4 + HF V2.1)", "77.5% [71.8, 82.8]", "84.6%", "68.7% [62.6, 74.5]", "0.849 A", "6.5 s"],
        ["V6a (GPU + 6+4-DOF MF-RBF)", "77.1% [71.4, 82.4]", "82.4%", "65.2% [59.0, 71.4]", "0.843 A", "17.3 s"],
        ["V8a (V4-S1 + SoftCore MMFF94s)", "77.5% [71.8, 82.8]", "98.7%", "76.7% [70.9, 81.9]", "0.849 A", "7.0 s"],
        ["V8b (+ Selective Vinardo + V8a)", "77.5% [71.8, 82.8]", "98.7%", "76.2% [70.5, 81.5]", "0.848 A", "8.0 s"],
        ["V8c (+ OpenMM 2-Stage FlexPocket)", "77.1% [71.4, 82.4]", "98.7%", "76.2% [70.5, 81.5]", "0.853 A", "7.4 s"],
        ["Diagnostic: Top-20 Multi-Engine Pool", "94.7% (Oracle)", "-", "-", "-", "-"],
    ]
    story.append(KeepTogether([
        Paragraph("<b>Table 3.</b> Blind <font face='Courier'>PoseBusters</font> (<i>N</i>=227) evaluation across V0–V8c and multi-engine Top-20 pool oracle.", s_cap),
        styled_table(t3_data, [5.4 * cm, 3.1 * cm, 2.0 * cm, 3.5 * cm, 1.6 * cm, 1.4 * cm], font_size=7.4),
    ]))
    story.append(Spacer(1, 5))

    t4_data = [
        ["Bank 3B ChEMBL (6 Targets, N=1,140)", "AUROC", "BEDROC(20)", "BEDROC(80.5)", "EF 1%", "EF 5%", "LogAUC", "Time (ms)"],
        ["V0_screen (Vanilla Vina, exh=8)", "0.7173", "0.3730", "0.3404", "2.64", "2.53", "0.2974", "9,368"],
        ["V4_S1_screen (exh=4 + HF V2.1)", "0.7187", "0.4348", "0.4545", "4.22", "3.06", "0.3200", "7,566"],
        ["V6a_screen (exh=4 + 6+4-DOF)", "0.7133", "0.4081", "0.3995", "2.64", "2.85", "0.3065", "9,525"],
    ]
    story.append(KeepTogether([
        Paragraph("<b>Table 4.</b> Blind ChEMBL low-homology virtual screening (<font face='Courier'>Bank 3B</font>, <i>N</i>=1,140) comparison.", s_cap),
        styled_table(t4_data, [5.4 * cm, 1.5 * cm, 1.9 * cm, 2.1 * cm, 1.4 * cm, 1.4 * cm, 1.6 * cm, 1.7 * cm], font_size=7.4),
    ]))
    story.append(Spacer(1, 5))

    story.append(Paragraph(
        "<b>Key Gains and Honest Findings:</b> Across blind PoseBusters (<i>N</i>=227), <b>V8a</b> boosts physically valid hit recovery (<font face='Courier'>PB-Valid &amp; &lt;= 2.0 A</font>) by <b>+12.4 pp</b> over vanilla Vina and <b>+8.0 pp</b> over V4-S1 (+18/-0, <i>p</i>=7.63e-6; total <font face='Courier'>PB-Valid</font> 84.6% -> 98.7%, <i>p</i>=4.66e-10) in ~264 ms mean overhead. On unseen ChEMBL virtual screening (Bank 3B), V4-S1 lifts EF 1% by <b>+60.0%</b> (4.22 vs. 2.64) and BEDROC(80.5) by <b>+33.5%</b> while running 19.2% faster (macrocyclic BCL2 favored V0 AUROC 0.719 vs. 0.628; Bank 3A Kd/Ki Pearson <i>r</i>=0.357 vs. 0.382 V0). Crucially, <b>V7-Online</b> achieves <b>AUROC = 0.871</b> for all-fail detection on PoseBusters (95.7% selective accuracy at 51.1% coverage, alpha=0.15) and <b>0.860</b> on Bank 1, whereas intra-Vina solver routing ties V4-S1 (77.5%, <i>p</i>=1.0). On Bank 2-40 Apo/Holo pairs (<i>N</i>=40), V8a lifts <font face='Courier'>PB-Valid</font> to <b>97.5%</b> (<i>p</i>=0.0078), while V8b and V8c OpenMM flex-pocket (40/40 PB, 22/22 B2-40 converged) do not lift Top-1 beyond 77.5%/17.5% because local minimization cannot jump across misplaced basins—even though the combined Top-20 pool contains &lt;=2.0 A poses in <b>94.7%</b> (PoseBusters) and <b>52.5%</b> (Bank 2-40) of cases.",
        s_body,
    ))

    for fkey, cap_txt in [
        ("fig1", "<b>Figure 1.</b> Vina-KB V0–V6 zero-leakage benchmarks across Bank 1, PoseBusters, Bank 3B ChEMBL screening, and Bank 2-40 Apo/Holo cross-docking."),
        ("fig2", "<b>Figure 2.</b> Structural showcase: native crystal pose (forest green), Vina-KB rescued Top-1 pose (cyan), and vanilla Vina V0 Top-1 failure (magenta)."),
        ("fig3", "<b>Figure 3.</b> Blind V7 conformal abstention and risk-coverage performance across PoseBusters (AUROC=0.871), Bank 1 (0.860), and Bank 2-40 (0.696)."),
        ("fig4", "<b>Figure 4.</b> Incremental V0–V8c ladder progression, Pareto runtime frontier, and Top-20 multi-engine pool headroom (94.7% PoseBusters / 52.5% Bank 2-40)."),
    ]:
        story.append(KeepTogether([
            scaled_image(figs[fkey], W, 10.6 * cm),
            Paragraph(cap_txt, s_cap),
        ]))

    story.append(Paragraph("5. Discussion: Why Geometry Cleanup Works and Where Headroom Lives", s_h1))
    story.append(Paragraph(
        "Three lessons emerge from our zero-leakage progression: (1) <b>Post-docking soft-core to MMFF94s (V8a) eliminates physical geometry failures:</b> roughly 42% (24/57) of PoseBusters validity-adjusted failures in Vina outputs reflect mild steric overlaps or bond/ring distortions despite accurate basin placement, which Eq. (8) repairs cleanly in ~264 ms (98.7% PB-Valid). (2) <b>Local minimization cannot escape misplaced energy basins:</b> even Amber ff14SB + OpenFF 2.1.0 sidechain relaxation shifts atoms by only ~0.3–1.0 A, leaving wrong-subpocket Top-1 poses trapped locally. (3) <b>Surgical Top-20 pool rescoring on intractable cases is the key missing lever:</b> V7-Online (AUROC = 0.871) already isolates the ~18–25% failure cohort whose combined multi-engine Top-20 pool already contains &lt;= 2.0 A poses in <b>94.7%</b> (PoseBusters) and <b>52.5%</b> (Bank 2-40) of cases.",
        s_body,
    ))

    story.append(Paragraph("6. Quick Start & Call for Community Forks", s_h1))
    story.append(Paragraph(
        "All source code, weights, conformal bundles, and the production CLI <font face='Courier'>vina_kb_screen.py</font> are openly hosted at <font color='#0e6251'><b>https://github.com/euzebiogb/VINA_KB</b></font> (Apache-2.0, CPU-only by default):",
        s_body,
    ))
    story.append(Preformatted(
        "git clone https://github.com/euzebiogb/VINA_KB && cd VINA_KB\n"
        "conda env create -f environment.yml && conda activate vina-kb\n"
        "cd vina_src/build/linux/release && make -j8 && cd ../../../..\n"
        "python3 vina_kb_screen.py --receptor target.pdb --ligands lib.smi \\\n"
        "  --ref_ligand ref.sdf --mode best --out results --workers 4 --cpu 4",
        s_code,
    ))

    t5_raw = [
        ("1. Neural Pool Rescoring", "vina_kb_v8/run_v8b_vinardo_rescue.py", "Unlock 94.7%/52.5% Top-20 Pool Oracle via GNINA / RTMScore on abstention-flagged intractable cases"),
        ("2. CUDA / Metal Backend", "vina_src/src/lib/gpu_grid.h", "Port 59–284x grid & 1.33M poses/s batch kernels beyond AMD ROCm"),
        ("3. Conformal --flex Apo", "vina_kb_v7/meta_router.py", "Trigger flexible sidechains when V7 flags severe Apo clash risk"),
        ("4. dG Affinity Head", "vina_src/src/lib/hf_scorer.cpp", "Calibrate desolvation/entropy on Bank 3A for cross-target Kd/Ki"),
        ("5. External Benchmarks", "vina_kb_screen.py", "Independent stress-tests on LIT-PCBA, DEKOIS 2.0, and prospective screens"),
    ]
    t5_data = [
        [Paragraph("Fork Opportunity", s_tbl_h), Paragraph("Entry Point in VINA_KB", s_tbl_h), Paragraph("Expected Scientific Impact", s_tbl_h)],
    ] + [
        [Paragraph(f"<b>{col1}</b>", s_tbl), Paragraph(f"<font face='Courier' size='6.9'>{col2}</font>", s_tbl), Paragraph(col3, s_tbl)]
        for col1, col2, col3 in t5_raw
    ]
    story.append(KeepTogether([
        Paragraph("<b>Table 5.</b> Concrete community fork entry points and expected scientific impact.", s_cap),
        styled_table(t5_data, [3.5 * cm, 5.7 * cm, 7.8 * cm], font_size=7.4, align_left_all=True),
    ]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("7. Declaration of Artificial Intelligence Use (CAPES & CNPq Compliance)", s_h1))
    story.append(Paragraph(
        "In strict compliance with <b>Portaria CAPES nº 494, de 10 de dezembro de 2026</b> (DOU 14 dez. 2026, grounded in the preservation of human <i>cognitive and epistemic sovereignty</i>) [35] and <b>Portaria CNPq nº 2.664, de 6 de março de 2026</b> (Art. 9º, I, <i>c, d, f</i>) [36]: "
        "(1) <b>AI Tool &amp; Model:</b> Assistance used <b>Google Antigravity</b> operating the <b>Orchestrator Gemini 4 Neon</b> model (December 2026). "
        "(2) <b>Exact Purpose &amp; Stages:</b> Applied exclusively as technical engineering and drafting support across the workflow stages in Table 1 (C++14/HIP/Python implementation, zero-leakage cohort audits, nonparametric statistical scripts, PyMOL/Matplotlib plotting, and LaTeX/PDF formatting). "
        "(3) <b>Human Verification:</b> Every hypothesis, mathematical derivation, negative-result retention decision, raw benchmark log, and DOI citation was independently executed and audited by the human author (<b>Euzébio Guimarães Barbosa</b>). "
        "(4) <b>Non-Authorship &amp; Responsibility:</b> No AI system holds authorship credit; the human author assumes integral intellectual, technical, civil, and ethical responsibility for all published code and scientific claims.",
        s_body,
    ))

    story.append(Paragraph("8. Acknowledgments and Mandatory Attributions", s_h1))
    story.append(Paragraph(
        "The author thanks the <b>Universidade Federal do Rio Grande do Norte (UFRN)</b>, the <b>Departamento de Farmácia (FAR)</b>, and the <b>Laboratório de Química Farmacêutica Computacional (LABQFC)</b> for institutional support, as well as the <b>Conselho Nacional de Desenvolvimento Científico e Tecnológico (CNPq)</b> for financial support via a Research Productivity Fellowship (<i>Bolsa de Produtividade em Pesquisa – PQ</i>, Chamada CNPq nº 23/2025, Process <font face='Courier'>304208/2026-4</font>). "
        "<b>Mandatory Software &amp; Database Attributions:</b> Vina-KB builds upon <b>AutoDock Vina 1.1.2</b> (Oleg Trott &amp; Arthur J. Olson, The Scripps Research Institute) [1] under the Apache-2.0 License with full modification notices preserved. Experimental protein–ligand coordinates and affinities were retrieved from the <b>RCSB Protein Data Bank</b> (<font color='#0e6251'>https://www.rcsb.org/</font>) [33] under the RCSB PDB Usage Policy. Virtual screening bioactivity cohorts were retrieved from the <b>EMBL-EBI ChEMBL Database</b> [34] under ChEMBL Terms of Use. Structural 3D overlays were rendered with <b>PyMOL Open-Source</b> (<font color='#0e6251'>https://www.pymol.org/</font>, Schrödinger, LLC). We also acknowledge <b>RDKit</b>, <b>OpenMM 8.6</b> [28], <b>Open Force Field 2.1.0 Sage</b> [29], <b>PoseBusters</b> [5], <b>Open Babel</b>, <b>scikit-learn</b>, <b>SciPy</b>, <b>NumPy</b>, <b>Matplotlib</b>, <b>ReportLab</b>, and technical engineering support from <b>Orchestrator Gemini 4 Neon</b> (Google Antigravity).",
        s_body,
    ))

    story.append(Paragraph("Data Availability & Conflict of Interest", s_h1))
    story.append(Paragraph(
        "All source code, weights, conformal models, and benchmark summaries are openly available under Apache-2.0 at <font color='#0e6251'>https://github.com/euzebiogb/VINA_KB</font>. The author declares no competing financial interests.",
        s_body,
    ))

    story.append(Paragraph("References", s_h1))
    refs = [
        "[1] Trott O, Olson AJ. AutoDock Vina. J. Comput. Chem. 31, 455–461 (2010). DOI: 10.1002/jcc.21334.",
        "[2] Quiroga R, Villarreal MA. Vinardo. PLoS ONE 11(5): e0155183 (2016). DOI: 10.1371/journal.pone.0155183.",
        "[3] Ferreira de Freitas R, Schapira M. Atomic protein–ligand interactions in the PDB. MedChemComm 8, 1970–1981 (2017).",
        "[4] Nittinger E et al. Hydrogen Bond Interaction Patterns. J. Med. Chem. 60(10), 4245–4257 (2017).",
        "[5] Buttenschoen M, Morris GM, Deane CM. PoseBusters. Chem. Sci. 15, 3130–3139 (2024). DOI: 10.1039/D3SC04185A.",
        "[6] Mouret J-B, Clune J. MAP-Elites. arXiv:1504.04909 (2015).",
        "[7] Liu Q, Wang D. Stein Variational Gradient Descent. NeurIPS (2016).",
        "[8] Hansen N. The CMA Evolution Strategy: A Tutorial. arXiv:1604.00772 (2016).",
        "[9] Mohajerin Esfahani P, Kuhn D. Wasserstein DRO. Math. Program. 171, 115–166 (2018).",
        "[10] Ikeguchi M et al. Protein Structural Change Upon Ligand Binding: LRT. Phys. Rev. Lett. 94, 078102 (2005).",
        "[11] Cuturi M. Sinkhorn Distances. NeurIPS (2013); [12] Cuturi M, Doucet A. Wasserstein Barycenters. ICML (2014).",
        "[13] Li J et al. Leak Proof PDBBind (2023); [14] Wang Y et al. Digital Discovery 4, 1209–1220 (2025); [15] Graber D et al. Nat. Mach. Intell. (2025).",
        "[16] Angelopoulos AN et al. Conformal Risk Control. ICLR (2024); [17] Learn then Test (2022); [18] Jang S et al. IEEE Access (2026); [19] Hao H et al. ConfDock (2026).",
        "[20] Chen P et al. DLIGAND2 (2019); [21] Yang C, Zhang Y. Delta ML (2022); [22] Pya N, Wood SN. SCAM (2015); [23] You S et al. DLN (2017).",
        "[24] March A, Willcox K. MF-RBF. AIAA J. 50(5) (2012); [25] Peherstorfer B et al. SIAM Rev. 60(3) (2018).",
        "[26] Halgren TA. MMFF94. J. Comput. Chem. 17, 490–519 (1996); [27] Kadukova M et al. KORP-PL. Bioinformatics 37(7) (2021).",
        "[28] Eastman P et al. OpenMM 8. J. Phys. Chem. B 128(1) (2024); [29] Boothroyd S et al. OpenFF 2.0.0 Sage. J. Chem. Theory Comput. (2023).",
        "[30] Hyvarinen A. Score Matching (2005); Vincent P (2011); Czarnecki WM et al. Sobolev Training (2017).",
        "[31] McNutt AT et al. GNINA 1.0 (2021); [32] Shen C et al. RTMScore (2022); [33] Berman HM et al. PDB (2000); [34] Zdrazil B et al. ChEMBL (2024).",
        "[35] CAPES. Portaria CAPES nº 494, de 10 de dezembro de 2026 (Diretrizes para o uso de IA na pós-graduação e pesquisa). DOU, 14 dez. 2026.",
        "[36] CNPq. Portaria CNPq nº 2.664, de 6 de março de 2026 (Política de Integridade na Atividade Científica do CNPq). DOU, mar. 2026.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    print(f"BUILT_PDF -> {out_pdf}")


def main() -> int:
    figs = prepare_figures()
    out_pdf = MAN_DIR / "Vina_KB_ChemRxiv_Preprint.pdf"
    build_pdf(figs, out_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
