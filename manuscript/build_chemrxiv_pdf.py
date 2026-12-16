"""Assemble manuscript figures and render publication-ready ChemRxiv PDF via ReportLab."""

from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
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

    # Composite 2x2 structural showcase figure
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
    shutil.copy2(REPO_ROOT / "benchmark" / "results" / "v7_meta_router" / "v7_meta_router_results.png", f3)

    f4 = FIG_OUT / "Fig4_v8_ladder_progression.png"
    shutil.copy2(REPO_ROOT / "benchmark" / "results" / "v8_ladder" / "v8_ladder_progression.png", f4)

    return {"fig1": f1, "fig2": f2, "fig3": f3, "fig4": f4}


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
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


def styled_table(data: list[list[str]], col_widths: list[float], font_size: float = 8.0) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a52")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7f9")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cccccc")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def build_pdf(figs: dict[str, Path], out_pdf: Path) -> None:
    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=15.5, leading=19.5, alignment=TA_LEFT, textColor=colors.HexColor("#12263a"), spaceAfter=8)
    s_author = ParagraphStyle("Author", parent=styles["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor("#333333"), spaceAfter=10)
    s_h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=colors.HexColor("#1f3a52"), spaceBefore=12, spaceAfter=5)
    s_h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.3, leading=13.5, textColor=colors.HexColor("#2c5270"), spaceBefore=8, spaceAfter=4)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13.6, alignment=TA_JUSTIFY, spaceAfter=6)
    s_cap = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#333333"), spaceBefore=3, spaceAfter=10)
    s_callout = ParagraphStyle("Callout", parent=styles["Normal"], fontSize=9.0, leading=12.5, textColor=colors.HexColor("#12263a"))
    s_code = ParagraphStyle("Code", fontName="Courier", fontSize=8.2, leading=11.0, backColor=colors.HexColor("#f2f4f7"), leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=8)
    s_ref = ParagraphStyle("Ref", parent=styles["Normal"], fontSize=8.3, leading=11.2, leftIndent=14, firstLineIndent=-14, spaceAfter=3)
    s_tbl_h = ParagraphStyle("TblHead", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.6, leading=9.8, textColor=colors.white)
    s_tbl = ParagraphStyle("TblCell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, leading=9.8, textColor=colors.HexColor("#111111"))

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=1.8 * cm,
        title="Vina-KB ChemRxiv Preprint",
    )
    W = A4[0] - 4.0 * cm
    story = []

    story.append(Paragraph(
        "Vina-KB: A Portable Physics-Informed Extension of AutoDock Vina with Soft-Core Post-Optimization and Conformal Failure Abstention — Open Benchmarks and Call for Community Forks",
        s_title,
    ))
    story.append(Paragraph(
        "<b>[Author Name(s) to be completed before ChemRxiv submission]</b><br/>"
        "[Department / Institution, City, Country] &nbsp;|&nbsp; Corresponding Author: <i>[email@institution.edu]</i><br/>"
        "<b>Open-Source Repository &amp; Pre-Trained Models:</b> <font color='#0e6251'>https://github.com/euzebiogb/VINA_KB</font> (Apache-2.0)",
        s_author,
    ))

    # Community callout box
    call_tbl = Table([[Paragraph(
        "<b>Community Invitation &amp; Forkable Architecture:</b> Vina-KB builds cleanly as a <b>100% CPU-only binary by default</b> (with opt-in AMD ROCm HIP GPU acceleration via <font face='Courier'>USE_ROCM=1</font>) and ships a one-command virtual screening CLI (<font face='Courier'>vina_kb_screen.py</font>). We explicitly invite computational chemists and ML developers to benchmark, stress-test, and fork <font color='#0e6251'><b>https://github.com/euzebiogb/VINA_KB</b></font> to explore neural rescoring over our Top-20 pool (<b>94.7%</b> PoseBusters / <b>52.5%</b> Apo/Holo oracle headroom) and flexible-sidechain extensions.",
        s_callout,
    )]], colWidths=[W])
    call_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eaf4f4")),
        ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#16a085")),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(call_tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Abstract", s_h1))
    story.append(Paragraph(
        "Classical empirical molecular docking remains central to structure-based virtual screening, yet faces three bottlenecks: isotropic grids lacking directional interaction physics, post-docking steric clashes or valence distortions failing PoseBusters checks, and an absence of calibrated uncertainty abstention on intractable (\"all-fail\") targets. We present <b>Vina-KB</b>, a C++14 and Python extension of AutoDock Vina 1.1.2 integrating: (i) multimodal global search (MAP-Elites niches, SVGD repulsion, CMA crankshaft moves, and B-factor Wasserstein DRO grid smoothing); (ii) directional H-bonding, weak C–H···O/N polarization, pi-stacking, halogen sigma-holes, salt bridges, Sinkhorn Optimal Transport pocket matching, and ANM Linear Response Theory rescoring (<b>V2.1 HF</b>); (iii) a fast (~264 ms), zero-leakage two-stage soft-core repulsion to MMFF94s post-optimization layer (<b>V8a</b>); (iv) native C++ <b>Vinardo</b> and <font face='Courier'>--soft_repulsion</font> support (<b>V8b</b>); and (v) a conformal risk-control abstainer (<b>V7-Online</b>) trained on pocket, ligand, and Stage-1 funnel descriptors. Under strict zero-leakage pre/post-2020 splits (Train-Pre2020 <i>N</i>=158; Bank 4 calibration <i>N</i>=50), blind evaluation on <b>PoseBusters</b> (<i>N</i>=227; 94.3% novel UniProts) lifts physically valid hit recovery (<font face='Courier'>PB-Valid &amp; &lt;= 2.0 A</font>) from <b>64.3%</b> (vanilla Vina) and <b>68.7%</b> (V4-S1) to <b>76.7%</b> (V8a, +12.4 pp over V0; +18/-0 over V4-S1, McNemar <i>p</i>=7.63e-6) and increases total <font face='Courier'>PB-Valid</font> from <b>84.6% to 98.7%</b> (<i>p</i>=4.66e-10) at 7.0 s median runtime vs. 8.3 s for vanilla Vina. On unseen ChEMBL virtual screening (6 targets &lt;35% seqID, <i>N</i>=1,140 ligands), V4-S1 improves EF 1% by <b>+60.0%</b> (4.22 vs. 2.64) and BEDROC(alpha=80.5) by <b>+33.5%</b> (0.4545 vs. 0.3404). Furthermore, V7-Online detects all-fail complexes with <b>AUROC = 0.871</b> on PoseBusters (reaching <b>95.7%</b> selective Top-1 accuracy at 51.1% coverage). We also report negative results transparently: intra-Vina routing ties V4-S1, coarse backbone-only rescoring and local OpenMM sidechain relaxation (40/40 parameterized) do not improve Top-1 accuracy, and rigid Apo pockets with &lt;2.0 A clashes remain hard (17.5% Top-1 on Bank 2-40) even though the multi-engine Top-20 pool already contains &lt;=2.0 A poses in <b>94.7%</b> (PoseBusters) and <b>52.5%</b> (Bank 2-40) of complexes.",
        s_body,
    ))

    story.append(Paragraph("1. Introduction", s_h1))
    story.append(Paragraph(
        "Empirical docking engines such as AutoDock Vina [1] and Vinardo [2] deliver rapid virtual screening but rely on distance-only grids lacking 3D directional interaction physics [3, 4]. Recent benchmarks [5] demonstrated that docking poses frequently fail physical plausibility audits due to mild steric overlaps or strained ligand geometries, while dataset-hygiene audits [13–15] showed that uncurated splits exaggerate performance via target memorization. Vina-KB integrates diversity-preserving search (MAP-Elites [6], SVGD [7], CMA [8]), Wasserstein DRO [9], Linear Response Theory [10], Sinkhorn Optimal Transport [11, 12], multifidelity RBF optimization [24, 25], two-stage soft-core MMFF94s geometry cleanup [26], and Conformal Risk Control [16–19] into an open, reproducible platform audited strictly against temporal and UniProt leakage.",
        s_body,
    ))

    story.append(Paragraph("2. Architecture and Methods (V0 -> V8c)", s_h1))
    story.append(Paragraph("2.1 Enhanced Search, B-Factor DRO, and Native C++ V2.1 Rescoring", s_h2))
    story.append(Paragraph(
        "In Vina-KB, Monte Carlo workers combine MAP-Elites behavioral niches [6], SVGD inter-trajectory repulsion [7], and correlated CMA crankshaft perturbations [8], while <font face='Courier'>--dro_bfactor</font> integrates receptor grid densities over 3-point crystallographic B-factor uncertainty quadrature [9]. Candidate modes are rescored in C++ (<font face='Courier'>hf_scorer</font>, <font face='Courier'>weights/v21_weights.txt</font>) via 3D directional H-bonds, weak polarized C–H···O/N contacts, pi-stacking, halogen sigma-holes, salt bridges, buried polar balance, Sinkhorn Optimal Transport pocket matching [11], and ANM Linear Response Theory (closest &lt;=55 C-alpha atoms, 10 A cutoff) [10]. Optional AMD ROCm HIP acceleration (<font face='Courier'>gpu_grid.hip</font>, <font face='Courier'>USE_ROCM=1</font>) populates 7-state ANM LogSumExp grids and evaluates batched Vina scores, while <font face='Courier'>USE_ROCM=0</font> (default) compiles cleanly to pure CPU via <font face='Courier'>gpu_grid_stub.cpp</font>.",
        s_body,
    ))
    story.append(Paragraph("2.2 Two-Stage Soft-Core -> MMFF94s Post-Optimization (V8a) & Conformal Abstention (V7)", s_h2))
    story.append(Paragraph(
        "Strictly using docked heavy-atom coordinates (zero reference coordinates), borderline or invalid poses (min <i>d/(R_r+R_l)</i> &lt; 0.74 or any PoseBusters failure) undergo analytical L-BFGS-B minimization over Stage 1A bounded soft-core repulsion (<i>u^2 / (1 + 1.5 u^2)</i> with 0.78<i>R</i> cutoff) followed by Stage 1B quadratic repulsion (0.76<i>R</i>) + MMFF94s [26] + tether (<i>k</i>=10.0, <i>w</i>=50.0, calibrated on Bank 4). Concurrently, <b>V7-Online</b> (ShallowRF selected via 5-fold UniProt-grouped CV on Train-Pre2020) uses 64 static pocket/ANM/2D-ligand/coupling descriptors plus 18 Stage-1 funnel descriptors to predict solvability <i>p_solv</i> and flag <font face='Courier'>WARNING_CASO_OMISSO</font> via Bank-4 Conformal Risk Control [16]. Native C++ <font face='Courier'>--scoring vinardo</font> + <font face='Courier'>--soft_repulsion</font> (<b>V8b</b>), a Train-Pre2020 backbone-frame 3D potential inspired by KORP-PL [27], and 2-stage soft-core OpenMM 8.6 + OpenFF 2.1.0 flex-pocket relaxation [28, 29] (<b>V8c</b>) were also implemented and evaluated.",
        s_body,
    ))

    story.append(Paragraph("3. Zero-Leakage Audit and Benchmark Splits", s_h1))
    t1_data = [
        ["Split", "Role", "N", "Overlap vs Train-Pre2020 (PDB / UniProt / Key)", "Audit"],
        ["Train-Pre2020", "Weights V2.1, V7 CV, V8c BB", "158", "Reference (<= 2019-12-04)", "-"],
        ["Bank 4", "CRC calibration & V8 params", "50", "0 / 0 / 0 (>= 2020-01-01)", "PASS"],
        ["Bank 1", "Blind Holo redocking", "30", "0 / 0 / 0 (>= 2021-08-25)", "PASS"],
        ["PoseBusters", "Blind Holo + PB-Valid", "227", "0 / 12 (214 novel UniProt) / 0", "PASS"],
        ["Bank 2-40", "Blind Apo/Holo OOD", "40", "0 / 0 / 0", "PASS"],
        ["Bank 3A (Kd/Ki)", "Blind temporal scoring", "90/110", "0 / 5 / 0 (Test >= 2020-01-15)", "PASS"],
        ["Bank 3B (ChEMBL)", "Blind VS (6 targets <35% ID)", "1,140", "0 / 0 / 0 (180 act / 960 inact)", "PASS"],
    ]
    story.append(styled_table(t1_data, [3.1 * cm, 4.1 * cm, 1.3 * cm, 6.8 * cm, 1.7 * cm], font_size=7.7))
    story.append(Spacer(1, 6))

    story.append(Paragraph("4. Results", s_h1))
    story.append(Paragraph(
        "<b>GPU Speedups &amp; Numerical Parity:</b> On an AMD Radeon RX 9070 XT (gfx1201), <font face='Courier'>gpu_grid.hip</font> achieved 59.0x cold-start (32MA) and 283.7x steady-state (6WFN_vs_2OB0) 7-state LSE grid population speedups (max diff &lt;= 6.40e-4 kcal/mol), while batched Vina scoring reached <b>1,333,398.4 poses/s</b> (38.59x vs host C++, parity diff 9.3e-5 kcal/mol). Default CPU-only compilation links zero GPU libraries and runs smoothly on any Linux/WSL2 host.",
        s_body,
    ))

    t2_data = [
        ["Method (PoseBusters Blind, N=227)", "Top-1 <= 2A [95% CI]", "PB-Valid (%)", "PB-Valid & <= 2A [95% CI]", "Med RMSD", "Time (s)"],
        ["V0 (Vanilla Vina 1.1.2, exh=8)", "73.6% [67.8, 79.3]", "84.6%", "64.3% [58.1, 70.5]", "0.893 A", "8.3 s"],
        ["V4-S1 (exh=4 + HF V2.1)", "77.5% [71.8, 82.8]", "84.6%", "68.7% [62.6, 74.5]", "0.849 A", "6.5 s"],
        ["V6a (GPU + 6+4-DOF MF-RBF)", "77.1% [71.4, 82.4]", "82.4%", "65.2% [59.0, 71.4]", "0.843 A", "17.3 s"],
        ["V8a (V4-S1 + SoftCore MMFF94s)", "77.5% [71.8, 82.8]", "98.7%", "76.7% [70.9, 81.9]", "0.849 A", "7.0 s"],
        ["V8b (+ Selective Vinardo + V8a)", "77.5% [71.8, 82.8]", "98.7%", "76.2% [70.5, 81.5]", "0.848 A", "8.0 s"],
        ["V8c (+ OpenMM 2-Stage FlexPocket)", "77.1% [71.4, 82.4]", "98.7%", "76.2% [70.5, 81.5]", "0.853 A", "7.4 s"],
        ["Diagnostic: Top-20 Multi-Engine Pool", "94.7% (Oracle)", "-", "-", "-", "-"],
    ]
    story.append(styled_table(t2_data, [5.4 * cm, 3.1 * cm, 2.0 * cm, 3.5 * cm, 1.6 * cm, 1.4 * cm], font_size=7.6))
    story.append(Spacer(1, 6))

    t3_data = [
        ["Bank 3B ChEMBL (6 Targets, N=1,140)", "AUROC", "BEDROC(20)", "BEDROC(80.5)", "EF 1%", "EF 5%", "LogAUC", "Time (ms)"],
        ["V0_screen (Vanilla Vina, exh=8)", "0.7173", "0.3730", "0.3404", "2.64", "2.53", "0.2974", "9,368"],
        ["V4_S1_screen (exh=4 + HF V2.1)", "0.7187", "0.4348", "0.4545", "4.22", "3.06", "0.3200", "7,566"],
        ["V6a_screen (exh=4 + 6+4-DOF)", "0.7133", "0.4081", "0.3995", "2.64", "2.85", "0.3065", "9,525"],
    ]
    story.append(styled_table(t3_data, [5.4 * cm, 1.5 * cm, 1.9 * cm, 2.1 * cm, 1.4 * cm, 1.4 * cm, 1.6 * cm, 1.7 * cm], font_size=7.6))
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Key Gains and Honest Findings:</b> Across blind PoseBusters (<i>N</i>=227), <b>V8a</b> boosts physically valid hit recovery (<font face='Courier'>PB-Valid &amp; &lt;= 2.0 A</font>) by <b>+12.4 pp</b> over vanilla Vina and <b>+8.0 pp</b> over V4-S1 (+18/-0, <i>p</i>=7.63e-6; total <font face='Courier'>PB-Valid</font> 84.6% -> 98.7%, <i>p</i>=4.66e-10) in ~264 ms mean overhead. On unseen ChEMBL virtual screening (Bank 3B), V4-S1 lifts EF 1% by <b>+60.0%</b> (4.22 vs. 2.64) and BEDROC(80.5) by <b>+33.5%</b> while running 19.2% faster (note target-class variance: BCL2 favored V0 AUROC 0.719 vs. 0.628; Bank 3A Kd/Ki Pearson <i>r</i>=0.357 vs. 0.382 V0). Crucially, <b>V7-Online</b> achieves <b>AUROC = 0.871</b> for all-fail detection on PoseBusters (95.7% selective accuracy at 51.1% coverage, alpha=0.15) and <b>0.860</b> on Bank 1, whereas intra-Vina solver routing ties V4-S1 (77.5%, <i>p</i>=1.0). On Bank 2-40 Apo/Holo pairs (<i>N</i>=40), V8a lifts <font face='Courier'>PB-Valid</font> to <b>97.5%</b> (<i>p</i>=0.0078), while V8b and V8c OpenMM flex-pocket (40/40 PB, 22/22 B2-40 converged) do not lift Top-1 beyond 77.5%/17.5% because local minimization cannot jump across misplaced basins—even though the combined Top-20 pool already contains &lt;=2.0 A poses in <b>94.7%</b> (PoseBusters) and <b>52.5%</b> (Bank 2-40) of cases.",
        s_body,
    ))

    # Figures cleanly placed
    for fkey, cap_txt in [
        ("fig1", "<b>Figure 1.</b> Vina-KB V0–V6 zero-leakage benchmarks across Bank 1, PoseBusters, Bank 3B ChEMBL screening, and Bank 2-40 Apo/Holo cross-docking."),
        ("fig2", "<b>Figure 2.</b> Structural showcase: native crystal pose (forest green), Vina-KB rescued Top-1 pose (cyan), and vanilla Vina V0 Top-1 failure (magenta)."),
        ("fig3", "<b>Figure 3.</b> Blind V7 conformal abstention and risk-coverage performance across PoseBusters (AUROC=0.871), Bank 1 (0.860), and Bank 2-40 (0.696)."),
        ("fig4", "<b>Figure 4.</b> Incremental V0–V8c ladder progression, Pareto runtime frontier, and Top-20 multi-engine pool headroom (94.7% PoseBusters / 52.5% Bank 2-40)."),
    ]:
        story.append(KeepTogether([
            scaled_image(figs[fkey], W, 11.2 * cm),
            Paragraph(cap_txt, s_cap),
        ]))

    story.append(Paragraph("5. Quick Start & Call for Community Forks", s_h1))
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
    t4_raw = [
        ("1. Neural Pool Rescoring", "vina_kb_v8/run_v8b_vinardo_rescue.py", "Unlock 94.7%/52.5% Top-20 Pool Oracle via GNINA / RTMScore on Casos Omissos"),
        ("2. CUDA / Metal Backend", "vina_src/src/lib/gpu_grid.h", "Port 59–284x grid & 1.33M poses/s batch kernels beyond AMD ROCm"),
        ("3. Conformal --flex Apo", "vina_kb_v7/meta_router.py", "Trigger flexible sidechains when V7 flags severe Apo clash risk"),
        ("4. dG Affinity Head", "vina_src/src/lib/hf_scorer.cpp", "Calibrate desolvation/entropy on Bank 3A for cross-target Kd/Ki"),
        ("5. External Benchmarks", "vina_kb_screen.py", "Independent stress-tests on LIT-PCBA, DEKOIS 2.0, and prospective screens"),
    ]
    t4_data = [
        [Paragraph("Fork Opportunity", s_tbl_h), Paragraph("Entry Point in VINA_KB", s_tbl_h), Paragraph("Expected Scientific Impact", s_tbl_h)],
    ] + [
        [Paragraph(f"<b>{col1}</b>", s_tbl), Paragraph(f"<font face='Courier' size='7.0'>{col2}</font>", s_tbl), Paragraph(col3, s_tbl)]
        for col1, col2, col3 in t4_raw
    ]
    story.append(styled_table(t4_data, [3.5 * cm, 5.7 * cm, 7.8 * cm], font_size=7.5))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Data Availability & Generative AI Transparency", s_h1))
    story.append(Paragraph(
        "All code, weights, conformal models, and benchmark summaries are released under Apache-2.0 at https://github.com/euzebiogb/VINA_KB. "
        "<i>Generative AI Disclosure:</i> During preparation of this work, the authors used Google Antigravity to assist with C++/Python refactoring, automation, visualization, and manuscript drafting; human authors independently verified all code, experiments, and claims and assume full responsibility for the final preprint.",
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
