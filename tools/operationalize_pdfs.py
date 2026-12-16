"""Operationalize workspace PDFs and supplementary files into a searchable Markdown corpus."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import openpyxl
import pymupdf4llm

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_MD_DIR = ROOT_DIR / "docs_md"
PAPERS_DIR = DOCS_MD_DIR / "papers"
SUPPL_DIR = DOCS_MD_DIR / "supplementary"
DOCLING_OUT_DIR = DOCS_MD_DIR / "docling_out"

PAPER_CATALOG: dict[str, tuple[str, str, str]] = {
    "16m1082469.pdf": (
        "multifidelity_survey_2018",
        "Multifidelity",
        "Peherstorfer, Willcox & Gunzburger (SIAM Review 2018)",
    ),
    "1709.06680v1.pdf": (
        "deep_lattice_networks_2017",
        "Shape & Monotonicity",
        "You et al. (Deep Lattice Networks, 2017)",
    ),
    "2026.06.29.735353.full.pdf": (
        "confdock_2026",
        "Conformal & Risk Control",
        "Hao et al. (ConfDock, 2026)",
    ),
    "2110.01052v5.pdf": (
        "learn_then_test_2022",
        "Conformal & Risk Control",
        "Angelopoulos et al. (Learn then Test, 2022)",
    ),
    "Compute-Adaptive_Risk_Control_A_Finite-Sample_Calibration_Layer_for_Early-Exit_and_Cascade_Inference.pdf": (
        "compute_adaptive_risk_2026",
        "Conformal & Risk Control",
        "Jang et al. (Compute-Adaptive Risk Control, 2026)",
    ),
    "ICLR-2024-conformal-risk-control-Paper-Conference.pdf": (
        "conformal_risk_control_2024",
        "Conformal & Risk Control",
        "Angelopoulos et al. (Conformal Risk Control, ICLR 2024)",
    ),
    "NIPS-2017-sobolev-training-for-neural-networks-Paper.pdf": (
        "sobolev_training_2017",
        "Gradients & Sobolev",
        "Czarnecki et al. (Sobolev Training, NeurIPS 2017)",
    ),
    "c7md00381a.pdf": (
        "pdb_interactions_schapira_2017",
        "KB Core & PDB Geometry",
        "Ferreira de Freitas & Schapira (MedChemComm 2017)",
    ),
    "c7md00381a1_suppl.pdf": (
        "pdb_interactions_schapira_2017_si",
        "KB Core & PDB Geometry",
        "Ferreira de Freitas & Schapira SI (2017)",
    ),
    "d4dd00357h.pdf": (
        "dataset_workflow_headgordon_2024",
        "Data Hygiene & Benchmarks",
        "Wang & Head-Gordon et al. (Dataset Workflow)",
    ),
    "d4dd00357h1_suppl.pdf": (
        "dataset_workflow_headgordon_2024_si",
        "Data Hygiene & Benchmarks",
        "Wang & Head-Gordon et al. SI",
    ),
    "jm7b00101_si_001.pdf": (
        "hbond_patterns_nittinger_2017_si",
        "KB Core & PDB Geometry",
        "Nittinger & Rarey et al. H-Bond Patterns SI (2017)",
    ),
    "march2012.pdf": (
        "multifidelity_rbf_march_2012",
        "Multifidelity",
        "March & Willcox (AIAA J. 2012)",
    ),
    "nihms-1808748.pdf": (
        "delta_ml_yang_2022",
        "KB Core & PDB Geometry",
        "Yang & Zhang (Delta Machine Learning)",
    ),
    "nihpp-2308.09639v2.pdf": (
        "leak_proof_pdbbind_2023",
        "Data Hygiene & Benchmarks",
        "Li & Head-Gordon et al. (Leak-Proof PDBBind)",
    ),
    "paper_w_2464d34c-187f-44e1-a643-587c72a85541.pdf": (
        "sinkhorn_distances_2013",
        "Optimal Transport",
        "Cuturi (Sinkhorn Distances, NeurIPS 2013)",
    ),
    "s11222-013-9448-7.pdf": (
        "scam_pya_wood_2015",
        "Shape & Monotonicity",
        "Pya & Wood (SCAM, Stat. Comput. 2015)",
    ),
    "s13321-019-0373-4.pdf": (
        "dligand2_chen_2019",
        "KB Core & PDB Geometry",
        "Chen et al. (DLIGAND2, J. Cheminform. 2019)",
    ),
    "s42256-025-01124-5.pdf": (
        "debias_affinity_graber_2025",
        "Data Hygiene & Benchmarks",
        "Graber & Buller et al. (Nature MI 2025)",
    ),
}

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
NUM_HEADING_RE = re.compile(r"^(?:\*\*)?(\d+(?:\.\d+){0,2}\s+[A-Z][^\n]{3,80})(?:\*\*)?$")


def fallback_slug(filename: str) -> str:
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug or "unnamed_paper"


def sanitize_text(text: str) -> str:
    return CONTROL_CHARS_RE.sub("", text)


def decode_text_bytes(raw: bytes) -> tuple[str, str]:
    """Decode raw bytes while safely handling UTF-16 BOM/NULs, UTF-8, and Latin-1."""
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace"), "utf-16"
    if b"\x00" in raw[:400]:
        even_nulls = raw[0::2].count(0)
        odd_nulls = raw[1::2].count(0)
        enc = "utf-16-le" if odd_nulls >= even_nulls else "utf-16-be"
        return raw.decode(enc, errors="replace"), enc
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace"), "latin-1"


def extract_sections(markdown_text: str, limit: int = 18) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    seen: set[str] = set()
    current_page = 1
    page_marker_re = re.compile(r"^<!--\s*page\s+(\d+)\s*-->$")

    for line in markdown_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pm = page_marker_re.match(stripped)
        if pm:
            current_page = int(pm.group(1))
            continue

        title: str | None = None
        m_md = MD_HEADING_RE.match(stripped)
        if m_md:
            title = m_md.group(2).strip("*_ ")
        else:
            m_num = NUM_HEADING_RE.match(stripped)
            if m_num:
                title = m_num.group(1).strip()

        if title and 3 <= len(title) <= 100:
            key = title.lower()
            if key not in seen:
                seen.add(key)
                sections.append({"page": current_page, "title": title})
                if len(sections) >= limit:
                    break
    return sections


def parse_existing_frontmatter(md_path: Path) -> dict[str, Any]:
    text = md_path.read_text(encoding="utf-8", errors="replace")
    meta: dict[str, Any] = {}
    if text.startswith("---\n"):
        end_idx = text.find("\n---\n", 4)
        if end_idx != -1:
            fm_block = text[4:end_idx]
            for line in fm_block.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    if v.startswith("[") and v.endswith("]"):
                        inner = v[1:-1].strip()
                        meta[k] = [int(x.strip()) for x in inner.split(",") if x.strip().isdigit()]
                    elif v.isdigit():
                        meta[k] = int(v)
                    else:
                        meta[k] = v.strip('"')
            body = text[end_idx + 5 :]
            meta["sections"] = extract_sections(body)
    return meta


def convert_single_pdf(task: tuple[str, str, str, str, bool]) -> dict[str, Any]:
    pdf_path_str, slug, pillar, label, force = task
    pdf_path = Path(pdf_path_str)
    out_path = PAPERS_DIR / f"{slug}.md"

    if out_path.exists() and not force and out_path.stat().st_mtime >= pdf_path.stat().st_mtime:
        existing = parse_existing_frontmatter(out_path)
        return {
            "slug": slug,
            "source_file": pdf_path.name,
            "pillar": pillar,
            "label": label,
            "md_path": str(out_path.relative_to(ROOT_DIR)).replace("\\", "/"),
            "pages": existing.get("pages", 0),
            "words": existing.get("words", 0),
            "chars": existing.get("chars", 0),
            "low_text_pages": existing.get("low_text_pages", []),
            "sections": existing.get("sections", []),
            "status": "skipped_up_to_date",
        }

    try:
        chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, show_progress=False)
    except TypeError:
        chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)

    page_blocks: list[str] = []
    low_text_pages: list[int] = []
    total_words = 0
    total_chars = 0

    for idx, chunk in enumerate(chunks, start=1):
        raw_text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        clean_text = sanitize_text(raw_text).strip()
        non_ws_len = len(re.sub(r"\s+", "", clean_text))
        if non_ws_len < 120:
            low_text_pages.append(idx)
        total_words += len(clean_text.split())
        total_chars += len(clean_text)
        page_blocks.append(f"<!-- page {idx} -->\n\n{clean_text}")

    body = "\n\n".join(page_blocks) + "\n"
    sections = extract_sections(body)
    low_str = ", ".join(str(p) for p in low_text_pages)
    frontmatter = (
        "---\n"
        f'slug: "{slug}"\n'
        f'source_file: "{pdf_path.name}"\n'
        f'pillar: "{pillar}"\n'
        f'label: "{label}"\n'
        f"pages: {len(chunks)}\n"
        f"words: {total_words}\n"
        f"chars: {total_chars}\n"
        f"low_text_pages: [{low_str}]\n"
        'converter: "pymupdf4llm"\n'
        "---\n\n"
        f"# {label}\n\n"
        f"> Source PDF: `{pdf_path.name}` | Pillar: **{pillar}** | Pages: {len(chunks)}\n\n"
    )

    out_path.write_text(frontmatter + body, encoding="utf-8", newline="\n")
    return {
        "slug": slug,
        "source_file": pdf_path.name,
        "pillar": pillar,
        "label": label,
        "md_path": str(out_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "pages": len(chunks),
        "words": total_words,
        "chars": total_chars,
        "low_text_pages": low_text_pages,
        "sections": sections,
        "status": "converted",
    }


def md_escape_cell(value: Any) -> str:
    if value is None:
        return ""
    s = sanitize_text(str(value)).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")
    return " ".join(s.split())


def process_xlsx_supplementary() -> dict[str, Any] | None:
    xlsx_path = ROOT_DIR / "c7md00381a2_suppl.xlsx"
    if not xlsx_path.exists():
        return None

    out_path = SUPPL_DIR / "pdb_interactions_schapira_2017_tables.md"
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    parts: list[str] = [
        "---\n"
        'source_file: "c7md00381a2_suppl.xlsx"\n'
        'pillar: "KB Core & PDB Geometry"\n'
        'label: "Ferreira de Freitas & Schapira (2017) Supplementary Tables"\n'
        "---\n\n"
        "# PDB Atomic Interactions — Supplementary Excel Tables\n\n"
        f"> Source: `{xlsx_path.name}` | Sheets: {len(wb.sheetnames)}\n\n"
    ]
    sheet_summaries: list[dict[str, Any]] = []

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows: list[list[str]] = []
        for row in ws.iter_rows(values_only=True):
            if any(cell is not None and str(cell).strip() != "" for cell in row):
                rows.append([md_escape_cell(cell) for cell in row])
        if not rows:
            continue
        max_cols = max(len(r) for r in rows)
        norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
        header = norm_rows[0]
        parts.append(f"## Sheet: {sheet_name}\n\n")
        parts.append("| " + " | ".join(header) + " |\n")
        parts.append("| " + " | ".join(["---"] * max_cols) + " |\n")
        for r in norm_rows[1:]:
            parts.append("| " + " | ".join(r) + " |\n")
        parts.append("\n")
        sheet_summaries.append({"sheet": sheet_name, "rows": len(norm_rows), "cols": max_cols})

    wb.close()
    out_path.write_text("".join(parts), encoding="utf-8", newline="\n")
    return {
        "source_file": xlsx_path.name,
        "md_path": str(out_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "kind": "xlsx_tables",
        "sheets": sheet_summaries,
    }


def process_txt_supplementary() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    summary_lines: list[str] = [
        "---\n"
        'label: "Supplementary Text & MOL2 Files Summary"\n'
        "---\n\n"
        "# Supplementary Text & Structure Files Summary\n\n"
    ]

    dligand_txts = sorted(ROOT_DIR.glob("13321_2019_373_MOESM*_ESM.txt"))
    for txt_path in dligand_txts:
        raw = txt_path.read_bytes()
        decoded, enc = decode_text_bytes(raw)
        clean = sanitize_text(decoded).replace("\r\n", "\n").replace("\r", "\n")
        utf8_name = f"dligand2_{txt_path.stem.lower()}.txt"
        utf8_out = SUPPL_DIR / utf8_name
        utf8_out.write_text(clean, encoding="utf-8", newline="\n")

        lines = [ln for ln in clean.splitlines() if ln.strip()]
        header_preview = lines[:5]
        summary_lines.append(f"## `{txt_path.name}` -> `{utf8_name}`\n\n")
        summary_lines.append(f"- Detected source encoding: `{enc}` | Non-empty lines: {len(lines)}\n")
        summary_lines.append("- Preview:\n\n```text\n" + "\n".join(header_preview) + "\n```\n\n")
        results.append(
            {
                "source_file": txt_path.name,
                "md_path": str(utf8_out.relative_to(ROOT_DIR)).replace("\\", "/"),
                "kind": "dligand2_esm_text",
                "source_encoding": enc,
                "lines": len(lines),
            }
        )

    mol2_path = ROOT_DIR / "jm7b00101_si_002.txt"
    if mol2_path.exists():
        raw = mol2_path.read_bytes()
        decoded, enc = decode_text_bytes(raw)
        clean = sanitize_text(decoded).replace("\r\n", "\n").replace("\r", "\n")
        blocks = clean.split("@<TRIPOS>MOLECULE")
        mol_names: list[str] = []
        for blk in blocks[1:]:
            blk_lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if blk_lines:
                mol_names.append(blk_lines[0])

        groups_out = SUPPL_DIR / "hbond_patterns_nittinger_2017_groups.md"
        groups_md = [
            "---\n"
            'source_file: "jm7b00101_si_002.txt"\n'
            'pillar: "KB Core & PDB Geometry"\n'
            'label: "Nittinger & Rarey (2017) H-Bond Functional Groups (MOL2)"\n'
            "---\n\n"
            "# Nittinger & Rarey (2017) — Functional Groups Catalog\n\n"
            f"> Source: `{mol2_path.name}` (encoding: `{enc}`) | Total MOL2 entries: **{len(mol_names)}**\n\n"
            "| # | Functional Group ID / SMILES |\n"
            "| --- | --- |\n"
        ]
        for idx, name in enumerate(mol_names, start=1):
            groups_md.append(f"| {idx} | `{md_escape_cell(name)}` |\n")
        groups_out.write_text("".join(groups_md), encoding="utf-8", newline="\n")

        summary_lines.append(f"## `{mol2_path.name}` -> `{groups_out.name}`\n\n")
        summary_lines.append(f"- Total `@<TRIPOS>MOLECULE` functional groups: **{len(mol_names)}**\n\n")
        results.append(
            {
                "source_file": mol2_path.name,
                "md_path": str(groups_out.relative_to(ROOT_DIR)).replace("\\", "/"),
                "kind": "mol2_functional_groups",
                "molecule_count": len(mol_names),
            }
        )

    summary_out = SUPPL_DIR / "supplementary_summary.md"
    summary_out.write_text("".join(summary_lines), encoding="utf-8", newline="\n")
    results.append(
        {
            "source_file": "multiple_txt",
            "md_path": str(summary_out.relative_to(ROOT_DIR)).replace("\\", "/"),
            "kind": "summary",
        }
    )
    return results


def run_docling_for_pdf(pdf_path: Path) -> int:
    DOCLING_OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uvx",
        "--python",
        "3.12",
        "docling",
        str(pdf_path),
        "--output",
        str(DOCLING_OUT_DIR),
    ]
    print("Running Docling via uvx:", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def write_corpus_indices(papers: list[dict[str, Any]], supplementary: list[dict[str, Any]]) -> None:
    index_data = {
        "total_papers": len(papers),
        "total_pages": sum(p["pages"] for p in papers),
        "total_words": sum(p["words"] for p in papers),
        "papers": sorted(papers, key=lambda x: (x["pillar"], x["slug"])),
        "supplementary": supplementary,
    }
    (DOCS_MD_DIR / "corpus_index.json").write_text(
        json.dumps(index_data, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )

    by_pillar: dict[str, list[dict[str, Any]]] = {}
    for p in index_data["papers"]:
        by_pillar.setdefault(p["pillar"], []).append(p)

    lines: list[str] = [
        "# Corpus Index — Vina-KB Scoring & Cross-Domain Literature\n\n",
        f"- **Papers indexed:** {index_data['total_papers']} PDFs\n",
        f"- **Total pages:** {index_data['total_pages']}\n",
        f"- **Total extracted words:** {index_data['total_words']:,}\n",
        "- **Search CLI:** `python tools/search_corpus.py \"<regex>\"`\n\n",
    ]

    for pillar, items in by_pillar.items():
        lines.append(f"## Pillar: {pillar}\n\n")
        lines.append("| Paper / Label | Slug | Pages | Words | Low-Text Pages | Markdown | Source PDF |\n")
        lines.append("| --- | --- | ---: | ---: | --- | --- | --- |\n")
        for item in items:
            low_pages = ", ".join(str(n) for n in item["low_text_pages"]) if item["low_text_pages"] else "None"
            md_rel = item["md_path"].replace("docs_md/", "")
            pdf_rel = f"../{item['source_file']}"
            lines.append(
                f"| {item['label']} | `{item['slug']}` | {item['pages']} | {item['words']:,} | {low_pages} "
                f"| [{item['slug']}.md]({md_rel}) | [{item['source_file']}]({pdf_rel}) |\n"
            )
        lines.append("\n### Key Extracted Sections\n\n")
        for item in items:
            secs = item.get("sections", [])[:8]
            if secs:
                sec_str = " · ".join(f"p.{s['page']}: {s['title']}" for s in secs)
                lines.append(f"- **`{item['slug']}`**: {sec_str}\n")
        lines.append("\n")

    lines.append("## Supplementary Artifacts\n\n")
    for sup in supplementary:
        rel = sup["md_path"].replace("docs_md/", "")
        lines.append(f"- `{sup['source_file']}` ({sup['kind']}) -> [{rel}]({rel})\n")

    (DOCS_MD_DIR / "CORPUS_INDEX.md").write_text("".join(lines), encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Operationalize workspace PDFs and SI files into Markdown.")
    parser.add_argument("--force", action="store_true", help="Re-convert even if Markdown output already exists.")
    parser.add_argument("--only", type=str, default=None, help="Convert only a specific PDF filename or slug.")
    parser.add_argument(
        "--engine",
        choices=["pymupdf4llm", "docling"],
        default="pymupdf4llm",
        help="Conversion engine (default: pymupdf4llm; docling runs via uvx for targeted PDFs).",
    )
    args = parser.parse_args()

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    SUPPL_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(ROOT_DIR.glob("*.pdf"))
    tasks: list[tuple[str, str, str, str, bool]] = []
    for pdf in pdfs:
        if pdf.name in PAPER_CATALOG:
            slug, pillar, label = PAPER_CATALOG[pdf.name]
        else:
            slug = fallback_slug(pdf.name)
            pillar = "Uncategorized"
            label = pdf.stem
        if args.only and args.only not in (pdf.name, slug):
            continue
        tasks.append((str(pdf), slug, pillar, label, args.force))

    if not tasks:
        print(f"No matching PDFs found for filter: {args.only}", file=sys.stderr)
        return 1

    if args.engine == "docling":
        rc = 0
        for pdf_str, *_ in tasks:
            rc = max(rc, run_docling_for_pdf(Path(pdf_str)))
        return rc

    workers = min(8, os.cpu_count() or 4, len(tasks))
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(convert_single_pdf, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            print(
                f"[{res['status']}] {res['slug']} ({res['pages']}p, {res['words']} words, "
                f"low_text={res['low_text_pages']})"
            )

    suppl_results: list[dict[str, Any]] = []
    xlsx_res = process_xlsx_supplementary()
    if xlsx_res:
        suppl_results.append(xlsx_res)
    suppl_results.extend(process_txt_supplementary())

    if not args.only:
        write_corpus_indices(results, suppl_results)
    print(f"Done. Papers processed: {len(results)} | Supplementary artifacts: {len(suppl_results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
