"""Search across the operationalized Markdown corpus with exact page citations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_MD_DIR = ROOT_DIR / "docs_md"
PAPERS_DIR = DOCS_MD_DIR / "papers"
SUPPL_DIR = DOCS_MD_DIR / "supplementary"
INDEX_JSON = DOCS_MD_DIR / "corpus_index.json"

PAGE_MARKER_RE = re.compile(r"^<!--\s*page\s+(\d+)\s*-->$")


def load_pillar_map() -> dict[str, str]:
    if not INDEX_JSON.exists():
        return {}
    data = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    return {p["slug"]: p["pillar"] for p in data.get("papers", [])}


def search_file(
    md_path: Path,
    slug: str,
    regex: re.Pattern[str],
    context_lines: int,
    max_matches: int,
) -> list[tuple[int | None, int, str]]:
    lines = md_path.read_text(encoding="utf-8", errors="replace").splitlines()
    current_page: int | None = None
    page_by_line: list[int | None] = []

    for ln in lines:
        m = PAGE_MARKER_RE.match(ln.strip())
        if m:
            current_page = int(m.group(1))
        page_by_line.append(current_page)

    results: list[tuple[int | None, int, str]] = []
    for idx, ln in enumerate(lines):
        if PAGE_MARKER_RE.match(ln.strip()):
            continue
        if regex.search(ln):
            start = max(0, idx - context_lines)
            end = min(len(lines), idx + context_lines + 1)
            snippet_parts: list[str] = []
            for j in range(start, end):
                if PAGE_MARKER_RE.match(lines[j].strip()):
                    continue
                prefix = "> " if j == idx else "  "
                snippet_parts.append(f"{prefix}{lines[j]}")
            results.append((page_by_line[idx], idx + 1, "\n".join(snippet_parts)))
            if len(results) >= max_matches:
                break
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Search operationalized Markdown papers with page citations.")
    parser.add_argument("pattern", help="Regular expression to search for.")
    parser.add_argument("--pillar", type=str, default=None, help="Filter by pillar substring (case-insensitive).")
    parser.add_argument("--paper", type=str, default=None, help="Filter by paper slug substring (case-insensitive).")
    parser.add_argument("--context", type=int, default=1, help="Number of context lines around each match.")
    parser.add_argument("--max-per-paper", type=int, default=5, help="Max matches to display per file.")
    parser.add_argument("--case-sensitive", action="store_true", help="Enable case-sensitive regex matching.")
    args = parser.parse_args()

    flags = 0 if args.case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(args.pattern, flags)
    except re.error as exc:
        print(f"Invalid regex: {exc}", file=sys.stderr)
        return 2

    pillar_map = load_pillar_map()
    targets: list[tuple[str, str, Path]] = []

    if PAPERS_DIR.exists():
        for md in sorted(PAPERS_DIR.glob("*.md")):
            slug = md.stem
            pillar = pillar_map.get(slug, "Paper")
            targets.append((slug, pillar, md))

    if SUPPL_DIR.exists():
        for md in sorted(SUPPL_DIR.glob("*.md")):
            targets.append((md.stem, "Supplementary", md))

    total_hits = 0
    for slug, pillar, path in targets:
        if args.pillar and args.pillar.lower() not in pillar.lower():
            continue
        if args.paper and args.paper.lower() not in slug.lower():
            continue
        hits = search_file(path, slug, regex, args.context, args.max_per_paper)
        for page_num, line_num, snippet in hits:
            total_hits += 1
            page_tag = f"p.{page_num}" if page_num is not None else f"L{line_num}"
            print(f"[{slug} | {page_tag}] ({pillar})")
            print(snippet)
            print("-" * 60)

    print(f"Total displayed matches: {total_hits}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
