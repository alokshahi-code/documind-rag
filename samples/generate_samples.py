#!/usr/bin/env python
"""Generate paginated PDF copies of the plain-text sample documents.

The generated files live in ``samples/pdf`` and are used by the README's
"try it out" walkthrough and for manual testing of page-aware citations.

Usage:
    python samples/generate_samples.py

Requires PyMuPDF (installed with the main requirements).
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover - friendly message for missing extra
    sys.exit("PyMuPDF is required. Install dependencies with: pip install -r requirements.txt")

SAMPLES_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SAMPLES_DIR / "pdf"
TEXT_FILES = sorted(SAMPLES_DIR.glob("*.txt"))

PAGE_WIDTH, PAGE_HEIGHT = 612, 792  # US Letter, points
LEFT_MARGIN = RIGHT_MARGIN = 72
TOP_MARGIN = 64
BOTTOM_MARGIN = 72
BODY_FONT_SIZE = 10.5
BODY_LEADING = 14.5
MAX_CHARS_PER_LINE = 92
TITLE_FONT = "hebo"  # Helvetica-Bold (base-14 font alias)
BODY_FONT = "helv"


def _wrap(text: str) -> list[str]:
    """Wrap text while preserving paragraph breaks as empty lines."""
    lines: list[str] = []
    for paragraph in text.splitlines():
        if not paragraph.strip():
            lines.append("")
            continue
        if paragraph.startswith((" ", "\t")):
            # Preserve intentional indentation as normal prose.
            paragraph = paragraph.strip()
        lines.extend(
            textwrap.wrap(
                paragraph,
                width=MAX_CHARS_PER_LINE,
                break_long_words=False,
                break_on_hyphens=False,
                replace_whitespace=True,
            )
            or [""]
        )
    return lines


def _draw_footer(page, label: str, page_number: int, total_pages: int) -> None:
    footer = f"{label}  |  Page {page_number} of {total_pages}"
    page.insert_text(
        (LEFT_MARGIN, PAGE_HEIGHT - 40),
        footer,
        fontsize=8,
        fontname=BODY_FONT,
        color=(0.42, 0.45, 0.5),
    )


def build_pdf(text_path: Path, output_path: Path) -> int:
    raw = text_path.read_text(encoding="utf-8")
    lines = _wrap(raw)

    title = lines[0].strip() if lines else text_path.stem
    subtitle = ""
    body_start = 1
    for index, line in enumerate(lines[1:], start=1):
        if line.strip():
            subtitle = line.strip()
            body_start = index + 1
            break
    body = lines[body_start:]
    while body and not body[0].strip():
        body.pop(0)

    body_top = TOP_MARGIN + 84
    body_bottom = PAGE_HEIGHT - BOTTOM_MARGIN
    lines_per_page = max(1, int((body_bottom - body_top) // BODY_LEADING))
    pages = [
        body[offset : offset + lines_per_page]
        for offset in range(0, len(body), lines_per_page)
    ] or [[]]

    document = pymupdf.open()
    total_pages = len(pages)
    for page_index, page_lines in enumerate(pages, start=1):
        page = document.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        if page_index == 1:
            page.insert_text(
                (LEFT_MARGIN, TOP_MARGIN + 8),
                title,
                fontsize=16,
                fontname=TITLE_FONT,
                color=(0.09, 0.13, 0.24),
            )
            if subtitle:
                page.insert_text(
                    (LEFT_MARGIN, TOP_MARGIN + 30),
                    subtitle,
                    fontsize=9.5,
                    fontname=BODY_FONT,
                    color=(0.35, 0.39, 0.46),
                )
            page.draw_line(
                (LEFT_MARGIN, TOP_MARGIN + 42),
                (PAGE_WIDTH - RIGHT_MARGIN, TOP_MARGIN + 42),
                color=(0.78, 0.81, 0.86),
                width=1,
            )
        else:
            page.insert_text(
                (LEFT_MARGIN, TOP_MARGIN + 4),
                f"{title} (continued)",
                fontsize=8.5,
                fontname=BODY_FONT,
                color=(0.42, 0.45, 0.5),
            )

        y = body_top
        for line in page_lines:
            if line.strip():
                page.insert_text(
                    (LEFT_MARGIN, y),
                    line,
                    fontsize=BODY_FONT_SIZE,
                    fontname=BODY_FONT,
                    color=(0.12, 0.15, 0.2),
                )
            y += BODY_LEADING
        _draw_footer(page, title, page_index, total_pages)

    document.set_metadata(
        {
            "title": title,
            "author": "Northwind Analytics / Brightline Home / Aurora",
            "subject": "Sample knowledge-base document for the RAG demo",
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(output_path), garbage=3, deflate=True)
    document.close()
    return total_pages


def main() -> None:
    if not TEXT_FILES:
        sys.exit("No .txt sample documents found in samples/")
    for text_path in TEXT_FILES:
        output_path = OUTPUT_DIR / f"{text_path.stem}.pdf"
        pages = build_pdf(text_path, output_path)
        print(f"created {output_path.relative_to(SAMPLES_DIR.parent)} ({pages} pages)")


if __name__ == "__main__":
    main()
