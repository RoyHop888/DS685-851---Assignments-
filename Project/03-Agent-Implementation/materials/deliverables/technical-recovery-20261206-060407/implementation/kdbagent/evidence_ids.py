"""Prepare exact, page-grounded PDF snippets for evidence-ID extraction."""

from pathlib import Path
import pdfplumber

from kdb_tools.agent import Chunk, Quote, problems_with


def numbered_snippets(pdf: Path, page: int, min_length: int = 35):
    """Return {evidence_id: exact_quote} for one PDF page."""
    pdf = Path(pdf)

    with pdfplumber.open(pdf) as doc:
        if not 1 <= page <= len(doc.pages):
            raise ValueError(f"Invalid page: {page}")

        text = doc.pages[page - 1].extract_text(
            use_text_flow=True
        ) or ""

    snippets = {}

    for line in text.splitlines():
        # Preserve the original text for exact quotation matching.
        if len(line.strip()) < min_length:
            continue

        quote = line.strip()

        snippets[len(snippets) + 1] = quote

    return snippets


def multiline_snippets(
    pdf: Path,
    page: int,
    min_lines: int = 2,
    max_lines: int = 4,
    max_chars: int = 650,
):
    """Return validated quotations spanning adjacent PDF text lines."""
    import re

    pdf = Path(pdf)

    if min_lines < 1 or max_lines < min_lines:
        raise ValueError("Invalid line range")

    with pdfplumber.open(pdf) as doc:
        if not 1 <= page <= len(doc.pages):
            raise ValueError(f"Invalid page: {page}")

        text = doc.pages[page - 1].extract_text(
            use_text_flow=True
        ) or ""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    snippets = {}
    seen = set()

    for start in range(len(lines)):
        for width in range(min_lines, max_lines + 1):
            group = lines[start:start + width]

            if len(group) != width:
                continue

            quote = "\n".join(group)

            if len(quote) > max_chars or quote in seen:
                continue

            # Require sentence-ending punctuation somewhere in the quote.
            if not re.search(r"[.!?](?:\s|$)", quote):
                continue

            seen.add(quote)
            snippets[len(snippets) + 1] = quote

    return snippets
